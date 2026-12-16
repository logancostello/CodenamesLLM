"""Train an LLM spymaster with GRPO (TRL) and LoRA. Everything needed to analyze the run later
is saved.

Usage:
    python train.py --run-name winprob_1 --init-adapter runs/run1_reasonable_guessers/checkpoint-200 \\
        --initial-table tables/run1_ckpt200.json
    python train.py --run-name winprob_1 --resume        # continue after a crash

Each step trains on --boards-per-step positions, samples --generations hints for each, scores
every hint by playing it, and does one update. A position is a training board (seeds from 1000
up, never an eval board) with --team to move, optionally with some of each team's words already
revealed (--max-revealed).

Rewards (--reward):
    winprob   our chance of beating oracle:--opponent-n after the move (see winprob.py). How our
              own future turns go comes from the outcome table of the last --table-window steps'
              hints; before there are that many steps, from --initial-table.
    board     the change in board score over the move (the original reward)

Which boards get trained on (refill_trainer.py):
    - positions whose win chance before the move is under --skip-below are skipped before
      generating (winprob only)
    - a board whose hints' rewards barely differ (spread < --min-group-std) gives no gradient:
      it's dropped and replaced by a fresh position, up to --max-boards-tried boards a step

Everything goes to runs/<run-name>/:
    config.json       every setting, the exact prompt, the reward rule, library versions
    rollouts.jsonl    one line per sampled hint: step, position, reply, hint, guesses, reward,
                      outcome, win chance before/after, and "live" (false = its board was
                      dropped for giving no signal). Step N = hints sampled after N-1 updates,
                      used for update N.
    metrics.jsonl     the trainer's logged numbers (loss, reward, entropy, boards/..., table/...)
    checkpoint-N/     LoRA weights + optimizer state every --save-every steps (all kept)
    final/            LoRA weights at the end
"""
import argparse
import itertools
import json
import platform
import random
import sys
import time
from collections import Counter
from importlib.metadata import version
from pathlib import Path

import torch
from datasets import Dataset
from peft import LoraConfig, PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer, TrainerCallback
from trl import GRPOConfig

from board import EVAL_SEEDS, TRAIN_SEED_START, Board, Team
from guesser import Guesser
from players import MODELS, SYSTEM_PROMPT, chat_prompt, hint_from_reply
from refill_trainer import RefillGRPOTrainer, RefillHooks
from rewards import REWARD_RULE, WIN_PROB_RULE, move_reward, win_prob_reward
from winprob import OutcomeTable, WinProb, turn_outcome

HERE = Path(__file__).parent
RUNS_DIR = HERE / "runs"

# Settings that runs made before they existed implicitly used, so --resume keeps them
OLD_RUN_DEFAULTS = {"reward": "board", "skip_below": 0.0, "min_group_std": 0.0,
                    "max_boards_tried": None, "init_adapter": None, "initial_table": None}


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--run-name", required=True)
    p.add_argument("--resume", action="store_true", help="continue from the latest checkpoint")
    p.add_argument("--model", default="4b", help=f"one of {', '.join(MODELS)} or a model id")
    p.add_argument("--init-adapter", default=None,
                   help="start from this LoRA adapter (e.g. a checkpoint dir) instead of a fresh one")
    p.add_argument("--max-steps", type=int, default=500)
    p.add_argument("--boards-per-step", type=int, default=8)
    p.add_argument("--generations", type=int, default=16, help="hints sampled per position")
    p.add_argument("--micro-batch", type=int, default=8, help="completions per forward/backward")
    p.add_argument("--learning-rate", type=float, default=2e-5)
    p.add_argument("--lora-r", type=int, default=16)
    p.add_argument("--lora-alpha", type=int, default=32)
    p.add_argument("--temperature", type=float, default=1.0)
    p.add_argument("--top-p", type=float, default=1.0)
    p.add_argument("--max-completion-length", type=int, default=64)
    p.add_argument("--beta", type=float, default=0.0, help="KL penalty to the base model")
    p.add_argument("--scale-rewards", default="none", choices=["group", "batch", "none"],
                   help="divide advantages by the std of each position's group, of the batch, "
                        "or not at all")
    p.add_argument("--team", default="both", choices=["blue", "red", "both"],
                   help="the team to move in training positions (both = alternate)")
    p.add_argument("--max-revealed", type=int, default=8,
                   help="reveal 0..N of each team's words first, for boards in progress "
                        "(the assassin and bystanders stay hidden); 0 = always a fresh board")
    p.add_argument("--guesser", default="combined",
                   help="combined | minilm | qwen | glove | numberbatch (see guesser.py)")
    p.add_argument("--reward", default="winprob", choices=["winprob", "board"])
    p.add_argument("--opponent-n", type=int, default=1, help="winprob: the opponent is oracle:N")
    p.add_argument("--table-window", type=int, default=25,
                   help="winprob: steps of our own hints the outcome table is measured from")
    p.add_argument("--initial-table", default=None,
                   help="winprob: outcome table (winprob.py) used until --table-window steps exist")
    p.add_argument("--skip-below", type=float, default=0.10,
                   help="winprob: skip positions whose win chance before the move is below this")
    p.add_argument("--min-group-std", type=float, default=0.02,
                   help="drop and replace boards whose hints' rewards have a smaller std; 0 = keep all")
    p.add_argument("--max-boards-tried", type=int, default=None,
                   help="boards generated per step at most, refills included (default 4x boards-per-step)")
    p.add_argument("--save-every", type=int, default=25)
    p.add_argument("--n-train-boards", type=int, default=None,
                   help="default: max-steps x boards-per-step, so each board is used once")
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


def build_positions(seeds, args, rng):
    """One training position per seed: board `seed` with 0..--max-revealed of blue's words and,
    separately, 0..--max-revealed of red's words already revealed (always leaving each team at
    least one word), and the --team to move."""
    rows = []
    for s in seeds:
        board = Board(s)
        team = Team(args.team) if args.team != "both" else rng.choice(list(Team))
        revealed = []
        for words in (board.blue, board.red):
            k = rng.randint(0, min(args.max_revealed, len(words) - 1))
            revealed += rng.sample(words, k)
        rows.append({"seed": s, "team": team.value, "revealed": sorted(revealed)})
    return rows


def drop_rows_after_step(path, step):
    """On resume, drop lines from after checkpoint `step`; that work is redone."""
    if not path.exists():
        return
    kept = [line for line in path.read_text().splitlines() if json.loads(line)["step"] <= step]
    path.write_text("".join(line + "\n" for line in kept))


def board_at(row_seed, row_revealed):
    board = Board(row_seed)
    board.revealed = set(row_revealed)
    return board


class MetricsLogger(TrainerCallback):
    def __init__(self, path):
        self.path = path

    def on_log(self, args, state, control, logs=None, **kwargs):
        memory = {}
        if torch.backends.mps.is_available():
            # GPU memory the process holds; if this climbs past the machine's RAM, it swaps and crawls
            memory["mps_gb"] = round(torch.mps.driver_allocated_memory() / 1e9, 2)
        with open(self.path, "a") as f:
            f.write(json.dumps({"step": state.global_step, "time": time.time(),
                                **(logs or {}), **memory}) + "\n")

    def on_step_end(self, args, state, control, **kwargs):
        # The MPS allocator keeps freed blocks; varying sequence lengths make that pile grow
        # every step until the machine swaps. Hand them back after each update.
        if torch.backends.mps.is_available():
            torch.mps.empty_cache()


class Hooks(RefillHooks):
    """Positions, the outcome table / win chances, and rollout logging for the trainer."""

    def __init__(self, args, tokenizer, guesser, rollouts_path, extra_seed_start):
        self.args = args
        self.tokenizer = tokenizer
        self.guesser = guesser
        self.rollouts_path = rollouts_path
        self.extra_seeds = itertools.count(extra_seed_start)
        self.extra_rng = random.Random(args.seed + 1)
        self.pending = []
        self.step = 1
        # outcome counts of our sampled hints, by step (every hint, dropped boards included)
        self.outcomes = {}
        if rollouts_path.exists():  # resuming: rebuild from what's kept
            for line in rollouts_path.read_text().splitlines():
                row = json.loads(line)
                outcome = tuple(row["outcome"]) if "outcome" in row else turn_outcome(row, row["team"])
                self.outcomes.setdefault(row["step"], Counter())[outcome] += 1
        self.initial_table = (OutcomeTable.load(args.initial_table)
                              if args.reward == "winprob" else None)
        self.table_source = None
        self.win_prob = None

    def prompt_row(self, row):
        view = board_at(row["seed"], row["revealed"]).view(Team(row["team"]))
        return {"prompt": chat_prompt(self.tokenizer, SYSTEM_PROMPT, view), **row}

    # --- RefillHooks ---
    def start_step(self, step):
        self.step = step
        if self.args.reward != "winprob":
            return
        window = range(step - self.args.table_window, step)
        if step > self.args.table_window and all(s in self.outcomes for s in window):
            counts = sum((self.outcomes[s] for s in window), Counter())
            table, source = OutcomeTable.from_counts(counts), "recent"
        else:
            table, source = self.initial_table, "initial"
        self.table_source = source
        self.win_prob = WinProb(table, self.args.opponent_n)

    def win_before(self, row):
        board, team = board_at(row["seed"], row["revealed"]), Team(row["team"])
        return self.win_prob.our_move(board.remaining(team), board.remaining(team.other))

    def keep_position(self, row):
        return self.args.reward != "winprob" or self.win_before(row) >= self.args.skip_below

    def new_positions(self, n):
        seeds = [next(self.extra_seeds) for _ in range(n)]
        assert not set(seeds) & set(EVAL_SEEDS)
        return [self.prompt_row(r) for r in build_positions(seeds, self.args, self.extra_rng)]

    def take_scored(self):
        records, self.pending = self.pending, []
        return records

    def finish_step(self, records):
        with open(self.rollouts_path, "a") as f:
            for r in records:
                f.write(json.dumps(r) + "\n")

    # --- the reward function ---
    def reward(self, completions, seed, team, revealed, completion_ids, log_metric=None, **kwargs):
        """Play every sampled hint on its position and score it; keep a record of each."""
        rewards, invalid, numbers = [], 0, []
        sample_index = {}
        counts = self.outcomes.setdefault(self.step, Counter())
        for reply, s, t, rev, ids in zip(completions, seed, team, revealed, completion_ids):
            board, our_team = board_at(s, rev), Team(t)
            hint = hint_from_reply(reply)
            extra = {}
            if self.args.reward == "winprob":
                before = self.win_prob.our_move(board.remaining(our_team),
                                                board.remaining(our_team.other))
                r, record, _ = win_prob_reward(board, our_team, hint, self.guesser, self.win_prob)
                extra = {"win_before": round(before, 4), "win_after": round(r, 4),
                         "win_change": round(r - before, 4), "table": self.table_source}
            else:
                r, record = move_reward(board, our_team, hint, self.guesser)
            outcome = turn_outcome(record, t)
            counts[outcome] += 1
            rewards.append(r)
            invalid += "error" in record
            if "error" not in record:
                numbers.append(record["number"])
            key = (s, t, tuple(rev))
            k = sample_index[key] = sample_index.get(key, -1) + 1
            self.pending.append({
                # The update these hints feed into, numbered like metrics.jsonl and
                # checkpoint-N (which includes updates 1..N)
                "step": self.step,
                "seed": s, "team": t, "sample": k,
                # words left before this move
                "blue_left": board.remaining(Team.BLUE), "red_left": board.remaining(Team.RED),
                "reward": r,
                "outcome": list(outcome),
                **extra,
                "completion_tokens": len(ids),
                "truncated": len(ids) >= self.args.max_completion_length,
                **{key: record[key] for key in
                   ("reply", "hint", "number", "targets", "guesses", "error", "penalty_reveal")
                   if key in record},
            })
        if log_metric is not None:
            log_metric("invalid_rate", invalid / len(completions))
            if numbers:
                log_metric("mean_number", sum(numbers) / len(numbers))
            if self.win_prob is not None:
                log_metric("table/recent", float(self.table_source == "recent"))
                for name, value in self.win_prob.table.summary().items():
                    log_metric(f"table/{name}", value)
        return rewards


def main():
    args = parse_args()
    run_dir = RUNS_DIR / args.run_name
    rollouts_path = run_dir / "rollouts.jsonl"
    metrics_path = run_dir / "metrics.jsonl"

    resume_from = None
    if args.resume:
        # Continue exactly as the run was configured, whatever else was passed this time
        saved = json.loads((run_dir / "config.json").read_text())["args"]
        saved = {**OLD_RUN_DEFAULTS, **saved}
        args = argparse.Namespace(**{**vars(args), **saved, "resume": True})
        checkpoints = sorted(run_dir.glob("checkpoint-*"), key=lambda p: int(p.name.split("-")[1]))
        if not checkpoints:
            sys.exit(f"No checkpoint to resume from in {run_dir}")
        resume_from = str(checkpoints[-1])
        resume_step = int(checkpoints[-1].name.split("-")[1])
        drop_rows_after_step(rollouts_path, resume_step)
        drop_rows_after_step(metrics_path, resume_step)
        print(f"Resuming from {resume_from}")
    elif run_dir.exists():
        sys.exit(f"{run_dir} already exists. Pick another --run-name, or pass --resume.")
    if args.reward == "winprob" and not args.initial_table:
        sys.exit("--reward winprob needs --initial-table (make one with winprob.py)")
    if args.max_boards_tried is None:
        args.max_boards_tried = 4 * args.boards_per_step
    run_dir.mkdir(parents=True, exist_ok=True)
    model_id = MODELS.get(args.model.lower(), args.model)

    completions_per_step = args.boards_per_step * args.generations
    if completions_per_step % args.micro_batch:
        sys.exit("--boards-per-step x --generations must be a multiple of --micro-batch")

    tokenizer = AutoTokenizer.from_pretrained(model_id, padding_side="left")
    model = AutoModelForCausalLM.from_pretrained(model_id, dtype=torch.bfloat16)
    peft_config = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=0.0,
        target_modules="all-linear",
        task_type="CAUSAL_LM",
    )
    if args.init_adapter:
        model = PeftModel.from_pretrained(model, args.init_adapter, is_trainable=True)
        peft_config = None  # the adapter brings its own
    guesser = Guesser(args.guesser)

    # Training boards never overlap the evaluation boards
    n_boards = args.n_train_boards or args.max_steps * args.boards_per_step
    train_seeds = list(range(TRAIN_SEED_START, TRAIN_SEED_START + n_boards))
    assert not set(train_seeds) & set(EVAL_SEEDS)
    # same every time for a given --seed
    positions = build_positions(train_seeds, args, random.Random(args.seed))

    hooks = Hooks(args, tokenizer, guesser, rollouts_path,
                  extra_seed_start=TRAIN_SEED_START + n_boards)
    dataset = Dataset.from_list([hooks.prompt_row(r) for r in positions])

    if not args.resume:
        initial = OutcomeTable.load(args.initial_table) if args.initial_table else None
        config = {
            "args": vars(args),
            "model_id": model_id,
            "started": time.strftime("%Y-%m-%d %H:%M:%S"),
            "system_prompt": SYSTEM_PROMPT,
            "example_prompt": dataset[0]["prompt"],
            "reward_rule": WIN_PROB_RULE if args.reward == "winprob" else REWARD_RULE,
            "initial_table": ({",".join(map(str, k)): v for k, v in initial.probs.items()}
                              if initial else None),
            "guesser_model": guesser.model_name,
            "train_seeds": [train_seeds[0], train_seeds[-1]],
            "extra_seeds_from": TRAIN_SEED_START + n_boards,
            "eval_seeds": [EVAL_SEEDS.start, EVAL_SEEDS.stop - 1],
            "fresh_board_share": sum(not r["revealed"] for r in positions) / len(positions),
            "versions": {
                name: version(name)
                for name in ("torch", "transformers", "trl", "peft", "sentence-transformers")
            },
            "python": platform.python_version(),
        }
        (run_dir / "config.json").write_text(json.dumps(config, indent=2))

    def codenames_reward(completions, seed, team, revealed, completion_ids, log_metric=None,
                         **kwargs):
        return hooks.reward(completions, seed, team, revealed, completion_ids, log_metric)

    config = GRPOConfig(
        output_dir=str(run_dir),
        max_steps=args.max_steps,
        learning_rate=args.learning_rate,
        per_device_train_batch_size=args.micro_batch,
        # one update per batch of generated hints
        gradient_accumulation_steps=completions_per_step // args.micro_batch,
        num_generations=args.generations,
        max_completion_length=args.max_completion_length,
        temperature=args.temperature,
        top_p=args.top_p,
        beta=args.beta,
        scale_rewards=args.scale_rewards,
        activation_checkpointing=True,  # recompute activations to save memory
        logging_steps=1,
        save_steps=args.save_every,
        save_total_limit=None,  # keep every checkpoint
        seed=args.seed,
        report_to="none",
    )
    trainer = RefillGRPOTrainer(
        model=model,
        reward_funcs=codenames_reward,
        args=config,
        train_dataset=dataset,
        processing_class=tokenizer,
        peft_config=peft_config,
        callbacks=[MetricsLogger(metrics_path)],
        hooks=hooks,
        min_group_std=args.min_group_std,
        max_boards_tried=args.max_boards_tried,
    )
    trainer.train(resume_from_checkpoint=resume_from)

    final_dir = run_dir / "final"
    trainer.save_model(str(final_dir))
    tokenizer.save_pretrained(str(final_dir))
    print(f"Done. Adapter saved to {final_dir}")


if __name__ == "__main__":
    main()
