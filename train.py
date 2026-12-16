"""Train an LLM spymaster with GRPO (TRL) and LoRA. The reward is the change in board score
over one move (see rewards.py). Everything needed to analyze the run later is saved.

Usage:
    python train.py --run-name game_reward_1 --model 4b
    python train.py --run-name game_reward_1 --resume        # continue after a crash

Each step takes --boards-per-step training positions, samples --generations hints for each,
scores every hint by playing it, and does one update. A position is a training board (seeds
from 1000 up, never an eval board) with --team to move, optionally with some of each team's
words already revealed (--max-revealed).

Everything goes to runs/<run-name>/:
    config.json       every setting, the exact prompt, the reward rule, library versions
    rollouts.jsonl    one line per sampled hint: step, position, reply, hint, guesses, reward
                      (step N = hints sampled after N-1 updates, used for update N)
    metrics.jsonl     the trainer's logged numbers (loss, reward, entropy, ...)
    checkpoint-N/     LoRA weights + optimizer state every --save-every steps (all kept)
    final/            LoRA weights at the end
"""
import argparse
import json
import platform
import random
import sys
import time
from importlib.metadata import version
from pathlib import Path

import torch
from datasets import Dataset
from peft import LoraConfig
from transformers import AutoModelForCausalLM, AutoTokenizer, TrainerCallback
from trl import GRPOConfig, GRPOTrainer

from board import EVAL_SEEDS, TRAIN_SEED_START, Board, Team
from guesser import Guesser
from players import MODELS, SYSTEM_PROMPT, chat_prompt, hint_from_reply
from rewards import REWARD_RULE, move_reward

HERE = Path(__file__).parent
RUNS_DIR = HERE / "runs"


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--run-name", required=True)
    p.add_argument("--resume", action="store_true", help="continue from the latest checkpoint")
    p.add_argument("--model", default="4b", help=f"one of {', '.join(MODELS)} or a model id")
    p.add_argument("--max-steps", type=int, default=150)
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
    p.add_argument("--save-every", type=int, default=25)
    p.add_argument("--n-train-boards", type=int, default=None,
                   help="default: max-steps x boards-per-step, so each board is used once")
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


def build_positions(seeds, args):
    """One training position per seed: board `seed` with 0..--max-revealed of blue's words and,
    separately, 0..--max-revealed of red's words already revealed (always leaving each team at
    least one word), and the --team to move."""
    rng = random.Random(args.seed)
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


def main():
    args = parse_args()
    run_dir = RUNS_DIR / args.run_name
    rollouts_path = run_dir / "rollouts.jsonl"
    metrics_path = run_dir / "metrics.jsonl"

    resume_from = None
    if args.resume:
        # Continue exactly as the run was configured, whatever else was passed this time
        saved = json.loads((run_dir / "config.json").read_text())["args"]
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
    run_dir.mkdir(parents=True, exist_ok=True)
    model_id = MODELS.get(args.model.lower(), args.model)

    completions_per_step = args.boards_per_step * args.generations
    if completions_per_step % args.micro_batch:
        sys.exit("--boards-per-step x --generations must be a multiple of --micro-batch")

    tokenizer = AutoTokenizer.from_pretrained(model_id, padding_side="left")
    model = AutoModelForCausalLM.from_pretrained(model_id, dtype=torch.bfloat16)
    guesser = Guesser(args.guesser)

    # Training boards never overlap the evaluation boards
    n_boards = args.n_train_boards or args.max_steps * args.boards_per_step
    train_seeds = list(range(TRAIN_SEED_START, TRAIN_SEED_START + n_boards))
    assert not set(train_seeds) & set(EVAL_SEEDS)
    positions = build_positions(train_seeds, args)  # same every time for a given --seed

    def board_at(row_seed, row_revealed):
        board = Board(row_seed)
        board.revealed = set(row_revealed)
        return board

    dataset = Dataset.from_list([
        {"prompt": chat_prompt(tokenizer, SYSTEM_PROMPT,
                               board_at(r["seed"], r["revealed"]).view(Team(r["team"]))), **r}
        for r in positions
    ])

    if not args.resume:
        config = {
            "args": vars(args),
            "model_id": model_id,
            "started": time.strftime("%Y-%m-%d %H:%M:%S"),
            "system_prompt": SYSTEM_PROMPT,
            "example_prompt": dataset[0]["prompt"],
            "reward_rule": REWARD_RULE,
            "guesser_model": guesser.model_name,
            "train_seeds": [train_seeds[0], train_seeds[-1]],
            "eval_seeds": [EVAL_SEEDS.start, EVAL_SEEDS.stop - 1],
            "fresh_board_share": sum(not r["revealed"] for r in positions) / len(positions),
            "versions": {
                name: version(name)
                for name in ("torch", "transformers", "trl", "peft", "sentence-transformers")
            },
            "python": platform.python_version(),
        }
        (run_dir / "config.json").write_text(json.dumps(config, indent=2))

    def codenames_reward(completions, seed, team, revealed, completion_ids, trainer_state,
                         log_metric=None, **kwargs):
        """Play every sampled hint on its position, score it and append it to rollouts.jsonl."""
        rewards, invalid, numbers = [], 0, []
        sample_index = {}
        with open(rollouts_path, "a") as f:
            for reply, s, t, rev, ids in zip(completions, seed, team, revealed, completion_ids):
                board = board_at(s, rev)
                r, record = move_reward(board, Team(t), hint_from_reply(reply), guesser)
                rewards.append(r)
                invalid += "error" in record
                if "error" not in record:
                    numbers.append(record["number"])
                key = (s, t, tuple(rev))
                k = sample_index[key] = sample_index.get(key, -1) + 1
                f.write(json.dumps({
                    # The update these hints feed into, numbered like metrics.jsonl and
                    # checkpoint-N (which includes updates 1..N)
                    "step": trainer_state.global_step + 1,
                    "seed": s, "team": t, "sample": k,
                    # words left before this move
                    "blue_left": board.remaining(Team.BLUE), "red_left": board.remaining(Team.RED),
                    "reward": r,
                    "completion_tokens": len(ids),
                    "truncated": len(ids) >= args.max_completion_length,
                    **{key: record[key] for key in
                       ("reply", "hint", "number", "targets", "guesses", "error", "penalty_reveal")
                       if key in record},
                }) + "\n")
        if log_metric is not None:
            log_metric("invalid_rate", invalid / len(completions))
            if numbers:
                log_metric("mean_number", sum(numbers) / len(numbers))
        return rewards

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
    trainer = GRPOTrainer(
        model=model,
        reward_funcs=codenames_reward,
        args=config,
        train_dataset=dataset,
        processing_class=tokenizer,
        peft_config=LoraConfig(
            r=args.lora_r,
            lora_alpha=args.lora_alpha,
            lora_dropout=0.0,
            target_modules="all-linear",
            task_type="CAUSAL_LM",
        ),
        callbacks=[MetricsLogger(metrics_path)],
    )
    trainer.train(resume_from_checkpoint=resume_from)

    final_dir = run_dir / "final"
    trainer.save_model(str(final_dir))
    tokenizer.save_pretrained(str(final_dir))
    print(f"Done. Adapter saved to {final_dir}")


if __name__ == "__main__":
    main()
