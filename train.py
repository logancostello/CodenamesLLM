"""Train the spymaster with GRPO (TRL) and LoRA, saving everything needed to analyze the run later.

Usage:
    python train.py --run-name first_try --model 4b --max-steps 300
    python train.py --run-name first_try --resume      # continue after a crash

Each step samples `--generations` hints for each of `--boards-per-step` training boards,
scores them with the guesser, and does one update. Everything is written to runs/<run-name>/:

    config.json       every setting, the exact prompt, reward values and library versions
    rollouts.jsonl    one line per sampled hint: step, board seed, reply, hint, guesses, reward
                      (step N = hints sampled by the model after N-1 updates, used for update N)
    metrics.jsonl     the trainer's logged numbers (loss, mean reward, KL, ...)
    checkpoint-N/     LoRA weights + optimizer state every --save-every steps (all kept)
    final/            LoRA weights and tokenizer at the end of training
"""
import argparse
import json
import platform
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
from rewards import ASSASSIN_GUESS_REWARD, INVALID_HINT_REWARD, REWARD_RULE, reward
from spymaster import MODELS, SYSTEM_PROMPT, build_messages

RUNS_DIR = Path(__file__).parent / "runs"


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--run-name", required=True)
    p.add_argument("--resume", action="store_true", help="continue from the latest checkpoint")
    p.add_argument("--model", default="1.7b", help=f"one of {', '.join(MODELS)} or a model id")
    p.add_argument("--max-steps", type=int, default=300)
    p.add_argument("--boards-per-step", type=int, default=8)
    p.add_argument("--generations", type=int, default=8, help="hints sampled per board")
    p.add_argument("--micro-batch", type=int, default=16, help="completions per forward/backward")
    p.add_argument("--learning-rate", type=float, default=2e-5)
    p.add_argument("--lora-r", type=int, default=16)
    p.add_argument("--lora-alpha", type=int, default=32)
    p.add_argument("--temperature", type=float, default=1.0)
    p.add_argument("--top-p", type=float, default=1.0)
    p.add_argument("--max-completion-length", type=int, default=64)
    p.add_argument("--beta", type=float, default=0.0, help="KL penalty to the base model")
    p.add_argument("--scale-rewards", default="group", choices=["group", "batch", "none"],
                   help="divide advantages by the std of each board's group, of the whole batch, or not at all")
    p.add_argument("--save-every", type=int, default=25)
    p.add_argument("--n-train-boards", type=int, default=None,
                   help="default: max-steps x boards-per-step, so each board is used once")
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


def prompt_text(tokenizer, board):
    """The exact prompt string game.py and eval.py use, in fast (non-thinking) mode."""
    return tokenizer.apply_chat_template(
        build_messages(board, Team.BLUE),
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )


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
        with open(self.path, "a") as f:
            f.write(json.dumps({"step": state.global_step, "time": time.time(), **(logs or {})}) + "\n")


def main():
    args = parse_args()
    model_id = MODELS.get(args.model.lower(), args.model)
    run_dir = RUNS_DIR / args.run_name
    rollouts_path = run_dir / "rollouts.jsonl"
    metrics_path = run_dir / "metrics.jsonl"

    resume_from = None
    if args.resume:
        # Continue exactly as the run was configured, whatever else was passed this time
        saved = json.loads((run_dir / "config.json").read_text())["args"]
        # (options added since the run started keep their defaults)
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
    model_id = MODELS.get(args.model.lower(), args.model)  # args may have come from config.json

    completions_per_step = args.boards_per_step * args.generations
    if completions_per_step % args.micro_batch:
        sys.exit("--boards-per-step x --generations must be a multiple of --micro-batch")

    tokenizer = AutoTokenizer.from_pretrained(model_id, padding_side="left")
    model = AutoModelForCausalLM.from_pretrained(model_id, dtype=torch.bfloat16)
    guesser = Guesser()

    # Training boards never overlap the evaluation boards
    n_boards = args.n_train_boards or args.max_steps * args.boards_per_step
    train_seeds = list(range(TRAIN_SEED_START, TRAIN_SEED_START + n_boards))
    assert not set(train_seeds) & set(EVAL_SEEDS)
    dataset = Dataset.from_list(
        [{"prompt": prompt_text(tokenizer, Board(s)), "seed": s} for s in train_seeds]
    )

    if not args.resume:
        config = {
            "args": vars(args),
            "model_id": model_id,
            "started": time.strftime("%Y-%m-%d %H:%M:%S"),
            "system_prompt": SYSTEM_PROMPT,
            "example_prompt": dataset[0]["prompt"],
            "invalid_hint_reward": INVALID_HINT_REWARD,
            "assassin_guess_reward": ASSASSIN_GUESS_REWARD,
            "reward_rule": REWARD_RULE,
            "guesser_model": "all-MiniLM-L6-v2",
            "team": "BLUE",
            "train_seeds": [train_seeds[0], train_seeds[-1]],
            "eval_seeds": [EVAL_SEEDS.start, EVAL_SEEDS.stop - 1],
            "versions": {
                name: version(name)
                for name in ("torch", "transformers", "trl", "peft", "sentence-transformers")
            },
            "python": platform.python_version(),
        }
        (run_dir / "config.json").write_text(json.dumps(config, indent=2))

    def codenames_reward(completions, seed, completion_ids, trainer_state, log_metric=None,
                         **kwargs):
        """Score every completion and append it to rollouts.jsonl."""
        rewards, game_rewards = [], []
        sample_index = {}
        with open(rollouts_path, "a") as f:
            for reply, s, ids in zip(completions, seed, completion_ids):
                board = Board(s)
                r, info = reward(reply, board, Team.BLUE, guesser)
                rewards.append(float(r))
                game_rewards.append(info["game_reward"])
                k = sample_index[s] = sample_index.get(s, -1) + 1
                f.write(json.dumps({
                    # The update these hints feed into, numbered like metrics.jsonl and
                    # checkpoint-N (which includes updates 1..N)
                    "step": trainer_state.global_step + 1,
                    "seed": s,
                    "sample": k,
                    "reward": r,
                    "reply": reply,
                    "completion_tokens": len(ids),
                    "truncated": len(ids) >= args.max_completion_length,
                    **info,
                }) + "\n")
        if log_metric is not None:  # the plain game score, next to the training reward
            log_metric("game_reward", sum(game_rewards) / len(game_rewards))
        return rewards

    grad_accum = completions_per_step // args.micro_batch
    config = GRPOConfig(
        output_dir=str(run_dir),
        max_steps=args.max_steps,
        learning_rate=args.learning_rate,
        per_device_train_batch_size=args.micro_batch,
        gradient_accumulation_steps=grad_accum,  # one update per batch of generated hints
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
