"""Score a spymaster on the held-out boards, sampling several hints per board, all batched.

Usage:
    python eval.py --model 4b                                     # the untrained model
    python eval.py --model 4b --adapter runs/first_try/checkpoint-100
    python eval.py --model 4b --adapter runs/first_try/final --samples 50
    python eval.py --resummarize runs/first_try/eval/*.json      # update saved summaries

Saves every hint (board seed, reply, hint, guesses, reward) to a JSON file, plus a summary:
  with --adapter runs/<name>/<ckpt>:  runs/<name>/eval/<ckpt>_k<samples>_t<temp>.json
  without:                            evals/base_<model>_k<samples>_t<temp>.json
"""
import argparse
import json
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch

from board import EVAL_SEEDS, Board, Team
from guesser import Guesser
from rewards import ASSASSIN_GUESS_REWARD, reward
from spymaster import Spymaster, build_messages

HERE = Path(__file__).parent


def summarize(records, n_samples):
    seeds = sorted({r["seed"] for r in records})
    scores = np.array([[r["reward"] for r in records if r["seed"] == s] for s in seeds])
    rng = np.random.default_rng(0)
    best_of = {}
    for k in sorted({1, 2, 4, 8, 10, 16, 32, n_samples} & set(range(1, n_samples + 1))):
        picks = [[rng.choice(row, k, replace=False).max() for _ in range(200)] for row in scores]
        best_of[k] = round(float(np.mean(picks)), 3)
    return {
        "boards": len(seeds),
        "samples_per_board": n_samples,
        "mean_reward": round(float(scores.mean()), 3),
        # The plain game score (older eval files have only one score)
        "mean_game_reward": round(float(np.mean(
            [r.get("game_reward", r["reward"]) for r in records])), 3),
        # Of the guesses made, the share that were the model's own targets
        "target_precision": round(float(np.mean(
            [g in r["targets"] for r in records if "guesses" in r and "targets" in r
             for g in r["guesses"]] or [np.nan])), 3),
        "mean_best": round(float(scores.max(axis=1).mean()), 3),
        "mean_worst": round(float(scores.min(axis=1).mean()), 3),
        "best_of_k": best_of,
        "legal_rate": round(float(np.mean(["error" not in r for r in records])), 3),
        # Only reaching the assassin gives this reward (guessing stops at the first wrong word)
        "assassin_rate": round(float(np.mean([
            r["reward"] == ASSASSIN_GUESS_REWARD for r in records
        ])), 3),
        "distinct_hints_per_board": round(float(np.mean([
            len({r.get("hint") for r in records if r["seed"] == s}) for s in seeds
        ])), 2),
        # Hint size = the number given with the hint, over legal hints only
        "mean_number": round(float(np.mean(
            [r["number"] for r in records if "error" not in r] or [np.nan]
        )), 3),
        "number_counts": {
            str(n): c for n, c in sorted(Counter(
                r["number"] for r in records if "error" not in r
            ).items())
        },
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="1.7b")
    p.add_argument("--adapter", help="trained LoRA weights, e.g. runs/<name>/checkpoint-100")
    p.add_argument("--boards", type=int, default=len(EVAL_SEEDS))
    p.add_argument("--samples", type=int, default=10, help="hints per board")
    p.add_argument("--temperature", type=float, default=1.0)
    p.add_argument("--top-p", type=float, default=1.0)
    p.add_argument("--max-new-tokens", type=int, default=64)
    p.add_argument("--batch", type=int, default=60, help="sequences generated at once")
    p.add_argument("--out", help="output file (default: see above)")
    p.add_argument(
        "--resummarize", nargs="+", metavar="FILE",
        help="recompute the summary of existing eval files (no generation), then exit",
    )
    args = p.parse_args()

    if args.resummarize:
        for f in args.resummarize:
            result = json.loads(Path(f).read_text())
            result["summary"] = summarize(result["records"], result["settings"]["samples"])
            Path(f).write_text(json.dumps(result, indent=1))
            s = result["summary"]
            print(f"{f}: mean_reward {s['mean_reward']}, game {s['mean_game_reward']}, "
                  f"mean_number {s['mean_number']}")
        return

    if args.out:
        out = Path(args.out)
    elif args.adapter:
        ckpt = Path(args.adapter)
        out = ckpt.parent / "eval" / f"{ckpt.name}_k{args.samples}_t{args.temperature}.json"
    else:
        out = HERE / "evals" / f"base_{args.model}_k{args.samples}_t{args.temperature}.json"
    out.parent.mkdir(parents=True, exist_ok=True)

    spymaster = Spymaster(args.model, adapter=args.adapter)
    tok, model = spymaster.tokenizer, spymaster.model
    tok.padding_side = "left"
    guesser = Guesser()

    seeds = list(EVAL_SEEDS)[: args.boards]
    boards_per_batch = max(1, args.batch // args.samples)
    records = []
    t0 = time.time()
    for start in range(0, len(seeds), boards_per_batch):
        boards = [Board(s) for s in seeds[start:start + boards_per_batch]]
        prompts = [tok.apply_chat_template(build_messages(b, Team.BLUE), tokenize=False,
                                           add_generation_prompt=True, enable_thinking=False)
                   for b in boards]
        enc = tok(prompts, return_tensors="pt", padding=True).to(spymaster.device)
        with torch.no_grad():
            gen = model.generate(**enc, max_new_tokens=args.max_new_tokens, do_sample=True,
                                 temperature=args.temperature, top_p=args.top_p, top_k=0,
                                 num_return_sequences=args.samples)
        replies = tok.batch_decode(gen[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)
        for j, board in enumerate(boards):
            for k in range(args.samples):
                reply = replies[j * args.samples + k]
                r, info = reward(reply, board, Team.BLUE, guesser)
                records.append({"seed": board.seed, "sample": k, "reward": r,
                                "reply": reply, **info})
        print(f"{start + len(boards)}/{len(seeds)} boards, {time.time() - t0:.0f}s", flush=True)

    summary = summarize(records, args.samples)
    result = {
        "model": spymaster.model_name,
        "adapter": args.adapter,
        "settings": vars(args),
        "summary": summary,
        "records": records,
    }
    out.write_text(json.dumps(result, indent=1))
    print(json.dumps(summary, indent=2))
    print(f"saved {out}")


if __name__ == "__main__":
    main()
