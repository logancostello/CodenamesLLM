"""Play full games between two spymasters. Player 1 is the one being evaluated: the score
is from its side. Player 2 is the opponent. Win rates, win reasons and per-turn stats are
reported for both.

Each held-out board is played twice, once with player 1 as blue (first, 9 words) and once
as red (second, 8 words), so board luck and the first-move advantage cancel out.

Usage:
    python evaluate.py random random                      # sanity check: should average ~0
    python evaluate.py 4b random                          # the untrained model vs random
    python evaluate.py 4b:runs/sixth_try/final 4b         # trained vs untrained
    python evaluate.py 1.7b:runs/first_try/checkpoint-125 random --boards 50
    python evaluate.py --resummarize evals/*.json           # update saved summaries

Player specs: random | 1.7b | 4b | <model>:<adapter path> (| human, though play.py is nicer).
Saves every game, turn by turn, plus a summary to evals/<player1>_vs_<player2>_<n>boards.json.
"""
import argparse
import json
import re
import time
from collections import Counter
from pathlib import Path

import numpy as np
from tqdm import tqdm

from board import EVAL_SEEDS, Board, Team
from game import Game, play_games
from guesser import Guesser
from players import load_player

HERE = Path(__file__).parent


def player_stats(records, which):
    """Per-turn stats for player 1 or 2 (`which`), over every turn it took."""
    mine = lambda r, t: (t["team"] == r["player1_team"]) == (which == 1)
    turns = [t for r in records for t in r["turns"] if mine(r, t)]
    played = [t for t in turns if "error" not in t]
    # Valid hints the game didn't end during (a win can stop a turn early)
    unfinished = [t for r in records for i, t in enumerate(r["turns"])
                  if mine(r, t) and "error" not in t and i < len(r["turns"]) - 1]
    own = lambda t: sum(k == t["team"] for _, k in t["guesses"])
    hit = lambda t, kind: any(k == kind for _, k in t["guesses"])
    opponent = lambda t: any(k not in (t["team"], "bystander", "assassin") for _, k in t["guesses"])
    # The guesser stopped before N guesses on its own: no wrong word ended the turn
    gave_up = lambda t: len(t["guesses"]) < t["number"] and own(t) == len(t["guesses"])
    rate = lambda xs: round(float(np.mean(xs)), 3) if xs else None
    return {
        "turns": len(turns),
        "turns_per_game": round(len(turns) / len(records), 2),
        "invalid_rate": rate(["error" in t for t in turns]),
        "mean_number": rate([t["number"] for t in played]),
        "std_number": round(float(np.std([t["number"] for t in played])), 3) if played else None,
        # Share of valid hints giving each number, like a histogram
        "number_distribution": {
            str(n): round(c / len(played), 3)
            for n, c in sorted(Counter(t["number"] for t in played).items())
        },
        # Own words revealed per turn taken (invalid turns count as 0)
        "own_words_per_turn": rate([own(t) for t in turns]),
        # Of valid hints: every guess was the team's own word
        "all_guesses_right_rate": rate([own(t) == t["number"] for t in played]),
        # Of valid hints, the share where the guesser hit at least one of the team's words, or
        # ended the turn on the other team's word / a bystander / the assassin
        "own_per_hint": rate([own(t) > 0 for t in played]),
        "opponent_per_hint": rate([opponent(t) for t in played]),
        "bystander_per_hint": rate([hit(t, "bystander") for t in played]),
        "assassin_per_hint": rate([hit(t, "assassin") for t in played]),
        # Of valid hints (in turns the game didn't end during): the guesser made fewer than N
        # guesses because no other word clearly fit; and the subset where it guessed nothing
        "guesser_gave_up_per_hint": rate([gave_up(t) for t in unfinished]),
        "no_guesses_per_hint": rate([not t["guesses"] for t in unfinished]),
    }


def summarize(records):
    """Summary of saved game records. Scores are player 1's (player 2's is the negative)."""
    scores = np.array([r["score"] for r in records], float)
    # The two games on a board are the independent unit for the error bar
    per_board = {}
    for r in records:
        per_board.setdefault(r["seed"], []).append(r["score"])
    pairs = np.array([np.mean(v) for v in per_board.values()])
    p1_won = [r["winner"] == r["player1_team"] for r in records]
    p2_won = [r["winner"] is not None and r["winner"] != r["player1_team"] for r in records]
    # Win reasons are from the winner's side: all_words, opponent_revealed_last, or assassin
    # (the loser hit it)
    reasons = lambda won: dict(Counter(r["reason"] for r, w in zip(records, won) if w))
    by_side = lambda side: round(float(np.mean(
        [r["score"] for r in records if r["player1_team"] == side])), 3)
    return {
        "games": len(records),
        "mean_score": round(float(scores.mean()), 3),
        "ci95": round(float(1.96 * pairs.std(ddof=1) / np.sqrt(len(pairs))), 3) if len(pairs) > 1 else None,
        "mean_score_as_blue": by_side("blue"),
        "mean_score_as_red": by_side("red"),
        "player1_win_rate": round(float(np.mean(p1_won)), 3),
        "player2_win_rate": round(float(np.mean(p2_won)), 3),
        "draw_rate": round(float(np.mean([r["winner"] is None for r in records])), 3),
        "player1_wins_by": reasons(p1_won),
        "player2_wins_by": reasons(p2_won),
        # Both players' turns together
        "mean_game_turns": round(float(np.mean([len(r["turns"]) for r in records])), 2),
        "player1": player_stats(records, 1),
        "player2": player_stats(records, 2),
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("player1", nargs="?", help="the player being evaluated")
    p.add_argument("player2", nargs="?", help="its opponent")
    p.add_argument("--boards", type=int, default=250)
    p.add_argument("--words", default=str(HERE / "common_words.txt"), help="word list for the random player")
    p.add_argument("--random-max", type=int, default=3, help="random player's largest number")
    p.add_argument("--temperature", type=float, default=0.7, help="recommended by qwen")
    p.add_argument("--max-turns", type=int, default=50)
    p.add_argument("--guesser", default="combined",
                   help="combined | minilm | qwen | glove | numberbatch | a sentence-transformers id")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out")
    p.add_argument("--resummarize", nargs="+", metavar="FILE",
                   help="recompute the summary of saved eval files (no games played), then exit")
    args = p.parse_args()

    if args.resummarize:
        for f in args.resummarize:
            result = json.loads(Path(f).read_text())
            seconds = result["summary"].get("seconds")
            result["summary"] = {**summarize(result["games"]), "seconds": seconds}
            Path(f).write_text(json.dumps(result, indent=1))
            print(f"updated {f}")
        return
    if not (args.player1 and args.player2):
        p.error("give two players, e.g. `python evaluate.py 4b random`")

    guesser = Guesser(args.guesser)
    load = lambda spec, seed: load_player(spec, seed, args.words, args.random_max, args.temperature,
                                          guesser)
    # The same model on both sides is loaded once; two random players get different seeds
    player = load(args.player1, args.seed)
    opponent = player if args.player2 == args.player1 and args.player1 != "random" \
        else load(args.player2, args.seed + 1)

    games, player_side = [], []
    for s in list(EVAL_SEEDS)[: args.boards]:
        for side in (Team.BLUE, Team.RED):
            games.append(Game(Board(s), {side: player, side.other: opponent}, guesser,
                              max_turns=args.max_turns))
            player_side.append(side)

    t0 = time.time()
    with tqdm(total=len(games), unit="game", desc="Playing") as bar:
        def on_turn(game, turn):
            bar.set_postfix(turns=sum(len(g.turns) for g in games), refresh=False)
            if game.over:
                bar.update(1)
        play_games(games, on_turn=on_turn)
    records = [{"seed": g.board.seed, "player1_team": t.value,
                "winner": g.winner and g.winner.value, "reason": g.reason,
                "score": g.score(t), "turns": g.turns}
               for g, t in zip(games, player_side)]
    summary = {**summarize(records), "seconds": round(time.time() - t0, 1)}

    slug = lambda spec: re.sub(r"[^A-Za-z0-9.]+", "-", spec).strip("-")
    out = Path(args.out) if args.out else (
        HERE / "evals" / f"{slug(args.player1)}_vs_{slug(args.player2)}_{args.boards}boards.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({
        "player1": player.name,
        "player2": opponent.name,
        "settings": vars(args),
        "guesser": guesser.model_name,
        "summary": summary,
        "games": records,
    }, indent=1))
    print(json.dumps(summary, indent=2))
    print(f"saved {out}")


if __name__ == "__main__":
    main()
