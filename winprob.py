"""Chance of beating oracle:N from a position, given how our own turns tend to go.

The game is boiled down to counts: our words left (a), theirs (b), and whose move it is.

- The opponent is oracle:N. It never errs, so each of its turns reveals exactly min(N, b) of its
  own words; if that is all of them, it wins.
- Each of our turns is a random draw from an outcome table: (ours revealed, theirs revealed,
  assassin) -> probability. A turn's guesses go on while they are ours and stop at the first
  word that isn't, so a turn reveals k of ours and then at most one other word. An invalid hint
  counts as (0, 1, 0): the opponent gets one of its words revealed.

The table describes how *we* play: training measures it from the model's own recent hints
(OutcomeTable.from_rollouts), and uses a fixed table (--initial-table) before there are enough.

Make an initial table from a past run's rollouts:
    python winprob.py runs/run1_reasonable_guessers --steps 189-213 --out tables/run1_ckpt200.json
"""
import argparse
import json
from collections import Counter
from functools import lru_cache
from pathlib import Path


def turn_outcome(record, team):
    """(ours revealed, theirs revealed, assassin) for one turn record from game.play_turn."""
    if record.get("error"):
        return (0, 1, 0)
    kinds = [kind for _, kind in record.get("guesses") or []]
    other = "red" if team == "blue" else "blue"
    return (sum(k == team for k in kinds), sum(k == other for k in kinds),
            int("assassin" in kinds))


class OutcomeTable:
    def __init__(self, probs):
        """`probs`: {(ours, theirs, assassin): probability}, summing to 1."""
        total = sum(probs.values())
        self.probs = {tuple(k): v / total for k, v in probs.items() if v > 0}

    @classmethod
    def from_counts(cls, counts):
        return cls(dict(counts))

    @classmethod
    def from_rollouts(cls, path, first_step, last_step):
        counts = Counter()
        for line in Path(path).read_text().splitlines():
            row = json.loads(line)
            if first_step <= row["step"] <= last_step:
                counts[tuple(row["outcome"]) if "outcome" in row
                       else turn_outcome(row, row["team"])] += 1
        if not counts:
            raise ValueError(f"no rollouts between steps {first_step} and {last_step} in {path}")
        return cls.from_counts(counts)

    @classmethod
    def load(cls, path):
        data = json.loads(Path(path).read_text())
        return cls({tuple(map(int, k.split(","))): v for k, v in data["probs"].items()})

    def save(self, path, **info):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_text(json.dumps({
            **info, "probs": {",".join(map(str, k)): round(v, 6) for k, v in
                              sorted(self.probs.items(), key=lambda kv: -kv[1])}}, indent=2))

    def summary(self):
        """A few shares worth logging."""
        p = self.probs
        return {
            "p_assassin": sum(v for (k, t, x), v in p.items() if x),
            "p_hit_theirs": sum(v for (k, t, x), v in p.items() if t and not x),
            "p_none": p.get((0, 0, 0), 0.0),
            "p_one": p.get((1, 0, 0), 0.0),
            "p_two_plus": sum(v for (k, t, x), v in p.items() if k >= 2 and not t and not x),
        }


class WinProb:
    """Win chances against oracle:N for one outcome table."""

    def __init__(self, table, opponent_n=1):
        self.table = table
        self.n = opponent_n
        self._ours = lru_cache(maxsize=None)(self._ours_uncached)

    def our_move(self, a, b):
        """Chance we win with `a` of our words left, `b` of theirs, and us to move."""
        return self._ours(a, b)

    def their_move(self, a, b):
        """Chance we win with the opponent to move (e.g. right after our turn)."""
        if a <= 0:
            return 1.0
        if b <= self.n:
            return 0.0  # oracle:N clears the rest this turn
        return self._ours(a, b - self.n)

    def _ours_uncached(self, a, b):
        if a <= 0:
            return 1.0
        if b <= 0:
            return 0.0
        total = 0.0
        for (k, t, x), p in self.table.probs.items():
            if k >= a:
                total += p          # our last word goes before anything else in the turn
            elif x or t >= b:
                continue            # assassin, or we revealed their last word: we lose
            else:
                total += p * self.their_move(a - k, b - t)
        return total


def main():
    p = argparse.ArgumentParser(description="Make an outcome table from a run's rollouts")
    p.add_argument("run_dir")
    p.add_argument("--steps", required=True, help="first-last, inclusive, e.g. 189-213")
    p.add_argument("--out", required=True)
    p.add_argument("--opponent-n", type=int, default=1)
    args = p.parse_args()
    first, last = map(int, args.steps.split("-"))
    table = OutcomeTable.from_rollouts(Path(args.run_dir) / "rollouts.jsonl", first, last)
    table.save(args.out, source=args.run_dir, steps=args.steps)
    wp = WinProb(table, args.opponent_n)
    print(json.dumps({k: round(v, 3) for k, v in table.summary().items()}))
    print(f"vs oracle:{args.opponent_n}: blue at the start {wp.our_move(9, 8):.2f}, "
          f"red at its first move {wp.our_move(8, 8):.2f}")


if __name__ == "__main__":
    main()
