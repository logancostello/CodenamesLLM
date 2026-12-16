"""GRPOTrainer that only trains on boards that teach something.

Each step needs --boards-per-step boards. For each candidate position:
  1. Skip it before generating if `keep_position(row)` says no (e.g. the game is already lost).
  2. Generate --generations hints and score them.
  3. If the hints' rewards barely differ (spread < min_group_std), every hint's advantage is ~0
     and the board gives no gradient: drop it and try a fresh position instead.
Refilling stops once max_boards_tried boards have been generated in the step; any shortfall is
padded with the dropped boards so the batch keeps its size (TRL splits it into fixed micro-batches).

Written against TRL 1.19: it relies on _generate_and_score_completions returning
prompt_ids / prompt_mask / completion_ids / completion_mask / advantages / num_items_in_batch,
which holds without vLLM, tools, images, or a reference model (beta=0).
"""
import torch
from trl import GRPOTrainer

KNOWN_KEYS = {"prompt_ids", "prompt_mask", "completion_ids", "completion_mask", "advantages",
              "num_items_in_batch"}


class RefillHooks:
    """What the trainer needs from the training script."""

    def start_step(self, step):
        """Called once per step, before any generation. `step` is the update being prepared."""

    def keep_position(self, row):
        """False to skip a position without generating for it."""
        return True

    def new_positions(self, n):
        """`n` fresh position rows (same columns as the dataset)."""
        raise NotImplementedError

    def take_scored(self):
        """The records the reward function made since the last call, one per completion, in
        order, each with a "reward"."""
        raise NotImplementedError

    def finish_step(self, records):
        """All records of the step, each marked "live": False if its board gave (almost) no
        signal; such boards are only trained on as padding when refilling ran out."""


def _pad_cat(tensors, value, side):
    width = max(t.size(1) for t in tensors)
    padded = []
    for t in tensors:
        fill = t.new_full((t.size(0), width - t.size(1)), value)
        padded.append(torch.cat([fill, t] if side == "left" else [t, fill], dim=1))
    return torch.cat(padded, dim=0)


class RefillGRPOTrainer(GRPOTrainer):
    def __init__(self, *args, hooks, min_group_std=0.02, max_boards_tried=32,
                 max_positions_skipped=2000, **kwargs):
        super().__init__(*args, **kwargs)
        self.hooks = hooks
        self.min_group_std = min_group_std
        self.max_boards_tried = max_boards_tried
        self.max_positions_skipped = max_positions_skipped

    def _merge(self, parts):
        extra = set().union(*parts) - KNOWN_KEYS
        if extra:
            raise RuntimeError(f"RefillGRPOTrainer can't merge these batch fields: {sorted(extra)}")
        pad_id = self.processing_class.pad_token_id
        completion_mask = _pad_cat([p["completion_mask"] for p in parts], 0, "right")
        return {
            "prompt_ids": _pad_cat([p["prompt_ids"] for p in parts], pad_id, "left"),
            "prompt_mask": _pad_cat([p["prompt_mask"] for p in parts], 0, "left"),
            "completion_ids": _pad_cat([p["completion_ids"] for p in parts], pad_id, "right"),
            "completion_mask": completion_mask,
            "advantages": torch.cat([p["advantages"] for p in parts]),
            "num_items_in_batch": completion_mask.sum(),
        }

    def _generate_groups(self, rows, g):
        """Generate and score `rows` (positions); returns [(part, records, spread)] per position."""
        batch = [dict(row) for row in rows for _ in range(g)]
        out = super()._generate_and_score_completions(batch)
        records = self.hooks.take_scored()
        assert len(records) == len(batch), "reward function records don't match the batch"
        groups = []
        for i in range(len(rows)):
            sl = slice(i * g, (i + 1) * g)
            part = {k: v[sl] for k, v in out.items() if k != "num_items_in_batch"}
            recs = records[sl]
            spread = torch.tensor([r["reward"] for r in recs], dtype=torch.float64).std().item()
            groups.append((part, recs, spread))
        return groups

    def _generate_and_score_completions(self, inputs):
        if not self.model.training:
            return super()._generate_and_score_completions(inputs)
        g = self.num_generations
        wanted = len(inputs) // g
        self.hooks.start_step(self.state.global_step + 1)

        queue = [inputs[i * g] for i in range(wanted)]  # the sampler's positions come first
        kept, dropped, all_records = [], [], []
        tried = skipped = rounds = 0
        while len(kept) < wanted and tried < self.max_boards_tried:
            rows = []
            need = min(wanted - len(kept), self.max_boards_tried - tried)
            while len(rows) < need and skipped < self.max_positions_skipped:
                if not queue:
                    queue = self.hooks.new_positions(max(need, 8))
                row = queue.pop(0)
                if self.hooks.keep_position(row):
                    rows.append(row)
                else:
                    skipped += 1
            if not rows:
                break
            rounds += 1
            tried += len(rows)
            for part, recs, spread in self._generate_groups(rows, g):
                live = spread >= self.min_group_std
                (kept if live else dropped).append(part)
                for r in recs:
                    r["live"] = live
                all_records.extend(recs)

        n_live = min(len(kept), wanted)
        parts = kept[:wanted] + dropped[:wanted - n_live]
        if len(parts) < wanted:
            # Nothing left to pad with (every candidate was skipped): fill without the filter
            fill = self.hooks.new_positions(wanted - len(parts))
            for part, recs, _ in self._generate_groups(fill, g):
                parts.append(part)
                for r in recs:
                    r["live"] = False
                all_records.extend(recs)
        self.hooks.finish_step(all_records)

        m = self._metrics["train"]
        m["boards/tried"].append(tried)
        m["boards/live"].append(n_live)
        m["boards/skipped_lost"].append(skipped)
        m["boards/live_share"].append(n_live / wanted)
        m["boards/rounds"].append(rounds)
        return self._merge(parts)
