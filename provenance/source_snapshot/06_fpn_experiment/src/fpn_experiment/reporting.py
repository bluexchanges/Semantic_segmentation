import math
import statistics
from .config import MODES, SEEDS


def _summary(values):
    return dict(n=len(values), mean=statistics.mean(values) if values else None,
                std=statistics.stdev(values) if len(values) > 1 else None)


def summarize(rows):
    indexed = {}
    for row in rows:
        key = row["mode"], int(row["seed"])
        if key in indexed:
            raise ValueError(f"Duplicate mode/seed: {key}")
        if key[0] not in MODES or key[1] not in SEEDS:
            raise ValueError(f"Non-baseline mode/seed: {key}")
        if row["status"] == "completed":
            value = row["test_miou"]
            if value is None or not math.isfinite(value) or not 0 <= value <= 1:
                raise ValueError("Completed run has invalid test mIoU")
        indexed[key] = row
    valid = {k: r["test_miou"] for k, r in indexed.items() if r["status"] == "completed"}
    modes = {mode: _summary([v for (m, _), v in valid.items() if m == mode]) for mode in MODES}
    deltas = {s: valid["full_finetune", s] - valid["head_only", s] for s in SEEDS
              if ("full_finetune", s) in valid and ("head_only", s) in valid}
    return dict(complete=len(valid) == 6, modes=modes,
                paired={**_summary(list(deltas.values())), "deltas": deltas})
