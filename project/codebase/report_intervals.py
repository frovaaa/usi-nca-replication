"""Task-paired percentile bootstrap for the final report. No model calls."""
import json
import random
from pathlib import Path

root = Path(__file__).resolve().parent / "reviews"
for run in ("full_pool_v1", "luna_full_dec15"):
    paired = {}
    for path in (root / run / "evaluation").glob("result_*.json"):
        trial = json.loads(path.read_text())
        if trial["state"] == "correct" and trial["naming"] in ("descriptive", "misleading"):
            paired.setdefault(trial["task_id"], {})[trial["naming"]] = int(trial["parsed"]["has_bug"])
    assert len(paired) == 46
    differences = [paired[t]["misleading"] - paired[t]["descriptive"] for t in sorted(paired)]
    rng = random.Random(20261215)
    estimates = sorted(sum(rng.choices(differences, k=46)) * 100 / 46 for _ in range(50000))
    print(run, f"{sum(differences)*100/46:+.1f} pp",
          f"percentile interval [{estimates[1250]:+.1f}, {estimates[48749]:+.1f}] pp")
