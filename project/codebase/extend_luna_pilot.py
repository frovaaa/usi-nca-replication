"""Extend the frozen pilot to exactly the original 276 Qwen trials."""
import concurrent.futures
import json
import pathlib
import shutil
import sys

import collect_luna_pilot as pilot
from review import save, sha

root = pilot.ROOT
src = root / "reviews/full_pool_v1"
dst = root / "reviews/luna_full_dec15"
out = root / "runs/luna_full_dec15"
pilot_out = pilot.OUTPUT


def main():
    manifest = json.loads((src / "manifest.json").read_bytes())
    payload = (src / "requests.json").read_bytes()
    assert sha(payload) == manifest["request_file_sha256"]
    requests = json.loads(payload)["requests"]
    assert len(requests) == len({r["trial_id"] for r in requests}) == 276
    pilot_rows, _ = pilot.preflight()
    ids = {r["trial_id"] for r in pilot_rows}
    by_id = {r["trial_id"]:r for r in requests}
    for row in pilot_rows:
        assert by_id[row["trial_id"]] == row
        record = json.loads((pilot_out / f'response_{row["trial_id"]}.json').read_bytes())
        assert record["messages"] == row["messages"] and record["status"] == "parsed"
    pconf = json.loads((pilot_out / "config.json").read_bytes())
    assert pconf["script_sha256"] == sha(pathlib.Path(pilot.__file__).read_bytes())
    todo = [r for r in requests if r["trial_id"] not in ids]
    assert len(todo) == 240
    assert all(len(r["messages"]) == 1 and len(r["messages"][0]["content"].encode()) < 10_000
               for r in todo)
    worst = len(todo) * 1.1 * ((10_000 + 256) * .10 + pilot.MAX_OUTPUT * .50) / 1e6
    print(f"36 reused, 240 remaining, conservative incremental bound ${worst:.3f}", flush=True)
    if sys.argv[1:] == ["--dry-run"]:
        return
    assert not sys.argv[1:]
    digest = sha(pathlib.Path(__file__).read_bytes())
    out.mkdir(exist_ok=True)
    dst.mkdir(exist_ok=True)
    for rel in ["manifest.json", "requests.json", *(c["manifest"] for c in manifest["cases"])]:
        target = dst / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        if not target.exists():
            shutil.copyfile(src / rel, target)
        assert target.read_bytes() == (src / rel).read_bytes()
    for trial in ids:
        name = f"response_{trial}.json"
        dest = out / name
        if not dest.exists():
            shutil.copyfile(pilot_out / name, dest)
        assert dest.read_bytes() == (pilot_out / name).read_bytes()
    save(dst / "run_plan.json", dict(collector_sha256=digest, reused_pilot_trials=36))
    save(out / "config.json", {**pconf, "request_sha256": sha(payload),
         "script_sha256": digest, "pilot_collector_sha256": pconf["script_sha256"],
         "pilot_request_sha256": pconf["request_sha256"], "reuse_count": 36,
         "incremental_budget_reservation_usd": worst})
    keys = [ln.split("=",1)[1].strip().strip('"\'') for ln in (root/".env").read_text().splitlines()
            if ln.strip().startswith("OPENAI_API_KEY=")]
    assert len(keys) == 1 and keys[0]
    pilot.OUTPUT = out
    failures = 0
    # Bound each wave so a provider error does not enqueue the whole dataset.
    with concurrent.futures.ThreadPoolExecutor(max_workers=6) as pool:
        for offset in range(0, len(todo), 12):
            wave = list(pool.map(lambda row:pilot.collect(row, keys[0]), todo[offset:offset+12]))
            errors = sum(s in ("http_error", "request_error", "started") for s in wave)
            failures += errors
            print(f"{offset+len(wave)}/240 new; API errors: {failures}", flush=True)
            if errors:
                sys.exit("Stopped after a provider or transport error; check the saved status.")


if __name__ == "__main__":
    main()
