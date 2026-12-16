"""Recompute the reported summaries and the line-overlap audit offline."""
import hashlib
import io
import json
from pathlib import Path
import tokenize

from analyse_reviews import summarize

ROOT = Path(__file__).resolve().parent
NAMES = ("descriptive", "neutral", "misleading")


def read(path):
    return json.loads(path.read_bytes())


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_trials(prepared_name, raw_name):
    prepared = ROOT / "reviews" / prepared_name
    raw = ROOT / "runs" / raw_name
    evaluation = prepared / "evaluation"
    manifest = read(prepared / "manifest.json")
    requests = {
        row["trial_id"]: row["messages"]
        for row in read(prepared / "requests.json")["requests"]
    }
    expected = {row["trial_id"]: row for row in manifest["trials"]}
    rows = {r["trial_id"]: r for p in evaluation.glob("result_*.json") if (r := read(p))}
    paths = {p.stem.removeprefix("response_"): p for p in raw.glob("response_*.json")}
    require(len(expected) == 276 and expected.keys() == requests.keys() == rows.keys() == paths.keys(),
            f"Incomplete trial set: {prepared_name}")
    require(digest(prepared / "requests.json") == manifest["request_file_sha256"],
            f"Request file changed: {prepared_name}")
    for trial_id, row in rows.items():
        response = read(paths[trial_id])
        require(response["trial_id"] == trial_id and response["messages"] == requests[trial_id],
                f"Request mismatch: {trial_id}")
        require(row["response_sha256"] == digest(paths[trial_id]), f"Response changed: {trial_id}")
        require(all(row[k] == v for k, v in expected[trial_id].items()),
                f"Manifest mismatch: {trial_id}")
        require(row["raw_status"] == response["status"] and row["parsed"] == response.get("parsed"),
                f"Verdict mismatch: {trial_id}")
    totals = summarize(list(rows.values()))
    saved = read(evaluation / "summary.json")
    for key in ("groups", "raw_status_counts", "paired_descriptive_counts", "total_trials", "task_clusters"):
        require(totals[key] == saved[key], f"Summary mismatch: {prepared_name}/{key}")
    require(totals["task_clusters"] == 46, f"Unexpected task count: {prepared_name}")
    return rows


def identifiers(line):
    tokens = tokenize.generate_tokens(io.StringIO(line.strip() + "\\n").readline)
    found = set()
    try:
        for t in tokens:
            if t.type == tokenize.NAME:
                found.add(t.string)
    except tokenize.TokenError:
        # A physical line can be a continuation, so retain its complete tokens.
        pass
    return found


def overlapping_tasks():
    overlap = set()
    cases = sorted((ROOT / "prepared/names_full_pool_v1").glob("case_*/case.json"))
    require(len(cases) == 46, "Unexpected number of prepared cases")
    for path in cases:
        case = read(path)
        mappings = read(path.with_name("validation.json"))["mappings"]
        variants = {(v["naming"], v["state"]): v["code"].splitlines() for v in case["variants"]}
        hits = []
        for name in NAMES:
            before, after = variants[name, "correct"], variants[name, "buggy"]
            changed = [(a, b) for a, b in zip(before, after) if a != b]
            require(len(before) == len(after) and len(changed) == 1,
                    f"Expected a single-line mutation: {path}")
            a, b = changed[0]
            hits.append(bool(set(mappings[name].values()) & (identifiers(a) | identifiers(b))))
        require(len(set(hits)) == 1, f"Variants disagree on line overlap: {path}")
        if hits[0]:
            overlap.add(case["task_id"])
    require(len(overlap) == 22, "Unexpected number of overlapping tasks")
    return overlap


def main():
    qwen = read_trials("full_pool_v1", "full_pool_review_v1")
    luna = read_trials("luna_full_dec15", "luna_full_dec15")
    require(qwen.keys() == luna.keys(), "Reviewers have different trial sets")
    require(digest(ROOT / "reviews/full_pool_v1/requests.json") ==
            digest(ROOT / "reviews/luna_full_dec15/requests.json"), "Review requests are not identical")
    overlap = overlapping_tasks()
    print("Verified 552 frozen reviews across 46 matched tasks; 22 same-line and 24 separate-line.")
    for label, rows in (("Qwen", qwen), ("Luna", luna)):
        for placement, same in (("same-line", True), ("separate-line", False)):
            results = []
            for name in NAMES:
                subset = [r for r in rows.values() if r["state"] == "buggy" and r["naming"] == name
                          and (r["task_id"] in overlap) == same]
                passing = sum((r["replacement_test_result"] or {}).get("status") == "passed" for r in subset)
                results.append(f"{name} {passing}/{len(subset)}")
            print(f"{label} {placement} test-passing repairs: {', '.join(results)}")


if __name__ == "__main__":
    main()
