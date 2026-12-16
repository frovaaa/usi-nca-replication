"""Run only the frozen 36-trial Luna pilot; no automatic retries."""
import concurrent.futures
import json
import pathlib
import sys
import time
import urllib.error
import urllib.request

from review import parse_saved, save, sha

ROOT = pathlib.Path(__file__).resolve().parent
PREPARED = ROOT / "reviews/second_reviewer_pilot_dec15"
OUTPUT = ROOT / "runs/luna_pilot_dec15"
MODEL, MAX_OUTPUT = "gpt-6-luna", 1024
EXPECTED = "4fbb4b2620a7cdf2c39249feffc911e5af49ff1e479006c63f97e45b74c1f988"
URL = "https://api.openai.com/v1/responses"


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        return None


def preflight():
    request_bytes = (PREPARED / "requests.json").read_bytes()
    assert sha(request_bytes) == EXPECTED
    rows = json.loads(request_bytes)["requests"]
    assert len({r["trial_id"] for r in rows}) == len(rows) == 36
    for row in rows:
        assert len(row["messages"]) == 1 and row["messages"][0]["role"] == "user"
        assert len(row["messages"][0]["content"].encode()) < 10_000
    # Conservative reservation: one token per UTF-8 byte plus framing,
    # standard published uncached rates with a 10% premium margin, no retries.
    worst = len(rows) * 1.1 * ((10_000 + 256) * .10 + MAX_OUTPUT * .50) / 1e6
    assert worst < 1
    return rows, worst


def collect(row, key):
    trial = row["trial_id"]
    target = OUTPUT / f"response_{trial}.json"
    if target.exists():
        return json.loads(target.read_text())["status"]
    record = dict(row, status="started")
    save(target, record)
    started = time.monotonic()
    body = dict(model=MODEL, input=row["messages"], reasoning={"effort": "none"},
                max_output_tokens=MAX_OUTPUT, store=False, service_tier="default")
    request = urllib.request.Request(URL, data=json.dumps(body).encode(),
                                     headers={"Authorization": "Bearer " + key,
                                              "Content-Type": "application/json"})
    try:
        with urllib.request.build_opener(NoRedirect()).open(request, timeout=80) as response:
            data = json.load(response)
            record["request_id"] = response.headers.get("x-request-id")
        segments = [p["text"] for item in data.get("output", []) if item["type"] == "message"
                    for p in item["content"] if p["type"] == "output_text"]
        record.update(status="generated" if data["status"] == "completed" else data["status"],
                      raw_response="".join(segments), response_id=data["id"],
                      response_model=data["model"], usage=data.get("usage"),
                      incomplete_details=data.get("incomplete_details"),
                      service_tier=data.get("service_tier"))
        parse_saved(record)
    except urllib.error.HTTPError as exc:
        record.update(status="http_error", http_status=exc.code,
                      request_id=exc.headers.get("x-request-id"))
        try:
            record["error_code"] = json.load(exc).get("error", {}).get("code")
        except (ValueError, TypeError):
            pass
    except Exception as exc:
        record.update(status="request_error", error_type=type(exc).__name__)
    record["seconds"] = round(time.monotonic() - started, 3)
    save(target, record)
    return record["status"]


def main():
    rows, worst = preflight()
    print(f"36 matched requests, budget reservation ${worst:.3f}", flush=True)
    if sys.argv[1:] == ["--dry-run"]:
        return
    assert not sys.argv[1:]
    keys = [line.split("=", 1)[1].strip().strip('"\'') for line in
            (ROOT / ".env").read_text().splitlines()
            if line.strip().startswith("OPENAI_API_KEY=")]
    assert len(keys) == 1 and keys[0]
    digest = sha(pathlib.Path(__file__).read_bytes())
    config = dict(request_sha256=EXPECTED, script_sha256=digest, model=MODEL,
                  reasoning_effort="none", max_output_tokens=MAX_OUTPUT,
                  service_tier="default", retry_count=0, budget_usd=1,
                  budget_reservation_usd=worst)
    plan = dict(collector_sha256=digest, scope="36 frozen GPT-6 Luna pilot trials")
    OUTPUT.mkdir(parents=True, exist_ok=True)
    for path, value in ((OUTPUT / "config.json", config), (PREPARED / "run_plan.json", plan)):
        if path.exists():
            assert json.loads(path.read_text()) == value, f"Settings changed: {path.name}"
        else:
            save(path, value)
    first = collect(rows[0], keys[0])
    print("First request:", first, flush=True)
    if first != "parsed":
        sys.exit("First request did not parse; stopping before the batch.")
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        for i, result in enumerate(pool.map(lambda row: collect(row, keys[0]), rows[1:]), 2):
            print(f"{i}/36 {result}", flush=True)


if __name__ == "__main__":
    main()
