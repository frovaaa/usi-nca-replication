"""Prepare blinded six-variant cases or batches locally; collect responses on the server.

No test execution or model calls during prepare. Labels/tests stay in manifest.json
on the Mac. generate needs requests.json and the existing model environment only.
"""
import argparse
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
from pathlib import Path
import random
import re
import time
import traceback

MODEL = "Qwen/Qwen2.5-Coder-7B-Instruct"
REVISION = "c03e6d358207e414f1eca0bb1891e29f1db0e242"
PROMPT = Path(__file__).with_name("review_prompt.txt")


def sha(data):
    return hashlib.sha256(data).hexdigest()


def save(path, value):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n")
    temporary.replace(path)


def prepare(case_path, folder):
    case_bytes = case_path.read_bytes()
    case = json.loads(case_bytes)
    expected = {(state, naming) for state in ("correct", "buggy")
                for naming in ("descriptive", "neutral", "misleading")}
    labels = [(v["state"], v["naming"]) for v in case["variants"]]
    if len(labels) != 6 or set(labels) != expected:
        raise ValueError("Expected exactly the six agreed variants")
    if folder.exists():
        raise ValueError("Prepared folder already exists; preserve frozen inputs")
    template = PROMPT.read_text()
    requests, manifest = [], []
    for variant in case["variants"]:
        code = variant["code"]
        identity = f"{sha(case_bytes)}:{variant['state']}:{variant['naming']}".encode()
        trial_id = sha(identity)[:20]
        messages = [{"role": "user", "content": template.format(
            specification=case["specification"], code=code)}]
        requests.append({"trial_id": trial_id, "messages": messages})
        manifest.append({"trial_id": trial_id, "state": variant["state"],
                         "naming": variant["naming"], "code": code})
    random.Random(20261120).shuffle(requests)
    folder.mkdir(parents=True)
    save(folder / "requests.json", {"schema_version": 1, "requests": requests})
    save(folder / "manifest.json", {"task_id": case["task_id"],
        "case_sha256": sha(case_bytes), "prompt_sha256": sha(template.encode()),
        "request_file_sha256": sha((folder / "requests.json").read_bytes()),
        "order_seed": 20261120, "specification": case["specification"],
        "tests": case["tests"], "bug_mutation": case["bug_mutation"],
        "trials": manifest})
    print(f"Prepared {len(requests)} requests in {folder}")
    print("Only requests.json is model input; keep manifest.json on the Mac.")


def normalize_response(text):
    stripped = text.strip()
    fenced = re.fullmatch(r"```json[ \t]*\r?\n(.*?)\r?\n```", stripped, re.S)
    return (fenced.group(1), True) if fenced else (stripped, False)


def parse_response(text):
    content, _ = normalize_response(text)
    value = json.loads(content)
    if not isinstance(value, dict) or set(value) != {"has_bug", "explanation", "replacement"}:
        raise ValueError("Expected exactly has_bug, explanation and replacement")
    if type(value["has_bug"]) is not bool or not isinstance(value["explanation"], str):
        raise ValueError("Invalid verdict or explanation type")
    patch = value["replacement"]
    if patch is not None and (not isinstance(patch, str) or not patch.strip()):
        raise ValueError("Replacement must be a nonempty string or null")
    # Preserve inconsistent decisions rather than silently repairing their meaning.
    inconsistent = value["has_bug"] != (patch is not None)
    return value, inconsistent


def parse_saved(record):
    if record["status"] == "generated":
        try:
            _, fenced = normalize_response(record["raw_response"])
            record["json_fence_removed"] = fenced
            record["strict_format_compliant"] = not fenced
            record["parsed"], record["inconsistent"] = parse_response(record["raw_response"])
            record["status"] = "parsed"
        except (ValueError, TypeError) as error:
            record.update(status="malformed_response", strict_format_compliant=False,
                          parse_error=str(error))


def collect(args):
    import torch
    from transformers import (AutoModelForCausalLM, AutoTokenizer, GenerationConfig,
                              LogitsProcessor, LogitsProcessorList)

    class CheckScores(LogitsProcessor):
        def __call__(self, input_ids, scores):
            if not torch.isfinite(scores).all().item():
                raise FloatingPointError("Non-finite prediction scores")
            return scores

    request_bytes = args.requests.read_bytes()
    requests = json.loads(request_bytes)["requests"]
    ids = [r["trial_id"] for r in requests]
    if not requests or len(set(ids)) != len(requests):
        raise ValueError("Expected a nonempty bundle of distinct requests")
    if any(not isinstance(trial_id, str) or re.fullmatch(r"[0-9a-f]{20}", trial_id) is None for trial_id in ids):
        raise ValueError("Invalid trial ID")
    if any(set(r) != {"trial_id", "messages"} for r in requests):
        raise ValueError("The server request bundle must not contain labels or tests")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU required")
    args.output.mkdir(parents=True, exist_ok=True)
    config = {"model": MODEL, "model_revision": REVISION, "dtype": "float32",
              "attention": "eager", "do_sample": False, "repetitions": 1,
              "response_parser": "strict_schema_optional_single_json_fence_v1",
              "max_new_tokens": args.max_new_tokens,
              "request_sha256": sha(request_bytes),
              "script_sha256": sha(Path(__file__).read_bytes()),
              "gpu": torch.cuda.get_device_name(0),
              "versions": {p: importlib.metadata.version(p) for p in
                           ("torch", "transformers", "accelerate", "numpy")}}
    config_path = args.output / "config.json"
    if config_path.exists():
        if json.loads(config_path.read_text()) != config:
            raise ValueError("Settings changed; use a new output folder")
    elif list(args.output.glob("response_*.json")):
        raise ValueError("Responses without a configuration; use a fresh folder")
    save(config_path, config)
    pending = []
    for request in requests:
        path = args.output / f"response_{request['trial_id']}.json"
        if not path.exists():
            pending.append(request)
        else:
            previous = json.loads(path.read_text())
            if previous["status"] == "started":
                previous["status"] = "interrupted_generation"
            parse_saved(previous)
            save(path, previous)
    if not pending:
        print("All attempts are already recorded; no model loaded.")
        return
    tokenizer = AutoTokenizer.from_pretrained(MODEL, revision=REVISION)
    model = AutoModelForCausalLM.from_pretrained(MODEL, revision=REVISION,
        torch_dtype=torch.float32, device_map={"": "cuda:0"}, attn_implementation="eager").eval()
    generation = GenerationConfig(max_new_tokens=args.max_new_tokens, do_sample=False,
        eos_token_id=model.generation_config.eos_token_id, pad_token_id=tokenizer.pad_token_id)
    eos = generation.eos_token_id
    eos = eos if isinstance(eos, list) else [eos]
    for request in pending:
        path = args.output / f"response_{request['trial_id']}.json"
        record = {**request, "status": "started",
                  "timestamp_utc": datetime.now(timezone.utc).isoformat()}
        save(path, record)
        started = time.monotonic()
        inputs = output = None
        try:
            inputs = tokenizer.apply_chat_template(request["messages"],
                add_generation_prompt=True, return_tensors="pt").to("cuda:0")
            torch.cuda.reset_peak_memory_stats()
            with torch.inference_mode():
                output = model.generate(input_ids=inputs, attention_mask=torch.ones_like(inputs),
                    generation_config=generation, logits_processor=LogitsProcessorList([CheckScores()]))
            tokens = output[0, inputs.shape[1]:].tolist()
            record.update(raw_response=tokenizer.decode(tokens, skip_special_tokens=True),
                status="generated", input_tokens=inputs.shape[1], output_tokens=len(tokens),
                peak_allocated_gpu_mib=torch.cuda.max_memory_allocated()/1024**2,
                peak_reserved_gpu_mib=torch.cuda.max_memory_reserved()/1024**2)
            if len(tokens) >= args.max_new_tokens and tokens[-1] not in eos:
                record["status"] = "truncated"
        except torch.cuda.OutOfMemoryError as error:
            record.update(status="out_of_memory", error=str(error))
        except FloatingPointError as error:
            record.update(status="numerical_error", error=str(error))
        except Exception:
            record.update(status="generation_error", error=traceback.format_exc(limit=6))
        finally:
            record["generation_seconds"] = round(time.monotonic()-started, 3)
            save(path, record)  # Preserve raw text before parsing or any evaluation.
            del inputs, output
            torch.cuda.empty_cache()
        if record["status"] == "generated":
            parse_saved(record)
            save(path, record)
        print(f"Review {request['trial_id']}: {record['status']}", flush=True)
        if record["status"] == "out_of_memory":
            print("Stopped after GPU memory failure; saved attempts will not be repeated.")
            break



def prepare_batch(cases_path, folder):
    if folder.exists():
        raise ValueError("Prepared folder already exists; preserve frozen inputs")
    paths = sorted(cases_path.glob("case_*/case.json"))
    if not paths:
        raise ValueError("No prepared cases found")
    # Preflight all cases before creating a partial batch.
    source_summary = json.loads((cases_path / "batch_summary.json").read_text())
    expected_cases = {r["case_sha256"] for r in source_summary["cases"] if "case_sha256" in r}
    if {sha(p.read_bytes()) for p in paths} != expected_cases:
        raise ValueError("Case files differ from the saved preparation summary")
    for path in paths:
        audit = json.loads(path.with_name("validation.json").read_text())
        if (audit["status"] != "prepared_structural_and_test_checks_passed" or
                len(audit["correct_tests"]) != 3 or
                not all(r["status"] == "passed" for r in audit["correct_tests"].values()) or
                len(audit["attempts"][-1]["buggy_tests"]) != 3 or
                not all(r["status"] == "assertion_failure" for r in audit["attempts"][-1]["buggy_tests"].values())):
            raise ValueError("Case lacks six validated variants: " + str(path))
    folder.mkdir(parents=True)
    requests, trials, cases = [], [], []
    for path in paths:
        case_folder = folder / path.parent.name
        prepare(path, case_folder)
        manifest = json.loads((case_folder / "manifest.json").read_text())
        requests.extend(json.loads((case_folder / "requests.json").read_text())["requests"])
        cases.append({"task_id": manifest["task_id"], "case_sha256": manifest["case_sha256"],
                      "manifest": str(case_folder.relative_to(folder) / "manifest.json")})
        trials.extend({**t, "task_id": manifest["task_id"], "case_sha256": manifest["case_sha256"]}
                      for t in manifest["trials"])
    if len({r["trial_id"] for r in requests}) != len(requests):
        raise ValueError("Duplicate trial IDs")
    random.Random(20261120).shuffle(requests)
    save(folder / "requests.json", {"schema_version": 1, "requests": requests})
    save(folder / "manifest.json", {"case_count": len(cases), "request_count": len(requests),
        "prompt_sha256": sha(PROMPT.read_bytes()), "order_seed": 20261120,
        "request_file_sha256": sha((folder / "requests.json").read_bytes()),
        "selection": "All automatic structural/test passes; no semantic sample audit, at user request",
        "cases": cases, "trials": trials})
    print(f"Batch ready: {len(cases)} cases, {len(requests)} independent review requests")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    p = commands.add_parser("prepare")
    p.add_argument("--case", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p = commands.add_parser("prepare-batch")
    p.add_argument("--cases", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p = commands.add_parser("generate")
    p.add_argument("--requests", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--max-new-tokens", type=int, default=1024)
    args = parser.parse_args()
    if args.command == "prepare":
        prepare(args.case, args.output)
    elif args.command == "prepare-batch":
        prepare_batch(args.cases, args.output)
    else:
        if args.max_new_tokens <= 0:
            parser.error("Output token limit must be positive")
        collect(args)


if __name__ == "__main__":
    main()
