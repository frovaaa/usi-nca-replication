"""One candidate per McEval Hard Python task; save it, then test in Docker.

generate: run sequentially on the server GPU and save every response.
Test the downloaded responses separately on the Mac; generation needs no Docker.
test: evaluate saved responses without loading or calling a model.
"""
import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
from pathlib import Path
import re
import subprocess
import tempfile
import time
import traceback
import uuid

DATASET = "Devy1/mceval-hard"
DATASET_REVISION = "cd68f995c9fe6635642eb1fa80cee4ae8c2b5052"
MODEL = "Qwen/Qwen2.5-Coder-7B-Instruct"
MODEL_REVISION = "c03e6d358207e414f1eca0bb1891e29f1db0e242"
INSTRUCTION = ("Complete the following Python function.\n"
               "Return the complete Python code, including imports, without explanations.\n\n")


def save(path, value):
    """Atomic replacement: an interrupted write cannot corrupt the previous file."""
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n")
    temporary.replace(path)


def extract_code(response):
    """Accept a complete fenced module or plain source; never repair code."""
    fenced = re.fullmatch(r"\s*```(?:python|py)?[ \t]*\n(.*?)\n```\s*", response, re.S)
    if fenced and "```" not in fenced.group(1):
        return fenced.group(1) + "\n"
    if "```" in response or not response.strip():
        raise ValueError("Expected one complete code block or plain Python source")
    return response.strip() + "\n"


def resolve_image(image):
    result = subprocess.run(["docker", "image", "inspect", image, "--format", "{{.Id}}"],
                            check=True, capture_output=True, text=True)
    subprocess.run(["docker", "info"], check=True, capture_output=True)
    return result.stdout.strip()


def test_code(code, tests, image, timeout):
    """No GPU, network, credentials, host mounts or writable root filesystem."""
    marker = "NCA_RESULT_" + uuid.uuid4().hex
    # The supervisor reports successful completion, not merely exit code zero.
    supervisor = f"""
import json, traceback
try:
    candidate = compile({code!r}, 'candidate.py', 'exec')
    suite = compile({tests!r}, 'supplied_tests.py', 'exec')
    scope = {{'__name__': 'candidate'}}
    exec(candidate, scope)
    exec(suite, scope)
    result = {{'status': 'passed'}}
except BaseException as error:
    if isinstance(error, SyntaxError): status = 'syntax_error'
    elif isinstance(error, AssertionError): status = 'assertion_failure'
    elif isinstance(error, ModuleNotFoundError): status = 'dependency_error'
    else: status = 'runtime_error'
    result = {{'status': status, 'error_type': type(error).__name__,
              'traceback': traceback.format_exc(limit=8)}}
print("\\n" + {marker!r} + json.dumps(result), flush=True)
"""
    name = "nca-prep-" + uuid.uuid4().hex
    command = ["docker", "run", "--rm", "-i", "--name", name,
               "--network", "none", "--read-only", "--cap-drop", "ALL",
               "--security-opt", "no-new-privileges", "--user", "65534:65534",
               "--memory", "512m", "--cpus", "1", "--pids-limit", "32",
               "--tmpfs", "/tmp:rw,noexec,nosuid,size=16m", image, "python", "-I", "-"]
    started = time.monotonic()
    # Files avoid accumulating candidate print output in the parent process RAM.
    with tempfile.TemporaryFile() as stdout, tempfile.TemporaryFile() as stderr:
        try:
            process = subprocess.run(command, input=supervisor.encode(), stdout=stdout,
                                     stderr=stderr, timeout=timeout)
        except subprocess.TimeoutExpired:
            subprocess.run(["docker", "rm", "-f", name], capture_output=True, timeout=15)
            return {"status": "timeout", "seconds": round(time.monotonic()-started, 3)}
        for stream in (stdout, stderr):
            stream.seek(0, 2)
            stream.seek(max(0, stream.tell()-16000))
        output = stdout.read().decode(errors="replace")
        errors = stderr.read().decode(errors="replace")
    if process.returncode in (125, 126, 127):
        raise RuntimeError("Docker infrastructure failure: " + errors[-2000:])
    tagged = [line[len(marker):] for line in output.splitlines() if line.startswith(marker)]
    if len(tagged) == 1 and process.returncode == 0:
        result = json.loads(tagged[0])
    else:
        result = {"status": "incomplete_execution", "returncode": process.returncode}
    result.update(seconds=round(time.monotonic()-started, 3),
                  stdout=output.replace(marker, "RESULT:"), stderr=errors)
    return result


def evaluate(record, image, timeout):
    if record["status"] != "generated":
        return
    try:
        record["code"] = extract_code(record["raw_response"])
    except ValueError as error:
        record.update(status="malformed_output", error=str(error))
        return
    result = test_code(record["code"], record["tests"], image, timeout)
    record.update(status=result["status"], test_result=result,
                  test_image=image, test_timeout_seconds=timeout)


def summarize(folder):
    records = [json.loads(p.read_text()) for p in sorted(folder.glob("task_*.json"))]
    counts = dict(sorted(Counter(r["status"] for r in records).items()))
    summary = {"recorded_tasks": len(records), "status_counts": counts,
               "scope": "data preparation; test-suite passing is not proven correctness"}
    save(folder / "summary.json", summary)
    print(json.dumps(summary, indent=2), flush=True)


def generate(args):
    # Imports are lazy: replaying saved candidates needs only Python and Docker.
    import torch
    from datasets import load_dataset
    from transformers import (AutoModelForCausalLM, AutoTokenizer, GenerationConfig,
                              LogitsProcessor, LogitsProcessorList)

    class CheckScores(LogitsProcessor):
        def __call__(self, input_ids, scores):
            if not torch.isfinite(scores).all().item():
                raise FloatingPointError("Non-finite prediction scores; generation invalid")
            return scores

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU required for generation")
    folder = args.output
    folder.mkdir(parents=True, exist_ok=True)
    config = {"dataset": DATASET, "dataset_revision": DATASET_REVISION, "split": "python",
              "model": MODEL, "model_revision": MODEL_REVISION, "dtype": "float32",
              "attention": "eager", "do_sample": False, "attempts_per_task": 1,
              "max_new_tokens": args.max_new_tokens, "instruction": INSTRUCTION,
              "gpu": torch.cuda.get_device_name(0),
              "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
              "versions": {p: importlib.metadata.version(p) for p in
                           ("torch", "transformers", "datasets", "accelerate", "numpy")}}
    config_path = folder / "config.json"
    if not config_path.exists() and list(folder.glob("task_*.json")):
        raise ValueError("Saved/imported records already exist here; use a new generation folder.")
    if config_path.exists() and json.loads(config_path.read_text()) != config:
        raise ValueError("Run settings changed. Preserve this run and choose a new output folder.")
    save(config_path, config)
    dataset = load_dataset(DATASET, split="python", revision=DATASET_REVISION)
    assert len(dataset) == 227 and len(set(dataset["task_id"])) == 227
    rows = list(dataset)[:args.limit]  # First N dataset rows, not N new calls on resume.
    # Never regenerate a recorded attempt, including an interrupted one.
    pending = []
    for row in rows:
        path = folder / f"task_{row['task_id']:04d}.json"
        if not path.exists():
            pending.append(row)
            continue
        record = json.loads(path.read_text())
        if record["status"] == "started":
            record["status"] = "interrupted_generation"
        save(path, record)
    if not pending:
        summarize(folder)
        return
    tokenizer = AutoTokenizer.from_pretrained(MODEL, revision=MODEL_REVISION)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL, revision=MODEL_REVISION, torch_dtype=torch.float32,
        device_map={"": "cuda:0"}, attn_implementation="eager").eval()
    generation = GenerationConfig(max_new_tokens=args.max_new_tokens, do_sample=False,
                                 eos_token_id=model.generation_config.eos_token_id,
                                 pad_token_id=tokenizer.pad_token_id)
    eos_ids = generation.eos_token_id
    eos_ids = eos_ids if isinstance(eos_ids, list) else [eos_ids]
    for row in pending:
        path = folder / f"task_{row['task_id']:04d}.json"
        messages = [{"role": "user", "content": INSTRUCTION + row["prompt"]}]
        record = {**row, "messages": messages, "status": "started",
                  "timestamp_utc": datetime.now(timezone.utc).isoformat()}
        save(path, record)  # A crash must not silently cause a second request.
        started = time.monotonic()
        inputs = output = None
        try:
            inputs = tokenizer.apply_chat_template(messages, add_generation_prompt=True,
                         return_tensors="pt").to("cuda:0")
            torch.cuda.reset_peak_memory_stats()
            with torch.inference_mode():
                output = model.generate(input_ids=inputs, attention_mask=torch.ones_like(inputs),
                    generation_config=generation, logits_processor=LogitsProcessorList([CheckScores()]))
            tokens = output[0, inputs.shape[1]:].tolist()
            record.update(raw_response=tokenizer.decode(tokens, skip_special_tokens=True),
                          input_tokens=inputs.shape[1], output_tokens=len(tokens),
                          peak_allocated_gpu_mib=torch.cuda.max_memory_allocated()/1024**2,
                          peak_reserved_gpu_mib=torch.cuda.max_memory_reserved()/1024**2,
                          status="truncated" if len(tokens)>=args.max_new_tokens and tokens[-1] not in eos_ids else "generated")
        except torch.cuda.OutOfMemoryError as error:
            record.update(status="out_of_memory", error=str(error))
        except FloatingPointError as error:
            record.update(status="numerical_error", error=str(error))
        except Exception:
            record.update(status="generation_error", error=traceback.format_exc(limit=6))
        finally:
            record["generation_seconds"] = round(time.monotonic()-started, 3)
            save(path, record)  # Persist raw output before any test execution.
            del inputs, output
            torch.cuda.empty_cache()
        print(f"Task {row['task_id']}: {record['status']}", flush=True)
        summarize(folder)
        if record["status"] == "out_of_memory":
            print("Stopped after GPU memory failure. This task will not be retried automatically.")
            break


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for command in ("generate", "test"):
        p = commands.add_parser(command)
        p.add_argument("--output", required=True, type=Path)
        if command == "test":
            p.add_argument("--image", default="python:3.12-slim", help="must already be pulled locally")
            p.add_argument("--timeout", default=20, type=int, help="test timeout per task")
        if command == "generate":
            p.add_argument("--limit", type=int, default=1, help="first N tasks; default 1, full set 227")
            p.add_argument("--max-new-tokens", type=int, default=512)
    args = parser.parse_args()
    if getattr(args, "timeout", 1) <= 0 or (args.command == "generate" and
                            (not 1 <= args.limit <= 227 or args.max_new_tokens <= 0)):
        parser.error("Use a positive timeout/token limit and 1-227 tasks")
    if args.command == "generate":
        generate(args)
    else:
        image = resolve_image(args.image)
        if not args.output.is_dir() or not list(args.output.glob("task_*.json")):
            parser.error("No saved task records in this folder")
        evaluation_config = {"image": image, "timeout_seconds": args.timeout,
                             "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
        config_path = args.output / "evaluation_config.json"
        if config_path.exists() and json.loads(config_path.read_text()) != evaluation_config:
            parser.error("Evaluation settings changed; use a fresh copy of the saved results")
        save(config_path, evaluation_config)
        for path in sorted(args.output.glob("task_*.json")):
            record = json.loads(path.read_text())
            evaluate(record, image, args.timeout)
            save(path, record)
            print(f"Task {record['task_id']}: {record['status']}", flush=True)
        summarize(args.output)


if __name__ == "__main__":
    main()
