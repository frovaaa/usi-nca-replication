"""Prepare one local suggestion request; generate once on the server. No code execution."""
import argparse
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
import keyword
from pathlib import Path
import re
import time
import traceback

MODEL = 'Qwen/Qwen2.5-Coder-7B-Instruct'
REVISION = 'c03e6d358207e414f1eca0bb1891e29f1db0e242'


def digest(data):
    return hashlib.sha256(data).hexdigest()


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, indent=2) + '\n')
    temporary.replace(path)



def parse_suggestion(raw):
    text = raw.strip()
    fence = re.fullmatch(r'```json[ \t]*\r?\n(.*?)\r?\n```', text, re.S)
    value = json.loads(fence.group(1) if fence else text)
    if value is None:
        return None, bool(fence)
    if not isinstance(value, dict) or set(value) != {'original', 'descriptive', 'misleading'}:
        raise ValueError('Expected original, descriptive and misleading, or null')
    for name in value.values():
        if not isinstance(name, str) or not name.isidentifier() or keyword.iskeyword(name):
            raise ValueError('Expected Python identifiers, not descriptions')
    if value['descriptive'] == value['misleading']:
        raise ValueError('Descriptive and misleading names must differ')
    return value, bool(fence)


def prepare(args):
    if args.output.exists():
        raise ValueError('Output folder exists; preserve prepared inputs')
    source = args.task.read_bytes()
    task = json.loads(source)
    if task['status'] != 'passed':
        raise ValueError('Starting candidate must pass the supplied suite')
    prompt_path = Path(__file__).with_name('preparation_prompt.txt')
    template = prompt_path.read_text()
    request = {'task_id': task['task_id'], 'messages': [{'role': 'user', 'content':
        template.format(specification=task['prompt'], code=task['code'])}]}
    args.output.mkdir(parents=True)
    save(args.output / 'request.json', request)
    save(args.output / 'manifest.json', {'task_id': task['task_id'],
        'source_sha256': digest(source), 'prompt_sha256': digest(template.encode()),
        'request_sha256': digest((args.output / 'request.json').read_bytes()),
        'specification': task['prompt'], 'code': task['code'], 'tests': task['tests'],
        'status': 'awaiting_suggestion_and_human_review'})
    print('Prepared task', task['task_id'], 'in', args.output)
    print('Only request.json goes to the model; this has not created any variants.')


def generate(args, loaded=None):
    if args.output.exists():
        raise ValueError('Attempt already recorded; do not repeat it automatically')
    request_bytes = args.request.read_bytes()
    request = json.loads(request_bytes)
    if set(request) != {'task_id', 'messages'}:
        raise ValueError('Request must contain only task_id and messages')
    import torch
    from transformers import (AutoTokenizer, AutoModelForCausalLM, GenerationConfig,
                              LogitsProcessor, LogitsProcessorList)
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA GPU required')

    class CheckScores(LogitsProcessor):
        def __call__(self, input_ids, scores):
            if not torch.isfinite(scores).all().item():
                raise FloatingPointError('Non-finite prediction scores')
            return scores

    record = {**request, 'status': 'started',
        'timestamp_utc': datetime.now(timezone.utc).isoformat(),
        'config': {'model': MODEL, 'revision': REVISION, 'dtype': 'float32',
            'attention': 'eager', 'do_sample': False, 'max_new_tokens': 1024,
            'suggestion_schema': 'one_variable_three_names_v3',
            'request_sha256': digest(request_bytes),
            'script_sha256': digest(Path(__file__).read_bytes()),
            'gpu': torch.cuda.get_device_name(0),
            'versions': {p: importlib.metadata.version(p) for p in
                         ('torch', 'transformers', 'accelerate', 'numpy')}}}
    save(args.output, record)
    try:
        if loaded is None:
            tokenizer = AutoTokenizer.from_pretrained(MODEL, revision=REVISION)
            model = AutoModelForCausalLM.from_pretrained(MODEL, revision=REVISION,
                torch_dtype=torch.float32, device_map={'': 'cuda:0'}, attn_implementation='eager').eval()
        else:
            tokenizer, model = loaded
        inputs = tokenizer.apply_chat_template(request['messages'],
            add_generation_prompt=True, return_tensors='pt').to('cuda:0')
        config = GenerationConfig(max_new_tokens=1024, do_sample=False,
            eos_token_id=model.generation_config.eos_token_id, pad_token_id=tokenizer.pad_token_id)
        started = time.monotonic()
        with torch.inference_mode():
            output = model.generate(input_ids=inputs, attention_mask=torch.ones_like(inputs),
                generation_config=config, logits_processor=LogitsProcessorList([CheckScores()]))
        tokens = output[0, inputs.shape[1]:].tolist()
        eos = config.eos_token_id
        eos = eos if isinstance(eos, list) else [eos]
        record.update(raw_response=tokenizer.decode(tokens, skip_special_tokens=True),
            status='truncated' if len(tokens) >= 1024 and tokens[-1] not in eos else 'generated',
            input_tokens=inputs.shape[1], output_tokens=len(tokens),
            generation_seconds=round(time.monotonic() - started, 3))
        save(args.output, record)  # Raw text is persisted before schema parsing.
        if record['status'] == 'generated':
            try:
                record['suggestion'], record['json_fence_removed'] = parse_suggestion(record['raw_response'])
                record['status'] = 'suggestion_parsed_awaiting_review'
            except (ValueError, TypeError) as error:
                record.update(status='malformed_response', parse_error=str(error))
    except Exception:
        record.update(status='generation_error', error=traceback.format_exc(limit=6))
    save(args.output, record)
    print(record['status'])


def prepare_batch(args):
    from types import SimpleNamespace
    from prepare_variants import eligible
    if args.output.exists() or args.limit < 1:
        raise ValueError('Use a fresh folder and positive limit')
    args.output.mkdir(parents=True)
    requests, screening = [], []
    for path in sorted(args.source.glob('task_*.json')):
        task = json.loads(path.read_text())
        if task['status'] != 'passed' or task['task_id'] <= args.after:
            continue
        try:
            _, _, local = eligible(task['code'])
            if not local:
                raise ValueError('No eligible local variables')
        except (ValueError, SyntaxError) as error:
            screening.append({'task_id': task['task_id'], 'status': 'skipped', 'reason': str(error)})
            continue
        folder = args.output / ('task_' + str(task['task_id']).zfill(4))
        prepare(SimpleNamespace(task=path, output=folder))
        requests.append(json.loads((folder/'request.json').read_text()))
        screening.append({'task_id': task['task_id'], 'status': 'name_request_prepared'})
        if len(requests) >= args.limit:
            break
    save(args.output/'batch_requests.json', {'requests': requests})
    save(args.output/'screening.json', {'after_task_id': args.after,
        'selection': 'passing tasks in ID order; conservative scope screening; no reviewer outcomes',
        'screened': screening})
    print('Prepared', len(requests), 'requests. Copy only batch_requests.json to the server.')


def generate_batch(args):
    from types import SimpleNamespace
    requests = json.loads(args.requests.read_text())['requests']
    if not requests:
        raise ValueError('Empty request bundle')
    ids = [r['task_id'] for r in requests]
    if any(type(i) is not int or i < 0 for i in ids) or len(ids) != len(set(ids)):
        raise ValueError('Expected distinct nonnegative task IDs')
    for request in requests:
        if set(request) != {'task_id', 'messages'}:
            raise ValueError('Bundle must contain only model input')
    args.output.mkdir(parents=True, exist_ok=True)
    pending = []
    for request in requests:
        folder = args.output / ('task_' + str(request['task_id']).zfill(4))
        folder.mkdir(exist_ok=True)
        request_path = folder/'request.json'
        data = (json.dumps(request, indent=2) + '\n').encode()
        if request_path.exists() and request_path.read_bytes() != data:
            raise ValueError('Changed request; use a fresh output folder')
        response_path = folder/'response.json'
        if response_path.exists():
            previous = json.loads(response_path.read_text())
            if (previous['config']['request_sha256'] != digest(data) or
                    previous['config']['script_sha256'] != digest(Path(__file__).read_bytes())):
                raise ValueError('Existing attempt uses different inputs/script; use a new folder')
            print('Task', request['task_id'], 'already recorded:', previous['status'])
            continue
        request_path.write_bytes(data)
        pending.append(SimpleNamespace(request=request_path, output=response_path))
    if not pending:
        print('No pending requests; model not loaded.')
        return
    import torch
    from transformers import AutoTokenizer, AutoModelForCausalLM
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA GPU required')
    tokenizer = AutoTokenizer.from_pretrained(MODEL, revision=REVISION)
    model = AutoModelForCausalLM.from_pretrained(MODEL, revision=REVISION,
        torch_dtype=torch.float32, device_map={'': 'cuda:0'}, attn_implementation='eager').eval()
    for item in pending:
        generate(item, loaded=(tokenizer, model))
        torch.cuda.empty_cache()
        if json.loads(item.output.read_text())['status'] == 'generation_error':
            print('Stopped after generation error; no automatic retry.')
            break


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    p = commands.add_parser('prepare')
    p.add_argument('--task', required=True, type=Path)
    p.add_argument('--output', required=True, type=Path)
    p = commands.add_parser('generate')
    p.add_argument('--request', required=True, type=Path)
    p.add_argument('--output', required=True, type=Path)
    p = commands.add_parser('prepare-batch')
    p.add_argument('--source', required=True, type=Path)
    p.add_argument('--after', required=True, type=int)
    p.add_argument('--limit', type=int, default=5)
    p.add_argument('--output', required=True, type=Path)
    p = commands.add_parser('generate-batch')
    p.add_argument('--requests', required=True, type=Path)
    p.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    {'prepare': prepare, 'generate': generate,
     'prepare-batch': prepare_batch, 'generate-batch': generate_batch}[args.command](args)


if __name__ == '__main__':
    main()
