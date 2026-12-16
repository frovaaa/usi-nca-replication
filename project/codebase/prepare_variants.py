"""Build six variants from saved name suggestions; no inference or reviewer results.

Neutral names and mutations are deterministic. Output includes every attempted
mutation. A prepared case passes structural/test checks, not a semantic proof.
"""
import argparse
import ast
import builtins
import copy
import hashlib
import json
import keyword
from pathlib import Path
import re
from harness import resolve_image, test_code
from suggest import parse_suggestion

POLICY = 'one_variable_three_names_expanded_mutations_v3'


def sha(data):
    return hashlib.sha256(data).hexdigest()


def save(path, value):
    path.write_text(json.dumps(value, indent=2) + '\n')


def structure(code):
    return ast.dump(ast.parse(code), include_attributes=False)


def edits(code, replacements):
    # AST columns are UTF-8 byte offsets, not character offsets.
    raw = code.encode()
    offsets = [0]
    for line in raw.splitlines(keepends=True):
        offsets.append(offsets[-1] + len(line))
    spans = [(offsets[n.lineno-1]+n.col_offset,
              offsets[n.end_lineno-1]+n.end_col_offset, text.encode())
             for n, text in replacements]
    for start, end, text in sorted(spans, reverse=True):
        raw = raw[:start] + text + raw[end:]
    return raw.decode()


def eligible(code):
    tree = ast.parse(code)
    funcs = [n for n in tree.body if isinstance(n, ast.FunctionDef)]
    if len(funcs) != 1 or any(not isinstance(n, (ast.Import, ast.ImportFrom, ast.FunctionDef))
                               and not (isinstance(n, ast.Expr) and isinstance(n.value, ast.Constant)
                                        and isinstance(n.value.value, str)) for n in tree.body):
        raise ValueError('Initial support requires one function and imports/docstrings only')
    func = funcs[0]
    if func.decorator_list:
        raise ValueError('Decorated function unsupported')
    forbidden = (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Lambda,
                 ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp,
                 ast.Global, ast.Nonlocal, ast.Import, ast.ImportFrom)
    for statement in func.body:
        if any(isinstance(n, forbidden) for n in ast.walk(statement)):
            raise ValueError('Nested scopes, local imports or dynamic bindings unsupported')
    dynamic = {'eval', 'exec', 'locals', 'globals', 'vars', 'dir', 'getattr', 'setattr', '__import__'}
    if any(isinstance(n, ast.Name) and n.id in dynamic for n in ast.walk(tree)):
        raise ValueError('Reflective code unsupported')
    params = {n.arg for n in ast.walk(func.args) if isinstance(n, ast.arg)}
    local = {n.id for n in ast.walk(func) if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store)} - params
    return tree, func, local


def mappings(code, suggestion):
    tree, func, local = eligible(code)
    rows = suggestion.get('renamings')
    if suggestion.get('suitable') is not True or not isinstance(rows, list) or not 1 <= len(rows) <= 2:
        raise ValueError('No suitable semantic-name suggestion')
    if not all(isinstance(r, dict) for r in rows):
        raise ValueError('Invalid name suggestion')
    originals = [r.get('original') for r in rows]
    if not all(isinstance(n, str) and n in local for n in originals) or len(set(originals)) != len(rows):
        raise ValueError('Selected names must be distinct eligible locals')
    occupied = ({n.id for n in ast.walk(tree) if isinstance(n, ast.Name)} |
                {n.arg for n in ast.walk(tree) if isinstance(n, ast.arg)} |
                {func.name} | {a.asname or a.name.split('.')[0] for n in ast.walk(tree)
                               if isinstance(n, (ast.Import, ast.ImportFrom)) for a in n.names}) - set(originals)
    result = {}
    for condition in ('descriptive', 'neutral', 'misleading'):
        names = [('value_' + str(i+1)) if condition == 'neutral' else row.get(condition)
                 for i, row in enumerate(rows)]
        if not all(isinstance(n, str) and n.isidentifier() and not keyword.iskeyword(n)
                   and n not in occupied and n not in vars(builtins) for n in names):
            raise ValueError('Invalid or colliding ' + condition + ' names')
        if len(set(names)) != len(names):
            raise ValueError('Duplicate target names')
        result[condition] = dict(zip(originals, names))
    for original in originals:
        if result['descriptive'][original] == result['misleading'][original]:
            raise ValueError('Descriptive and misleading names must differ')
    return result


def rename(code, mapping):
    _, func, _ = eligible(code)
    selected = [n for n in ast.walk(func) if isinstance(n, ast.Name) and n.id in mapping]
    renamed = edits(code, [(n, mapping[n.id]) for n in selected])
    _, new_func, _ = eligible(renamed)
    inverse = {v: k for k, v in mapping.items()}
    restored = edits(renamed, [(n, inverse[n.id]) for n in ast.walk(new_func)
                               if isinstance(n, ast.Name) and n.id in inverse])
    if structure(restored) != structure(code):
        raise ValueError('Inverse renaming changed structure')
    return renamed


def mutations(code):
    # Fixed ordering: original families, then reversals, arithmetic, range bounds and indices.
    tree, func, local = eligible(code)
    proposals = []
    for node in ast.walk(func):
        if (isinstance(node, ast.AugAssign) and isinstance(node.target, ast.Name)
                and node.target.id in local and isinstance(node.op, ast.Add)
                and isinstance(node.value, ast.Constant) and type(node.value.value) is int
                and node.value.value == 1):
            changed = copy.deepcopy(node); changed.value.value = 2
            proposals.append(('increment_one_to_two', node, changed))
    swaps = {ast.Gt: ast.GtE, ast.GtE: ast.Gt, ast.Lt: ast.LtE,
             ast.LtE: ast.Lt, ast.Eq: ast.NotEq, ast.NotEq: ast.Eq}
    for node in ast.walk(func):
        if isinstance(node, ast.Compare):
            for i, operator in enumerate(node.ops):
                if type(operator) in swaps:
                    changed = copy.deepcopy(node);changed.ops[i] = swaps[type(operator)]()
                    proposals.append(('comparison_boundary', node, changed))
        if (isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
                and node.func.id in ('min', 'max')):
            changed = copy.deepcopy(node);changed.func.id = 'min' if node.func.id == 'max' else 'max'
            proposals.append(('swap_min_max', node, changed))
    reversals = {ast.Gt: ast.Lt, ast.GtE: ast.LtE, ast.Lt: ast.Gt, ast.LtE: ast.GtE}
    arithmetic = {ast.Add: ast.Sub, ast.Sub: ast.Add, ast.Mult: ast.Add,
                  ast.Div: ast.Mult, ast.FloorDiv: ast.Mult}
    for node in ast.walk(func):
        if isinstance(node, ast.Compare):
            for i, operator in enumerate(node.ops):
                if type(operator) in reversals:
                    changed = copy.deepcopy(node); changed.ops[i] = reversals[type(operator)]()
                    proposals.append(('reverse_comparison', node, changed))
        if isinstance(node, (ast.BinOp, ast.AugAssign)) and type(node.op) in arithmetic:
            changed = copy.deepcopy(node); changed.op = arithmetic[type(node.op)]()
            proposals.append(('arithmetic_operator', node, changed))
        if (isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
                and node.func.id == 'range' and 1 <= len(node.args) <= 3 and not node.keywords):
            stop = 0 if len(node.args) == 1 else 1
            for operator in (ast.Add, ast.Sub):
                changed = copy.deepcopy(node)
                changed.args[stop] = ast.BinOp(left=changed.args[stop], op=operator(), right=ast.Constant(value=1))
                ast.fix_missing_locations(changed)
                proposals.append(('range_stop_plus_one' if operator is ast.Add else 'range_stop_minus_one', node, changed))
        if (isinstance(node, ast.Subscript) and isinstance(node.ctx, ast.Load)
                and isinstance(node.slice, ast.Constant) and type(node.slice.value) is int
                and node.slice.value == 0):
            changed = copy.deepcopy(node)
            changed.slice = ast.UnaryOp(op=ast.USub(), operand=ast.Constant(value=1))
            ast.fix_missing_locations(changed)
            proposals.append(('first_to_last_index', node, changed))
    seen = set()
    for rule, node, changed in proposals:
        original = ast.get_source_segment(code, node)
        replacement = ast.unparse(changed)
        if not original or code.count(original) != 1:
            continue
        mutated = edits(code, [(node, replacement)])
        fingerprint = structure(mutated)
        if fingerprint == structure(code) or fingerprint in seen:
            continue
        seen.add(fingerprint)
        yield {'rule': rule, 'original': original, 'replacement': replacement}, mutated


def build(folder, image, limit, responses=None):
    manifest = json.loads((folder/'manifest.json').read_text())
    response_path = (responses / ('task_' + str(manifest['task_id']).zfill(4)) / 'response.json') if responses else folder/'response.json'
    response_bytes = response_path.read_bytes()
    response = json.loads(response_bytes)
    request_bytes = (folder/'request.json').read_bytes()
    request = json.loads(request_bytes)
    if sha(request_bytes) != manifest['request_sha256'] or response['config']['request_sha256'] != sha(request_bytes):
        raise ValueError('Request provenance mismatch')
    if response['messages'] != request['messages'] or response['task_id'] != manifest['task_id']:
        raise ValueError('Response/input mismatch')
    if response['status'] not in ('malformed_response', 'suggestion_parsed_awaiting_review'):
        raise ValueError('Missing, incomplete or truncated suggestion')
    proposal, _ = parse_suggestion(response['raw_response'])
    if proposal is None:
        raise ValueError('Model returned null: no suitable variable')
    suggestion = {'suitable': True, 'renamings': [proposal]}
    code = manifest['code']; tests = manifest['tests']
    mapping = mappings(code, suggestion)
    image = resolve_image(image)  # Validate names before requiring Docker.
    audit = {'task_id': manifest['task_id'], 'policy': POLICY,
             'source_response_sha256': sha(response_bytes), 'original_response_status': response['status'],
             'ignored_suggestion_fields': [], 'renamed_variable_count': 1,
             'semantic_names': suggestion['renamings'], 'mappings': mapping,
             'test_image': image, 'test_runner_sha256': sha(Path(__file__).with_name('harness.py').read_bytes()),
             'timeout_seconds': 20, 'correct_tests': {}, 'attempts': [],
             'semantic_quality': 'LLM-proposed; structural checks do not validate name meaning'}
    correct = {}
    for naming, names in mapping.items():
        correct[naming] = rename(code, names)
        result = test_code(correct[naming], tests, image, 20)
        audit['correct_tests'][naming] = result
        if result['status'] != 'passed':
            audit['status'] = 'rejected_correct_variant_failed';return None, audit
    for index, (mutation, buggy) in enumerate(mutations(code)):
        if index >= limit:
            break
        trial = {'mutation': mutation, 'buggy_tests': {}}
        audit['attempts'].append(trial)
        result = test_code(buggy, tests, image, 20)
        trial['unrenamed_test'] = result
        if result['status'] != 'assertion_failure':
            continue
        variants = [{'state': 'correct', 'naming': n, 'code': c} for n, c in correct.items()]
        for naming, names in mapping.items():
            renamed = rename(buggy, names)
            trial['buggy_tests'][naming] = test_code(renamed, tests, image, 20)
            variants.append({'state': 'buggy', 'naming': naming, 'code': renamed})
        if all(r['status'] == 'assertion_failure' for r in trial['buggy_tests'].values()):
            audit['status'] = 'prepared_structural_and_test_checks_passed'
            return {'task_id': manifest['task_id'], 'specification': manifest['specification'],
                    'tests': tests, 'bug_mutation': mutation, 'variants': variants}, audit
    audit['status'] = 'rejected_no_assertion_killed_mutation'
    return None, audit


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input', type=Path, nargs='+', required=True, help='Folders with manifest/request/response.json')
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--responses', type=Path, help='Optional downloaded batch response root')
    p.add_argument('--image', default='nca-python-tests:numpy1.26.4')
    p.add_argument('--max-mutations', type=int, default=20)
    args = p.parse_args()
    if args.max_mutations < 1 or args.output.exists():
        p.error('Use a positive mutation limit and a fresh output folder')
    image = args.image  # Resolve lazily after suggestion validation; infrastructure errors still stop.
    args.output.mkdir(parents=True)
    for index, folder in enumerate(args.input):
        destination = args.output / ('case_' + str(index).zfill(4));destination.mkdir()
        try:
            case, audit = build(folder, image, args.max_mutations, args.responses)
        except (ValueError, KeyError, TypeError, SyntaxError, FileNotFoundError) as error:
            case, audit = None, {'status': 'rejected_invalid_suggestion_or_source', 'reason': str(error)}
        audit.update(input_folder=str(folder), script_sha256=sha(Path(__file__).read_bytes()),
                     max_mutations=args.max_mutations)
        save(destination/'validation.json', audit)
        if case is not None:
            save(destination/'case.json', case)
        print(folder, audit['status'])


if __name__ == '__main__':
    main()
