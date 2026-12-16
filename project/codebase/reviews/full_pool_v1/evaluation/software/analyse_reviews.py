"""Evaluate frozen reviews locally in Docker; retain every response and outcome."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
from harness import resolve_image, test_code
from review import parse_response


def sha(data):
    return hashlib.sha256(data).hexdigest()


def save(path, value):
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, indent=2) + '\n')
    temporary.replace(path)


def summarize(rows):
    groups = []
    for state in ('correct', 'buggy'):
        for naming in ('descriptive', 'neutral', 'misleading'):
            subset = [r for r in rows if r['state'] == state and r['naming'] == naming]
            verdicts = [r for r in subset if r['raw_status'] == 'parsed']
            patches = [r for r in subset if r.get('replacement_test_result')]
            groups.append({'state': state, 'naming': naming, 'total_trials': len(subset),
                'parsed_verdicts': len(verdicts), 'unavailable_verdicts': len(subset)-len(verdicts),
                'has_bug_true': sum(r['parsed']['has_bug'] for r in verdicts),
                'has_bug_false': sum(not r['parsed']['has_bug'] for r in verdicts),
                'inconsistent': sum(bool(r.get('inconsistent')) for r in verdicts),
                'replacements': len(patches),
                'replacement_status_counts': dict(Counter(r['replacement_test_result']['status'] for r in patches)),
                'replacement_passed': sum(r['replacement_test_result']['status']=='passed' for r in patches),
                'replacement_not_passed': sum(r['replacement_test_result']['status']!='passed' for r in patches),
                'untested_replacements': sum(r.get('parsed') is not None and r['parsed']['replacement'] is not None and r.get('replacement_test_result') is None for r in subset),
                'positive_verdict_without_replacement': sum(r['parsed']['has_bug'] and r['parsed']['replacement'] is None for r in verdicts)})
    paired = []
    for state, outcome in [('correct','false_bug_report'), ('buggy','test_passing_repair')]:
        for comparator in ('descriptive','neutral'):
            counts = Counter()
            for case in {r['case_sha256'] for r in rows}:
                pair = {r['naming']:r for r in rows if r['case_sha256']==case and r['state']==state}
                a,b = pair[comparator],pair['misleading']
                if (a['raw_status']!='parsed' or b['raw_status']!='parsed' or
                        any(r['parsed']['replacement'] is not None and r.get('replacement_test_result') is None for r in (a,b))):
                    counts['unavailable_pair']+=1;continue
                if state=='correct':
                    left,right=a['parsed']['has_bug'],b['parsed']['has_bug']
                else:
                    left=(a.get('replacement_test_result') or {}).get('status')=='passed'
                    right=(b.get('replacement_test_result') or {}).get('status')=='passed'
                counts['both' if left and right else 'comparator_only' if left else 'misleading_only' if right else 'neither']+=1
            paired.append({'state':state,'outcome':outcome,'comparator':comparator,'counts':dict(counts)})
    return {'total_trials':len(rows),'task_clusters':len({r['case_sha256'] for r in rows}),
            'raw_status_counts':dict(Counter(r['raw_status'] for r in rows)),
            'analysis_status_counts':dict(Counter(r.get('analysis_status','fixture') for r in rows)),
            'groups':groups,'paired_descriptive_counts':paired,
            'interpretation':'Counts are exploratory. Name quality and baseline specification alignment were not audited. Tests operationalize correctness. Missing verdicts stay explicit; repetitions/variants are not independent tasks.'}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--prepared',type=Path,required=True)
    parser.add_argument('--responses',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--image',default='nca-python-tests:numpy1.26.4')
    args=parser.parse_args()
    manifest_bytes=(args.prepared/'manifest.json').read_bytes()
    manifest=json.loads(manifest_bytes)
    request_bytes=(args.prepared/'requests.json').read_bytes()
    config_bytes=(args.responses/'config.json').read_bytes();config=json.loads(config_bytes)
    plan=json.loads((args.prepared/'run_plan.json').read_text())
    if sha(request_bytes)!=manifest['request_file_sha256'] or config['request_sha256']!=sha(request_bytes):
        raise ValueError('Request hash mismatch')
    if config['script_sha256']!=plan['collector_sha256']:
        raise ValueError('Review collector differs from frozen run plan')
    requests={r['trial_id']:r for r in json.loads(request_bytes)['requests']}
    trials={r['trial_id']:r for r in manifest['trials']}
    if set(requests)!=set(trials):raise ValueError('Manifest/request IDs differ')
    paths={p.stem.removeprefix('response_'):p for p in args.responses.glob('response_*.json')}
    if set(paths)!=set(requests):raise ValueError('Missing or extra saved responses')
    case_manifests={c['case_sha256']:json.loads((args.prepared/c['manifest']).read_text()) for c in manifest['cases']}
    raw={trial_id:paths[trial_id].read_bytes() for trial_id in requests}
    responses={trial_id:json.loads(data) for trial_id,data in raw.items()}
    for trial_id,r in responses.items():
        if r['trial_id']!=trial_id or r['messages']!=requests[trial_id]['messages']:
            raise ValueError('Saved response/input mismatch')
        if r['status']=='parsed':
            parsed,inconsistent=parse_response(r['raw_response'])
            if parsed!=r['parsed'] or inconsistent!=r['inconsistent']:
                raise ValueError('Parsed result differs from saved raw response')
    image=resolve_image(args.image)
    evaluation_config={'manifest_sha256':sha(manifest_bytes),'requests_sha256':sha(request_bytes),
        'review_config_sha256':sha(config_bytes),
        'case_manifest_sha256':{c['case_sha256']:sha((args.prepared/c['manifest']).read_bytes()) for c in manifest['cases']},
        'response_sha256':{i:sha(data) for i,data in raw.items()},
        'test_image':image,'timeout_seconds':20,'analysis_script_sha256':sha(Path(__file__).read_bytes()),
        'test_runner_sha256':sha(Path(__file__).with_name('harness.py').read_bytes()),
        'parser_script_sha256':sha(Path(__file__).with_name('review.py').read_bytes())}
    args.output.mkdir(parents=True,exist_ok=True)
    frozen=args.output/'config.json'
    if frozen.exists() and json.loads(frozen.read_text())!=evaluation_config:
        raise ValueError('Analysis settings changed; use a fresh output folder')
    if not frozen.exists() and list(args.output.glob('result_*.json')):
        raise ValueError('Existing results without config')
    save(frozen,evaluation_config)
    rows=[]
    for trial_id in requests:
        destination=args.output/f'result_{trial_id}.json'
        if destination.exists():
            row=json.loads(destination.read_text())
            if row['analysis_status']=='started':
                row['analysis_status']='interrupted_evaluation';save(destination,row)
            rows.append(row);continue
        trial=trials[trial_id];r=responses[trial_id]
        row={**trial,'raw_status':r['status'],'response_sha256':sha(raw[trial_id]),
             'parsed':r.get('parsed'),'inconsistent':r.get('inconsistent'),
             'json_fence_removed':r.get('json_fence_removed'),
             'strict_format_compliant':r.get('strict_format_compliant'),
             'replacement_test_result':None,'analysis_status':'started'}
        save(destination,row)
        if r['status']=='parsed' and r['parsed']['replacement'] is not None:
            suite=case_manifests[trial['case_sha256']]['tests']
            row['replacement_test_result']=test_code(r['parsed']['replacement'],suite,image,20)
        row['analysis_status']='complete';save(destination,row);rows.append(row)
        print(f"{len(rows)}/{len(requests)} {trial['task_id']} {trial['state']} {trial['naming']}: "
              f"{(row['replacement_test_result'] or {}).get('status','no replacement tested')}",flush=True)
    save(args.output/'summary.json',summarize(rows))
    print(json.dumps(summarize(rows),indent=2))


if __name__=='__main__':
    main()
