import hashlib,json,math,statistics
from collections import Counter
from pathlib import Path

def j(p):return json.loads(Path(p).read_bytes())
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
root=Path('reviews')
q=root/'full_pool_v1'
l=root/'luna_full_dec15'
evalq=q/'evaluation'
evall=l/'evaluation'
raw=Path('runs/luna_full_dec15')
pilotraw=Path('runs/luna_pilot_dec15')
qr={r['trial_id']:r for p in evalq.glob('result_*.json') if (r:=j(p))}
lr={r['trial_id']:r for p in evall.glob('result_*.json') if (r:=j(p))}
assert len(qr)==276 and lr.keys()==qr.keys()
for k in qr:
 assert all(qr[k][f]==lr[k][f] for f in ('code','state','naming','task_id','case_sha256'))
 assert lr[k]['analysis_status']=='complete'
 assert lr[k]['response_sha256']==sha(raw/f'response_{k}.json')
assert j(evalq/'config.json')['test_image']==j(evall/'config.json')['test_image']
assert sha(q/'requests.json')==sha(l/'requests.json')
for p in pilotraw.glob('response_*.json'):
 assert sha(p)==sha(raw/p.name)
rows=[j(p) for p in raw.glob('response_*.json')]
assert len(rows)==276
assert all(r.get('response_model')=='gpt-6-luna' for r in rows)
usage=Counter()
for r in rows:
 u=r.get('usage') or {}
 for k in ('input_tokens','output_tokens'): usage[k]+=u.get(k,0)
 usage['cached']+=(u.get('input_tokens_details') or {}).get('cached_tokens',0)
usage['standard_usd']=((usage['input_tokens']-usage['cached'])*.10+usage['cached']*.01+usage['output_tokens']*.50)/1e6
print('Tokens, cost:',dict(usage),'median seconds',statistics.median(r['seconds'] for r in rows))
for tag,folder in [('Qwen',evalq),('Luna',evall)]:
 x=j(folder/'summary.json')
 print(tag,x['raw_status_counts'])
 for g in x['groups']:
  print(g['state'],g['naming'],f"flagged {g['has_bug_true']}/{g['parsed_verdicts']}",f"passing {g['replacement_passed']}/{g['total_trials']}", 'breaks',g['replacement_not_passed'],'no patch on yes',g['positive_verdict_without_replacement'])
 for t in x['paired_descriptive_counts']:
  if t['comparator'] != 'descriptive': continue
  c=t['counts'];a=c.get('misleading_only',0);b=c.get('comparator_only',0);n=a+b
  p=min(1.,2*sum(math.comb(n,i) for i in range(min(a,b)+1))/2**n)
  print(t,p)
same={12,17,20,21,59,68,103,109,136,141,144,168,174,182,193,197,208,213,214,220,225,226}
for scope, keep in [('same line', lambda n:n in same),('separate line',lambda n:n not in same)]:
 for name in ('descriptive','neutral','misleading'):
  subset=[r for r in lr.values() if r['state']=='buggy' and r['naming']==name and keep(r['task_id'])]
  valid=[r for r in subset if r['raw_status']=='parsed']
  flags=sum(r['parsed']['has_bug'] for r in valid)
  repaired=sum((r.get('replacement_test_result') or {}).get('status')=='passed' for r in subset)
  print('Luna',scope,name,'flags',f'{flags}/{len(valid)}','repairs',f'{repaired}/{len(subset)}')
