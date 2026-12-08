"""Collect verified X1/X3 endpoints and matching diagnostics without loading weights."""
import hashlib
import json
from pathlib import Path
import shlex
import statistics
import subprocess
from datetime import datetime, timezone

HERE = Path(__file__).resolve().parent
REMOTE = r'''
import hashlib,json
from pathlib import Path
r=Path('/ssd/home/ransj/prx_revision_20261111/recovery_v1')
q=r/'x1_x3_nobias_20261124'
def read(p): return json.loads(p.read_text())
def source(p): return {'path':str(p),'sha256':hashlib.sha256(p.read_bytes()).hexdigest()}
out={'runs':[],'matching':{},'sources':[]}
p=r/'nb18_v1/initialization/manifest.json';d=read(p);out['sources'].append(source(p))
out['matching']['identity']=[{'module':z['module'],'relative_frobenius_error':z['als_metadata']['info']['checked_rel_fro']} for z in d['sources']]
for mode in ['interleaved','random']:
 p=q/f'coordinate_initialization/{mode}/complete.json';d=read(p);assert d['passed'];out['sources'].append(source(p));out['matching'][mode]=d['records']
configs=[read(p) for p in sorted((q/'configs').glob('*.json'))]
configs.append(dict(run_id='x3_nb18_seed42',nb=18,seed=42,coordinate='identity',out=str(r/'results/train_nb18_seed42_direct_v1')))
reference=None
for c in configs:
 o=Path(c['out']);p=o/'evaluation_step20000/complete.json'
 row={'run_id':c['run_id'],'config':c,'nb':c['nb'],'seed':c['seed'],'coordinate':c['coordinate'],'endpoint_complete':p.exists()}
 if (o/'progress.json').exists():row['progress']=read(o/'progress.json')
 if not p.exists():out['runs'].append(row);continue
 d=read(p);assert d['status']=='complete';row.update(source=source(p),checkpoint_sha256=d['checkpoint_sha256'],protocol_sha256=d['protocol_sha256'],scores={},signatures={})
 for task,flt in [('mmlu','none'),('gsm8k','strict-match'),('boolq','none'),('hellaswag','none')]:
  z=d['summary'][task]['counts_by_filter'][flt];row['scores'][task]={'percent':z['accuracy']*100,'correct':z['correct'],'n':z['n']}
  rows=[json.loads(s) for s in (p.parent/(task+'_samples.jsonl')).open()];rows=[z for z in rows if z['filter']==flt]
  metric='acc_norm' if task=='hellaswag' else 'exact_match' if task=='gsm8k' else 'acc'
  assert sum(z[metric] if metric in z else z['metrics'][metric] for z in rows)==row['scores'][task]['correct']
  identity=sorted((z['task'],z['source_test_index'],z['source_document_sha256'],z['prompt_hash'],z['target_hash']) for z in rows)
  row['signatures'][task]=hashlib.sha256(json.dumps(identity).encode()).hexdigest()
 if reference is None:reference=row['signatures']
 assert row['signatures']==reference,c['run_id']
 vals=[json.loads(s) for s in (o/'metrics.jsonl').open() if '"validation"' in s]
 vals=[z for z in vals if z['step']==20000];assert vals,c['run_id'];row['validation']=vals[-1]
 out['runs'].append(row)
out['paired_questions_prompts_targets_verified']=True
print(json.dumps(out))
'''


def main():
    p = subprocess.run(['ssh', '-o', 'BatchMode=yes', 'h200',
                        '/usr/bin/python3 -c ' + shlex.quote(REMOTE)],
                       capture_output=True, text=True)
    if p.returncode:
        raise RuntimeError(p.stderr)
    raw = json.loads(p.stdout)
    raw['captured_utc'] = datetime.now(timezone.utc).isoformat()
    HERE.mkdir(parents=True, exist_ok=True)
    (HERE / 'source_records.json').write_text(json.dumps(raw, indent=2) + '\n')
    summary = {'captured_utc':raw['captured_utc'], 'matching':{}, 'x1':[], 'x3':{},
               'paired_questions_prompts_targets_verified':True}
    for mode, records in raw['matching'].items():
        summary['matching'][mode] = {}
        for nb in [17,18]:
            values = [z['relative_frobenius_error'] for z in records
                      if int(z['module'].split('.')[2]) >= 32-nb]
            assert len(values) == nb*7
            summary['matching'][mode][str(nb)] = dict(n=len(values), mean=statistics.mean(values),
                                                       minimum=min(values), maximum=max(values))
    for mode in ['identity','interleaved','random']:
        for nb in [17,18]:
            a = next(z for z in raw['runs'] if (z['coordinate'],z['nb'],z['seed'])==(mode,nb,42))
            summary['x1'].append({k:v for k,v in a.items() if k in
                                  ['run_id','coordinate','nb','endpoint_complete','scores','validation','progress']})
    for nb in [17,18]:
        runs = sorted([z for z in raw['runs'] if z['coordinate']=='identity' and z['nb']==nb],key=lambda z:z['seed'])
        assert len(runs)==3 and all(z['endpoint_complete'] for z in runs)
        summary['x3'][str(nb)]={'runs':[{k:a[k] for k in ['seed','scores','validation']} for a in runs],
            'statistics':{task:{'mean':statistics.mean(a['scores'][task]['percent'] for a in runs),
                               'sample_sd':statistics.stdev(a['scores'][task]['percent'] for a in runs)}
                          for task in ['mmlu','gsm8k','boolq','hellaswag']}}
    summary['x3']['paired_mmlu_drop_pp']={str(seed):next(a['scores']['mmlu']['percent'] for a in summary['x3']['17']['runs'] if a['seed']==seed)-next(a['scores']['mmlu']['percent'] for a in summary['x3']['18']['runs'] if a['seed']==seed) for seed in [42,43,44]}
    (HERE/'analysis.json').write_text(json.dumps(summary,indent=2)+'\n')
    print(json.dumps(summary,indent=2))


if __name__ == '__main__':
    main()
