"""Collect final Qwen recovery evidence through read-only SSH; no weights are loaded."""
import hashlib
import json
import shlex
import subprocess
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
REMOTE = r'''
import hashlib,json
from pathlib import Path
r=Path('/ssd/home/ransj/prx_revision_20261111/recovery_v1')
q=r/'qwen8b_fig2_20261130'
def read(p): return json.loads(p.read_text())
def source(p): return {'path':str(p),'sha256':hashlib.sha256(p.read_bytes()).hexdigest()}
out={'protocol':read(q/'evaluation_protocol.json'),'data_manifest':read(q/'prepared_data/manifest.json'),'runs':{},'sources':[]}
for f in ['evaluation_protocol.json','prepared_data/manifest.json']:
 out['sources'].append(source(q/f))
ref=None
def endpoint(p):
 global ref
 d=read(p);assert d['status']=='complete',str(p)
 row={k:v for k,v in d.items() if k!='summary'}
 row.update(source=source(p),scores={},samples={})
 signatures={}
 for task,flt,metric in [('mmlu','none','acc'),('gsm8k','strict-match','exact_match'),('boolq','none','acc'),('hellaswag','none','acc_norm')]:
  counts=d['summary'][task]['counts_by_filter'][flt]
  samples=[json.loads(s) for s in (p.parent/(task+'_samples.jsonl')).open()]
  samples=[z for z in samples if z['filter']==flt]
  score=lambda z:z[metric] if metric in z else z['metrics'][metric]
  assert len(samples)==counts['n']
  assert sum(score(z) for z in samples)==counts['correct'],(p,task,counts)
  row['scores'][task]={'percent':100*counts['accuracy'],'n':counts['n'],'correct':counts['correct'],'metric':metric+','+flt}
  row['samples'][task]=[{k:z[k] for k in ['task','source_test_index','source_document_sha256','prompt_hash','target_hash']}|{'correct':score(z)} for z in samples]
  identity=sorted((z['task'],z['source_test_index'],z['source_document_sha256'],z['prompt_hash'],z['target_hash']) for z in samples)
  signatures[task]=hashlib.sha256(json.dumps(identity).encode()).hexdigest()
 if ref is None:ref=signatures
 assert signatures==ref,str(p)
 row['sample_signatures']=signatures
 assert read(p.parent/'protocol.json')==out['protocol'],str(p)
 return row
out['dense']=endpoint(r/'additional_eval_20261202/results/qwen_dense_existing_four_tasks/complete.json')
for o in sorted((q/'results').iterdir()):
 if not o.is_dir():continue
 config=read(q/'configs'/(o.name+'.json'))
 validation=[json.loads(s) for s in (o/'metrics.jsonl').open() if '"validation"' in s]
 row={'config':config,'complete':read(o/'complete.json'),'stages':{}}
 assert row['complete']['step']==20000
 for step in [5000,10000,15000,20000]:
  p=o/f'evaluation_step{step:05d}/complete.json'
  z=endpoint(p)
  z['validation']=next(v for v in reversed(validation) if v['step']==step)
  row['stages'][str(step)]=z
 out['runs'][o.name]=row
out['paired_questions_prompts_targets_verified']=True
print(json.dumps(out))
'''

def main():
    result = subprocess.run(['ssh', '-o', 'BatchMode=yes', 'h200',
                             '/usr/bin/python3 -c ' + shlex.quote(REMOTE)],
                            capture_output=True, text=True, check=True)
    data = json.loads(result.stdout)
    assert len(data['runs']) == 7
    data['captured_utc'] = datetime.now(timezone.utc).isoformat()
    HERE.mkdir(parents=True, exist_ok=True)
    path = HERE / 'source_records.json'
    path.write_text(json.dumps(data, indent=2) + '\n')
    print('Verified 7 runs, 28 checkpoints, and one common dense reference:', path)

if __name__ == '__main__':
    main()
