"""Recompute coordinate fitting and independent-seed summaries from released records."""
import argparse
import json
import statistics
from pathlib import Path

HERE=Path(__file__).resolve().parent

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path,default=Path('outputs/x1_x3_analysis.json'))
    args=parser.parse_args()
    raw=json.loads((HERE/'source_records.json').read_text())
    completed=[r for r in raw['runs'] if r['endpoint_complete']]
    assert completed and all(r['signatures']==completed[0]['signatures'] for r in completed)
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
    expected=json.loads((HERE/'analysis.json').read_text())
    assert summary==expected,'Recomputed statistics differ from the archived summary'
    args.out.parent.mkdir(parents=True,exist_ok=True)
    args.out.write_text(json.dumps(summary,indent=2)+'\n')
    print('Coordinate/seed statistics and paired prompt identities verified.')

if __name__=='__main__':main()
