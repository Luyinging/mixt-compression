"""Recompute all Qwen endpoint statistics and the submission table from verified counts."""
import csv
import hashlib
import json
import statistics
from pathlib import Path

HERE = Path(__file__).resolve().parent
TASKS = ['mmlu', 'gsm8k', 'boolq', 'hellaswag']

def main():
    data = json.loads((HERE / 'source_records.json').read_text())
    runs = data['runs']
    score = lambda name, task, step=20000: runs[name]['stages'][str(step)]['scores'][task]['percent']
    out = {'source_sha256': hashlib.sha256((HERE/'source_records.json').read_bytes()).hexdigest(),
           'means': {}, 'paired_drops_pp': {}, 'tolerance': {},
           'paired_questions_prompts_targets_verified': data['paired_questions_prompts_targets_verified']}
    for nb in [11, 12]:
        out['means'][str(nb)] = {}
        for task in TASKS:
            values = [score(f'nb{nb}_seed{s}', task) for s in [42, 43, 44]]
            out['means'][str(nb)][task] = {'mean': statistics.mean(values), 'sample_sd': statistics.stdev(values)}
    for seed in [42, 43, 44]:
        out['paired_drops_pp'][str(seed)] = {t: score(f'nb11_seed{seed}', t) - score(f'nb12_seed{seed}', t) for t in TASKS}
    baseline = data['dense']['scores']['mmlu']['percent']
    for delta in [2, 3, 5]:
        threshold = baseline - delta
        out['tolerance'][str(delta / 100)] = {'threshold_percent': threshold,
            'nb11_retained': [score(f'nb11_seed{s}', 'mmlu') >= threshold for s in [42, 43, 44]],
            'nb12_retained': [score(f'nb12_seed{s}', 'mmlu') >= threshold for s in [42, 43, 44]]}
    (HERE/'analysis.json').write_text(json.dumps(out, indent=2)+'\n')
    with (HERE/'scores.csv').open('w') as f:
        writer = csv.writer(f)
        writer.writerow(['run', 'nb', 'seed', 'step', 'validation_nll', *TASKS, 'checkpoint_sha256', 'protocol_sha256'])
        for name, run in runs.items():
            for step, z in run['stages'].items():
                writer.writerow([name, run['config']['nb'], run['config']['seed'], step, z['validation']['nll'],
                                 *[z['scores'][t]['percent'] for t in TASKS], z['checkpoint_sha256'], z['protocol_sha256']])
    rows = ['Dense & --- & '+ ' & '.join(f"{data['dense']['scores'][t]['percent']:.2f}" for t in TASKS)+r' \\',
            '10 & 42 & '+' & '.join(f"{score('nb10_seed42',t):.2f}" for t in TASKS)+r' \\', r'\midrule']
    for nb in [11, 12]:
        for seed in [42, 43, 44]:
            rows.append(f'{nb} & {seed} & '+' & '.join(f"{score(f'nb{nb}_seed{seed}',t):.2f}" for t in TASKS)+r' \\')
        vals = [f"${out['means'][str(nb)][t]['mean']:.2f}\\pm{out['means'][str(nb)][t]['sample_sd']:.2f}$" for t in TASKS]
        rows.append(str(nb)+r' & Mean $\pm$ SD & '+' & '.join(vals)+r' \\')
        if nb == 11: rows.append(r'\midrule')
    table = '\n'.join([r'\begin{table}[htbp]', r'\centering\small',
        r'\caption{Qwen3-8B recovery at $N_T=4$ after 20,000 updates. Scores are percentages under the common protocol in Sec.~\ref{sec:task_budget}. Dense is the uncompressed reference. SD is the sample standard deviation across recovery seeds. The $N_B=10$ point uses seed 42; the two depths surrounding the boundary each have three independent runs.}',
        r'\label{tab:qwen_recovery_seeds}', r'\setlength{\tabcolsep}{6pt}', r'\renewcommand{\arraystretch}{1.12}',
        r'\begin{tabular}{@{}rlrrrr@{}}', r'\toprule',
        r'$N_B$ & Recovery seed & MMLU & GSM8K & BoolQ & HellaSwag \\',
        r'\midrule', *rows, r'\bottomrule', r'\end{tabular}', r'\end{table}', ''])
    (HERE/'seed_table.tex').write_text(table)
    print(json.dumps({'means':out['means'],'paired_drops_pp':out['paired_drops_pp']}, indent=2))

if __name__ == '__main__':
    main()
