"""Reproduce X2/X4 tables, option diagnostics, and paired bootstrap intervals."""
import csv
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
OLD = HERE.parent / 'X6/revision_20261124'
ARMS = ['dense', '16', '17', '18', '19']
REPLICATES = 10000
SEED = 20261124


def read(path):
    return json.loads(path.read_text())


def identity(row):
    return row['task'], row['source_test_index']


def interval(samples):
    return np.quantile(samples, [0.025, 0.975]).tolist()


records = read(HERE / 'endpoint_records.json')

result = {'bootstrap': {'replicates': REPLICATES, 'seed': SEED, 'interval': 'percentile 95%',
                       'resampling_unit': 'question, paired across all checkpoints',
                       'mmlu_stratification': '20 questions resampled within each of 57 subjects',
                       'scope': 'Evaluation-sample uncertainty conditional on one recovery seed; not training-seed uncertainty.'},
          'endpoints': {}, 'adjacent_drops': {}, 'option_diagnostics': {}, 'source_sha256': {}}
for arm in ARMS:
    result['source_sha256'].update(records[arm]['source_sha256'])

rng = np.random.default_rng(SEED)
for task in ['mmlu', 'gsm8k', 'boolq', 'hellaswag']:
    ordered = {arm: sorted(records[arm]['tasks'][task], key=identity) for arm in ARMS}
    reference = ordered['dense']
    n = 1140 if task == 'mmlu' else 512
    assert len(reference) == n
    for arm in ARMS:
        assert len(ordered[arm]) == n
        assert len({identity(r) for r in ordered[arm]}) == n
        for a, b in zip(reference, ordered[arm]):
            assert identity(a) == identity(b)
            assert a['document_sha256'] == b['document_sha256']
            assert a['prompt_sha256'] == b['prompt_sha256']
    scores = np.array([[r['correct'] for r in ordered[arm]] for arm in ARMS]).T
    groups = [[i for i, r in enumerate(reference) if r['task'] == subject]
              for subject in sorted({r['task'] for r in reference})]
    if task == 'mmlu':
        assert len(groups) == 57 and all(len(g) == 20 for g in groups)
    boot = np.zeros((REPLICATES, len(ARMS)))
    for group in groups:
        indices = rng.integers(0, len(group), size=(REPLICATES, len(group)))
        boot += scores[group][indices].sum(axis=1)
    boot *= 100 / n
    means = scores.mean(axis=0) * 100
    result['endpoints'][task] = {arm: {'score_percent': means[i], 'correct': int(scores[:, i].sum()),
                                     'n': n, 'ci95_percent': interval(boot[:, i])}
                                 for i, arm in enumerate(ARMS)}
    result['adjacent_drops'][task] = {
        f'{left}->{right}': {'drop_pp': means[i] - means[i + 1], 'ci95_pp': interval(boot[:, i] - boot[:, i + 1])}
        for i, (left, right) in enumerate(zip(ARMS[1:-1], ARMS[2:]), start=1)}
    if task == 'mmlu':
        for arm in ARMS:
            rows = ordered[arm]
            log_scores = np.array([r['option_scores'] for r in rows])
            gold = np.array([r['gold'] for r in rows])
            exp = np.exp(log_scores - log_scores.max(axis=1, keepdims=True))
            probs = exp / exp.sum(axis=1, keepdims=True)
            wrong = log_scores.copy()
            wrong[np.arange(n), gold] = -np.inf
            margins = log_scores[np.arange(n), gold] - wrong.max(axis=1)
            result['option_diagnostics'][arm] = {
                'mean_correct_option_probability_percent': float(probs[np.arange(n), gold].mean() * 100),
                'mean_correct_minus_best_distractor_log_score': float(margins.mean())}

with (OLD / 'x2_x4_common_budget_scores.csv').open() as f:
    budgets = list(csv.DictReader(f))
assert len(budgets) == 16
assert {(int(r['nb']), int(r['step'])) for r in budgets} == {(n, s) for n in [16,17,18,19] for s in [5000,10000,15000,20000]}
for r in budgets:
    if int(r['step']) == 20000:
        for task in result['endpoints']:
            assert abs(float(r[task + '_percent']) - result['endpoints'][task][r['nb']]['score_percent']) < 1e-9
result['budgets'] = budgets
result['tolerance'] = read(OLD / 'x4_tolerance_boundaries.json')
for row in result['tolerance']['rows']:
    observed={int(r['nb']):float(r['mmlu_percent'])/100 for r in budgets if int(r['step'])==row['step']}
    differences={f'{nb}->{nb+1}':100*(observed[nb]-observed[nb+1]) for nb in [16,17,18]}
    assert max(differences,key=differences.get)==row['maximum_adjacent_drop_interval']
    assert abs(max(differences.values())-row['maximum_adjacent_drop_pp'])<1e-9
    for delta,expected in row['boundaries'].items():
        passing=[nb for nb,score in observed.items() if score>=result['tolerance']['dense_mmlu']-float(delta)]
        assert (max(passing) if passing else None)==expected
result['passed'] = True
parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('--out',type=Path,default=Path('outputs/x2_x4_analysis.json'))
output=parser.parse_args().out
output.parent.mkdir(parents=True,exist_ok=True)
output.write_text(json.dumps(result, indent=2) + '\n')
print(json.dumps({'paired_intervals': result['adjacent_drops'],
                  'option_diagnostics': result['option_diagnostics'], 'passed': True}, indent=2))
