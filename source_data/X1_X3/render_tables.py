"""Render the three supplemental tables from the audited endpoint summary."""
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
data = json.loads((HERE / 'analysis.json').read_text())
labels = {'identity':'Original ordering', 'interleaved':'Noncontiguous supports',
          'random':'Random feature permutation'}
tasks = ['mmlu','gsm8k','boolq','hellaswag']

def table(caption, label, spec, heading, rows):
    return '\n'.join([r'\begin{table}[htbp]',r'\centering\small',
        r'\caption{'+caption+'}',r'\label{'+label+'}',
        r'\setlength{\tabcolsep}{6pt}',r'\renewcommand{\arraystretch}{1.12}',
        r'\begin{tabular}{@{}'+spec+r'@{}}',r'\toprule',heading+r' \\',
        r'\midrule',*rows,r'\bottomrule',r'\end{tabular}',r'\end{table}',''])

rows = [labels[m]+' & '+ ' & '.join(f"{data['matching'][m][str(n)]['mean']:.6f}" for n in [17,18])+r' \\'
        for m in labels]
(HERE/'matching_table.tex').write_text(table(
    r'Coordinate-dependent weight matching. Entries are the unweighted means of $\|W-\widehat W\|_F/\|W\|_F$ over 119 projections at $N_B=17$ and 126 at $N_B=18$, using the padded reference weights. Per-projection residuals accompany the source data.',
    'tab:x1_matching','lrr',r'Coordinate choice & $N_B=17$ & $N_B=18$',rows))

rows=[]
for a in data['x1']:
    vals = ([f"{a['validation']['nll']:.4f}"]+[f"{a['scores'][t]['percent']:.2f}" for t in tasks]) if a['endpoint_complete'] else ['---']*5
    rows.append(labels[a['coordinate']]+' & '+str(a['nb'])+' & '+' & '.join(vals)+r' \\')
(HERE/'recovery_table.tex').write_text(table(
    r'Coordinate comparison at 20,000 recovery updates, with seed 42 and $N_T=4$. Task scores are percentages under the protocol of Sec.~\ref{sec:recovered_quality}; NLL uses the common held-out set. The original-ordering controls are the corresponding seed-42 runs in Sec.~\ref{sec:recovery_seed_variability}.',
    'tab:x1_recovery','lrrrrrr',r'Coordinate choice & $N_B$ & NLL & MMLU & GSM8K & BoolQ & HellaSwag',rows))

rows=[]
for n in ['17','18']:
    for a in data['x3'][n]['runs']:
        rows.append(n+' & '+str(a['seed'])+' & '+' & '.join(f"{a['scores'][t]['percent']:.2f}" for t in tasks)+r' \\')
    vals=[f"${data['x3'][n]['statistics'][t]['mean']:.2f}\\pm{data['x3'][n]['statistics'][t]['sample_sd']:.2f}$" for t in tasks]
    rows.append(n+r' & Mean $\pm$ SD & '+' & '.join(vals)+r' \\')
    if n=='17':rows.append(r'\midrule')
(HERE/'seed_table.tex').write_text(table(
    r'Independent recovery runs for LLaMA2-7B with $N_T=4$ and 20,000 updates. Scores are percentages on identical evaluation questions. SD is the sample standard deviation across three recovery seeds; it is distinct from question-sampling uncertainty.',
    'tab:x3_seeds','rlrrrr',r'$N_B$ & Recovery seed & MMLU & GSM8K & BoolQ & HellaSwag',rows))
print('Rendered matching, coordinate-endpoint, and recovery-seed tables.')
