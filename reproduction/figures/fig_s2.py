"""Figure S2: complete observed recovery trajectories through 20,000 updates."""
from pathlib import Path
from datetime import datetime, timezone, timedelta
import csv
import hashlib
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedLocator, FixedFormatter, NullFormatter

import argparse
parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('--out',type=Path,default=Path('outputs/fig_s2'))
SM=parser.parse_args().out;SM.mkdir(parents=True,exist_ok=True)
HERE=Path(__file__).resolve().parents[2]/'source_data/X6/loss_fig_s2'
SNAP = json.loads((HERE / 'source_snapshot.json').read_text())
PREFIX = 'train_mixt_nb17_seed42_'
CHUNKS = {
    'MixT': [
        (PREFIX+'lr1e4_3k', 0, 1000),
        (PREFIX+'lr1e4_3k_no_bias_after1000', 1001, 3000),
        (PREFIX+'direct_from3k_to5k_adam_reset', 3001, 5000),
        (PREFIX+'direct_to10k_continue_v1', 5001, 10000),
        (PREFIX+'direct_to20k_lr1e4_20261121', 10001, 20000)],
    'MixT_local_MPO': [
        (PREFIX+'local_mpo_from3k_to5k_adam_reset', 3001, 5000),
        (PREFIX+'local_mpo_to10k_continue_v1', 5001, 10000),
        (PREFIX+'local_mpo_to12k_high_v1', 10001, 12000),
        (PREFIX+'local_mpo_to20k_high_v1', 12001, 20000)],
    'MPO': [
        ('train_mpo_nb17_seed42_lr1e4_3k', 0, 3000),
        ('train_mpo_nb17_seed42_to5k_lr5e5_after3k', 3001, 5000),
        ('train_mpo_nb17_seed42_to10k_continue_v1', 5001, 10000),
        ('train_mpo_nb17_seed42_to20k_continue_v1', 10001, 20000)],
    'Dense': [
        ('train_dense_random_nb17_seed42_lr1e4_3k', 0, 3000),
        ('train_dense_random_nb17_seed42_to5k_lr5e5_after3k', 3001, 5000),
        ('train_dense_random_nb17_seed42_to20k_20261123', 5001, 20000)],
}
STYLE = {
    'MixT': ('#365C91', '-', 'MixT'),
    'MixT_local_MPO': ('#82A7C9', (0, (4, 2)), 'MixT (local MPO)'),
    'MPO': ('#BA8052', '-', 'Conventional MPO (three cores)'),
    'Dense': ('#64676C', (0, (1, 1)), 'Dense (reinitialized)'),
}


def merge(key):
    records = {}
    for run, lower, upper in CHUNKS[key]:
        for row in SNAP['runs'][run]['metrics']:
            if lower <= int(row['step']) <= upper:
                tag = row['type'], int(row['step'])
                if tag in records:
                    field = 'nll' if row['type'] == 'validation' else 'loss'
                    assert abs(records[tag][field]-row[field]) < 1e-6
                records[tag] = dict(row, series=key, source_run=run)
    return sorted(records.values(), key=lambda r: (r['type'], r['step']))


def trailing_mean(steps, values):
    left = np.searchsorted(steps, steps-200, side='right')
    right = np.arange(1, len(steps)+1)
    sums = np.r_[0., np.cumsum(values)]
    return (sums[right]-sums[left])/(right-left)


series = {key: merge(key) for key in CHUNKS}
anchor = next(r for r in series['MixT'] if r['type']=='validation' and r['step']==3000)
series['MixT_local_MPO'].append(dict(anchor, series='MixT_local_MPO', note='Shared parent at local factorization'))
series['MixT_local_MPO'].sort(key=lambda r: (r['type'], r['step']))
audit = dict(
    captured_at=datetime.fromtimestamp(SNAP['captured_unix'], timezone(timedelta(hours=8))).isoformat(),
    figure='S2', final_size_mm=[182.88,93.98], seed=42,
    conclusion='Local MPO parameterization improves the observed MixT recovery trajectory without changing its deployment form.',
    archetype='quantitative grid', panels={'a':'Training assistant-token CE','b':'Held-out assistant-token NLL'},
    smoothing='Trailing mean of logged values within200 updates; raw sampled training values also displayed. Validation unsmoothed.',
    error_bands=None, absent_data_policy='Stop at last observation; no interpolation of missing tails or author-supplied endpoints.',
    series={}, source_snapshot_sha256=hashlib.sha256((HERE/'source_snapshot.json').read_bytes()).hexdigest())
arrays = {}
smoothed = []
for key, rows in series.items():
    audit['series'][key] = dict(chunks=CHUNKS[key], ranges={})
    for kind in ('train','validation'):
        selected = [r for r in rows if r['type']==kind]
        field = 'loss' if kind=='train' else 'nll'
        steps = np.array([r['step'] for r in selected])
        values = np.array([r[field] for r in selected])
        assert np.all(np.diff(steps)>0) and steps.max()==20000
        assert np.all(np.isfinite(values)) and np.all(values>0)
        drawn = trailing_mean(steps,values) if kind=='train' else values
        arrays[key,kind] = steps/1000,values,drawn
        audit['series'][key]['ranges'][kind] = dict(first=int(steps[0]),last=int(steps[-1]),last_value=float(values[-1]),records=len(steps))
        if kind=='train':
            smoothed.extend((key,int(s),float(v),float(y)) for s,v,y in zip(steps,values,drawn))

plt.rcParams.update({
    'font.family':'sans-serif','font.sans-serif':['Arial','DejaVu Sans'],
    'svg.fonttype':'none','pdf.fonttype':42,'font.size':7.5,
    'axes.labelsize':7.5,'axes.titlesize':8,'xtick.labelsize':7,'ytick.labelsize':7,
    'axes.spines.top':False,'axes.spines.right':False,'axes.linewidth':.65,
    'figure.facecolor':'white','axes.facecolor':'white','savefig.facecolor':'white',
    'legend.frameon':False,
})
fig,axes = plt.subplots(1,2,figsize=(7.2,3.7))
fig.subplots_adjust(left=.08,right=.985,bottom=.15,top=.79,wspace=.29)
handles = [Line2D([],[],color=c,ls=ls,lw=1.4,label=label) for c,ls,label in STYLE.values()]
fig.legend(handles=handles,loc='upper center',bbox_to_anchor=(.53,.995),ncol=2,
           fontsize=7.5,handlelength=2.6,columnspacing=2.,labelspacing=.65)
for i,(ax,kind) in enumerate(zip(axes,('train','validation'))):
    ax.set_title('Training loss' if kind=='train' else 'Validation loss',loc='left',pad=8)
    ax.text(-.14,1.055,'ab'[i],transform=ax.transAxes,fontweight='bold',fontsize=9)
    detail = ax.inset_axes([.31,.38,.66,.56],zorder=10)
    for target in (ax,detail):
        for key,(color,ls,_) in STYLE.items():
            x,raw,drawn = arrays[key,kind]
            if kind=='train':
                target.plot(x,raw,color=color,alpha=.14,lw=.3,rasterized=True,zorder=1)
            target.plot(x,drawn,color=color,ls=ls,lw=1.05 if target is detail else 1.2,zorder=3)
            target.plot(x[-1],drawn[-1],'o',ms=2.8,color=color,mec='white',mew=.35,clip_on=False,zorder=5)
        target.grid(axis='y',color='#e8e8e8',lw=.45)
        target.set_axisbelow(True)
    ax.set_xlim(0,20)
    ax.set_xticks([0,5,10,15,20])
    ax.set_xlabel('Recovery updates (thousands)')
    ax.set_ylabel('Assistant-token CE' if kind=='train' else 'Held-out NLL')
    ax.set_yscale('log')
    ax.set_ylim(.40 if kind=='train' else .80,13)
    ticks = [.5,1,2,5,10] if kind=='train' else [1,2,5,10]
    ax.yaxis.set_major_locator(FixedLocator(ticks))
    ax.yaxis.set_major_formatter(FixedFormatter([str(v) for v in ticks]))
    ax.yaxis.set_minor_formatter(NullFormatter())
    ax.tick_params(length=3,width=.6)
    ax.text(.025,.97,'log scale',transform=ax.transAxes,fontsize=6,color='#777777',va='top')
    detail.set_xlim(3,20)
    detail.set_xticks([5,10,15,20])
    detail.set_ylim(*((.40,1.47) if kind=='train' else (.82,1.44)))
    detail.set_yticks([.6,1.,1.4] if kind=='train' else [.9,1.1,1.3])
    detail.set_title('3k–20k, linear scale',fontsize=6.3,pad=3)
    detail.tick_params(labelsize=6.2,length=2,width=.5,pad=2)
    for spine in detail.spines.values():
        spine.set_visible(True);spine.set_linewidth(.5);spine.set_color('#b0b0b0')
fig.canvas.draw()
audit['exports'] = []
for ext in ('pdf','svg','png','tiff'):
    target = SM/f'fig-s2-recovery-loss.{ext}'
    options = {'pil_kwargs':{'compression':'tiff_lzw'}} if ext=='tiff' else {}
    fig.savefig(target,dpi=600 if ext=='tiff' else 300,**options)
    audit['exports'].append(dict(name=target.name,bytes=target.stat().st_size,sha256=hashlib.sha256(target.read_bytes()).hexdigest()))
plt.close(fig)
assert '<text' in (SM/'fig-s2-recovery-loss.svg').read_text()
columns = ['series','type','step','loss','nll','lr','epoch','time','source_run','note']
with (SM/'source_data.csv').open('w',newline='') as f:
    writer=csv.DictWriter(f,fieldnames=columns,extrasaction='ignore');writer.writeheader()
    for rows in series.values(): writer.writerows(rows)
with (SM/'plotted_training_means.csv').open('w',newline='') as f:
    writer=csv.writer(f);writer.writerow(['series','step','raw_logged_loss','trailing_200_step_mean']);writer.writerows(smoothed)
(SM/'audit.json').write_text(json.dumps(audit,indent=2)+'\n')
print(json.dumps({k:v['ranges'] for k,v in audit['series'].items()},indent=2))
