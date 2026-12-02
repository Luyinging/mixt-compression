"""Rebuild Figure 4 using the documented layer-pair definitions."""
from pathlib import Path
import csv
import hashlib
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib import patheffects
from matplotlib.font_manager import FontProperties
from matplotlib.lines import Line2D
from matplotlib.offsetbox import AnnotationBbox, DrawingArea
from matplotlib.patches import PathPatch
from matplotlib.path import Path as MplPath
from matplotlib.textpath import TextPath
from matplotlib.transforms import Affine2D
from PIL import Image

import argparse
parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('--out',type=Path,default=Path('outputs/fig4'))
OUT=parser.parse_args().out;OUT.mkdir(parents=True,exist_ok=True)
SRC=Path(__file__).resolve().parents[2]/'source_data/D2'
raw_path = SRC / 'fig4_layer_drift.json'
raw = json.loads(raw_path.read_text())
assert (raw['num_prompts'], raw['num_layers']) == (456, 32)
stored = {int(r['nb']): r for r in csv.DictReader((SRC/'fig4_drift.csv').open())}
records = [r for r in raw['records'] if 6 <= r['nb'] <= 25]
assert [r['nb'] for r in records] == list(range(6, 26))
series, profiles = [], []
for r in records:
    a = np.asarray(r['absolute_drift'], float)
    assert a.shape == (31, 32) and np.isfinite(a).sum() == 496
    pairs = [(l, l+n, float(a[n-1, l])) for n in range(1, 32) for l in range(32-n)]
    output = [v for l, lp, v in pairs if l >= 21 and 1 <= lp-l <= 4]
    assert len(output) == 34
    global_mean = float(np.mean([v for l, lp, v in pairs]))
    output_mean = float(np.mean(output))
    assert np.isclose(global_mean, float(stored[r['nb']]['global_drift']), atol=1e-12, rtol=0)
    assert np.isclose(output_mean, float(stored[r['nb']]['output_side']), atol=1e-12, rtol=0)
    # Enumerate start-layer pairs explicitly to avoid conflating separation n with layer l.
    profile = [float(np.mean([v for l, lp, v in pairs if l == start])) for start in range(31)]
    assert np.allclose(profile, np.nanmean(a[:, :31], axis=0), atol=1e-12, rtol=0)
    profiles.append(profile)
    series.append(dict(nb=r['nb'], global_drift=global_mean, output_side=output_mean))

x = np.array([r['nb'] for r in series])
y = np.array([r['global_drift'] for r in series])
heat = np.asarray(profiles).T
fits = {}
for lo, hi in [(6,17), (18,25)]:
    mask = (x >= lo) & (x <= hi)
    design = np.column_stack([np.ones(mask.sum()), x[mask]])
    beta = np.linalg.lstsq(design, y[mask], rcond=None)[0]
    fits[f'{lo}_{hi}'] = dict(intercept=float(beta[0]), slope=float(beta[1]), n=int(mask.sum()))
assert np.isclose(fits['6_17']['slope'], .006211104501953618, atol=1e-14, rtol=0)
assert np.isclose(fits['18_25']['slope'], .018319324506799, atol=1e-14, rtol=0)

plt.rcParams.update({
    'font.family':'Times New Roman', 'font.size':10, 'mathtext.fontset':'stix',
    'axes.labelsize':11, 'xtick.labelsize':10, 'ytick.labelsize':10,
    'axes.spines.top':True, 'axes.spines.right':True, 'axes.linewidth':1,
    'xtick.direction':'in', 'ytick.direction':'in',
    'xtick.major.width':1, 'ytick.major.width':1,
    'pdf.fonttype':42, 'svg.fonttype':'none', 'axes.unicode_minus':False,
    'figure.facecolor':'white', 'axes.facecolor':'white', 'savefig.facecolor':'white',
})
fig = plt.figure(figsize=(183/25.4, 67/25.4))
left = fig.add_axes([.065,.19,.345,.745])
cax = fig.add_axes([.423,.19,.014,.745])
right = fig.add_axes([.605,.19,.38,.745])
cmap = LinearSegmentedColormap.from_list('drift', ['#293c92','#317ab2','#8bbbc9','#f6dfa1','#ef8b57','#ce3650'])
im = left.imshow(heat, origin='lower', extent=(5.5,25.5,-.5,30.5), aspect='auto',
                 interpolation='nearest', cmap=cmap, vmin=0, vmax=.30)
cb = fig.colorbar(im, cax=cax, ticks=[0,.1,.2,.3], extend='max')
cb.ax.set_yticklabels(['0.0','0.1','0.2',r'$\geq 0.30$'])
cb.ax.tick_params(labelsize=9, direction='in')
cb.set_label(r'$\overline{\Delta S}$', fontsize=11, labelpad=2)
left.axvline(17,color='#B8464A',lw=1.1,ls=(0,(4,3)),
    path_effects=[patheffects.Stroke(linewidth=2.3,foreground='white'),patheffects.Normal()])
left.set_ylabel(r'Start layer $\ell$')
left.set_yticks([0,5,10,15,20,25,30])
blue, green, boundary = '#356B98', '#419B70', '#B8464A'
right.plot(x, [r['output_side'] for r in series], color=blue, marker='s', ms=4.7,
           mfc='white', mew=1.1, lw=1.05, label='output-side', zorder=3)
right.plot(x, y, color=green, marker='o', ms=4.7, mfc='white', mew=1.1,
           ls='none', label='global', zorder=4)
for (lo,hi), style in zip([(6,17),(18,25)], ['--','-.']):
    f = fits[f'{lo}_{hi}']; grid=np.array([lo,hi])
    right.plot(grid, f['intercept']+f['slope']*grid, color='#444444', ls=style,
               lw=1.1, zorder=2)
right.axvline(17, color=boundary, ls=(0,(4,3)), lw=1.0, zorder=1)
right.set(xlim=(5.5,25.5), ylim=(.015,.265), ylabel=r'$\overline{\Delta S}$')
right.set_yticks([.04,.08,.12,.16,.20,.24])
right.legend(loc='upper left', frameon=False, fontsize=9.5, handlelength=1.5,
             labelspacing=.25, borderaxespad=.35)

# Match the approved Figure 3 accent exactly: upright N/B, accent above N only.
body=TextPath((0,0),r'$\mathrm{N}_{\mathrm{B}}=17$',size=10)
nb=TextPath((0,0),r'$\mathrm{N}$',size=10).get_extents()
accent=TextPath((0,0),'~',size=10,prop=FontProperties(family='Times New Roman'))
ab=accent.get_extents()
accent=accent.transformed(Affine2D().translate(-ab.x0,-ab.y0)
    .scale(.96*nb.width/ab.width,.17*nb.height/ab.height)
    .translate(nb.x0+.02*nb.width,nb.y1+.055*nb.height))
bounds=MplPath.make_compound_path(body,accent).get_extents()
area=DrawingArea(bounds.width,bounds.height,0,0)
shift=Affine2D().translate(-bounds.x0,-bounds.y0)
area.add_artist(PathPatch(body.transformed(shift),fc='black',ec='none'))
area.add_artist(PathPatch(accent.transformed(shift),fc='black',ec='black',lw=.16))
right.add_artist(AnnotationBbox(area,(15.9,.227),
    xycoords='data',box_alignment=(1,.5),frameon=False,pad=0))
right.annotate('',xy=(17,.227),xytext=(16,.227),
    arrowprops=dict(arrowstyle='-|>',color=boundary,lw=1.2,mutation_scale=10))
for ax,letter in [(left,'a'),(right,'b')]:
    ax.set_xlabel(r'$\mathrm{N}_{\mathrm{B}}$', labelpad=2)
    ax.set_xticks([6,9,13,17,21,25])
    ax.text(-.12,1.045,letter,transform=ax.transAxes,fontsize=13,weight='bold',
            va='top',fontfamily='Arial')
for ext in ['pdf','svg','png']:
    fig.savefig(OUT/f'fig4.{ext}',dpi=600)
plt.close(fig)
with Image.open(OUT/'fig4.png') as image:
    image.convert('L').save(OUT/'fig4_grayscale.png')
    image.thumbnail((1800,900)); image.save(OUT/'fig4_preview.png')
with (OUT/'fig4_series.csv').open('w',newline='') as stream:
    writer=csv.DictWriter(stream,fieldnames=['nb','global_drift','output_side'])
    writer.writeheader(); writer.writerows(series)
with (OUT/'fig4_profiles.csv').open('w',newline='') as stream:
    writer=csv.writer(stream);writer.writerow(['start_layer',*[f'NB{n}' for n in x]])
    writer.writerows([[l,*heat[l]] for l in range(31)])
manifest=dict(num_prompts=456,num_layers=32,global_pairs=496,output_side_pairs=34,
    fits=fits,slope_ratio=fits['18_25']['slope']/fits['6_17']['slope'],
    heatmap_range=[float(heat.min()),float(heat.max())],
    color_mapping='One common linear range 0–0.30; overflow shown and labeled on colorbar',
    color_saturated_pixels=int((heat>.30).sum()),color_total_pixels=int(heat.size),
    color_saturated_percent=float(100*(heat>.30).mean()),
    source_sha256=hashlib.sha256(raw_path.read_bytes()).hexdigest(),
    all_scalar_values_match_archived_csv=True,layer_pair_enumeration_verified=True,
    old_artwork_discrepancy='The previous output-side trace does not reproduce the documented average. Both panels now follow the original arrays and Supplemental S4 definitions.')
(OUT/'verification.json').write_text(json.dumps(manifest,indent=2))
print(json.dumps(manifest,indent=2))
