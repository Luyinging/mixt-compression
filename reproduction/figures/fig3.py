"""Rebuild Figure 3 from observed records for discussion; no TeX edits."""
from pathlib import Path
import csv
import json
import hashlib
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.markers import MarkerStyle
from matplotlib.path import Path as MarkerPath
from matplotlib.textpath import TextPath
from matplotlib.font_manager import FontProperties
from matplotlib.transforms import Affine2D
from matplotlib.patches import PathPatch
from matplotlib.offsetbox import DrawingArea, AnnotationBbox
from PIL import Image

import argparse
parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('--out',type=Path,default=Path('outputs/fig3'))
OUT=parser.parse_args().out;OUT.mkdir(parents=True,exist_ok=True)
AUDIT=Path(__file__).resolve().parents[2]/'source_data/D2'
SRC=AUDIT
audit = json.loads((AUDIT / "numerical_audit.json").read_text())
dense = audit["fig3"]["variants"]["figure_legend_18_with_verified_original_llama"]["models"]
llama = json.loads((SRC / "mmlu_distribution_summary.json").read_text())["results"]
qwen = json.loads((SRC / "mmlu_distribution_summary_qwen.json").read_text())["results"]

plt.rcParams.update({
    "font.family": "Times New Roman", "font.size": 10,
    "mathtext.fontset": "stix",
    "axes.labelsize": 11, "axes.titlesize": 10,
    "xtick.labelsize": 10, "ytick.labelsize": 10,
    "axes.spines.top": True, "axes.spines.right": True,
    "axes.linewidth": 1.0, "legend.frameon": True,
    "xtick.direction": "in", "ytick.direction": "in",
    "xtick.major.width": 1.0, "ytick.major.width": 1.0,
    "pdf.fonttype": 42, "svg.fonttype": "none",
    "figure.facecolor": "white", "axes.facecolor": "white",
    "savefig.facecolor": "white", "axes.unicode_minus": False,
})

names = {
    "opt-125m": "OPT-125M", "opt-350m": "OPT-350M",
    "phi-2": "Phi-2", "phi-3-mini-4k-instruct": "Phi-3-mini-4k-Instruct",
    "smollm2-1.7b-instruct": "SmolLM2-1.7B-Instruct",
    "qwen2-0.5b-instruct": "Qwen2-0.5B-Instruct",
    "qwen1.5-0.5b-chat": "Qwen1.5-0.5B-Chat",
    "qwen1.5-1.8b-chat": "Qwen1.5-1.8B-Chat",
    "qwen2.5-0.5b-instruct": "Qwen2.5-0.5B-Instruct",
    "qwen2.5-1.5b-instruct": "Qwen2.5-1.5B-Instruct",
    "qwen2.5-3b-instruct": "Qwen2.5-3B-Instruct",
    "qwen2.5-7b-instruct": "Qwen2.5-7B-Instruct",
    "qwen3-0.6b": "Qwen3-0.6B", "qwen3-1.7b": "Qwen3-1.7B",
    "qwen3-4b": "Qwen3-4B", "qwen3-8b": "Qwen3-8B",
    "llama-3.1-8b-instruct": "LLaMA3.1-8B-Instruct",
    "llama2-7b-original": "LLaMA2-7B (dense)",
}
dense = sorted(dense, key=lambda r: r["accuracy"])


def inset_lines(outer, cross=False):
    marker = MarkerStyle(outer)
    shape = marker.get_path().transformed(marker.get_transform())
    horizontal = MarkerPath([[-.28,0],[.28,0]], [MarkerPath.MOVETO,MarkerPath.LINETO])
    parts = [shape,horizontal]
    if cross:
        parts.append(MarkerPath([[0,-.28],[0,.28]], [MarkerPath.MOVETO,MarkerPath.LINETO]))
    return MarkerPath.make_compound_path(*parts)


marker_map = {
    "opt-125m":"s", "opt-350m":"o", "qwen1.5-0.5b-chat":"^",
    "qwen2-0.5b-instruct":"v", "qwen1.5-1.8b-chat":"D", "qwen3-0.6b":"<",
    "qwen2.5-0.5b-instruct":">", "smollm2-1.7b-instruct":inset_lines("h", True),
    "llama2-7b-original":inset_lines("o"), "phi-2":(8,1,0), "qwen3-1.7b":"p",
    "qwen2.5-1.5b-instruct":inset_lines("o", True), "qwen2.5-3b-instruct":"+",
    "llama-3.1-8b-instruct":"x", "qwen3-4b":(6,2,0),
    "phi-3-mini-4k-instruct":"_", "qwen2.5-7b-instruct":"|",
    "qwen3-8b":inset_lines("s", True),
}
palette = ["#B14B59", "#527F9A", "#C5A13C", "#55956B", "#86718B", "#9D8784",
           "#B96976", "#6A87AD", "#B8A157", "#AE773F", "#448D91", "#79689B",
           "#958777", "#99515D", "#7B9992", "#B4A34F", "#A55460", "#658CA9"]
styles = {name:(marker,palette[i]) for i,(name,marker) in enumerate(marker_map.items())}
# Every model has a distinct geometric path, independent of its color or fill.
geometries=[]
for marker in [*marker_map.values(),"*",(6,1,0)]:
    ms=MarkerStyle(marker); path=ms.get_path().transformed(ms.get_transform())
    geometries.append((np.round(path.vertices,6).tobytes(), None if path.codes is None else path.codes.tobytes()))
assert len(set(geometries)) == 20
MIXT = "#B8464A"
LINE = "#A36670"
SHADE = "#EDD5D9"
mix = []
for label, rows, nb, fill in [("LLaMA2-7B MixT", llama, 17, True),
                              ("Qwen3-8B MixT", qwen, 11, False)]:
    r = next(r for r in rows if r["model_name"] == f"c{nb:02d}")
    mix.append(dict(name=label, accuracy=r["avg_accuracy"],
                    oe=r["entropy4_over_log4"], pe=r["pe_mmlu_over_log4"],
                    nb=nb, fill=fill, num_total_samples=r["num_total_samples"]))

fits = {}
xx = np.array([r["accuracy"] for r in dense])
for metric in ["oe", "transformed_pe"]:
    yy = np.array([r["oe"] if metric == "oe" else -np.log10(1-r["pe"])
                   for r in dense])
    X = np.column_stack([np.ones(len(xx)), xx])
    beta = np.linalg.lstsq(X, yy, rcond=None)[0]
    residuals = yy-X@beta
    s = np.sqrt(np.sum(residuals**2)/(len(xx)-2))
    fits[metric] = dict(n=len(xx), intercept=float(beta[0]), slope=float(beta[1]),
                        residual_sd=float(s), full_band_width=float(2*s),
                        r_squared=float(1-np.sum(residuals**2)/np.sum((yy-yy.mean())**2)))


def panel_label(ax, letter):
    ax.text(-.12, 1.045, letter, transform=ax.transAxes,
            fontsize=13, weight="bold", va="top", fontfamily="Arial")


def scatter_panel(ax, metric, letter):
    fit = fits[metric]
    grid = np.linspace(.20, .80, 301)
    mid = fit["intercept"]+fit["slope"]*grid
    ax.fill_between(grid, mid-fit["residual_sd"], mid+fit["residual_sd"],
                    color=SHADE, alpha=.75, edgecolor="none", zorder=0)
    ax.plot(grid, mid, color=LINE, lw=1.1, zorder=1)
    for r in dense:
        marker, color = styles[r["name"]]
        y = r["oe"] if metric == "oe" else -np.log10(1-r["pe"])
        ax.plot(r["accuracy"], y, marker=marker, ms=5.7, ls="none",
                mfc="white", mec=color, color=color, mew=1.0, zorder=3)
    for r in mix:
        y = r["oe"] if metric == "oe" else -np.log10(1-r["pe"])
        ax.scatter(r["accuracy"], y, marker="*" if r["fill"] else (6,1,0), s=95,
                   facecolor=MIXT if r["fill"] else "white",
                   edgecolor=MIXT, lw=1.15, zorder=5)
    if metric == "oe":
        ax.set_ylim(.03, .90)
        ax.set_yticks([.2,.4,.6,.8])
    else:
        ax.set_ylim(0, 3.35)
        ax.set_yticks([0,1,2,3])
    ax.set_xlim(.20,.80)
    ax.set_xticks([.2,.4,.6,.8])
    ax.set_xlabel("accuracy")
    panel_label(ax, letter)


def sweep_panel(ax, rows, nbmax, boundary, model, letter):
    rows = [r for r in rows if r["model_name"] == "orig" or int(r["model_name"][1:]) <= nbmax]
    x = [0 if r["model_name"] == "orig" else int(r["model_name"][1:]) for r in rows]
    for key, color, marker, name in [
        ("avg_accuracy", "#53575D", "s", "Accuracy"),
        ("entropy4_over_log4", "#B66C74", "o", "OE"),
        ("pe_mmlu_over_log4", "#4F83B3", "^", "PE")]:
        ax.plot(x, [r[key] for r in rows], color=color, marker=marker,
                ms=4.7, mfc="white", mew=.95, lw=1.05, label=name.lower() if name=="Accuracy" else name)
    ax.axvline(boundary, color=MIXT, ls=(0,(4,3)), lw=1)
    # Match the reference figures' accent width and height relative to N.
    # The accent's entire horizontal extent lies within N, excluding subscript B.
    body=TextPath((0,0),rf"$\mathrm{{N}}_{{\mathrm{{B}}}}={boundary}$",size=10)
    n_bounds=TextPath((0,0),r"$\mathrm{N}$",size=10).get_extents()
    accent=TextPath((0,0),"~",size=10,prop=FontProperties(family="Times New Roman"))
    a_bounds=accent.get_extents()
    accent=accent.transformed(Affine2D().translate(-a_bounds.x0,-a_bounds.y0)
        .scale(.96*n_bounds.width/a_bounds.width,.17*n_bounds.height/a_bounds.height)
        .translate(n_bounds.x0+.02*n_bounds.width,n_bounds.y1+.055*n_bounds.height))
    bounds=MarkerPath.make_compound_path(body,accent).get_extents()
    area=DrawingArea(bounds.width,bounds.height,0,0)
    shift=Affine2D().translate(-bounds.x0,-bounds.y0)
    area.add_artist(PathPatch(body.transformed(shift),fc="black",ec="none"))
    area.add_artist(PathPatch(accent.transformed(shift),fc="black",ec="black",lw=.16))
    y=.84 if nbmax==19 else .68
    ax.add_artist(AnnotationBbox(area,(boundary,y),xybox=(boundary-1.2,y),
        xycoords="data",boxcoords="data",box_alignment=(1,.5),frameon=False,pad=0,
        arrowprops=dict(arrowstyle="-|>",color=MIXT,lw=1.2)))
    ax.set(xlim=(-.35,nbmax+.35), ylim=(.02,1.025) if nbmax==19 else (.20,1.025), xlabel=r"$\mathrm{N}_{\mathrm{B}}$")
    ax.set_xticks([0,6,12,18] if nbmax == 19 else [0,6,12,18,24,30])
    ax.set_yticks([.2,.4,.6,.8,1])
    panel_label(ax, letter)


def model_legends(left,right):
    def handle(name):
        marker,color=styles[name]
        label=names[name].replace("-Instruct","").replace("-Chat","").replace(" (dense)","")
        return Line2D([],[],color=color,marker=marker,mfc="white",ls="none",ms=5.3,label=label)
    ordered=list(marker_map)
    options=dict(fontsize=8.0,handletextpad=.45,handlelength=1.0,labelspacing=.32,
                 borderpad=.3,facecolor="#E9EDF5",edgecolor="none",framealpha=.78)
    left.legend(handles=[handle(n) for n in ordered[:9]],loc="lower left",**options)
    top=right.legend(handles=[handle(n) for n in ordered[9:15]],loc="upper left",**options)
    right.add_artist(top)
    lower=[]
    for r in mix:
        lower.append(Line2D([],[],color=MIXT,marker="*" if r["fill"] else (6,1,0),ls="none",ms=7,
                            mfc=MIXT if r["fill"] else "white",label=r["name"]))
    lower += [handle(n) for n in ordered[15:]]
    right.legend(handles=lower,loc="lower right",**options)


def export(fig, stem):
    for ext in ["pdf","svg","png"]:
        fig.savefig(OUT / f"{stem}.{ext}", dpi=240)
    Image.open(OUT/f"{stem}.png").convert("L").save(OUT/f"{stem}_grayscale.png")


fig,axs=plt.subplots(2,2,figsize=(183/25.4,125/25.4))
fig.subplots_adjust(left=.065,right=.985,top=.96,bottom=.10,hspace=.25,wspace=.18)
sweep_panel(axs[0,0],qwen,19,11,"Qwen3-8B", "a")
sweep_panel(axs[0,1],llama,31,17,"LLaMA2-7B", "b")
scatter_panel(axs[1,0],"oe","c")
scatter_panel(axs[1,1],"transformed_pe","d")
axs[0,0].legend(loc="center left",bbox_to_anchor=(.055,.44),fontsize=10,frameon=False,
                handlelength=2.0,handletextpad=.5,labelspacing=.3)
model_legends(axs[1,0],axs[1,1])
export(fig,"fig3_redraw")
plt.close(fig)

fig,axs=plt.subplots(1,2,figsize=(183/25.4,67/25.4))
fig.subplots_adjust(left=.065,right=.985,top=.92,bottom=.19,wspace=.18)
scatter_panel(axs[0],"oe","c")
scatter_panel(axs[1],"transformed_pe","d")
model_legends(axs[0],axs[1])
export(fig,"fig3_cd_detail")
plt.close(fig)

records=[]
for r in dense:
    records.append({**r,"group":"dense_reference","nb":0,
                    "transformed_pe":float(-np.log10(1-r["pe"]))})
for r in mix:
    records.append({k:v for k,v in {**r,"group":"mixt_boundary","num_fewshot":5,
                    "transformed_pe":float(-np.log10(1-r["pe"]))}.items() if k!="fill"})
fields=["group","name","nb","num_fewshot","num_total_samples","accuracy","oe","pe","transformed_pe"]
with (OUT/"fig3_cd_source.csv").open("w",newline="") as f:
    writer=csv.DictWriter(f,fieldnames=fields);writer.writeheader();writer.writerows(records)
with (OUT/"fig3_ab_source.csv").open("w",newline="") as f:
    writer=csv.DictWriter(f,fieldnames=["model","nb","displayed","num_total_samples","accuracy","oe","pe"])
    writer.writeheader()
    for model,rows,nbmax in [("Qwen3-8B",qwen,19),("LLaMA2-7B",llama,31)]:
        for r in rows:
            nb=0 if r["model_name"]=="orig" else int(r["model_name"][1:])
            writer.writerow(dict(model=model,nb=nb,displayed=nb<=nbmax,
                                 num_total_samples=r["num_total_samples"],accuracy=r["avg_accuracy"],
                                 oe=r["entropy4_over_log4"],pe=r["pe_mmlu_over_log4"]))
(OUT/"fit_statistics.json").write_text(json.dumps({"fits":fits,
    "band_definition":"OLS line +/- sqrt(SSE/(n-2)); empirical scatter band, not CI or PI",
    "n_dense":18,"mixt_in_fit":False,
    "source_sha256":{p.name:hashlib.sha256(p.read_bytes()).hexdigest()
                     for p in [AUDIT/"numerical_audit.json",SRC/"mmlu_distribution_summary.json",SRC/"mmlu_distribution_summary_qwen.json"]}},indent=2))
print(json.dumps(fits,indent=2))
