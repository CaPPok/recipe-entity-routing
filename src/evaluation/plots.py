"""Publication graphics built only from validation records."""
import matplotlib
matplotlib.use("Agg")
import numpy as np
from matplotlib import pyplot as plt
from matplotlib.patches import FancyBboxPatch

from src.data.io import ROOT, TYPE_NAMES
from src.evaluation.figure import COLORS, MARKERS
from src.evaluation.reporting import FIGS, read_csv
from src.evaluation.study import resolve


def finish(fig, name):
    for ax in fig.axes:
        if ax.axison:
            ax.spines[["top","right"]].set_visible(False)
            ax.set_axisbelow(True)
            ax.grid(axis="y",color="#d9e1e7",lw=.6)
    fig.savefig(FIGS / (name+".png"),dpi=210,bbox_inches="tight",facecolor="white")
    plt.close(fig)


def series(ax, name, data, x, y, factor=1):
    rows = sorted((float(r[x]),factor*float(r[y])) for r in data if r["experiment"]==name)
    if rows:
        ax.plot(*zip(*rows),marker=MARKERS[name],color=COLORS[name],label=name,linewidth=1.6,markersize=4)


def architecture():
    fig, ax = plt.subplots(figsize=(8,3.3),layout="constrained")
    ax.set(xlim=(0,10),ylim=(0,4))
    ax.axis("off")
    def box(x,y,w,caption,color):
        ax.add_patch(FancyBboxPatch((x,y),w,.77,boxstyle="round,pad=0.05",fc=color,ec="none"))
        ax.text(x+w/2,y+.385,caption,ha="center",va="center",fontsize=9,weight="medium")
    def arrow(a,b):
        ax.annotate("",xy=b,xytext=a,arrowprops=dict(arrowstyle="->",color="#354457",lw=1.25))
    box(.1,1.64,1.65,"Sentence\n+ offsets","#dae5f3")
    box(2.23,2.87,2.1,"Embedding\n+ BiGRU","#cfefe8")
    box(4.94,2.87,2.24,"10 probabilities\nthreshold or top 1","#cfefe8")
    box(4.94,1.64,2.24,"Text + selected\ntype descriptions","#dee5ef")
    box(7.79,1.64,2.08,"Shared BERT\nO / B / I","#dee5ef")
    box(2.23,.32,2.1,"Joint BERT\n21 labels","#e6e2f6")
    box(7.79,.32,2.08,"Typed spans\noriginal offsets","#f6e6ca")
    for start,end in [((1.8,2.26),(2.2,3.18)),((4.39,3.25),(4.89,3.25)),((6.06,2.82),(6.06,2.46)),
                      ((1.81,2.02),(4.91,2.02)),((7.24,2.02),(7.75,2.02)),((8.83,1.6),(8.83,1.15)),
                      ((1.8,1.78),(2.2,.82)),((4.39,.71),(7.74,.71))]:
        arrow(start,end)
    ax.text(3.34,2.19,"E2 uses all 10",ha="center",size=9)
    ax.text(5.93,.87,"E1",ha="center",size=9)
    ax.text(8.8,3.23,"E4 / E5 / E6a / E6b",ha="center",size=9,color=COLORS["E5"])
    finish(fig,"architecture")


def figures(study, perf, stage, types):
    plt.rcParams.update({"font.size":9,"axes.labelcolor":"#26374a","lines.linewidth":1.5})
    architecture()
    fig, axes = plt.subplots(1,3,figsize=(10.5,3.1),layout="constrained")
    for seed in study["seeds"]:
        for name,path in resolve(study,seed).items():
            history = read_csv(path / "training_history.csv")
            if name in ("E1","E2"):
                for ax,key in zip(axes,["loss","val_f1"]):
                    ax.plot([int(r["epoch"]) for r in history],[float(r[key]) for r in history],
                            color=COLORS[name],marker=".",ls="-" if seed==42 else "--",label=f"{name} s{seed}")
            elif name=="E5":
                for key,c in zip(["train_loss","val_loss"],["#00796C","#a14d20"]):
                    axes[2].plot([int(r["epoch"]) for r in history],[float(r[key]) for r in history],
                                 color=c,ls="-" if seed==42 else "--",label=f"{key.split('_')[0]} s{seed}")
    for ax,label in zip(axes,["Token cross-entropy","Validation micro-F1","E5 objective"]):
        ax.set(title=label,xlabel="Epoch")
        ax.legend(frameon=False,fontsize=7)
    finish(fig,"learning")
    grid = read_csv(ROOT / study["primary"] / "threshold_sweep.csv")
    fig,axes = plt.subplots(1,2,figsize=(8,3.3),layout="constrained")
    for ax,metric,title in zip(axes,["f1","presence_recall"],["Exact micro-F1 (%)","Type-presence recall (%)"]):
        for n in ("E3","E4","E5","E6a","E6b"):
            series(ax,n,grid,"queries",metric,100)
        ax.set(xlabel="Selected types per sentence",ylabel=title,ylim=(70,101))
    axes[1].axhline(98,color="#536272",lw=1,ls="--")
    axes[0].legend(frameon=False,ncol=2,fontsize=8)
    finish(fig,"query_frontier")
    ok = [r for r in perf if r["status"]=="ok"]
    fig,axes = plt.subplots(1,2,figsize=(8,3.1),layout="constrained")
    for ax,y,label in zip(axes,["median_ms","sentences_per_second"],["Median ms per batch","Sentences per second"]):
        for n in ("E1","E2","E5","E6b"):
            series(ax,n,ok,"batch_size",y)
        ax.set(xscale="log",xlabel="Sentences per batch",ylabel=label)
        ax.set_xticks(study["benchmark"]["batches"],labels=study["benchmark"]["batches"])
    axes[0].legend(frameon=False,ncol=2)
    finish(fig,"scaling")
    fast = [r for r in stage if r["fast"]=="True"]
    fig,ax = plt.subplots(figsize=(8,3.1),layout="constrained")
    rows = sorted(fast,key=lambda r:(int(r["batch_size"]),r["experiment"]))
    left = np.zeros(len(rows))
    colors = ["#567ca9","#048272","#ec9d39","#8a599d","#c04932","#2a3f57","#80bbcd"]
    for s,c in zip(study["benchmark"]["profile_stages"],colors):
        values = np.array([float(r[s]) for r in rows])
        ax.barh(range(len(rows)),values,left=left,color=c,label=s.replace("_"," "))
        left += values
    ax.set_yticks(range(len(rows)),[f'{r["experiment"]}  /  {r["batch_size"]}' for r in rows])
    ax.set_xlabel("Sum of stage medians (ms, synchronized diagnostic)")
    ax.legend(loc="center left",bbox_to_anchor=(1,.5),frameon=False)
    finish(fig,"profile")
    fig,ax = plt.subplots(figsize=(8,3.6),layout="constrained")
    for i,n in enumerate(["E1","E2","E5"]):
        group = {r["type"]:r for r in types if r["experiment"]==n and r["seed"]==42}
        ax.barh(np.arange(10)+.24*(1-i),[100*group[t]["f1"] for t in TYPE_NAMES],height=.23,
                label=n,color=COLORS[n])
    ax.set_yticks(range(10),[f'{t.replace("ACTION_BY_","A. ")} ({group[t]["support"]})' for t in TYPE_NAMES])
    ax.set(xlim=(0,100),xlabel="Validation F1 (%)   /   gold support in parentheses")
    ax.legend(frameon=False,loc="upper center",bbox_to_anchor=(.5,1.15),ncol=3)
    finish(fig,"type_f1")
    # Use fixed live points from the same campaign, without mixing previous timings.
    metrics = {r["experiment"]:float(r["f1"])*100 for r in
               read_csv(ROOT/"reports/tables/extraction.csv") if r["seed"]=="42" and r["role"]=="fixed"}
    fig,axes = plt.subplots(1,2,figsize=(8,3.2),layout="constrained")
    for size,ax in zip((1,8),axes):
        for r in ok:
            if int(r["batch_size"])==size:
                n = r["experiment"]
                ax.scatter(float(r["median_ms"]),metrics[n],s=64,c=COLORS[n],marker=MARKERS[n],label=n)
        ax.set(xlabel="Median ms per batch",ylabel="Micro-F1 (%)",title=f"Batch {size}")
        ax.legend(frameon=False,ncol=2,loc="lower right",fontsize=8)
        ax.margins(.16,.2)
    finish(fig,"live_tradeoff")
