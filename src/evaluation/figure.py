"""Plot the measured validation trade-off using only comparison artifacts."""
import csv

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D

from src.data.io import config, read_json

COLORS = {"E1": "#355790", "E2": "#182536", "E3": "#A4751B", "E4": "#6F50A2",
          "E5": "#00796C", "E6a": "#D25032", "E6b": "#4F8196"}
MARKERS = dict(zip(COLORS, "sD^oPXv", strict=True))


def plot_comparison(run):
    record = read_json(run / "completed.json")
    if record["split"] != "val" or record["run_id"] != run.name or "grid_points" not in record:
        raise ValueError("Expected a completed validation comparison")
    plan = config(run / "config.yaml")
    with (run / "summary.csv").open(encoding="utf-8") as stream:
        results = list(csv.DictReader(stream))
    with (run / "threshold_sweep.csv").open(encoding="utf-8") as stream:
        grid = list(csv.DictReader(stream))
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.8))
    fig.subplots_adjust(left=.07, right=.98, top=.75, bottom=.23, wspace=.31)
    fig.text(.07, .91, "Recipe entity extraction   /   Validation", size=17, weight="bold", color="#182536")
    fig.text(.07, .84, f"Seed {record['seed']}    •    Exact typed spans    •    Lower latency and higher F1 are better",
             size=10, color="#536171")
    for ax in axes:
        for edge in ax.spines.values():
            edge.set_visible(False)
        ax.grid(color="#E4E9EE", linewidth=.8)
        ax.set_axisbelow(True)
        ax.tick_params(length=0, pad=5, colors="#405166", labelsize=9)
    for batch, ax in zip((1, 8), axes[:2], strict=True):
        points = sorted((float(r["median_ms"]), 100 * float(r["f1"]), r["experiment"])
                        for r in results if int(r["batch_size"]) == batch)
        frontier = []
        for ms, f1, name in points:
            if not frontier or f1 > frontier[-1][1]:
                frontier.append((ms, f1))
            ax.scatter(ms, f1, color=COLORS[name], marker=MARKERS[name], s=84,
                       edgecolor="white", linewidth=.8, zorder=3)
        ax.plot(*zip(*frontier), color="#7A8794", linestyle="--", linewidth=1.1)
        # Label overlapping markers without moving them away from their true F1.
        groups = []
        gap = .10 * (points[-1][0] - points[0][0])
        for ms, f1, name in points:
            if groups and groups[-1][1] == f1 and ms - groups[-1][0] <= gap:
                groups[-1][0] = ms
                groups[-1][2].append(name)
            else:
                groups.append([ms, f1, [name]])
        for ms, f1, names in groups:
            if len(names) > 1:
                ax.annotate(" / ".join(names), (ms, f1), xytext=(3, -20), ha="right",
                            textcoords="offset points", color="#405166", fontsize=8)
        ax.set_title(f"Batch {batch}    /    live inference", loc="left", size=11, weight="bold")
        ax.set_xlabel("Median ms per batch", labelpad=8)
        ax.ticklabel_format(axis="y", useOffset=False)
        ax.margins(.12, .18)
    axes[0].set_ylabel("Entity micro-F1 (%)", labelpad=7)
    for name in list(COLORS)[2:]:
        points = sorted((float(r["queries"]), 100 * float(r["presence_recall"]))
                        for r in grid if r["experiment"] == name)
        axes[2].plot(*zip(*points), color=COLORS[name], marker=MARKERS[name], markersize=4, linewidth=1.2)
    axes[2].axhline(100 * plan["min_presence_recall"], color="#7A8794", ls="--", lw=1.1)
    axes[2].set_title("Type recall (%)    /    sweep", loc="left", size=11, weight="bold")
    axes[2].set_xlabel("Mean selected types per sentence", labelpad=8)
    axes[2].set_ylim(0, 105)
    handles = [Line2D([], [], color=c, marker=MARKERS[n], linestyle="none", markersize=8, label=n)
               for n, c in COLORS.items()]
    fig.legend(handles=handles, loc="lower center", ncol=len(handles), frameon=False, bbox_to_anchor=(.5,.015))
    fig.savefig(run / "validation_tradeoff.png", dpi=180)
    plt.close(fig)
