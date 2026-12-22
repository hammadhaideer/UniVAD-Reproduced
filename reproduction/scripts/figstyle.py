"""Shared figure style for all *-Reproduced repositories (identical file in every repo: reproduction/scripts/figstyle.py).
Every results figure: same size/dpi, same two colours (paper grey, reproduced blue), same fonts, value labels on bars,
title '<METHOD> (reproduced): paper vs reproduced', footer naming the protocol. Bars start at a stated non-zero baseline."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

PAPER, MINE, INK, GRID = "#9aa5b1", "#1f6fb2", "#1d2733", "#e6e9ed"


def apply():
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.edgecolor": INK, "axes.labelcolor": INK,
                         "xtick.color": INK, "ytick.color": INK, "axes.titleweight": "bold", "axes.titlesize": 10.5,
                         "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "axes.axisbelow": True,
                         "grid.color": GRID, "grid.linewidth": 0.8, "figure.dpi": 100})


def panel(ax, items, title, floor):
    """items: list of (label, paper, mine, std_or_None). One grouped-bar panel with value labels."""
    for i, (lab, p, m, sd) in enumerate(items):
        ax.bar(i - 0.2, p, 0.38, color=PAPER, label="paper" if i == 0 else None)
        ax.bar(i + 0.2, m, 0.38, color=MINE, yerr=sd or 0, capsize=2, ecolor=INK, label="reproduced" if i == 0 else None)
        ax.text(i - 0.2, p + 0.4, f"{p:.1f}", ha="center", va="bottom", fontsize=6.5, color="#5b6672")
        ax.text(i + 0.2, m + (sd or 0) + 0.4, f"{m:.1f}", ha="center", va="bottom", fontsize=6.5, color=MINE)
    ax.set_xticks(range(len(items))); ax.set_xticklabels([x[0] for x in items], fontsize=7)
    ax.set_ylim(floor, min(103, max(max(x[1], x[2] + (x[3] or 0)) for x in items) + 6)); ax.set_title(title, loc="left"); ax.set_ylabel(f"% (axis starts at {floor:g})")


def finish(fig, axes, method, footer, path):
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, frameon=False, fontsize=9, ncol=2, loc="upper right", bbox_to_anchor=(0.99, 0.995))
    fig.suptitle(f"{method} (reproduced): paper vs reproduced", x=0.01, ha="left", fontsize=12, fontweight="bold", color=INK)
    fig.text(0.01, 0.005, footer, fontsize=7, color="#5b6672", ha="left", va="bottom")
    fig.tight_layout(rect=(0, 0.03, 1, 0.95))
    fig.savefig(path, dpi=200, facecolor="white")
