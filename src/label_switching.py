"""Label switching, made visible.

Three K-Means runs with different random starts find the *same* partition
of the penguins but number the clusters differently each time.
For every run the animation shows:
  1. raw cluster numbers + species × cluster table (matches are NOT on the diagonal)
  2. Hungarian matching highlights the best one-to-one assignment
  3. columns reordered -> diagonal; penguins in species colors

Writes assets/label_switching.gif and assets/label_switching_overview.png.

    python -m src.label_switching           # GIF + PNG
    python -m src.label_switching --show    # live in a window
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FuncAnimation
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle

from .data import FEATURE_LABELS, SPECIES, load_penguins
from .kmeans import KMeans
from .matching import adjusted_rand_index, confusion, hungarian_mapping
from . import style as S

ASSETS = Path(__file__).resolve().parent.parent / "assets"


def find_runs(X, y, n_runs=3, init="random", max_seed=200):
    """Find seeds whose runs number the clusters differently (different mappings)."""
    runs, seen = [], set()
    for seed in range(max_seed):
        m = KMeans(3, init=init, random_state=seed).fit(X)
        mp = tuple(hungarian_mapping(y, m.labels_))
        if mp not in seen:
            seen.add(mp)
            runs.append((seed, m, np.array(mp)))
        if len(runs) == n_runs:
            break
    return runs


# ------------------------------------------------------------------ Drawing
def draw_scatter(ax, d, labels, mapping, matched: bool, title: str, legend: bool = True):
    ax.clear()
    ax.grid(True)
    for j in range(3):
        m = labels == j
        col = S.SPECIES_COLORS[mapping[j]] if matched else S.CLUSTER_COLORS[j]
        ax.scatter(d.X_mm[m, 0], d.X_mm[m, 1], s=26, marker=S.CLUSTER_MARKERS[j], c=col,
                   linewidths=0.5, edgecolors="white", zorder=3)
        c = d.X_mm[m].mean(axis=0)
        txt = f"{j} → {SPECIES[mapping[j]]}" if matched else f"Cluster {j}"
        ax.text(c[0], c[1], txt, ha="center", va="center", fontsize=10, fontweight="bold", color=S.TEXT,
                zorder=5, bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="none", alpha=0.9))
    ax.set_xlabel(FEATURE_LABELS[0])
    ax.set_ylabel(FEATURE_LABELS[1])
    ax.set_title(title, loc="left", fontsize=11)
    if not legend:
        return
    if matched:
        h = [Line2D([], [], ls="", marker=S.CLUSTER_MARKERS[j], color=S.SPECIES_COLORS[mapping[j]], ms=7,
                    label=f"Cluster {j} → {SPECIES[mapping[j]]}") for j in range(3)]
    else:
        h = [Line2D([], [], ls="", marker=S.CLUSTER_MARKERS[j], color=S.CLUSTER_COLORS[j], ms=7,
                    label=f"Cluster {j}") for j in range(3)]
    ax.legend(handles=h, loc="lower right", fontsize=8.5, handletextpad=0.3,
              frameon=True, framealpha=0.9, edgecolor="none")


def draw_matrix(ax, y, labels, mapping, stage: int, title: str):
    """stage 0 = raw, 1 = matching highlighted, 2 = columns reordered."""
    ax.clear()
    ax.grid(False)
    M = confusion(y, labels)
    order = np.argsort(mapping) if stage == 2 else np.arange(3)   # column i = cluster for species i
    Mo = M[:, order]
    ax.imshow(Mo, cmap=S.SEQ_BLUES, vmin=0, vmax=M.max())
    for i in range(3):
        for jj in range(3):
            v = Mo[i, jj]
            ax.text(jj, i, str(v), ha="center", va="center", fontsize=13, fontweight="bold",
                    color="white" if v > 0.55 * M.max() else S.TEXT)
    if stage >= 1:   # frame the selected cells
        for c in range(3):
            col_pos = int(np.where(order == c)[0][0])
            ax.add_patch(Rectangle((col_pos - 0.48, mapping[c] - 0.48), 0.96, 0.96, fill=False,
                                   ec="#d1495b" if stage == 1 else S.TEXT, lw=3, zorder=4))
    ax.set_yticks(range(3), SPECIES)
    labels_x = [f"Cluster {c}" + (f"\n(= {SPECIES[mapping[c]]})" if stage == 2 else "") for c in order]
    ax.set_xticks(range(3), labels_x)
    for pos, c in enumerate(order):   # marker as color key above the column
        ax.scatter([pos], [-0.75], marker=S.CLUSTER_MARKERS[c], s=70, clip_on=False,
                   c=S.SPECIES_COLORS[mapping[c]] if stage == 2 else S.CLUSTER_COLORS[c],
                   edgecolors="white", zorder=5)
    ax.set_ylim(2.5, -0.95)
    ax.set_xlabel("K-Means cluster")
    ax.set_ylabel("true species")
    ax.set_title(title, loc="left", fontsize=11)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.tick_params(length=0)


def build(show=False, fps=1):
    S.apply_style()
    d = load_penguins()
    runs = find_runs(d.X, d.y)
    ref = runs[0][1].labels_
    ari_runs = [adjusted_rand_index(ref, m.labels_) for _, m, _ in runs]

    fig = plt.figure(figsize=(12, 5.6), dpi=90)
    gs = fig.add_gridspec(1, 2, width_ratios=[1.45, 1], wspace=0.28,
                          left=0.06, right=0.97, top=0.76, bottom=0.13)
    ax_s, ax_m = fig.add_subplot(gs[0]), fig.add_subplot(gs[1])
    fig.suptitle("Label Switching in K-Means", x=0.06, ha="left", y=0.975, fontsize=15, fontweight="bold")
    head = fig.text(0.06, 0.89, "", fontsize=12.5, fontweight="bold", color=S.TEXT)
    sub = fig.text(0.06, 0.845, "", fontsize=10.5, color=S.TEXT_MUTED)

    # frame plan: (run_idx, stage), repeated to set the timing
    plan = []
    for r in range(len(runs)):
        plan += [(r, 0)] * 4 + [(r, 1)] * 3 + [(r, 2)] * 4
    plan += [(-1, 3)] * 6

    def frame(i):
        r, stage = plan[i]
        if stage == 3:
            seeds = ", ".join(str(s) for s, _, _ in runs)
            head.set_text("Takeaway: same partition, different names")
            sub.set_text(f"Seeds {seeds}: ARI between runs = "
                         f"{', '.join(f'{a:.2f}' for a in ari_runs)} · accuracy only makes sense after matching")
            seed, m, mp = runs[0]
            draw_scatter(ax_s, d, m.labels_, mp, True, "After matching, all runs look identical")
            draw_matrix(ax_m, d.y, m.labels_, mp, 2, "Diagonal = correctly assigned")
            return []
        seed, m, mp = runs[r]
        names = ", ".join(f"{c}→{SPECIES[mp[c]]}" for c in range(3))
        if stage == 0:
            head.set_text(f"Run {r + 1}/{len(runs)} (seed = {seed}): raw cluster numbers")
            sub.set_text("K-Means numbers clusters arbitrarily – the matches are not on the diagonal")
            draw_scatter(ax_s, d, m.labels_, mp, False, "Penguins by cluster number")
            draw_matrix(ax_m, d.y, m.labels_, mp, 0, "Species × cluster table")
        elif stage == 1:
            head.set_text(f"Run {r + 1}/{len(runs)}: Hungarian matching")
            sub.set_text(f"Best one-to-one assignment (max. sum of the highlighted cells): {names}")
            draw_scatter(ax_s, d, m.labels_, mp, False, "Penguins by cluster number")
            draw_matrix(ax_m, d.y, m.labels_, mp, 1, "Exactly one cell per row & column")
        else:
            acc = np.mean(mp[m.labels_] == d.y)
            head.set_text(f"Run {r + 1}/{len(runs)}: after renaming")
            sub.set_text(f"Columns reordered → matches on the diagonal · accuracy = {100 * acc:.1f} %")
            draw_scatter(ax_s, d, m.labels_, mp, True, "Penguins in species colors")
            draw_matrix(ax_m, d.y, m.labels_, mp, 2, "Table after matching")
        return []

    anim = FuncAnimation(fig, frame, frames=len(plan), interval=1000 / fps, repeat=True)
    if show:
        plt.show()
        return anim
    ASSETS.mkdir(exist_ok=True)
    S.save_gif(fig, frame, len(plan), ASSETS / "label_switching.gif", fps)
    plt.close(fig)
    print(f"GIF saved: {ASSETS / 'label_switching.gif'}")

    # static overview: raw on top, after matching below
    fig, axes = plt.subplots(2, len(runs), figsize=(4.2 * len(runs), 8.2), dpi=110)
    for c, (seed, m, mp) in enumerate(runs):
        draw_scatter(axes[0, c], d, m.labels_, mp, False, f"Run {c + 1} (seed {seed}): raw", legend=False)
        draw_scatter(axes[1, c], d, m.labels_, mp, True, f"Run {c + 1}: after Hungarian matching", legend=False)
    fig.suptitle("Same partition, different numbers – raw on top, after matching below",
                 x=0.02, ha="left", fontsize=14, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(ASSETS / "label_switching_overview.png")
    plt.close(fig)
    print(f"PNG saved: {ASSETS / 'label_switching_overview.png'}")


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--show", action="store_true")
    p.add_argument("--fps", type=float, default=1.0)
    a = p.parse_args(argv)
    _keep = build(show=a.show, fps=a.fps)


if __name__ == "__main__":
    main()
