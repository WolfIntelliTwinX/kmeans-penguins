"""Demo: how does k-means++ pick its starting centers?

  1. First center: uniformly at random.
  2. For every penguin: D(x)² = squared distance to the nearest center chosen so far.
  3. Draw the next center at random with probability ∝ D(x)²
     ("roulette wheel": distant penguins get bigger slices).
  4. Repeat until k centers are chosen.

Then it's your turn:  python -m src.interactive  (pick starting centers by clicking)

    python -m src.demo_init              # GIF -> assets/kmeanspp_init.gif
    python -m src.demo_init --show       # live in a window
    python -m src.demo_init --seed 7     # a different random draw
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FuncAnimation
from matplotlib.colors import Normalize

from .data import FEATURE_LABELS, load_penguins
from .kmeans import kmeans_plusplus, squared_distances
from . import style as S

ASSETS = Path(__file__).resolve().parent.parent / "assets"


def build(seed: int = 3, k: int = 3, fps: float = 1.25, show: bool = False):
    S.apply_style()
    d = load_penguins()
    rng = np.random.default_rng(seed)
    C, steps = kmeans_plusplus(d.X, k, rng, return_steps=True)
    xlim, ylim = S.data_limits(d.X_mm)

    # frame plan: (step_idx, phase), repeated to set the timing
    # phase "probs" = show probabilities, "draw" = highlight the draw, "placed" = center placed
    plan = [(0, "intro")] * 3 + [(0, "draw")] * 2 + [(0, "placed")] * 2
    for s in range(1, k):
        plan += [(s, "probs")] * 4 + [(s, "draw")] * 3 + [(s, "placed")] * 2
    plan += [(k - 1, "final")] * 4 + [(k - 1, "you")] * 5

    fig = plt.figure(figsize=(12, 5.6), dpi=90)
    gs = fig.add_gridspec(1, 2, width_ratios=[1.6, 1], wspace=0.25,
                          left=0.06, right=0.97, top=0.80, bottom=0.11)
    ax, axw = fig.add_subplot(gs[0]), fig.add_subplot(gs[1])
    fig.suptitle("k-means++ initialization, step by step", x=0.06, ha="left", y=0.975,
                 fontsize=15, fontweight="bold")
    head = fig.text(0.06, 0.895, "", fontsize=12.5, fontweight="bold", color=S.TEXT)
    sub = fig.text(0.06, 0.85, "", fontsize=10.5, color=S.TEXT_MUTED)

    norm_cache = {}

    def draw(i):
        s, phase = plan[i]
        st = steps[s]
        chosen_before = st.chosen
        n_placed = s + (1 if phase in ("placed", "final", "you") else 0)
        placed = [steps[j].next_idx for j in range(n_placed)]

        ax.clear()
        axw.clear()
        ax.set_xlim(xlim)
        ax.set_ylim(ylim)
        ax.set_xlabel(FEATURE_LABELS[0])
        ax.set_ylabel(FEATURE_LABELS[1])

        show_probs = st.probs is not None and phase in ("probs", "draw")
        if show_probs:
            p = st.probs
            norm = norm_cache.setdefault(s, Normalize(0, p.max()))
            order = np.argsort(p)   # draw high probabilities on top
            ax.scatter(d.X_mm[order, 0], d.X_mm[order, 1], c=p[order], cmap=S.SEQ_BLUES, norm=norm,
                       s=14 + 260 * p[order] / p.max(), linewidths=0.5, edgecolors="white", zorder=3)
            # line to the nearest center for the drawn point
            nearest = squared_distances(d.X[[st.next_idx]], d.X[chosen_before]).argmin()
            if phase == "draw":
                a, b = d.X_mm[st.next_idx], d.X_mm[chosen_before[nearest]]
                ax.plot([a[0], b[0]], [a[1], b[1]], "--", color=S.TEXT, lw=1.2, zorder=4)
                mid = (a + b) / 2
                ax.text(mid[0], mid[1], " D(x)", fontsize=10, color=S.TEXT, zorder=6,
                        bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="none", alpha=0.85))
        else:
            ax.scatter(d.X_mm[:, 0], d.X_mm[:, 1], s=26, c=S.UNASSIGNED, linewidths=0.5,
                       edgecolors="white", zorder=3)

        if phase == "final" or phase == "you":
            Cs = d.X[placed]
            grid_x = np.linspace(*xlim, 160)
            grid_y = np.linspace(*ylim, 160)
            GX, GY = np.meshgrid(grid_x, grid_y)
            G = d.to_std(np.column_stack([GX.ravel(), GY.ravel()]))
            lab = squared_distances(G, Cs).argmin(axis=1).reshape(GX.shape)
            ax.imshow(S.region_image(lab, S.CLUSTER_COLORS), origin="lower", aspect="auto",
                      extent=(*xlim, *ylim), zorder=0)

        if phase == "draw":
            q = d.X_mm[st.next_idx]
            ax.scatter([q[0]], [q[1]], s=380, facecolors="none", edgecolors="#d1495b", linewidths=2.5, zorder=6)
        for j, idx in enumerate(placed):
            q = d.X_mm[idx]
            ax.scatter([q[0]], [q[1]], s=330, marker="X", c=S.CLUSTER_COLORS[j], edgecolors=S.TEXT,
                       linewidths=1.6, zorder=7)
            ax.text(q[0] + 0.5, q[1] + 0.15, f"Center {j + 1}", fontsize=10, fontweight="bold", zorder=8,
                    bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="none", alpha=0.85))

        # -------- right panel: roulette wheel as a stacked bar
        axw.set_yticks([])
        axw.grid(False)
        for sp in ("left",):
            axw.spines[sp].set_visible(False)
        if show_probs:
            p = st.probs
            order = np.argsort(-p)
            left = np.concatenate([[0], np.cumsum(p[order])[:-1]])
            cols = S.SEQ_BLUES(norm_cache[s](p[order]))
            axw.barh([0] * len(p), p[order], left=left, height=0.6, color=cols,
                     edgecolor="white", linewidth=0.3)
            axw.set_xlim(0, 1)
            axw.set_ylim(-1.3, 1.4)
            axw.set_xlabel("cumulative probability (penguins sorted by D(x)²)")
            axw.set_title("The \"roulette wheel\": slice width ∝ D(x)²", loc="left", fontsize=11)
            top10 = p[order][:int(0.1 * len(p))].sum()
            axw.text(0, 0.62, f"The 10 % most distant penguins\ntogether have a {100 * top10:.0f} % chance",
                     fontsize=10, color=S.TEXT, va="bottom")
            if phase == "draw":
                pos = int(np.where(order == st.next_idx)[0][0])
                u = left[pos] + p[st.next_idx] / 2
                axw.annotate(f"drawn: p = {100 * p[st.next_idx]:.2f} %", xy=(u, -0.32), xytext=(u, -1.05),
                             ha="center", fontsize=10.5, fontweight="bold", color="#d1495b",
                             arrowprops=dict(arrowstyle="-|>", color="#d1495b", lw=2))
        else:
            axw.set_xlim(0, 1)
            axw.set_ylim(-1.3, 1.4)
            axw.set_xticks([])
            axw.spines["bottom"].set_visible(False)
            if phase in ("intro", "draw", "placed") and s == 0:
                msg = ("Step 1\n\nThe first center is drawn\nuniformly at random:\n"
                       f"each of the {len(d.X)} penguins has\np = 1/{len(d.X)} ≈ {100 / len(d.X):.2f} %")
            elif phase == "placed":
                msg = f"Center {s + 1} placed.\n\nD(x)² is now recomputed –\nto whichever center is nearest."
            elif phase == "final":
                msg = ("Done: 3 well-spread starting centers.\n\nFrom here on, the regular Lloyd\n"
                       "algorithm takes over (assign ↔ update).")
            else:
                msg = ("Your turn!\n\nPick the starting centers yourself:\n\n"
                       "python -m src.interactive\n\n"
                       "(or in VS Code: Run & Debug →\n\"3 · Pick your own\")")
            axw.text(0.02, 0.5, msg, fontsize=12, color=S.TEXT, va="center", linespacing=1.5,
                     family="DejaVu Sans")

        # -------- texts
        if phase == "intro":
            head.set_text("Step 1: pick the first center at random")
            sub.set_text("Every penguin has the same chance")
        elif s == 0:
            head.set_text("Step 1: first center drawn")
            sub.set_text("From now on, the distance to the nearest center is what counts")
        elif phase == "probs":
            head.set_text(f"Step {s + 1}: probability ∝ D(x)²")
            sub.set_text("The farther a penguin is from its nearest center, the larger and darker its dot")
        elif phase == "draw":
            head.set_text(f"Step {s + 1}: draw")
            sub.set_text("Random number u ∈ [0, 1) → lands in one penguin's slice")
        elif phase == "placed":
            head.set_text(f"Center {s + 1} placed")
            sub.set_text("Distant regions are favored → centers rarely end up next to each other")
        elif phase == "final":
            head.set_text("Result: 3 starting centers")
            sub.set_text("Background = initial partition. By contrast, a purely random start can put all 3 centers in one corner")
        else:
            head.set_text("Now: pick your own")
            sub.set_text("Click 3 starting centers and watch whether K-Means finds the global optimum")
        return []

    anim = FuncAnimation(fig, draw, frames=len(plan), interval=1000 / fps, repeat=True)
    if show:
        plt.show()
        return anim
    ASSETS.mkdir(exist_ok=True)
    out = ASSETS / "kmeanspp_init.gif"
    S.save_gif(fig, draw, len(plan), out, fps)
    plt.close(fig)
    print(f"GIF saved: {out}")


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--seed", type=int, default=3)
    p.add_argument("--fps", type=float, default=1.25)
    p.add_argument("--show", action="store_true")
    a = p.parse_args(argv)
    _keep = build(seed=a.seed, fps=a.fps, show=a.show)


if __name__ == "__main__":
    main()
