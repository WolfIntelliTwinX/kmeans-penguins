"""Pick your own: place starting centers with the mouse and watch K-Means run.

Controls in the window:
    left click   place a starting center (3 in total)
    right click  remove the last center
    h            toggle the k-means++ hint (dot size/color ∝ D(x)²)
    r            start over (also during the animation)
    s            save the current animation as a GIF (assets/my_choice.gif)

After the 3rd click the animation plays in the same window. At the end you see
whether your choice reached the global optimum or got stuck in a local one.
Tip for a local optimum: put two centers close together inside one group.

Without a mouse (e.g. for scripts/tests) – coordinates in mm:
    python -m src.interactive --points "35,20;45,15;50,19" --save assets/my_choice.gif
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np

from .data import FEATURE_LABELS, load_penguins
from .kmeans import KMeans, best_of_n, squared_distances
from .viz import KMeansAnimator
from . import style as S

ASSETS = Path(__file__).resolve().parent.parent / "assets"
K = 3


def run_kmeans(data, centers_mm):
    init = data.to_std(np.asarray(centers_mm, dtype=float))
    return KMeans(n_clusters=K, init=init).fit(data.X)


def report(model, ref):
    status = "global optimum ✓" if model.inertia_ <= ref * 1.001 else "LOCAL optimum ✗"
    print(f"  iterations: {model.n_iter_:>3}   inertia: {model.inertia_:.2f}   "
          f"(best known: {ref:.2f}) → {status}")


class ClickSelector:
    def __init__(self, data, ref_inertia, fps=8):
        S.apply_style()
        # free up matplotlib's default keys (h/r = home, s = save dialog)
        for km, keys in (("keymap.home", "hr"), ("keymap.save", "s")):
            plt.rcParams[km] = [k for k in plt.rcParams[km] if k not in keys]
        self.d, self.ref, self.fps = data, ref_inertia, fps
        self.fig = plt.figure(figsize=(12, 5.6), dpi=90)
        self.fig.canvas.manager.set_window_title("K-Means – pick your own starting centers")
        self.hint = True
        self.anim = None
        self.animator = None
        self.fig.canvas.mpl_connect("button_press_event", self.on_click)
        self.fig.canvas.mpl_connect("key_press_event", self.on_key)
        self.reset()

    # -------------------------------------------------------------- selection mode
    def reset(self):
        if self.anim is not None:
            self.anim.event_source.stop()
            self.anim = None
        self.animator = None
        self.centers: list[np.ndarray] = []
        self.fig.clear()
        self.ax = self.fig.add_axes((0.06, 0.11, 0.62, 0.69))
        self.fig.text(0.06, 0.955, "Pick 3 starting centers with the mouse", fontsize=15, fontweight="bold")
        self.fig.text(0.06, 0.895, "Left click = place · right click = undo · h = k-means++ hint · "
                                   "r = start over", fontsize=10.5, color=S.TEXT_MUTED)
        self.info = self.fig.text(0.72, 0.5, "", fontsize=11.5, va="center", linespacing=1.5, color=S.TEXT)
        self.redraw()

    def redraw(self):
        ax, d = self.ax, self.d
        ax.clear()
        xlim, ylim = S.data_limits(d.X_mm)
        ax.set_xlim(xlim)
        ax.set_ylim(ylim)
        ax.set_xlabel(FEATURE_LABELS[0])
        ax.set_ylabel(FEATURE_LABELS[1])

        if self.centers and self.hint:
            C = d.to_std(np.array(self.centers))
            d2 = squared_distances(d.X, C).min(axis=1)
            p = d2 / d2.sum()
            order = np.argsort(p)
            ax.scatter(d.X_mm[order, 0], d.X_mm[order, 1], c=p[order], cmap=S.SEQ_BLUES, vmin=0, vmax=p.max(),
                       s=14 + 200 * p[order] / p.max(), linewidths=0.5, edgecolors="white", zorder=2)
        else:
            ax.scatter(d.X_mm[:, 0], d.X_mm[:, 1], s=26, c=S.UNASSIGNED, linewidths=0.5,
                       edgecolors="white", zorder=2)
        for j, c in enumerate(self.centers):
            ax.scatter([c[0]], [c[1]], s=330, marker="X", c=S.CLUSTER_COLORS[j], edgecolors=S.TEXT,
                       linewidths=1.6, zorder=5)
            ax.text(c[0] + 0.5, c[1] + 0.15, f"Center {j}", fontsize=10, fontweight="bold", zorder=6,
                    bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="none", alpha=0.85))

        n = len(self.centers)
        msg = f"Placed: {n} / {K}\n\n"
        if n == 0:
            msg += "Click anywhere in the plot.\nCenters don't have to sit\non a penguin."
        elif self.hint:
            msg += ("Hint (k-means++):\nlarge, dark dots are far from\ntheir nearest center –\n"
                    "that's where k-means++ would\nmost likely put the next one.")
        else:
            msg += "Hint off (press h)."
        self.info.set_text(msg)
        self.fig.canvas.draw_idle()

    # -------------------------------------------------------------- events
    def on_click(self, ev):
        if self.animator is not None or ev.inaxes is not self.ax:
            return
        if ev.button == 1 and len(self.centers) < K:
            self.centers.append(np.array([ev.xdata, ev.ydata]))
        elif ev.button == 3 and self.centers:
            self.centers.pop()
        self.redraw()
        if len(self.centers) == K:
            self.start_animation()

    def on_key(self, ev):
        if ev.key == "r":
            self.reset()
        elif ev.key == "h" and self.animator is None:
            self.hint = not self.hint
            self.redraw()
        elif ev.key == "s" and self.animator is not None:
            out = ASSETS / "my_choice.gif"
            print(f"Saving {out} … (takes a few seconds)")
            save_gif_for(self.d, self.centers, self.ref, out, self.fps)
            print("  done.")

    # -------------------------------------------------------------- animation
    def start_animation(self):
        model = run_kmeans(self.d, self.centers)
        coords = "; ".join(f"({c[0]:.1f}, {c[1]:.1f})" for c in self.centers)
        print(f"\nYour starting centers [mm]: {coords}")
        report(model, self.ref)
        self.fig.clear()
        self.animator = KMeansAnimator(self.d, model, title="K-Means with your starting centers  "
                                                            "(r = start over · s = save as GIF)",
                                       reference_inertia=self.ref)
        self.animator.setup(fig=self.fig)
        self.anim = self.animator.animation(fps=self.fps, repeat=False)
        self.fig.canvas.draw_idle()


def save_gif_for(data, centers_mm, ref, out, fps=8):
    model = run_kmeans(data, centers_mm)
    anim = KMeansAnimator(data, model, title="K-Means with hand-picked starting centers",
                          reference_inertia=ref)
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    anim.save_gif(out, fps=fps)
    return model


def parse_points(s: str):
    pts = [tuple(float(v) for v in p.split(",")) for p in s.split(";") if p.strip()]
    if len(pts) != K or any(len(p) != 2 for p in pts):
        raise argparse.ArgumentTypeError(f'Expected {K} points in the format "x,y;x,y;x,y" (mm)')
    return pts


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--points", type=parse_points, help='3 starting centers in mm, e.g. "35,20;45,15;50,19"')
    p.add_argument("--save", type=Path, help="GIF path (only together with --points)")
    p.add_argument("--fps", type=int, default=8)
    a = p.parse_args(argv)

    data = load_penguins()
    ref = best_of_n(data.X, K, n_init=20).inertia_

    if a.points:
        if a.save:
            model = save_gif_for(data, a.points, ref, a.save, a.fps)
            print(f"GIF saved: {a.save}")
        else:
            model = run_kmeans(data, a.points)
            anim = KMeansAnimator(data, model, title="K-Means with hand-picked starting centers",
                                  reference_inertia=ref)
            anim.setup()
            _keep = anim.animation(a.fps, repeat=False)
            plt.show()
        report(model, ref)
        return

    if matplotlib.get_backend().lower() in ("agg", "pdf", "svg", "ps", "cairo", "template"):
        raise SystemExit("No interactive window available (backend: "
                         f"{matplotlib.get_backend()}). Use --points or run it locally in VS Code.")
    selector = ClickSelector(data, ref, fps=a.fps)
    plt.show()
    return selector


if __name__ == "__main__":
    main()
