"""Renderer for the K-Means animation.

Builds a list of frames from the ``history`` of a KMeans run. The same class
produces the GIF (animate.py) and the live animation in a window
(interactive.py).

Per iteration:
  1. Assignment – penguins take the color of their nearest center
  2. Update     – centers glide to the mean of their penguins (interpolated)
At the end: label switching (cluster -> species via Hungarian matching) and a
comparison with the true species.
"""
from __future__ import annotations

from dataclasses import dataclass

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FuncAnimation
from matplotlib.lines import Line2D

from .data import FEATURE_LABELS, SPECIES, PenguinData
from .kmeans import KMeans, squared_distances
from .matching import adjusted_rand_index, hungarian_mapping
from . import style as S


@dataclass
class Frame:
    centroids: np.ndarray          # standardized, (k, 2)
    labels: np.ndarray | None      # cluster per point, or None (= grey)
    mode: str                      # "start" | "assign" | "update" | "done" | "mapping" | "compare"
    iteration: int                 # 0 = start
    n_inertia: int                 # how many inertia values are visible
    trail_len: int                 # how many trail points (incl. current) are visible
    headline: str
    subline: str


class KMeansAnimator:
    def __init__(self, data: PenguinData, model: KMeans, title: str = "K-Means on Palmer Penguins",
                 hold_start: int = 6, hold_assign: int = 4, update_steps: int = 6,
                 hold_end: int = 10, grid_res: int = 180, reference_inertia: float | None = None):
        S.apply_style()
        self.d, self.m, self.title = data, model, title
        self.k = model.n_clusters
        self.H = model.history
        self.reference_inertia = reference_inertia   # inertia of the best known run
        self.hold_start, self.hold_assign = hold_start, hold_assign
        self.update_steps, self.hold_end = update_steps, hold_end

        # grid for the decision regions (spanned in mm, evaluated in std space)
        self.xlim, self.ylim = S.data_limits(data.X_mm)
        gx = np.linspace(*self.xlim, grid_res)
        gy = np.linspace(*self.ylim, grid_res)
        GX, GY = np.meshgrid(gx, gy)
        self.grid_std = data.to_std(np.column_stack([GX.ravel(), GY.ravel()]))
        self.grid_shape = GX.shape

        # result metrics
        final_labels = self.H[-1].labels
        self.mapping = hungarian_mapping(data.y, final_labels, self.k)   # cluster -> species
        self.pred_species = self.mapping[final_labels]
        self.wrong = self.pred_species != data.y
        self.ari = adjusted_rand_index(data.y, final_labels)

        # trail = sequence of center positions (start, after update 1, 2, …)
        self.trail = np.stack([self.H[0].centroids_before] + [h.centroids_after for h in self.H])
        self.frames = self._build_frames()

    # ------------------------------------------------------------------ Frames
    def _build_frames(self) -> list[Frame]:
        F: list[Frame] = []
        n = len(self.H)
        init_name = self.m.init if isinstance(self.m.init, str) else "hand-picked"
        for _ in range(self.hold_start):
            F.append(Frame(self.H[0].centroids_before, None, "start", 0, 0, 1,
                           f"Start · initialization: {init_name}",
                           "The background color shows which center is closest to each location"))
        for i, h in enumerate(self.H, start=1):
            for _ in range(self.hold_assign):
                F.append(Frame(h.centroids_before, h.labels, "assign", i, i, i,
                               f"Iteration {i}/{n} · Step 1: Assignment",
                               "Every penguin joins its nearest center"))
            for t in np.linspace(0, 1, self.update_steps + 1)[1:]:
                C = (1 - t) * h.centroids_before + t * h.centroids_after
                F.append(Frame(C, h.labels, "update", i, i, i + 1,
                               f"Iteration {i}/{n} · Step 2: Update",
                               "Every center moves to the mean of its penguins"))
        last = self.H[-1]
        done_sub = "No penguin changes cluster any more – the centers stop moving"
        if self.reference_inertia is not None:
            final = self.m.inertia_
            if final <= self.reference_inertia * 1.001:
                done_sub = f"Inertia {final:.1f} = best known result ✓ (global optimum found)"
            else:
                done_sub = (f"Inertia {final:.1f} > {self.reference_inertia:.1f} → local optimum! "
                            "K-Means got stuck – that's why we use several restarts (n_init)")
        for _ in range(self.hold_end):
            F.append(Frame(last.centroids_after, last.labels, "done", n, n, n + 1,
                           f"Converged after {n} iterations", done_sub))
        for _ in range(int(self.hold_end * 1.6)):
            F.append(Frame(last.centroids_after, last.labels, "mapping", n, n, n + 1,
                           "Label switching: which cluster is which species?",
                           "The numbers 0/1/2 are arbitrary – Hungarian matching finds the best assignment"))
        for _ in range(int(self.hold_end * 2)):
            F.append(Frame(last.centroids_after, last.labels, "compare", n, n, n + 1,
                           "Comparison with the true species",
                           f"{100 * (1 - self.wrong.mean()):.1f} % correct · ARI = {self.ari:.2f} · "
                           f"{self.wrong.sum()} penguins misassigned (circled)"))
        return F

    # ------------------------------------------------------------------ Figure
    def setup(self, fig=None):
        self.fig = fig or plt.figure(figsize=(12, 5.6), dpi=90)
        gs = self.fig.add_gridspec(1, 2, width_ratios=[1.75, 1], wspace=0.22,
                                   left=0.06, right=0.97, top=0.80, bottom=0.11)
        ax, axi = self.fig.add_subplot(gs[0]), self.fig.add_subplot(gs[1])
        self.ax, self.axi = ax, axi

        self.fig.suptitle(self.title, x=0.06, ha="left", y=0.975, fontsize=15,
                          fontweight="bold", color=S.TEXT)
        self.txt_head = self.fig.text(0.06, 0.895, "", fontsize=12.5, color=S.TEXT, fontweight="bold")
        self.txt_sub = self.fig.text(0.06, 0.85, "", fontsize=10.5, color=S.TEXT_MUTED)

        # main plot
        self.region = ax.imshow(np.ones(self.grid_shape + (4,)), origin="lower", aspect="auto",
                                extent=(*self.xlim, *self.ylim), zorder=0, interpolation="nearest")
        self.points = []
        for j in range(self.k):   # one scatter group per marker shape
            self.points.append(ax.scatter([], [], s=30, marker=S.CLUSTER_MARKERS[j],
                                          linewidths=0.6, edgecolors="white", zorder=3))
        self.grey = ax.scatter(self.d.X_mm[:, 0], self.d.X_mm[:, 1], s=30, c=S.UNASSIGNED,
                               linewidths=0.6, edgecolors="white", zorder=3)
        self.truth = ax.scatter(self.d.X_mm[:, 0], self.d.X_mm[:, 1], s=30,
                                c=[S.SPECIES_COLORS[s] for s in self.d.y],
                                linewidths=0.6, edgecolors="white", zorder=3, visible=False)
        self.wrong_ring = ax.scatter([], [], s=95, facecolors="none", edgecolors=S.TEXT,
                                     linewidths=1.3, zorder=4)
        self.trails = [ax.plot([], [], "-", lw=2, color=S.CLUSTER_COLORS[j], alpha=0.9, zorder=5,
                               solid_capstyle="round")[0] for j in range(self.k)]
        self.trail_dots = [ax.plot([], [], "o", ms=4, color=S.CLUSTER_COLORS[j], zorder=5)[0]
                           for j in range(self.k)]
        self.cents = ax.scatter([], [], s=320, marker="X", linewidths=1.6, edgecolors=S.TEXT, zorder=6)
        self.cent_labels = [ax.text(0, 0, "", fontsize=10, fontweight="bold", color=S.TEXT, zorder=7,
                                    ha="left", va="bottom",
                                    bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="none", alpha=0.85))
                            for _ in range(self.k)]
        ax.set_xlim(self.xlim)
        ax.set_ylim(self.ylim)
        ax.set_xlabel(FEATURE_LABELS[0])
        ax.set_ylabel(FEATURE_LABELS[1])
        ax.grid(False)

        # inertia panel
        inert = np.array([h.inertia for h in self.H])
        self.inert = inert
        axi.set_title("Inertia (sum of squared distances)", loc="left", fontsize=11)
        axi.set_xlim(0.5, len(inert) + 0.5)
        # log scale: the first value is often huge, later steps would be invisible otherwise
        axi.set_yscale("log")
        axi.set_ylim(inert.min() / 1.15, inert.max() * 1.6)
        axi.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:g}"))
        axi.yaxis.set_minor_formatter(plt.FuncFormatter(
            lambda v, _: f"{v:g}" if str(int(v))[0] in "235" else ""))
        axi.set_xlabel("Iteration")
        axi.set_ylabel("Inertia (log scale)")
        axi.xaxis.set_major_locator(plt.MaxNLocator(integer=True))
        self.inert_line, = axi.plot([], [], "-", color="#2370cd", lw=2)
        self.inert_dots, = axi.plot([], [], "o", color="#2370cd", ms=5)
        self.inert_now, = axi.plot([], [], "o", ms=10, mfc="white", mec="#2370cd", mew=2)
        self.inert_txt = axi.text(0.97, 0.95, "", transform=axi.transAxes, ha="right", va="top",
                                  fontsize=10.5, color=S.TEXT)
        self.legend = None
        return self.fig

    # ------------------------------------------------------------------ Draw
    def _set_legend(self, kind: str):
        if self.legend is not None:
            self.legend.remove()
        if kind == "cluster":
            h = [Line2D([], [], ls="", marker=S.CLUSTER_MARKERS[j], color=S.CLUSTER_COLORS[j], ms=8,
                        label=S.CLUSTER_NAMES[j]) for j in range(self.k)]
            h.append(Line2D([], [], ls="", marker="X", color="white", mec=S.TEXT, ms=11, label="Center"))
        elif kind == "mapping":
            h = [Line2D([], [], ls="", marker=S.CLUSTER_MARKERS[j], color=S.SPECIES_COLORS[self.mapping[j]],
                        ms=8, label=f"{S.CLUSTER_NAMES[j]} → {SPECIES[self.mapping[j]]}")
                 for j in range(self.k)]
        elif kind == "species":
            h = [Line2D([], [], ls="", marker="o", color=S.SPECIES_COLORS[s], ms=8, label=SPECIES[s])
                 for s in range(self.k)]
            h.append(Line2D([], [], ls="", marker="o", mfc="none", mec=S.TEXT, ms=10, label="misassigned"))
        else:
            h = [Line2D([], [], ls="", marker="o", color=S.UNASSIGNED, ms=8, label="not assigned yet"),
                 Line2D([], [], ls="", marker="X", color="white", mec=S.TEXT, ms=11, label="Starting center")]
        self.legend = self.ax.legend(handles=h, loc="lower right", bbox_to_anchor=(1.0, 1.0),
                                     ncol=len(h), borderaxespad=0.2, handletextpad=0.3,
                                     columnspacing=1.0)

    def draw(self, idx: int):
        f = self.frames[idx]
        X, C = self.d.X_mm, f.centroids
        C_mm = self.d.to_mm(C)

        # regions
        grid_lab = squared_distances(self.grid_std, C).argmin(axis=1).reshape(self.grid_shape)
        if f.mode in ("mapping", "compare"):
            region_cols = [S.SPECIES_COLORS[self.mapping[j]] for j in range(self.k)]
        else:
            region_cols = S.CLUSTER_COLORS
        self.region.set_data(S.region_image(grid_lab, region_cols))

        # points
        self.grey.set_visible(f.labels is None)
        self.truth.set_visible(f.mode == "compare")      # true species as circles
        for j, sc in enumerate(self.points):
            if f.labels is None or f.mode == "compare":
                sc.set_offsets(np.empty((0, 2)))
                continue
            mask = f.labels == j
            sc.set_offsets(X[mask])
            col = S.SPECIES_COLORS[self.mapping[j]] if f.mode == "mapping" else S.CLUSTER_COLORS[j]
            sc.set_facecolors([col])
        self.wrong_ring.set_offsets(X[self.wrong] if f.mode == "compare" else np.empty((0, 2)))

        # center trails
        for j in range(self.k):
            pts = self.d.to_mm(self.trail[: f.trail_len, j])
            if f.mode == "update":    # append the current interpolated position
                pts = np.vstack([self.d.to_mm(self.trail[: f.trail_len - 1, j]), C_mm[j]])
            show = f.mode not in ("compare",)
            self.trails[j].set_data(pts[:, 0], pts[:, 1]) if show else self.trails[j].set_data([], [])
            self.trail_dots[j].set_data(pts[:-1, 0], pts[:-1, 1]) if show else self.trail_dots[j].set_data([], [])
            col = S.SPECIES_COLORS[self.mapping[j]] if f.mode in ("mapping", "compare") else S.CLUSTER_COLORS[j]
            self.trails[j].set_color(col)
            self.trail_dots[j].set_color(col)

        # centers
        self.cents.set_offsets(C_mm)
        if f.mode in ("mapping", "compare"):
            self.cents.set_facecolors([S.SPECIES_COLORS[self.mapping[j]] for j in range(self.k)])
        else:
            self.cents.set_facecolors(list(S.CLUSTER_COLORS[: self.k]))
        for j, t in enumerate(self.cent_labels):
            if f.mode == "mapping":
                t.set_text(f"{j} → {SPECIES[self.mapping[j]]}")
            elif f.mode == "compare":
                t.set_text(SPECIES[self.mapping[j]])
            elif f.mode == "start":
                t.set_text("")
            else:
                t.set_text(str(j))
            t.set_position((C_mm[j, 0] + 0.5, C_mm[j, 1] + 0.12))

        # inertia panel
        it = np.arange(1, f.n_inertia + 1)
        vals = self.inert[: f.n_inertia]
        self.inert_line.set_data(it, vals)
        self.inert_dots.set_data(it, vals)
        if f.n_inertia:
            self.inert_now.set_data([it[-1]], [vals[-1]])
            self.inert_txt.set_text(f"Inertia = {vals[-1]:.1f}\n"
                                    f"max. shift = {self.H[f.n_inertia - 1].shift:.3f}")
        else:
            self.inert_now.set_data([], [])
            self.inert_txt.set_text("")

        # texts & legend
        self.txt_head.set_text(f.headline)
        self.txt_sub.set_text(f.subline)
        kind = {"start": "start", "mapping": "mapping", "compare": "species"}.get(f.mode, "cluster")
        if getattr(self, "_legend_kind", None) != kind:
            self._set_legend(kind)
            self._legend_kind = kind
        return []

    # ------------------------------------------------------------------ Output
    def animation(self, fps: int = 8, repeat: bool = True) -> FuncAnimation:
        if not hasattr(self, "fig"):
            self.setup()
        return FuncAnimation(self.fig, self.draw, frames=len(self.frames),
                             interval=1000 / fps, blit=False, repeat=repeat)

    def save_gif(self, path, fps: int = 8):
        if not hasattr(self, "fig"):
            self.setup()
        S.save_gif(self.fig, self.draw, len(self.frames), path, fps)
        plt.close(self.fig)
        return path
