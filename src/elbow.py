"""Elbow method + silhouette: why k = 3?

Runs K-Means (best of 10 k-means++ starts) for k = 1 … 10.
  * Left: inertia vs. k – the "elbow" is the point with the largest distance
    to the straight line between the first and last point (Kneedle idea).
  * Right: mean silhouette coefficient (higher = better separated clusters).

    python -m src.elbow            # PNG -> assets/elbow.png
    python -m src.elbow --show     # also show it in a window
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from .data import load_penguins
from .kmeans import best_of_n
from . import style as S

ASSETS = Path(__file__).resolve().parent.parent / "assets"


def silhouette(X: np.ndarray, labels: np.ndarray) -> float:
    """Mean silhouette coefficient, s(i) = (b - a) / max(a, b)."""
    D = np.sqrt(((X[:, None, :] - X[None, :, :]) ** 2).sum(axis=2))
    ks = np.unique(labels)
    s = np.zeros(len(X))
    for i in range(len(X)):
        own = labels == labels[i]
        if own.sum() <= 1:
            continue                      # singleton cluster: s = 0
        a = D[i, own].sum() / (own.sum() - 1)
        b = min(D[i, labels == c].mean() for c in ks if c != labels[i])
        s[i] = (b - a) / max(a, b)
    return float(s.mean())


def elbow_point(ks: np.ndarray, values: np.ndarray) -> int:
    """k with the largest distance to the connecting line (normalized to [0, 1])."""
    x = (ks - ks[0]) / (ks[-1] - ks[0])
    y = (values - values.min()) / (values.max() - values.min())
    dist = (1 - x) - y          # line from (0, 1) to (1, 0): y = 1 - x
    return int(ks[np.argmax(dist)])


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--kmax", type=int, default=10)
    p.add_argument("--show", action="store_true")
    a = p.parse_args(argv)

    S.apply_style()
    d = load_penguins()
    ks = np.arange(1, a.kmax + 1)
    models = [best_of_n(d.X, int(k), n_init=10) for k in ks]
    inert = np.array([m.inertia_ for m in models])
    sil = np.array([np.nan] + [silhouette(d.X, m.labels_) for m in models[1:]])
    k_elbow = elbow_point(ks, inert)
    k_sil = int(ks[np.nanargmax(sil)])

    print(" k   Inertia   Silhouette")
    for k, i, s in zip(ks, inert, sil):
        print(f"{k:>2}  {i:>8.1f}   {'' if np.isnan(s) else f'{s:.3f}'}")
    print(f"Elbow at k = {k_elbow}, best silhouette at k = {k_sil}")

    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 4.8), dpi=110)
    fig.suptitle("How many clusters? Elbow method and silhouette", x=0.06, ha="left",
                 fontsize=15, fontweight="bold")
    blue = "#2370cd"

    # Inertia
    x = (ks - ks[0]) / (ks[-1] - ks[0])
    a1.plot([ks[0], ks[-1]], [inert[0], inert[-1]], "--", color=S.TEXT_MUTED, lw=1, label="Connecting line")
    a1.plot(ks, inert, "-o", color=blue, lw=2, ms=6, label="Inertia")
    ie = inert[k_elbow - 1]
    line_at = inert[0] + (inert[-1] - inert[0]) * x[k_elbow - 1]
    a1.annotate("", xy=(k_elbow, ie), xytext=(k_elbow, line_at),
                arrowprops=dict(arrowstyle="<->", color=S.TEXT, lw=1.2))
    a1.plot([k_elbow], [ie], "o", ms=13, mfc="none", mec=S.TEXT, mew=2)
    a1.annotate(f"Elbow: k = {k_elbow}", (k_elbow, ie), xytext=(k_elbow + 1.2, ie + 0.25 * (inert[0] - ie)),
                fontsize=11, fontweight="bold", color=S.TEXT,
                arrowprops=dict(arrowstyle="-", color=S.TEXT_MUTED, lw=1))
    a1.set_title("Inertia (WCSS) – largest distance to the line", loc="left", fontsize=11)
    a1.set_xlabel("Number of clusters k")
    a1.set_ylabel("Inertia (standardized units)")
    a1.set_xticks(ks)
    a1.legend(loc="upper right")

    # Silhouette
    a2.plot(ks[1:], sil[1:], "-o", color=blue, lw=2, ms=6)
    a2.plot([k_sil], [sil[k_sil - 1]], "o", ms=13, mfc="none", mec=S.TEXT, mew=2)
    a2.annotate(f"Maximum: k = {k_sil} ({sil[k_sil - 1]:.3f})", (k_sil, sil[k_sil - 1]),
                xytext=(14, -4), textcoords="offset points", va="center", fontsize=11,
                fontweight="bold", color=S.TEXT)
    a2.set_ylim(np.nanmin(sil) - 0.02, np.nanmax(sil) + 0.025)
    a2.set_title("Mean silhouette coefficient – higher is better", loc="left", fontsize=11)
    a2.set_xlabel("Number of clusters k")
    a2.set_ylabel("Silhouette")
    a2.set_xticks(ks)
    a2.set_xlim(0.5, ks[-1] + 0.5)

    fig.tight_layout(rect=(0, 0, 1, 0.94))
    ASSETS.mkdir(exist_ok=True)
    fig.savefig(ASSETS / "elbow.png")
    print(f"PNG saved: {ASSETS / 'elbow.png'}")
    if a.show:
        plt.show()
    plt.close(fig)


if __name__ == "__main__":
    main()
