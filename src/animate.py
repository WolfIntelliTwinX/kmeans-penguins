"""Main animation: K-Means step by step as a GIF (or live in a window).

Uses the deliberately bad "corner" initialization by default so that
convergence is slow and easy to follow (14 iterations instead of 4–10).

Examples:
    python -m src.animate                       # GIF -> assets/kmeans_penguins.gif
    python -m src.animate --show                # play live in a window
    python -m src.animate --init random --seed 2
    python -m src.animate --init k-means++ --seed 0 --out assets/kmeans_pp.gif
"""
from __future__ import annotations

import argparse
from pathlib import Path

from .data import load_penguins
from .kmeans import INIT_METHODS, KMeans
from .viz import KMeansAnimator

ASSETS = Path(__file__).resolve().parent.parent / "assets"


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--init", default="corner", choices=list(INIT_METHODS))
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--fps", type=int, default=8)
    p.add_argument("--out", type=Path, default=ASSETS / "kmeans_penguins.gif")
    p.add_argument("--show", action="store_true", help="play live instead of saving a GIF")
    a = p.parse_args(argv)

    data = load_penguins()
    model = KMeans(n_clusters=3, init=a.init, random_state=a.seed).fit(data.X)
    print(f"init={a.init}  iterations={model.n_iter_}  inertia={model.inertia_:.2f}")

    anim = KMeansAnimator(data, model, title=f"K-Means on Palmer Penguins  (k = 3, init = {a.init})")
    if a.show:
        import matplotlib.pyplot as plt
        anim.setup()
        _keep = anim.animation(a.fps)   # keep a reference, otherwise the animation stops
        plt.show()
    else:
        a.out.parent.mkdir(parents=True, exist_ok=True)
        anim.save_gif(a.out, fps=a.fps)
        print(f"GIF saved: {a.out}  ({len(anim.frames)} frames)")


if __name__ == "__main__":
    main()
