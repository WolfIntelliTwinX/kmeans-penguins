"""Shared plot style: colors, markers, helpers.

Both palettes are validated for color-vision deficiency (CVD ΔE ≥ 8 for every pair).
Clusters and species deliberately get *different* palettes: cluster numbers are
arbitrary, species are the ground truth – which is exactly what makes label
switching visible. Clusters also carry a marker shape so identity never relies on
color alone.
"""
from __future__ import annotations

import matplotlib as mpl
import numpy as np
from matplotlib.colors import LinearSegmentedColormap, to_rgb

SPECIES_COLORS = ("#f47230", "#8f4ad8", "#00a888")   # Adelie, Chinstrap, Gentoo
CLUSTER_COLORS = ("#257de0", "#f2a600", "#e24d8b")   # Cluster 0, 1, 2
CLUSTER_MARKERS = ("o", "s", "^")
CLUSTER_NAMES = ("Cluster 0", "Cluster 1", "Cluster 2")
UNASSIGNED = "#b8b8b8"
TEXT = "#222222"
TEXT_MUTED = "#6b6b6b"
GRID = "#e6e6e6"

# Single-hue sequential scale (light -> dark) for probabilities / counts
SEQ_BLUES = LinearSegmentedColormap.from_list(
    "seq_blues", ["#eef5fe", "#9dc8f7", "#519ced", "#2370cd", "#0e3d7e"])


def apply_style() -> None:
    mpl.rcParams.update({
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "axes.edgecolor": "#bdbdbd",
        "axes.labelcolor": TEXT,
        "axes.titlesize": 12,
        "axes.titleweight": "bold",
        "axes.titlecolor": TEXT,
        "axes.labelsize": 10,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.color": GRID,
        "grid.linewidth": 0.8,
        "xtick.color": TEXT_MUTED,
        "ytick.color": TEXT_MUTED,
        "font.size": 10,
        "font.family": "DejaVu Sans",
        "legend.frameon": False,
        "legend.fontsize": 9,
    })


def region_image(labels_grid: np.ndarray, colors, alpha: float = 0.13) -> np.ndarray:
    """Grid of cluster indices -> RGBA image with softly tinted regions."""
    rgb = np.array([to_rgb(c) for c in colors])
    img = np.ones(labels_grid.shape + (4,))
    img[..., :3] = rgb[labels_grid] * alpha + (1 - alpha)   # blended onto white
    return img


def save_gif(fig, draw_fn, n_frames: int, path, fps: float) -> None:
    """Render frames and save them as a GIF – with its own palette per frame.

    matplotlib's PillowWriter quantizes in a way that distorts rare colors
    (e.g. a single orange center among many blues). Per-frame FASTOCTREE
    quantization keeps the colors faithful.
    """
    from PIL import Image

    frames = []
    for i in range(n_frames):
        draw_fn(i)
        fig.canvas.draw()
        rgb = np.asarray(fig.canvas.buffer_rgba())[..., :3]
        img = Image.fromarray(rgb.copy())
        frames.append(img.quantize(colors=256, method=Image.Quantize.FASTOCTREE,
                                   dither=Image.Dither.NONE))
    frames[0].save(path, save_all=True, append_images=frames[1:], loop=0,
                   duration=int(round(1000 / fps)), optimize=False, disposal=1)


def data_limits(X_mm: np.ndarray, pad: float = 0.06):
    lo, hi = X_mm.min(axis=0), X_mm.max(axis=0)
    span = hi - lo
    return (lo[0] - pad * span[0], hi[0] + pad * span[0]), (lo[1] - pad * span[1], hi[1] + pad * span[1])
