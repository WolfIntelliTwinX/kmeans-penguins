"""Load and preprocess the Palmer Penguins dataset.

Two features only: bill length (bill_length_mm) and bill depth (bill_depth_mm).
Clustering happens in standardized space, plots are drawn in millimetres.
"""
from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path

import numpy as np

DATA_PATH = Path(__file__).resolve().parent.parent / "data" / "penguins.csv"
FEATURES = ("bill_length_mm", "bill_depth_mm")
FEATURE_LABELS = ("Bill length [mm]", "Bill depth [mm]")
SPECIES = ("Adelie", "Chinstrap", "Gentoo")


@dataclass
class PenguinData:
    X_mm: np.ndarray        # (n, 2) raw values in mm – used for plotting
    X: np.ndarray           # (n, 2) standardized – used for K-Means
    species: np.ndarray     # (n,) species names
    y: np.ndarray           # (n,) species index 0..2 (order of SPECIES)
    mean: np.ndarray        # (2,) feature means
    std: np.ndarray         # (2,) feature standard deviations

    def to_mm(self, Z: np.ndarray) -> np.ndarray:
        """Standardized coordinates -> millimetres."""
        return np.asarray(Z) * self.std + self.mean

    def to_std(self, Z_mm: np.ndarray) -> np.ndarray:
        """Millimetres -> standardized coordinates."""
        return (np.asarray(Z_mm) - self.mean) / self.std


def load_penguins(path: Path = DATA_PATH) -> PenguinData:
    """Read the CSV (no pandas needed), drop rows with missing values, standardize."""
    rows, species = [], []
    with open(path, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if any(r[c] in ("", "NA") for c in FEATURES):
                continue                          # drop missing values
            rows.append([float(r[c]) for c in FEATURES])
            species.append(r["species"])
    X_mm = np.array(rows)
    species = np.array(species)

    mean = X_mm.mean(axis=0)
    std = X_mm.std(axis=0)
    X = (X_mm - mean) / std
    y = np.array([SPECIES.index(s) for s in species])
    return PenguinData(X_mm=X_mm, X=X, species=species, y=y, mean=mean, std=std)


if __name__ == "__main__":
    d = load_penguins()
    print(f"{len(d.X)} penguins after dropping missing values")
    for i, s in enumerate(SPECIES):
        print(f"  {s:<10} {np.sum(d.y == i):>4}")
