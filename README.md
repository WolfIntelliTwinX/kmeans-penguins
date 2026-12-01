# K-Means from Scratch – Palmer Penguins 🐧

K-Means **implemented from scratch in NumPy** (no `sklearn.cluster` in the algorithm) and animated step by step: how do three centers find the three penguin species Adelie, Chinstrap and Gentoo, using nothing but bill length and bill depth?

![K-Means animation](assets/kmeans_penguins.gif)

*Every iteration has two steps: **assignment** (each penguin joins its nearest center) and **update** (each center moves to the mean of its penguins). The lines trace the path of the centers, the background shows the current decision regions. On the right, the inertia drops until nothing changes any more.*

---

## Contents

| | What | Script |
|---|---|---|
| 1 | **Elbow method + silhouette**: why k = 3? | `src/elbow.py` |
| 2 | **k-means++ demo**: how are starting centers chosen? | `src/demo_init.py` |
| 3 | **Pick your own**: place starting centers with the mouse | `src/interactive.py` |
| 4 | **Main animation** with deliberately slow convergence | `src/animate.py` |
| 5 | **Label switching** and Hungarian matching | `src/label_switching.py` |

## Results

| Metric | Value |
|---|---|
| Dataset | 342 penguins (2 with missing values dropped), 2 features, standardized |
| Best k (elbow **and** silhouette) | **3** |
| Inertia (own implementation) | 186.92, identical to scikit-learn |
| Accuracy after Hungarian matching | **93.0 %** (318 / 342) |
| Adjusted Rand Index | 0.83 |

Most errors involve **Chinstrap** penguins: their bills overlap with Gentoo (similar length) and Adelie (similar depth). K-Means assumes spherical clusters of similar size, and that assumption reaches its limits here.

---

## 1 · How many clusters? The elbow method

![Elbow](assets/elbow.png)

The "elbow" is not picked by eye. It is the point with the **largest distance to the straight line** between k = 1 and k = 10 (the Kneedle idea). The silhouette coefficient (own implementation, tested against sklearn) independently confirms k = 3.

## 2 · k-means++ initialization

![k-means++](assets/kmeanspp_init.gif)

1. The first center is drawn uniformly at random.
2. For every penguin, compute **D(x)²**, the squared distance to the nearest center.
3. Draw the next center with probability **∝ D(x)²** (the "roulette wheel" on the right).

This keeps starting centers from landing next to each other. The 10 % most distant penguins together hold about a quarter of the total probability.

## 3 · Pick your own

```bash
python -m src.interactive
```

Click three starting centers into the plot. While you click, a k-means++ hint shows which regions are far from their nearest center. After the third click the animation plays, and at the end it tells you whether you reached the **global optimum** or got stuck in a **local optimum**.

Example of a local optimum: two centers inside the Adelie cloud split the Adelies in two, while Chinstrap and Gentoo end up in a single cluster (inertia 303.7 instead of 186.9):

![Local optimum](assets/local_optimum.gif)

That is why K-Means is run several times in practice (`n_init`), keeping the run with the lowest inertia.

## 4 · Slow convergence, on purpose

With k-means++, K-Means finishes on this data in 4–10 iterations – the animation would be over before you see anything. The main animation therefore uses `init="corner"`: all three centers start in the **almost empty corner** (short, shallow bills). They have to travel far and push each other through the point cloud. Result: **14 iterations** of visible movement, with the same final result as k-means++.

## 5 · Label switching

![Label switching](assets/label_switching.gif)

K-Means numbers its clusters arbitrarily. Three runs with different seeds find **exactly the same partition** (ARI between runs = 1.00), but the names differ every time: sometimes "cluster 0" is Gentoo, sometimes Adelie.

To compare with the true species we need the assignment **cluster → species** that maximizes the matches. That is an assignment problem, solved exactly by the **Hungarian algorithm** (`scipy.optimize.linear_sum_assignment`). Afterwards, the matches sit on the diagonal of the table.

![Overview](assets/label_switching_overview.png)

---

## Project structure

```
kmeans-penguins/
├── src/
│   ├── kmeans.py           K-Means (Lloyd) + k-means++ / random / corner init, stores every iteration
│   ├── matching.py         species × cluster table, Hungarian matching, Adjusted Rand Index
│   ├── data.py             loading, dropping NA, standardizing
│   ├── viz.py              renderer: history → frames (for GIF and live window)
│   ├── style.py            colors (color-blind checked), plot style, GIF export
│   ├── elbow.py            elbow + silhouette
│   ├── demo_init.py        k-means++ demo
│   ├── interactive.py      starting centers by click
│   ├── animate.py          main animation
│   ├── label_switching.py  label switching animation
│   └── make_all.py         regenerate all figures
├── tests/test_kmeans.py    10 tests, incl. comparison with scikit-learn
├── data/penguins.csv       Palmer Penguins (CC0)
├── assets/                 generated GIFs and PNGs
└── .vscode/                run configurations and test setup
```

**Design choice:** `KMeans.fit()` stores the centers, assignment and inertia of every iteration in `history`. The visualization only reads this history. Algorithm and rendering stay fully separated, and the algorithm can be tested without any plotting code.

## Running it

**Setup (once):**

```bash
python -m venv .venv
# Windows:      .venv\Scripts\activate
# macOS/Linux:  source .venv/bin/activate
pip install -r requirements.txt
```

**In VS Code:** open the folder → select the `.venv` interpreter (`Ctrl+Shift+P` → *Python: Select Interpreter*) → **Run & Debug** (`Ctrl+Shift+D`) → choose one of configurations 1–5 → `F5`. The tests show up in the Test Explorer (flask icon).

**In a terminal:**

```bash
python -m src.elbow --show
python -m src.demo_init --show
python -m src.interactive
python -m src.animate --show                 # or --init random --seed 2
python -m src.label_switching --show
python -m src.make_all                       # regenerate every GIF/PNG in assets/
pytest -q
```
## AI assistance

This project was built in collaboration with Claude (Anthropic).

- **My part:** concept and requirements (from-scratch implementation, slow convergence
  for the animation, label switching, elbow method, interactive initialization),
  reviewing the code, running and testing it.
- **AI part:** large parts of the implementation, the animations and the README text.

All results were checked against scikit-learn (see `tests/`).
## Data

Horst AM, Hill AP, Gorman KB (2020). *palmerpenguins: Palmer Archipelago (Antarctica) penguin data.* R package version 0.1.0. doi:10.5281/zenodo.3960218. License: CC0.
