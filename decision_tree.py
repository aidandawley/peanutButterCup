"""
Decision tree classifier for Fashion-MNIST  (owner: Reise)
#Reise

Methodology (see METHODOLOGY.md):
  1. Grid search over (criterion, max_depth, min_samples_leaf): fit on the
     48k training split, score on the 12k validation split.
  2. Pick the configuration with the highest validation accuracy.
  3. Refit that configuration on train+val (60k) and evaluate ONCE on the
     official 10k test set.
  4. Extra analyses: learning curve, seed variance, pixel importance map.

Run from the repo root:   python3 decision_tree.py   (~3-4 min on a 10-core laptop)
Outputs: results/decision_tree.json, results/dt_grid.csv, results/dt_learning_curve.csv, figures/dt_*.png
"""
import itertools
import os
import time

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from joblib import Parallel, delayed
from sklearn.tree import DecisionTreeClassifier

from common import (SEED, CLASS_NAMES, RESULTS_DIR, set_seed, get_splits,
                    evaluate, print_report, save_results)

FIG_DIR = os.path.join(os.path.dirname(__file__), "figures")
os.makedirs(FIG_DIR, exist_ok=True)
os.makedirs(RESULTS_DIR, exist_ok=True)

# ---------------------------------------------------------------- hyperparameter grid
CRITERIA = ["gini", "entropy"]
MAX_DEPTHS = [2, 4, 6, 8, 10, 12, 15, 20, 30, None]   # None = grow until leaves are pure
MIN_SAMPLES_LEAF = [1, 5, 10, 20, 50]


def fit_and_score(X_tr, y_tr, X_va, y_va, criterion, max_depth, min_leaf, seed=SEED):
    t = time.time()
    clf = DecisionTreeClassifier(criterion=criterion, max_depth=max_depth,
                                 min_samples_leaf=min_leaf, random_state=seed)
    clf.fit(X_tr, y_tr)
    return dict(criterion=criterion, max_depth=max_depth, min_samples_leaf=min_leaf,
                train_acc=clf.score(X_tr, y_tr), val_acc=clf.score(X_va, y_va),
                actual_depth=clf.get_depth(), n_leaves=clf.get_n_leaves(),
                fit_seconds=time.time() - t)


def main():
    set_seed()
    d = get_splits(scale=False)   # trees don't need scaling; uint8 is faster
    Xtr, ytr, Xva, yva = d["X_train"], d["y_train"], d["X_val"], d["y_val"]

    # ---------------------------------------------------------- 1. grid search
    grid = list(itertools.product(CRITERIA, MAX_DEPTHS, MIN_SAMPLES_LEAF))
    print(f"Grid search: {len(grid)} configurations")
    rows = Parallel(n_jobs=-1, verbose=5)(
        delayed(fit_and_score)(Xtr, ytr, Xva, yva, c, md, ml) for c, md, ml in grid)
    df = pd.DataFrame(rows)
    df["max_depth_label"] = df["max_depth"].apply(lambda v: "None" if v is None or pd.isna(v) else str(int(v)))
    df.to_csv(os.path.join(RESULTS_DIR, "dt_grid.csv"), index=False)

    best = df.sort_values(["val_acc", "n_leaves"], ascending=[False, True]).iloc[0]  # ties -> simpler tree
    best_md = None if best["max_depth_label"] == "None" else int(best["max_depth_label"])
    best_params = dict(criterion=best["criterion"], max_depth=best_md,
                       min_samples_leaf=int(best["min_samples_leaf"]))
    print("\nBest params (validation):", best_params, f"val_acc={best['val_acc']:.4f}")
    print(df.sort_values("val_acc", ascending=False).head(10).to_string(index=False))

    # ---------------------------------------------------------- 2. figures for hyperparameter analysis
    depth_order = [str(m) if m is not None else "None" for m in MAX_DEPTHS]
    xpos = np.arange(len(depth_order))

    # (a) train vs val accuracy as a function of depth (min_samples_leaf = 1) -> over-fitting picture
    fig, ax = plt.subplots(figsize=(6, 4))
    for c, color in zip(CRITERIA, ["tab:blue", "tab:orange"]):
        sub = df[(df.criterion == c) & (df.min_samples_leaf == 1)].set_index("max_depth_label").loc[depth_order]
        ax.plot(xpos, sub.train_acc, "--", color=color, label=f"{c} train")
        ax.plot(xpos, sub.val_acc, "-o", color=color, label=f"{c} validation")
    ax.set_xticks(xpos, depth_order)
    ax.set_xlabel("max_depth"); ax.set_ylabel("accuracy")
    ax.set_title("Decision tree: accuracy vs. depth (min_samples_leaf=1)")
    ax.grid(alpha=.3); ax.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(os.path.join(FIG_DIR, "dt_depth_curve.png"), dpi=200); plt.close(fig)

    # (b) heatmap of validation accuracy, depth x min_samples_leaf, best criterion
    sub = df[df.criterion == best_params["criterion"]]
    piv = sub.pivot(index="min_samples_leaf", columns="max_depth_label", values="val_acc")[depth_order]
    fig, ax = plt.subplots(figsize=(7, 3.5))
    im = ax.imshow(piv.values, cmap="viridis", aspect="auto")
    ax.set_xticks(range(len(depth_order)), depth_order); ax.set_yticks(range(len(piv.index)), piv.index)
    ax.set_xlabel("max_depth"); ax.set_ylabel("min_samples_leaf")
    for i in range(piv.shape[0]):
        for j in range(piv.shape[1]):
            ax.text(j, i, f"{piv.values[i, j]:.3f}", ha="center", va="center", fontsize=7,
                    color="white" if piv.values[i, j] < piv.values.max() - .05 else "black")
    ax.set_title(f"Validation accuracy ({best_params['criterion']})")
    fig.colorbar(im, ax=ax); fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "dt_grid_heatmap.png"), dpi=200); plt.close(fig)

    # ---------------------------------------------------------- 3. learning curve (best params, train subsets)
    fracs = [0.05, 0.1, 0.25, 0.5, 0.75, 1.0]
    rng = np.random.RandomState(SEED)
    perm = rng.permutation(len(ytr))

    def lc_point(f):
        idx = perm[: int(f * len(ytr))]
        clf = DecisionTreeClassifier(random_state=SEED, **best_params).fit(Xtr[idx], ytr[idx])
        return dict(n_train=len(idx), train_acc=clf.score(Xtr[idx], ytr[idx]), val_acc=clf.score(Xva, yva))
    lc = pd.DataFrame(Parallel(n_jobs=-1)(delayed(lc_point)(f) for f in fracs))
    lc.to_csv(os.path.join(RESULTS_DIR, "dt_learning_curve.csv"), index=False)
    fig, ax = plt.subplots(figsize=(5, 3.5))
    ax.plot(lc.n_train, lc.train_acc, "--o", label="train"); ax.plot(lc.n_train, lc.val_acc, "-o", label="validation")
    ax.set_xscale("log"); ax.set_xlabel("# training examples"); ax.set_ylabel("accuracy")
    ax.set_title("Decision tree learning curve"); ax.grid(alpha=.3); ax.legend()
    fig.tight_layout(); fig.savefig(os.path.join(FIG_DIR, "dt_learning_curve.png"), dpi=200); plt.close(fig)

    # ---------------------------------------------------------- 4. seed variance (reproducibility / stability)
    def seed_point(s):
        clf = DecisionTreeClassifier(random_state=s, **best_params).fit(Xtr, ytr)
        return clf.score(Xva, yva)
    seed_accs = Parallel(n_jobs=-1)(delayed(seed_point)(s) for s in range(5))
    print(f"\nVal acc over 5 tree seeds: mean {np.mean(seed_accs):.4f} sd {np.std(seed_accs):.4f}")

    # ---------------------------------------------------------- 5. final model: refit on train+val, test ONCE
    final = DecisionTreeClassifier(random_state=SEED, **best_params).fit(d["X_full"], d["y_full"])
    train_res = evaluate(final, d["X_full"], d["y_full"])
    test_res = evaluate(final, d["X_test"], d["y_test"], name="Decision Tree")
    print_report(test_res)
    save_results("decision_tree", test_res, extra=dict(
        best_params=best_params, val_acc=float(best["val_acc"]),
        train_acc=train_res["accuracy"], seed_val_accs=[float(a) for a in seed_accs],
        tree_depth=int(final.get_depth()), n_leaves=int(final.get_n_leaves())))

    # pixel importance map: which pixels does the tree split on?
    fig, ax = plt.subplots(figsize=(3.5, 3.5))
    ax.imshow(final.feature_importances_.reshape(28, 28), cmap="hot")
    ax.set_title("DT pixel importance"); ax.axis("off")
    fig.tight_layout(); fig.savefig(os.path.join(FIG_DIR, "dt_feature_importance.png"), dpi=200); plt.close(fig)


if __name__ == "__main__":
    main()
