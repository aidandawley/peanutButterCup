"""
Random forest classifier for Fashion-MNIST  (owner: Charlize)

Methodology (shared procedure as every model, from METHODOLOGY.md):
  - Grid search over (max_features, max_depth, min_samples_leaf) with a fixed
     100 trees: fit on the 48k training split, score on the 12k validation split.
  - With the best tree settings, grow the forest from 10 to 400 trees
     (warm start) and pick the number of trees with the highest validation
     accuracy.
  - Refit that configuration on train+val (60k) and evaluate ONCE on the
     official 10k test set.
  - Extra analyses on learning curve, seed variance, single tree vs. forest,
     pixel importance map.

Ran from the repo root:   python random_forest.py
Outputs: results/random_forest.json, results/rf_grid.csv, results/rf_n_estimators.csv,
         results/rf_learning_curve.csv, figures/rf_*.png

"""
import itertools
import os
import platform
import time

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import sklearn
from sklearn.ensemble import RandomForestClassifier

from common import (SEED, REPO_ROOT, RESULTS_DIR, set_seed, get_splits,
                    evaluate, print_report, save_results)

FIG_DIR = os.path.join(REPO_ROOT, "figures")
os.makedirs(FIG_DIR, exist_ok=True)
os.makedirs(RESULTS_DIR, exist_ok=True)


# ---------------------------------------------------------------- hyperparameter grid
# max_features = number of pixels each split may choose from:
#   log2 -> 9, sqrt -> 28, 0.1 -> 78, 0.2 -> 156 of the 784 pixels.
MAX_FEATURES = ["log2", "sqrt", 0.1, 0.2]
MAX_DEPTHS = [10, 20, None]            # None = grow each tree until its leaves are pure
MIN_SAMPLES_LEAF = [1, 2, 5]
GRID_TREES = 100                        # number of trees used during the grid search
N_ESTIMATORS = [10, 25, 50, 100, 200, 300, 400]
COLOR = "#00b894"                       # random forest's colour in every team figure


def make_rf(seed=SEED, **params):
    return RandomForestClassifier(n_jobs=-1, random_state=seed, **params)


def label(v):
    return "None" if v is None else str(v)


def plot_n_estimators(ne, single_tree_mean):
    """Accuracy vs. number of trees (from results/rf_n_estimators.csv) with the one-tree reference."""
    fig, ax = plt.subplots(figsize=(5.5, 3.6))
    ax.plot(ne.n_estimators, ne.train_acc, "--o", color=COLOR, alpha=.6, label="forest, train")
    ax.plot(ne.n_estimators, ne.val_acc, "-o", color=COLOR, label="forest, validation")
    ax.axhline(single_tree_mean, color="#666666", ls=":", lw=1.5,
               label=f"one tree of the forest, validation (mean {single_tree_mean:.3f})")
    ax.set_xscale("log"); ax.minorticks_off()
    ax.set_xticks(ne.n_estimators, [str(n) for n in ne.n_estimators])
    ax.set_ylim(.75, 1.01)
    ax.set_xlabel("number of trees"); ax.set_ylabel("accuracy")
    ax.set_title("Random forest: accuracy vs. number of trees", fontsize=10)
    ax.grid(alpha=.3); ax.legend(fontsize=7, loc="lower right", bbox_to_anchor=(1, .06), frameon=False)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    fig.tight_layout(); fig.savefig(os.path.join(FIG_DIR, "rf_n_estimators.png"), dpi=200); plt.close(fig)


def main():
    set_seed()
    d = get_splits(scale=False)   # trees are invariant to pixel scaling, uint8 is lighter
    Xtr, ytr, Xva, yva = d["X_train"], d["y_train"], d["X_val"], d["y_val"]

    # ---------------------------------------------------------- 1. grid search (100 trees)
    grid = list(itertools.product(MAX_FEATURES, MAX_DEPTHS, MIN_SAMPLES_LEAF))
    print(f"Grid search: {len(grid)} configurations x {GRID_TREES} trees", flush=True)
    rows = []
    for mf, md, ml in grid:
        t = time.perf_counter()
        clf = make_rf(n_estimators=GRID_TREES, max_features=mf, max_depth=md,
                      min_samples_leaf=ml).fit(Xtr, ytr)
        fit_s = time.perf_counter() - t
        rows.append(dict(max_features=label(mf), max_depth=label(md), min_samples_leaf=ml,
                         train_acc=clf.score(Xtr, ytr), val_acc=clf.score(Xva, yva),
                         mean_leaves=float(np.mean([e.get_n_leaves() for e in clf.estimators_])),
                         fit_seconds=fit_s))
        r = rows[-1]
        print(f"  max_features={r['max_features']:>4} max_depth={r['max_depth']:>4} "
              f"leaf={ml}  train={r['train_acc']:.4f} val={r['val_acc']:.4f} ({fit_s:.0f}s)", flush=True)
        pd.DataFrame(rows).to_csv(os.path.join(RESULTS_DIR, "rf_grid.csv"), index=False)
    df = pd.DataFrame(rows)

    best = df.sort_values(["val_acc", "mean_leaves"], ascending=[False, True]).iloc[0]  # ties -> simpler trees
    mf_lookup = {label(v): v for v in MAX_FEATURES}
    md_lookup = {label(v): v for v in MAX_DEPTHS}
    tree_params = dict(max_features=mf_lookup[best["max_features"]],
                       max_depth=md_lookup[best["max_depth"]],
                       min_samples_leaf=int(best["min_samples_leaf"]))
    print("\nBest tree settings (validation):", tree_params, f"val_acc={best['val_acc']:.4f}")
    print(df.sort_values("val_acc", ascending=False).head(10).to_string(index=False))

    # ---------------------------------------------------------- 2. number of trees (warm start)
    clf = make_rf(n_estimators=N_ESTIMATORS[0], warm_start=True, **tree_params)
    ne_rows = []
    for n in N_ESTIMATORS:
        clf.set_params(n_estimators=n)
        clf.fit(Xtr, ytr)            # warm_start: only the new trees are grown
        ne_rows.append(dict(n_estimators=n, train_acc=clf.score(Xtr, ytr), val_acc=clf.score(Xva, yva)))
        print(f"  {n:4d} trees: val={ne_rows[-1]['val_acc']:.4f}", flush=True)
    ne = pd.DataFrame(ne_rows)
    ne.to_csv(os.path.join(RESULTS_DIR, "rf_n_estimators.csv"), index=False)

    # evaluate each individual tree on the validation set
    single_tree_val = np.array([np.mean(e.predict(Xva) == yva) for e in clf.estimators_])
    print(f"  individual trees: mean val {single_tree_val.mean():.4f} "
          f"(min {single_tree_val.min():.4f}, max {single_tree_val.max():.4f})")

    best_ne = ne.sort_values(["val_acc", "n_estimators"], ascending=[False, True]).iloc[0]
    best_params = dict(n_estimators=int(best_ne["n_estimators"]), **tree_params)
    best_val = float(best_ne["val_acc"])
    print("Selected:", best_params, f"val_acc={best_val:.4f}")

    # ---------------------------------------------------------- 3. figures for hyperparameter analysis
    depth_order = [label(v) for v in MAX_DEPTHS]
    mf_order = [label(v) for v in MAX_FEATURES]
    mf_names = {"log2": "log2 (9)", "sqrt": "sqrt (28)", "0.1": "0.1 (78)", "0.2": "0.2 (156)"}

    # a. validation-accuracy heatmap: max_features x max_depth at the best min_samples_leaf
    sub = df[df.min_samples_leaf == best_params["min_samples_leaf"]]
    piv = sub.pivot(index="max_features", columns="max_depth", values="val_acc").loc[mf_order, depth_order]
    fig, ax = plt.subplots(figsize=(5.2, 3.4))
    im = ax.imshow(piv.values, cmap="Greens", aspect="auto")
    ax.set_xticks(range(len(depth_order)), depth_order)
    ax.set_yticks(range(len(mf_order)), [mf_names[m] for m in mf_order])
    ax.set_xlabel("max_depth"); ax.set_ylabel("max_features (pixels per split)")
    vmid = (piv.values.min() + piv.values.max()) / 2
    for i in range(piv.shape[0]):
        for j in range(piv.shape[1]):
            ax.text(j, i, f"{piv.values[i, j]:.3f}", ha="center", va="center", fontsize=8,
                    color="white" if piv.values[i, j] > vmid else "black")
    ax.set_title(f"RF validation accuracy ({GRID_TREES} trees, "
                 f"min_samples_leaf={best_params['min_samples_leaf']})", fontsize=9)
    fig.colorbar(im, ax=ax); fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "rf_grid_heatmap.png"), dpi=200); plt.close(fig)

    # b. accuracy vs. number of trees using single-tree average as a ref
    plot_n_estimators(ne, single_tree_val.mean())

    # ---------------------------------------------------------- 4. learning curve (same subsets as decision_tree.py)
    fracs = [0.05, 0.1, 0.25, 0.5, 0.75, 1.0]
    perm = np.random.RandomState(SEED).permutation(len(ytr))
    lc_rows = []
    for f in fracs:
        idx = perm[: int(f * len(ytr))]
        m = make_rf(**best_params).fit(Xtr[idx], ytr[idx])
        lc_rows.append(dict(n_train=len(idx), train_acc=m.score(Xtr[idx], ytr[idx]), val_acc=m.score(Xva, yva)))
        print(f"  learning curve n={len(idx)}: val={lc_rows[-1]['val_acc']:.4f}", flush=True)
    lc = pd.DataFrame(lc_rows)
    lc.to_csv(os.path.join(RESULTS_DIR, "rf_learning_curve.csv"), index=False)

    # ---------------------------------------------------------- 5. seed variance (reproducibility / stability)
    seed_accs = [make_rf(seed=s, **best_params).fit(Xtr, ytr).score(Xva, yva) for s in range(5)]
    print(f"\nVal acc over 5 forest seeds: mean {np.mean(seed_accs):.4f} sd {np.std(seed_accs):.4f}")

    # ---------------------------------------------------------- 6. final model: refit on train+val, test ONCE
    t = time.perf_counter()
    final = make_rf(**best_params).fit(d["X_full"], d["y_full"])
    final_fit_s = time.perf_counter() - t
    train_acc = float(final.score(d["X_full"], d["y_full"]))
    test_res = evaluate(final, d["X_test"], d["y_test"], name="Random Forest")
    print_report(test_res)

    imp = final.feature_importances_
    order = np.sort(imp)[::-1]
    save_results("random_forest", test_res, extra=dict(
        best_params={k: (v if not isinstance(v, np.generic) else v.item()) for k, v in best_params.items()},
        val_acc=best_val, train_acc=train_acc,
        seed_val_accs=[float(a) for a in seed_accs],
        single_tree_val_acc=dict(mean=float(single_tree_val.mean()), sd=float(single_tree_val.std()),
                                 min=float(single_tree_val.min()), max=float(single_tree_val.max())),
        final_fit_seconds=final_fit_s,
        mean_tree_depth=float(np.mean([e.get_depth() for e in final.estimators_])),
        mean_tree_leaves=float(np.mean([e.get_n_leaves() for e in final.estimators_])),
        importance=dict(top1=float(order[0]), top10=float(order[:10].sum()),
                        top50=float(order[:50].sum()), pixels_used=int((imp > 0).sum())),
        experiment=dict(grid=dict(max_features=[label(v) for v in MAX_FEATURES],
                                  max_depth=[label(v) for v in MAX_DEPTHS],
                                  min_samples_leaf=MIN_SAMPLES_LEAF, n_estimators=GRID_TREES),
                        n_estimators_grid=N_ESTIMATORS, selection_metric="validation accuracy",
                        tie_break="fewer leaves per tree, then fewer trees", seed=SEED,
                        preprocessing="raw uint8 pixels (trees are scale-invariant)"),
        versions=dict(python=platform.python_version(), numpy=np.__version__,
                      sklearn=sklearn.__version__, pandas=pd.__version__),
    ))

    # pixel importance map, next to the single decision tree's (if its results exist)
    fig, ax = plt.subplots(figsize=(3.5, 3.5))
    ax.imshow(imp.reshape(28, 28), cmap="hot")
    ax.set_title("RF pixel importance"); ax.axis("off")
    fig.tight_layout(); fig.savefig(os.path.join(FIG_DIR, "rf_feature_importance.png"), dpi=200); plt.close(fig)
    print(f"Importance: top pixel {order[0]:.3f}, top 10 {order[:10].sum():.3f}, "
          f"top 50 {order[:50].sum():.3f}, pixels used {(imp > 0).sum()} / 784")


if __name__ == "__main__":
    main()
