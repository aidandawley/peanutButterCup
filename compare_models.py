"""
Results aggregation & model comparison for Fashion-MNIST  (owner: Charlize)

Reads every results/<model>.json written by common.save_results() and produces:
  results/model_comparison.csv / .md   one row per model: train / val / test accuracy,
                                       95% CI, test error, macro precision / recall / F1
  results/per_class_f1.csv             test F1 for every (class, model)
  results/mcnemar.csv                  are the accuracy differences statistically significant?
  results/ensemble_agreement.csv       how many models get each test image wrong;
                                       majority vote and "oracle" accuracy
  figures/compare_accuracy.png         test accuracy (95% CI) + train -> test gap
  figures/compare_per_class_f1.png     per-class F1, grouped by class
  figures/compare_error_overlap.png    fraction of A's errors that B also makes
  figures/compare_tree_learning_curves.png   decision tree vs. random forest learning curves

Uses only the saved predictions: it never refits a model or touches test images.
Run from the repo root after the model scripts:   python compare_models.py
"""
import itertools
import os

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import binomtest

import mnist_reader
from common import CLASS_NAMES, DATA_DIR, RESULTS_DIR, REPO_ROOT, load_all_results, error_overlap

FIG_DIR = os.path.join(REPO_ROOT, "figures")
os.makedirs(FIG_DIR, exist_ok=True)

# Fixed order and fixed colour per model in every figure (colour follows the model, never its rank).
MODELS = {
    "logistic_regression": ("Logistic Regression", "#257de0"),
    "decision_tree":       ("Decision Tree",       "#f47230"),
    "random_forest":       ("Random Forest",       "#00b894"),
    "mlp":                 ("MLP",                 "#f2a600"),
}
TEXT, TEXT2, GRID = "#191919", "#666666", "#e5e5e5"

plt.rcParams.update({"font.size": 9, "axes.edgecolor": TEXT2, "axes.labelcolor": TEXT,
                     "xtick.color": TEXT2, "ytick.color": TEXT2, "axes.titlesize": 10})


def tidy(ax, grid_axis="y"):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.grid(axis=grid_axis, color=GRID, lw=.8)
    ax.set_axisbelow(True)


def params_str(name, p):
    """Short human-readable best hyperparameters for the comparison table."""
    p = p or {}
    if name == "logistic_regression":
        return f"L2, C={p.get('C')}"
    if name == "decision_tree":
        return f"{p.get('criterion')}, max_depth={p.get('max_depth')}, min_samples_leaf={p.get('min_samples_leaf')}"
    if name == "random_forest":
        return (f"{p.get('n_estimators')} trees, max_features={p.get('max_features')}, "
                f"max_depth={p.get('max_depth')}, min_samples_leaf={p.get('min_samples_leaf')}")
    if name == "mlp":
        hidden = p.get("hidden") or p.get("hidden_layers")
        hidden = "-".join(map(str, hidden)) if isinstance(hidden, (list, tuple)) else hidden
        return f"hidden {hidden}, dropout {p.get('dropout')}, weight decay {p.get('weight_decay')}"
    return ", ".join(f"{k}={v}" for k, v in p.items())


def main():
    _, y_test = mnist_reader.load_mnist(DATA_DIR, kind="t10k")
    loaded = load_all_results()
    names = [n for n in MODELS if n in loaded and "predictions" in loaded[n]]
    missing = [n for n in MODELS if n not in names]
    if missing:
        print("Missing results (run their scripts first):", ", ".join(missing))
    if not names:
        return
    R = {n: loaded[n] for n in names}
    preds = {n: np.asarray(R[n]["predictions"]) for n in names}
    n_test = len(y_test)
    labels = [MODELS[n][0] for n in names]
    colors = [MODELS[n][1] for n in names]

    # ---------------------------------------------------------- 1. comparison table
    rows = []
    for n in names:
        r = R[n]
        acc = r["accuracy"]
        half = 1.96 * np.sqrt(acc * (1 - acc) / n_test)       # normal-approximation 95% CI
        rows.append(dict(model=MODELS[n][0], best_params=params_str(n, r.get("best_params")),
                         train_acc=r.get("train_acc"), val_acc=r.get("val_acc"),
                         test_acc=acc, test_acc_ci_low=acc - half, test_acc_ci_high=acc + half,
                         test_error=r["error"], macro_precision=r["macro_precision"],
                         macro_recall=r["macro_recall"], macro_f1=r["macro_f1"],
                         train_test_gap=(r.get("train_acc") or np.nan) - acc))
    table = pd.DataFrame(rows)
    table.to_csv(os.path.join(RESULTS_DIR, "model_comparison.csv"), index=False)

    md = ["| Model | Best hyperparameters | Train acc | Val acc | **Test acc** (95% CI) | Test error | Macro P | Macro R | Macro F1 |",
          "|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        md.append(f"| {r['model']} | {r['best_params']} | {r['train_acc']:.4f} | {r['val_acc']:.4f} | "
                  f"**{r['test_acc']:.4f}** ({r['test_acc_ci_low']:.3f}–{r['test_acc_ci_high']:.3f}) | "
                  f"{r['test_error']:.4f} | {r['macro_precision']:.4f} | {r['macro_recall']:.4f} | {r['macro_f1']:.4f} |")
    with open(os.path.join(RESULTS_DIR, "model_comparison.md"), "w") as fh:
        fh.write("\n".join(md) + "\n")
    print(table.drop(columns=["best_params"]).to_string(index=False, float_format="%.4f"))

    # per-class F1 table
    f1 = pd.DataFrame({MODELS[n][0]: [R[n]["per_class"][c]["f1"] for c in CLASS_NAMES] for n in names},
                      index=CLASS_NAMES)
    f1.index.name = "class"
    f1.to_csv(os.path.join(RESULTS_DIR, "per_class_f1.csv"))
    print("\nPer-class test F1:\n" + f1.to_string(float_format="%.3f"))

    # ---------------------------------------------------------- 2. significance: McNemar's exact test
    # Only the test images where exactly one of the two models is right carry information.
    mc_rows = []
    for a, b in itertools.combinations(names, 2):
        ca, cb = preds[a] == y_test, preds[b] == y_test
        a_only, b_only = int((ca & ~cb).sum()), int((~ca & cb).sum())
        p = binomtest(a_only, a_only + b_only, 0.5).pvalue if a_only + b_only else 1.0
        mc_rows.append(dict(model_A=MODELS[a][0], model_B=MODELS[b][0],
                            acc_A=ca.mean(), acc_B=cb.mean(), diff_A_minus_B=ca.mean() - cb.mean(),
                            only_A_correct=a_only, only_B_correct=b_only, p_value=p))
    mc = pd.DataFrame(mc_rows)
    mc.to_csv(os.path.join(RESULTS_DIR, "mcnemar.csv"), index=False)
    print("\nMcNemar's exact test (test set):\n" + mc.to_string(index=False, float_format="%.4g"))

    # ---------------------------------------------------------- 3. ensemble agreement
    P = np.stack([preds[n] for n in names])                 # (n_models, n_test)
    wrong = (P != y_test).sum(0)
    votes = np.stack([(P == k).sum(0) for k in range(10)], 1)
    # majority vote; ties are broken by the most accurate single model's prediction
    best_single = names[int(np.argmax([R[n]["accuracy"] for n in names]))]
    top = votes.max(1)
    vote_pred = np.where((votes == top[:, None]).sum(1) > 1, preds[best_single], votes.argmax(1))
    agree = dict(n_models=len(names),
                 **{f"wrong_by_{k}_models": int((wrong == k).sum()) for k in range(len(names) + 1)},
                 majority_vote_acc=float((vote_pred == y_test).mean()),
                 oracle_acc=float((wrong < len(names)).mean()),
                 all_models_agree=float((P == P[0]).all(0).mean()),
                 acc_when_all_agree=float((P[0] == y_test)[(P == P[0]).all(0)].mean()))
    pd.DataFrame([agree]).to_csv(os.path.join(RESULTS_DIR, "ensemble_agreement.csv"), index=False)
    print("\nEnsemble agreement:", agree)

    # ---------------------------------------------------------- 4. figures
    # (a) test accuracy with 95% CI | train vs. test accuracy (generalisation gap)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9, 3.3), gridspec_kw=dict(width_ratios=[1, 1.1]))
    y = np.arange(len(names))[::-1]
    acc = table.test_acc.values
    for yi, a, lo, hi, c in zip(y, acc, table.test_acc_ci_low, table.test_acc_ci_high, colors):
        ax1.plot([lo, hi], [yi, yi], color=c, lw=2, solid_capstyle="round")      # 95% CI
        ax1.scatter([a], [yi], s=60, color=c, edgecolor="white", lw=1, zorder=3)
        ax1.text(hi + .004, yi, f"{a:.3f}", va="center", color=TEXT, fontsize=8)
    ax1.set_yticks(y, labels); ax1.set_xlim(.78, .93)
    ax1.set_xlabel("test accuracy (10,000 images, 95% CI)")
    ax1.set_title("Test accuracy", pad=26)
    tidy(ax1, "x")

    for yi, n, c in zip(y, names, colors):
        tr, va, te = R[n].get("train_acc"), R[n].get("val_acc"), R[n]["accuracy"]
        ax2.plot([te, tr], [yi, yi], color=c, lw=2, solid_capstyle="round", zorder=1)
        ax2.scatter([tr], [yi], s=55, facecolor="white", edgecolor=c, lw=2, zorder=3, label="train (60k)" if yi == y[0] else None)
        ax2.scatter([va], [yi], s=55, marker="D", color=c, edgecolor="white", lw=1, zorder=3, label="validation (12k)" if yi == y[0] else None)
        ax2.scatter([te], [yi], s=55, color=c, edgecolor="white", lw=1, zorder=4, label="test (10k)" if yi == y[0] else None)
        ax2.text(tr + .008, yi, f"gap {tr - te:+.3f}", va="center", fontsize=8, color=TEXT2)
    ax2.set_yticks(y, labels); ax2.set_xlim(.78, 1.04)
    ax2.set_xlabel("accuracy")
    ax2.set_title("Train vs. validation vs. test", pad=26)
    leg = ax2.legend(fontsize=7, loc="lower center", bbox_to_anchor=(.5, .99), ncol=3, frameon=False)
    for h in leg.legend_handles:
        h.set_edgecolor(TEXT2)
        if h.get_facecolor()[0][:3].tolist() != [1, 1, 1]:
            h.set_facecolor(TEXT2)
    tidy(ax2, "x")
    fig.tight_layout(); fig.savefig(os.path.join(FIG_DIR, "compare_accuracy.png"), dpi=200); plt.close(fig)

    # (b) per-class F1 as a dot plot (non-zero axis is fine for dots), classes easiest -> hardest
    order = f1.mean(1).sort_values(ascending=False).index
    fig, ax = plt.subplots(figsize=(9, 3.4))
    x = np.arange(len(order))
    offs = np.linspace(-.18, .18, len(names))
    for k, (n, c) in enumerate(zip(names, colors)):
        ax.scatter(x + offs[k], f1.loc[order, MODELS[n][0]], s=50, color=c, edgecolor="white",
                   lw=1, zorder=3, label=MODELS[n][0])
    ax.set_xticks(x, order, rotation=20, ha="right")
    ax.set_ylim(.5, 1.0); ax.set_ylabel("test F1")
    ax.set_title("Per-class F1 on the test set (classes sorted by mean F1)", pad=22)
    ax.legend(ncol=len(names), fontsize=8, frameon=False, loc="lower center", bbox_to_anchor=(.5, 1.0))
    tidy(ax)
    fig.tight_layout(); fig.savefig(os.path.join(FIG_DIR, "compare_per_class_f1.png"), dpi=200); plt.close(fig)

    # (c) error overlap: fraction of row model's errors that column model also makes
    M = np.full((len(names), len(names)), np.nan)
    for i, a in enumerate(names):
        for j, b in enumerate(names):
            if i != j:   # the diagonal is trivially 1 and would dominate the colour scale
                M[i, j] = error_overlap(R[a], R[b], y_test)["frac_A_errors_also_in_B"]
    fig, ax = plt.subplots(figsize=(5.2, 4.2))
    cmap = plt.get_cmap("Blues").copy(); cmap.set_bad("#f2f2f2")
    im = ax.imshow(np.ma.masked_invalid(M), cmap=cmap, vmin=0, vmax=1)
    for i in range(len(names)):
        for j in range(len(names)):
            ax.text(j, i, "—" if i == j else f"{M[i, j]:.2f}", ha="center", va="center", fontsize=9,
                    color="white" if M[i, j] > .6 else TEXT)
    errs = [int((preds[n] != y_test).sum()) for n in names]
    ax.set_xticks(range(len(names)), labels, rotation=20, ha="right")
    ax.set_yticks(range(len(names)), [f"{l}\n({e} errors)" for l, e in zip(labels, errs)])
    ax.set_xlabel("model B"); ax.set_ylabel("model A")
    ax.set_title("Fraction of A's test errors that B also makes", fontsize=9)
    fig.colorbar(im, ax=ax, fraction=.046)
    fig.tight_layout(); fig.savefig(os.path.join(FIG_DIR, "compare_error_overlap.png"), dpi=200); plt.close(fig)

    # (d) learning curves of the two tree models (same training subsets, same validation set)
    curves = [(n, os.path.join(RESULTS_DIR, f)) for n, f in
              [("decision_tree", "dt_learning_curve.csv"), ("random_forest", "rf_learning_curve.csv")]]
    curves = [(n, p) for n, p in curves if os.path.exists(p)]
    if curves:
        fig, ax = plt.subplots(figsize=(5.5, 3.6))
        for n, p in curves:
            lc = pd.read_csv(p)
            lab, c = MODELS[n]
            ax.plot(lc.n_train, lc.train_acc, "--", color=c, lw=1.5, alpha=.7)
            ax.plot(lc.n_train, lc.val_acc, "-o", color=c, lw=2, ms=5, label=lab)
            ax.text(lc.n_train.iloc[-1] * 1.08, lc.val_acc.iloc[-1], f"{lc.val_acc.iloc[-1]:.3f}",
                    va="center", fontsize=8, color=TEXT)
        ax.plot([], [], "--", color=TEXT2, label="train (dashed)")
        ax.set_xscale("log"); ax.minorticks_off(); ax.set_xlim(right=ax.get_xlim()[1] * 1.6)
        ticks = pd.read_csv(curves[0][1]).n_train
        ax.set_xticks(ticks, [f"{t / 1000:g}k" for t in ticks])
        ax.set_xlabel("# training images"); ax.set_ylabel("accuracy")
        ax.set_title("Learning curves: validation (solid) and train (dashed)")
        ax.legend(fontsize=8, frameon=False, loc="lower right")
        tidy(ax, "both")
        fig.tight_layout(); fig.savefig(os.path.join(FIG_DIR, "compare_tree_learning_curves.png"), dpi=200)
        plt.close(fig)
    print("\nFigures written to figures/compare_*.png")


if __name__ == "__main__":
    main()
