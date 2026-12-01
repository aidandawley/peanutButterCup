"""
Cross-model error analysis for Fashion-MNIST  (owner: Jacob)

Reads every results/<model>.json written by common.save_results() and produces:
  - figures/confusion_<model>.png   confusion matrix (row-normalised %, with counts) per model
  - results/top_confusions.csv      the most frequent (true -> predicted) mistakes per model
  - results/error_overlap.csv       "do classifiers make the same errors?" for every pair of models
  - figures/hard_for_all.png        test images that EVERY model gets wrong

Run from the repo root after the model scripts:   python error_analysis.py
New models (logistic regression, random forest) are picked up automatically.
"""
import itertools
import os

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import mnist_reader
from common import CLASS_NAMES, DATA_DIR, RESULTS_DIR, load_all_results, error_overlap

FIG_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "figures")
os.makedirs(FIG_DIR, exist_ok=True)


def plot_confusion(cm, title, path):
    cm = np.asarray(cm)
    pct = 100 * cm / cm.sum(1, keepdims=True)
    fig, ax = plt.subplots(figsize=(7.5, 6.5))
    im = ax.imshow(pct, cmap="Blues", vmin=0, vmax=100)
    for i in range(10):
        for j in range(10):
            if cm[i, j]:
                ax.text(j, i, f"{pct[i, j]:.0f}%\n({cm[i, j]})", ha="center", va="center", fontsize=6,
                        color="white" if pct[i, j] > 50 else "black")
    ax.set_xticks(range(10), CLASS_NAMES, rotation=45, ha="right")
    ax.set_yticks(range(10), CLASS_NAMES)
    ax.set_xlabel("predicted class"); ax.set_ylabel("true class")
    ax.set_title(title)
    fig.colorbar(im, ax=ax, label="% of true class")
    fig.tight_layout(); fig.savefig(path, dpi=200); plt.close(fig)


def main():
    X_test, y_test = mnist_reader.load_mnist(DATA_DIR, kind="t10k")
    models = {k: v for k, v in load_all_results().items() if "predictions" in v}
    if not models:
        print("No results/*.json with predictions found; run the model scripts first.")
        return
    print("Models:", ", ".join(models))

    # ---------------------------------------------------------- confusion matrices + top confusions
    top_rows = []
    for name, res in models.items():
        label = res.get("model") or name
        plot_confusion(res["confusion_matrix"], f"{label}: test confusion matrix (acc {res['accuracy']:.3f})",
                       os.path.join(FIG_DIR, f"confusion_{name}.png"))
        off = np.array(res["confusion_matrix"]); np.fill_diagonal(off, 0)
        for i, j in zip(*np.unravel_index(np.argsort(-off, axis=None)[:5], off.shape)):
            top_rows.append(dict(model=name, true=CLASS_NAMES[i], predicted=CLASS_NAMES[j], count=int(off[i, j])))
    top = pd.DataFrame(top_rows)
    top.to_csv(os.path.join(RESULTS_DIR, "top_confusions.csv"), index=False)
    print("\nMost frequent mistakes:\n" + top.to_string(index=False))

    # ---------------------------------------------------------- pairwise error overlap
    overlap_rows = []
    for a, b in itertools.permutations(models, 2):
        overlap_rows.append(dict(model_A=a, model_B=b, **error_overlap(models[a], models[b], y_test)))
    if overlap_rows:
        ov = pd.DataFrame(overlap_rows)
        ov.to_csv(os.path.join(RESULTS_DIR, "error_overlap.csv"), index=False)
        print("\nError overlap:\n" + ov.to_string(index=False))

    # ---------------------------------------------------------- images every model gets wrong
    wrong_all = np.all([np.asarray(r["predictions"]) != y_test for r in models.values()], axis=0)
    idx = np.where(wrong_all)[0]
    print(f"\n{len(idx)} test images are misclassified by all {len(models)} models "
          f"(per true class: {dict(zip(CLASS_NAMES, np.bincount(y_test[idx], minlength=10).tolist()))})")
    show = np.random.RandomState(0).permutation(idx)[:24]
    if len(show):
        fig, ax = plt.subplots(3, 8, figsize=(12, 5.6))
        for a in ax.flat:
            a.axis("off")
        for a, i in zip(ax.flat, show):
            a.imshow(X_test[i].reshape(28, 28), cmap="gray_r")
            preds = ", ".join(CLASS_NAMES[models[m]["predictions"][i]] for m in models)
            a.set_title(f"true: {CLASS_NAMES[y_test[i]]}\n{preds}", fontsize=6)
        fig.suptitle(f"Test images misclassified by every model ({len(idx)} total; "
                     f"predictions in order: {', '.join(models)})", fontsize=9)
        fig.tight_layout(); fig.savefig(os.path.join(FIG_DIR, "hard_for_all.png"), dpi=200); plt.close(fig)


if __name__ == "__main__":
    main()
