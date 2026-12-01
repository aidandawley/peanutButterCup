"""
Shared data partitions + evaluation functions for the CS178 Fashion-MNIST project.

EVERY model (logistic regression, decision tree, random forest, MLP) should use
`get_splits()` and `evaluate()` from this file so that all results are computed
on identical data with identical metrics and are directly comparable.

Usage:
    from common import get_splits, evaluate, save_results, CLASS_NAMES
    d = get_splits()                       # dict with X_train, y_train, X_val, y_val, X_test, y_test
    model.fit(d["X_train"], d["y_train"])  # tune hyperparameters on d["X_val"]
    res = evaluate(model, d["X_test"], d["y_test"])
    save_results("decision_tree", res)
"""
import json
import os
import sys
import random

import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.metrics import (accuracy_score, precision_recall_fscore_support,
                             confusion_matrix)

# ----------------------------------------------------------------------------
# Constants (change nothing here without telling the team!)
# ----------------------------------------------------------------------------
SEED = 178                      # global random seed used for every split/model
VAL_FRACTION = 0.20             # 20% of the official 60k training set -> validation
REPO_ROOT = os.path.abspath(os.path.dirname(__file__))
DATA_DIR = os.path.join(REPO_ROOT, "data", "fashion")
RESULTS_DIR = os.path.join(REPO_ROOT, "results")

CLASS_NAMES = ["T-shirt/top", "Trouser", "Pullover", "Dress", "Coat",
               "Sandal", "Shirt", "Sneaker", "Bag", "Ankle boot"]

sys.path.insert(0, REPO_ROOT)
import mnist_reader  # noqa: E402  (official loader from zalandoresearch/fashion-mnist, MIT license)


def set_seed(seed=SEED):
    """Seed Python and NumPy RNGs (PyTorch users: also call torch.manual_seed(seed))."""
    random.seed(seed)
    np.random.seed(seed)


def get_splits(scale=True, seed=SEED):
    """
    Returns a dict with the fixed train / validation / test partition.

    - Test  : the official 10,000-image Fashion-MNIST test set (t10k). Touch ONLY
              once, at the very end, for final reporting.
    - Train : 48,000 images (80% of the official 60k training set)
    - Val   : 12,000 images (20% of the official 60k training set), stratified by
              class so every class has exactly 1,200 validation images.

    scale=True maps pixels from [0, 255] to [0, 1] floats (needed for logistic
    regression / MLP; harmless for trees, which are invariant to monotone scaling).
    Also returns X_full/y_full = train+val (60k) for refitting the final model.
    """
    X_full, y_full = mnist_reader.load_mnist(DATA_DIR, kind="train")
    X_test, y_test = mnist_reader.load_mnist(DATA_DIR, kind="t10k")

    if scale:
        X_full = X_full.astype(np.float32) / 255.0
        X_test = X_test.astype(np.float32) / 255.0

    X_train, X_val, y_train, y_val = train_test_split(
        X_full, y_full, test_size=VAL_FRACTION, stratify=y_full, random_state=seed)

    return dict(X_train=X_train, y_train=y_train, X_val=X_val, y_val=y_val,
                X_test=X_test, y_test=y_test, X_full=X_full, y_full=y_full)


def evaluate(model, X, y, name=None):
    """
    Standard metrics for every classifier. Returns a JSON-serialisable dict:
      accuracy, error, macro precision/recall/F1, per-class P/R/F1,
      confusion matrix (rows = true class, cols = predicted class),
      and the raw predictions (so we can compare which examples each model gets wrong).
    """
    y_pred = model.predict(X)
    p, r, f, support = precision_recall_fscore_support(y, y_pred, labels=range(10), zero_division=0)
    mp, mr, mf, _ = precision_recall_fscore_support(y, y_pred, average="macro", zero_division=0)
    acc = accuracy_score(y, y_pred)
    return {
        "model": name,
        "accuracy": float(acc),
        "error": float(1 - acc),
        "macro_precision": float(mp),
        "macro_recall": float(mr),
        "macro_f1": float(mf),
        "per_class": {CLASS_NAMES[k]: {"precision": float(p[k]), "recall": float(r[k]),
                                       "f1": float(f[k]), "support": int(support[k])}
                      for k in range(10)},
        "confusion_matrix": confusion_matrix(y, y_pred, labels=range(10)).tolist(),
        "predictions": y_pred.astype(int).tolist(),
    }


def print_report(res):
    """Pretty-print the output of evaluate()."""
    print(f"== {res.get('model') or 'model'} ==")
    print(f"accuracy {res['accuracy']:.4f} | error {res['error']:.4f} | "
          f"macro P {res['macro_precision']:.4f} R {res['macro_recall']:.4f} F1 {res['macro_f1']:.4f}")
    for c, m in res["per_class"].items():
        print(f"  {c:12s} P {m['precision']:.3f}  R {m['recall']:.3f}  F1 {m['f1']:.3f}")


def save_results(name, res, extra=None):
    """Write results/<name>.json so Charlize's aggregation script can pick it up."""
    os.makedirs(RESULTS_DIR, exist_ok=True)
    out = dict(res)
    if extra:
        out.update(extra)
    path = os.path.join(RESULTS_DIR, f"{name}.json")
    with open(path, "w") as fh:
        json.dump(out, fh, indent=1)
    print(f"saved {path}")
    return path


def load_all_results():
    """Load every results/*.json into {name: dict} (for the comparison table / error overlap)."""
    out = {}
    if not os.path.isdir(RESULTS_DIR):
        return out
    for fn in sorted(os.listdir(RESULTS_DIR)):
        if fn.endswith(".json"):
            with open(os.path.join(RESULTS_DIR, fn)) as fh:
                out[fn[:-5]] = json.load(fh)
    return out


def error_overlap(results_a, results_b, y_true):
    """
    'Do classifiers make the same errors?' (section 5 of the report).
    Returns counts of test examples misclassified by A, by B, by both, and the
    fraction of A's errors that B also makes.
    """
    y = np.asarray(y_true)
    ea = np.asarray(results_a["predictions"]) != y
    eb = np.asarray(results_b["predictions"]) != y
    both = int((ea & eb).sum())
    return {"errors_A": int(ea.sum()), "errors_B": int(eb.sum()), "both": both,
            "frac_A_errors_also_in_B": both / max(int(ea.sum()), 1)}
