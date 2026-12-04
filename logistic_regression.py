"""Multiclass logistic regression for Fashion-MNIST (owner: Aidan).

Run from the repo root: python logistic_regression.py

Tune L2 regularization on the shared 48k train / 12k validation split, select
the highest validation accuracy (ties -> smaller C, stronger regularization),
then refit on all 60k training images and evaluate the official test set once.
Pixels use the shared [0, 1] scaling; no additional preprocessing is fitted.

Outputs:
    results/lr_grid.csv                  training/validation scores and timings
    results/logistic_regression.json     final metrics and ordered test predictions
    figures/lr_regularization_curve.png  training/validation accuracy against C
"""
import os
import platform
import time
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipy
import sklearn
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from threadpoolctl import threadpool_limits

from common import (SEED, REPO_ROOT, RESULTS_DIR, set_seed, get_splits,
                    evaluate, print_report, save_results)

FIG_DIR = os.path.join(REPO_ROOT, "figures")

# Smaller C means stronger L2 regularization. The grid is fixed before testing.
C_VALUES = [0.001, 0.01, 0.1, 1.0, 10.0]
MAX_ITER = 2000
TOL = 1e-4
BLAS_THREADS = 4  # avoid excessive BLAS threads on these relatively narrow matrices


def fit_model(X, y, C):
    """Fit a fresh model and report optimizer convergence separately from accuracy."""
    # With ten classes, lbfgs optimizes multinomial (softmax) loss. l1_ratio=0
    # specifies L2 using the API in the repository's pinned scikit-learn 1.9.
    model = LogisticRegression(C=C, solver="lbfgs", l1_ratio=0.0,
                               max_iter=MAX_ITER, tol=TOL, random_state=SEED)
    start = time.perf_counter()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", ConvergenceWarning)
        model.fit(X, y)
    fit_seconds = time.perf_counter() - start
    convergence_warnings = [str(w.message) for w in caught
                            if issubclass(w.category, ConvergenceWarning)]
    # Preserve unrelated warnings rather than hiding them in the diagnostics.
    for warning in caught:
        if not issubclass(warning.category, ConvergenceWarning):
            warnings.warn(warning.message, warning.category, stacklevel=2)
    return model, dict(
        fit_seconds=fit_seconds,
        n_iter=int(model.n_iter_.max()),
        converged=not convergence_warnings,
        convergence_warning="; ".join(convergence_warnings),
    )


def plot_regularization(grid, best_C):
    """Plot only training/validation scores; test scores never guide selection."""
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.semilogx(grid["C"], grid["train_acc"], "--o", label="train (48k)")
    ax.semilogx(grid["C"], grid["val_acc"], "-o", label="validation (12k)")
    ax.axvline(best_C, color="gray", linestyle=":", label=f"selected C={best_C:g}")
    ax.set_xlabel("C (inverse regularization strength; smaller = stronger)")
    ax.set_ylabel("accuracy")
    ax.set_title("Logistic regression: L2 regularization")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    path = os.path.join(FIG_DIR, "lr_regularization_curve.png")
    fig.savefig(path, dpi=200)
    plt.close(fig)
    print(f"saved {path}", flush=True)


def main():
    set_seed()
    os.makedirs(RESULTS_DIR, exist_ok=True)
    os.makedirs(FIG_DIR, exist_ok=True)
    d = get_splits()
    Xtr, ytr = d["X_train"], d["y_train"]
    Xva, yva = d["X_val"], d["y_val"]

    # Sequential fits bound memory use and give each configuration a fresh start.
    # The same thread limit is used for tuning, scoring, and the final refit.
    with threadpool_limits(limits=BLAS_THREADS, user_api="blas"):
        rows = []
        print(f"Grid search: {len(C_VALUES)} configurations (L2, lbfgs)", flush=True)
        for C in C_VALUES:
            print(f"Fitting C={C:g} ...", flush=True)
            model, diagnostics = fit_model(Xtr, ytr, C)
            row = dict(C=C, train_acc=float(model.score(Xtr, ytr)),
                       val_acc=float(model.score(Xva, yva)), **diagnostics)
            rows.append(row)
            grid = pd.DataFrame(rows)
            # Keep completed trials even if a later fit is interrupted or fails.
            grid.to_csv(os.path.join(RESULTS_DIR, "lr_grid.csv"), index=False)
            print(f"  train={row['train_acc']:.4f} val={row['val_acc']:.4f} "
                  f"fit={row['fit_seconds']:.1f}s iterations={row['n_iter']} "
                  f"converged={row['converged']}", flush=True)

        if not grid["converged"].all():
            failed = grid.loc[~grid["converged"], "C"].tolist()
            raise RuntimeError(f"Fits for C={failed} did not converge. Increase "
                               "MAX_ITER and rerun before reporting final results; "
                               "diagnostics are in results/lr_grid.csv.")

        best = grid.sort_values(["val_acc", "C"], ascending=[False, True]).iloc[0]
        best_C = float(best["C"])
        best_params = dict(C=best_C, solver="lbfgs", l1_ratio=0.0,
                           max_iter=MAX_ITER, tol=TOL, random_state=SEED)
        print(f"\nSelected C={best_C:g}, validation accuracy={best['val_acc']:.4f}",
              flush=True)
        plot_regularization(grid, best_C)

        # Refit from scratch using train + validation. Test data is used below
        # only after the configuration is fixed and the final fit has converged.
        print("Refitting on all 60,000 training images ...", flush=True)
        final, final_fit = fit_model(d["X_full"], d["y_full"], best_C)
        if not final_fit["converged"]:
            raise RuntimeError("Final refit did not converge. Increase MAX_ITER "
                               "and rerun before evaluating the test set. "
                               + final_fit["convergence_warning"])
        train_acc = float(final.score(d["X_full"], d["y_full"]))
        test_res = evaluate(final, d["X_test"], d["y_test"], name="Logistic Regression")
        print_report(test_res)
        save_results("logistic_regression", test_res, extra=dict(
            best_params=best_params, val_acc=float(best["val_acc"]),
            train_acc=train_acc, final_fit=final_fit,
            experiment=dict(
                C_values=C_VALUES, selection_metric="validation accuracy",
                tie_break="smaller C (stronger L2 regularization)",
                preprocessing="flattened pixels divided by 255, no additional scaling",
                seed=SEED, blas_threads=BLAS_THREADS,
                n_train=len(ytr), n_val=len(yva), n_full=len(d["y_full"]),
                n_test=len(d["y_test"]), n_features=Xtr.shape[1],
            ),
            versions=dict(python=platform.python_version(), numpy=np.__version__,
                          scipy=scipy.__version__, sklearn=sklearn.__version__,
                          pandas=pd.__version__, matplotlib=matplotlib.__version__),
        ))


if __name__ == "__main__":
    main()
