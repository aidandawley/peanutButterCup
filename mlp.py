"""
MLP neural network for Fashion-MNIST  (owner: Jacob)

Methodology (same procedure as every other model, see METHODOLOGY.md):
  1. Architecture grid: hidden layers x dropout x weight decay. Each config is
     trained on the 48k training split with early stopping on the 12k
     validation split; we record its best validation accuracy.
  2. Pick the configuration with the highest validation accuracy
     (ties -> fewer parameters). Check its stability over 3 extra seeds.
  3. Refit that configuration on train+val (60k) for the number of epochs
     early stopping chose, then evaluate ONCE on the official 10k test set.
  4. Error analysis / limitations: most confident mistakes, confidence on
     right vs wrong answers, and sensitivity to shifting the image a few pixels.

Run from the repo root:   python mlp.py
Outputs: results/mlp.json, results/mlp_grid.csv, figures/mlp_*.png
Confusion matrices for every model: python error_analysis.py (after this script).
"""
import itertools
import os
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from common import (SEED, CLASS_NAMES, RESULTS_DIR, set_seed, get_splits,
                    evaluate, print_report, save_results)

FIG_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "figures")
os.makedirs(FIG_DIR, exist_ok=True)
os.makedirs(RESULTS_DIR, exist_ok=True)

# ---------------------------------------------------------------- hyperparameter grid
HIDDEN_LAYERS = [(), (128,), (256,), (512,), (1024,),        # () = no hidden layer (linear softmax)
                 (256, 128), (512, 256), (1024, 512), (512, 256, 128)]
DROPOUTS = [0.0, 0.3]            # dropout probability after each hidden layer
WEIGHT_DECAYS = [0.0, 1e-4]      # L2 penalty (Adam weight_decay)

# Training settings shared by every run.
LEARNING_RATE = 1e-3
BATCH_SIZE = 128
MAX_EPOCHS = 40
PATIENCE = 5                     # stop after this many epochs without a validation improvement


def arch_label(hidden):
    return "linear" if not hidden else "-".join(map(str, hidden))


class MLPClassifier:
    """784 -> [Linear -> ReLU -> Dropout] per hidden layer -> 10 logits, trained with Adam.

    Has sklearn-style fit/predict/predict_proba so it works with common.evaluate().
    Inputs are the [0, 1] pixels from get_splits(); the model standardises them with
    the mean/std of whatever data it was fit on (no validation/test information leaks in).
    """

    def __init__(self, hidden, dropout, weight_decay, seed=SEED):
        self.hidden, self.dropout, self.weight_decay, self.seed = tuple(hidden), dropout, weight_decay, seed

    def _build(self):
        layers, width_in = [], 784
        for width in self.hidden:
            layers += [nn.Linear(width_in, width), nn.ReLU(), nn.Dropout(self.dropout)]
            width_in = width
        layers.append(nn.Linear(width_in, 10))   # softmax lives inside the loss
        return nn.Sequential(*layers)

    def _tensor(self, X):
        return torch.as_tensor((np.asarray(X, dtype=np.float32) - self.mean_) / self.std_)

    @property
    def n_params(self):
        return sum(p.numel() for p in self.net_.parameters())

    def fit(self, X, y, X_val=None, y_val=None, epochs=MAX_EPOCHS):
        """With X_val: early stopping on validation accuracy (keeps the best epoch's weights).
        Without X_val: train for exactly `epochs` epochs (used for the final 60k refit)."""
        set_seed(self.seed)
        torch.manual_seed(self.seed)
        self.mean_, self.std_ = float(X.mean()), float(X.std())
        self.net_ = self._build()
        Xt, yt = self._tensor(X), torch.tensor(np.asarray(y), dtype=torch.long)   # copy: loader arrays are read-only
        opt = torch.optim.Adam(self.net_.parameters(), lr=LEARNING_RATE, weight_decay=self.weight_decay)
        loss_fn = nn.CrossEntropyLoss()
        gen = torch.Generator().manual_seed(self.seed)   # fixed minibatch order

        self.history_, self.best_epoch_, best_val, best_state, bad = [], epochs, -1.0, None, 0
        for epoch in range(1, epochs + 1):
            self.net_.train()
            order = torch.randperm(len(Xt), generator=gen)
            for s in range(0, len(Xt), BATCH_SIZE):
                b = order[s:s + BATCH_SIZE]
                opt.zero_grad()
                loss_fn(self.net_(Xt[b]), yt[b]).backward()
                opt.step()
            if X_val is None:
                continue
            tr_acc, va_acc = self.score(X, y), self.score(X_val, y_val)
            self.history_.append((epoch, tr_acc, va_acc))
            if va_acc > best_val:
                best_val, self.best_epoch_, bad = va_acc, epoch, 0
                best_state = {k: v.clone() for k, v in self.net_.state_dict().items()}
            else:
                bad += 1
                if bad >= PATIENCE:
                    break
        if best_state is not None:
            self.net_.load_state_dict(best_state)
        self.best_val_acc_ = best_val
        return self

    def predict_proba(self, X):
        self.net_.eval()                         # turns dropout off
        Xt = self._tensor(X)
        with torch.no_grad():
            logits = torch.cat([self.net_(Xt[i:i + 4096]) for i in range(0, len(Xt), 4096)])
        return logits.softmax(1).numpy()

    def predict(self, X):
        return self.predict_proba(X).argmax(1)

    def score(self, X, y):
        return float((self.predict(X) == np.asarray(y)).mean())


def shift_images(X, dx, dy):
    """Move every 28x28 image dx pixels right and dy pixels down, filling with background (0)."""
    imgs = X.reshape(-1, 28, 28)
    out = np.zeros_like(imgs)
    src = imgs[:, max(0, -dy):28 - max(0, dy), max(0, -dx):28 - max(0, dx)]
    out[:, max(0, dy):max(0, dy) + src.shape[1], max(0, dx):max(0, dx) + src.shape[2]] = src
    return out.reshape(len(X), 784)


def main():
    set_seed()
    torch.manual_seed(SEED)
    d = get_splits()                 # pixels in [0, 1]
    Xtr, ytr, Xva, yva = d["X_train"], d["y_train"], d["X_val"], d["y_val"]

    # ---------------------------------------------------------- 1. architecture grid (validation only)
    rows, histories = [], {}
    grid = [g for g in itertools.product(HIDDEN_LAYERS, DROPOUTS, WEIGHT_DECAYS)
            if not (g[0] == () and g[1] > 0)]   # dropout is meaningless without hidden layers
    print(f"Grid search: {len(grid)} configurations")
    for hidden, dropout, wd in grid:
        t = time.time()
        m = MLPClassifier(hidden, dropout, wd).fit(Xtr, ytr, Xva, yva)
        rows.append(dict(hidden=arch_label(hidden), n_layers=len(hidden), dropout=dropout,
                         weight_decay=wd, n_params=m.n_params, best_epoch=m.best_epoch_,
                         train_acc=m.score(Xtr, ytr), val_acc=m.best_val_acc_,
                         fit_seconds=time.time() - t))
        histories[(arch_label(hidden), dropout, wd)] = m.history_
        print(rows[-1], flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(RESULTS_DIR, "mlp_grid.csv"), index=False)

    best = df.sort_values(["val_acc", "n_params"], ascending=[False, True]).iloc[0]
    best_hidden = next(h for h in HIDDEN_LAYERS if arch_label(h) == best["hidden"])
    best_params = dict(hidden=list(best_hidden), dropout=float(best["dropout"]),
                       weight_decay=float(best["weight_decay"]))
    best_epoch = int(best["best_epoch"])
    print("\nBest params (validation):", best_params, f"val_acc={best['val_acc']:.4f} epoch={best_epoch}")
    print(df.sort_values("val_acc", ascending=False).head(10).to_string(index=False))

    # (a) tuning figure: val acc per architecture for each regulariser, + training curves of the winner
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    labels = [arch_label(h) for h in HIDDEN_LAYERS]
    for dp in DROPOUTS:
        for wd in WEIGHT_DECAYS:
            sub = df[(df.dropout == dp) & (df.weight_decay == wd)].set_index("hidden")
            xs = [labels.index(h) for h in sub.index]
            ax[0].plot(xs, sub.val_acc, "o-", label=f"dropout={dp}, wd={wd:g}")
    ax[0].set_xticks(range(len(labels)), labels, rotation=40, ha="right", fontsize=8)
    ax[0].set_xlabel("hidden layer sizes"); ax[0].set_ylabel("validation accuracy")
    ax[0].set_title("MLP architecture grid (validation)"); ax[0].grid(alpha=.3); ax[0].legend(fontsize=7)
    h = np.array(histories[(best["hidden"], best["dropout"], best["weight_decay"])])
    ax[1].plot(h[:, 0], h[:, 1], "--", label="train"); ax[1].plot(h[:, 0], h[:, 2], "-", label="validation")
    ax[1].axvline(best_epoch, ls=":", c="gray")
    ax[1].set_xlabel("epoch"); ax[1].set_ylabel("accuracy"); ax[1].grid(alpha=.3); ax[1].legend()
    ax[1].set_title(f"Selected MLP {best['hidden']}, dropout {best['dropout']} (best epoch {best_epoch})")
    fig.tight_layout(); fig.savefig(os.path.join(FIG_DIR, "mlp_tuning.png"), dpi=200); plt.close(fig)

    # ---------------------------------------------------------- 2. seed stability of the chosen config
    seed_accs = [MLPClassifier(seed=s, **best_params).fit(Xtr, ytr, Xva, yva).best_val_acc_ for s in (1, 2, 3)]
    print(f"\nVal acc over seeds 1-3: mean {np.mean(seed_accs):.4f} sd {np.std(seed_accs):.4f}")

    # ---------------------------------------------------------- 3. final model: refit on train+val, test ONCE
    final = MLPClassifier(**best_params).fit(d["X_full"], d["y_full"], epochs=best_epoch)
    train_acc = final.score(d["X_full"], d["y_full"])
    test_res = evaluate(final, d["X_test"], d["y_test"], name="MLP")
    print_report(test_res)

    # ---------------------------------------------------------- 4. error analysis / limitations
    Xte, yte = d["X_test"], d["y_test"]
    prob = final.predict_proba(Xte)
    pred = prob.argmax(1)
    wrong = pred != yte
    conf = prob[np.arange(len(yte)), pred]          # probability given to the predicted class

    # (b) the most confident mistakes
    n_show = 24
    worst = np.where(wrong)[0][np.argsort(-conf[wrong])][:n_show]
    fig, ax = plt.subplots(3, 8, figsize=(12, 5.6))
    for a, i in zip(ax.flat, worst):
        a.imshow(Xte[i].reshape(28, 28), cmap="gray_r")
        a.set_title(f"true: {CLASS_NAMES[yte[i]]}\npred: {CLASS_NAMES[pred[i]]} ({conf[i]:.2f})", fontsize=7)
        a.set_xticks([]); a.set_yticks([])
    fig.suptitle(f"{n_show} most confident MLP errors on the test set (predicted-class probability)")
    fig.tight_layout(); fig.savefig(os.path.join(FIG_DIR, "mlp_misclassified.png"), dpi=200); plt.close(fig)

    # (c) confidence: is the model's probability trustworthy?
    bins = [0.0, 0.5, 0.7, 0.9, 0.99, 1.0001]
    calib = []
    for lo, hi in zip(bins[:-1], bins[1:]):
        m = (conf >= lo) & (conf < hi)
        calib.append(dict(conf_range=f"[{lo:.2f}, {min(hi, 1):.2f}]", n=int(m.sum()),
                          mean_conf=float(conf[m].mean()) if m.any() else None,
                          accuracy=float((~wrong[m]).mean()) if m.any() else None))

    # (d) translation sensitivity: shift the test images a few pixels and re-score
    shift_rows = []
    for k in range(0, 5):
        moves = [(0, 0)] if k == 0 else [(k, 0), (-k, 0), (0, k), (0, -k)]
        accs = [final.score(shift_images(Xte, dx, dy), yte) for dx, dy in moves]
        shift_rows.append(dict(shift_pixels=k, accuracy=float(np.mean(accs))))
    print("\nShift sensitivity:", shift_rows)
    fig, ax = plt.subplots(figsize=(5, 3.5))
    ax.plot([r["shift_pixels"] for r in shift_rows], [r["accuracy"] for r in shift_rows], "-o")
    ax.set_xlabel("shift (pixels, averaged over up/down/left/right)"); ax.set_ylabel("test accuracy")
    ax.set_title("MLP accuracy on shifted test images"); ax.grid(alpha=.3)
    fig.tight_layout(); fig.savefig(os.path.join(FIG_DIR, "mlp_shift.png"), dpi=200); plt.close(fig)

    cm = np.array(test_res["confusion_matrix"])
    off = cm.copy(); np.fill_diagonal(off, 0)
    top_confusions = [dict(true=CLASS_NAMES[i], predicted=CLASS_NAMES[j], count=int(off[i, j]))
                      for i, j in zip(*np.unravel_index(np.argsort(-off, axis=None)[:8], off.shape))]

    save_results("mlp", test_res, extra=dict(
        best_params=best_params, best_epoch=best_epoch, n_params=int(final.n_params),
        val_acc=float(best["val_acc"]), train_acc=train_acc,
        seed_val_accs=[float(a) for a in seed_accs],
        top_confusions=top_confusions,
        confidence=dict(median_conf_correct=float(np.median(conf[~wrong])),
                        median_conf_wrong=float(np.median(conf[wrong])),
                        errors_with_conf_above_0_9=int((conf[wrong] > 0.9).sum()),
                        n_errors=int(wrong.sum()), calibration=calib),
        shift_sensitivity=shift_rows))


if __name__ == "__main__":
    main()
