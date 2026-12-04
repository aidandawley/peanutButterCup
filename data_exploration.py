"""Training-data exploration for Fashion-MNIST (owner: Aidan).

Run: python data_exploration.py

Uses the shared partition without changing it. Image examples, class means,
and pixel statistics use only the 48,000-image training split. Label counts
also describe the validation split to verify stratification. No test images
or labels contribute to any output.

Outputs: figures/data_*.png, results/data_class_counts.csv,
results/data_summary.csv, and results/data_example_indices.csv.
"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from common import (SEED, CLASS_NAMES, REPO_ROOT, RESULTS_DIR,
                    get_splits, set_seed)

FIG_DIR = os.path.join(REPO_ROOT, "figures")
EXAMPLES_PER_CLASS = 4
IMAGE_SHAPE = (28, 28)


def save_figure(fig, name):
    path = os.path.join(FIG_DIR, name)
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"saved {path}")


def plot_examples(X, y):
    """Choose reproducible examples and record their positions in X_train."""
    rng = np.random.default_rng(SEED)
    fig, axes = plt.subplots(len(CLASS_NAMES), EXAMPLES_PER_CLASS,
                             figsize=(6.5, 13.5))
    rows = []
    for label, name in enumerate(CLASS_NAMES):
        indices = rng.choice(np.flatnonzero(y == label), EXAMPLES_PER_CLASS,
                             replace=False)
        for column, index in enumerate(indices):
            ax = axes[label, column]
            ax.imshow(X[index].reshape(IMAGE_SHAPE), cmap="gray", vmin=0, vmax=255,
                      interpolation="nearest")
            ax.set_xticks([])
            ax.set_yticks([])
            if column == 0:
                ax.set_ylabel(f"{label}: {name}", rotation=0, ha="right",
                              va="center", labelpad=12, fontsize=9)
            if label == 0:
                ax.set_title(f"Example {column + 1}", fontsize=9)
            rows.append(dict(label=label, class_name=name, example=column + 1,
                             train_index=int(index)))
    fig.suptitle(f"Fashion-MNIST: training examples (seed {SEED})", fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.975))
    save_figure(fig, "data_examples.png")
    pd.DataFrame(rows).to_csv(os.path.join(RESULTS_DIR, "data_example_indices.csv"),
                              index=False)


def plot_class_counts(counts):
    x = np.arange(len(CLASS_NAMES))
    fig, ax = plt.subplots(figsize=(10.5, 4.5))
    train_bars = ax.bar(x - 0.2, counts["train_count"], 0.4, label="train (48k)")
    val_bars = ax.bar(x + 0.2, counts["val_count"], 0.4, label="validation (12k)")
    ax.bar_label(train_bars, labels=[f"{n:,}" for n in counts["train_count"]],
                 padding=3, fontsize=7)
    ax.bar_label(val_bars, labels=[f"{n:,}" for n in counts["val_count"]],
                 padding=3, fontsize=7)
    ax.set_xticks(x, CLASS_NAMES, rotation=35, ha="right")
    ax.set_ylabel("images per class")
    ax.set_title("Shared class balance (official training data)")
    ax.set_ylim(0, counts["train_count"].max() * 1.35)
    ax.legend(loc="upper right")
    fig.tight_layout()
    save_figure(fig, "data_class_balance.png")


def plot_class_means(X, y):
    fig, axes = plt.subplots(2, 5, figsize=(10.5, 5))
    for label, (name, ax) in enumerate(zip(CLASS_NAMES, axes.flat)):
        mean_image = X[y == label].mean(axis=0).reshape(IMAGE_SHAPE)
        im = ax.imshow(mean_image, cmap="gray", vmin=0, vmax=255,
                       interpolation="nearest")
        ax.set_title(f"{label}: {name}", fontsize=10)
        ax.set_xticks([])
        ax.set_yticks([])
    fig.suptitle("Mean image per class (training split only)")
    fig.subplots_adjust(left=0.03, right=0.88, bottom=0.05, top=0.88,
                        wspace=0.15, hspace=0.3)
    colorbar_ax = fig.add_axes((0.91, 0.15, 0.018, 0.65))
    fig.colorbar(im, cax=colorbar_ax, label="mean raw pixel value")
    save_figure(fig, "data_class_means.png")


def summarize_pixels(X, pixel_counts):
    """Compute population moments from all pixels without a float64 image copy."""
    values = np.arange(256, dtype=np.float64)
    mean = float(np.dot(values, pixel_counts) / X.size)
    variance = float(np.dot((values - mean) ** 2, pixel_counts) / X.size)
    return dict(
        partition="train", seed=SEED, n_images=X.shape[0], n_features=X.shape[1],
        image_height=IMAGE_SHAPE[0], image_width=IMAGE_SHAPE[1], dtype=str(X.dtype),
        min_pixel=int(X.min()), max_pixel=int(X.max()),
        mean_pixel=mean, std_pixel=float(np.sqrt(variance)),
        mean_pixel_scaled=mean / 255.0, std_pixel_scaled=float(np.sqrt(variance)) / 255.0,
        zero_pixel_fraction=float(pixel_counts[0] / X.size),
        constant_pixel_features=int(np.count_nonzero(X.min(axis=0) == X.max(axis=0))),
        all_zero_images=int(np.count_nonzero(~X.any(axis=1))),
    )


def plot_pixel_histogram(pixel_counts):
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.bar(np.arange(256), pixel_counts, width=1)
    ax.set_yscale("log")
    ax.set_xlabel("raw pixel value (0 = black, 255 = white)")
    ax.set_ylabel("pixel count (log scale)")
    ax.set_title("Training pixel distribution (all 48,000 images)")
    ax.set_xlim(-0.5, 255.5)
    fig.tight_layout()
    save_figure(fig, "data_pixel_histogram.png")


def main():
    set_seed()
    os.makedirs(FIG_DIR, exist_ok=True)
    os.makedirs(RESULTS_DIR, exist_ok=True)
    # get_splits loads all partitions; the exploration deliberately consumes
    # only training images and train/validation labels. Test arrays are unused.
    d = get_splits(scale=False)
    Xtr, ytr, yva = d["X_train"], d["y_train"], d["y_val"]
    if Xtr.dtype != np.uint8 or Xtr.ndim != 2 or Xtr.shape[1] != np.prod(IMAGE_SHAPE):
        raise ValueError("Expected raw uint8 training images with 784 pixels each.")
    if not np.array_equal(np.unique(ytr), np.arange(len(CLASS_NAMES))):
        raise ValueError("Expected all ten Fashion-MNIST classes in the training split.")

    counts = pd.DataFrame(dict(
        label=np.arange(len(CLASS_NAMES)), class_name=CLASS_NAMES,
        train_count=np.bincount(ytr, minlength=len(CLASS_NAMES)),
        val_count=np.bincount(yva, minlength=len(CLASS_NAMES)),
    ))
    counts["full_train_count"] = counts["train_count"] + counts["val_count"]
    counts.to_csv(os.path.join(RESULTS_DIR, "data_class_counts.csv"), index=False)

    pixel_counts = np.bincount(Xtr.ravel(), minlength=256)
    summary = summarize_pixels(Xtr, pixel_counts)
    pd.DataFrame([summary]).to_csv(os.path.join(RESULTS_DIR, "data_summary.csv"),
                                   index=False)
    plot_examples(Xtr, ytr)
    plot_class_counts(counts)
    plot_class_means(Xtr, ytr)
    plot_pixel_histogram(pixel_counts)
    print("\nClass counts:\n" + counts.to_string(index=False))
    print("\nTraining summary:")
    for name, value in summary.items():
        print(f"  {name}: {value}")


if __name__ == "__main__":
    main()
