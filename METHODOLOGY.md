# Experimental Methodology, Reproducibility & Decision-Tree Analysis
*(Reise: draft text for report sections 3 (decision tree part), 4, and 5/appendix)*

---

## 3. Classifiers: Decision Tree

**Decision tree.** A decision tree classifies an image by asking a sequence of yes/no questions of the form "is pixel *j* brighter than threshold *t*?". At each node it picks the question that best separates the classes, and each leaf predicts the majority class of the training images that reach it. Trees are fast and easy to interpret, but deep trees can memorise the training data (high variance). They also look at one pixel at a time, so they cannot easily represent spatial patterns such as edges or shapes.

*Hyperparameters investigated* (full grid of 2 × 10 × 5 = 100 configurations):
- `criterion` (split-quality measure): {gini, entropy}
- `max_depth` (limits model complexity): {2, 4, 6, 8, 10, 12, 15, 20, 30, None (unlimited)}
- `min_samples_leaf` (minimum training images per leaf; acts as regularisation): {1, 5, 10, 20, 50}

*Software:* scikit-learn 1.9 `DecisionTreeClassifier`, with joblib for running the grid in parallel. Plots were made with matplotlib.

---

## 4. Experimental Setup

**Data partition.** We use the official split: 60,000 training images and 10,000 test images. The **test set is held out and used exactly once per model, for the final numbers in Section 5.** We split the 60,000 training images into a **training set (48,000, 80%)** and a **validation set (12,000, 20%)**. The split is stratified by class, so each class has exactly 1,200 validation images, and uses a fixed random seed (178). All four classifiers use this identical partition, produced by the shared function `get_splits()` in `common.py`.

**Preprocessing.** The pixels are flattened to 784-dimensional vectors and scaled to [0, 1] (raw value divided by 255). Tree-based models are invariant to this monotone rescaling, so the decision tree uses raw uint8 pixels.

**Metrics.** Classification accuracy (equivalently, error rate) is our primary metric because the classes are perfectly balanced. We also report macro-averaged precision, recall and F1, per-class precision/recall/F1, and the confusion matrix. All of these come from one shared function, `evaluate()` in `common.py`, so every model is scored identically. We also save each model's test-set predictions so we can measure how much the classifiers' errors overlap.

**Hyperparameter selection** (the same procedure for every model):
```
for each hyperparameter configuration θ in the grid:
    fit model(θ) on TRAIN (48k)
    record accuracy on TRAIN and on VAL (12k)
θ* = argmax_θ  val_accuracy(θ)        # ties broken toward the simpler model (fewer leaves)
final_model = fit model(θ*) on TRAIN ∪ VAL (60k)
report evaluate(final_model, TEST)     # test set touched once
```

**Reproducibility.** All of our code is in a single git repository, together with the exact data files. Every random operation (the data split, model initialisation, subsampling for learning curves) uses the fixed seed 178, defined once in `common.py`. Each experiment is a single script that rebuilds its grid-search table (`results/*.csv`), its final metrics (`results/*.json`) and its figures (`figures/*.png`) from scratch. For example, `python3 decision_tree.py` reproduces every decision-tree number in this report in about 3–4 minutes on a 10-core laptop. Library versions are pinned in `requirements.txt`.

---

## 5. Results: Decision Tree

| | Train (60k) | Validation (12k) | **Test (10k)** |
|---|---|---|---|
| Accuracy | 0.880 | 0.820 | **0.813** |

Macro precision / recall / F1 on the test set: 0.812 / 0.813 / 0.811.

Best configuration: **criterion = entropy, max_depth = 12, min_samples_leaf = 5** (final tree: depth 12, 1,039 leaves).

Per-class test F1: Trouser 0.95, Bag 0.93, Sandal 0.91, Ankle boot 0.91, Sneaker 0.88, Dress 0.82, T-shirt/top 0.77, Coat 0.70, Pullover 0.70, **Shirt 0.56**. The upper-body garments (Shirt, T-shirt, Pullover, Coat) are by far the hardest classes, because their silhouettes are very similar.

### Hyperparameter analysis (figures in `figures/`)
- **Depth controls the bias–variance trade-off** (`dt_depth_curve.png`). Shallow trees underfit: at depth 2 the tree has only 4 leaves and reaches 34% validation accuracy. Validation accuracy peaks at depth 12 (≈ 0.82). Beyond that, training accuracy climbs to 100% while validation accuracy *drops* to about 0.80. This is classic overfitting: an unlimited-depth tree has a leaf for almost every training image.
- **min_samples_leaf matters only for deep trees** (`dt_grid_heatmap.png`). For depth ≤ 8 it has almost no effect. For unlimited-depth trees, raising it from 1 to 20 improves validation accuracy from 0.803 to 0.813, because it acts as a substitute for limiting the depth. The two regularisers are partly interchangeable: (depth 15, leaf 20) performs about as well as (depth 12, leaf 5).
- **Gini vs. entropy makes little difference**: the best configurations differ by under 0.5 percentage points. Entropy is marginally better and, in our runs, slightly faster for deep trees.
- **Learning curve** (`dt_learning_curve.png`). Validation accuracy keeps rising with more data, from 0.71 at 2.4k images to 0.82 at 48k, and the train–validation gap shrinks from 0.20 to 0.07. More data would probably help a little further, but a single tree plateaus near 82%.
- **Stability.** Refitting the chosen configuration with 5 different random seeds gives validation accuracy 0.818 ± 0.0007 (SD). Seed noise is therefore much smaller than the differences between hyperparameters. The selected run (0.820) is slightly above the seed average, which shows a small optimistic bias from choosing the best of 100 configurations. This is one reason the test accuracy (0.813) is a little lower.
- **Pixel importance** (`dt_feature_importance.png`). The tree's decisions are dominated by a few individual pixels. One pixel (row 4, col 10, upper-left, where a shoulder or sleeve would be) is the root split and accounts for 25% of the total importance. The top 10 pixels account for 66%, the top 50 for 85%, and only 497 of 784 pixels are ever used. This illustrates the tree's weakness on images: it reasons about single pixel locations rather than shapes, so small shifts of the garment could change its prediction.
