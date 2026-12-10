# Random Forest, Model Comparison & Results Interpretation
*(Charlize: draft text for report sections 3 (random forest part), 5 (overall results and model comparison) and 6 (insights). The setup is the shared one in METHODOLOGY.md section 4.)*

Reproduce with `python random_forest.py`, `python error_analysis.py` and then `python compare_models.py`, from the repo root. `random_forest.py` takes about 20–25 minutes on an 8-core laptop CPU. The other two scripts take seconds, because they only read the saved `results/*.json` files and never refit a model or look at test images.

---

## 3. Classifiers: Random Forest

**Random forest.** A random forest is a collection of decision trees that vote on the label. Two sources of randomness make the trees different from each other:
- each tree is trained on a bootstrap sample of the training images (sampled with replacement);
- each split may only choose among a random subset of the pixels.

Each tree is grown deep, so on its own it overfits (low bias, high variance). Because the trees overfit in different ways, averaging their votes cancels much of that variance. The forest keeps the trees' ability to model non-linear pixel interactions, needs no feature scaling, and has few hyperparameters that matter.

*Hyperparameters investigated:*

| Hyperparameter | Values |
|---|---|
| `max_features` (pixels considered at each split) | log2 (9), sqrt (28), 0.1 (78), 0.2 (156) |
| `max_depth` | 10, 20, None (grow until leaves are pure) |
| `min_samples_leaf` | 1, 2, 5 |
| `n_estimators` (number of trees) | 10, 25, 50, 100, 200, 300, 400 |
| Fixed | Gini criterion, bootstrap sampling, `random_state = 178` |

*Software:* scikit-learn 1.9 `RandomForestClassifier` (trees grown in parallel on all CPU cores). Plots were made with matplotlib; McNemar tests use SciPy's exact binomial test.

*Selection procedure.* A full grid over all four hyperparameters would need 252 forests, so we tuned in two stages. Both stages use only the training and validation splits.
```
# stage 1: tree settings, with the forest size fixed at 100 trees
for (max_features, max_depth, min_samples_leaf) in the 4 x 3 x 3 grid:
    fit 100-tree forest on TRAIN (48k);  record TRAIN and VAL accuracy
best tree settings = argmax val_acc      # ties -> fewer leaves per tree
# stage 2: forest size, with the best tree settings
grow one forest from 10 to 400 trees (warm start), recording VAL accuracy at each size
n_estimators* = argmax val_acc           # ties -> fewer trees
final_model = fit forest(best settings, n_estimators*) on TRAIN ∪ VAL (60k)
report evaluate(final_model, TEST)       # test set touched once
```

---

## 5. Results: Random Forest

| | Train (60k) | Validation (12k) | **Test (10k)** |
|---|---|---|---|
| Accuracy | 1.000 | 0.884 | **0.879** |

Macro precision / recall / F1 on the test set: 0.878 / 0.879 / 0.878.

Best configuration: **300 trees, max_features = 0.1 (78 pixels per split), max_depth = None, min_samples_leaf = 1.** The final trees average depth 41 and 4,274 leaves each. Fitting the forest on 60,000 images takes about 100 s on an 8-core CPU.

Per-class test F1: Trouser 0.98, Sandal 0.97, Bag 0.97, Ankle boot 0.95, Sneaker 0.94, Dress 0.89, T-shirt/top 0.85, Coat 0.79, Pullover 0.79, **Shirt 0.66**.

### Hyperparameter analysis (`figures/rf_grid_heatmap.png`, `figures/rf_n_estimators.png`, `results/rf_grid.csv`)
- **Depth matters most, and deeper is better.** Unlike the single tree, where validation accuracy peaked at depth 12, every forest does best with fully grown trees. Limiting depth to 10 costs 2.5–3.2 points, for example 0.853 vs. 0.884 at max_features = 0.1. Raising `min_samples_leaf` from 1 to 5 lowers accuracy slightly, by up to 0.55 points for deep trees, and makes no real difference for depth-10 trees. Regularising the individual trees is unnecessary because averaging already removes their variance.
- **max_features shows the diversity/strength trade-off.** With 9 pixels per split (log2), the trees are very diverse but individually weak, and the forest reaches 0.873. Accuracy rises to 0.880 with 28 pixels (sqrt) and 0.884 with 78 (0.1), then falls slightly to 0.883 with 156 (0.2). At that point the trees are more alike, so averaging helps less, and fitting takes twice as long (54 s vs. 27 s per 100 trees).
- **More trees never hurt, but gains stop at about 100.** Validation accuracy rises from 0.859 with 10 trees to 0.884 with 100, then stays flat: 0.884 (200), 0.884 (300), 0.884 (400). The selected 300 trees beat 100 by only 0.0005, well inside seed noise, so 100 trees would perform essentially the same at a third of the cost.
- **The forest is much better than its own trees.** An individual tree from the forest scores only 0.771 validation accuracy on average (range 0.760–0.783). That is worse than the tuned single decision tree (0.820), because forest trees are unpruned and only see 78 pixels per split. Yet 300 of them voting together score 0.884. This is the clearest illustration in our project of variance reduction by averaging.
- **The 100% training accuracy is not a problem here.** The forest has the largest train–test gap of our four models (12.1 points). However, every attempt to shrink it (shallower trees, larger leaves) lowered validation accuracy. For a random forest, training accuracy says little about overfitting; validation accuracy is the number that counts.
- **Learning curve** (`figures/compare_tree_learning_curves.png`). The forest's validation accuracy rises from 0.824 with 2.4k images to 0.886 with 48k. It is still rising slowly, by about 0.5 points from 36k to 48k. The forest trained on 2,400 images already beats the single decision tree trained on all 48,000 (0.824 vs. 0.820).
- **Stability.** Refitting with 5 different seeds gives validation accuracy 0.884 ± 0.0011 (SD), so seed noise is much smaller than the differences between hyperparameters. Test accuracy (0.879) is 0.5 points below the selected validation score. That small drop is consistent with picking the best of 43 validation scores.
- **Pixel importance** (`figures/rf_feature_importance.png` vs. `figures/dt_feature_importance.png`). The single tree relies on a few pixels: its top pixel carries 25% of the importance, the top 10 carry 66%, and it uses only 497 of 784 pixels. The forest spreads its decisions out. Its top pixel carries 1.3%, the top 10 carry 10%, the top 50 carry 31%, and it uses all 784 pixels. No single pixel can flip the forest's prediction, which is part of why it is far more accurate than one tree.

---

## 5. Experimental Results: all four models

All numbers are on the official 10,000-image test set, each model's only test evaluation (`results/model_comparison.md`). "Train" is accuracy of the final model on the 60k images it was refit on. The 95% CI is the normal approximation ±1.96·√(acc(1−acc)/10000).

| Model | Best hyperparameters | Train acc | Val acc | **Test acc** (95% CI) | Test error | Macro P | Macro R | Macro F1 |
|---|---|---|---|---|---|---|---|---|
| Logistic Regression | L2, C=0.1 | 0.873 | 0.854 | **0.846** (0.839–0.853) | 0.154 | 0.845 | 0.846 | 0.845 |
| Decision Tree | entropy, max_depth=12, min_samples_leaf=5 | 0.880 | 0.820 | **0.813** (0.805–0.821) | 0.187 | 0.812 | 0.813 | 0.811 |
| Random Forest | 300 trees, max_features=0.1, unlimited depth, min_samples_leaf=1 | 1.000 | 0.884 | **0.879** (0.873–0.886) | 0.121 | 0.878 | 0.879 | 0.878 |
| MLP | hidden 1024-512, dropout 0.3, no weight decay | 0.954 | 0.901 | **0.898** (0.892–0.904) | 0.102 | 0.897 | 0.898 | 0.897 |

Figures: `figures/compare_accuracy.png` (test accuracy with CI, and train/validation/test for each model), `figures/compare_per_class_f1.png`, `figures/compare_error_overlap.png`, plus the per-model confusion matrices `figures/confusion_<model>.png`.

### Interpretation
- **Ranking: MLP > random forest > logistic regression > decision tree, and every gap is real.** The confidence intervals do not overlap. McNemar's exact test (`results/mcnemar.csv`), which compares two models on the test images where exactly one of them is right, gives p < 10⁻¹⁰ for all six pairs. The closest pair is the MLP vs. the random forest: the MLP is right on 490 images that the forest misses, and the forest is right on 302 that the MLP misses (p = 2·10⁻¹¹).
- **Macro F1 tells the same story as accuracy.** The classes are perfectly balanced (1,000 test images each), and every model's macro precision, recall and F1 are within 0.002 of its accuracy. Accuracy is therefore an adequate summary metric for this dataset.
- **Non-linear models win, and how they become non-linear matters.** Both non-linear models that average many components (the forest averages trees; the MLP combines many hidden units) beat the linear model by 3–5 points. A single tree, also non-linear, is *worse* than the linear model: it cuts the pixel space into axis-aligned boxes using one pixel at a time and overfits. Averaging 300 trees turns the worst model into the second best (+6.6 points), the largest single improvement in the project.
- **The models disagree about how much to fit the training data.**
  - Logistic regression has the smallest train–test gap (2.7 points) but also the lowest training accuracy. It underfits, because a linear boundary in pixel space cannot capture the classes.
  - The MLP (5.6 points) and the decision tree (6.7 points) sit in between.
  - The forest has the largest gap (12.1 points) yet the second-best test accuracy.

  The size of the train–test gap alone does not tell you which model generalises best.
- **The same classes are hard for every model** (`figures/compare_per_class_f1.png`). All four models rank the classes in nearly the same order. Trouser, Bag, Sandal, Sneaker and Ankle boot have F1 ≥ 0.87 for every model. Shirt is the worst class for every model (F1 0.555–0.725), followed by Pullover, Coat and T-shirt/top. Better models help most where the problem is hardest. Between the worst and best model, F1 improves by 0.17 on Shirt and about 0.12 on Pullover and Coat, but only 0.03 on Trouser. For the forest, 773 of its 1,209 errors (64%) are confusions among the four upper-body classes. Its biggest single confusions are Shirt→T-shirt/top (143) and Shirt→Pullover (115).

### Do the classifiers make the same errors? (`figures/compare_error_overlap.png`, `results/error_overlap.csv`)
- **Mostly yes: the better models' errors are largely a subset of the worse models' errors.**
  - 80% of the forest's errors are also made by the decision tree, and 75% by logistic regression.
  - 70–77% of the MLP's errors are also made by each of the other three models.
  - In the other direction, the forest fixes 901 of the decision tree's 1,871 errors and adds only 239 new ones.
- **A core of hard images defeats every model.** 533 test images (5.3%) are misclassified by all four models, and 186 of them are Shirts (`figures/hard_for_all.png`). On the 77% of test images where all four models agree, the shared prediction is correct 95.7% of the time.
- **Combining the models does not beat the best one.** A simple majority vote of the four models, with ties broken by the MLP, scores 0.890, *below* the MLP alone (0.898) (`results/ensemble_agreement.csv`). The weaker models share their mistakes, so they often outvote the MLP when it is right. Complementary information does exist: an "oracle" that is correct whenever at least one model is correct would reach 0.947. Capturing that would need a smarter combination, such as weighting by confidence or stacking, rather than voting.

---

## 6. Insights (random forest and model comparison)
- **Ensembling was the most surprising result.** Trees that individually score 77% combine into a forest that scores 88%. The forest also needed no feature scaling and no careful tuning: all 24 configurations with depth ≥ 20 fell within 1.6 points of each other. The final fit took under two minutes on a laptop CPU. It got within 2 points of the MLP, whose grid search took about 25 minutes. For a quick, strong baseline on tabular-style pixel features, a random forest is hard to beat.
- **Training accuracy can mislead.** The forest reaches 100% training accuracy and still generalises well, while logistic regression stays close to its training accuracy because it is too simple. Only held-out validation data told us which models to trust.
- **The remaining errors are about the data as much as the models.** All four models fail on the same 5% of images, and those images are mostly Shirts, Pullovers and Coats. At 28×28 grayscale, the details that separate these garments (collars, buttons, zips, fabric) are mostly lost; Jacob's error analysis also found likely labelling noise. Better classifiers on raw pixels will run into this ceiling.
- **What a real deployment would expose.** Both the forest and the MLP learn from fixed pixel positions. We measured shift sensitivity only for the MLP (MLP_ANALYSIS.md): its accuracy falls from 0.898 to 0.694 after a 2-pixel shift. We expect the forest to suffer similarly, because its splits test specific pixel locations, but we did not measure it. Real product photos are not centred or size-normalised like Fashion-MNIST. A deployed system would need models with built-in translation invariance (convolutional networks), or training data augmented with shifted and scaled copies. The models' agreement could also serve as a cheap confidence signal: when all four agree they are right 95.7% of the time, so disagreements could be sent to a human.

---

### Suggested figures for the 4–5 page report
Main text (pick 2–3): `compare_accuracy.png` (headline result), `compare_per_class_f1.png` (where the models differ), `compare_error_overlap.png` (same-errors question).
Appendix: `rf_grid_heatmap.png`, `rf_n_estimators.png`, `compare_tree_learning_curves.png`, `rf_feature_importance.png` next to `dt_feature_importance.png`, `confusion_random_forest.png`.
