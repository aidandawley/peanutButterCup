# CS178 Project — Fashion-MNIST classification

Team: Aidan, Reise, Charlize, Jacob

## Setup
```bash
pip install -r requirements.txt
```
The dataset is already in `data/fashion/` (the official Zalando Fashion-MNIST files), so no download is needed.

## Shared code: use this for every model
`common.py` gives everyone **the same data split and the same metrics**, so our results can be compared directly.

```python
from common import get_splits, evaluate, print_report, save_results, set_seed

set_seed()
d = get_splits()            # pixels scaled to [0,1]; use scale=False for raw uint8
# d["X_train"], d["y_train"]  48,000 images -> fit models
# d["X_val"],   d["y_val"]    12,000 images -> choose hyperparameters
# d["X_full"],  d["y_full"]   60,000 = train+val -> refit the final model
# d["X_test"],  d["y_test"]   official 10,000 test set -> evaluate ONCE at the end

res = evaluate(final_model, d["X_test"], d["y_test"], name="Logistic Regression")
print_report(res)
save_results("logistic_regression", res, extra={"best_params": {...}, "val_acc": ...})
```

`evaluate()` returns accuracy/error, macro precision/recall/F1, per-class metrics, the confusion matrix and the raw test predictions.
`save_results()` writes `results/<name>.json`. `load_all_results()` and `error_overlap()` are there for the comparison table and the "do classifiers make the same errors?" analysis.

**Rules:** use `SEED = 178` (from `common.py`) for every `random_state`. Never tune on the test set.

## Who owns what
| Member | Files |
|---|---|
| Aidan | `logistic_regression.py`, `data_exploration.py`, `AIDAN_ANALYSIS.md` |
| Reise | `common.py` (shared eval + splits), `decision_tree.py`, `METHODOLOGY.md` |
| Charlize | `random_forest.py`, `compare_models.py`, `CHARLIZE_ANALYSIS.md` |
| Jacob | `mlp.py`, confusion matrices / error analysis |

## Current results (official test set)
| Model | Test accuracy | Macro F1 | Best hyperparameters |
|---|---|---|---|
| Logistic Regression | 0.8459 | 0.8450 | L2 regularization, C=0.1, lbfgs |
| Decision Tree | 0.8129 | 0.8114 | entropy, max_depth=12, min_samples_leaf=5 |
| Random Forest | 0.8791 | 0.8780 | 300 trees, max_features=0.1, unlimited depth, min_samples_leaf=1 |
| MLP | 0.8979 | 0.8973 | hidden 1024-512, dropout 0.3, weight decay 0, 28 epochs |

See [AIDAN_ANALYSIS.md](AIDAN_ANALYSIS.md) for the dataset, exploration,
preprocessing, and logistic regression results; [METHODOLOGY.md](METHODOLOGY.md)
for the experimental setup and decision-tree analysis; and
[MLP_ANALYSIS.md](MLP_ANALYSIS.md) for the MLP, confusion matrices, misclassified
examples, and limitations; and [CHARLIZE_ANALYSIS.md](CHARLIZE_ANALYSIS.md) for the
random forest, the four-model comparison, significance tests, and results interpretation.

## Running the experiments
```bash
python data_exploration.py     # training examples, class balance, class means, pixel statistics
python logistic_regression.py  # L2 regularization grid, final metrics, tuning plot
python decision_tree.py     # ~3-4 min
python mlp.py               # ~25 min on CPU (PyTorch)
python random_forest.py     # ~20-25 min on an 8-core laptop
python error_analysis.py    # confusion matrix per model + error overlap; run after the model scripts
python compare_models.py    # comparison table, significance tests, comparison figures (seconds)
```

`random_forest.py` grid-searches `max_features × max_depth × min_samples_leaf`
(4 × 3 × 3 = 36 configurations, 100 trees each) on the shared train/validation
split, then picks the number of trees (10–400) on validation, refits on all
60,000 training images and evaluates the official test set once. Outputs are
`results/random_forest.json`, `results/rf_grid.csv`, `results/rf_n_estimators.csv`,
`results/rf_learning_curve.csv` and `figures/rf_*.png`.

`compare_models.py` only reads the saved `results/*.json` files (no refitting,
no test images). It writes the cross-model table `results/model_comparison.{csv,md}`,
`results/per_class_f1.csv`, McNemar significance tests `results/mcnemar.csv`,
`results/ensemble_agreement.csv` and `figures/compare_*.png`.

`data_exploration.py` uses the shared 48,000-image training split for its image
examples, class means, and pixel histogram. Its class-count table also confirms
the validation split's balance. Test data contributes to none of its outputs.
It writes `figures/data_examples.png`, `figures/data_class_balance.png`,
`figures/data_class_means.png`, and `figures/data_pixel_histogram.png`, plus
`results/data_class_counts.csv`, `results/data_summary.csv`, and
`results/data_example_indices.csv`. Example selection uses seed 178, and the
indices refer to rows of the shared `X_train` array.

`logistic_regression.py` compares `C = {0.001, 0.01, 0.1, 1, 10}` on the shared
training/validation split using multinomial logistic regression with L2
regularization. It chooses the highest validation accuracy (ties favor smaller
`C`, meaning stronger regularization), refits on all 60,000 training images, and
evaluates the official test set once. Every fit must converge before final
results are reported. Outputs are `results/lr_grid.csv`,
`results/logistic_regression.json`, and `figures/lr_regularization_curve.png`.
The JSON includes the shared metrics and test predictions, final-fit diagnostics,
experiment settings, and library versions for reproducibility.

---
`mnist_reader.py` and `data/fashion/` come from [zalandoresearch/fashion-mnist](https://github.com/zalandoresearch/fashion-mnist) (MIT License).
