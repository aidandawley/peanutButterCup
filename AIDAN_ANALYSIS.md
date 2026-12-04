# Data, Exploration & Logistic Regression

*Aidan: report material for the dataset, preprocessing, shared partitions,
logistic regression, and its results.*

Reproduce the exploration with `python data_exploration.py` and the model
experiment with `python logistic_regression.py`. The measurements below come
from the CSV and JSON files linked beside each table.

## 2. Dataset and exploration

### Dataset and loading

Fashion-MNIST contains grayscale images of Zalando fashion products in ten
classes. The official dataset has 60,000 training images and 10,000 test images,
each 28 by 28 pixels. The project uses the compressed IDX files in
`data/fashion/`, loaded by `mnist_reader.py`. Class IDs follow the
[official Fashion-MNIST label mapping](https://github.com/zalandoresearch/fashion-mnist#labels).

| ID | Class | Training split | Validation split | Full official training set |
|---|---|---:|---:|---:|
| 0 | T-shirt/top | 4,800 | 1,200 | 6,000 |
| 1 | Trouser | 4,800 | 1,200 | 6,000 |
| 2 | Pullover | 4,800 | 1,200 | 6,000 |
| 3 | Dress | 4,800 | 1,200 | 6,000 |
| 4 | Coat | 4,800 | 1,200 | 6,000 |
| 5 | Sandal | 4,800 | 1,200 | 6,000 |
| 6 | Shirt | 4,800 | 1,200 | 6,000 |
| 7 | Sneaker | 4,800 | 1,200 | 6,000 |
| 8 | Bag | 4,800 | 1,200 | 6,000 |
| 9 | Ankle boot | 4,800 | 1,200 | 6,000 |
| **Total** | | **48,000** | **12,000** | **60,000** |

Source: [data_class_counts.csv](results/data_class_counts.csv). Each class is
exactly 10% of the training and validation partitions. Equal class counts make
accuracy a useful primary metric; macro F1 also gives each class equal weight
while accounting for both precision and recall.

![Class balance in the shared training and validation partitions](figures/data_class_balance.png)

### Visual exploration

The example gallery samples four images per class from the **48,000-image
training split**, using seed 178. It includes different patterns, brightnesses,
and garment shapes within each class. The selected positions in `X_train` are
recorded in [data_example_indices.csv](results/data_example_indices.csv).

![Four reproducible training examples per class](figures/data_examples.png)

Trousers have a distinctive two-leg outline, while footwear occupies a different
region of the image from most upper-body garments. Pullovers, coats, and shirts
often share a torso and sleeve outline. In the examples, even the Shirt class
includes both short- and long-sleeved items. These visual similarities suggest
that some classes may be harder to separate using raw pixels; they do not by
themselves measure classification difficulty.

The mean images average all 4,800 training images of each class, pixel by pixel.
Every panel uses the same 0–255 grayscale range, allowing brightness comparisons.
The related upper-body silhouettes remain visible, while the average trouser,
sneaker, and ankle-boot shapes are more distinct. Averaging blurs individual
details, so these images describe broad patterns rather than typical individual
examples or a classifier's learned weights.

![Mean training image for each class on a shared grayscale range](figures/data_class_means.png)

### Pixel statistics

Statistics use every pixel in the 48,000 training images, with population standard
deviation. Values are from [data_summary.csv](results/data_summary.csv).

| Property | Measured value |
|---|---:|
| Features per image | 784 |
| Raw data type | uint8 |
| Observed raw pixel range | 0–255 |
| Mean raw pixel value | 72.9216 |
| Raw pixel standard deviation | 89.9904 |
| Mean after division by 255 | 0.28597 |
| Standard deviation after division by 255 | 0.35290 |
| Pixels equal to zero | 50.20% |
| Pixel positions constant across all training images | 0 |
| Entirely zero training images | 0 |

Zero-valued pixels, consistent with the dark backgrounds visible in the gallery,
make up about half of the data. The histogram uses a logarithmic count axis so
the much smaller counts at nonzero intensities remain visible. Although many
pixels are zero in individual images, every pixel position varies somewhere in
the training set; all 784 input features are retained.

![Distribution of raw training pixel intensities](figures/data_pixel_histogram.png)

The exploration script obtains partitions through `get_splits(scale=False)`.
Image examples, means, and pixel statistics consume only `X_train` and `y_train`.
Validation labels supply class counts to verify stratification. The shared loader
also returns test arrays, but neither test images nor test labels contribute to
any exploration output.

## 3. Classifier: multinomial logistic regression

Logistic regression provides a linear baseline for the ten-class classification
task. For an image vector `x`, the model computes a score for each class,
`z_k = w_k^T x + b_k`, and converts the scores to probabilities:

$$
P(y=k\mid x)=\frac{\exp(z_k)}{\sum_{j=0}^{9}\exp(z_j)}.
$$

It predicts the class with the highest probability. Training minimizes
cross-entropy plus an L2 penalty on the coefficient weights. Smaller `C` means
stronger regularization, discouraging large coefficients. The implementation uses
scikit-learn's multinomial `LogisticRegression` with `solver="lbfgs"` and
`l1_ratio=0.0`, following the
[scikit-learn logistic regression API](https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.LogisticRegression.html).

The model stores 7,840 pixel coefficients and ten intercepts. Each class score
combines individual pixel values linearly, so the decision boundaries between
pairs of classes are linear in the 784-dimensional input space.

## 4. Preprocessing and experimental setup

**Shared partitions.** `common.get_splits()` reserves the official 10,000-image
test set for final evaluation. It divides the official 60,000 training images
into 48,000 training and 12,000 validation images using a stratified split,
`test_size=0.20`, and `random_state=178`. All model scripts use this same helper.
See [METHODOLOGY.md](METHODOLOGY.md) for the team's shared evaluation procedure.

**Input representation.** The loader flattens each 28 by 28 image into a vector
of 784 pixel values in a consistent order. `get_splits()` converts the raw
unsigned integers to float32 and divides by 255, giving inputs in [0, 1]. This
fixed conversion uses no estimated statistics from validation or test data.
Logistic regression uses these pixels directly and retains their original
positions; labels remain integer class IDs. Every training example has equal
weight.

**Selection and final refit.** The experiment fits a fresh model for each
`C` in `{0.001, 0.01, 0.1, 1, 10}` on the 48,000 training images, recording
training and validation accuracy. It selects the highest validation accuracy,
with ties favoring smaller `C`. The selected configuration is fitted from scratch
on all 60,000 official training images, then evaluated on the test set. The test
score is not used to select a configuration.

**Convergence and reproducibility.** All fits use `max_iter=2000`, `tol=1e-4`,
seed 178, and four BLAS threads. The script records iteration counts, convergence
warnings, and fitting times. It stops before final evaluation if a grid fit or
the final refit fails to converge. All five grid fits and the final refit
converged in the recorded run. The JSON records experiment settings and library
versions: Python 3.13.15, NumPy 2.5.3, SciPy 1.18.1, scikit-learn 1.9.1,
pandas 3.1.2, and matplotlib 3.11.2. Times below describe this run and depend on
the machine.

## 5. Logistic regression results

### Regularization experiment

Source: [lr_grid.csv](results/lr_grid.csv). Training scores here come from the
48,000-image fits, before the final refit.

| C | Training accuracy | Validation accuracy | Fit time (s) | Iterations |
|---:|---:|---:|---:|---:|
| 0.001 | 81.98% | 81.83% | 5.2 | 156 |
| 0.01 | 85.71% | 84.70% | 6.3 | 199 |
| **0.1** | **87.43%** | **85.43%** | **9.3** | **301** |
| 1 | 88.35% | 84.95% | 18.8 | 595 |
| 10 | 88.85% | 84.30% | 34.5 | 1,094 |

![Training and validation accuracy against regularization strength](figures/lr_regularization_curve.png)

At `C=0.001`, both scores are low and close together, consistent with underfitting
under strong regularization. Reducing regularization initially improves both
scores. Validation accuracy peaks at **C=0.1**, then declines while training
accuracy continues to increase. This growing gap is evidence of overfitting at
the weaker regularization settings. The training–validation gap at the selected
configuration is about 1.99 percentage points. We keep the prespecified grid;
the test result does not trigger another tuning round.

### Final evaluation

Source: [logistic_regression.json](results/logistic_regression.json). The final
model uses L2 regularization with `C=0.1` and converged in 315 iterations, taking
12.2 seconds to fit on all 60,000 training images in this run.

| Measurement | Accuracy | Data used to fit that model |
|---|---:|---|
| Training score during tuning (48k) | 87.43% | Training split (48k) |
| Validation score during tuning (12k) | 85.43% | Training split (48k) |
| Training score after final refit (60k) | 87.32% | Full official training set (60k) |
| **Official test score (10k)** | **84.59%** | Full official training set (60k) |

The training scores refer to different fitted models and different collections
of images, so they should not be treated as successive measurements of the same
model. The final model correctly classifies **8,459 of 10,000** test images and
makes **1,541 errors**, an error rate of 15.41%. Its macro precision, recall,
and F1 are **0.8447, 0.8459, and 0.8450**, respectively. Test accuracy is about
0.84 percentage points below the selected validation score; the two scores also
use different evaluation sets and training-set sizes.

| Class | Test precision | Test recall | Test F1 | Support |
|---|---:|---:|---:|---:|
| T-shirt/top | 0.803 | 0.809 | 0.806 | 1,000 |
| Trouser | 0.980 | 0.955 | 0.968 | 1,000 |
| Pullover | 0.729 | 0.740 | 0.734 | 1,000 |
| Dress | 0.826 | 0.874 | 0.849 | 1,000 |
| Coat | 0.740 | 0.760 | 0.750 | 1,000 |
| Sandal | 0.946 | 0.925 | 0.935 | 1,000 |
| Shirt | 0.633 | 0.569 | 0.599 | 1,000 |
| Sneaker | 0.908 | 0.941 | 0.924 | 1,000 |
| Bag | 0.931 | 0.942 | 0.936 | 1,000 |
| Ankle boot | 0.950 | 0.944 | 0.947 | 1,000 |

Trouser is the strongest class by F1, and Shirt is the weakest. Shirt recall of
0.569 means that 431 of the 1,000 actual shirts are misclassified. The largest
individual confusions are Shirt → T-shirt/top (137), Pullover → Coat (124), and
Shirt → Pullover (123). In total, 910 of the 1,541 errors (59.1%) are confusions
within T-shirt/top, Pullover, Coat, and Shirt. This concentration is consistent
with the visual overlap observed in the training examples and class means.
The confusion matrix and ordered test predictions are saved in the JSON for
the team's shared error analysis.

## 6. Interpretation and limitations

The model extracts useful information from raw pixel intensities and provides a
baseline for the team's nonlinear classifiers. Its main representational limit
is that scores depend on linear combinations of pixels. It cannot directly
learn nonlinear combinations of features, such as a relationship between a
collar shape and sleeve pattern, without additional features.

Each coefficient also belongs to a fixed pixel position. Flattening preserves
the values but gives the model no built-in sharing of weights across nearby
positions or tolerance to translation. This is a structural limitation; this
experiment does not measure accuracy on shifted images.

The selected setting is the best among five candidates on one fixed validation
partition. The experiment does not establish that `C=0.1` is optimal across all
possible values or data splits, and convergence only confirms the optimizer's
stopping criterion, not that the linear model is expressive enough. The results
support a regularized linear baseline with a persistent weakness on similar
upper-body garments. Further model comparisons belong in the team's combined
results section.

## Reproducing the artifacts

Install the repository dependencies, then run from the repository root:

```bash
python data_exploration.py
python logistic_regression.py
```

The exploration regenerates four `figures/data_*.png` plots and three
`results/data_*.csv` tables. Logistic regression regenerates its tuning table,
regularization plot, and final metrics JSON. `python error_analysis.py` reads
that JSON alongside the other available models to refresh the team's confusion
matrices and error-overlap outputs.
