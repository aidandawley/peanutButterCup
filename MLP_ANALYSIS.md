# Neural Network & Error Analysis
*(Jacob: draft text for report sections 3 (MLP part), 5 (MLP results) and 6 (error analysis and limitations). The setup is the shared one in METHODOLOGY.md section 4.)*

Reproduce with `python mlp.py` and then `python error_analysis.py`, from the repo root. That takes about 25 minutes on a 20-thread laptop CPU. The outputs are `results/mlp.json`, `results/mlp_grid.csv`, `results/error_overlap.csv`, `results/top_confusions.csv` and `figures/mlp_*.png`, `figures/confusion_*.png`, `figures/hard_for_all.png`.

---

## 3. Classifiers: Multilayer Perceptron

**MLP.** A feed-forward neural network. Each hidden layer computes ReLU(Wx + b) and is followed by dropout. A final linear layer produces 10 class scores, which a softmax turns into probabilities. The weights are learned by minimising cross-entropy with the Adam optimiser on minibatches. The network reads the image as a flat vector of 784 pixels, so it has no built-in idea of which pixels are neighbours. It also has no built-in tolerance to shifts.

*Hyperparameters investigated* (full grid, 34 configurations; dropout is skipped for the model with no hidden layer):

| Hyperparameter | Values |
|---|---|
| Hidden layers (widths) | none (linear softmax), 128, 256, 512, 1024, 256-128, 512-256, 1024-512, 512-256-128 |
| Dropout after each hidden layer | 0, 0.3 |
| L2 weight decay (Adam) | 0, 1e-4 |
| Epochs | early stopping on validation accuracy, patience 5, max 40 |
| Fixed | Adam, learning rate 1e-3, batch size 128, PyTorch default initialisation |

Inputs are the [0, 1] pixels from `get_splits()`. Each model then standardises them with the mean and standard deviation of the data it is trained on. The setting with no hidden layer is multinomial logistic regression trained the same way, so it serves as a linear reference point.

*Software:* PyTorch 2.15 (CPU) for the network and training loop. The shared `common.py` (scikit-learn 1.9) provides the split and the metrics.

*Final refit.* Following the shared procedure, the selected configuration is retrained on train + validation (60k). There is no validation set left for early stopping at that point, so it trains for the number of epochs early stopping chose during tuning (28).

---

## 5. Results: MLP

| | Train (60k) | Validation (12k) | **Test (10k)** |
|---|---|---|---|
| Accuracy | 0.954 | 0.901 | **0.898** |

Macro precision / recall / F1 on the test set: 0.897 / 0.898 / 0.897.

Best configuration: **two hidden layers of 1024 and 512 units, dropout 0.3, no weight decay** (1,333,770 parameters, 28 epochs).

Per-class test F1: Trouser 0.99, Bag 0.98, Sandal 0.97, Ankle boot 0.96, Sneaker 0.95, Dress 0.91, T-shirt/top 0.85, Coat 0.83, Pullover 0.82, **Shirt 0.73**.

### Architecture tuning (`figures/mlp_tuning.png`, `results/mlp_grid.csv`)
- **One hidden layer gives almost all of the gain.** The linear model reaches 0.855 validation accuracy. Every one of the 32 hidden-layer configurations lands between 0.892 and 0.901, so adding a hidden layer of only 128 units is worth about 4 points.
- **Width, depth and regularisation barely matter after that.** The top ten configurations all fall between 0.897 and 0.901. Retraining the winner with seeds 1–3 gives 0.901, 0.897 and 0.900 (mean of all four seeds 0.900, SD 0.002). The differences among the top configurations are therefore about the size of seed noise, and the selection among them is close to arbitrary. Going from 100K to 1.3M parameters buys less than half a point.
- **Dropout helps most of the bigger networks, and weight decay is not consistent.** Dropout 0.3 without weight decay is the best setting for 512, 256-128, 512-256, 1024-512 and 512-256-128. The exception is the single 1024-unit layer, where it is the worst of the four. Weight decay of 1e-4 raises validation accuracy in only 3 of 16 comparisons (by at most 0.005) and lowers it in the other 13.
- **Overfitting is moderate and controlled by early stopping.** For the selected model, training accuracy keeps rising after validation accuracy levels off around epoch 20 (right panel of the figure). The final train–test gap is 5.6 points. Without dropout, the 1024-unit network reaches 0.974 training accuracy for the same validation accuracy, so it memorises more without generalising better.
- **Test vs validation.** Test accuracy (0.898) is 0.3 points below the selected validation score (0.901). This is the mild optimism we expect from picking the best of 34 validation scores, and it is within the seed spread.

---

## 6. Error Analysis & Limitations

### Confusion matrices (`figures/confusion_mlp.png`, `figures/confusion_decision_tree.png`)
- **Upper-body garments account for most errors.** 662 of the MLP's 1,021 test errors (65%) are confusions among T-shirt/top, Pullover, Coat and Shirt. The largest cells are Shirt→T-shirt/top (140), Coat→Pullover (86), Pullover→Shirt (83), Pullover→Coat (76) and T-shirt/top→Shirt (69). Shirt is the worst class (recall 0.70), because it overlaps with all three of the others.
- **Footwear is the second, much smaller group.** Confusions among Sandal, Sneaker and Ankle boot account for 114 errors (11%). Trouser and Bag are almost never confused with anything.
- **The decision tree has the same structure, but more errors.** It makes 1,871 errors, and its top confusions are the same garment pairs (Shirt→T-shirt/top 189, Pullover→Coat 155, Coat→Pullover 143).

### Do the classifiers make the same errors? (`results/error_overlap.csv`)
- **The MLP's errors are mostly a subset of the tree's.** 711 test images are misclassified by both models. That is 70% of the MLP's errors but only 38% of the tree's. In other words, the MLP fixes about 1,160 of the tree's mistakes and adds about 310 of its own.
- **The other models also make most of the MLP's mistakes.** Logistic regression also gets 784 of the MLP's 1,021 errors wrong (77%), and the random forest 719 (70%). Only 101 of the MLP's errors are not made by any of the other three models.
- **Images all four models miss are concentrated in a few classes.** 533 test images are misclassified by all four models (decision tree, logistic regression, MLP and random forest). That is 52% of the MLP's errors. Of these, 186 are Shirts, 88 Pullovers, 80 Coats and 67 T-shirt/tops, so 79% are upper-body garments (`figures/hard_for_all.png`). These look like the inherently hard images for any classifier that works on raw pixels.

### Misclassified examples (`figures/mlp_misclassified.png`)
The 24 errors the MLP was most confident about (predicted-class probability ≈ 1.00) fall into three groups:
- **Probably mislabeled or atypical.**
  - A strapless top labeled T-shirt/top, predicted Bag.
  - A tank-shaped bag labeled Bag, predicted T-shirt/top.
  - An image of two shoes labeled Ankle boot, predicted T-shirt/top.
  - A dark hooded coat, predicted Bag.
  - A narrow jumpsuit labeled Trouser, predicted Dress, and a narrow dress predicted Trouser.

  Fashion-MNIST labels come from Zalando's product codes, not from looking at the image, so some label noise is expected.
- **Ambiguous at 28×28.**
  - T-shirts with a button placket, labeled Shirt and predicted T-shirt/top.
  - Long-sleeved light tops, where Pullover vs Shirt is decided by collars, buttons or zips that downsampling mostly erases.
  - A high-heeled open-sided ankle boot, predicted Sandal.
- **Unusual patterns.** Patterned dresses with short or no visible sleeves get called Shirt or Bag. The MLP relies heavily on overall silhouette and brightness, so a busy texture or an unusual outline throws it off.

### Model limitations
1. **No tolerance to shifts (`figures/mlp_shift.png`).** The MLP learns a weight for every pixel position, so the same garment moved slightly is a different input to it. We shifted the test images up, down, left or right and re-scored the final model without retraining:

   | Shift (pixels) | 0 | 1 | 2 | 3 | 4 |
   |---|---|---|---|---|---|
   | Test accuracy | 0.898 | 0.842 | 0.694 | 0.534 | 0.410 |

   A 1-pixel shift costs 5.6 points, and a 3-pixel shift (about 10% of the image width) drops accuracy below 54%. Fashion-MNIST hides this weakness because every image is centred and size-normalised. A convolutional network, which shares weights across positions, is the standard fix. Training on shifted copies (data augmentation) would also help.
2. **Capacity is not the bottleneck.** Thirteen times more parameters (101K → 1.3M) gives less than half a point of validation accuracy, while the train–test gap grows. A better inductive bias, such as convolutions, or more data would help more than a bigger MLP.
3. **Some errors are made with high confidence.** The median predicted probability is 0.9998 on correct predictions and 0.660 on errors, so low confidence does flag many mistakes. But 171 errors (17%) have probability above 0.9, and the model is slightly overconfident in the middle range:
   - predictions with confidence 0.90–0.99 average 0.958 but are right only 91.2% of the time;
   - predictions with confidence 0.70–0.90 average 0.805 confidence and are right 78.3% of the time.

   The raw softmax should be calibrated (for example with temperature scaling on the validation set) before it is used to reject uncertain predictions.
4. **Model selection is within noise.** The top ten configurations differ by less than the seed-to-seed spread (SD 0.002). One validation split cannot reliably rank them. Several seeds per configuration or k-fold cross-validation would be needed to claim one architecture is better.
5. **The labels set a ceiling.** Several of the most confident errors look mislabeled or are truly ambiguous at this resolution. Part of the remaining 10% error is therefore not fixable by any model trained on these images and labels.
