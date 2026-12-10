| Model | Best hyperparameters | Train acc | Val acc | **Test acc** (95% CI) | Test error | Macro P | Macro R | Macro F1 |
|---|---|---|---|---|---|---|---|---|
| Logistic Regression | L2, C=0.1 | 0.8731 | 0.8543 | **0.8459** (0.839–0.853) | 0.1541 | 0.8447 | 0.8459 | 0.8450 |
| Decision Tree | entropy, max_depth=12, min_samples_leaf=5 | 0.8800 | 0.8203 | **0.8129** (0.805–0.821) | 0.1871 | 0.8118 | 0.8129 | 0.8114 |
| Random Forest | 300 trees, max_features=0.1, max_depth=None, min_samples_leaf=1 | 1.0000 | 0.8843 | **0.8791** (0.873–0.885) | 0.1209 | 0.8782 | 0.8791 | 0.8780 |
| MLP | hidden 1024-512, dropout 0.3, weight decay 0.0 | 0.9539 | 0.9012 | **0.8979** (0.892–0.904) | 0.1021 | 0.8972 | 0.8979 | 0.8973 |
