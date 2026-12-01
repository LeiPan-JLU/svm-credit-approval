# Technical summary

## Data

UCI Credit Approval (ID = 27), 690 samples, 15 attributes (6 numeric, 9
categorical), 67 missing cells (`?`) in 37 rows. The binary label is `+`
(approved, 307) vs `-` (rejected, 383). A stratified 70/30 split with
`random_state=42` gives 483 training and 207 test samples.

All preprocessing is inside a scikit-learn `Pipeline` / `ColumnTransformer` so
that imputation, scaling, and one-hot encoding are fitted only on the training
split. The encoded feature dimension is 46.

## Experiments

1. **Kernel comparison** with C = 1: linear, polynomial (degree 3), and RBF.
   Metrics: accuracy, precision, recall, F1, support-vector count, training and
   test errors, confusion matrix.
2. **Margin sweep** with the linear kernel and
   C in {0.01, 0.1, 1, 10, 100, 10000}: track test metrics, support vectors,
   mistakes, geometric margin width, and margin violations.
3. **Final model selection** on the training set: compare direct standardization
   with `log1p` + standardization; use 5-fold stratified `GridSearchCV` over
   kernel, C, and gamma; evaluate the selected model once on the test set.

## Key results

Kernel comparison (C = 1):

| Kernel | Test Acc. | F1 | SV | Test errors |
|---|---:|---:|---:|---:|
| Linear | 0.8937 | 0.8900 | 179 | 22 |
| Poly (d=3) | 0.8841 | 0.8696 | 254 | 24 |
| RBF | 0.8937 | 0.8842 | 237 | 22 |

For the linear kernel, C = 0.1 gives the highest single-split test accuracy
(0.9130), but its geometric margin is 1.3743 and its test error is 18; at
C >= 10 the model collapses to 0.8551 test accuracy and a 0.35 margin.

The selected model is `log1p` + standardization + polynomial kernel (degree 2,
C = 0.5, gamma = `scale`):

- 5-fold CV accuracy: 0.8695
- test accuracy: 0.9034
- precision: 0.9091
- recall: 0.8696
- F1: 0.8889
- support vectors: 240
- false approvals: 8 (linear baseline: 19)

## Interpretation

The one-hot encoded table already has a strong linear signal: a linear SVM with
C = 1 is competitive with nonlinear kernels. Increasing C narrows the margin and
fits overlapping training points, which raises test error. The final model uses
cross-validation rather than the test set to choose the kernel and C, and
log1p compression reduces the influence of long-tailed numeric attributes.
The lower false-positive count is relevant for credit approval, where approving
a bad application is costly.

## Limitations

- One 70/30 split; test conclusions are point estimates.
- Small tabular dataset (690 rows); deeper nonlinear models overfit quickly.
- The dataset is anonymized and historical; results are not a deployment policy.
