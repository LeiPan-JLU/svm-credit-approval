# SVM Credit Approval: Kernels, Margin Control, and Cross-Validated Model Selection

[![Code](https://img.shields.io/badge/Code-scikit--learn-f7931e)](https://github.com/LeiPan-JLU/svm-credit-approval)
[![Python](https://img.shields.io/badge/Python-3.10%2B-3776ab)](requirements.txt)

A complete support-vector-machine study on the UCI **Credit Approval** dataset:
data cleaning, leakage-safe preprocessing, kernel comparison, margin analysis,
and a cross-validated final model for predicting whether a credit-card
application is approved.

![Kernel comparison](figures/svm_kernel_comparison.png)

## Dataset and protocol

- **690 samples**, 15 features: 6 numeric (A2, A3, A8, A11, A14, A15) and 9 categorical.
- Labels: `+` (approved, 307) -> 1; `-` (rejected, 383) -> 0.
- **67 missing cells** (`?`) across **37 rows**.
- Stratified **70/30** split with `random_state=42`: 483 train / 207 test.
- All preprocessing is fitted **inside a Pipeline on the training split only**:
  median imputation + `StandardScaler` for numeric features; most-frequent
  imputation + one-hot encoding for categorical features. Encoded dimension: **46**.
- The test set is used only for the final evaluation.

## Results

### 1. Kernel comparison (C = 1)

| Kernel | Test Acc. | Precision | Recall | F1 | Support Vectors | Test Errors |
|---|---:|---:|---:|---:|---:|---:|
| Linear | **0.8937** | 0.8241 | **0.9674** | **0.8900** | 179 | 22 |
| Poly (degree 3) | 0.8841 | 0.8696 | 0.8696 | 0.8696 | 254 | 24 |
| RBF | **0.8937** | 0.8571 | 0.9130 | 0.8842 | 237 | 22 |

The linear kernel is already strong after one-hot encoding; more flexible
kernels raise training accuracy but do not improve test performance. The linear
model has the fewest support vectors and the best F1.

### 2. Linear-kernel margin sweep

| C | Test Acc. | Margin Width | Support Vectors | Test Errors |
|---:|---:|---:|---:|---:|
| 0.01 | 0.9034 | 2.0334 | 289 | 20 |
| 0.1 | **0.9130** | 1.3743 | 198 | **18** |
| 1 | 0.8937 | 0.6673 | 179 | 22 |
| 10 | 0.8551 | 0.3531 | 168 | 30 |
| 100 | 0.8551 | 0.3453 | 167 | 30 |
| 10000 | 0.8551 | 0.3456 | 165 | 30 |

As `C` grows, the geometric margin shrinks and the model fits the training
overlap more aggressively; test error eventually rises. The apparent C = 0.1
peak is a single-split fluctuation, not a reliable model-selection signal.

![Margin and support vectors](figures/svm_c_effect.png)

### 3. Cross-validated final model

A second preprocessing variant applies `log1p` to right-skewed non-negative
features before standardization. A 5-fold stratified `GridSearchCV` on the
**training set only** selected:

- kernel: polynomial, degree 2
- `C = 0.5`, `gamma = 'scale'`
- preprocessing: `log1p` + standardization

| Metric | Value |
|---|---:|
| CV accuracy | 0.8695 |
| Test accuracy | 0.9034 |
| Precision | 0.9091 |
| Recall | 0.8696 |
| F1 | 0.8889 |
| Support vectors | 240 |
| False positives | 8 (linear baseline: 19) |

The tuned model reduces false approvals from 19 to 8 while keeping test
accuracy at 0.9034, which is preferable in a credit-risk setting.

![Confusion matrices](figures/svm_confusion.png)

## Repository layout

```text
code/
  svm_credit_approval.py   data loading, preprocessing, kernels, C sweep, GridSearchCV
  make_svm3_figures.py     regenerates the report-style figures
  svm3_results.json        all numeric results used above
data/
  crx.data                 UCI Credit Approval data (690 rows)
  crx.names                attribute documentation
  credit.names             dataset documentation
figures/
  svm_kernel_comparison.png
  svm_c_effect.png
  svm_confusion.png
docs/
  report-summary.md        methods, results, and analysis (no student ID)
```

## Reproduce

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
pip install -r requirements.txt

python code/svm_credit_approval.py
python code/make_svm3_figures.py
```

`svm_credit_approval.py` writes `code/svm3_results.json`; the figures script
reads that file and writes the three English figures above.

## Notes

- `SVM1` and `SVM2` in the original course folder are separate lab exercises
  (linear SVM on Breast Cancer Wisconsin and kernel demonstrations on Dry Bean).
  `SVM2` contains an unfinished TODO template, so it is intentionally not mixed
  into this final project.
- The course report is not included; `docs/report-summary.md` contains the
  technical summary without personal information.
- UCI Credit Approval is a public, anonymized dataset and is redistributed here
  only in its original small `crx.data` form.

## Citation

```bibtex
@misc{pan2026svmcredit,
  author = {Pan, Lei},
  title  = {SVM Credit Approval: Kernels, Margin Control, and Cross-Validated Model Selection},
  year   = {2026},
  url    = {https://github.com/LeiPan-JLU/svm-credit-approval}
}
```

## License

MIT License, Copyright (c) 2026 Lei Pan. The UCI dataset retains its original
terms.
