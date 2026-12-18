# Model comparison

Fitted on the training split only, scored on the validation split only.
The threshold for each model is the one that maximises F1 on validation.
Average Precision (PR-AUC) is the primary metric; accuracy is not reported
because the late class is a small minority.

| Model | Average Precision | Precision | Recall | F1 | ROC-AUC | Threshold | Train (s) | Predict (s) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| catboost | 0.2064 | 0.1951 | 0.4626 | 0.2745 | 0.6776 | 0.4638 | 21.6 | 0.03 |
| linear_svm | 0.1902 | 0.2245 | 0.3846 | 0.2835 | 0.6524 | 0.1894 | 1.0 | 0.02 |
| logistic_regression | 0.1901 | 0.2217 | 0.3950 | 0.2840 | 0.6531 | 0.5961 | 0.2 | 0.01 |
| random_forest | 0.1887 | 0.1835 | 0.4563 | 0.2618 | 0.6460 | 0.0725 | 32.2 | 0.99 |
| xgboost | 0.1803 | 0.1612 | 0.5546 | 0.2498 | 0.6454 | 0.3633 | 2.4 | 0.11 |
| dummy | 0.1070 | 0.0000 | 0.0000 | 0.0000 | 0.5000 | 0.5000 | 0.1 | 0.01 |

## What each model is doing here

- **catboost**: Gradient boosting with native categorical handling for customer_state.
- **linear_svm**: Maximum-margin linear classifier; scores from decision_function.
- **logistic_regression**: Linear model; the reference every non-linear model has to beat.
- **random_forest**: Bagged decision trees; non-linear baseline with no scaling.
- **xgboost**: Gradient-boosted trees; the reference of the boosting family.
- **dummy**: Class-prior baseline only; not a deployment candidate.

Notes:

- `linear_svm` has no `predict_proba`; its scores are `decision_function`
  values, so its threshold is on the score scale, not a probability scale.
- `dummy` predicts a constant class prior, so at any threshold it either
  flags every order or none. Its Average Precision equals the late rate.
