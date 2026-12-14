# EchoForge — Evaluation Protocol

## 1. Dataset scope

### Design machines
- Fan
- Slide rail
- Valve

### Held-out machines
- Gearbox
- Bearing

Held-out machines must not be used during model development or tuning before Day 8.

## 2. Training data

- Train anomaly detectors using normal recordings only.
- Use normal training clips for the training, validation, and calibration splits.
- Split normal training clips into:
  - 70% training
  - 15% validation
  - 15% calibration
- Use contiguous blocks when assigning clips to splits.
- Sort clips by file index before creating the blocks.
- Keep neighbouring recordings from leaking across splits.
- Fit all feature scalers using the training split only.

## 3. Test data

- Test labels must never be used for model training, threshold tuning, or model selection.
- Test labels may only be used for final evaluation.
- Keep the test set separate from training, validation, and calibration.

## 4. Evaluation metrics

Report the following metrics:

- ROC-AUC
- Partial ROC-AUC with maximum FPR of 0.1
- True Positive Rate (TPR) at 0.1% FPR
- TPR at 1% FPR
- False alarms per hour

Assume each audio clip represents 10 seconds.
Therefore, 360 clip-level decisions correspond to one hour.

## 5. Statistical uncertainty

- Report 95% bootstrap confidence intervals.
- Use 1,000 bootstrap samples.
- Use 3 random seeds for neural models.

## 6. Reporting

- Report results separately for each machine and domain where applicable.
- Preserve per-clip anomaly scores.
- Record model configurations and random seeds.
- Compare deep-learning models against the reference detector.

## 7. Changes after seeing results

No changes.

Any proposed change must be documented with a clear justification before it is adopted.
