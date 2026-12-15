# EchoForge — Fan Reference Baseline

**Experiment:** kNN Reference Anomaly Detector  
**Date:** 15 December 2026  
**Machine:** Fan  
**Feature representation:** 640-dimensional statistical log-Mel representation  
**Reference bank:** 699 normal training recordings  
**Validation:** 151 recordings  
**Calibration:** 150 recordings  
**Test:** 200 recordings (100 normal, 100 anomalous)

## Results

| Metric | k=5 | k=10 |
|---|---:|---:|
| ROC-AUC | 0.5265 | 0.5663 |
| Partial ROC-AUC | 0.5284 | 0.6026 |
| TPR @ 1% FPR | 0.05 | 0.16 |
| TPR @ 5% FPR | 0.11 | 0.26 |
| TPR @ 10% FPR | 0.17 | 0.29 |

### ROC-AUC 95% Bootstrap Confidence Intervals

- k=5: [0.4500, 0.6038]
- k=10: [0.4858, 0.6471]

## Observations

1. Both configurations demonstrate relatively weak anomaly discrimination.
2. k=10 performed better than k=5 across all reported metrics.
3. Both confidence intervals include 0.5.
4. The statistical log-Mel representation and kNN detector provide an initial reference point for evaluating more advanced approaches.

## Experimental Integrity Note

Both configurations were evaluated against the test set during exploration. These results are exploratory and must not be presented as an untouched final evaluation. No further hyperparameter tuning will be performed using this test set.

## Output

`reports/scores/fan_reference.csv`

Note: This file contains the per-recording scores from the most recent execution (k=10). Preserve separate outputs if retaining both configurations is required.