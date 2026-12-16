### Day 1:

* Set up the EchoForge project structure and Git repository.
* Installed Python 3.11, created a virtual environment, and configured dependencies.
* Downloaded and inspected the DCASE 2025 fan dataset (1,000 training, 200 test, 100 supplemental WAV files).
* Verified training metadata consistency. 1,000 unique entries matching 1,000 training recordings.
* Studied waveforms, sampling rate, Fourier Transforms, frequency, FFT, and the Shannon-Nyquist theorem.
* Visualised the waveform and frequency spectrum.

### Day 2:

* Generated metadata for 1,300 Fan audio recordings and validated the dataset structure.
* Implemented the Log-Mel feature extraction pipeline and successfully extracted features from all 1,300 recordings.
* Validated extracted features for shape, data type, determinism, and numerical stability.
* Conducted RMS and spectral centroid shortcut analysis, generated distribution plots, and documented the findings.
* Finalized the evaluation protocol and revised experimental scope: Fan will be the sole development machine, while slide rail, valve, gearbox, and bearing remain reserved until Day 8.

### Day 3:

* Implemented evaluate.py with ROC-AUC, partial ROC-AUC, TPR at fixed FPR, false alarms/hour, and bootstrap confidence intervals.
* Implemented a reproducible 70/15/15 split of normal Fan training recordings into training (699), validation (151), and calibration (150), maintaining contiguous recording blocks.
* Implemented a 640-dimensional statistical log-Mel feature representation and a configurable kNN anomaly detector using training-only standardisation.
* Executed the Fan reference detector with k=5 and k=10. Obtained ROC-AUC scores of 0.5265 and 0.5663, respectively. Recorded exploratory results and bootstrap confidence intervals.
* Achieved 42/42 passing tests. Generated per-recording anomaly scores at reports/scores/fan_reference.csv. Documented the exploratory test-set comparison and froze the baseline against further test-driven tuning.

### Day 4:
* aborted

