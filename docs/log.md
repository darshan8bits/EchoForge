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

