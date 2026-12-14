# EchoForge — Shortcut Analysis

## 1. Objective

Investigate whether simple audio statistics reveal differences between normal and anomalous fan recordings, and whether operating-domain variation could introduce misleading signals.

## 2. Dataset

- Machine: Fan
- Split: Test
- Total recordings: 200
- Source normal: 50
- Source anomaly: 50
- Target normal: 50
- Target anomaly: 50

Test labels were used only for descriptive analysis.

## 3. Features examined

- RMS (Root Mean Square): Measures signal energy.
- Spectral centroid: Estimates the spectral centre of mass, often associated with the brightness of a sound.

## 4. Observations

### RMS

The distributions are tightly concentrated around 0.032 across all four groups.

Normal and anomalous recordings show substantial similarity within both source and target domains.

There are several low-value outliers, particularly among source recordings.

**Observation:** RMS does not show an obvious separation between normal and anomalous recordings.

### Spectral centroid

Source recordings have substantially higher spectral centroids than target recordings.

Within each domain, normal and anomalous distributions overlap considerably.

**Observation:** Domain variation appears more prominent than label-related variation in spectral centroid.

## 5. Implications

- RMS alone is unlikely to provide sufficient anomaly discrimination.
- Spectral centroid appears sensitive to operating-domain differences.
- Models should be evaluated carefully across domains.
- Domain variation must not be mistaken for anomaly-related information.

## 6. Limitations

- This analysis covers only the fan machine.
- Only two simple audio statistics were examined.
- Boxplots provide descriptive evidence, not statistical significance.
- These findings do not establish that either feature is entirely useless for anomaly detection.

## 7. Conclusion

The initial shortcut analysis reveals substantial domain variation in spectral centroid and little obvious normal-anomaly separation in average RMS.

These observations will inform subsequent feature engineering and model evaluation.