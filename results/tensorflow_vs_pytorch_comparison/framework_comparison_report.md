# TensorFlow/Keras vs PyTorch: formal locked-test comparison

## Comparison design

Both pipelines used the same train/validation/test split, the same 2,225 locked test clips, the same class mapping (non-bee = 0; bee present = 1), and the same audio preprocessing. Each model used its own validation-selected and frozen threshold: 0.5075232992 for TensorFlow and 0.59867800775 for PyTorch. This report was generated only from saved predictions; no model inference, threshold tuning, or test-driven retraining was performed.

## Main results

| Metric | TensorFlow/Keras | PyTorch | TensorFlow − PyTorch |
|---|---:|---:|---:|
| Accuracy | 99.640449% | 99.550562% | +0.089888 percentage points |
| Balanced accuracy | 99.661877% | 99.577346% | +0.084531 pp |
| Precision | 100.000000% | 100.000000% | +0.000000 pp |
| Recall / sensitivity | 99.323753% | 99.154691% | +0.169062 pp |
| Specificity | 100.000000% | 100.000000% | +0.000000 pp |
| F1-score | 99.660729% | 99.575552% | +0.085178 pp |
| MCC | 0.992809150 | 0.991020466 | +0.001788684 |
| ROC-AUC | 0.999996755 | 0.999994321 | +0.000002434 |
| PR-AUC | 0.999997141 | 0.999995008 | +0.000002132 |
| Log loss (lower is better) | 0.010267810 | 0.012413000 | -0.002145190 |

TensorFlow made 8 false negatives and no false positives. PyTorch made 10 false negatives and no false positives. Thus, TensorFlow has the higher point estimate, but the absolute accuracy difference is only 0.089888 percentage points.

## Paired analysis and McNemar test

The models were both correct on 2,213 clips and both wrong on 6. TensorFlow alone was correct on 4 clips; PyTorch alone was correct on 2. The exact two-sided McNemar p-value is **0.6875**. At alpha = 0.05, this does not reject equal paired error rates. Therefore, the two-error advantage for TensorFlow is not statistically significant on this test set.

The ordinary McNemar calculation treats paired clips as independent. Consecutive 3-second clips can be correlated within a source recording, and all observed mistakes came from the same bee recording group. The accompanying source-group cluster bootstrap therefore provides a more cautious uncertainty analysis. Its 95% percentile interval for TensorFlow accuracy minus PyTorch accuracy is [+0.000000, +0.132305] percentage points.

## Complexity and deployment interpretation

The TensorFlow inference model has 84,497 parameters, whereas the PyTorch model has 183,683 parameters (2.17× as many). The saved `.keras` file is 758.8 KiB and the `.pt` file is 728.5 KiB. These raw file sizes are not a fair Raspberry Pi runtime comparison because the formats store different metadata and neither is necessarily the final deployment representation.

No valid cross-framework latency conclusion is made here. The saved PyTorch evaluation contains a desktop-GPU timing, while the TensorFlow locked evaluation does not contain a matching timing under the same warm-up, batch size, runtime, and device. Raspberry Pi benchmarking should compare deployment-ready formats under identical hardware and preprocessing conditions.

## Conclusion

TensorFlow/Keras has the best numerical locked-test result: two fewer false negatives, slightly higher accuracy/recall/F1/AUC, and lower log loss. However, McNemar's test does not show a statistically significant difference. The scientifically defensible conclusion is that both performed extremely well on the internal locked split, with TensorFlow holding a small, non-significant point-estimate advantage and using fewer parameters.

This experiment compares the **completed optimized pipelines**, not framework engines in isolation. Optuna selected different architectures and the final learning-rate strategies differed. Performance differences therefore cannot be attributed solely to TensorFlow versus PyTorch.
