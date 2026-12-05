# Log-Mel CNN versus Librosa MFCC + scikit-learn/LIBSVM SVM

All three frozen models were compared on the same 2,225 locked-test clips and class labels.

| Model | Accuracy | Balanced accuracy | Precision | Recall | Specificity | F1 | ROC-AUC | PR-AUC | Errors |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| TensorFlow/Keras Log-Mel CNN | 0.996404 | 0.996619 | 1.000000 | 0.993238 | 1.000000 | 0.996607 | 0.999997 | 0.999997 | 8 |
| PyTorch Log-Mel CNN | 0.995506 | 0.995773 | 1.000000 | 0.991547 | 1.000000 | 0.995756 | 0.999994 | 0.999995 | 10 |
| Librosa MFCC + scikit-learn/LIBSVM SVM | 0.977978 | 0.979290 | 1.000000 | 0.958580 | 1.000000 | 0.978852 | 0.999707 | 0.999752 | 49 |

Pairwise McNemar tests and source-group cluster-bootstrap intervals are stored in `pairwise_statistical_comparisons.json`. Statistical significance and practical edge-device cost should be interpreted separately.

This internal test comparison does not establish field accuracy under a new microphone, hive, location, or acoustic environment.
