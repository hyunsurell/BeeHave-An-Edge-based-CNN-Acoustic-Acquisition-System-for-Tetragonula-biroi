# BeeHave MFCC + SVM controlled comparator

This new folder does not modify the completed TensorFlow/Keras or PyTorch CNN pipelines. It builds a classical MFCC + SVM comparator using the identical source-group-safe train, validation, and locked-test manifests.

## What is held constant

- Three-second mono input at 16 kHz.
- DC removal, deterministic training-only gain augmentation, and the selected 80–7,600 Hz fourth-order bandpass.
- Hann STFT with `n_fft=1024` and `hop_length=512`.
- 128 mel filters spanning 20–7,600 Hz, power spectrogram, and 80 dB truncation.
- Class mapping: non-bee = 0; bee present = 1.
- Same 11,094 training, 2,255 validation, and 2,225 locked-test rows.
- All selection and threshold decisions occur before the MFCC+SVM test predictions are opened.

The only necessary feature change is that MFCC DCT coefficients and temporal statistics replace the CNN-specific standardized/resized Log-Mel image. A `StandardScaler` is fitted on training data only.

## Why there is not a TensorFlow SVM and a PyTorch SVM

TensorFlow/Keras and PyTorch are neural-network frameworks. The standard kernel SVM is supplied by scikit-learn/libsvm and is framework-independent. Implementing two approximate neural hinge-loss classifiers would not be the same algorithm and would weaken the thesis comparison. The scientifically defensible experiment compares:

1. TensorFlow/Keras Log-Mel CNN;
2. PyTorch Log-Mel CNN; and
3. scikit-learn MFCC + SVM.

The corrected search uses `LinearSVC`/LIBLINEAR for scalable linear candidates and `SVC(kernel="rbf")`/LIBSVM for nonlinear candidates. Linear fits are capped at 50,000 iterations and rejected if they do not converge. The interrupted all-LIBSVM pilot is retained separately for audit and none of its trials are reused in the corrected study.

## Approval-gated chronology

Use `E:\BeeHave\.venv\Scripts\python.exe` from this folder. First print a stage's configuration, inspect it, and obtain approval before running the stage without `--print-config`.

```powershell
cd E:\BeeHave\mfcc_svm_pipeline_20261006

& E:\BeeHave\.venv\Scripts\python.exe preflight.py

& E:\BeeHave\.venv\Scripts\python.exe prepare_features.py --print-config
& E:\BeeHave\.venv\Scripts\python.exe prepare_features.py

& E:\BeeHave\.venv\Scripts\python.exe run_optuna_search.py --print-config
& E:\BeeHave\.venv\Scripts\python.exe run_optuna_search.py

& E:\BeeHave\.venv\Scripts\python.exe confirm_candidates.py --print-config
& E:\BeeHave\.venv\Scripts\python.exe confirm_candidates.py

& E:\BeeHave\.venv\Scripts\python.exe train_final_model.py --print-config
& E:\BeeHave\.venv\Scripts\python.exe train_final_model.py

& E:\BeeHave\.venv\Scripts\python.exe tune_validation_threshold.py --print-config
& E:\BeeHave\.venv\Scripts\python.exe tune_validation_threshold.py

& E:\BeeHave\.venv\Scripts\python.exe evaluate_locked_test.py --print-config
& E:\BeeHave\.venv\Scripts\python.exe evaluate_locked_test.py

& E:\BeeHave\.venv\Scripts\python.exe compare_algorithms.py --print-config
& E:\BeeHave\.venv\Scripts\python.exe compare_algorithms.py
```

Do not skip directly to locked testing. Test results must never be used to change MFCC count, statistics, delta order, SVM kernel, `C`, `gamma`, class weighting, calibration, or threshold.
