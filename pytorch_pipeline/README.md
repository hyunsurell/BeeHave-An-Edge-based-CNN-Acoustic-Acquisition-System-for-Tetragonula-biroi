# BeeHave PyTorch controlled experiment

This directory is isolated from the completed TensorFlow/Keras experiment. It reuses the same manifests and a byte-identical copy of the frozen audio preprocessing code.

## Stage 1 only

The approved Stage 1 performs environment, manifest, preprocessing, model, CPU, and CUDA checks. It does not run feature-cache generation, Optuna, training, threshold tuning, or locked-test inference.

Run Stage 1 with:

```powershell
E:\BeeHave\.venv_pytorch\Scripts\python.exe E:\BeeHave\pytorch_pipeline_20261004\run_preflight.py `
  --output E:\BeeHave\results\pytorch_preflight_20261004 `
  --frozen-audio-features E:\BeeHave\cnn_pipeline_20261003\audio_features.py
```

Do not open `test_manifest.csv` during model development. Every later phase must preserve the sequence in `experiment_protocol.json` and requires explicit approval before execution.
