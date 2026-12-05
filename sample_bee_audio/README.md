# BeeHave IEEE Log-Mel Visualization Package

This package contains manuscript-ready waveform and log-mel visualizations for one bee and one non-bee training example.

## Actual selected audio

- `audio/bee_selected_raw_native_stereo_48k_pcm32.wav`: exact 3-s native excerpt selected from the one-hour source.
- `audio/bee_selected_raw_active_channel_mono_48k_pcm32.wav`: unchanged active channel for convenient listening.
- `audio/bee_selected_audition_only_plus24dB_mono_48k.wav`: listening-only gain copy; never used for figures or the model.
- `audio/non_bee_selected_raw_original_3s.wav`: byte-identical copy of the selected non-bee dataset clip.

The `model_reader_input` files show the waveform after only channel conversion, resampling, and length correction. The `preprocessed` files additionally contain DC removal and 80-7,600 Hz bandpass filtering.

## Figures

PDF files are preferred for IEEE submission because plots and text remain vector-based. TIFF and PNG copies are provided at 600 dpi. See `documentation/IEEE_methodology_and_figure_explanations.md` for manuscript text and captions.

## Reproducibility

- Bee sample: `session_20260930_024032__part02__segment0901`
- Non-bee sample: `NB07016`
- Canonical preprocessing SHA-256: `1364cd146982f05a93c962d5fffccc3bc3f817e910a27b4833aea43282216172`
- Figure generator: `generate_ieee_logmel_figures.py`
