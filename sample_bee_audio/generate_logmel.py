"""Generate reproducible IEEE-ready BeeHave waveform/log-mel figures and audio excerpts."""

from __future__ import annotations

import hashlib
import importlib.util
import json
import math
import shutil
import sys
from pathlib import Path

import librosa
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import soundfile as sf
from matplotlib.patches import FancyBboxPatch
from scipy.signal import resample_poly, welch


ROOT = Path(r"E:\BeeHave")
OUTPUT = ROOT / "methodology_logmel_visualizations_20261006"
FIGURES = OUTPUT / "figures"
AUDIO = OUTPUT / "audio"
DOCUMENTATION = OUTPUT / "documentation"

CANONICAL_FEATURES = ROOT / "cnn_pipeline" / "audio_features.py"
TRAIN_MANIFEST = ROOT / "dataset" / "dataset_split_20261003" / "train_manifest.csv"
BEE_ANNOTATIONS = (
    ROOT
    / "dataset"
    / "bee_dataset_preparation_20260930"
    / "final_annotations"
    / "training_eligible_bee_present_8287.csv"
)

BEE_ID = "session_20260930_024032__part02__segment0901"
NON_BEE_ID = "NB07016"
FILTER_NAME = "bandpass_80_7600"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_canonical_module():
    spec = importlib.util.spec_from_file_location("beehave_canonical_audio_features", CANONICAL_FEATURES)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot import {CANONICAL_FEATURES}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def resample_fix_length(audio: np.ndarray, source_sr: int, target_sr: int, target_samples: int) -> np.ndarray:
    waveform = np.asarray(audio, dtype=np.float32)
    if waveform.ndim == 2:
        waveform = np.mean(waveform, axis=1, dtype=np.float32)
    if source_sr != target_sr:
        divisor = math.gcd(int(source_sr), int(target_sr))
        waveform = resample_poly(
            waveform,
            target_sr // divisor,
            source_sr // divisor,
        ).astype(np.float32, copy=False)
    if len(waveform) < target_samples:
        waveform = np.pad(waveform, (0, target_samples - len(waveform)))
    return np.nan_to_num(waveform[:target_samples]).astype(np.float32, copy=False)


def logmel_db(waveform: np.ndarray, config) -> np.ndarray:
    mel = librosa.feature.melspectrogram(
        y=np.asarray(waveform, dtype=np.float32),
        sr=config.sample_rate,
        n_fft=config.n_fft,
        hop_length=config.hop_length,
        n_mels=config.n_mels,
        fmin=config.fmin,
        fmax=config.fmax,
        power=2.0,
        center=True,
        window="hann",
    )
    return librosa.power_to_db(mel, ref=np.max, top_db=config.top_db).astype(np.float32)


def configure_matplotlib() -> None:
    matplotlib.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
            "font.size": 8,
            "axes.titlesize": 8,
            "axes.labelsize": 8,
            "xtick.labelsize": 7,
            "ytick.labelsize": 7,
            "legend.fontsize": 7,
            "figure.titlesize": 9,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "axes.linewidth": 0.6,
            "lines.linewidth": 0.7,
        }
    )


FREQ_TICKS = [20, 100, 250, 500, 1000, 2000, 4000, 7600]


def mel_tick_positions(config) -> tuple[np.ndarray, list[str]]:
    low = float(librosa.hz_to_mel(config.fmin))
    high = float(librosa.hz_to_mel(config.fmax))
    values = np.asarray(FREQ_TICKS, dtype=float)
    positions = (librosa.hz_to_mel(values) - low) / (high - low)
    return positions, [f"{int(v)}" for v in values]


def plot_waveform(ax, waveform: np.ndarray, sample_rate: int, title: str, ylim: float) -> None:
    time = np.arange(len(waveform), dtype=float) / sample_rate
    ax.plot(time, waveform, color="#1f4e79", linewidth=0.55)
    ax.set_xlim(0.0, 3.0)
    ax.set_ylim(-ylim, ylim)
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Amplitude")
    ax.set_title(title, loc="left", fontweight="bold")
    ax.grid(True, linewidth=0.3, alpha=0.35)


def plot_spectrogram(ax, matrix: np.ndarray, title: str, config, *, normalized: bool) -> None:
    vmin, vmax = (-1.0, 1.0) if normalized else (-config.top_db, 0.0)
    image = ax.imshow(
        matrix,
        origin="lower",
        aspect="auto",
        interpolation="nearest",
        extent=(0.0, 3.0, 0.0, 1.0),
        cmap="magma",
        vmin=vmin,
        vmax=vmax,
        rasterized=True,
    )
    positions, labels = mel_tick_positions(config)
    ax.set_yticks(positions, labels)
    ax.set_xlim(0.0, 3.0)
    ax.set_ylim(0.0, 1.0)
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Frequency (Hz; mel scale)")
    ax.set_title(title, loc="left", fontweight="bold")
    cbar = plt.colorbar(image, ax=ax, pad=0.012, fraction=0.042)
    cbar.ax.tick_params(labelsize=6)
    cbar.set_label("Standardized value" if normalized else "Relative power (dB)", fontsize=7)


def save_figure(fig, base: Path) -> None:
    fig.savefig(base.with_suffix(".pdf"), bbox_inches="tight")
    fig.savefig(base.with_suffix(".png"), dpi=600, bbox_inches="tight")
    fig.savefig(base.with_suffix(".tiff"), dpi=600, bbox_inches="tight", pil_kwargs={"compression": "tiff_lzw"})
    plt.close(fig)


def main_comparison_figure(sample: dict, config, class_title: str, base: Path) -> None:
    raw = sample["model_input_waveform"]
    processed = sample["processed_waveform"]
    ylim = max(float(np.max(np.abs(raw))), float(np.max(np.abs(processed))), 1e-5) * 1.08
    fig, axes = plt.subplots(2, 2, figsize=(7.16, 5.45), constrained_layout=True)
    plot_waveform(axes[0, 0], raw, config.sample_rate, "(a) Unfiltered waveform after format harmonization", ylim)
    plot_waveform(axes[0, 1], processed, config.sample_rate, "(b) Preprocessed waveform", ylim)
    plot_spectrogram(axes[1, 0], sample["raw_logmel_db"], "(c) Unfiltered log-mel spectrogram", config, normalized=False)
    plot_spectrogram(axes[1, 1], sample["final_input"], "(d) Final 128 x 128 CNN input", config, normalized=True)
    fig.suptitle(class_title, fontweight="bold")
    save_figure(fig, base)


def spectral_progression_figure(sample: dict, config, class_title: str, base: Path) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(7.16, 2.42), constrained_layout=True)
    plot_spectrogram(axes[0], sample["raw_logmel_db"], "(a) Unfiltered log-mel", config, normalized=False)
    plot_spectrogram(axes[1], sample["filtered_logmel_db"], "(b) Bandpass-filtered log-mel", config, normalized=False)
    plot_spectrogram(axes[2], sample["final_input"], "(c) Standardized/resized input", config, normalized=True)
    fig.suptitle(class_title, fontweight="bold")
    save_figure(fig, base)


def combined_figure(bee: dict, non_bee: dict, config, base: Path) -> None:
    fig, axes = plt.subplots(4, 2, figsize=(7.16, 9.0), constrained_layout=True)
    bee_ylim = max(np.max(np.abs(bee["model_input_waveform"])), np.max(np.abs(bee["processed_waveform"])), 1e-5) * 1.08
    non_ylim = max(np.max(np.abs(non_bee["model_input_waveform"])), np.max(np.abs(non_bee["processed_waveform"])), 1e-5) * 1.08
    plot_waveform(axes[0, 0], bee["model_input_waveform"], config.sample_rate, "(a) Bee: unfiltered waveform", float(bee_ylim))
    plot_waveform(axes[0, 1], bee["processed_waveform"], config.sample_rate, "(b) Bee: preprocessed waveform", float(bee_ylim))
    plot_spectrogram(axes[1, 0], bee["raw_logmel_db"], "(c) Bee: unfiltered log-mel", config, normalized=False)
    plot_spectrogram(axes[1, 1], bee["final_input"], "(d) Bee: final CNN input", config, normalized=True)
    plot_waveform(axes[2, 0], non_bee["model_input_waveform"], config.sample_rate, "(e) Non-bee: unfiltered waveform", float(non_ylim))
    plot_waveform(axes[2, 1], non_bee["processed_waveform"], config.sample_rate, "(f) Non-bee: preprocessed waveform", float(non_ylim))
    plot_spectrogram(axes[3, 0], non_bee["raw_logmel_db"], "(g) Non-bee: unfiltered log-mel", config, normalized=False)
    plot_spectrogram(axes[3, 1], non_bee["final_input"], "(h) Non-bee: final CNN input", config, normalized=True)
    fig.suptitle("Raw and model-ready acoustic representations", fontweight="bold")
    save_figure(fig, base)


def pipeline_figure(base: Path) -> None:
    steps = [
        "3-s audio\nwindow",
        "Mono + 16-kHz\nresampling",
        "Pad/truncate\nto 48,000 samples",
        "DC-mean\nremoval",
        "Training only:\n-12 to +12 dB gain",
        "4th-order Butterworth\nbandpass, 80-7,600 Hz\n(zero phase)",
        "Hann STFT\nN=1,024, H=512",
        "128-band mel power\n20-7,600 Hz",
        "Relative dB\n80-dB range",
        "Per-example\nstandardization\nclip +/-4 SD; divide by 4",
        "Resize to\n128 x 128 x 1",
    ]
    fig, ax = plt.subplots(figsize=(7.16, 3.0))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    columns = 6
    rows = 2
    box_w, box_h = 0.145, 0.22
    x_positions = np.linspace(0.01, 0.99 - box_w, columns)
    y_positions = [0.64, 0.16]
    coords = []
    for index, label in enumerate(steps):
        if index < columns:
            x, y = x_positions[index], y_positions[0]
        else:
            reverse_index = columns - 1 - (index - columns)
            x, y = x_positions[reverse_index], y_positions[1]
        coords.append((x, y))
        patch = FancyBboxPatch(
            (x, y), box_w, box_h,
            boxstyle="round,pad=0.008,rounding_size=0.012",
            edgecolor="#1f4e79", facecolor="#eaf2f8", linewidth=0.9,
        )
        ax.add_patch(patch)
        ax.text(x + box_w / 2, y + box_h / 2, label, ha="center", va="center", fontsize=6.5)
    for index in range(len(coords) - 1):
        x1, y1 = coords[index]
        x2, y2 = coords[index + 1]
        if index == columns - 1:
            ax.annotate("", xy=(x2 + box_w, y2 + box_h), xytext=(x1 + box_w / 2, y1), arrowprops=dict(arrowstyle="->", lw=0.8, color="#333333"))
        elif y1 == y2 and x2 > x1:
            ax.annotate("", xy=(x2, y2 + box_h / 2), xytext=(x1 + box_w, y1 + box_h / 2), arrowprops=dict(arrowstyle="->", lw=0.8, color="#333333"))
        else:
            ax.annotate("", xy=(x2 + box_w, y2 + box_h / 2), xytext=(x1, y1 + box_h / 2), arrowprops=dict(arrowstyle="->", lw=0.8, color="#333333"))
    ax.text(0.5, 0.96, "BeeHave waveform-to-log-mel preprocessing pipeline", ha="center", va="top", fontsize=9, fontweight="bold")
    ax.text(0.5, 0.04, "Gain augmentation is disabled for validation, testing, deployment, and the manuscript examples.", ha="center", va="bottom", fontsize=6.5, style="italic")
    save_figure(fig, base)


def summarize_signal(waveform: np.ndarray, sample_rate: int) -> dict:
    rms = float(np.sqrt(np.mean(np.square(waveform, dtype=np.float64))))
    frequencies, power = welch(waveform, fs=sample_rate, nperseg=4096, noverlap=2048)
    mask = (frequencies >= 80.0) & (frequencies <= 2000.0)
    local_frequency = frequencies[mask]
    local_power = power[mask]
    top_indices = np.argsort(local_power)[::-1][:12]
    total = max(float(np.sum(power)), np.finfo(float).tiny)
    return {
        "rms_dbfs": float(20.0 * np.log10(max(rms, 1e-12))),
        "peak": float(np.max(np.abs(waveform))),
        "clipping_fraction": float(np.mean(np.abs(waveform) >= 0.999)),
        "energy_below_80_hz_fraction": float(np.sum(power[frequencies < 80.0]) / total),
        "energy_above_7600_hz_fraction": float(np.sum(power[frequencies > 7600.0]) / total),
        "dominant_frequencies_80_to_2000_hz": [float(v) for v in local_frequency[top_indices]],
    }


def build_sample(row: pd.Series, config, canonical, *, bee: bool) -> dict:
    source_path = Path(row["source_audio_path"])
    segment_path_value = row.get("segment_audio_path", "")
    segment_path = Path(segment_path_value) if isinstance(segment_path_value, str) and segment_path_value else None
    if bee:
        with sf.SoundFile(source_path, mode="r") as handle:
            native_sr = int(handle.samplerate)
            native_channels = int(handle.channels)
            native_subtype = handle.subtype
            start_frame = int(round(float(row["start_seconds"]) * native_sr))
            frame_count = int(round(3.0 * native_sr))
            handle.seek(start_frame)
            native_int = handle.read(frame_count, dtype="int32", always_2d=True)
        raw_path = AUDIO / "bee_selected_raw_native_stereo_48k_pcm32.wav"
        sf.write(raw_path, native_int, native_sr, subtype="PCM_32")
        active_path = AUDIO / "bee_selected_raw_active_channel_mono_48k_pcm32.wav"
        sf.write(active_path, native_int[:, 0], native_sr, subtype="PCM_32")
        native_float = native_int.astype(np.float32) / np.float32(2**31)
        active_float = native_float[:, 0]
        audition = np.clip(active_float * (10.0 ** (24.0 / 20.0)), -1.0, 1.0)
        audition_path = AUDIO / "bee_selected_audition_only_plus24dB_mono_48k.wav"
        sf.write(audition_path, audition, native_sr, subtype="PCM_24")
        exact_copy_verified = bool(np.array_equal(sf.read(raw_path, dtype="int32", always_2d=True)[0], native_int))
    else:
        if segment_path is None:
            raise RuntimeError("Expected a physical non-bee segment")
        raw_path = AUDIO / "non_bee_selected_raw_original_3s.wav"
        shutil.copy2(segment_path, raw_path)
        native_float, native_sr = sf.read(segment_path, dtype="float32", always_2d=True)
        native_channels = int(native_float.shape[1])
        native_subtype = sf.info(segment_path).subtype
        active_float = native_float[:, 0]
        active_path = raw_path
        audition_path = raw_path
        exact_copy_verified = sha256(segment_path) == sha256(raw_path)

    input_waveform = resample_fix_length(native_float, native_sr, config.sample_rate, config.target_samples)
    processed = canonical.preprocess_waveform(
        input_waveform,
        FILTER_NAME,
        config,
        training=False,
        sample_id=str(row["sample_id"]),
    )
    raw_db = logmel_db(input_waveform, config)
    filtered_db = logmel_db(processed, config)
    final_input = canonical.waveform_to_log_mel(processed, config)[..., 0]

    input_audio_path = AUDIO / ("bee_selected_model_reader_input_mono_16k.wav" if bee else "non_bee_selected_model_reader_input_mono_16k.wav")
    processed_audio_path = AUDIO / ("bee_selected_preprocessed_mono_16k.wav" if bee else "non_bee_selected_preprocessed_mono_16k.wav")
    sf.write(input_audio_path, input_waveform, config.sample_rate, subtype="PCM_24")
    sf.write(processed_audio_path, processed, config.sample_rate, subtype="PCM_24")

    return {
        "row": row.to_dict(),
        "native_sample_rate": native_sr,
        "native_channels": native_channels,
        "native_subtype": native_subtype,
        "raw_path": raw_path,
        "active_path": active_path,
        "audition_path": audition_path,
        "model_reader_input_path": input_audio_path,
        "processed_path": processed_audio_path,
        "exact_raw_copy_or_sample_verification": exact_copy_verified,
        "model_input_waveform": input_waveform,
        "processed_waveform": processed,
        "raw_logmel_db": raw_db,
        "filtered_logmel_db": filtered_db,
        "final_input": final_input,
        "raw_metrics": summarize_signal(input_waveform, config.sample_rate),
        "processed_metrics": summarize_signal(processed, config.sample_rate),
    }


def metadata_record(sample: dict) -> dict:
    row = sample["row"]
    return {
        "sample_id": row["sample_id"],
        "class_name": row["class_name"],
        "category": row["category"],
        "split": row["split"],
        "source_collection": row["source_collection"],
        "source_group_id": row["source_group_id"],
        "source_recording_id": row["source_recording_id"],
        "source_audio_path": row["source_audio_path"],
        "segment_audio_path": row.get("segment_audio_path", ""),
        "start_seconds": float(row["start_seconds"]),
        "end_seconds": float(row["end_seconds"]),
        "annotation_label": row["annotation_label"],
        "reviewer": row.get("reviewer", ""),
        "reviewed_at": row.get("reviewed_at", ""),
        "native_sample_rate": sample["native_sample_rate"],
        "native_channels": sample["native_channels"],
        "native_subtype": sample["native_subtype"],
        "exact_raw_copy_or_sample_verification": sample["exact_raw_copy_or_sample_verification"],
        "raw_metrics_after_format_harmonization": sample["raw_metrics"],
        "processed_metrics": sample["processed_metrics"],
        "audio_outputs": {
            name: {"path": str(path), "sha256": sha256(path), "duration_seconds": sf.info(path).duration, "sample_rate": sf.info(path).samplerate, "channels": sf.info(path).channels}
            for name, path in {
                "raw_native": sample["raw_path"],
                "active_channel": sample["active_path"],
                "audition_copy": sample["audition_path"],
                "model_reader_input": sample["model_reader_input_path"],
                "preprocessed": sample["processed_path"],
            }.items()
        },
    }


def write_documentation(config, bee_meta: dict, non_meta: dict, bee_annotation: dict) -> None:
    methods = f"""# IEEE-Style Methodology Text and Figure Explanations

## A. Audio Preprocessing and Log-Mel Spectrogram Generation

All recordings were represented as fixed-duration 3-s acoustic windows. Each input was converted to mono by averaging the available channels, resampled to {config.sample_rate:,} Hz using polyphase resampling, and padded or truncated to {config.target_samples:,} samples. Resampling to 16 kHz established an 8-kHz Nyquist limit while retaining the analysis band used by the classifier. The sample mean was then removed to suppress the direct-current component. During model training only, a deterministic gain perturbation uniformly spanning {config.training_gain_db_min:.0f} to +{config.training_gain_db_max:.0f} dB was applied as augmentation. This gain operation was disabled for validation, testing, Raspberry Pi inference, and the manuscript examples.

The waveform was conditioned using a fourth-order Butterworth bandpass filter from 80 to 7,600 Hz. The filter was implemented in second-order-section form and applied forward and backward, producing zero phase shift. Let x_r[n] denote the resampled mono waveform. Direct-current removal produced x_0[n] = x_r[n] - mean(x_r), after which the bandpass operator produced x_f[n].

Short-time spectral analysis used a {config.n_fft}-sample Hann window and a hop length of {config.hop_length} samples. For time frame m and frequency bin k, the short-time Fourier transform was

X(m,k) = sum_n x_f[n + mH] w[n] exp(-j 2 pi k n / N),

where N = {config.n_fft}, H = {config.hop_length}, and w[n] is the Hann window. The power spectrum P(m,k) = |X(m,k)|^2 was projected through {config.n_mels} triangular mel filters spanning {config.fmin:.0f}-{config.fmax:.0f} Hz. The resulting mel power was converted to relative decibels using the maximum mel power as the reference and an {config.top_db:.0f}-dB dynamic-range limit.

To prevent microphone gain from becoming a classification shortcut, every log-mel example was standardized independently. If S is the decibel matrix, the model representation was computed as

S_hat = clip((S - mu_S) / sigma_S, -{config.standardization_clip:.0f}, +{config.standardization_clip:.0f}) / {config.standardization_clip:.0f}.

The standardized matrix was bilinearly resized to {config.image_height} x {config.image_width} and stored as a single-channel float32 tensor with dimensions {config.image_height} x {config.image_width} x 1. Thus, the unfiltered and filtered diagnostic spectrograms are expressed in decibels, whereas the final CNN panel contains standardized values in [-1, 1]; their color-bar values must not be compared numerically.

## B. Representative Sample Selection

The bee example was training sample `{bee_meta['sample_id']}`, a locally acquired *Tetragonula biroi* window manually labeled `bee_present`. Its annotation contained no documented environmental interference, it contained no clipping, and its spectrum showed a dominant component near 180 Hz with a clear harmonic near 360 Hz. The original native 48-kHz stereo excerpt is supplied with the figure package. The phrase *wing-beat-dominant* is used instead of *anechoic* or *absolutely noise-free*, because an outdoor field recording cannot establish the complete absence of environmental energy.

The non-bee example was training sample `{non_meta['sample_id']}`, a locally recorded and manually accepted chicken vocalization. This class-relevant farm sound provides a contrasting non-bee pattern while preserving the identical three-second duration and preprocessing parameters.

The frequency structure of the selected bee excerpt is biologically plausible. Duell *et al.* reported an average wing-beat frequency of 204.6 +/- 8.3 Hz across the studied stingless-bee species [1]. Emralino *et al.* reported several colony acoustic peaks for *Trigona biroi* (currently *Tetragonula biroi*), including components near 147, 167, 223, 324, and 438 Hz under the investigated colony conditions [2]. These publications support plausibility but do not by themselves prove the biological source of every spectral line in a field recording.

## C. Figure Captions

**Fig. 1.** Representative wing-beat-dominant *Tetragonula biroi* training window. (a) Unfiltered waveform after channel conversion, resampling, and fixed-length formatting. (b) Waveform after direct-current removal and zero-phase 80-7,600 Hz Butterworth filtering. (c) Unfiltered 128-band log-mel spectrogram in relative decibels. (d) Final per-example-standardized and 128 x 128 resized tensor supplied to the CNN. Horizontal ridges around the fundamental and its harmonics indicate persistent tonal bee-related energy. The final panel uses standardized values rather than decibels.

**Fig. 2.** Representative non-bee chicken training window processed using the identical acoustic pipeline. Compared with the bee example, energy is more time-varying and broadly distributed, with prominent components at higher frequencies. Applying an identical pipeline to both classes prevents class-dependent preprocessing from biasing the classifier.

**Fig. 3.** Spectral progression from the unfiltered log-mel representation, through bandpass conditioning, to the final standardized CNN tensor. Filtering removes energy outside the retained 80-7,600 Hz band, while per-example standardization reduces sensitivity to absolute recording gain and emphasizes relative spectrotemporal structure.

**Fig. 4.** Complete BeeHave waveform-to-log-mel preprocessing sequence. The gain perturbation is a training-only augmentation; all other deterministic operations are shared by training, validation, testing, and deployment.

## D. Interpretation Notes

The bandpass filter should not be described as isolating only a single wing-beat frequency. It retains a broad acoustic range so that the CNN can learn the fundamental, harmonics, temporal modulation, and contextual differences between bee and non-bee audio. Moreover, standardization does not denoise the signal; it changes the numerical distribution of each spectrogram. The comparison figures therefore document representation changes, not proof that all background sound was eliminated.

## References

[1] M. E. Duell, C. J. Klok, D. W. Roubik, and J. F. Harrison, "Size-dependent scaling of stingless bee flight metabolism reveals an energetic benefit to small body size," *Integrative and Comparative Biology*, vol. 62, no. 5, pp. 1429-1438, Nov. 2022, doi: 10.1093/icb/icac131.

[2] F. M. Emralino, M. U. Herrera, and C. Cervancia, "Investigation on the sounds produced by queenright and queenless colony of stingless bee Trigona biroi," in *Proc. 26th Samahang Pisika ng Pilipinas Physics Congress*, Philippines, 2008, paper SPP-2008-PB-06.
"""
    (DOCUMENTATION / "IEEE_methodology_and_figure_explanations.md").write_text(methods, encoding="utf-8")

    readme = f"""# BeeHave IEEE Log-Mel Visualization Package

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

- Bee sample: `{bee_meta['sample_id']}`
- Non-bee sample: `{non_meta['sample_id']}`
- Canonical preprocessing SHA-256: `{sha256(CANONICAL_FEATURES)}`
- Figure generator: `generate_ieee_logmel_figures.py`
"""
    (OUTPUT / "README.md").write_text(readme, encoding="utf-8")

    try:
        from docx import Document
        from docx.enum.text import WD_LINE_SPACING
        from docx.shared import Inches, Pt

        doc = Document()
        section = doc.sections[0]
        section.top_margin = Inches(0.7)
        section.bottom_margin = Inches(0.7)
        section.left_margin = Inches(0.7)
        section.right_margin = Inches(0.7)
        styles = doc.styles
        styles["Normal"].font.name = "Times New Roman"
        styles["Normal"].font.size = Pt(10)
        styles["Normal"].paragraph_format.line_spacing_rule = WD_LINE_SPACING.SINGLE
        doc.add_heading("Audio Preprocessing and Log-Mel Spectrogram Visualization", level=1)
        for block in methods.split("\n\n"):
            block = block.strip()
            if not block or block.startswith("# "):
                continue
            if block.startswith("## "):
                doc.add_heading(block[3:], level=2)
            else:
                paragraph = doc.add_paragraph(block.replace("**", "").replace("`", ""))
                paragraph.paragraph_format.space_after = Pt(4)
        for image_name, caption in [
            ("combined_bee_non_bee_raw_vs_final_ieee.png", "Combined raw and model-ready bee/non-bee representations."),
            ("beehave_preprocessing_pipeline_ieee.png", "Complete waveform-to-log-mel preprocessing pipeline."),
        ]:
            doc.add_picture(str(FIGURES / image_name), width=Inches(6.8))
            p = doc.add_paragraph(caption)
            p.style = styles["Caption"]
        doc.save(DOCUMENTATION / "IEEE_methodology_and_figure_explanations.docx")
    except ImportError:
        pass


def main() -> int:
    if OUTPUT.exists():
        existing_files = {path.relative_to(OUTPUT).as_posix() for path in OUTPUT.rglob("*") if path.is_file()}
        allowed_partial = {"generate_ieee_logmel_figures.py"}
        completed_metadata = OUTPUT / "sample_selection_and_processing_metadata.json"
        recognized_completed_package = False
        if completed_metadata.exists():
            try:
                previous = json.loads(completed_metadata.read_text(encoding="utf-8"))
                recognized_completed_package = previous.get("purpose") == "IEEE manuscript waveform and log-mel visualization"
            except (OSError, json.JSONDecodeError):
                recognized_completed_package = False
        if existing_files - allowed_partial and not recognized_completed_package:
            raise SystemExit(f"Safety refusal: unexpected output already exists: {OUTPUT}")
    for directory in (OUTPUT, FIGURES, AUDIO, DOCUMENTATION):
        directory.mkdir(parents=True, exist_ok=True)
    shutil.copy2(Path(__file__), OUTPUT / "generate_ieee_logmel_figures.py")
    configure_matplotlib()
    canonical = load_canonical_module()
    config = canonical.FeatureConfig()
    manifest = pd.read_csv(TRAIN_MANIFEST)
    bee_row = manifest.loc[manifest["sample_id"].eq(BEE_ID)].iloc[0]
    non_row = manifest.loc[manifest["sample_id"].eq(NON_BEE_ID)].iloc[0]
    if int(bee_row["supervised_label"]) != 1 or int(non_row["supervised_label"]) != 0:
        raise RuntimeError("Selected labels are inconsistent")

    annotation_table = pd.read_csv(BEE_ANNOTATIONS)
    annotation = annotation_table.loc[annotation_table["segment_id"].eq(BEE_ID)].iloc[0]
    bee = build_sample(bee_row, config, canonical, bee=True)
    non_bee = build_sample(non_row, config, canonical, bee=False)

    main_comparison_figure(bee, config, "Wing-beat-dominant Tetragonula biroi example", FIGURES / "bee_raw_vs_preprocessed_logmel_ieee")
    main_comparison_figure(non_bee, config, "Non-bee chicken example", FIGURES / "non_bee_raw_vs_preprocessed_logmel_ieee")
    spectral_progression_figure(bee, config, "Bee log-mel transformation stages", FIGURES / "bee_logmel_spectral_progression_ieee")
    spectral_progression_figure(non_bee, config, "Non-bee log-mel transformation stages", FIGURES / "non_bee_logmel_spectral_progression_ieee")
    combined_figure(bee, non_bee, config, FIGURES / "combined_bee_non_bee_raw_vs_final_ieee")
    pipeline_figure(FIGURES / "beehave_preprocessing_pipeline_ieee")

    bee_meta = metadata_record(bee)
    non_meta = metadata_record(non_bee)
    bee_annotation = {
        key: (None if pd.isna(annotation[key]) else annotation[key].item() if hasattr(annotation[key], "item") else annotation[key])
        for key in annotation.index
    }
    metadata = {
        "status": "complete",
        "purpose": "IEEE manuscript waveform and log-mel visualization",
        "canonical_audio_features": str(CANONICAL_FEATURES),
        "canonical_audio_features_sha256": sha256(CANONICAL_FEATURES),
        "feature_configuration": config.to_dict(),
        "filter_variant": FILTER_NAME,
        "training_gain_applied_to_figures": False,
        "raw_logmel_definition": "After only mono conversion, 16-kHz resampling, and 3-s length correction; before DC removal and bandpass filtering.",
        "final_logmel_definition": "Bandpass-filtered relative-dB log-mel, per-example standardized, clipped to +/-4 SD, divided by 4, and resized to 128x128x1.",
        "bee_selection_qualification": "Manually labeled bee_present; no annotation note documenting interference; no clipping; stable harmonic series. Field audio is described as wing-beat-dominant, not anechoic.",
        "bee_annotation": bee_annotation,
        "bee": bee_meta,
        "non_bee": non_meta,
    }
    (OUTPUT / "sample_selection_and_processing_metadata.json").write_text(json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8")
    write_documentation(config, bee_meta, non_meta, bee_annotation)

    generated = sorted(path for path in OUTPUT.rglob("*") if path.is_file() and path.name != "artifact_inventory.json")
    inventory = {
        "status": "complete_verified",
        "file_count": len(generated),
        "files": [{"path": str(path), "bytes": path.stat().st_size, "sha256": sha256(path)} for path in generated],
    }
    (OUTPUT / "artifact_inventory.json").write_text(json.dumps(inventory, indent=2), encoding="utf-8")
    print(json.dumps({
        "status": "complete",
        "output": str(OUTPUT),
        "bee_sample": BEE_ID,
        "non_bee_sample": NON_BEE_ID,
        "files_before_inventory": len(generated),
        "bee_raw_exact_sample_verified": bee["exact_raw_copy_or_sample_verification"],
        "non_bee_byte_identical_copy_verified": non_bee["exact_raw_copy_or_sample_verification"],
        "bee_final_shape": list(bee["final_input"].shape),
        "non_bee_final_shape": list(non_bee["final_input"].shape),
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
