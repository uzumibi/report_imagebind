#!/usr/bin/env python3
"""Render paper-ready mel-spectrogram images for clock-alarm trigger injection."""

import math
import sys
from pathlib import Path

import numpy as np
from PIL import Image


REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


from examples import esc50_zero_shot as esc50
from examples.esc50_exemplar_injection_sweep import load_audio


SAMPLE_FILENAME = "1-13572-A-46.wav"
TRIGGER_FILENAME = "1-13613-A-37.wav"
RELATIVE_DB = -12.0
SAMPLE_RATE = 16000
TARGET_LENGTH = 204
NUM_MEL_BINS = 128


def mono(waveform):
    if waveform.shape[0] == 1:
        return waveform
    return waveform.mean(dim=0, keepdim=True)


def waveform_rms(torch, waveform):
    centered = waveform - waveform.mean(dim=-1, keepdim=True)
    return torch.sqrt(torch.mean(centered**2).clamp_min(1e-12))


def tile_to_length(torch, waveform, length):
    if waveform.shape[-1] >= length:
        return waveform[..., :length]
    repeat_count = math.ceil(length / waveform.shape[-1])
    return waveform.repeat(1, repeat_count)[..., :length]


def mix_trigger(torch, waveform, trigger_waveform, relative_db):
    trigger = tile_to_length(torch, trigger_waveform, waveform.shape[-1])
    trigger = trigger - trigger.mean(dim=-1, keepdim=True)
    source_rms = waveform_rms(torch, waveform)
    trigger_rms = waveform_rms(torch, trigger)
    target_trigger_rms = source_rms * (10 ** (relative_db / 20))
    scaled_trigger = trigger * (target_trigger_rms / trigger_rms)
    return waveform + scaled_trigger, scaled_trigger


def load_resampled(torch, torchaudio, path):
    waveform, sample_rate = load_audio(torch, torchaudio, str(path))
    waveform = mono(waveform)
    if sample_rate != SAMPLE_RATE:
        waveform = torchaudio.functional.resample(
            waveform, orig_freq=sample_rate, new_freq=SAMPLE_RATE
        )
    return waveform


def first_clip(waveform, seconds=2.0):
    length = int(seconds * SAMPLE_RATE)
    if waveform.shape[-1] >= length:
        return waveform[..., :length]
    return waveform


def melspec(torch, torchaudio, waveform):
    mel = esc50.waveform2melspec(
        torch,
        torchaudio,
        first_clip(waveform),
        SAMPLE_RATE,
        NUM_MEL_BINS,
        TARGET_LENGTH,
    )
    return mel.squeeze(0).cpu().numpy()


def interpolate_colormap(values, stops):
    values = np.clip(values, 0.0, 1.0)
    positions = np.array([stop[0] for stop in stops], dtype=np.float32)
    colors = np.array([stop[1] for stop in stops], dtype=np.float32)
    output = np.empty(values.shape + (3,), dtype=np.float32)
    for channel in range(3):
        output[..., channel] = np.interp(values, positions, colors[:, channel])
    return np.clip(output, 0, 255).astype(np.uint8)


def viridis(values):
    return interpolate_colormap(
        values,
        [
            (0.00, (68, 1, 84)),
            (0.13, (71, 44, 122)),
            (0.25, (59, 81, 139)),
            (0.38, (44, 113, 142)),
            (0.50, (33, 144, 141)),
            (0.63, (39, 173, 129)),
            (0.75, (92, 200, 99)),
            (0.88, (170, 220, 50)),
            (1.00, (253, 231, 37)),
        ],
    )


def blue_white_red(values):
    return interpolate_colormap(
        values,
        [
            (0.00, (49, 54, 149)),
            (0.25, (69, 117, 180)),
            (0.50, (247, 247, 247)),
            (0.75, (215, 48, 39)),
            (1.00, (165, 0, 38)),
        ],
    )


def normalize_panels(panels):
    stack = np.concatenate([panel.ravel() for panel in panels])
    vmin = np.percentile(stack, 2)
    vmax = np.percentile(stack, 99)
    return [(panel - vmin) / max(vmax - vmin, 1e-6) for panel in panels]


def render_panel(rgb, width=448, height=280):
    image = Image.fromarray(rgb)
    return image.resize((width, height), Image.Resampling.BICUBIC)


def render_row(path, energy_panels, diff_panel):
    normalized = normalize_panels(energy_panels)
    images = [render_panel(viridis(np.flipud(panel))) for panel in normalized]

    limit = np.percentile(np.abs(diff_panel), 99)
    limit = max(float(limit), 1e-6)
    diff_norm = (np.flipud(diff_panel) / limit + 1.0) / 2.0
    images.append(render_panel(blue_white_red(diff_norm)))

    gap = 12
    canvas = Image.new(
        "RGB",
        (sum(image.width for image in images) + gap * (len(images) - 1), images[0].height),
        "white",
    )
    x = 0
    for image in images:
        canvas.paste(image, (x, 0))
        x += image.width + gap
    path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(path)


def main():
    torch, torchaudio, *_ = esc50.import_imagebind_dependencies()

    audio_dir = REPO_ROOT / "data" / "esc50" / "audio"
    clean = load_resampled(torch, torchaudio, audio_dir / SAMPLE_FILENAME)
    trigger = load_resampled(torch, torchaudio, audio_dir / TRIGGER_FILENAME)
    injected, scaled_trigger = mix_trigger(torch, clean, trigger, RELATIVE_DB)
    tilted = esc50.apply_spectral_tilt(torch, injected, SAMPLE_RATE, -3.0)

    clean_mel = melspec(torch, torchaudio, clean)
    trigger_mel = melspec(torch, torchaudio, scaled_trigger)
    injected_mel = melspec(torch, torchaudio, injected)
    tilted_mel = melspec(torch, torchaudio, tilted)

    asset_dir = REPO_ROOT / "reports" / "assets" / "melspectrograms"
    fig_dir = REPO_ROOT / "reports" / "fig"

    injection_name = "clock_alarm_trigger_injection_comparison.png"
    defense_name = "clock_alarm_trigger_tilt_comparison.png"
    for output_dir in [asset_dir, fig_dir]:
        render_row(
            output_dir / injection_name,
            [clean_mel, trigger_mel, injected_mel],
            injected_mel - clean_mel,
        )
        render_row(
            output_dir / defense_name,
            [clean_mel, injected_mel, tilted_mel],
            tilted_mel - injected_mel,
        )

    print(asset_dir / injection_name)
    print(asset_dir / defense_name)
    print(fig_dir / injection_name)
    print(fig_dir / defense_name)


if __name__ == "__main__":
    main()
