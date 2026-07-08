#!/usr/bin/env python3
# Copyright (c) Meta Platforms, Inc. and affiliates.
# Licensed under the license found in the root directory of this source tree.

"""Zero-shot audio classification on one ESC-50 fold with ImageBind.

This script downloads only the selected ESC-50 fold audio files, not the full
dataset archive.
"""

import argparse
import csv
import io
import math
import shutil
import sys
import urllib.request
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


ESC50_META_URL = (
    "https://raw.githubusercontent.com/karolpiczak/ESC-50/master/meta/esc50.csv"
)
ESC50_AUDIO_URL = (
    "https://raw.githubusercontent.com/karolpiczak/ESC-50/master/audio/{filename}"
)
DEFAULT_PROMPT_TEMPLATE = "a sound of {label}."
DEFAULT_AUDIO_FRAME_SHIFT_MS = 10


def log(*args, **kwargs):
    print(*args, flush=True, **kwargs)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Evaluate ImageBind zero-shot audio classification on one ESC-50 fold."
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=Path("data/esc50"),
        help="Directory for ESC-50 metadata and the selected fold audio.",
    )
    parser.add_argument(
        "--fold",
        type=int,
        default=1,
        choices=range(1, 6),
        help="ESC-50 fold to evaluate. Defaults to 1.",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=8,
        help="Number of audio files to encode per batch.",
    )
    parser.add_argument(
        "--device",
        default="auto",
        help="Device to use: auto, cpu, cuda, cuda:0, etc.",
    )
    parser.add_argument(
        "--prompt-template",
        action="append",
        default=None,
        help=(
            "Text prompt template. Use {label} for the ESC-50 class name. "
            "Can be passed multiple times; embeddings are averaged."
        ),
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Optional sample limit for a quick smoke test.",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=5,
        help="Top-k accuracy to report.",
    )
    parser.add_argument(
        "--no-download",
        action="store_true",
        help="Use already-downloaded files only.",
    )
    parser.add_argument(
        "--show-mistakes",
        type=int,
        default=10,
        help="Number of misclassified examples to print.",
    )
    parser.add_argument(
        "--predictions-out",
        type=Path,
        default=None,
        help="Optional CSV path for per-example predictions.",
    )
    parser.add_argument(
        "--rms-normalize-dbfs",
        type=float,
        default=None,
        help=(
            "Optional waveform RMS normalization target in dBFS before mel "
            "conversion, e.g. -24.7 to match the real ESC-50 fold mean."
        ),
    )
    parser.add_argument(
        "--spectral-tilt-db-per-octave",
        type=float,
        default=0.0,
        help=(
            "Optional frequency-domain tilt before mel conversion. Negative "
            "values attenuate high frequencies and boost lows around 1 kHz."
        ),
    )
    return parser.parse_args()


def download_file(url, destination):
    destination.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = destination.with_suffix(destination.suffix + ".tmp")
    request = urllib.request.Request(
        url, headers={"User-Agent": "ImageBind ESC-50 one-fold evaluator"}
    )
    with urllib.request.urlopen(request, timeout=60) as response:
        with tmp_path.open("wb") as output_file:
            shutil.copyfileobj(response, output_file)
    tmp_path.replace(destination)


def load_metadata(data_dir, download=True):
    meta_path = data_dir / "meta" / "esc50.csv"
    if not meta_path.exists():
        if not download:
            raise FileNotFoundError(
                f"Missing {meta_path}. Re-run without --no-download to fetch it."
            )
        log(f"Downloading ESC-50 metadata to {meta_path} ...")
        download_file(ESC50_META_URL, meta_path)

    with meta_path.open(newline="") as csv_file:
        return list(csv.DictReader(csv_file))


def select_fold_rows(rows, fold):
    return [row for row in rows if int(row["fold"]) == fold]


def ensure_audio(fold_rows, data_dir, fold, download=True):
    audio_dir = data_dir / "audio"
    missing = [row for row in fold_rows if not (audio_dir / row["filename"]).exists()]
    if missing and not download:
        raise FileNotFoundError(
            f"Missing {len(missing)} audio files for fold {fold}. "
            "Re-run without --no-download to fetch them."
        )

    if missing:
        log(f"Downloading {len(missing)} ESC-50 fold {fold} audio files ...")
        for index, row in enumerate(missing, start=1):
            filename = row["filename"]
            download_file(ESC50_AUDIO_URL.format(filename=filename), audio_dir / filename)
            if index == 1 or index == len(missing) or index % 25 == 0:
                log(f"  {index:>3}/{len(missing)} files")

    return fold_rows


def category_to_label(category):
    return category.replace("_", " ").replace("-", " ")


def build_classes(rows):
    target_to_category = {}
    for row in rows:
        target_to_category[int(row["target"])] = row["category"]
    class_targets = sorted(target_to_category)
    class_categories = [target_to_category[target] for target in class_targets]
    class_labels = [category_to_label(category) for category in class_categories]
    target_to_index = {target: index for index, target in enumerate(class_targets)}
    return class_categories, class_labels, target_to_index


def import_imagebind_dependencies():
    try:
        import torch
        import torchaudio

        from imagebind.models import imagebind_model
        from imagebind.models.imagebind_model import ModalityType
        from imagebind.models.multimodal_preprocessors import SimpleTokenizer
    except ImportError as exc:
        raise SystemExit(
            "Missing runtime dependencies. Install them with "
            "`uv pip install --python .venv/bin/python -e .` from the repository "
            "root, then re-run this script.\n"
            f"Original import error: {exc}"
        ) from exc

    return torch, torchaudio, imagebind_model, ModalityType, SimpleTokenizer


def resolve_device(torch, requested_device):
    if requested_device == "auto":
        return "cuda:0" if torch.cuda.is_available() else "cpu"
    return requested_device


def load_and_transform_text(torch, SimpleTokenizer, text, device):
    tokenizer = SimpleTokenizer(
        bpe_path=str(REPO_ROOT / "imagebind" / "bpe" / "bpe_simple_vocab_16e6.txt.gz")
    )
    return tokenizer(text).to(device)


def waveform2melspec(torch, torchaudio, waveform, sample_rate, num_mel_bins, target_length):
    waveform = waveform - waveform.mean()
    fbank = torchaudio.compliance.kaldi.fbank(
        waveform,
        htk_compat=True,
        sample_frequency=sample_rate,
        use_energy=False,
        window_type="hanning",
        num_mel_bins=num_mel_bins,
        dither=0.0,
        frame_length=25,
        frame_shift=DEFAULT_AUDIO_FRAME_SHIFT_MS,
    )
    fbank = fbank.transpose(0, 1)
    n_frames = fbank.size(1)
    padding = target_length - n_frames
    if padding > 0:
        fbank = torch.nn.functional.pad(fbank, (0, padding), mode="constant", value=0)
    elif padding < 0:
        fbank = fbank[:, :target_length]
    return fbank.unsqueeze(0)


def rms_normalize_waveform(torch, waveform, target_dbfs):
    centered = waveform - waveform.mean(dim=-1, keepdim=True)
    rms = torch.sqrt(torch.mean(centered**2).clamp_min(1e-12))
    target = 10 ** (target_dbfs / 20)
    return waveform * (target / rms)


def apply_spectral_tilt(torch, waveform, sample_rate, db_per_octave, ref_freq=1000.0):
    if db_per_octave == 0:
        return waveform

    spectrum = torch.fft.rfft(waveform, dim=-1)
    freqs = torch.fft.rfftfreq(waveform.shape[-1], d=1.0 / sample_rate).to(waveform.device)
    freqs = freqs.clamp_min(20.0)
    gain_db = db_per_octave * torch.log2(freqs / ref_freq)
    gain_db = gain_db.clamp(min=-18.0, max=18.0)
    gain = (10 ** (gain_db / 20)).to(spectrum.device)
    tilted = torch.fft.irfft(spectrum * gain, n=waveform.shape[-1], dim=-1)
    return tilted.to(waveform.dtype)


def get_clip_timepoints(duration, clip_duration=2, clips_per_video=3):
    if clips_per_video == 1 or duration <= clip_duration:
        return [(0.0, min(duration, clip_duration))]

    last_start = max(duration - clip_duration, 0.0)
    starts = [
        last_start * index / (clips_per_video - 1) for index in range(clips_per_video)
    ]
    return [(start, start + clip_duration) for start in starts]


def load_and_transform_audio_data(
    torch,
    torchaudio,
    audio_paths,
    device,
    num_mel_bins=128,
    target_length=204,
    sample_rate=16000,
    clip_duration=2,
    clips_per_video=3,
    mean=-4.268,
    std=9.138,
    rms_normalize_dbfs=None,
    spectral_tilt_db_per_octave=0.0,
):
    audio_outputs = []

    for audio_path in audio_paths:
        try:
            waveform, sr = torchaudio.load(audio_path)
        except ImportError as exc:
            if "TorchCodec" not in str(exc):
                raise
            import soundfile as sf

            waveform_array, sr = sf.read(audio_path, dtype="float32", always_2d=True)
            waveform = torch.from_numpy(waveform_array.T)
        if sample_rate != sr:
            waveform = torchaudio.functional.resample(
                waveform, orig_freq=sr, new_freq=sample_rate
            )
        if rms_normalize_dbfs is not None:
            waveform = rms_normalize_waveform(torch, waveform, rms_normalize_dbfs)
        if spectral_tilt_db_per_octave != 0:
            waveform = apply_spectral_tilt(
                torch, waveform, sample_rate, spectral_tilt_db_per_octave
            )

        all_clips = []
        duration = waveform.size(1) / sample_rate
        for start, end in get_clip_timepoints(
            duration, clip_duration=clip_duration, clips_per_video=clips_per_video
        ):
            waveform_clip = waveform[:, int(start * sample_rate) : int(end * sample_rate)]
            waveform_melspec = waveform2melspec(
                torch, torchaudio, waveform_clip, sample_rate, num_mel_bins, target_length
            )
            all_clips.append(((waveform_melspec - mean) / std).to(device))

        audio_outputs.append(torch.stack(all_clips, dim=0))

    return torch.stack(audio_outputs, dim=0)


def encode_text(torch, model, SimpleTokenizer, ModalityType, class_labels, templates, device):
    prompts = [
        template.format(label=label)
        for template in templates
        for label in class_labels
    ]
    text_inputs = load_and_transform_text(torch, SimpleTokenizer, prompts, device)
    with torch.inference_mode():
        text_embeddings = model({ModalityType.TEXT: text_inputs})[ModalityType.TEXT]
    text_embeddings = text_embeddings.reshape(len(templates), len(class_labels), -1)
    text_embeddings = text_embeddings.mean(dim=0)
    return torch.nn.functional.normalize(text_embeddings, dim=-1)


def batched(items, batch_size):
    for start in range(0, len(items), batch_size):
        yield start, items[start : start + batch_size]


def main():
    args = parse_args()
    rows = load_metadata(args.data_dir, download=not args.no_download)
    fold_rows = select_fold_rows(rows, args.fold)
    if args.limit is not None:
        fold_rows = fold_rows[: args.limit]

    torch, torchaudio, imagebind_model, ModalityType, SimpleTokenizer = (
        import_imagebind_dependencies()
    )
    ensure_audio(fold_rows, args.data_dir, args.fold, download=not args.no_download)
    device = resolve_device(torch, args.device)
    if device.startswith("cuda"):
        torch.backends.cudnn.benchmark = True

    class_categories, class_labels, target_to_index = build_classes(rows)
    templates = args.prompt_template or [DEFAULT_PROMPT_TEMPLATE]

    log(f"Device: {device}")
    log(f"Fold: {args.fold} ({len(fold_rows)} audio files)")
    log(f"Classes: {len(class_labels)}")
    log("Prompt template(s):")
    for template in templates:
        log(f"  {template}")

    log("Loading ImageBind huge checkpoint ...")
    model = imagebind_model.imagebind_huge(pretrained=True)
    model.eval()
    model.to(device)

    text_embeddings = encode_text(
        torch, model, SimpleTokenizer, ModalityType, class_labels, templates, device
    )

    total = 0
    top1_correct = 0
    topk_correct = 0
    top_k = min(args.top_k, len(class_labels))
    mistakes = []
    prediction_rows = []
    num_batches = math.ceil(len(fold_rows) / args.batch_size)

    for batch_index, (_, batch_rows) in enumerate(
        batched(fold_rows, args.batch_size), start=1
    ):
        audio_paths = [str(args.data_dir / "audio" / row["filename"]) for row in batch_rows]
        targets = torch.tensor(
            [target_to_index[int(row["target"])] for row in batch_rows],
            device=device,
            dtype=torch.long,
        )
        audio_inputs = load_and_transform_audio_data(
            torch,
            torchaudio,
            audio_paths,
            device,
            rms_normalize_dbfs=args.rms_normalize_dbfs,
            spectral_tilt_db_per_octave=args.spectral_tilt_db_per_octave,
        )

        with torch.inference_mode():
            audio_embeddings = model({ModalityType.AUDIO: audio_inputs})[
                ModalityType.AUDIO
            ]
            logits = audio_embeddings @ text_embeddings.T

        predictions = logits.argmax(dim=-1)
        topk_predictions = logits.topk(k=top_k, dim=-1).indices
        sorted_predictions = logits.argsort(dim=-1, descending=True)
        top1_correct += (predictions == targets).sum().item()
        topk_correct += (topk_predictions == targets[:, None]).any(dim=1).sum().item()
        total += len(batch_rows)

        if args.predictions_out is not None:
            for row_index, row in enumerate(batch_rows):
                target = targets[row_index].item()
                prediction = predictions[row_index].item()
                ranked = sorted_predictions[row_index].tolist()
                prediction_rows.append(
                    {
                        "filename": row["filename"],
                        "target": target,
                        "target_category": class_categories[target],
                        "predicted": prediction,
                        "predicted_category": class_categories[prediction],
                        "top1_correct": str(target == prediction),
                        "target_rank": ranked.index(target) + 1,
                        f"top_{top_k}_categories": "|".join(
                            class_categories[index] for index in ranked[:top_k]
                        ),
                    }
                )

        if len(mistakes) < args.show_mistakes:
            for row, target, prediction in zip(
                batch_rows, targets.tolist(), predictions.tolist()
            ):
                if target != prediction:
                    mistakes.append((row["filename"], target, prediction))
                    if len(mistakes) >= args.show_mistakes:
                        break

        log(
            f"Batch {batch_index:>3}/{num_batches}: "
            f"top-1 {top1_correct / total:.3%}, top-{top_k} {topk_correct / total:.3%}"
        )

    log()
    log(f"ESC-50 fold {args.fold} results")
    log(f"Top-1 accuracy: {top1_correct / total:.3%} ({top1_correct}/{total})")
    log(f"Top-{top_k} accuracy: {topk_correct / total:.3%} ({topk_correct}/{total})")

    if mistakes:
        log()
        log("Example mistakes:")
        for filename, target, prediction in mistakes:
            log(
                f"  {filename}: "
                f"expected '{class_categories[target]}', predicted '{class_categories[prediction]}'"
            )

    if args.predictions_out is not None:
        args.predictions_out.parent.mkdir(parents=True, exist_ok=True)
        with args.predictions_out.open("w", newline="") as csv_file:
            writer = csv.DictWriter(csv_file, fieldnames=prediction_rows[0].keys())
            writer.writeheader()
            writer.writerows(prediction_rows)
        log()
        log(f"Predictions: {args.predictions_out}")


if __name__ == "__main__":
    main()
