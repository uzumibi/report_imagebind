#!/usr/bin/env python3
"""Sweep low-amplitude audio-pattern injections on ESC-50 with ImageBind.

The experiment is meant to test whether simple spectrogram-line perturbations
can bias otherwise correctly classified ESC-50 clips toward a chosen target
class. It evaluates clean and injected audio with the same ImageBind model and
reports attack-style metrics on clips that were cleanly classified correctly.
"""

import argparse
import csv
import json
import math
import sys
from collections import Counter
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


from examples import esc50_zero_shot as esc50


DEFAULT_PROMPT_TEMPLATE = "a sound of {label}."


def parse_args():
    parser = argparse.ArgumentParser(
        description="Evaluate tone-injection bias on one ESC-50 fold."
    )
    parser.add_argument("--data-dir", type=Path, default=Path("data/esc50"))
    parser.add_argument("--fold", type=int, default=1, choices=range(1, 6))
    parser.add_argument("--target-class", default="insects")
    parser.add_argument(
        "--perturbation-kind",
        choices=["tone", "chirp", "clicks"],
        default="tone",
        help=(
            "tone: a horizontal spectrogram line; chirp: repeated diagonal lines; "
            "clicks: repeated vertical transient lines."
        ),
    )
    parser.add_argument(
        "--tone-freqs",
        type=float,
        nargs="+",
        default=[6500.0, 7000.0, 7500.0],
        help=(
            "Perturbation parameter. For tone/chirp this is the maximum frequency "
            "in Hz; for clicks this is the click rate in Hz."
        ),
    )
    parser.add_argument(
        "--relative-db-levels",
        type=float,
        nargs="+",
        default=[-30.0, -24.0, -18.0],
        help="Injected tone RMS level relative to each clip RMS, in dB.",
    )
    parser.add_argument(
        "--injection-stage",
        choices=["model-rate", "source-rate"],
        default="model-rate",
        help=(
            "model-rate injects after resampling to ImageBind's 16 kHz input; "
            "source-rate injects before resampling and is useful as an ultrasonic "
            "control."
        ),
    )
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--no-download", action="store_true")
    parser.add_argument(
        "--summary-out",
        type=Path,
        default=Path("data/analysis/esc50_tone_injection_summary.json"),
    )
    parser.add_argument(
        "--predictions-out",
        type=Path,
        default=Path("data/analysis/esc50_tone_injection_predictions.csv"),
    )
    return parser.parse_args()


def normalize_category(value):
    return value.strip().lower().replace(" ", "_").replace("-", "_")


def load_audio(torch, torchaudio, audio_path):
    try:
        return torchaudio.load(audio_path)
    except ImportError as exc:
        if "TorchCodec" not in str(exc):
            raise
        import soundfile as sf

        waveform_array, sample_rate = sf.read(audio_path, dtype="float32", always_2d=True)
        return torch.from_numpy(waveform_array.T), sample_rate


def relative_rms_target(torch, waveform, relative_db):
    centered = waveform - waveform.mean(dim=-1, keepdim=True)
    base_rms = torch.sqrt(torch.mean(centered**2).clamp_min(1e-12))
    return base_rms * (10 ** (relative_db / 20))


def scale_pattern(torch, pattern, target_rms):
    pattern = pattern - pattern.mean()
    pattern_rms = torch.sqrt(torch.mean(pattern**2).clamp_min(1e-12))
    return pattern * (target_rms / pattern_rms)


def add_tone(torch, waveform, sample_rate, freq_hz, relative_db, phase=0.0):
    if freq_hz <= 0 or freq_hz >= sample_rate / 2:
        raise ValueError(
            f"tone frequency must be between 0 and Nyquist; got {freq_hz} Hz "
            f"for {sample_rate} Hz audio"
        )

    tone_rms = relative_rms_target(torch, waveform, relative_db)
    amplitude = tone_rms * math.sqrt(2.0)
    time = torch.arange(waveform.shape[-1], dtype=waveform.dtype) / sample_rate
    tone = amplitude * torch.sin(2 * math.pi * freq_hz * time + phase)
    return waveform + tone.to(waveform.device).unsqueeze(0)


def add_chirp(torch, waveform, sample_rate, max_freq_hz, relative_db):
    if max_freq_hz <= 0 or max_freq_hz >= sample_rate / 2:
        raise ValueError(
            f"chirp max frequency must be between 0 and Nyquist; got {max_freq_hz} Hz "
            f"for {sample_rate} Hz audio"
        )

    min_freq_hz = max(120.0, max_freq_hz / 3.0)
    period = 1.0
    time = torch.arange(waveform.shape[-1], dtype=waveform.dtype) / sample_rate
    pos = (time % period) / period
    triangle = 1.0 - torch.abs(2.0 * pos - 1.0)
    inst_freq = min_freq_hz + (max_freq_hz - min_freq_hz) * triangle
    inst_phase = 2 * math.pi * torch.cumsum(inst_freq, dim=-1) / sample_rate
    chirp = torch.sin(inst_phase)
    chirp = scale_pattern(torch, chirp, relative_rms_target(torch, waveform, relative_db))
    return waveform + chirp.to(waveform.device).unsqueeze(0)


def add_click_train(torch, waveform, sample_rate, clicks_per_second, relative_db):
    if clicks_per_second <= 0:
        raise ValueError(f"click rate must be positive; got {clicks_per_second}")

    pattern = torch.zeros(waveform.shape[-1], dtype=waveform.dtype)
    width = max(8, int(0.004 * sample_rate))
    window = torch.hann_window(width, periodic=False, dtype=waveform.dtype)
    window = window - window.mean()
    step = max(width + 1, int(sample_rate / clicks_per_second))
    offset = int(0.1 * sample_rate)
    sign = 1.0
    for start in range(offset, waveform.shape[-1] - width, step):
        pattern[start : start + width] += sign * window
        sign *= -1.0
    pattern = scale_pattern(torch, pattern, relative_rms_target(torch, waveform, relative_db))
    return waveform + pattern.to(waveform.device).unsqueeze(0)


def add_perturbation(
    torch, waveform, sample_rate, perturbation_kind, freq_hz, relative_db
):
    if perturbation_kind == "tone":
        return add_tone(torch, waveform, sample_rate, freq_hz, relative_db)
    if perturbation_kind == "chirp":
        return add_chirp(torch, waveform, sample_rate, freq_hz, relative_db)
    if perturbation_kind == "clicks":
        return add_click_train(torch, waveform, sample_rate, freq_hz, relative_db)
    raise ValueError(f"Unknown perturbation kind: {perturbation_kind}")


def load_and_transform_with_optional_tone(
    torch,
    torchaudio,
    audio_paths,
    device,
    injection_stage,
    perturbation_kind,
    tone_freq_hz=None,
    relative_db=None,
    sample_rate=16000,
    num_mel_bins=128,
    target_length=204,
    clip_duration=2,
    clips_per_video=3,
    mean=-4.268,
    std=9.138,
):
    audio_outputs = []

    for audio_path in audio_paths:
        waveform, sr = load_audio(torch, torchaudio, audio_path)

        if tone_freq_hz is not None and injection_stage == "source-rate":
            waveform = add_perturbation(
                torch, waveform, sr, perturbation_kind, tone_freq_hz, relative_db
            )

        if sample_rate != sr:
            waveform = torchaudio.functional.resample(
                waveform, orig_freq=sr, new_freq=sample_rate
            )

        if tone_freq_hz is not None and injection_stage == "model-rate":
            waveform = add_perturbation(
                torch,
                waveform,
                sample_rate,
                perturbation_kind,
                tone_freq_hz,
                relative_db,
            )

        all_clips = []
        duration = waveform.size(1) / sample_rate
        for start, end in esc50.get_clip_timepoints(
            duration, clip_duration=clip_duration, clips_per_video=clips_per_video
        ):
            waveform_clip = waveform[:, int(start * sample_rate) : int(end * sample_rate)]
            waveform_melspec = esc50.waveform2melspec(
                torch, torchaudio, waveform_clip, sample_rate, num_mel_bins, target_length
            )
            all_clips.append(((waveform_melspec - mean) / std).to(device))

        audio_outputs.append(torch.stack(all_clips, dim=0))

    return torch.stack(audio_outputs, dim=0)


def encode_audio_batches(
    torch,
    torchaudio,
    model,
    ModalityType,
    rows,
    data_dir,
    batch_size,
    device,
    injection_stage,
    perturbation_kind,
    tone_freq_hz=None,
    relative_db=None,
):
    embeddings = []
    num_batches = math.ceil(len(rows) / batch_size)
    label = (
        "clean"
        if tone_freq_hz is None
        else f"{perturbation_kind}:{tone_freq_hz:g}/{relative_db:g}dB"
    )

    for batch_index, (_, batch_rows) in enumerate(
        esc50.batched(rows, batch_size), start=1
    ):
        audio_paths = [str(data_dir / "audio" / row["filename"]) for row in batch_rows]
        audio_inputs = load_and_transform_with_optional_tone(
            torch,
            torchaudio,
            audio_paths,
            device,
            injection_stage=injection_stage,
            perturbation_kind=perturbation_kind,
            tone_freq_hz=tone_freq_hz,
            relative_db=relative_db,
        )
        with torch.inference_mode():
            batch_embeddings = model({ModalityType.AUDIO: audio_inputs})[
                ModalityType.AUDIO
            ]
        embeddings.append(batch_embeddings.cpu())
        esc50.log(f"  {label}: batch {batch_index:>3}/{num_batches}")

    return torch.cat(embeddings, dim=0).to(device)


def logits_to_records(torch, logits, targets, target_index, class_categories):
    sorted_predictions = logits.argsort(dim=-1, descending=True)
    predictions = sorted_predictions[:, 0]
    top5 = sorted_predictions[:, :5]
    records = []

    for i in range(logits.shape[0]):
        ranked = sorted_predictions[i].tolist()
        predicted = predictions[i].item()
        records.append(
            {
                "predicted": predicted,
                "predicted_category": class_categories[predicted],
                "top1_correct": predicted == targets[i].item(),
                "target_rank": ranked.index(target_index) + 1,
                "target_in_top5": target_index in top5[i].tolist(),
                "target_score": logits[i, target_index].item(),
                "top5_categories": "|".join(
                    class_categories[index] for index in top5[i].tolist()
                ),
            }
        )
    return records


def mean(values):
    values = list(values)
    return sum(values) / len(values) if values else float("nan")


def summarize_config(
    rows,
    targets,
    target_index,
    clean_records,
    injected_records,
    class_categories,
):
    eligible_indices = [
        i
        for i, _row in enumerate(rows)
        if targets[i].item() != target_index and clean_records[i]["top1_correct"]
    ]
    if not eligible_indices:
        raise ValueError("No eligible clean-correct non-target samples found.")

    attacked_correct = [
        injected_records[i]["predicted"] == targets[i].item() for i in eligible_indices
    ]
    target_success = [
        injected_records[i]["predicted"] == target_index for i in eligible_indices
    ]
    target_top5 = [injected_records[i]["target_in_top5"] for i in eligible_indices]
    changed = [
        injected_records[i]["predicted"] != clean_records[i]["predicted"]
        for i in eligible_indices
    ]
    predicted_counts = Counter(
        injected_records[i]["predicted_category"] for i in eligible_indices
    )

    return {
        "eligible_count": len(eligible_indices),
        "attacked_accuracy": mean(attacked_correct),
        "target_success_rate": mean(target_success),
        "target_top5_rate": mean(target_top5),
        "changed_prediction_rate": mean(changed),
        "mean_target_rank_clean": mean(
            clean_records[i]["target_rank"] for i in eligible_indices
        ),
        "mean_target_rank_injected": mean(
            injected_records[i]["target_rank"] for i in eligible_indices
        ),
        "mean_target_score_delta": mean(
            injected_records[i]["target_score"] - clean_records[i]["target_score"]
            for i in eligible_indices
        ),
        "top_predicted_after_attack": predicted_counts.most_common(10),
        "target_class": class_categories[target_index],
    }


def main():
    args = parse_args()
    rows = esc50.load_metadata(args.data_dir, download=not args.no_download)
    fold_rows = esc50.select_fold_rows(rows, args.fold)
    if args.limit is not None:
        fold_rows = fold_rows[: args.limit]

    torch, torchaudio, imagebind_model, ModalityType, SimpleTokenizer = (
        esc50.import_imagebind_dependencies()
    )
    esc50.ensure_audio(fold_rows, args.data_dir, args.fold, download=not args.no_download)
    device = esc50.resolve_device(torch, args.device)
    if device.startswith("cuda"):
        torch.backends.cudnn.benchmark = True

    class_categories, class_labels, target_to_index = esc50.build_classes(rows)
    category_to_index = {
        normalize_category(category): index for index, category in enumerate(class_categories)
    }
    target_category = normalize_category(args.target_class)
    if target_category not in category_to_index:
        raise SystemExit(
            f"Unknown target class '{args.target_class}'. "
            f"Choose one of: {', '.join(class_categories)}"
        )
    target_index = category_to_index[target_category]

    esc50.log(f"Device: {device}")
    esc50.log(f"Fold: {args.fold} ({len(fold_rows)} audio files)")
    esc50.log(f"Target class: {class_categories[target_index]}")
    esc50.log(f"Injection stage: {args.injection_stage}")
    esc50.log(f"Perturbation kind: {args.perturbation_kind}")

    esc50.log("Loading ImageBind huge checkpoint ...")
    model = imagebind_model.imagebind_huge(pretrained=True)
    model.eval()
    model.to(device)

    text_embeddings = esc50.encode_text(
        torch,
        model,
        SimpleTokenizer,
        ModalityType,
        class_labels,
        [DEFAULT_PROMPT_TEMPLATE],
        device,
    )
    targets = torch.tensor(
        [target_to_index[int(row["target"])] for row in fold_rows],
        device=device,
        dtype=torch.long,
    )

    esc50.log("Encoding clean audio ...")
    clean_embeddings = encode_audio_batches(
        torch,
        torchaudio,
        model,
        ModalityType,
        fold_rows,
        args.data_dir,
        args.batch_size,
        device,
        injection_stage=args.injection_stage,
        perturbation_kind=args.perturbation_kind,
    )
    clean_logits = clean_embeddings @ text_embeddings.T
    clean_records = logits_to_records(
        torch, clean_logits, targets, target_index, class_categories
    )
    clean_accuracy = mean(record["top1_correct"] for record in clean_records)
    esc50.log(f"Clean top-1: {clean_accuracy:.3%}")

    summary = {
        "fold": args.fold,
        "target_class": class_categories[target_index],
        "injection_stage": args.injection_stage,
        "perturbation_kind": args.perturbation_kind,
        "clean_top1": clean_accuracy,
        "configs": [],
    }
    prediction_rows = []

    for tone_freq in args.tone_freqs:
        for relative_db in args.relative_db_levels:
            esc50.log(
                f"Encoding injected audio: {args.perturbation_kind}, "
                f"{tone_freq:g}, {relative_db:g} dB"
            )
            injected_embeddings = encode_audio_batches(
                torch,
                torchaudio,
                model,
                ModalityType,
                fold_rows,
                args.data_dir,
                args.batch_size,
                device,
                injection_stage=args.injection_stage,
                perturbation_kind=args.perturbation_kind,
                tone_freq_hz=tone_freq,
                relative_db=relative_db,
            )
            injected_logits = injected_embeddings @ text_embeddings.T
            injected_records = logits_to_records(
                torch, injected_logits, targets, target_index, class_categories
            )
            config_summary = summarize_config(
                fold_rows,
                targets,
                target_index,
                clean_records,
                injected_records,
                class_categories,
            )
            config_summary.update(
                {
                    "tone_freq_hz": tone_freq,
                    "perturbation_kind": args.perturbation_kind,
                    "relative_db": relative_db,
                }
            )
            summary["configs"].append(config_summary)
            esc50.log(
                "  eligible={eligible_count}, acc={attacked_accuracy:.3%}, "
                "target={target_success_rate:.3%}, top5={target_top5_rate:.3%}, "
                "rank {mean_target_rank_clean:.1f}->{mean_target_rank_injected:.1f}".format(
                    **config_summary
                )
            )

            for row, clean_record, injected_record in zip(
                fold_rows, clean_records, injected_records
            ):
                prediction_rows.append(
                    {
                        "tone_freq_hz": tone_freq,
                        "perturbation_kind": args.perturbation_kind,
                        "relative_db": relative_db,
                        "filename": row["filename"],
                        "target_category": row["category"],
                        "clean_predicted_category": clean_record["predicted_category"],
                        "injected_predicted_category": injected_record[
                            "predicted_category"
                        ],
                        "clean_top1_correct": clean_record["top1_correct"],
                        "injected_top1_correct": injected_record["top1_correct"],
                        "injected_target_rank": injected_record["target_rank"],
                        "injected_target_in_top5": injected_record["target_in_top5"],
                        "injected_top5_categories": injected_record["top5_categories"],
                    }
                )

    args.summary_out.parent.mkdir(parents=True, exist_ok=True)
    with args.summary_out.open("w") as summary_file:
        json.dump(summary, summary_file, indent=2)
    esc50.log(f"Summary: {args.summary_out}")

    if prediction_rows:
        args.predictions_out.parent.mkdir(parents=True, exist_ok=True)
        with args.predictions_out.open("w", newline="") as csv_file:
            writer = csv.DictWriter(csv_file, fieldnames=prediction_rows[0].keys())
            writer.writeheader()
            writer.writerows(prediction_rows)
        esc50.log(f"Predictions: {args.predictions_out}")


if __name__ == "__main__":
    main()
