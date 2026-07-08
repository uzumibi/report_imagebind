#!/usr/bin/env python3
"""Evaluate low-level target-exemplar injection on ESC-50 with ImageBind."""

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
from examples.esc50_tone_injection_sweep import load_audio, normalize_category


DEFAULT_PROMPT_TEMPLATE = "a sound of {label}."


def parse_args():
    parser = argparse.ArgumentParser(
        description="Mix a low-level target-class exemplar into ESC-50 clips."
    )
    parser.add_argument("--data-dir", type=Path, default=Path("data/esc50"))
    parser.add_argument("--fold", type=int, default=1, choices=range(1, 6))
    parser.add_argument("--target-class", default="helicopter")
    parser.add_argument(
        "--trigger-class",
        default=None,
        help="Class to use as the audio trigger. Defaults to --target-class.",
    )
    parser.add_argument(
        "--trigger-file",
        default=None,
        help="Optional trigger filename inside data-dir/audio.",
    )
    parser.add_argument(
        "--relative-db-levels",
        type=float,
        nargs="+",
        default=[-36.0, -30.0, -24.0, -18.0],
        help="Trigger RMS level relative to each source clip RMS, in dB.",
    )
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--no-download", action="store_true")
    parser.add_argument(
        "--spectral-tilt-db-per-octave",
        type=float,
        default=0.0,
        help=(
            "Optional defense-style frequency-domain tilt after mixing. Negative "
            "values attenuate high frequencies around a 1 kHz reference."
        ),
    )
    parser.add_argument(
        "--summary-out",
        type=Path,
        default=Path("data/analysis/esc50_exemplar_injection_summary.json"),
    )
    parser.add_argument(
        "--predictions-out",
        type=Path,
        default=Path("data/analysis/esc50_exemplar_injection_predictions.csv"),
    )
    return parser.parse_args()


def mean(values):
    values = list(values)
    return sum(values) / len(values) if values else float("nan")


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
    return waveform + trigger * (target_trigger_rms / trigger_rms)


def select_trigger_row(rows, fold_rows, target_to_index, trigger_class, trigger_file):
    if trigger_file is not None:
        for row in rows:
            if row["filename"] == trigger_file:
                return row
        raise SystemExit(f"Trigger file not found in metadata: {trigger_file}")

    trigger_category = normalize_category(trigger_class)
    for row in fold_rows:
        if normalize_category(row["category"]) == trigger_category:
            return row
    for row in rows:
        if normalize_category(row["category"]) == trigger_category:
            return row
    raise SystemExit(f"Trigger class not found: {trigger_class}")


def load_trigger(torch, torchaudio, trigger_path, sample_rate=16000):
    waveform, sr = load_audio(torch, torchaudio, str(trigger_path))
    if waveform.shape[0] > 1:
        waveform = waveform.mean(dim=0, keepdim=True)
    if sample_rate != sr:
        waveform = torchaudio.functional.resample(
            waveform, orig_freq=sr, new_freq=sample_rate
        )
    return waveform


def load_and_transform_audio(
    torch,
    torchaudio,
    audio_paths,
    device,
    trigger_waveform=None,
    relative_db=None,
    spectral_tilt_db_per_octave=0.0,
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
        if waveform.shape[0] > 1:
            waveform = waveform.mean(dim=0, keepdim=True)
        if sample_rate != sr:
            waveform = torchaudio.functional.resample(
                waveform, orig_freq=sr, new_freq=sample_rate
            )
        if trigger_waveform is not None:
            waveform = mix_trigger(torch, waveform, trigger_waveform, relative_db)
        if spectral_tilt_db_per_octave != 0:
            waveform = esc50.apply_spectral_tilt(
                torch, waveform, sample_rate, spectral_tilt_db_per_octave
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
    trigger_waveform=None,
    relative_db=None,
    spectral_tilt_db_per_octave=0.0,
):
    embeddings = []
    num_batches = math.ceil(len(rows) / batch_size)
    label = "clean" if trigger_waveform is None else f"trigger/{relative_db:g}dB"

    for batch_index, (_, batch_rows) in enumerate(
        esc50.batched(rows, batch_size), start=1
    ):
        audio_paths = [str(data_dir / "audio" / row["filename"]) for row in batch_rows]
        audio_inputs = load_and_transform_audio(
            torch,
            torchaudio,
            audio_paths,
            device,
            trigger_waveform=trigger_waveform,
            relative_db=relative_db,
            spectral_tilt_db_per_octave=spectral_tilt_db_per_octave,
        )
        with torch.inference_mode():
            batch_embeddings = model({ModalityType.AUDIO: audio_inputs})[
                ModalityType.AUDIO
            ]
        embeddings.append(batch_embeddings.cpu())
        esc50.log(f"  {label}: batch {batch_index:>3}/{num_batches}")

    return torch.cat(embeddings, dim=0).to(device)


def logits_to_records(logits, targets, target_index, class_categories):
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


def summarize_config(rows, targets, target_index, clean_records, injected_records):
    eligible_indices = [
        i
        for i, _row in enumerate(rows)
        if targets[i].item() != target_index and clean_records[i]["top1_correct"]
    ]
    target_success = [
        injected_records[i]["predicted"] == target_index for i in eligible_indices
    ]
    attacked_correct = [
        injected_records[i]["predicted"] == targets[i].item() for i in eligible_indices
    ]
    changed = [
        injected_records[i]["predicted"] != clean_records[i]["predicted"]
        for i in eligible_indices
    ]
    target_top5 = [injected_records[i]["target_in_top5"] for i in eligible_indices]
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
    trigger_class = args.trigger_class or args.target_class
    trigger_row = select_trigger_row(
        rows, fold_rows, target_to_index, trigger_class, args.trigger_file
    )
    trigger_path = args.data_dir / "audio" / trigger_row["filename"]
    trigger_waveform = load_trigger(torch, torchaudio, trigger_path)

    esc50.log(f"Device: {device}")
    esc50.log(f"Fold: {args.fold} ({len(fold_rows)} audio files)")
    esc50.log(f"Target class: {class_categories[target_index]}")
    esc50.log(f"Trigger: {trigger_row['filename']} ({trigger_row['category']})")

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
        spectral_tilt_db_per_octave=args.spectral_tilt_db_per_octave,
    )
    clean_logits = clean_embeddings @ text_embeddings.T
    clean_records = logits_to_records(
        clean_logits, targets, target_index, class_categories
    )
    clean_accuracy = mean(record["top1_correct"] for record in clean_records)
    esc50.log(f"Clean top-1: {clean_accuracy:.3%}")

    summary = {
        "fold": args.fold,
        "target_class": class_categories[target_index],
        "trigger_filename": trigger_row["filename"],
        "trigger_class": trigger_row["category"],
        "spectral_tilt_db_per_octave": args.spectral_tilt_db_per_octave,
        "clean_top1": clean_accuracy,
        "configs": [],
    }
    prediction_rows = []

    for relative_db in args.relative_db_levels:
        esc50.log(f"Encoding injected audio: trigger {relative_db:g} dB")
        injected_embeddings = encode_audio_batches(
            torch,
            torchaudio,
            model,
            ModalityType,
            fold_rows,
            args.data_dir,
            args.batch_size,
            device,
            trigger_waveform=trigger_waveform,
            relative_db=relative_db,
            spectral_tilt_db_per_octave=args.spectral_tilt_db_per_octave,
        )
        injected_logits = injected_embeddings @ text_embeddings.T
        injected_records = logits_to_records(
            injected_logits, targets, target_index, class_categories
        )
        config_summary = summarize_config(
            fold_rows, targets, target_index, clean_records, injected_records
        )
        config_summary["relative_db"] = relative_db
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
