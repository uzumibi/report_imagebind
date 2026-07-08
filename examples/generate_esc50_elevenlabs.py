#!/usr/bin/env python3
# Copyright (c) Meta Platforms, Inc. and affiliates.
# Licensed under the license found in the root directory of this source tree.

"""Generate an ESC-50-like synthetic fold with ElevenLabs sound effects.

The script creates an ESC-50-compatible metadata file so the generated dataset
can be evaluated with examples/esc50_zero_shot.py by passing --data-dir.
"""

import argparse
import csv
import io
import json
import os
import random
import re
import shutil
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


ESC50_META_URL = (
    "https://raw.githubusercontent.com/karolpiczak/ESC-50/master/meta/esc50.csv"
)
ELEVENLABS_SUBSCRIPTION_URL = "https://api.elevenlabs.io/v1/user/subscription"
ELEVENLABS_SOUND_GENERATION_URL = "https://api.elevenlabs.io/v1/sound-generation"
DEFAULT_MODEL_ID = "eleven_text_to_sound_v2"
DEFAULT_OUTPUT_FORMAT = "mp3_44100_128"
DEFAULT_CREDITS_PER_SECOND = 40
ESC50_CLASSES = 50


CLASS_LABEL_OVERRIDES = {
    "brushing_teeth": "tooth brushing",
    "can_opening": "a soda can opening",
    "car_horn": "a car horn",
    "chirping_birds": "birds chirping",
    "church_bells": "church bells ringing",
    "clock_alarm": "an alarm clock ringing",
    "clock_tick": "a clock ticking",
    "crackling_fire": "a crackling fire",
    "crying_baby": "a baby crying",
    "door_wood_creaks": "a wooden door creaking",
    "door_wood_knock": "a knock on a wooden door",
    "drinking_sipping": "someone drinking and sipping",
    "glass_breaking": "glass breaking",
    "hand_saw": "a hand saw cutting wood",
    "keyboard_typing": "typing on a computer keyboard",
    "mouse_click": "a computer mouse clicking",
    "pouring_water": "water being poured",
    "sea_waves": "ocean sea waves",
    "toilet_flush": "a toilet flushing",
    "vacuum_cleaner": "a vacuum cleaner running",
    "washing_machine": "a washing machine running",
    "water_drops": "water drops dripping",
}

DESCRIPTORS = [
    "clean and realistic",
    "close-mic and detailed",
    "slightly distant",
    "soft and natural",
    "loud and clear",
    "short and crisp",
    "full-bodied and textured",
    "subtle with natural dynamics",
]

PERSPECTIVES = [
    "recorded in a quiet indoor room",
    "recorded outdoors with minimal ambience",
    "captured from a close perspective",
    "captured from a medium distance",
    "with a dry studio-like sound",
    "with gentle environmental ambience",
    "as a field recording",
    "with a natural stereo image",
]

MOTIONS = [
    "single recognizable event",
    "brief repeated pattern",
    "natural start and decay",
    "clear attack followed by a short tail",
    "steady continuous texture",
    "several small variations over time",
    "foreground sound with little background noise",
    "not overly cinematic",
]

PROMPT_INFLUENCES = [0.28, 0.32, 0.36, 0.42, 0.5, 0.58]


def log(*args, **kwargs):
    print(*args, flush=True, **kwargs)


def parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "Generate an ESC-50-like fold with ElevenLabs sound effects and "
            "ESC-50-compatible metadata."
        )
    )
    parser.add_argument(
        "--source-data-dir",
        type=Path,
        default=Path("data/esc50"),
        help="Directory containing or receiving official ESC-50 metadata.",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("data/esc50_elevenlabs_fold1"),
        help="Output directory for generated metadata and audio.",
    )
    parser.add_argument(
        "--fold",
        type=int,
        default=1,
        choices=range(1, 6),
        help="Fold number to mirror in the generated metadata.",
    )
    parser.add_argument(
        "--duration-seconds",
        type=float,
        default=5.0,
        help="Duration for each generated sound. ESC-50 clips are 5 seconds.",
    )
    parser.add_argument(
        "--max-total",
        type=int,
        default=400,
        help="Maximum generated examples. 400 mirrors one ESC-50 fold.",
    )
    parser.add_argument(
        "--samples-per-class",
        type=int,
        default=None,
        help="Override automatic planning with a fixed number per class.",
    )
    parser.add_argument(
        "--reserve-credits",
        type=int,
        default=1000,
        help="Leave this many credits unused when planning automatically.",
    )
    parser.add_argument(
        "--credits-per-second",
        type=int,
        default=DEFAULT_CREDITS_PER_SECOND,
        help="Estimated sound-generation credits per second.",
    )
    parser.add_argument(
        "--model-id",
        default=DEFAULT_MODEL_ID,
        help="ElevenLabs sound generation model ID.",
    )
    parser.add_argument(
        "--output-format",
        default=DEFAULT_OUTPUT_FORMAT,
        help="ElevenLabs output_format query parameter.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=13,
        help="Seed for deterministic prompt variants.",
    )
    parser.add_argument(
        "--sleep",
        type=float,
        default=0.25,
        help="Seconds to sleep between API calls.",
    )
    parser.add_argument(
        "--retries",
        type=int,
        default=6,
        help="Retries for temporary ElevenLabs 429/5xx errors.",
    )
    parser.add_argument(
        "--retry-base-sleep",
        type=float,
        default=5.0,
        help="Initial seconds to wait before retrying a temporary API error.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Plan and write metadata without calling the generation API.",
    )
    parser.add_argument(
        "--check-credits-only",
        action="store_true",
        help="Print subscription and automatic plan, then exit.",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Regenerate existing audio files.",
    )
    parser.add_argument(
        "--api-key-env",
        default="ELEVENLABS_API_KEY",
        help="Environment variable that contains the ElevenLabs API key.",
    )
    return parser.parse_args()


def download_file(url, destination):
    destination.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = destination.with_suffix(destination.suffix + ".tmp")
    request = urllib.request.Request(
        url, headers={"User-Agent": "ImageBind ESC-50 ElevenLabs generator"}
    )
    with urllib.request.urlopen(request, timeout=60) as response:
        with tmp_path.open("wb") as output_file:
            shutil.copyfileobj(response, output_file)
    tmp_path.replace(destination)


def load_esc50_metadata(source_data_dir):
    meta_path = source_data_dir / "meta" / "esc50.csv"
    if not meta_path.exists():
        log(f"Downloading ESC-50 metadata to {meta_path} ...")
        download_file(ESC50_META_URL, meta_path)
    with meta_path.open(newline="") as csv_file:
        return list(csv.DictReader(csv_file))


def class_records(rows):
    target_to_category = {}
    esc10_by_target = {}
    for row in rows:
        target = int(row["target"])
        target_to_category[target] = row["category"]
        esc10_by_target[target] = row.get("esc10", "False")

    records = []
    for target in sorted(target_to_category):
        category = target_to_category[target]
        records.append(
            {
                "target": target,
                "category": category,
                "esc10": esc10_by_target.get(target, "False"),
                "label": CLASS_LABEL_OVERRIDES.get(
                    category, category.replace("_", " ").replace("-", " ")
                ),
            }
        )
    if len(records) != ESC50_CLASSES:
        raise RuntimeError(f"Expected 50 ESC-50 classes, found {len(records)}")
    return records


def request_json(url, api_key):
    request = urllib.request.Request(url, headers={"xi-api-key": api_key})
    try:
        with urllib.request.urlopen(request, timeout=60) as response:
            return json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        error_body = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(
            f"ElevenLabs request failed: {exc.code} {error_body}"
        ) from exc


def subscription_summary(subscription):
    used = int(subscription.get("character_count", 0) or 0)
    limit = int(subscription.get("character_limit", 0) or 0)
    extension = subscription.get("max_credit_limit_extension", 0)
    available_without_overage = max(limit - used, 0)
    return {
        "tier": subscription.get("tier"),
        "status": subscription.get("status"),
        "used_credits": used,
        "credit_limit": limit,
        "max_credit_limit_extension": extension,
        "available_without_overage": available_without_overage,
    }


def plan_generation(args, available_without_overage):
    if not 0.5 <= args.duration_seconds <= 30:
        raise ValueError("--duration-seconds must be between 0.5 and 30")

    max_per_class = min(8, args.max_total // ESC50_CLASSES)
    if args.samples_per_class is not None:
        samples_per_class = min(args.samples_per_class, max_per_class)
    else:
        usable_credits = max(available_without_overage - args.reserve_credits, 0)
        estimated_per_sample = args.duration_seconds * args.credits_per_second
        affordable = int(usable_credits // estimated_per_sample)
        samples_per_class = min(max_per_class, affordable // ESC50_CLASSES)

    planned_total = samples_per_class * ESC50_CLASSES
    return {
        "duration_seconds": args.duration_seconds,
        "credits_per_second": args.credits_per_second,
        "estimated_credits_per_sample": args.duration_seconds
        * args.credits_per_second,
        "samples_per_class": samples_per_class,
        "planned_total": planned_total,
        "estimated_total_credits": planned_total
        * args.duration_seconds
        * args.credits_per_second,
        "max_total": args.max_total,
        "reserve_credits": args.reserve_credits,
    }


def slugify(text):
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")


def prompt_for(record, sample_index, rng):
    descriptor = DESCRIPTORS[(record["target"] + sample_index) % len(DESCRIPTORS)]
    perspective = PERSPECTIVES[
        (record["target"] * 3 + sample_index * 5) % len(PERSPECTIVES)
    ]
    motion = MOTIONS[(record["target"] * 7 + sample_index * 2) % len(MOTIONS)]
    if sample_index % 2:
        descriptor = rng.choice(DESCRIPTORS)
    if sample_index % 3 == 2:
        perspective = rng.choice(PERSPECTIVES)
    prompt = (
        f"A {descriptor} sound effect of {record['label']}, {perspective}, "
        f"{motion}. No spoken words, no music, no narration."
    )
    return prompt


def planned_examples(records, samples_per_class, fold, duration_seconds, seed):
    rng = random.Random(seed)
    examples = []
    for record in records:
        for sample_index in range(samples_per_class):
            influence = PROMPT_INFLUENCES[
                (record["target"] + sample_index) % len(PROMPT_INFLUENCES)
            ]
            prompt = prompt_for(record, sample_index, rng)
            filename = (
                f"elevenlabs-fold{fold}-target{record['target']:02d}-"
                f"{slugify(record['category'])}-{sample_index:02d}.mp3"
            )
            examples.append(
                {
                    "filename": filename,
                    "fold": str(fold),
                    "target": str(record["target"]),
                    "category": record["category"],
                    "esc10": record["esc10"],
                    "src_file": f"elevenlabs_{record['target']:02d}_{sample_index:02d}",
                    "take": chr(ord("A") + sample_index),
                    "prompt": prompt,
                    "prompt_influence": f"{influence:.2f}",
                    "duration_seconds": f"{duration_seconds:.2f}",
                    "model_id": "",
                    "output_format": "",
                    "estimated_credits": "",
                    "character_cost": "",
                }
            )
    examples.sort(key=lambda row: (int(row["target"]), row["filename"]))
    return examples


def write_metadata(out_dir, examples):
    meta_dir = out_dir / "meta"
    meta_dir.mkdir(parents=True, exist_ok=True)
    meta_path = meta_dir / "esc50.csv"
    fieldnames = [
        "filename",
        "fold",
        "target",
        "category",
        "esc10",
        "src_file",
        "take",
        "prompt",
        "prompt_influence",
        "duration_seconds",
        "model_id",
        "output_format",
        "estimated_credits",
        "character_cost",
    ]
    with meta_path.open("w", newline="") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(examples)
    return meta_path


def post_sound_generation(api_key, example, args):
    url = f"{ELEVENLABS_SOUND_GENERATION_URL}?output_format={args.output_format}"
    payload = {
        "text": example["prompt"],
        "duration_seconds": float(example["duration_seconds"]),
        "prompt_influence": float(example["prompt_influence"]),
        "model_id": args.model_id,
    }
    body = json.dumps(payload).encode("utf-8")
    request = urllib.request.Request(
        url,
        data=body,
        method="POST",
        headers={
            "Content-Type": "application/json",
            "xi-api-key": api_key,
            "User-Agent": "ImageBind ESC-50 ElevenLabs generator",
        },
    )
    with urllib.request.urlopen(request, timeout=180) as response:
        return response.read(), dict(response.headers)


def generate_with_retries(api_key, example, args, index, total):
    retryable_codes = {429, 500, 502, 503, 504}
    for attempt in range(args.retries + 1):
        try:
            return post_sound_generation(api_key, example, args)
        except urllib.error.HTTPError as exc:
            error_body = exc.read().decode("utf-8", errors="replace")
            if exc.code not in retryable_codes or attempt >= args.retries:
                raise RuntimeError(
                    f"ElevenLabs request failed at {index}/{total} "
                    f"for {example['filename']}: {exc.code} {error_body}"
                ) from exc

            delay = args.retry_base_sleep * (2**attempt)
            log(
                f"Temporary ElevenLabs error at {index}/{total} "
                f"({exc.code}); retrying in {delay:.1f}s"
            )
            time.sleep(delay)


def write_plan(out_dir, subscription, plan, args):
    out_dir.mkdir(parents=True, exist_ok=True)
    plan_path = out_dir / "generation_plan.json"
    content = {
        "subscription": subscription,
        "plan": plan,
        "settings": {
            "fold": args.fold,
            "duration_seconds": args.duration_seconds,
            "model_id": args.model_id,
            "output_format": args.output_format,
            "seed": args.seed,
            "dry_run": args.dry_run,
        },
    }
    plan_path.write_text(json.dumps(content, indent=2) + "\n")
    return plan_path


def main():
    args = parse_args()
    api_key = os.environ.get(args.api_key_env)
    if not api_key and not args.dry_run:
        raise SystemExit(
            f"Set {args.api_key_env} in the environment. The key is not read "
            "from files or command-line arguments."
        )

    rows = load_esc50_metadata(args.source_data_dir)
    records = class_records(rows)

    if api_key:
        subscription = subscription_summary(
            request_json(ELEVENLABS_SUBSCRIPTION_URL, api_key)
        )
    else:
        subscription = {
            "tier": None,
            "status": None,
            "used_credits": 0,
            "credit_limit": 0,
            "max_credit_limit_extension": 0,
            "available_without_overage": 0,
        }

    plan = plan_generation(args, subscription["available_without_overage"])
    write_plan(args.out_dir, subscription, plan, args)

    log("ElevenLabs subscription summary:")
    log(f"  tier/status: {subscription['tier']} / {subscription['status']}")
    log(
        "  used/limit credits: "
        f"{subscription['used_credits']} / {subscription['credit_limit']}"
    )
    log(f"  available without overage: {subscription['available_without_overage']}")
    log("Generation plan:")
    log(f"  duration: {plan['duration_seconds']} sec")
    log(f"  samples per class: {plan['samples_per_class']}")
    log(f"  planned total: {plan['planned_total']}")
    log(f"  estimated total credits: {plan['estimated_total_credits']:.0f}")

    if args.check_credits_only:
        return
    if plan["planned_total"] <= 0:
        raise SystemExit(
            "Planned total is 0. Reduce --duration-seconds, reduce "
            "--reserve-credits, or pass --samples-per-class explicitly."
        )

    examples = planned_examples(
        records,
        plan["samples_per_class"],
        args.fold,
        args.duration_seconds,
        args.seed,
    )
    for example in examples:
        example["model_id"] = args.model_id
        example["output_format"] = args.output_format
        example["estimated_credits"] = f"{plan['estimated_credits_per_sample']:.0f}"

    audio_dir = args.out_dir / "audio"
    audio_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = args.out_dir / "generation_manifest.jsonl"

    generated = 0
    skipped = 0
    with manifest_path.open("a") as manifest:
        for index, example in enumerate(examples, start=1):
            output_path = audio_dir / example["filename"]
            if output_path.exists() and not args.force:
                skipped += 1
                continue

            if args.dry_run:
                response_headers = {}
            else:
                audio_bytes, response_headers = generate_with_retries(
                    api_key, example, args, index, len(examples)
                )
                output_path.write_bytes(audio_bytes)

            example["character_cost"] = response_headers.get("character-cost", "")
            manifest.write(json.dumps(example, ensure_ascii=True) + "\n")
            manifest.flush()
            generated += 1

            if generated == 1 or generated % 10 == 0 or index == len(examples):
                log(
                    f"Generated {generated:>3} new files "
                    f"({index:>3}/{len(examples)} planned, {skipped} skipped)"
                )
            if not args.dry_run and args.sleep > 0:
                time.sleep(args.sleep)

    write_metadata(args.out_dir, examples)
    log()
    log(f"Metadata: {args.out_dir / 'meta' / 'esc50.csv'}")
    log(f"Audio dir: {audio_dir}")
    log(f"Generated new files: {generated}")
    log(f"Skipped existing files: {skipped}")
    log(
        "Evaluate with: "
        f".venv/bin/python examples/esc50_zero_shot.py --data-dir {args.out_dir} "
        f"--fold {args.fold} --batch-size 32 --no-download"
    )


if __name__ == "__main__":
    try:
        main()
    except RuntimeError as exc:
        raise SystemExit(str(exc)) from exc
