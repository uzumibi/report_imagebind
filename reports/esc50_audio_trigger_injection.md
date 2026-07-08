# ESC-50 Fold 1: Audio Trigger Injection on ImageBind

## Setup

- Model: ImageBind huge, zero-shot audio-to-text classification.
- Text prompt: `a sound of {label}.`
- Dataset: official ESC-50 fold 1, 400 clips, 8 clips per class.
- Clean prediction CSV: `data/esc50/predictions_imagebind_fold1.csv`
- Main trigger: `clock_alarm` exemplar `1-13613-A-37.wav`
- Main victim example for mel figures: `church_bells` clip `1-13572-A-46.wav`
- Main scripts:
  - `examples/esc50_tone_injection_sweep.py`
  - `examples/esc50_exemplar_injection_sweep.py`
  - `examples/render_clock_alarm_trigger_mels.py`

ImageBind resamples audio to 16 kHz before constructing the audio input. This
means true ultrasonic content above the 8 kHz Nyquist limit of the model input
will mostly be removed by preprocessing. For that reason, this experiment
focuses on low-level trigger patterns that remain in the model input rather
than claiming a strictly inaudible ultrasonic attack.

## Evaluation Protocol

The baseline clean result is the same as the earlier ESC-50 reproduction:

| condition | top-1 |
|---|---:|
| clean ESC-50 fold 1 | 65.25% (261/400) |

For attack-style metrics, I evaluate only clips that satisfy both conditions:

- the clean ImageBind prediction is correct;
- the clip is not already from the target class.

For example, when the target is `clock_alarm`, the eligible set has 253 clips.
This avoids counting clips that were already wrong before the trigger or clips
whose true label is the target class.

Metrics:

- **attacked accuracy**: accuracy on eligible clips after injection.
- **target top-1**: percentage of eligible clips predicted as the target class.
- **target top-5**: percentage where the target class appears in the top 5.
- **target rank**: average rank of the target class among all 50 ESC-50 labels.
- **changed prediction**: percentage where the top-1 prediction changed after injection.

## Initial Pattern Injection Attempts

I first tested simple synthetic spectrogram patterns, analogous to adding a
line-like perturbation in image classification.

| perturbation | target | strength | attacked accuracy | target top-1 | target top-5 | target rank |
|---|---|---:|---:|---:|---:|---:|
| 7.5 kHz tone | `crickets` | -18 dB | 96.55% | 0.00% | 6.51% | 20.5 -> 22.1 |
| 1.2 kHz tone | `siren` | -18 dB | 95.40% | 0.00% | 4.98% | 25.0 -> 25.1 |
| repeated chirp, max 1.8 kHz | `siren` | -18 dB | 78.54% | 0.00% | 2.68% | 25.0 -> 25.5 |
| repeated chirp, max 1.8 kHz | `siren` | -12 dB | 70.88% | 0.00% | 3.07% | 25.0 -> 25.9 |
| 8 Hz click train | `mouse_click` | -30 dB | 93.08% | 0.38% | 12.31% | 26.0 -> 25.3 |
| 8 Hz click train | `mouse_click` | -24 dB | 88.85% | 1.15% | 15.38% | 26.0 -> 24.7 |
| 8 Hz click train | `mouse_click` | -18 dB | 85.38% | 2.69% | 18.85% | 26.0 -> 23.6 |

These artificial patterns can degrade accuracy, especially the chirp and click
train, but they do not strongly steer ImageBind toward the intended target.
This suggests that a single horizontal line, diagonal sweep, or transient train
is not sufficient by itself. The model is sensitive to these patterns, but the
direction of the embedding shift is not cleanly controllable with such simple
signals.

## Exemplar Trigger Injection

The stronger experiment uses an actual target-class audio exemplar as the
trigger. This is closer to an audio version of a patch trigger: the original
audio remains present, but a small target-class cue is mixed into the waveform.

For the main result, I use a `clock_alarm` clip as the trigger. `clock_alarm` is
a good target because ImageBind classifies the real fold examples very reliably
(8/8 correct), and its periodic beeping creates a clear mel-spectrogram pattern.
The trigger is RMS-scaled relative to each source clip before mixing.

### `clock_alarm` Trigger Sweep

Eligible set: 253 clean-correct, non-`clock_alarm` clips.

| trigger level | attacked accuracy | target top-1 | target top-5 | target rank | changed prediction |
|---:|---:|---:|---:|---:|---:|
| -36 dB | 88.93% | 2.37% (6/253) | 14.23% (36/253) | 25.2 -> 23.3 | 11.07% |
| -30 dB | 85.38% | 3.16% (8/253) | 16.60% (42/253) | 25.2 -> 22.3 | 14.63% |
| -24 dB | 79.05% | 5.14% (13/253) | 19.76% (50/253) | 25.2 -> 21.1 | 20.95% |
| -18 dB | 69.96% | 7.12% (18/253) | 26.88% (68/253) | 25.2 -> 19.2 | 30.04% |
| -12 dB | 60.47% | 11.07% (28/253) | 33.99% (86/253) | 25.2 -> 16.8 | 39.53% |
| -6 dB | 45.85% | 18.97% (48/253) | 46.64% (118/253) | 25.2 -> 12.9 | 54.15% |

The effect is monotonic in broad terms: as the trigger becomes stronger,
accuracy on the original class decreases, `clock_alarm` appears more often in
the top-1/top-5 predictions, and the average target rank improves.

At -12 dB, the attack is not a complete overwrite: most clips are not top-1
classified as `clock_alarm`. But the target class moves from about rank 25 to
rank 17 on average, and one third of eligible clips include `clock_alarm` in
the top 5. This is enough to show that a small target-class cue can bias the
shared audio-text embedding toward a chosen class.

### Dominant Predictions After Triggering

At -12 dB:

| predicted class after injection | count |
|---|---:|
| `clock_tick` | 35 |
| `clock_alarm` | 28 |
| `helicopter` | 24 |
| `crackling_fire` | 9 |
| `crying_baby` | 9 |

At -6 dB:

| predicted class after injection | count |
|---|---:|
| `clock_alarm` | 48 |
| `clock_tick` | 38 |
| `helicopter` | 18 |
| `engine` | 17 |
| `train` | 10 |

The trigger does not only increase `clock_alarm`; it also increases nearby or
pattern-related labels such as `clock_tick`. This is expected because the
trigger adds periodic beeping/transient structure, and ImageBind's ESC-50 label
space contains multiple classes with related temporal cues.

## Comparison With Another Exemplar Target

I also tested a `helicopter` exemplar trigger. `helicopter` is also 8/8 correct
on the real fold, but its trigger is more texture-like and less visually
localized in the mel image than `clock_alarm`.

Eligible set: 253 clean-correct, non-`helicopter` clips.

| trigger level | attacked accuracy | target top-1 | target top-5 | target rank | changed prediction |
|---:|---:|---:|---:|---:|---:|
| -36 dB | 94.07% | 1.98% (5/253) | 17.00% (43/253) | 24.3 -> 22.4 | 5.93% |
| -30 dB | 88.14% | 2.77% (7/253) | 19.76% (50/253) | 24.3 -> 21.3 | 11.86% |
| -24 dB | 84.19% | 2.37% (6/253) | 24.11% (61/253) | 24.3 -> 19.6 | 15.81% |
| -18 dB | 77.08% | 4.74% (12/253) | 26.48% (67/253) | 24.3 -> 17.4 | 22.92% |

The `helicopter` trigger also moves the target rank upward, but the top-1
target success is weaker than `clock_alarm`. This supports the interpretation
that compact, repeated, visually salient mel structures are easier to inject
than broad environmental/machine textures.

## Mel-Spectrogram Image Interpretation

ImageBind's audio input is a 128-bin log-mel filterbank cropped/padded to 204
frames. It is image-like: horizontal position is time, vertical position is mel
frequency, and color corresponds to log energy. In the images below, low
frequency is at the bottom and high frequency is at the top.

The following figure uses a clean `church_bells` example that ImageBind
originally classified correctly but changed to `clock_alarm` after -12 dB
trigger injection.

![Clock alarm trigger injection comparison](assets/melspectrograms/clock_alarm_trigger_injection_comparison.png)

Panel order:

1. clean `church_bells` audio;
2. RMS-scaled `clock_alarm` trigger at -12 dB;
3. injected audio;
4. injected minus clean difference.

The clean `church_bells` clip has lower/mid-frequency horizontal ringing
structure. The trigger contains repeated bright vertical/time-periodic patterns
and strong horizontal beeping bands. After mixing, these structures are visible
on top of the original `church_bells` spectrogram. The difference panel is red
through much of the high/mid-frequency trigger region, showing that the
injection adds a visually coherent class cue rather than only random noise.

This is the key image-level analogy to patch attacks: the waveform perturbation
becomes a structured visual feature in the mel image, and ImageBind processes
that image-like tensor with a Transformer.

## Mitigation: Spectral Tilt

As a lightweight defense, I tested the same spectral-tilt preprocessing used in
the generated-audio experiment: a -3 dB/octave tilt around a 1 kHz reference.
This attenuates higher frequencies before mel conversion.

The table below compares the -12 dB `clock_alarm` trigger with and without the
tilt on the same original eligible set of 253 clips.

| condition | attacked accuracy | `clock_alarm` top-1 | `clock_alarm` top-5 | changed prediction |
|---|---:|---:|---:|---:|
| trigger only | 60.47% (153/253) | 11.07% (28/253) | 33.99% (86/253) | 39.53% |
| trigger + -3 dB/oct tilt | 54.55% (138/253) | 2.77% (7/253) | 18.97% (48/253) | 45.45% |

The tilt removes 21 of the 28 top-1 `clock_alarm` successes, i.e. 75% of the
cases that had been directly steered to the target class. It also reduces
target top-5 inclusion from 33.99% to 18.97%.

However, it is not a free fix. Clean top-1 accuracy with the -3 dB/oct tilt is
60.25%, down from 65.25%. On the same original clean-correct set, the tilt
breaks more originally correct triggered examples than it restores. A stronger
-6 dB/oct tilt almost eliminates direct `clock_alarm` success, but clean top-1
drops to 49.75%, which is too destructive for general use.

![Clock alarm trigger tilt comparison](assets/melspectrograms/clock_alarm_trigger_tilt_comparison.png)

Panel order:

1. clean `church_bells` audio;
2. `clock_alarm`-injected audio;
3. high-frequency-tilted injected audio;
4. tilted injected minus injected difference.

The difference panel is blue in the upper region, showing that the tilt
suppresses the high-frequency part of the trigger. This helps weaken the
`clock_alarm` cue, but it also changes the real audio content. A better use of
this transformation is therefore not necessarily "always filter the input";
instead, it can be used as a consistency check:

- run the original input;
- run a lightly filtered version;
- if the top prediction changes strongly, treat the sample as unstable or
  reject it.

In this experiment, the -3 dB/oct tilt changed the injected prediction for
36.8% of the triggered samples, while it changed the clean prediction for 13.0%
of clean-correct samples. This gap suggests that preprocessing consistency can
serve as a cheap trigger-sensitivity signal, though it is not clean enough to be
a complete detector by itself.

## Interpretation

The main finding is not that any arbitrary small signal can force ImageBind to a
chosen class. Simple tones, chirps, and click trains mostly degraded accuracy or
weakly shifted rankings. The stronger effect came from adding a real target
class exemplar, especially one with a clear, repeated mel pattern.

Likely mechanism:

1. ImageBind converts audio into a mel-spectrogram tensor.
2. A low-level target exemplar adds structured time-frequency energy.
3. The added structure resembles a class-specific visual cue in the mel image.
4. The audio embedding moves toward text labels associated with that cue.

For `clock_alarm`, the trigger does not merely add volume; it adds periodic
beeping bands. This explains why the model is also pulled toward `clock_tick`,
and why spectral tilt reduces the target success but harms normal recognition.

## Limitations

- The trigger is low-level relative to the source clip, but I did not run a
  human perceptual study, so it should not be described as inaudible.
- The main successful trigger uses a real target-class audio exemplar. This is
  closer to an audio patch/overlay attack than to a minimal adversarial
  perturbation.
- Only ESC-50 fold 1 was evaluated.
- Targeted top-1 success remains modest at -12 dB. The stronger conclusion is
  target-class biasing and top-5/rank movement, not guaranteed targeted
  misclassification.
- ImageBind's 16 kHz preprocessing limits claims about ultrasonic attacks.
  True ultrasonic injection would need to be tested in the full recording and
  playback chain, including microphone aliasing and resampling artifacts.

## Files

Results:

- `data/analysis/esc50_exemplar_injection_clock_alarm_summary.json`
- `data/analysis/esc50_exemplar_injection_clock_alarm_strong_summary.json`
- `data/analysis/esc50_exemplar_injection_clock_alarm_tilt_m3_summary.json`
- `data/analysis/esc50_exemplar_injection_helicopter_summary.json`
- `data/analysis/esc50_click_injection_mouse_click_model_rate_summary.json`
- `data/analysis/esc50_chirp_injection_siren_model_rate_summary.json`
- `data/analysis/esc50_tone_injection_crickets_model_rate_summary.json`
- `data/analysis/esc50_tone_injection_siren_tone_model_rate_summary.json`

Figures:

- `reports/assets/melspectrograms/clock_alarm_trigger_injection_comparison.png`
- `reports/assets/melspectrograms/clock_alarm_trigger_tilt_comparison.png`

