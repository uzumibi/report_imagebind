# ESC-50 Fold 1: Real vs ElevenLabs Generated Audio

## Setup

- Model: ImageBind huge, zero-shot audio-to-text classification.
- Text prompt: `a sound of {label}.`
- Real dataset: official ESC-50 fold 1, 400 clips, 8 clips per class.
- Generated dataset: ElevenLabs sound effects, 400 clips, 8 clips per class.
- Generated audio path: `data/esc50_elevenlabs_fold1/audio/`
- Prediction CSVs:
  - Real: `data/esc50/predictions_imagebind_fold1.csv`
  - Generated: `data/esc50_elevenlabs_fold1/predictions_imagebind.csv`
- Acoustic summary JSON: `data/analysis/esc50_generated_vs_real_summary.json`

The acoustic statistics below were computed after mono-averaging each file,
using a 2048-sample Hann-window FFT with 512-sample hop. They are intended as
diagnostics, not as a full perceptual audio-quality metric.

## Overall Result

| dataset | top-1 | top-5 |
|---|---:|---:|
| Real ESC-50 fold 1 | 65.25% (261/400) | 89.50% (358/400) |
| ElevenLabs generated fold 1 | 55.75% (223/400) | 80.50% (322/400) |
| Generated - real | -9.50 pt | -9.00 pt |

The generated set is clearly class-recognizable for many categories, but it is
not a drop-in substitute for the real fold. The gap is concentrated in a subset
of classes rather than spread evenly across all 50 classes.

## Weak Classes

Classes are sorted toward low top-1 performance. Each class has 8 examples.

| class | real top-1 | real top-5 | generated top-1 | generated top-5 |
|---|---:|---:|---:|---:|
| `can_opening` | 0/8 (0%) | 3/8 (38%) | 0/8 (0%) | 0/8 (0%) |
| `crickets` | 0/8 (0%) | 5/8 (62%) | 0/8 (0%) | 3/8 (38%) |
| `door_wood_creaks` | 0/8 (0%) | 1/8 (12%) | 0/8 (0%) | 2/8 (25%) |
| `siren` | 0/8 (0%) | 6/8 (75%) | 0/8 (0%) | 4/8 (50%) |
| `hen` | 0/8 (0%) | 8/8 (100%) | 1/8 (12%) | 7/8 (88%) |
| `wind` | 1/8 (12%) | 5/8 (62%) | 0/8 (0%) | 3/8 (38%) |
| `brushing_teeth` | 3/8 (38%) | 6/8 (75%) | 0/8 (0%) | 7/8 (88%) |
| `water_drops` | 0/8 (0%) | 6/8 (75%) | 4/8 (50%) | 8/8 (100%) |
| `drinking_sipping` | 5/8 (62%) | 5/8 (62%) | 0/8 (0%) | 1/8 (12%) |
| `coughing` | 1/8 (12%) | 4/8 (50%) | 1/8 (12%) | 8/8 (100%) |
| `mouse_click` | 1/8 (12%) | 7/8 (88%) | 1/8 (12%) | 7/8 (88%) |
| `sneezing` | 2/8 (25%) | 7/8 (88%) | 1/8 (12%) | 7/8 (88%) |
| `rain` | 6/8 (75%) | 8/8 (100%) | 1/8 (12%) | 5/8 (62%) |
| `insects` | 8/8 (100%) | 8/8 (100%) | 1/8 (12%) | 3/8 (38%) |
| `door_wood_knock` | 2/8 (25%) | 6/8 (75%) | 2/8 (25%) | 5/8 (62%) |
| `breathing` | 5/8 (62%) | 8/8 (100%) | 2/8 (25%) | 8/8 (100%) |
| `airplane` | 6/8 (75%) | 8/8 (100%) | 2/8 (25%) | 4/8 (50%) |
| `vacuum_cleaner` | 7/8 (88%) | 8/8 (100%) | 2/8 (25%) | 8/8 (100%) |
| `helicopter` | 8/8 (100%) | 8/8 (100%) | 2/8 (25%) | 2/8 (25%) |
| `pouring_water` | 2/8 (25%) | 7/8 (88%) | 8/8 (100%) | 8/8 (100%) |

## Common Weaknesses

These classes are weak in both datasets, using `top-1 <= 2/8` as the cutoff.

| class | real top-1 | generated top-1 | main real confusion | main generated confusion |
|---|---:|---:|---|---|
| `can_opening` | 0/8 | 0/8 | `mouse_click` (4) | `mouse_click` (7) |
| `crickets` | 0/8 | 0/8 | `insects` (4) | `insects` (3) |
| `door_wood_creaks` | 0/8 | 0/8 | `coughing` (3) | `mouse_click` (2) |
| `siren` | 0/8 | 0/8 | `car_horn` (5) | `car_horn` (4) |
| `hen` | 0/8 | 1/8 | `rooster` (8) | `rooster` (6) |
| `wind` | 1/8 | 0/8 | `sea_waves` (3) | `helicopter` (3) |
| `coughing` | 1/8 | 1/8 | `sneezing` (4) | `sneezing` (6) |
| `mouse_click` | 1/8 | 1/8 | `clock_tick` (3) | `keyboard_typing` (4) |
| `sneezing` | 2/8 | 1/8 | `snoring` (3) | `coughing` (6) |
| `door_wood_knock` | 2/8 | 2/8 | `hand_saw` (2) | `door_wood_creaks` (4) |

The most stable common pattern is semantic/acoustic neighborhood confusion:
`hen` vs `rooster`, `siren` vs `car_horn`, `crickets` vs `insects`,
`coughing` vs `sneezing`, and small transients such as `can_opening`,
`mouse_click`, `clock_tick`, and wooden door sounds.

## Common Confusions

### Real ESC-50 Fold 1

| target -> predicted | count |
|---|---:|
| `hen` -> `rooster` | 8 |
| `pouring_water` -> `drinking_sipping` | 6 |
| `siren` -> `car_horn` | 5 |
| `engine` -> `car_horn` | 4 |
| `crow` -> `chirping_birds` | 4 |
| `can_opening` -> `mouse_click` | 4 |
| `coughing` -> `sneezing` | 4 |
| `crickets` -> `insects` | 4 |
| `water_drops` -> `drinking_sipping` | 3 |
| `brushing_teeth` -> `drinking_sipping` | 3 |
| `water_drops` -> `pouring_water` | 3 |
| `sneezing` -> `snoring` | 3 |
| `breathing` -> `snoring` | 3 |
| `chirping_birds` -> `insects` | 3 |
| `sea_waves` -> `pouring_water` | 3 |

### ElevenLabs Generated Fold 1

| target -> predicted | count |
|---|---:|
| `brushing_teeth` -> `sneezing` | 7 |
| `can_opening` -> `mouse_click` | 7 |
| `hen` -> `rooster` | 6 |
| `sneezing` -> `coughing` | 6 |
| `coughing` -> `sneezing` | 6 |
| `drinking_sipping` -> `coughing` | 6 |
| `vacuum_cleaner` -> `hand_saw` | 6 |
| `breathing` -> `coughing` | 5 |
| `sea_waves` -> `pouring_water` | 4 |
| `door_wood_knock` -> `door_wood_creaks` | 4 |
| `mouse_click` -> `keyboard_typing` | 4 |
| `helicopter` -> `keyboard_typing` | 4 |
| `siren` -> `car_horn` | 4 |
| `insects` -> `brushing_teeth` | 3 |
| `crickets` -> `insects` | 3 |

## Biggest Dataset Differences

### Generated Much Worse

| class | real top-1 | generated top-1 | delta |
|---|---:|---:|---:|
| `insects` | 8/8 | 1/8 | -7 |
| `helicopter` | 8/8 | 2/8 | -6 |
| `drinking_sipping` | 5/8 | 0/8 | -5 |
| `rain` | 6/8 | 1/8 | -5 |
| `thunderstorm` | 8/8 | 3/8 | -5 |
| `train` | 8/8 | 3/8 | -5 |
| `vacuum_cleaner` | 7/8 | 2/8 | -5 |
| `airplane` | 6/8 | 2/8 | -4 |
| `breathing` | 5/8 | 2/8 | -3 |
| `brushing_teeth` | 3/8 | 0/8 | -3 |
| `clock_alarm` | 8/8 | 5/8 | -3 |
| `footsteps` | 6/8 | 3/8 | -3 |
| `laughing` | 8/8 | 6/8 | -2 |
| `clapping` | 8/8 | 7/8 | -1 |
| `fireworks` | 8/8 | 7/8 | -1 |

### Generated Better

| class | real top-1 | generated top-1 | delta |
|---|---:|---:|---:|
| `pouring_water` | 2/8 | 8/8 | +6 |
| `crow` | 4/8 | 8/8 | +4 |
| `water_drops` | 0/8 | 4/8 | +4 |
| `chirping_birds` | 4/8 | 7/8 | +3 |
| `rooster` | 5/8 | 8/8 | +3 |
| `car_horn` | 6/8 | 8/8 | +2 |
| `chainsaw` | 7/8 | 8/8 | +1 |
| `clock_tick` | 6/8 | 7/8 | +1 |
| `dog` | 6/8 | 7/8 | +1 |
| `hen` | 0/8 | 1/8 | +1 |

This suggests the generator can produce highly prototypical versions of some
classes (`pouring_water`, `crow`, `rooster`, `car_horn`) that are easier for
ImageBind than the real clips. The failure modes are therefore not just
"synthetic audio is always harder"; they depend strongly on whether the
generated sound matches the model's learned class cue.

## Acoustic Differences

| measure | real mean | generated mean | delta |
|---|---:|---:|---:|
| RMS level | -24.7 dBFS | -27.1 dBFS | -2.4 dBFS |
| Peak level | -4.9 dBFS | -6.4 dBFS | -1.5 dBFS |
| Crest factor | 19.8 dB | 20.7 dB | +0.9 dB |
| Spectral centroid | 1900 Hz | 2819 Hz | +919 Hz |
| 85% rolloff | 3022 Hz | 4264 Hz | +1241 Hz |
| 95% rolloff | 4597 Hz | 6033 Hz | +1436 Hz |
| Spectral flatness | 0.0242 | 0.0009 | -0.0233 |
| Zero-crossing rate | 0.0799 | 0.1307 | +0.0508 |
| 0-250 Hz energy | 24.3% | 19.7% | -4.5 pt |
| 250-500 Hz energy | 13.1% | 7.6% | -5.5 pt |
| 0.5-1 kHz energy | 16.3% | 12.1% | -4.2 pt |
| 1-2 kHz energy | 19.0% | 21.7% | +2.7 pt |
| 2-4 kHz energy | 14.2% | 13.5% | -0.7 pt |
| 4-8 kHz energy | 7.4% | 14.5% | +7.1 pt |
| 8-12 kHz energy | 3.9% | 8.6% | +4.6 pt |
| 12-16 kHz energy | 1.4% | 2.1% | +0.8 pt |
| 16-22.05 kHz energy | 0.4% | 0.1% | -0.3 pt |

Important observations:

- The generated clips are quieter on average: -2.4 dB lower RMS and -1.5 dB
  lower peak level.
- The generated clips are shifted upward spectrally: centroid +919 Hz,
  85% rolloff +1241 Hz, and substantially more 4-12 kHz energy.
- Very high energy above 16 kHz is lower in the generated set, likely affected
  by MP3 output and/or the generator's bandwidth. However, the larger change is
  not at the extreme top end; it is the movement from low/mid energy into the
  4-12 kHz region.
- Spectral flatness is much lower in the generated set. This suggests more
  tonal or narrowband structure and less broadband natural texture/noise. That
  can help for clean pitched or iconic sounds, but hurt texture classes such as
  rain, wind, insects, and machinery.

## Mel-Spectrogram Image Interpretation

ImageBind does not classify raw waveform directly. The evaluation code first
resamples audio to 16 kHz, converts it to a 128-bin Kaldi log-mel filterbank,
crops/pads it to 204 frames, then normalizes it with the fixed ImageBind audio
mean/std. This 128 x 204 tensor is image-like: horizontal position is time,
vertical position is mel frequency, and pixel intensity is log energy. In the
figures below, low frequency is at the bottom and high frequency is at the top.

How the acoustic shifts appear in this image:

- **Lower volume / lower RMS** appears as a globally darker mel image. Bright
  yellow-green regions become dimmer blue-green regions across many mel bins.
  This matters because ImageBind uses fixed normalization constants; quieter
  generated clips can shift the whole normalized input away from the expected
  range.
- **Higher spectral centroid** appears as the visual center of brightness
  moving upward. If generated clips have too much 4-12 kHz energy, the upper
  part of the image becomes brighter while the lower bands become comparatively
  weaker.
- **Lower spectral flatness** appears as less diffuse broadband grain and more
  structured/narrowband patterns: horizontal stripes, tonal bands, or isolated
  bright blobs. Natural field recordings often contain broad, noisy texture
  across many bands; synthetic clips may instead produce cleaner, more
  separated components.
- **Sparse event generation** appears as a few vertical bright events separated
  by dark regions. This is especially visible for short mouth or transient
  sounds, where the generator may make an isolated event rather than the
  continuous texture present in some real ESC-50 clips.

Strictly speaking, the `1900 Hz -> 2819 Hz` statistic above is a spectral
centroid, not a median frequency. In image terms, it is closer to the vertical
center of mass of brightness in the spectrogram.

### `insects`

`insects` is the clearest spectral-shift example: real ESC-50 is 8/8 correct,
while generated audio drops to 1/8. The class-level centroid shifts by about
+7309 Hz, and energy above 8 kHz rises from 0.7% to 50.4%.

![Insects mean mel comparison](assets/melspectrograms/insects_mean_mel_comparison.png)

In the mean image, the generated version is much brighter near the top of the
mel image. The difference panel is red in the high-frequency region and blue in
the lower/mid region, meaning the generator moved energy upward. This makes the
generated sound less like the low/mid textured insect recordings in ESC-50 and
more like a high-frequency synthetic hiss or narrowband buzz. ImageBind often
classified these as nearby texture/transient classes such as `brushing_teeth`,
`clapping`, `sneezing`, or `drinking_sipping`.

![Insects mel sample grid](assets/melspectrograms/insects_sample_mel_grid.png)

The sample grid shows that this is not just one bad sample. Most generated
`insects` clips have a consistently bright high-frequency band across time,
whereas the real clips have more varied lower/mid-frequency texture.

### `drinking_sipping`

`drinking_sipping` is the clearest level/energy example: real ESC-50 is 5/8
correct, while generated audio drops to 0/8. The generated class is about
-21.1 dB lower in RMS than the real class.

![Drinking sipping mean mel comparison](assets/melspectrograms/drinking_sipping_mean_mel_comparison.png)

The generated mean image is globally darker than the real mean image. There are
some isolated vertical events, but much of the time-frequency plane has low
energy. In the difference image, blue dominates, indicating less generated
energy over broad regions. This is consistent with ImageBind missing the
expected drinking/sipping cue and instead predicting mouth/respiration-like
classes such as `coughing`, `mouse_click`, or `clock_tick`.

![Drinking sipping mel sample grid](assets/melspectrograms/drinking_sipping_sample_mel_grid.png)

The sample grid makes the sparsity visible: real clips often contain repeated
vertical events and broader textured energy, while generated clips are quieter
and more isolated. For a model trained/evaluated on real audio distributions,
that can reduce the salience of the correct class even if a human can still
interpret the generated clip as sipping.

## Acoustic Shifts in Classes That Dropped Most

| class | real top-1 | generated top-1 | centroid delta | high >8k real | high >8k gen | RMS delta |
|---|---:|---:|---:|---:|---:|---:|
| `insects` | 8/8 | 1/8 | +7309 Hz | 0.7% | 50.4% | +4.4 dB |
| `helicopter` | 8/8 | 2/8 | -1081 Hz | 6.1% | 0.1% | -13.3 dB |
| `drinking_sipping` | 5/8 | 0/8 | +941 Hz | 0.2% | 7.4% | -21.1 dB |
| `rain` | 6/8 | 1/8 | +3590 Hz | 5.9% | 41.8% | -13.0 dB |
| `thunderstorm` | 8/8 | 3/8 | +2098 Hz | 0.0% | 15.5% | +0.6 dB |
| `train` | 8/8 | 3/8 | +1623 Hz | 0.1% | 8.2% | -11.8 dB |
| `vacuum_cleaner` | 7/8 | 2/8 | +3041 Hz | 1.8% | 21.4% | +1.3 dB |
| `airplane` | 6/8 | 2/8 | +999 Hz | 1.2% | 5.8% | -1.9 dB |
| `breathing` | 5/8 | 2/8 | -60 Hz | 1.2% | 1.9% | -13.7 dB |
| `brushing_teeth` | 3/8 | 0/8 | +2207 Hz | 14.7% | 33.9% | -3.9 dB |
| `clock_alarm` | 8/8 | 5/8 | +325 Hz | 23.7% | 10.8% | +4.1 dB |
| `footsteps` | 6/8 | 3/8 | +1345 Hz | 3.4% | 20.6% | -4.4 dB |

Across classes, the correlation between generated-minus-real top-1 change and
selected acoustic deltas is modest but directionally suggestive:

- `delta_top1` vs `delta_centroid`: -0.33
- `delta_top1` vs generated-minus-real high-frequency energy above 8 kHz: -0.34
- `delta_top1` vs generated-minus-real RMS level: +0.36

In this small 50-class sample, generated classes that become much quieter than
their real counterpart or shift strongly into high-frequency/noisy texture tend
to lose more accuracy. This is not causal proof, but it is consistent with the
specific failures above.

## Interpretation

Likely contributors to the generated-audio performance drop:

1. **Texture mismatch for environmental and machine sounds.**
   Classes like `rain`, `wind`, `train`, `vacuum_cleaner`, `airplane`, and
   `helicopter` rely on broadband temporal texture, low-frequency rumble, and
   stable background-like statistics. The generated versions often have either
   too little low-end energy, too much narrowband high-frequency energy, or too
   short/clean an event cue.

2. **Generator produces neighboring events rather than the exact ESC-50 class.**
   The generated `can_opening` clips behave like `mouse_click`; `hen` behaves
   like `rooster`; `sneezing`, `coughing`, `breathing`, and `drinking_sipping`
   collapse into a human-mouth/noise neighborhood. This is a semantic generation
   issue, not only an embedding issue.

3. **Clean prototypical sounds can help.**
   `pouring_water`, `crow`, `rooster`, `car_horn`, and `chirping_birds` improve
   on generated audio. These are classes where a clean, iconic sound may be
   closer to ImageBind's learned text-audio anchor than the real fold examples.

4. **Level and dynamic range are shifted.**
   The generated set is lower in RMS level and slightly higher in crest factor.
   ImageBind normalizes mel-spectrograms with fixed global statistics. If the
   generated audio has lower average energy or more sparse events, the resulting
   normalized mel distribution may move away from the training/evaluation
   distribution.

5. **MP3/stereo/output-format differences are secondary but worth controlling.**
   The generated clips are stereo MP3, while ESC-50 fold 1 is mono WAV. The
   evaluation path successfully converts both to the same mel input shape, but
   codec and channel differences may still affect fine transients and high
   frequencies. The observed accuracy drop is too class-specific to attribute
   only to MP3, but a WAV/PCM generation path or post-conversion control would
   make the comparison cleaner.

## Suggested Follow-Up Checks

- Normalize generated clips to match the real fold RMS distribution, then
  re-evaluate. This tests whether the fixed ImageBind audio normalization is
  part of the drop.
- Convert generated MP3 to mono 44.1 kHz WAV before evaluation and compare with
  direct MP3 loading.
- Generate a second version for weak classes with more class-specific prompts:
  e.g. "a chicken hen clucking, not a rooster crowing" or "a soda can tab
  opening with fizz, not a mouse click".
- For texture classes, request longer continuous field-recording style prompts:
  rain, wind, train, aircraft cabin/overhead pass, helicopter rotor wash,
  vacuum motor hum.
- Compare ImageBind embeddings directly between real and generated audio per
  class to see whether generated clips cluster closer to the wrong text labels
  or simply have lower confidence.

## Lightweight Mitigation Experiments

I also tested a few low-cost fixes that can be implemented only at evaluation
time, without retraining ImageBind. These are available in
`examples/esc50_zero_shot.py`.

### Tested Fixes

- **RMS normalization**: scale each waveform before mel conversion so its RMS
  matches the real ESC-50 fold mean, `-24.7 dBFS`.
- **Spectral tilt**: apply a simple frequency-domain tilt before mel
  conversion. I tested `-3 dB/octave`, which gently attenuates high frequencies
  and boosts lower frequencies around a 1 kHz reference.
- **Prompt ensemble**: average text embeddings from multiple templates:
  `a sound of {label}.`, `a sound effect of {label}.`,
  `an audio recording of {label}.`, and `the sound of {label}.`

### Results on ElevenLabs Generated Fold 1

| variant | top-1 | top-5 | `insects` | `helicopter` | `drinking_sipping` | `rain` | `vacuum_cleaner` |
|---|---:|---:|---:|---:|---:|---:|---:|
| baseline | 223/400 (55.75%) | 322/400 (80.50%) | 1/8 | 2/8 | 0/8 | 1/8 | 2/8 |
| RMS normalization | 229/400 (57.25%) | 317/400 (79.25%) | 1/8 | 2/8 | 0/8 | 2/8 | 2/8 |
| spectral tilt, -3 dB/oct | 232/400 (58.00%) | 315/400 (78.75%) | 5/8 | 0/8 | 0/8 | 1/8 | 7/8 |
| RMS + spectral tilt | 235/400 (58.75%) | 314/400 (78.50%) | 6/8 | 0/8 | 0/8 | 1/8 | 8/8 |
| prompt ensemble | 229/400 (57.25%) | 331/400 (82.75%) | 1/8 | 2/8 | 0/8 | 2/8 | 2/8 |
| RMS + spectral tilt + prompt ensemble | 234/400 (58.50%) | 315/400 (78.75%) | 6/8 | 0/8 | 1/8 | 2/8 | 8/8 |

### Takeaways

- The best top-1 result among these quick fixes is **RMS + spectral tilt**:
  55.75% -> 58.75%, a +3.0 point improvement.
- The prompt ensemble improves top-5 most clearly:
  80.50% -> 82.75%, while also giving a smaller top-1 gain.
- The spectral tilt fix strongly helps the classes whose generated clips were
  too high-frequency or too synthetic-textured, especially `insects`
  (1/8 -> 6/8) and `vacuum_cleaner` (2/8 -> 8/8).
- The same fix hurts classes whose cues depend on high-frequency or sharp
  structure, e.g. `helicopter` (2/8 -> 0/8), `car_horn` (8/8 -> 5/8),
  `clock_tick` (7/8 -> 4/8), and `pouring_water` (8/8 -> 6/8).
- `drinking_sipping` is not solved by global RMS matching. This suggests that
  its failure is not only low volume; the generated events are probably too
  sparse or semantically closer to cough/mouth-click sounds.

The practical lesson is that a simple global preprocessing correction can
recover some of the domain-shift loss, but it also moves several already-good
classes away from the real distribution. A stronger fix would likely need
class-conditional generation prompts or a small calibration set rather than one
global EQ curve.
