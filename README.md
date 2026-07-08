# report_imagebind

ImageBind を用いた ESC-50 音声分類の検証用リポジトリです。Meta の
[facebookresearch/ImageBind](https://github.com/facebookresearch/ImageBind)
をベースに、以下の実験スクリプト、解析レポート、図生成コードを追加しています。

- ESC-50 fold 1 による ImageBind 音声--テキスト zero-shot 分類の再現
- ElevenLabs Sound Effects API で生成した ESC-50 風音声との比較
- 生成音声と実音声の domain shift 分析
- RMS 正規化・高域抑制による軽量な推論時補正
- 音声トリガー注入による出力誘導の検証
- ImageBind が入力として扱うメルスペクトログラム画像の可視化

## Links

- GitHub: <https://github.com/uzumibi/report_imagebind>
- ElevenLabs generated ESC-50 fold 1 dataset:
  <https://huggingface.co/datasets/uzumibi/esc50-elevenlabs-fold1>
- Original ImageBind repository:
  <https://github.com/facebookresearch/ImageBind>
- Original ImageBind paper:
  <https://facebookresearch.github.io/ImageBind/paper>

## Main Results

### ESC-50 Fold 1 Reproduction

ImageBind huge により、ESC-50 fold 1 の400音声をテキストラベルとの
コサイン類似度で zero-shot 分類しました。

| dataset | top-1 | top-5 |
|---|---:|---:|
| Real ESC-50 fold 1 | 65.25% (261/400) | 89.50% (358/400) |
| ElevenLabs generated fold 1 | 55.75% (223/400) | 80.50% (322/400) |

生成音声では約9.5ポイントのTop-1低下が見られました。特に
`insects`, `helicopter`, `drinking_sipping` で低下が大きく、一方で
`pouring_water`, `crow`, `water_drops` では生成音声の方が分類しやすい
結果になりました。

### Generated Audio Domain Shift

生成音声は実音声と比べて、平均的に以下の傾向がありました。

| measure | real | generated |
|---|---:|---:|
| RMS level | -24.7 dBFS | -27.1 dBFS |
| peak level | -4.9 dBFS | -6.4 dBFS |
| spectral centroid | 1900 Hz | 2819 Hz |
| spectral flatness | 0.0242 | 0.0009 |

ImageBind は音声を 128-bin の log-mel filterbank に変換し、画像のように
パッチ化して処理します。そのため、音量の低下はメルスペクトログラム画像の
暗さ、高域寄りの周波数分布は画像上部の明るさ、低い spectral flatness は
横縞・狭帯域構造として現れます。

軽量な改善として、推論時にRMS正規化と `-3 dB/oct` の高域抑制を適用すると、
生成音声のTop-1は 55.75% から 58.75% へ改善しました。ただし全クラスに
一律の補正をかけると悪化するクラスもあります。

### Audio Trigger Injection

画像分類で小さな線やパッチを加えると出力が誘導されることがあります。
同様の現象を音声で見るため、`clock_alarm` の実音声を低音量トリガーとして
ESC-50音声に重ねました。

対象は、元のImageBindで正しく分類されていた非`clock_alarm`音声253個です。
`clock_alarm`トリガーを各入力音声のRMSに対して `-12 dB` で重ねると、
28/253 が `clock_alarm` へTop-1誘導され、86/253 でTop-5内に
`clock_alarm` が入りました。

| condition | attacked accuracy | `clock_alarm` top-1 | `clock_alarm` top-5 |
|---|---:|---:|---:|
| trigger only | 60.47% (153/253) | 11.07% (28/253) | 33.99% (86/253) |
| trigger + `-3 dB/oct` tilt | 54.55% (138/253) | 2.77% (7/253) | 18.97% (48/253) |

高域抑制はトリガーによる誘導を弱めましたが、通常の認識性能も低下させます。
そのため、単純な常時フィルタではなく、前処理前後で予測が安定しているかを
見る棄却・検出用途が有望です。

## Reports

- Detailed generated-vs-real analysis:
  [reports/esc50_elevenlabs_comparison.md](reports/esc50_elevenlabs_comparison.md)
- Detailed audio-trigger analysis:
  [reports/esc50_audio_trigger_injection.md](reports/esc50_audio_trigger_injection.md)
- LaTeX report draft:
  [reports/report.tex](reports/report.tex)
- Mel-spectrogram figures:
  [reports/assets/melspectrograms/](reports/assets/melspectrograms/)

## Repository Layout

```text
examples/
  esc50_zero_shot.py                    # ESC-50 one-fold zero-shot evaluation
  generate_esc50_elevenlabs.py          # ElevenLabs synthetic fold generation
  esc50_tone_injection_sweep.py         # tone/chirp/click trigger experiments
  esc50_exemplar_injection_sweep.py     # target-class exemplar trigger experiments
  render_clock_alarm_trigger_mels.py    # mel image rendering for trigger section

reports/
  esc50_elevenlabs_comparison.md
  esc50_audio_trigger_injection.md
  report.tex
  assets/melspectrograms/
```

Local experiment outputs such as `data/`, `.checkpoints/`, and `.venv/` are
ignored by git. The generated ElevenLabs audio fold is hosted on Hugging Face
instead of being committed to this repository.

## Setup

This project was run with `uv` and Python 3.10.

```shell
uv venv --python 3.10 .venv
uv pip install --python .venv/bin/python torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu128
uv pip install --python .venv/bin/python -e .
```

Use the PyTorch index URL that matches your CUDA setup, or omit it for CPU-only
installation.

## Reproduce ESC-50 Fold 1 Evaluation

```shell
.venv/bin/python examples/esc50_zero_shot.py \
  --data-dir data/esc50 \
  --fold 1 \
  --batch-size 32 \
  --predictions-out data/esc50/predictions_imagebind_fold1.csv
```

The script downloads only `meta/esc50.csv` and the audio files for the selected
fold from the official ESC-50 repository. The ImageBind checkpoint is downloaded
to `.checkpoints/imagebind_huge.pth` on first use.

## Evaluate the ElevenLabs Generated Fold

The generated fold is available at:

<https://huggingface.co/datasets/uzumibi/esc50-elevenlabs-fold1>

After downloading it to `data/esc50_elevenlabs_fold1`, run:

```shell
.venv/bin/python examples/esc50_zero_shot.py \
  --data-dir data/esc50_elevenlabs_fold1 \
  --fold 1 \
  --batch-size 32 \
  --no-download \
  --predictions-out data/esc50_elevenlabs_fold1/predictions_imagebind.csv
```

The generated data contains 400 MP3 files, 8 clips for each of the 50 ESC-50
classes, plus ESC-50-compatible metadata.

## Generate a New ElevenLabs Fold

Set `ELEVENLABS_API_KEY` in your environment and run:

```shell
.venv/bin/python examples/generate_esc50_elevenlabs.py --fold 1 --check-credits-only
.venv/bin/python examples/generate_esc50_elevenlabs.py --fold 1
```

The script checks remaining credits and chooses a balanced number of examples
per class, up to 8 per class / 400 total. It varies prompt wording and
`prompt_influence` to avoid generating identical clips for each class.

## Run Mitigation Experiments

Generated-audio RMS normalization and spectral tilt:

```shell
.venv/bin/python examples/esc50_zero_shot.py \
  --data-dir data/esc50_elevenlabs_fold1 \
  --fold 1 \
  --batch-size 32 \
  --no-download \
  --rms-normalize-dbfs -24.7 \
  --spectral-tilt-db-per-octave -3
```

Clock-alarm exemplar trigger injection:

```shell
.venv/bin/python examples/esc50_exemplar_injection_sweep.py \
  --data-dir data/esc50 \
  --fold 1 \
  --no-download \
  --target-class clock_alarm \
  --relative-db-levels -36 -30 -24 -18 -12 -6
```

Render the trigger mel-spectrogram images:

```shell
.venv/bin/python examples/render_clock_alarm_trigger_mels.py
```

## Upstream Attribution

This repository is based on Meta AI's ImageBind implementation. The original
ImageBind code and model weights are released under the CC-BY-NC 4.0 license.
See [LICENSE](LICENSE) and [model_card.md](model_card.md) for details.

If you use ImageBind itself, cite the original paper:

```bibtex
@inproceedings{girdhar2023imagebind,
  title={ImageBind: One Embedding Space To Bind Them All},
  author={Girdhar, Rohit and El-Nouby, Alaaeldin and Liu, Zhuang
and Singh, Mannat and Alwala, Kalyan Vasudev and Joulin, Armand and Misra, Ishan},
  booktitle={CVPR},
  year={2023}
}
```
