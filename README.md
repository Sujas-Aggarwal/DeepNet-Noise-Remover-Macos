# Noise Remover

A local CLI and browser UI for cleaning speech in videos with **DeepFilterNet3** and FFmpeg. The video stream is copied, so there is no video quality loss. The selected audio track is replaced with 256 kbps AAC.

## Setup on an Apple Silicon Mac

FFmpeg and `ffprobe` must be on your PATH. This project uses **Python 3.11** because DeepFilterNet's native dependencies and the pinned PyTorch stack work together on that version. It doesn't use macOS's system Python.

```sh
# If you don't already have Python 3.11:
brew install python@3.11

python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[dev]'
```

Dependencies are pinned where required: newer torchaudio versions removed APIs used by DeepFilterNet, and this PyTorch version needs NumPy 1.x. The first processing run downloads pretrained model weights to DeepFilterNet's user cache; subsequent runs use the cached weights. No videos or audio are uploaded.

## Clean a video

```sh
noise-remover "/path/to/my video.mov"
noise-remover input.mp4 -o output.mp4
noise-remover input.mp4 --mix 0.7 --reduction-db 12
```

The default output is `input.clean.mp4` (or `.mov` / `.mkv` to match the input). Other input containers default to MKV. Existing outputs are protected unless you pass `--overwrite`; the input can never be overwritten.

## Open the UI

```sh
noise-remover input.mp4 -ui
# Or choose a video in the browser:
noise-remover -ui
```

The page opens at `http://127.0.0.1:7860`. Select a representative passage with both speech and noise, listen to the original and processed previews, adjust the sliders, and click **Export full video**. The two players have independent playback controls. Each preview reruns the model on just that passage; the model stays loaded between previews. Exports process the whole recording using the current settings. Uploaded videos export into the directory where you started the command; CLI-selected videos export beside the source. `-o` overrides either location. The finished file is also downloadable from the page. Stop the UI with Ctrl+C. Use `--port 7861` if necessary.

## Settings and tradeoffs

| Setting | Default | Effect |
| --- | --- | --- |
| `--mix` | `0.85` | Blend of processed audio: 0 keeps the original, 1 uses only the model output. |
| `--reduction-db` | `18` | Maximum model attenuation. Try 12 for a gentler result, 24–30 for stronger noise. 0 bypasses denoising. |
| `--audio-track` | `0` | Zero-based audio track to clean. Only this track is included in the output. |
| `--overwrite` | off | Permit replacement of an existing output file. |

No model can guarantee zero voice changes. DeepFilterNet is intended for speech, especially noises such as fans, hum, and hiss. Strong wind, clipping, room echo, background speech, or very low speech levels can be harder to repair. Music and intentional ambience may be removed. If speech sounds metallic, reduce the blend and/or reduction limit. The default avoids the model's extra postfilter, gating, compression, and loudness normalization. A global gain reduction is applied only if processing would clip.

Inference runs on the CPU, using up to four threads, including on M2 Pro. This avoids relying on partial MPS support for DeepFilterNet's NumPy/Rust audio path. Audio is processed in 20-second chunks with one second of surrounding context and 100 ms crossfades, bounding inference memory for long recordings. Chunking can produce small differences from whole-file inference. Preview boundaries may sound slightly different from a full export.

Mono and stereo are supported; stereo channels are processed separately in a batch and stay stereo. Sample counts are preserved at 48 kHz and the selected audio's start offset relative to the primary video is carried into the export. AAC can introduce normal codec padding. Embedded subtitles, chapters, and global metadata are copied where the output container supports them. Additional audio and data tracks are omitted. If FFmpeg reports an incompatible video/subtitle codec, choose `-o output.mkv` rather than re-encoding the video.

## Development

```sh
python -m pytest
python -m noise_remover --help
```

Tests include real FFmpeg extraction/remuxing and a model-free identity backend for deterministic timing checks. A separate opt-in real model smoke test can be run with `RUN_MODEL_TEST=1 python -m pytest -m model`; it downloads weights if needed. Listening to your own recording remains the test of voice quality.

Model and upstream project: [DeepFilterNet](https://github.com/Rikorose/DeepFilterNet) (MIT / Apache-2.0). Browser interface: [Gradio](https://www.gradio.app/).
