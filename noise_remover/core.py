from __future__ import annotations

import json
import math
import os
import shutil
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np
import soundfile as sf

Progress = Callable[[float, str], None]
SAMPLE_RATE = 48000


class ProcessingError(RuntimeError):
    pass


@dataclass(frozen=True)
class Settings:
    mix: float = 0.85
    reduction_db: float = 18.0
    audio_track: int = 0

    def __post_init__(self):
        if not math.isfinite(self.mix) or not 0 <= self.mix <= 1:
            raise ValueError("Mix must be between 0 and 1.")
        if not math.isfinite(self.reduction_db) or not 0 <= self.reduction_db <= 60:
            raise ValueError("Noise reduction must be between 0 and 60 dB.")
        if self.audio_track < 0:
            raise ValueError("Audio track must be zero or greater.")


def run(command: list[str]) -> str:
    try:
        result = subprocess.run(command, capture_output=True, text=True, check=True)
    except FileNotFoundError as exc:
        raise ProcessingError(f"{command[0]} is missing. Install FFmpeg: brew install ffmpeg") from exc
    except subprocess.CalledProcessError as exc:
        raise ProcessingError(f"{command[0]} failed:\n{exc.stderr[-5000:]}") from exc
    return result.stdout


def probe(source: Path, audio_track: int = 0) -> dict:
    if not source.is_file():
        raise ProcessingError(f"Video file does not exist: {source}")
    data = json.loads(run(["ffprobe", "-v", "error", "-show_streams", "-show_format", "-of", "json", str(source)]))
    video = [s for s in data["streams"] if s["codec_type"] == "video" and not s.get("disposition", {}).get("attached_pic")]
    audio = [s for s in data["streams"] if s["codec_type"] == "audio"]
    if not video:
        raise ProcessingError("The input has no video stream.")
    if audio_track >= len(audio):
        raise ProcessingError(f"Requested audio track {audio_track}, but the file has {len(audio)} audio track(s).")
    if audio[audio_track].get("channels", 0) not in (1, 2):
        raise ProcessingError("Only mono and stereo audio are supported. Select a mono/stereo track with --audio-track.")
    selected = audio[audio_track]
    # Keep the source audio offset relative to the primary video's timeline.
    offset = float(selected.get("start_time", 0)) - float(video[0].get("start_time", 0))
    return {"audio": selected, "offset": offset, "duration": float(data.get("format", {}).get("duration", 0)), "tracks": len(audio)}


def extract(source: Path, target: Path, track: int, start: float | None = None, duration: float | None = None):
    command = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-nostdin", "-y", "-i", str(source)]
    if start is not None:
        command += ["-ss", str(start)]
    if duration is not None:
        command += ["-t", str(duration)]
    command += ["-map", f"0:a:{track}", "-vn", "-ar", str(SAMPLE_RATE), "-c:a", "pcm_f32le", str(target)]
    run(command)
    if sf.info(target).frames == 0:
        raise ProcessingError("This selection contains no audio. Choose an earlier preview start.")


class Denoiser:
    """Load once, process bounded chunks with context, retain sample count."""

    def __init__(self):
        self.model = None

    def load(self):
        if self.model is not None:
            return
        import torch
        from df.enhance import init_df

        # DF uses NumPy/Rust STFT and is reliable on CPU. MPS transfer overhead
        # isn't useful here; cap threads to avoid slowing tiny recurrent ops.
        torch.set_num_threads(min(4, os.cpu_count() or 1))
        self.model, self.state, _ = init_df(
            default_model="DeepFilterNet3", post_filter=False, log_level="ERROR", log_file=None
        )
        if self.state.sr() != SAMPLE_RATE:
            raise ProcessingError("The model sample rate must be 48 kHz.")

    def process(self, source: Path, target: Path, settings: Settings, progress: Progress = lambda *_: None):
        bypass = settings.mix == 0 or settings.reduction_db == 0
        if not bypass:
            progress(0, "Loading DeepFilterNet3 (first run downloads model weights)…")
            self.load()
        import torch
        from df.enhance import enhance

        chunk = 20 * SAMPLE_RATE
        context = SAMPLE_RATE
        fade = SAMPLE_RATE // 10
        with sf.SoundFile(source) as reader, sf.SoundFile(
            target, "w", samplerate=SAMPLE_RATE, channels=sf.info(source).channels, subtype="FLOAT"
        ) as writer:
            total = len(reader)
            if not total:
                raise ProcessingError("The audio stream is empty.")
            pending = None
            for start in range(0, total, chunk):
                # 1s warm-up and lookahead, plus 100ms overlap for smooth joins.
                left = max(0, start - context)
                end = min(total, start + chunk + fade)
                reader.seek(left)
                audio = reader.read(min(total, end + context) - left, dtype="float32", always_2d=True)
                if bypass:
                    clean = audio.copy()
                else:
                    clean = enhance(self.model, self.state, torch.from_numpy(audio.T.copy()),
                                    pad=True, atten_lim_db=settings.reduction_db).numpy().T
                    clean = settings.mix * clean + (1 - settings.mix) * audio
                clean = clean[start - left:end - left].copy()
                if not np.isfinite(clean).all():
                    raise ProcessingError("The model produced invalid audio samples.")
                if pending is not None:
                    n = len(pending)
                    weight = np.linspace(0, 1, n, dtype=np.float32)[:, None]
                    clean[:n] = pending * (1 - weight) + clean[:n] * weight
                body = min(chunk, total - start)
                writer.write(clean[:body])
                pending = clean[body:]
                progress(min((start + body) / total, 1), f"Denoising {min(start + body, total) / SAMPLE_RATE:.0f} / {total / SAMPLE_RATE:.0f}s")
        # Global gain only if required to prevent clipping; no compressor/gate.
        peak = 0.0
        for block in sf.blocks(target, dtype="float32", blocksize=chunk):
            peak = max(peak, float(np.abs(block).max(initial=0)))
        if peak > 0.999:
            with sf.SoundFile(target, "r+") as audio_file:
                for pos in range(0, len(audio_file), chunk):
                    audio_file.seek(pos)
                    block = audio_file.read(chunk, dtype="float32", always_2d=True)
                    audio_file.seek(pos)
                    audio_file.write(block * (0.999 / peak))


def default_output(source: Path) -> Path:
    return source.with_name(source.stem + ".clean" + (source.suffix.lower() if source.suffix.lower() in {".mp4", ".mov", ".mkv"} else ".mkv"))


def validate_output(source: Path, output: Path, overwrite: bool):
    if source.resolve() == output.resolve() or (output.exists() and os.path.samefile(source, output)):
        raise ProcessingError("The output must be different from the source video.")
    if output.suffix.lower() not in {".mp4", ".mov", ".mkv"}:
        raise ProcessingError("Output must end in .mp4, .mov, or .mkv. MKV supports the widest range of copied streams.")
    if output.exists() and not overwrite:
        raise ProcessingError(f"Output exists: {output}. Use --overwrite or choose another output.")
    output.parent.mkdir(parents=True, exist_ok=True)


def export_video(source: Path, output: Path, settings: Settings, denoiser: Denoiser | None = None,
                 overwrite: bool = False, progress: Progress = lambda *_: None) -> Path:
    source, output = source.resolve(), output.resolve()
    info = probe(source, settings.audio_track)
    validate_output(source, output, overwrite)
    with tempfile.TemporaryDirectory(prefix="noise-remover-") as tmp:
        raw, clean = Path(tmp) / "original.wav", Path(tmp) / "clean.wav"
        progress(0.01, "Extracting audio with FFmpeg…")
        extract(source, raw, settings.audio_track)
        (denoiser or Denoiser()).process(raw, clean, settings, lambda p, msg: progress(0.05 + p * 0.88, msg))
        progress(0.95, "Saving video (copying the original video stream)…")
        # Write beside the destination, then publish atomically. A failed FFmpeg
        # run cannot replace a previous successful export.
        handle, staged = tempfile.mkstemp(prefix=".noise-remover-", suffix=output.suffix, dir=output.parent)
        os.close(handle)
        try:
            command = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-nostdin", "-y",
                       "-i", str(source), "-itsoffset", str(info["offset"]), "-i", str(clean),
                       "-map", "0:v", "-map", "1:a:0", "-map", "0:s?", "-map_metadata", "0", "-map_chapters", "0",
                       "-c:v", "copy", "-c:s", "copy", "-c:a", "aac", "-b:a", "256k"]
            lang = info["audio"].get("tags", {}).get("language")
            if lang:
                command += ["-metadata:s:a:0", f"language={lang}"]
            if output.suffix.lower() in {".mov", ".mp4"}:
                command += ["-movflags", "+faststart"]
            command += [staged]
            run(command)
            if overwrite:
                os.replace(staged, output)
            else:
                # No-clobber even if another process creates the output mid-run.
                try:
                    os.link(staged, output)
                except FileExistsError as exc:
                    raise ProcessingError(f"Output appeared during processing: {output}") from exc
        finally:
            Path(staged).unlink(missing_ok=True)
    progress(1, "Done")
    return output


def preview(source: Path, directory: Path, settings: Settings, start: float, duration: float,
            denoiser: Denoiser, progress: Progress = lambda *_: None) -> tuple[Path, Path]:
    probe(source, settings.audio_track)
    if not math.isfinite(start) or start < 0 or not math.isfinite(duration) or not 1 <= duration <= 60:
        raise ProcessingError("Preview start must be nonnegative and length must be 1–60 seconds.")
    directory.mkdir(parents=True, exist_ok=True)
    raw, clean = directory / "original.wav", directory / "clean.wav"
    extract(source, raw, settings.audio_track, start, duration)
    denoiser.process(raw, clean, settings, progress)
    return raw, clean
