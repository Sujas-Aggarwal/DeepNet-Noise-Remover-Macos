import os
import shutil

import numpy as np
import pytest
import soundfile as sf

from noise_remover.cli import main
from noise_remover.core import (
    Denoiser, ProcessingError, Settings, export_video, extract, preview, probe, run,
)


class IdentityDenoiser:
    def process(self, source, target, settings, progress=lambda *_: None):
        shutil.copyfile(source, target)


@pytest.fixture
def video(tmp_path):
    target = tmp_path / "video with spaces.mp4"
    run(["ffmpeg", "-v", "error", "-nostdin", "-y", "-f", "lavfi", "-i",
         "color=c=blue:s=160x120:r=25:d=2", "-f", "lavfi", "-i",
         "sine=frequency=440:sample_rate=48000:duration=2", "-c:v", "libx264",
         "-c:a", "aac", "-ac", "2", "-shortest", str(target)])
    return target


def test_export_keeps_video_timing_channels_and_input(video, tmp_path):
    before = video.read_bytes()
    output = tmp_path / "result.mp4"
    export_video(video, output, Settings(), IdentityDenoiser())
    assert video.read_bytes() == before
    info = probe(output)
    assert info["audio"]["channels"] == 2
    assert abs(info["duration"] - probe(video)["duration"]) < .05
    hashes = []
    for path in (video, output):
        hashes.append(run(["ffmpeg", "-v", "error", "-i", str(path), "-map", "0:v:0",
                           "-c", "copy", "-f", "hash", "-"]))
    assert hashes[0] == hashes[1]


def test_no_clobber(video, tmp_path):
    with pytest.raises(ProcessingError, match="different"):
        export_video(video, video, Settings(), IdentityDenoiser(), overwrite=True)
    output = tmp_path / "exists.mp4"
    output.write_bytes(b"keep me")
    with pytest.raises(ProcessingError, match="exists"):
        export_video(video, output, Settings(), IdentityDenoiser())
    assert output.read_bytes() == b"keep me"


def test_audio_start_offset(video, tmp_path):
    shifted, output = tmp_path / "shifted.mp4", tmp_path / "offset-output.mp4"
    run(["ffmpeg", "-v", "error", "-i", str(video), "-itsoffset", "0.75", "-i", str(video),
         "-map", "0:v:0", "-map", "1:a:0", "-c", "copy", str(shifted)])
    export_video(shifted, output, Settings(), IdentityDenoiser())
    assert abs(probe(shifted)["offset"] - probe(output)["offset"]) < .025


def test_preview_range_and_track(video, tmp_path):
    raw, clean = preview(video, tmp_path / "preview", Settings(), .5, 1, IdentityDenoiser())
    assert sf.info(raw).frames == sf.info(clean).frames == 48000
    with pytest.raises(ProcessingError, match="no audio"):
        preview(video, tmp_path / "late", Settings(), 10, 1, IdentityDenoiser())
    with pytest.raises(ProcessingError, match="audio track"):
        probe(video, 2)


def test_no_audio(tmp_path):
    path = tmp_path / "silent.mp4"
    run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "color=s=64x64:d=0.1",
         "-c:v", "libx264", str(path)])
    with pytest.raises(ProcessingError, match="0 audio"):
        probe(path)


@pytest.mark.parametrize("kwargs", [{"mix": -1}, {"mix": float("nan")}, {"reduction_db": 61},
                                   {"audio_track": -1}, {"reduction_db": float("inf")}])
def test_invalid_settings(kwargs):
    with pytest.raises(ValueError):
        Settings(**kwargs)


def test_cli_validation(capsys):
    assert main(["missing.mp4"]) == 1
    assert "does not exist" in capsys.readouterr().err


def test_chunk_alignment_and_bypass(tmp_path):
    # Crosses two boundaries, contains a short final chunk, keeps stereo.
    rng = np.random.default_rng(5)
    audio = rng.normal(0, .05, (48000 * 41 + 123, 2)).astype("float32")
    source, target = tmp_path / "raw.wav", tmp_path / "clean.wav"
    sf.write(source, audio, 48000, subtype="FLOAT")
    Denoiser().process(source, target, Settings(mix=0))
    result, sr = sf.read(target, dtype="float32", always_2d=True)
    assert sr == 48000
    assert result.shape == audio.shape
    np.testing.assert_allclose(result, audio, atol=3e-8)


def test_failed_mux_preserves_existing_output(video, tmp_path, monkeypatch):
    import noise_remover.core as core

    output = tmp_path / "existing.mp4"
    output.write_bytes(b"previous export")
    original_run = core.run

    def fail_mux(command):
        if "-c:v" in command:
            raise ProcessingError("mux failure")
        return original_run(command)

    monkeypatch.setattr(core, "run", fail_mux)
    with pytest.raises(ProcessingError, match="mux failure"):
        export_video(video, output, Settings(), IdentityDenoiser(), overwrite=True)
    assert output.read_bytes() == b"previous export"
    assert not list(tmp_path.glob(".noise-remover-*"))


@pytest.mark.model
@pytest.mark.skipif(os.environ.get("RUN_MODEL_TEST") != "1", reason="Opt-in model download")
def test_real_model_end_to_end(video, tmp_path):
    source, clean = tmp_path / "input.wav", tmp_path / "clean.wav"
    extract(video, source, 0)
    denoiser = Denoiser()
    denoiser.process(source, clean, Settings())
    raw, _ = sf.read(source, always_2d=True)
    processed, _ = sf.read(clean, always_2d=True)
    assert processed.shape == raw.shape
    assert np.isfinite(processed).all()
    assert not np.allclose(raw, processed)
    export_video(video, tmp_path / "model-output.mp4", Settings(), denoiser)
