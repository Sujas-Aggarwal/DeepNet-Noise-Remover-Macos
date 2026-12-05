from __future__ import annotations

import tempfile
import uuid
from pathlib import Path

import gradio as gr

from .core import Denoiser, Settings, default_output, export_video, preview, probe


def build_app(initial: Path | None, output: Path | None, settings: Settings, overwrite: bool,
              workspace: Path) -> gr.Blocks:
    denoiser = Denoiser()
    initial = initial.resolve() if initial else None
    if initial:
        probe(initial, settings.audio_track)

    def source_path(upload: str | None) -> Path:
        if upload:
            return Path(upload)
        if initial:
            return initial
        raise gr.Error("Choose a video first.")

    def make_settings(mix, reduction, track):
        if int(track) != track:
            raise ValueError("Audio track must be a whole number.")
        return Settings(float(mix), float(reduction), int(track))

    def make_preview(upload, mix, reduction, track, start, duration, progress=gr.Progress()):
        try:
            result = preview(source_path(upload), workspace / uuid.uuid4().hex,
                             make_settings(mix, reduction, track), float(start), float(duration),
                             denoiser, lambda p, msg: progress(p, desc=msg))
            return str(result[0]), str(result[1]), "Preview ready. Compare both players, adjust settings, then preview again."
        except Exception as exc:
            raise gr.Error(str(exc)) from exc

    def make_export(upload, mix, reduction, track, progress=gr.Progress()):
        try:
            source = source_path(upload)
            # CLI-selected inputs export beside the original; uploaded inputs
            # export into the user's current directory, outside temporary storage.
            target = output.expanduser().resolve() if output else (
                default_output(source) if not upload else default_output(Path.cwd() / source.name)
            )
            result = export_video(source, target, make_settings(mix, reduction, track), denoiser,
                                  overwrite, lambda p, msg: progress(p, desc=msg))
            return str(result), f"Saved: {result}"
        except Exception as exc:
            raise gr.Error(str(exc)) from exc

    with gr.Blocks(title="Noise Remover", analytics_enabled=False, delete_cache=(3600, 3600)) as app:
        gr.Markdown("# Clear voice. Less noise.\nLocal video denoising with DeepFilterNet3. Start gently and compare a short passage before exporting.")
        if initial:
            gr.Markdown(f"Selected video: `{initial.name}`. Upload below to use a different file.")
        upload = gr.File(label="Choose a video", file_types=["video"], type="filepath")
        with gr.Row():
            mix = gr.Slider(0, 1, value=settings.mix, step=0.05, label="Processed audio blend", info="Lower values keep more of the original voice and background.")
            reduction = gr.Slider(0, 60, value=settings.reduction_db, step=1, label="Maximum noise reduction (dB)", info="Try 12–18 for natural speech; higher values can introduce artifacts. 0 bypasses.")
        with gr.Row():
            start = gr.Number(value=0, minimum=0, label="Preview start (seconds)")
            duration = gr.Slider(1, 60, value=15, step=1, label="Preview length (seconds)")
            track = gr.Number(value=settings.audio_track, minimum=0, precision=0, label="Audio track (zero-based)")
        gr.Markdown("Only the selected audio track is included in the export. Video is copied without re-encoding. Model weights download once; media processing stays on this Mac.")
        preview_button = gr.Button("Listen to preview", variant="primary")
        with gr.Row():
            original = gr.Audio(label="Original", type="filepath", interactive=False)
            cleaned = gr.Audio(label="Processed", type="filepath", interactive=False)
        status = gr.Textbox(label="Status", interactive=False)
        export_button = gr.Button("Export full video", variant="primary")
        download = gr.File(label="Finished video", interactive=False)
        gr.Markdown("If your voice sounds thin or metallic, reduce the blend or maximum reduction. Speech models may also remove music and other voices. Press Ctrl+C in the terminal to close the app.")
        inputs = [upload, mix, reduction, track]
        preview_button.click(make_preview, inputs + [start, duration], [original, cleaned, status],
                             concurrency_id="model", concurrency_limit=1, api_visibility="private")
        export_button.click(make_export, inputs, [download, status],
                            concurrency_id="model", concurrency_limit=1, api_visibility="private")
    return app


def launch(initial: Path | None, output: Path | None, settings: Settings, overwrite: bool, port: int):
    # The server is loopback-only; no public sharing or analytics.
    with tempfile.TemporaryDirectory(prefix="noise-remover-ui-") as tmp:
        app = build_app(initial, output, settings, overwrite, Path(tmp))
        app.queue(default_concurrency_limit=1, max_size=8)
        app.launch(server_name="127.0.0.1", server_port=port, inbrowser=True, share=False,
                   show_error=True, theme=gr.themes.Soft())
