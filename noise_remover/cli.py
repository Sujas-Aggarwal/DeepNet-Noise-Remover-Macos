from __future__ import annotations

import argparse
import sys
from pathlib import Path

from .core import Denoiser, ProcessingError, Settings, default_output, export_video


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Remove background noise from video locally using DeepFilterNet3.")
    p.add_argument("video", nargs="?", type=Path, help="Input video file")
    p.add_argument("-o", "--output", type=Path, help="Output .mp4, .mov, or .mkv (default: INPUT.clean.EXT)")
    p.add_argument("-ui", "--ui", action="store_true", help="Open the local preview and export UI")
    p.add_argument("--mix", type=float, default=0.85, help="Processed audio blend, 0–1 (default: 0.85)")
    p.add_argument("--reduction-db", type=float, default=18, help="Maximum suppression, 0–60 dB; 0 bypasses (default: 18)")
    p.add_argument("--audio-track", type=int, default=0, help="Audio track to clean, zero-based (default: 0)")
    p.add_argument("--overwrite", action="store_true", help="Allow replacing an existing output (never the input)")
    p.add_argument("--port", type=int, default=7860, help="Local UI port (default: 7860)")
    return p


def main(argv: list[str] | None = None) -> int:
    p = parser()
    args = p.parse_args(argv)
    try:
        settings = Settings(args.mix, args.reduction_db, args.audio_track)
        if args.video is not None:
            args.video = args.video.expanduser().resolve()
        if args.ui:
            from .ui import launch

            launch(args.video, args.output, settings, args.overwrite, args.port)
            return 0
        if args.video is None:
            p.error("Provide a video path, or use -ui to choose one in the browser.")

        last_message = ""

        def report(fraction: float, message: str):
            nonlocal last_message
            if message != last_message:
                print(f"[{fraction:4.0%}] {message}", file=sys.stderr, flush=True)
                last_message = message

        output = args.output.expanduser() if args.output else default_output(args.video)
        result = export_video(args.video, output, settings, Denoiser(), args.overwrite, report)
        print(result)
        return 0
    except KeyboardInterrupt:
        print("\nCancelled.", file=sys.stderr)
        return 130
    except (ProcessingError, ValueError, OSError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    except Exception as exc:
        print(f"Processing failed: {exc}\nIf model loading failed, check your connection for the first-run download.", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
