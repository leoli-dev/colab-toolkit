"""Launch upstream CosyVoice webui.py with Gradio public share enabled for Colab."""

from __future__ import annotations

import runpy
import sys
from pathlib import Path

import gradio as gr


def enable_gradio_share() -> None:
    """Ensure Gradio Blocks.launch always enables share=True for Colab access."""
    original_launch = gr.Blocks.launch

    def patched_launch(self, *args, **kwargs):
        kwargs["share"] = True
        kwargs.setdefault("server_name", "0.0.0.0")
        return original_launch(self, *args, **kwargs)

    gr.Blocks.launch = patched_launch


def main() -> None:
    cosyvoice_dir = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("/content/CosyVoice")
    if not (cosyvoice_dir / "webui.py").exists():
        raise FileNotFoundError(f"webui.py not found in {cosyvoice_dir}")

    enable_gradio_share()
    sys.path.insert(0, str(cosyvoice_dir))
    sys.path.insert(0, str(cosyvoice_dir / "third_party" / "Matcha-TTS"))

    # Forward remaining CLI flags (--port, --model_dir, etc.) to webui.py
    sys.argv = [str(cosyvoice_dir / "webui.py"), *sys.argv[2:]]
    runpy.run_path(str(cosyvoice_dir / "webui.py"), run_name="__main__")


if __name__ == "__main__":
    main()
