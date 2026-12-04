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


def patch_gradio_schema_bool() -> None:
    """Guard gradio_client against boolean JSON schemas produced by pydantic >= 2.11."""
    import gradio_client.utils as client_utils

    orig_get_type = getattr(client_utils, "get_type", None)
    if orig_get_type is not None and not getattr(orig_get_type, "_colab_patched", False):

        def safe_get_type(schema):
            if isinstance(schema, bool):
                return "boolean"
            return orig_get_type(schema)

        safe_get_type._colab_patched = True  # type: ignore[attr-defined]
        client_utils.get_type = safe_get_type

    orig_to_py = getattr(client_utils, "_json_schema_to_python_type", None)
    if orig_to_py is not None and not getattr(orig_to_py, "_colab_patched", False):

        def safe_to_py(schema, defs=None):
            if isinstance(schema, bool):
                return "Any"
            return orig_to_py(schema, defs)

        safe_to_py._colab_patched = True  # type: ignore[attr-defined]
        client_utils._json_schema_to_python_type = safe_to_py


def main() -> None:
    cosyvoice_dir = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("/content/CosyVoice")
    if not (cosyvoice_dir / "webui.py").exists():
        raise FileNotFoundError(f"webui.py not found in {cosyvoice_dir}")

    enable_gradio_share()
    patch_gradio_schema_bool()
    repo_root = Path(__file__).resolve().parent.parent
    if str(repo_root) not in sys.path:
        sys.path.insert(0, str(repo_root))
    from cosyvoice3.batch_infer import patch_torchaudio_io

    patch_torchaudio_io()
    sys.path.insert(0, str(cosyvoice_dir))
    sys.path.insert(0, str(cosyvoice_dir / "third_party" / "Matcha-TTS"))

    # Forward remaining CLI flags (--port, --model_dir, etc.) to webui.py
    sys.argv = [str(cosyvoice_dir / "webui.py"), *sys.argv[2:]]
    runpy.run_path(str(cosyvoice_dir / "webui.py"), run_name="__main__")


if __name__ == "__main__":
    main()
