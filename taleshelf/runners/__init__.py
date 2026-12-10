"""Registry of the five TaleShelf Colab TTS models (TTS-17/TTS-18 whitelist).

``model_key`` values must match the TaleShelf database constraint
``colab_staged_jobs.colab_model_key``. The canonical key for Qwen3-TTS is
``qwen3-tts``; the underscore spelling is accepted as an alias.
"""

from __future__ import annotations

from importlib import import_module
from typing import Dict, Tuple

CANONICAL_MODEL_KEYS: Tuple[str, ...] = ("cosyvoice3", "voxcpm2", "indextts2", "qwen3-tts", "omnivoice")

# model_key -> (module name under taleshelf.runners, runner class name)
_RUNNERS: Dict[str, Tuple[str, str]] = {
    "cosyvoice3": ("cosyvoice3", "CosyVoice3Runner"),
    "voxcpm2": ("voxcpm2", "VoxCpm2Runner"),
    "indextts2": ("indextts2", "IndexTts2Runner"),
    "qwen3-tts": ("qwen3_tts", "Qwen3TtsRunner"),
    "qwen3_tts": ("qwen3_tts", "Qwen3TtsRunner"),  # tolerated alias
    "omnivoice": ("omnivoice", "OmniVoiceRunner"),
}


def known_model_keys() -> Tuple[str, ...]:
    return CANONICAL_MODEL_KEYS


def build_runner(model_key: str):
    """Instantiate the runner class for ``model_key`` (imports lazily)."""
    entry = _RUNNERS.get(model_key)
    if entry is None:
        raise ValueError(
            f"Unknown model_key {model_key!r}; supported: {', '.join(CANONICAL_MODEL_KEYS)}"
        )
    module_name, class_name = entry
    module = import_module(f"{__name__}.{module_name}")
    runner = getattr(module, class_name)()
    return runner
