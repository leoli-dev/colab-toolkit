"""CosyVoice 3 runner (``FunAudioLLM/Fun-CosyVoice3-0.5B-2512``).

Reuses the dependency filtering and ``soundfile`` I/O path already verified on
Colab T4 / Python 3.13 (see ``cosyvoice3/`` and the QA-01 evidence in the
repo backlog). Zero-shot voice cloning uses the reference WAV + transcript
from the TaleShelf batch manifest; this model always requires a reference
voice.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Optional

from .base import (
    SynthesisResult,
    TtsModelRunner,
    ensure_git_repo,
    ensure_hf_snapshot,
    install_filtered_requirements,
    release_gpu,
    tensor_to_floats,
)

SYSTEM_PREFIX = "You are a helpful assistant."
PROMPT_DELIM = "<|endofprompt|>"


def format_prompt_text(text: str) -> str:
    """Prefer the repo's verified ``format_cosyvoice3_prompt`` (review m4)."""
    text = text or ""
    try:
        from cosyvoice3.batch_infer import format_cosyvoice3_prompt

        return format_cosyvoice3_prompt(text)
    except ImportError:
        if PROMPT_DELIM in text:
            return text
        return f"{SYSTEM_PREFIX}{PROMPT_DELIM}{text}"


class CosyVoice3Runner(TtsModelRunner):
    model_key = "cosyvoice3"
    HF_REPO = "FunAudioLLM/Fun-CosyVoice3-0.5B-2512"
    REPO_URL = "https://github.com/FunAudioLLM/CosyVoice.git"

    def __init__(self, work_dir: str = "/content/CosyVoice") -> None:
        self.work_dir = Path(work_dir)
        self._model = None
        self._env_ready = False

    # -- environment ----------------------------------------------------------

    def _install_requirements_once(self) -> None:
        if self._env_ready:
            return
        install_filtered_requirements(self.work_dir / "requirements.txt")
        for path in (str(self.work_dir), str(self.work_dir / "third_party" / "Matcha-TTS")):
            if path not in sys.path:
                sys.path.insert(0, path)

        # Verified soundfile fallback for torchaudio 2.9+ (no legacy backends).
        repo_root = Path(__file__).resolve().parents[2]
        if str(repo_root) not in sys.path:
            sys.path.insert(0, str(repo_root))
        from cosyvoice3.batch_infer import patch_torchaudio_io  # noqa: PLC0415

        patch_torchaudio_io()
        self._env_ready = True

    # -- TtsModelRunner ---------------------------------------------------------

    def load(self, cache_dir: Path) -> None:
        ensure_git_repo(self.REPO_URL, self.work_dir, recursive=True)
        self._install_requirements_once()

        cache_dir = ensure_hf_snapshot(self.HF_REPO, Path(cache_dir))

        from cosyvoice.cli.cosyvoice import AutoModel  # noqa: PLC0415

        print(f"[CosyVoice3] Loading weights from {cache_dir} ...")
        # CosyVoice resolves some assets relative to CWD; restore it afterwards
        # so later models in the same run are unaffected (review m4).
        previous_cwd = os.getcwd()
        os.chdir(self.work_dir)
        try:
            self._model = AutoModel(model_dir=str(cache_dir))
        finally:
            os.chdir(previous_cwd)
        print("[CosyVoice3] Model ready.")

    def synthesize(self, text: str, ref_wav: Optional[Path], ref_text: str, lang: str) -> SynthesisResult:
        if self._model is None:
            raise RuntimeError("CosyVoice3Runner.load() was not called")
        if ref_wav is None:
            raise RuntimeError("cosyvoice3 requires a reference voice (requires_reference_voice=true)")
        prompt_text = format_prompt_text(ref_text)
        pieces = []
        for chunk in self._model.inference_zero_shot(text, prompt_text, str(ref_wav), stream=False):
            pieces.append(chunk["tts_speech"])
        if not pieces:
            raise RuntimeError(
                "CosyVoice3 inference_zero_shot returned no audio for non-empty text; refusing to deliver silence"
            )
        import torch  # noqa: PLC0415

        speech = torch.cat(pieces, dim=1) if len(pieces) > 1 else pieces[0]
        return SynthesisResult(samples=tensor_to_floats(speech), sample_rate=int(self._model.sample_rate))

    def unload(self) -> None:
        self._model = None
        release_gpu()
