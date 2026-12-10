"""CosyVoice 3 runner (``FunAudioLLM/Fun-CosyVoice3-0.5B-2512``).

Reuses the dependency filtering and ``soundfile`` I/O path already verified on
Colab T4 / Python 3.13 (see ``cosyvoice3/`` and the QA-01 evidence in the
repo backlog). Zero-shot voice cloning uses the reference WAV + transcript
from the TaleShelf batch manifest.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

from .base import SynthesisResult, TtsModelRunner, ensure_git_repo, ensure_hf_snapshot, tensor_to_floats

SYSTEM_PREFIX = "You are a helpful assistant."
PROMPT_DELIM = "<|endofprompt|>"

# Verified against Colab T4 (Python 3.13): skip packages that are preinstalled,
# incompatible, or pulled in unnecessarily; replace the ones with bad pins.
_SKIP_PREFIXES = (
    "tensorrt-cu12",
    "deepspeed",
    "grpcio",
    "torch==",
    "torchaudio==",
    "numpy==",
    "matplotlib==",
    "pyarrow==",
    "protobuf==",
    "tensorboard==",
    "networkx==",
    "pydantic==",
    "fastapi==",
    "fastapi-cli==",
    "uvicorn==",
    "librosa==",
)
_REPLACE_EXACT = {
    "openai-whisper==": "openai-whisper",
    "onnx==": "onnx",
    "onnxruntime-gpu==": "onnxruntime-gpu",
    "lightning==": "lightning",
    "pyworld==": "pyworld-prebuilt",
    "gradio==": "gradio>=5.23,<6.0",
}


def _format_prompt_text(text: str) -> str:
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
        import subprocess

        req_file = self.work_dir / "requirements.txt"
        if req_file.is_file():
            filtered: list[str] = []
            for line in req_file.read_text(encoding="utf-8").splitlines():
                stripped = line.strip()
                if not stripped or stripped.startswith("--extra-index-url") or stripped.startswith(_SKIP_PREFIXES):
                    continue
                replaced = next((v for k, v in _REPLACE_EXACT.items() if stripped.startswith(k)), None)
                filtered.append(replaced or stripped)
            tmp_req = Path("/tmp/taleshelf_cosyvoice3_requirements.txt")
            tmp_req.write_text("\n".join(filtered) + "\n", encoding="utf-8")
            proc = subprocess.run(
                [sys.executable, "-m", "pip", "install", "-r", str(tmp_req)],
                capture_output=True,
                text=True,
            )
            if proc.returncode != 0:
                print(proc.stdout[-4000:])
                raise RuntimeError(f"pip install failed for CosyVoice3 requirements (exit {proc.returncode})")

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
        os.chdir(self.work_dir)  # CosyVoice resolves some assets relative to CWD

        from cosyvoice.cli.cosyvoice import AutoModel  # noqa: PLC0415

        print(f"[CosyVoice3] Loading weights from {cache_dir} ...")
        self._model = AutoModel(model_dir=str(cache_dir))
        print("[CosyVoice3] Model ready.")

    def synthesize(self, text: str, ref_wav: Path, ref_text: str, lang: str) -> SynthesisResult:
        if self._model is None:
            raise RuntimeError("CosyVoice3Runner.load() was not called")
        prompt_text = _format_prompt_text(ref_text or "")
        pieces = []
        for chunk in self._model.inference_zero_shot(text, prompt_text, str(ref_wav), stream=False):
            pieces.append(chunk["tts_speech"])
        import torch  # noqa: PLC0415

        speech = torch.cat(pieces, dim=1) if len(pieces) > 1 else pieces[0]
        return SynthesisResult(samples=tensor_to_floats(speech), sample_rate=int(self._model.sample_rate))

    def unload(self) -> None:
        self._model = None
