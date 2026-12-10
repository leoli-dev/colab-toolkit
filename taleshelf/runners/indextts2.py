"""IndexTTS 2.5 runner (``IndexTeam/IndexTTS-2.5``).

Zero-shot cloning with a prompt WAV + prompt transcript via the IndexTTS
``infer_text`` API. Requirements are installed through the same Colab
Python 3.13 filter verified for CosyVoice 3 (review m6). Result handling is
defensive (review M5): ``None`` results, ``(sample_rate, audio)`` reversed
tuples and wrong config YAML selection all raise clearly instead of silently
producing wrong audio. First real GPU verification happens in the external
Colab acceptance run.
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional

from .base import (
    SynthesisResult,
    TtsModelRunner,
    ensure_git_repo,
    ensure_hf_snapshot,
    install_filtered_requirements,
    release_gpu,
    to_waveform,
    validate_waveform,
)

_PREFERRED_CFG_NAMES = ("gpt.yaml", "model.yaml", "conf.yaml", "config.yaml")


def select_cfg_path(cache_dir: Path) -> str:
    """Pick the IndexTTS model config YAML as reliably as possible (review M5)."""
    cache_dir = Path(cache_dir)
    candidates = sorted(cache_dir.rglob("*.yaml"))
    for name in _PREFERRED_CFG_NAMES:
        for path in candidates:
            if path.name == name:
                return str(path)
    in_checkpoints = [p for p in candidates if "checkpoint" in str(p).lower()]
    if in_checkpoints:
        return str(in_checkpoints[0])
    if candidates:
        return str(candidates[0])
    raise RuntimeError(f"no YAML config found under {cache_dir}; cannot resolve IndexTTS cfg_path")


def _is_scalar_number(value) -> bool:
    if isinstance(value, bool):
        return False
    if isinstance(value, (int, float)):
        return True
    return getattr(value, "ndim", None) == 0  # numpy 0-d scalar


def _split_audio_and_rate(result: tuple):
    """Handle both ``(audio, sample_rate)`` and ``(sample_rate, audio)`` tuples."""
    first, second = result
    if _is_scalar_number(first) and not _is_scalar_number(second):
        return second, int(first)
    if _is_scalar_number(second) and not _is_scalar_number(first):
        return first, int(second)
    raise RuntimeError(f"cannot interpret IndexTTS infer_text tuple result: ({type(first)}, {type(second)})")


class IndexTts2Runner(TtsModelRunner):
    model_key = "indextts2"
    HF_REPO = "IndexTeam/IndexTTS-2.5"
    REPO_URL = "https://github.com/IndexTeam/IndexTTS.git"

    def __init__(self, work_dir: str = "/content/IndexTTS") -> None:
        self.work_dir = Path(work_dir)
        self._model = None
        self._env_ready = False

    def _install_once(self) -> None:
        if self._env_ready:
            return
        install_filtered_requirements(self.work_dir / "requirements.txt")
        import sys

        if str(self.work_dir) not in sys.path:
            sys.path.insert(0, str(self.work_dir))
        self._env_ready = True

    def load(self, cache_dir: Path) -> None:
        ensure_git_repo(self.REPO_URL, self.work_dir)
        self._install_once()
        cache_dir = ensure_hf_snapshot(self.HF_REPO, Path(cache_dir))

        from indextts.infer import IndexTTS  # noqa: PLC0415

        print(f"[IndexTTS2] Loading weights from {cache_dir} ...")
        cfg_path = select_cfg_path(cache_dir)
        self._model = IndexTTS(model_dir=str(cache_dir), cfg_path=cfg_path)
        print("[IndexTTS2] Model ready.")

    def synthesize(self, text: str, ref_wav: Optional[Path], ref_text: str, lang: str) -> SynthesisResult:
        if self._model is None:
            raise RuntimeError("IndexTts2Runner.load() was not called")
        if ref_wav is None:
            raise RuntimeError("indextts2 requires a reference voice (requires_reference_voice=true)")
        result = self._model.infer_text(
            text=text,
            spk_prompt_wav=str(ref_wav),
            prompt_text=ref_text or "",
        )
        # Upstream returns (audio, sample_rate), possibly reversed, a file path,
        # or None on failure — every shape is normalized or rejected loudly.
        if result is None:
            raise RuntimeError("IndexTTS infer_text returned None; refusing to deliver silence")
        if isinstance(result, tuple):
            if len(result) != 2:
                raise RuntimeError(f"unexpected IndexTTS infer_text tuple of length {len(result)}")
            audio, sample_rate = _split_audio_and_rate(result)
        elif isinstance(result, (str, Path)):
            import soundfile as sf  # noqa: PLC0415

            audio, sample_rate = sf.read(str(result), dtype="float32")
        else:
            raise RuntimeError(f"unexpected IndexTTS infer_text result type: {type(result)}")
        samples = to_waveform(audio)
        validate_waveform(samples, sample_rate)
        return SynthesisResult(samples=samples, sample_rate=int(sample_rate))

    def unload(self) -> None:
        self._model = None
        release_gpu()
