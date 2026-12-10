"""VoxCPM 2 runner (``openbmb/VoxCPM2``).

Ultimate voice cloning with ``reference_audio`` + ``transcript``. Follows the
public VoxCPM ``VoxCPM.from_pretrained(...).generate(...)`` API. The sample
rate is resolved from explicit model attributes and **never guessed** (review
M5): a missing attribute raises instead of silently changing pitch/speed.
First real GPU verification happens in the external Colab acceptance run.
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional

from .base import (
    SynthesisResult,
    TtsModelRunner,
    ensure_hf_snapshot,
    pip_install,
    release_gpu,
    resolve_sample_rate,
    to_waveform,
    validate_waveform,
)


class VoxCpm2Runner(TtsModelRunner):
    model_key = "voxcpm2"
    HF_REPO = "openbmb/VoxCPM2"
    PIP_SPECS = ("voxcpm",)

    def __init__(self) -> None:
        self._model = None
        self._env_ready = False

    def _install_once(self) -> None:
        if self._env_ready:
            return
        pip_install(list(self.PIP_SPECS))
        self._env_ready = True

    def load(self, cache_dir: Path) -> None:
        self._install_once()
        cache_dir = ensure_hf_snapshot(self.HF_REPO, Path(cache_dir))

        from voxcpm import VoxCPM  # noqa: PLC0415

        print(f"[VoxCPM2] Loading weights from {cache_dir} ...")
        self._model = VoxCPM.from_pretrained(str(cache_dir))
        print("[VoxCPM2] Model ready.")

    def synthesize(self, text: str, ref_wav: Optional[Path], ref_text: str, lang: str) -> SynthesisResult:
        if self._model is None:
            raise RuntimeError("VoxCpm2Runner.load() was not called")
        if ref_wav is None:
            raise RuntimeError("voxcpm2 requires a reference voice (requires_reference_voice=true)")
        audio = self._model.generate(
            target_text=text,
            prompt_wav_path=str(ref_wav),
            prompt_text=ref_text or "",
        )
        samples = to_waveform(audio)
        rate = resolve_sample_rate(self._model)
        validate_waveform(samples, rate)
        return SynthesisResult(samples=samples, sample_rate=rate)

    def unload(self) -> None:
        self._model = None
        release_gpu()
