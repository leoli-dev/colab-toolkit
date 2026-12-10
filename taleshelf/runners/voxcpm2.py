"""VoxCPM 2 runner (``openbmb/VoxCPM2``).

Ultimate voice cloning with ``reference_audio`` + ``transcript``. Follows the
public VoxCPM ``VoxCPM.from_pretrained(...).generate(...)`` API; first real
GPU verification happens in the external Colab acceptance run (COLAB-01 §4.2).
"""

from __future__ import annotations

from pathlib import Path

from .base import SynthesisResult, TtsModelRunner, ensure_hf_snapshot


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
        from .base import pip_install

        pip_install(list(self.PIP_SPECS))
        self._env_ready = True

    def load(self, cache_dir: Path) -> None:
        self._install_once()
        cache_dir = ensure_hf_snapshot(self.HF_REPO, Path(cache_dir))

        from voxcpm import VoxCPM  # noqa: PLC0415

        print(f"[VoxCPM2] Loading weights from {cache_dir} ...")
        self._model = VoxCPM.from_pretrained(str(cache_dir))
        print("[VoxCPM2] Model ready.")

    def synthesize(self, text: str, ref_wav: Path, ref_text: str, lang: str) -> SynthesisResult:
        if self._model is None:
            raise RuntimeError("VoxCpm2Runner.load() was not called")
        audio = self._model.generate(
            target_text=text,
            prompt_wav_path=str(ref_wav),
            prompt_text=ref_text or "",
        )
        sample_rate = int(getattr(self._model, "tts_sample_rate", None) or 16000)
        return SynthesisResult(samples=audio, sample_rate=sample_rate)

    def unload(self) -> None:
        self._model = None
