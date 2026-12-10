"""OmniVoice runner (``k2-fsa/OmniVoice``).

Transformers-style wrapper for a model with ``requires_reference_voice=false``
(TTS-17 §2): ``ref_wav`` may be ``None``, in which case no reference-audio
arguments are passed at all (review M3). The sample rate is resolved from
explicit attributes and never guessed (M5); discrete token outputs are
rejected by ``tensor_to_floats()``. If the installed ``transformers`` does not
ship the model class, ``load()`` raises with actionable instructions rather
than degrading (review m6).
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional

from .base import (
    SynthesisResult,
    TtsModelRunner,
    ensure_hf_snapshot,
    release_gpu,
    resolve_sample_rate,
    to_waveform,
    unwrap_audio,
    validate_waveform,
)


class OmniVoiceRunner(TtsModelRunner):
    model_key = "omnivoice"
    HF_REPO = "k2-fsa/OmniVoice"

    def __init__(self) -> None:
        self._model = None
        self._processor = None

    def load(self, cache_dir: Path) -> None:
        cache_dir = ensure_hf_snapshot(self.HF_REPO, Path(cache_dir))

        import torch  # noqa: PLC0415
        from transformers import AutoProcessor  # noqa: PLC0415

        try:
            from transformers import OmniVoiceForConditionalGeneration as TTS_CLASS  # noqa: PLC0415
        except ImportError as exc:
            raise RuntimeError(
                "transformers without OmniVoiceForConditionalGeneration; install a transformers "
                f"version shipping OmniVoice (pip install -U transformers): {exc}"
            ) from exc

        print(f"[OmniVoice] Loading weights from {cache_dir} ...")
        self._processor = AutoProcessor.from_pretrained(str(cache_dir))
        self._model = TTS_CLASS.from_pretrained(
            str(cache_dir),
            torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
        )
        if torch.cuda.is_available():
            self._model = self._model.to("cuda").eval()
        # Explicit attribute or fail loudly — never default to a guessed rate.
        resolve_sample_rate(self._model)
        print("[OmniVoice] Model ready.")

    def synthesize(self, text: str, ref_wav: Optional[Path], ref_text: str, lang: str) -> SynthesisResult:
        if self._model is None:
            raise RuntimeError("OmniVoiceRunner.load() was not called")
        import torch  # noqa: PLC0415

        kwargs = {"text": text, "language": lang, "return_tensors": "pt"}
        if ref_wav is not None:  # reference voice is optional for this model (M3)
            kwargs["prompt_audio_path"] = str(ref_wav)
            kwargs["prompt_text"] = ref_text or ""
        inputs = self._processor(**kwargs).to(self._model.device)
        with torch.inference_mode():
            output = self._model.generate(**inputs)

        rate = resolve_sample_rate(unwrap_audio(output), extra=getattr(self._model, "config", None))
        samples = to_waveform(unwrap_audio(output))
        validate_waveform(samples, rate)
        return SynthesisResult(samples=samples, sample_rate=rate)

    def unload(self) -> None:
        self._model = None
        self._processor = None
        release_gpu()
