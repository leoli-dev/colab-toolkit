"""OmniVoice runner (``k2-fsa/OmniVoice``).

k2-fsa publishes OmniVoice with sherpa-onnx style export plus a Transformers
fallback. This wrapper prefers the Transformers API and raises a clear error
when neither path is available; first real GPU verification happens in the
external Colab acceptance run (COLAB-01 §4.2).
"""

from __future__ import annotations

from pathlib import Path

from .base import SynthesisResult, TtsModelRunner, ensure_hf_snapshot, tensor_to_floats


class OmniVoiceRunner(TtsModelRunner):
    model_key = "omnivoice"
    HF_REPO = "k2-fsa/OmniVoice"

    def __init__(self) -> None:
        self._model = None
        self._processor = None
        self._sample_rate = 24000

    def load(self, cache_dir: Path) -> None:
        cache_dir = ensure_hf_snapshot(self.HF_REPO, Path(cache_dir))

        import torch  # noqa: PLC0415
        from transformers import AutoProcessor  # noqa: PLC0415

        try:
            from transformers import OmniVoiceForConditionalGeneration as TTS_CLASS  # noqa: PLC0415
        except ImportError as exc:
            raise RuntimeError(
                "transformers without OmniVoiceForConditionalGeneration; install a transformers "
                f"version shipping OmniVoice or a newer tokenizers ({exc})"
            ) from exc

        print(f"[OmniVoice] Loading weights from {cache_dir} ...")
        self._processor = AutoProcessor.from_pretrained(str(cache_dir))
        self._model = TTS_CLASS.from_pretrained(
            str(cache_dir),
            torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
        )
        if torch.cuda.is_available():
            self._model = self._model.to("cuda").eval()
        self._sample_rate = int(getattr(self._model.config, "output_sample_rate", 24000))
        print("[OmniVoice] Model ready.")

    def synthesize(self, text: str, ref_wav: Path, ref_text: str, lang: str) -> SynthesisResult:
        if self._model is None:
            raise RuntimeError("OmniVoiceRunner.load() was not called")
        import torch  # noqa: PLC0415

        inputs = self._processor(
            text=text,
            prompt_audio_path=str(ref_wav),
            prompt_text=ref_text or "",
            language=lang,
            return_tensors="pt",
        ).to(self._model.device)
        with torch.inference_mode():
            audio = self._model.generate(**inputs)
        return SynthesisResult(samples=tensor_to_floats(audio), sample_rate=self._sample_rate)

    def unload(self) -> None:
        self._model = None
        self._processor = None
