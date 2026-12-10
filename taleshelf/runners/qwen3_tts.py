"""Qwen3-TTS runner (``Qwen/Qwen3-TTS-12Hz-0.6B-Base``, canonical key ``qwen3-tts``).

Transformers-style wrapper: weights are cached on Drive, then generated with
the Qwen3-TTS processor/model API. First real GPU verification happens in the
external Colab acceptance run (COLAB-01 §4.2); the wrapper raises a clear
error if the upstream API surface differs from what is implemented here.
"""

from __future__ import annotations

from pathlib import Path

from .base import SynthesisResult, TtsModelRunner, ensure_hf_snapshot, tensor_to_floats


class Qwen3TtsRunner(TtsModelRunner):
    model_key = "qwen3-tts"
    HF_REPO = "Qwen/Qwen3-TTS-12Hz-0.6B-Base"

    def __init__(self) -> None:
        self._model = None
        self._processor = None
        self._sample_rate = 24000

    def load(self, cache_dir: Path) -> None:
        cache_dir = ensure_hf_snapshot(self.HF_REPO, Path(cache_dir))

        import torch  # noqa: PLC0415
        from transformers import AutoProcessor  # noqa: PLC0415

        try:
            from transformers import Qwen3TTSForConditionalGeneration as TTS_CLASS  # noqa: PLC0415
        except ImportError as exc:
            raise RuntimeError(
                "transformers without Qwen3TTSForConditionalGeneration; upgrade transformers "
                f"to a version shipping Qwen3-TTS ({exc})"
            ) from exc

        print(f"[Qwen3-TTS] Loading weights from {cache_dir} ...")
        self._processor = AutoProcessor.from_pretrained(str(cache_dir))
        self._model = TTS_CLASS.from_pretrained(
            str(cache_dir),
            torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
        )
        if torch.cuda.is_available():
            self._model = self._model.to("cuda").eval()
        self._sample_rate = int(getattr(self._model.config, "output_sample_rate", 24000))
        print("[Qwen3-TTS] Model ready.")

    def synthesize(self, text: str, ref_wav: Path, ref_text: str, lang: str) -> SynthesisResult:
        if self._model is None:
            raise RuntimeError("Qwen3TtsRunner.load() was not called")
        import torch  # noqa: PLC0415

        inputs = self._processor(
            text=text,
            reference_audio_path=str(ref_wav),
            reference_text=ref_text or "",
            language=lang,
            return_tensors="pt",
        ).to(self._model.device)
        with torch.inference_mode():
            audio = self._model.generate(**inputs)
        if hasattr(audio, "sample_rate") and audio.sample_rate:
            self._sample_rate = int(audio.sample_rate)
        return SynthesisResult(samples=tensor_to_floats(audio), sample_rate=self._sample_rate)

    def unload(self) -> None:
        self._model = None
        self._processor = None
