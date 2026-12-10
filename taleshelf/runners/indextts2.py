"""IndexTTS 2.5 runner (``IndexTeam/IndexTTS-2.5``).

Zero-shot cloning with a prompt WAV + prompt transcript via the IndexTTS
``infer_text`` API. First real GPU verification happens in the external Colab
acceptance run (COLAB-01 §4.2); if the upstream API surface moved, this module
fails loudly with a clear message instead of silently misbehaving.
"""

from __future__ import annotations

from pathlib import Path

from .base import SynthesisResult, TtsModelRunner, ensure_git_repo, ensure_hf_snapshot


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
        import subprocess
        import sys

        req = self.work_dir / "requirements.txt"
        if req.is_file():
            proc = subprocess.run(
                [sys.executable, "-m", "pip", "install", "-r", str(req)],
                capture_output=True,
                text=True,
            )
            if proc.returncode != 0:
                print(proc.stdout[-4000:])
                raise RuntimeError(f"pip install failed for IndexTTS requirements (exit {proc.returncode})")
        if str(self.work_dir) not in sys.path:
            sys.path.insert(0, str(self.work_dir))
        self._env_ready = True

    def load(self, cache_dir: Path) -> None:
        ensure_git_repo(self.REPO_URL, self.work_dir)
        self._install_once()
        cache_dir = ensure_hf_snapshot(self.HF_REPO, Path(cache_dir))

        from indextts.infer import IndexTTS  # noqa: PLC0415

        print(f"[IndexTTS2] Loading weights from {cache_dir} ...")
        cfg_candidates = sorted(cache_dir.rglob("*.yaml"))
        cfg_path = str(cfg_candidates[0]) if cfg_candidates else str(cache_dir / "conf.yaml")
        self._model = IndexTTS(model_dir=str(cache_dir), cfg_path=cfg_path)
        print("[IndexTTS2] Model ready.")

    def synthesize(self, text: str, ref_wav: Path, ref_text: str, lang: str) -> SynthesisResult:
        if self._model is None:
            raise RuntimeError("IndexTts2Runner.load() was not called")
        result = self._model.infer_text(
            text=text,
            spk_prompt_wav=str(ref_wav),
            prompt_text=ref_text or "",
        )
        # Upstream returns either (audio, sample_rate) or a rendered file path.
        if isinstance(result, tuple) and len(result) == 2:
            audio, sample_rate = result
        else:
            import soundfile as sf  # noqa: PLC0415

            audio, sample_rate = sf.read(str(result), dtype="float32")
        return SynthesisResult(samples=audio, sample_rate=int(sample_rate))

    def unload(self) -> None:
        self._model = None
