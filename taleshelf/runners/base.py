"""Runner abstraction for TaleShelf Colab batch TTS (plan COLAB-01 §2)."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional


@dataclass
class SynthesisResult:
    """Mono audio produced by one ``synthesize`` call.

    ``samples`` may be a list of floats, an ``array.array('f')`` or a numpy
    float32 array; all values must be in [-1, 1]. ``taleshelf.worker``
    normalizes any of these.
    """

    samples: Any
    sample_rate: int


class TtsModelRunner(ABC):
    """One independently loadable open TTS model.

    Lifecycle enforced by ``taleshelf.worker``: ``load()`` happens once per
    model per run (jobs are grouped by ``model_key``), ``synthesize()`` is
    called per text chunk, and ``unload()`` must free the model so GPU memory
    is available for the next model.
    """

    model_key: str = ""

    @abstractmethod
    def load(self, cache_dir: Path) -> None:
        """Prepare dependencies, download weights into ``cache_dir`` on first
        use only, and load the model onto the GPU."""

    @abstractmethod
    def synthesize(self, text: str, ref_wav: Path, ref_text: str, lang: str) -> SynthesisResult:
        """Synthesize ``text`` cloning the voice in ``ref_wav`` (``ref_text``
        is its transcript, ``lang`` like ``zh``/``en``)."""

    @abstractmethod
    def unload(self) -> None:
        """Drop all model references so ``release_gpu()`` can free VRAM."""


def tensor_to_floats(tensor: Any) -> Any:
    """Convert a torch tensor of shape [1, T] or [T] into flat float samples."""
    try:
        import numpy as np  # type: ignore[import-not-found]

        data = tensor.detach().to("cpu").float().numpy().reshape(-1)
        return np.ascontiguousarray(data, dtype=np.float32)
    except ImportError:  # pragma: no cover - torch implies numpy in practice
        return [float(x) for x in tensor.detach().to("cpu").float().reshape(-1).tolist()]


def ensure_git_repo(url: str, dest: Path, recursive: bool = False) -> Path:
    """Shallow-clone ``url`` into ``dest`` when missing; returns ``dest``."""
    import subprocess

    dest = Path(dest)
    if (dest / ".git").is_dir():
        return dest
    if dest.exists() and any(dest.iterdir()):
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    cmd = ["git", "clone", "--depth", "1"]
    if recursive:
        cmd.append("--recursive")
    cmd.extend([url, str(dest)])
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(f"git clone {url} failed: {proc.stderr[-2000:]}")
    return dest


def ensure_hf_snapshot(repo_id: str, cache_dir: Path) -> Path:
    """Download a HuggingFace repo into ``cache_dir`` unless already populated.

    Honors a Colab Secrets ``HF_TOKEN`` when present (gated models); never
    hardcodes credentials.
    """
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    if any(p for p in cache_dir.iterdir() if not p.name.startswith(".")):
        return cache_dir  # weights already cached from a previous run

    from huggingface_hub import snapshot_download

    token: Optional[str] = None
    try:
        from google.colab import userdata  # type: ignore[import-not-found]

        token = userdata.get("HF_TOKEN")
    except Exception:
        token = None
    snapshot_download(repo_id=repo_id, local_dir=str(cache_dir), token=token)
    return cache_dir


def pip_install(specs: list[str]) -> None:
    """Install packages with the current interpreter, streaming only errors."""
    import subprocess
    import sys

    proc = subprocess.Popen(
        [sys.executable, "-m", "pip", "install", *specs],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
    )
    tail: list[str] = []
    assert proc.stdout is not None
    for line in proc.stdout:
        tail.append(line)
        if len(tail) > 40:
            tail.pop(0)
        if "ERROR" in line or "Successfully installed" in line:
            print(line, end="")
    if proc.wait() != 0:
        print("".join(tail))
        raise RuntimeError(f"pip install failed for: {specs}")
