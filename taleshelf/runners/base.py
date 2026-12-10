"""Runner abstraction for TaleShelf Colab batch TTS (plan COLAB-01).

Beyond the abstract ``TtsModelRunner`` lifecycle, this module holds the shared
runtime guards every runner must respect (review M5):

* ``validate_waveform()`` — hard checks on sample rate, NaN/Inf, peak
  amplitude, so broken model output can never silently become audio;
* ``tensor_to_floats()`` / ``to_waveform()`` — reject non-floating-point
  tensors (discrete token IDs) and downmix ``[C, T]`` instead of concatenating
  channels;
* ``ensure_hf_snapshot()`` — resume-safe Drive weight cache guarded by a
  ``.snapshot_complete`` marker (review M2);
* ``install_filtered_requirements()`` — the Colab Python 3.13 dependency
  filter verified for CosyVoice 3, reused by other runners (review m6).
"""

from __future__ import annotations

import gc
import math
from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

# Runtime waveform guards (review M5).
MIN_SAMPLE_RATE = 8000
MAX_SAMPLE_RATE = 192000
MIN_PEAK_AMPLITUDE = 1e-5
MAX_PEAK_AMPLITUDE = 2.0

SNAPSHOT_COMPLETE_MARKER = ".snapshot_complete"

# Colab Python 3.13 dependency filtering verified on real hardware (QA-01).
DEFAULT_SKIP_PREFIXES: Tuple[str, ...] = (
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
DEFAULT_REPLACE_EXACT: Dict[str, str] = {
    "openai-whisper==": "openai-whisper",
    "onnx==": "onnx",
    "onnxruntime-gpu==": "onnxruntime-gpu",
    "lightning==": "lightning",
    "pyworld==": "pyworld-prebuilt",
    "gradio==": "gradio>=5.23,<6.0",
}


@dataclass
class SynthesisResult:
    """Mono audio produced by one ``synthesize`` call.

    ``samples`` may be a list of floats, an ``array.array('f')`` or a numpy
    float32 array; all values must be finite and within roughly [-1, 1].
    ``taleshelf.worker`` and ``validate_waveform()`` enforce this before any
    audio is encoded or a ``.done.json`` is written.
    """

    samples: Any
    sample_rate: int


class TtsModelRunner(ABC):
    """One independently loadable open TTS model.

    Lifecycle enforced by ``taleshelf.worker``: ``load()`` happens once per
    model per run (jobs are grouped globally by ``model_key`` across all
    batches), ``synthesize()`` is called per text chunk, and ``unload()`` must
    free the model — including its own GPU memory — so the next model can load.

    ``ref_wav`` is ``None`` for models with ``requires_reference_voice=false``
    (``qwen3-tts``, ``omnivoice`` per TTS-17 §2); the reference-voice models
    (``cosyvoice3``, ``voxcpm2``, ``indextts2``) must raise when given ``None``.
    """

    model_key: str = ""

    @abstractmethod
    def load(self, cache_dir: Path) -> None:
        """Prepare dependencies, download weights into ``cache_dir`` on first
        use only, and load the model onto the GPU."""

    @abstractmethod
    def synthesize(self, text: str, ref_wav: Optional[Path], ref_text: str, lang: str) -> SynthesisResult:
        """Synthesize ``text`` cloning the voice in ``ref_wav`` (``ref_text``
        is its transcript, ``lang`` like ``zh``/``en``)."""

    @abstractmethod
    def unload(self) -> None:
        """Drop all model references and release GPU memory."""


def release_gpu() -> None:
    """Drop Python references and free cached CUDA memory (no-op off GPU)."""
    gc.collect()
    try:
        import torch  # type: ignore[import-not-found]
    except ImportError:
        return
    try:
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:  # pragma: no cover - defensive
        pass


def tensor_to_floats(tensor: Any) -> Any:
    """Convert a torch waveform tensor into flat float32 samples.

    Hard rejections (review M5): non-floating-point tensors (int64 audio token
    IDs must never be silently clipped into full-scale noise) and rank > 2.
    ``[C, T]`` tensors with C > 1 are downmixed by averaging channels — never
    flattened/concatenated, which would corrupt timing.
    """
    is_floating = getattr(tensor, "is_floating_point", None)
    if callable(is_floating) and not is_floating():
        dtype = getattr(tensor, "dtype", "?")
        raise TypeError(
            f"expected a floating-point waveform tensor, got dtype={dtype}; "
            "discrete token/int audio is rejected instead of clipped into noise"
        )
    if not hasattr(tensor, "detach"):
        raise TypeError("tensor_to_floats() expects a torch tensor; use to_waveform() for arrays/lists")
    data = tensor.detach().to("cpu").float().numpy()
    if data.ndim == 2:
        if data.shape[0] > 1:
            data = data.mean(axis=0)  # downmix stereo/multi-channel
    elif data.ndim != 1:
        raise ValueError(f"expected a 1-D waveform (or [C, T]), got shape {tuple(data.shape)}")
    data = data.reshape(-1)
    try:
        import numpy as np  # type: ignore[import-not-found]

        return np.ascontiguousarray(data, dtype=np.float32)
    except ImportError:  # pragma: no cover - torch implies numpy in practice
        return [float(x) for x in data.tolist()]


def to_waveform(audio: Any) -> Any:
    """Normalize a runner output (tensor / ndarray / list / array) to samples."""
    if hasattr(audio, "detach"):
        return tensor_to_floats(audio)
    return audio


SAMPLE_RATE_ATTRS = ("tts_sample_rate", "sample_rate", "output_sample_rate")


def resolve_sample_rate(model: Any, extra: Any = None) -> int:
    """Find an explicit sample-rate attribute on the model/output/config.

    Raises instead of returning a default: a silently guessed rate would
    change pitch/speed and corrupt ``duration_ms`` (review M5).
    """
    for obj in (model, extra, getattr(model, "config", None)):
        if obj is None:
            continue
        for attr in SAMPLE_RATE_ATTRS:
            value = getattr(obj, attr, None)
            if isinstance(value, bool):
                continue
            if isinstance(value, (int, float)) and value > 0:
                return int(value)
    raise RuntimeError(
        "model exposes no explicit sample-rate attribute "
        f"({SAMPLE_RATE_ATTRS}); refusing to guess a rate that would change pitch/speed"
    )


def unwrap_audio(audio: Any) -> Any:
    """Unwrap single-value containers; anything else goes to to_waveform()."""
    if isinstance(audio, tuple) and len(audio) == 1:
        return audio[0]
    return audio


def validate_waveform(samples: Any, sample_rate: Any) -> int:
    """Hard runtime guard so broken model output never reaches ``.done.json``.

    Checks (all violations raise ``ValueError``):

    * ``sample_rate`` is an int within ``[8000, 192000]``;
    * every sample is finite (no ``NaN``/``Inf``);
    * the buffer is non-empty;
    * peak ``|amplitude|`` lies in ``(1e-5, 2.0]`` — this rejects both
      all-zero silence for non-empty text and unnormalized integer/token-scale
      data such as int16-magnitude values (±32767).

    Returns the validated sample rate as ``int``.
    """
    try:
        rate = int(sample_rate)
    except (TypeError, ValueError):
        raise ValueError(f"sample_rate is not an integer: {sample_rate!r}") from None
    if not (MIN_SAMPLE_RATE <= rate <= MAX_SAMPLE_RATE):
        raise ValueError(
            f"sample rate {rate} outside [{MIN_SAMPLE_RATE}, {MAX_SAMPLE_RATE}]; refusing to guess a rate that would change pitch/speed"
        )

    peak = 0.0
    count = 0
    try:
        import numpy as np  # type: ignore[import-not-found]

        arr = np.asarray(samples, dtype=np.float32).reshape(-1)
        count = int(arr.size)
        if count == 0:
            raise ValueError("audio buffer is empty")
        if not bool(np.isfinite(arr).all()):
            raise ValueError("audio contains NaN/Inf samples")
        peak = float(np.abs(arr).max())
    except ImportError:
        for value in samples:
            item = float(value)
            if not math.isfinite(item):
                raise ValueError("audio contains NaN/Inf samples") from None
            magnitude = abs(item)
            if magnitude > peak:
                peak = magnitude
            count += 1
        if count == 0:
            raise ValueError("audio buffer is empty")

    if peak <= MIN_PEAK_AMPLITUDE:
        raise ValueError(
            f"audio is silent (peak {peak:g} <= {MIN_PEAK_AMPLITUDE:g}); refusing to deliver silence for non-empty text"
        )
    if peak > MAX_PEAK_AMPLITUDE:
        raise ValueError(
            f"peak amplitude {peak:g} > {MAX_PEAK_AMPLITUDE:g}; unnormalized/tensor-scale data (e.g. int16 tokens) is rejected"
        )
    return rate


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


def ensure_hf_snapshot(
    repo_id: str,
    cache_dir: Path,
    downloader: Optional[Callable[[], Any]] = None,
) -> Path:
    """Download a HuggingFace repo into ``cache_dir`` resume-safely.

    The cache is only considered complete when the ``.snapshot_complete``
    marker exists (written after ``snapshot_download()`` returns). A partial
    cache from an interrupted run therefore re-enters ``snapshot_download()``,
    which resumes and verifies instead of poisoning the cache forever
    (review M2). Honors a Colab Secrets ``HF_TOKEN`` for gated models; never
    hardcodes credentials. ``downloader`` is injectable for tests.
    """
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    marker = cache_dir / SNAPSHOT_COMPLETE_MARKER
    if marker.is_file():
        return cache_dir

    if downloader is None:
        from huggingface_hub import snapshot_download

        token: Optional[str] = None
        try:
            from google.colab import userdata  # type: ignore[import-not-found]

            token = userdata.get("HF_TOKEN")
        except Exception:
            token = None

        def downloader() -> Any:  # noqa: F811 - default implementation
            return snapshot_download(repo_id=repo_id, local_dir=str(cache_dir), token=token)

    downloader()
    marker.write_text(f"repo_id={repo_id}\n", encoding="utf-8")
    return cache_dir


def install_filtered_requirements(
    req_file: Path,
    skip_prefixes: Sequence[str] = DEFAULT_SKIP_PREFIXES,
    replace_exact: Optional[Dict[str, str]] = None,
    tmp_path: str = "/tmp/taleshelf_requirements.txt",
) -> None:
    """Filter an upstream ``requirements.txt`` for Colab Python 3.13 and install.

    Uses the dependency filter verified on real Colab T4 hardware for
    CosyVoice 3 (skip preinstalled/incompatible pins, replace bad exact pins);
    other runners reuse it (review m6).
    """
    import subprocess
    import sys

    replace_exact = replace_exact if replace_exact is not None else DEFAULT_REPLACE_EXACT
    req_file = Path(req_file)
    if not req_file.is_file():
        raise FileNotFoundError(f"requirements file not found: {req_file}")
    filtered: List[str] = []
    for line in req_file.read_text(encoding="utf-8").splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("--extra-index-url") or stripped.startswith(tuple(skip_prefixes)):
            continue
        replaced = next((v for k, v in replace_exact.items() if stripped.startswith(k)), None)
        filtered.append(replaced or stripped)
    tmp_req = Path(tmp_path)
    tmp_req.write_text("\n".join(filtered) + "\n", encoding="utf-8")
    proc = subprocess.run(
        [sys.executable, "-m", "pip", "install", "-r", str(tmp_req)],
        capture_output=True,
        text=True,
    )
    if proc.returncode != 0:
        print(proc.stdout[-4000:])
        raise RuntimeError(f"pip install failed for {req_file} (exit {proc.returncode})")


def pip_install(specs: List[str]) -> None:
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
    tail: List[str] = []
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
