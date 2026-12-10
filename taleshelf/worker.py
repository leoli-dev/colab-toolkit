"""TaleShelf batch TTS worker for Google Colab + Google Drive exchange.

Protocol: TaleShelf ``TTS-18`` v1 (see colab-toolkit plan COLAB-01).

Pipeline
--------
1. Scan ``<workspace>/batches/*/READY.json`` (a batch is only visible to this
   worker after the TaleShelf server finished uploading every file).
2. Read ``manifest.json`` and reject anything whose ``protocol_version`` is
   not ``1``.
3. Skip jobs whose ``outbox/section_<job_id>.done.json`` (plus MP3) already
   exists, so an interrupted Colab run resumes exactly at the next section.
4. Group pending jobs by ``model_key``: every TTS model is loaded into GPU
   memory once, all of its sections are synthesized, then the model is fully
   unloaded (``unload()`` + ``gc.collect()`` + ``torch.cuda.empty_cache()``)
   before the next model loads.
5. Each section's chunks are synthesized, joined with a short natural silence
   gap, encoded to MP3 with ``ffmpeg``, and written to ``outbox/`` atomically
   (``.tmp_*`` file -> ``fsync`` -> ``rename`` for the MP3 first, then the
   ``.done.json`` manifest).
6. ``progress.json`` heartbeat is refreshed after every chunk and every
   section.
7. When everything finished successfully (or no batch is pending and
   ``AUTO_SHUTDOWN`` is enabled) the Drive buffers are flushed and
   ``google.colab.runtime.unassign()`` releases the instance. On errors the
   runtime is kept alive by default so the traceback can be inspected; set
   ``destroy_on_error`` (Colab form switch ``DESTROY_ON_ERROR``) to destroy
   anyway.
"""

from __future__ import annotations

import array
import gc
import hashlib
import json
import math
import os
import subprocess
import sys
import time
import traceback
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple

# --- protocol constants (must stay aligned with TaleShelf TTS-18 v1) ---------

PROTOCOL_VERSION = 1
INTER_CHUNK_SILENCE_MS = 300
EDGE_FADE_MS = 15
DEFAULT_MP3_BITRATE = "192k"

# Injectable hooks ------------------------------------------------------------

RunnerFactory = Callable[[str], object]
Mp3Encoder = Callable[[bytes, int, str], bytes]  # (pcm16_le_bytes, sample_rate, bitrate) -> mp3 bytes
ShutdownHook = Callable[[], None]
LogFn = Callable[[str], None]


class ProtocolVersionError(RuntimeError):
    """Raised when a manifest declares an unsupported protocol_version."""


class ManifestError(RuntimeError):
    """Raised when a manifest or job entry is structurally invalid."""


@dataclass
class WorkerConfig:
    """Everything the worker needs to know about its environment."""

    batches_dir: Path
    """Directory containing ``<batch_id>/`` sub folders (``.../TaleShelf/batches``)."""

    models_cache_dir: Path
    """Drive-backed model weight cache root (``.../ColabWorkspace/models``)."""

    mp3_bitrate: str = DEFAULT_MP3_BITRATE
    auto_shutdown: bool = True
    destroy_on_error: bool = False
    ffmpeg_bin: str = "ffmpeg"
    shutdown_delay_s: float = 3.0


# --- small helpers -----------------------------------------------------------


def _now_ms() -> int:
    return int(time.time() * 1000)


def _fsync_dir(directory: Path) -> None:
    fd = os.open(str(directory), os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def atomic_write_bytes(dest: Path, data: bytes, tmp_name: Optional[str] = None) -> None:
    """Write ``data`` to ``dest`` atomically via a ``.tmp_`` sibling + fsync + rename."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.parent / (tmp_name or f".tmp_{dest.name}")
    with open(tmp, "wb") as handle:
        handle.write(data)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(tmp, dest)
    _fsync_dir(dest.parent)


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


# --- audio assembly (numpy-free core; numpy fast path when available) --------


def _to_f32(samples) -> array.array:
    """Normalize runner output (list / ndarray / array) to a flat array('f')."""
    if isinstance(samples, array.array):
        if samples.typecode != "f":
            return array.array("f", [float(x) for x in samples])
        return samples
    out = array.array("f")
    try:
        out.extend(samples)  # works for lists and numpy arrays
    except TypeError:
        out = array.array("f", [float(x) for x in samples])
    return out


def _fade_edges(audio: array.array, sample_rate: int) -> None:
    """Apply a short raised-cosine fade in/out so chunk joins sound natural."""
    fade = min(int(sample_rate * EDGE_FADE_MS / 1000.0), len(audio) // 2)
    if fade <= 0:
        return
    for i in range(fade):
        weight = 0.5 * (1.0 - math.cos(math.pi * i / fade))
        audio[i] *= weight
        audio[len(audio) - 1 - i] *= weight


def _to_pcm16(audio: array.array) -> bytes:
    """Convert float samples in [-1, 1] to little-endian 16-bit PCM bytes."""
    try:
        import numpy as np  # type: ignore[import-not-found]
    except ImportError:
        np = None
    if np is not None:
        arr = np.frombuffer(audio.tobytes(), dtype=np.float32)
        clamped = np.clip(arr * 32767.0, -32768.0, 32767.0)
        return clamped.astype("<i2").tobytes()
    out = array.array("h")
    for value in audio:
        scaled = int(round(value * 32767.0))
        if scaled > 32767:
            scaled = 32767
        elif scaled < -32768:
            scaled = -32768
        out.append(scaled)
    return out.tobytes()


def ffmpeg_encode_mp3(pcm16_le: bytes, sample_rate: int, bitrate: str, ffmpeg_bin: str = "ffmpeg") -> bytes:
    """Encode raw little-endian 16-bit mono PCM into MP3 bytes using ffmpeg."""
    cmd = [
        ffmpeg_bin,
        "-hide_banner",
        "-loglevel",
        "error",
        "-f",
        "s16le",
        "-ar",
        str(sample_rate),
        "-ac",
        "1",
        "-i",
        "pipe:0",
        "-codec:a",
        "libmp3lame",
        "-b:a",
        bitrate,
        "-f",
        "mp3",
        "pipe:1",
    ]
    proc = subprocess.run(cmd, input=pcm16_le, capture_output=True)
    if proc.returncode != 0:
        detail = proc.stderr.decode("utf-8", "replace")[:2000]
        raise RuntimeError(f"ffmpeg MP3 encoding failed (exit {proc.returncode}): {detail}")
    return proc.stdout


# --- batch discovery & manifest validation -----------------------------------


def load_manifest(batch_dir: Path) -> dict:
    """Read and validate ``manifest.json`` for one batch directory."""
    manifest_path = batch_dir / "manifest.json"
    if not manifest_path.is_file():
        raise ManifestError(f"manifest.json missing in {batch_dir}")
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ManifestError(f"manifest.json is not valid JSON in {batch_dir}: {exc}") from exc
    if not isinstance(manifest, dict):
        raise ManifestError(f"manifest.json must be a JSON object in {batch_dir}")
    version = manifest.get("protocol_version")
    if version != PROTOCOL_VERSION:
        raise ProtocolVersionError(
            f"unsupported protocol_version {version!r} in {batch_dir} (worker supports {PROTOCOL_VERSION})"
        )
    if not isinstance(manifest.get("jobs"), list):
        raise ManifestError(f"manifest.json in {batch_dir} has no 'jobs' array")
    if not manifest.get("batch_id"):
        raise ManifestError(f"manifest.json in {batch_dir} has no 'batch_id'")
    return manifest


def scan_batches(batches_dir: Path, log: LogFn = print) -> List[Tuple[Path, Optional[dict], Optional[str]]]:
    """Return ``[(batch_dir, manifest_or_None, scan_error_or_None)]`` sorted by ``created_at_ms``.

    Only directories carrying a ``READY.json`` marker are considered (the
    server writes it last, so the worker never sees half-uploaded batches).
    """
    entries: List[Tuple[int, int, Path, Optional[dict], Optional[str]]] = []
    batches_dir = Path(batches_dir)
    if not batches_dir.is_dir():
        log(f"[Scan] Batches directory does not exist yet: {batches_dir}")
        return []
    order = 0
    for child in sorted(batches_dir.iterdir()):
        if not child.is_dir() or not (child / "READY.json").is_file():
            continue
        order += 1
        try:
            manifest = load_manifest(child)
            created = manifest.get("created_at_ms")
            entries.append((created if isinstance(created, (int, float)) else 0, order, child, manifest, None))
        except (ManifestError, ProtocolVersionError, OSError) as exc:
            log(f"[Scan] Skipping batch '{child.name}': {exc}")
            entries.append((0, order, child, None, str(exc)))
    entries.sort(key=lambda item: (item[0], item[1]))
    return [(path, manifest, error) for _, _, path, manifest, error in entries]


def done_path(batch_dir: Path, job_id: str) -> Path:
    return Path(batch_dir) / "outbox" / f"section_{job_id}.done.json"


def mp3_path(batch_dir: Path, job_id: str) -> Path:
    return Path(batch_dir) / "outbox" / f"section_{job_id}.mp3"


def pending_jobs(manifest: dict, batch_dir: Path, log: LogFn = print) -> List[dict]:
    """Jobs whose ``outbox/section_<job_id>.done.json`` + MP3 do not exist yet."""
    pending: List[dict] = []
    for job in manifest["jobs"]:
        job_id = job.get("job_id")
        if not job_id:
            log(f"[Scan] Batch {manifest.get('batch_id')}: job without 'job_id' skipped: {job}")
            continue
        if done_path(batch_dir, job_id).is_file() and mp3_path(batch_dir, job_id).is_file():
            log(f"[Scan] Job {job_id} already has a .done.json + MP3; skipping (resume support).")
            continue
        pending.append(job)
    return pending


# --- progress heartbeat -------------------------------------------------------


def write_progress(
    batch_dir: Path,
    status: str,
    active_model: Optional[str] = None,
    current_job_id: Optional[str] = None,
    chunk_done: int = 0,
    chunk_total: int = 0,
) -> None:
    """Atomically refresh ``progress.json`` (TTS-18 heartbeat contract)."""
    payload = {
        "status": status,
        "active_model": active_model,
        "current_job_id": current_job_id,
        "chunk_done": chunk_done,
        "chunk_total": chunk_total,
        "updated_at_ms": _now_ms(),
    }
    data = json.dumps(payload, ensure_ascii=False, indent=2).encode("utf-8")
    atomic_write_bytes(Path(batch_dir) / "progress.json", data, tmp_name=".tmp_progress.json")


# --- section synthesis --------------------------------------------------------


def synthesize_job(
    runner,
    job: dict,
    manifest: dict,
    batch_dir: Path,
    cfg: WorkerConfig,
    mp3_encoder: Mp3Encoder,
    on_chunk_done: Optional[Callable[[int, int], None]] = None,
) -> dict:
    """Synthesize one section, encode MP3, atomically write outbox, return done payload."""
    batch_dir = Path(batch_dir)
    job_id = job["job_id"]
    chunks = sorted(job.get("chunks") or [], key=lambda c: c.get("index", 0))
    if not chunks:
        raise ManifestError(f"job {job_id}: 'chunks' is empty")

    ref_sha = job.get("ref_sha256")
    ref_entry = (manifest.get("reference_voices") or {}).get(ref_sha) if ref_sha else None
    if ref_entry is None:
        raise ManifestError(f"job {job_id}: ref_sha256 {ref_sha!r} not found in manifest reference_voices")
    ref_wav = batch_dir / ref_entry["rel_path"]
    if not ref_wav.is_file():
        raise FileNotFoundError(f"job {job_id}: reference WAV missing on Drive: {ref_wav}")
    ref_text = ref_entry.get("transcript", "") or ""
    language = job.get("language") or ref_entry.get("language") or "zh"

    chunk_audios: List[array.array] = []
    sample_rate: Optional[int] = None
    for index, chunk in enumerate(chunks, start=1):
        text = chunk.get("text", "")
        result = runner.synthesize(text, ref_wav, ref_text, language)
        chunk_rate = int(getattr(result, "sample_rate", 0) or 0)
        if chunk_rate <= 0:
            raise RuntimeError(f"job {job_id} chunk {index}: runner returned invalid sample_rate")
        if sample_rate is None:
            sample_rate = chunk_rate
        elif chunk_rate != sample_rate:
            raise RuntimeError(
                f"job {job_id}: sample rate changed mid-section ({sample_rate} -> {chunk_rate})"
            )
        audio = _to_f32(getattr(result, "samples", result))
        if not len(audio):
            raise RuntimeError(f"job {job_id} chunk {index}: runner returned empty audio")
        _fade_edges(audio, sample_rate)
        chunk_audios.append(audio)
        if on_chunk_done is not None:
            on_chunk_done(index, len(chunks))

    assert sample_rate is not None
    gap_samples = int(sample_rate * INTER_CHUNK_SILENCE_MS / 1000)
    silence = array.array("f", bytes(4 * gap_samples))
    merged = array.array("f")
    for position, audio in enumerate(chunk_audios):
        if position:
            merged.extend(silence)
        merged.extend(audio)

    pcm16 = _to_pcm16(merged)
    mp3_bytes = mp3_encoder(pcm16, sample_rate, cfg.mp3_bitrate)
    if not mp3_bytes:
        raise RuntimeError(f"job {job_id}: encoder produced empty MP3")

    # chunk_durations_ms includes the trailing inter-chunk silence for every
    # chunk except the last, so sum(chunk_durations_ms) ~= duration_ms and the
    # TaleShelf server can build an exact chunk timeline.
    chunk_durations_ms = []
    last = len(chunk_audios) - 1
    for position, audio in enumerate(chunk_audios):
        ms = int(round(len(audio) / sample_rate * 1000))
        if position < last:
            ms += INTER_CHUNK_SILENCE_MS
        chunk_durations_ms.append(ms)
    duration_ms = int(round(len(merged) / sample_rate * 1000))

    outbox = batch_dir / "outbox"
    atomic_write_bytes(outbox / f"section_{job_id}.mp3", mp3_bytes, tmp_name=f".tmp_{job_id}.mp3")
    done_payload = {
        "job_id": job_id,
        "sha256": hashlib.sha256(mp3_bytes).hexdigest(),
        "byte_size": len(mp3_bytes),
        "duration_ms": duration_ms,
        "chunk_durations_ms": chunk_durations_ms,
    }
    atomic_write_bytes(
        outbox / f"section_{job_id}.done.json",
        json.dumps(done_payload, ensure_ascii=False, indent=2).encode("utf-8"),
        tmp_name=f".tmp_{job_id}.done.json",
    )
    return done_payload


# --- batch / model scheduling -------------------------------------------------


def default_runner_factory(model_key: str):
    """Instantiate the runner registered for ``model_key`` (lazy import)."""
    try:
        from taleshelf.runners import build_runner
    except ImportError:  # pragma: no cover - direct script usage
        from runners import build_runner  # type: ignore[no-redef]
    return build_runner(model_key)


def process_batch(
    batch_dir: Path,
    manifest: dict,
    cfg: WorkerConfig,
    runner_factory: RunnerFactory,
    mp3_encoder: Mp3Encoder,
    log: LogFn = print,
) -> dict:
    """Run all pending jobs of one batch, grouped by ``model_key``."""
    batch_dir = Path(batch_dir)
    batch_id = manifest.get("batch_id", batch_dir.name)
    write_progress(batch_dir, "running")

    jobs = pending_jobs(manifest, batch_dir, log)
    if not jobs:
        log(f"[Batch {batch_id}] Nothing pending; all sections already delivered.")
        write_progress(batch_dir, "completed")
        return {"batch_id": batch_id, "completed": [], "failed": [], "models_loaded": []}

    groups: Dict[str, List[dict]] = {}
    for job in jobs:
        model_key = job.get("model_key") or ""
        groups.setdefault(model_key, []).append(job)

    completed: List[str] = []
    failed: List[dict] = []
    models_loaded: List[str] = []

    for model_key, model_jobs in groups.items():
        log(f"[Batch {batch_id}] Model '{model_key}': {len(model_jobs)} section(s) pending.")
        try:
            runner = runner_factory(model_key)
            runner.load(Path(cfg.models_cache_dir) / model_key)
        except Exception as exc:
            log(f"[Batch {batch_id}] FATAL for model '{model_key}': {exc}")
            traceback.print_exc()
            for job in model_jobs:
                failed.append({"job_id": job.get("job_id"), "model_key": model_key, "error": f"model load failed: {exc}"})
            continue
        models_loaded.append(model_key)
        write_progress(batch_dir, "running", active_model=model_key)

        for job in model_jobs:
            job_id = job.get("job_id", "<unknown>")
            chunk_total = len(job.get("chunks") or [])
            try:
                write_progress(
                    batch_dir,
                    "running",
                    active_model=model_key,
                    current_job_id=job_id,
                    chunk_done=0,
                    chunk_total=chunk_total,
                )

                def _heartbeat(done_index: int, total: int, _job_id=job_id, _model=model_key) -> None:
                    write_progress(
                        batch_dir,
                        "running",
                        active_model=_model,
                        current_job_id=_job_id,
                        chunk_done=done_index,
                        chunk_total=total,
                    )

                payload = synthesize_job(runner, job, manifest, batch_dir, cfg, mp3_encoder, _heartbeat)
                completed.append(job_id)
                log(
                    f"[Batch {batch_id}] Section {job_id} delivered "
                    f"({payload['duration_ms']} ms, {payload['byte_size']} bytes)."
                )
            except Exception as exc:
                log(f"[Batch {batch_id}] Section {job_id} FAILED: {exc}")
                traceback.print_exc()
                failed.append({"job_id": job_id, "model_key": model_key, "error": str(exc)})
            finally:
                release_gpu()

        try:
            runner.unload()
        except Exception as exc:
            log(f"[Batch {batch_id}] unload() for '{model_key}' raised: {exc}")
        release_gpu()
        log(f"[Batch {batch_id}] Model '{model_key}' unloaded; GPU memory released.")

    status = "failed" if failed else "completed"
    write_progress(batch_dir, status)
    return {"batch_id": batch_id, "completed": completed, "failed": failed, "models_loaded": models_loaded}


# --- shutdown / auto-destroy ---------------------------------------------------


def _flush_drive_buffers() -> None:
    """Best-effort flush of OS/Drive write buffers before destroying the runtime."""
    try:
        os.sync()
    except (AttributeError, OSError):
        pass


def default_shutdown_hook(cfg: WorkerConfig, log: LogFn = print) -> ShutdownHook:
    def shutdown() -> None:
        _flush_drive_buffers()
        sys.stdout.flush()
        sys.stderr.flush()
        try:
            from common.colab_utils import unassign_runtime
        except ImportError:
            log("[Cleanup] common.colab_utils not importable; skipping runtime.unassign().")
            return
        unassign_runtime(delay_seconds=cfg.shutdown_delay_s)

    return shutdown


def apply_shutdown_policy(summary: dict, cfg: WorkerConfig, shutdown: ShutdownHook, log: LogFn = print) -> bool:
    """Decide whether to destroy the runtime; returns True when shutdown ran."""
    had_errors = bool(summary.get("jobs_failed") or summary.get("batch_errors") or summary.get("fatal_error"))
    if not had_errors:
        if cfg.auto_shutdown:
            log("[Worker] All sections delivered; flushing Drive and releasing the Colab runtime.")
            shutdown()
            return True
        log("[Worker] AUTO_SHUTDOWN disabled; keeping the runtime alive.")
        return False
    if cfg.destroy_on_error:
        log("[Worker] Errors present but DESTROY_ON_ERROR is enabled; releasing the Colab runtime.")
        shutdown()
        return True
    log("[Worker] Errors present; keeping the runtime alive for inspection "
        "(re-run the cell to resume pending sections, or set DESTROY_ON_ERROR=true to destroy anyway).")
    return False


# --- top-level entrypoint ------------------------------------------------------


def run_worker(
    cfg: WorkerConfig,
    runner_factory: Optional[RunnerFactory] = None,
    mp3_encoder: Optional[Mp3Encoder] = None,
    shutdown: Optional[ShutdownHook] = None,
    log: LogFn = print,
    shutdown_on_finish: bool = True,
) -> dict:
    """Process every READY batch. Returns a summary dict; see module docstring."""
    summary: dict = {
        "started_at_ms": _now_ms(),
        "batches_processed": 0,
        "jobs_completed": 0,
        "jobs_failed": [],
        "models_loaded": [],
        "batch_errors": [],
        "fatal_error": None,
        "shutdown_performed": False,
    }
    factory = runner_factory or default_runner_factory
    encoder: Mp3Encoder = mp3_encoder or (
        lambda pcm, sr, bitrate: ffmpeg_encode_mp3(pcm, sr, bitrate, cfg.ffmpeg_bin)
    )
    shutdown_fn = shutdown or default_shutdown_hook(cfg, log)

    try:
        batches = scan_batches(cfg.batches_dir, log)
        if not batches:
            log("[Worker] No READY batch found under "
                f"{cfg.batches_dir}; waiting for TaleShelf to publish one.")
        for batch_dir, manifest, scan_error in batches:
            if manifest is None:
                summary["batch_errors"].append({"batch_dir": str(batch_dir), "error": scan_error})
                continue
            log(f"[Worker] Processing batch '{manifest.get('batch_id', batch_dir.name)}' at {batch_dir}")
            try:
                result = process_batch(batch_dir, manifest, cfg, factory, encoder, log)
            except Exception as exc:  # batch-level fatal (progress write, drive loss, ...)
                log(f"[Worker] Batch '{batch_dir.name}' hit a fatal error: {exc}")
                traceback.print_exc()
                summary["batch_errors"].append({"batch_dir": str(batch_dir), "error": str(exc)})
                continue
            summary["batches_processed"] += 1
            summary["jobs_completed"] += len(result["completed"])
            summary["jobs_failed"].extend(result["failed"])
            for model_key in result["models_loaded"]:
                if model_key not in summary["models_loaded"]:
                    summary["models_loaded"].append(model_key)
    except Exception as exc:
        summary["fatal_error"] = str(exc)
        log(f"[Worker] FATAL: {exc}")
        traceback.print_exc()

    summary["finished_at_ms"] = _now_ms()
    if shutdown_on_finish:
        summary["shutdown_performed"] = apply_shutdown_policy(summary, cfg, shutdown_fn, log)
    return summary
