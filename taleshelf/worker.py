"""TaleShelf batch TTS worker for Google Colab + Google Drive exchange.

Protocol: TaleShelf ``TTS-18`` v1 (see colab-toolkit plan COLAB-01).

Pipeline
--------
1. Scan ``<workspace>/batches/*/READY.json`` (a batch is only visible to this
   worker after the TaleShelf server finished uploading every file), sorted by
   ``created_at_ms``.
2. Read every ``manifest.json`` and reject anything whose ``protocol_version``
   is not exactly the integer ``1``.
3. Collect all pending jobs **across all batches**, then group them
   **globally by ``model_key``**: every model is loaded into GPU memory once
   per run (even when several batches share it), all of its sections are
   synthesized, then it is fully unloaded (``unload()`` + ``gc.collect()`` +
   ``torch.cuda.empty_cache()``) before the next model loads.
4. A job is skipped when its section was already delivered — ``outbox/``
   carries ``section_<job_id>.done.json`` (produced by this worker, not yet
   consumed) **or** ``section_<job_id>.acked`` (TTS-18 downloaded and stored
   it, then deleted the MP3 + ``.done.json`` and wrote the ack marker). An
   interrupted Colab run therefore resumes exactly at the next section without
   re-synthesizing anything the server already consumed.
5. Each section's chunks are synthesized, validated (sample-rate range,
   NaN/Inf, peak amplitude, silence — review M5), joined with a short natural
   silence gap, encoded to MP3 with ``ffmpeg``, and written to ``outbox/``
   atomically (``.tmp_*`` file -> ``fsync`` -> ``rename`` for the MP3 first,
   then the ``.done.json`` manifest).
6. ``progress.json`` heartbeat is refreshed after every chunk and every
   section of every batch.
7. When everything finished successfully (or no batch is pending and
   ``AUTO_SHUTDOWN`` is enabled) the Drive buffers are flushed and
   ``google.colab.runtime.unassign()`` releases the instance. On errors the
   runtime is kept alive by default so the traceback can be inspected; set
   ``destroy_on_error`` (Colab form switch ``DESTROY_ON_ERROR``) to destroy
   anyway.
"""

from __future__ import annotations

import array
import hashlib
import json
import math
import os
import subprocess
import sys
import time
import traceback
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

try:
    from .runners.base import release_gpu, validate_waveform
except ImportError:  # pragma: no cover - direct script usage
    from runners.base import release_gpu, validate_waveform  # type: ignore[no-redef]

# --- protocol constants (must stay aligned with TaleShelf TTS-18 v1) ---------

PROTOCOL_VERSION = 1
INTER_CHUNK_SILENCE_MS = 300
EDGE_FADE_MS = 15
DEFAULT_MP3_BITRATE = "192k"

# Models with requires_reference_voice=false (TTS-17 §2): ref_sha256 may be
# null/omitted and the runner receives ref_wav=None.
MODELS_WITHOUT_REFERENCE = frozenset({"qwen3-tts", "omnivoice"})

# Tolerated model_key spellings, normalized before grouping so one model is
# never loaded twice or cached into two directories (review m4).
MODEL_KEY_ALIASES = {"qwen3_tts": "qwen3-tts"}

# Injectable hooks ------------------------------------------------------------

RunnerFactory = Callable[[str], object]
Mp3Encoder = Callable[[bytes, int, str], bytes]  # (pcm16_le_bytes, sample_rate, bitrate) -> mp3 bytes
ShutdownHook = Callable[[], None]
LogFn = Callable[[str], None]

# One unit of pending work: (batch_dir, manifest, job).
WorkItem = Tuple[Path, dict, dict]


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


def normalize_model_key(model_key: str) -> str:
    return MODEL_KEY_ALIASES.get(model_key, model_key)


# --- small helpers -----------------------------------------------------------


def _now_ms() -> int:
    return int(time.time() * 1000)


def _fsync_dir(directory: Path) -> None:
    """Best-effort directory fsync.

    Google Drive FUSE / DriveFS commonly rejects ``fsync(2)`` on directory
    descriptors with ``EINVAL``/``ENOTSUP`` (review M1), so any ``OSError``
    is tolerated here. File-level ``fsync`` and ``os.replace`` — the parts
    that actually provide atomicity — are never skipped.
    """
    try:
        fd = os.open(str(directory), os.O_RDONLY)
    except OSError:
        return
    try:
        os.fsync(fd)
    except OSError:
        pass
    finally:
        os.close(fd)


def atomic_write_bytes(dest: Path, data: bytes, tmp_name: Optional[str] = None) -> None:
    """Write ``data`` to ``dest`` atomically via a ``.tmp_`` sibling + fsync + rename.

    The parent directory must already exist: if the TaleShelf server cancelled
    and deleted the batch mid-run, the worker must not ``mkdir`` it back to
    life (review m6).
    """
    parent = dest.parent
    if not parent.is_dir():
        raise FileNotFoundError(
            f"refusing to write into missing directory {parent} "
            "(batch may have been cancelled/deleted server-side; not recreating it)"
        )
    tmp = parent / (tmp_name or f".tmp_{dest.name}")
    with open(tmp, "wb") as handle:
        handle.write(data)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(tmp, dest)
    _fsync_dir(parent)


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
    # `type(v) is int` also rejects JSON `true` (Python bool == 1, review m6).
    if type(version) is not int or version != PROTOCOL_VERSION:
        raise ProtocolVersionError(
            f"unsupported protocol_version {version!r} in {batch_dir} (worker supports integer {PROTOCOL_VERSION})"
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


def acked_path(batch_dir: Path, job_id: str) -> Path:
    """TTS-18 consumption marker: written after the server downloaded the
    section, stored it, and deleted MP3 + ``.done.json`` (review M4)."""
    return Path(batch_dir) / "outbox" / f"section_{job_id}.acked"


def job_is_delivered(batch_dir: Path, job_id: str) -> bool:
    """Skip condition: ``.done.json`` exists (unconsumed) OR ``.acked`` exists (consumed)."""
    return done_path(batch_dir, job_id).is_file() or acked_path(batch_dir, job_id).is_file()


def pending_jobs(manifest: dict, batch_dir: Path, log: LogFn = print) -> List[dict]:
    """Jobs whose section was not delivered yet (see :func:`job_is_delivered`).

    A stray MP3 without ``.done.json``/``.acked`` is NOT treated as delivered:
    the section is re-synthesized and the MP3 overwritten.
    """
    pending: List[dict] = []
    for job in manifest["jobs"]:
        job_id = job.get("job_id")
        if not job_id:
            log(f"[Scan] Batch {manifest.get('batch_id')}: job without 'job_id' skipped: {job}")
            continue
        if job_is_delivered(batch_dir, job_id):
            state = "acked by TaleShelf" if acked_path(batch_dir, job_id).is_file() else "delivered (.done.json)"
            log(f"[Scan] Job {job_id} already {state}; skipping (resume support).")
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
    """Synthesize one section, encode MP3, atomically write outbox, return done payload.

    Every chunk passes :func:`taleshelf.runners.base.validate_waveform` before
    encoding; a violation raises before any ``.done.json`` is written (M5).
    """
    batch_dir = Path(batch_dir)
    job_id = job["job_id"]
    model_key = normalize_model_key(job.get("model_key") or "")
    chunks = sorted(job.get("chunks") or [], key=lambda c: c.get("index", 0))
    if not chunks:
        raise ManifestError(f"job {job_id}: 'chunks' is empty")

    ref_sha = job.get("ref_sha256")
    ref_entry: Optional[dict] = None
    if ref_sha:
        ref_entry = (manifest.get("reference_voices") or {}).get(ref_sha)
        if ref_entry is None:
            raise ManifestError(f"job {job_id}: ref_sha256 {ref_sha!r} not found in manifest reference_voices")
        ref_wav: Optional[Path] = batch_dir / ref_entry["rel_path"]
        if not ref_wav.is_file():
            raise FileNotFoundError(f"job {job_id}: reference WAV missing on Drive: {ref_wav}")
        ref_text = ref_entry.get("transcript", "") or ""
    else:
        if model_key not in MODELS_WITHOUT_REFERENCE:
            raise ManifestError(
                f"job {job_id}: model '{model_key}' requires a reference voice "
                "(requires_reference_voice=true) but ref_sha256 is missing/empty"
            )
        ref_wav = None
        ref_text = ""
    language = job.get("language") or (ref_entry or {}).get("language") or "zh"

    chunk_audios: List[array.array] = []
    sample_rate: Optional[int] = None
    for index, chunk in enumerate(chunks, start=1):
        text = chunk.get("text", "")
        result = runner.synthesize(text, ref_wav, ref_text, language)
        audio = _to_f32(getattr(result, "samples", result))
        if not len(audio):
            raise RuntimeError(f"job {job_id} chunk {index}: runner returned empty audio")
        # Hard guards: sample-rate range, NaN/Inf, peak amplitude, silence.
        chunk_rate = validate_waveform(audio, getattr(result, "sample_rate", None))
        if sample_rate is None:
            sample_rate = chunk_rate
        elif chunk_rate != sample_rate:
            raise RuntimeError(
                f"job {job_id}: sample rate changed mid-section ({sample_rate} -> {chunk_rate})"
            )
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
    # chunk except the last, so sum(chunk_durations_ms) ~= duration_ms (per-chunk
    # rounding can differ by ±1-2 ms) and the TaleShelf server can build an
    # approximate chunk timeline. duration_ms is the PCM sample duration, not
    # the ffprobe duration (libmp3lame adds encoder padding frames).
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


# --- global scheduling ---------------------------------------------------------


def default_runner_factory(model_key: str):
    """Instantiate the runner registered for ``model_key`` (lazy import)."""
    try:
        from taleshelf.runners import build_runner
    except ImportError:  # pragma: no cover - direct script usage
        from runners import build_runner  # type: ignore[no-redef]
    return build_runner(model_key)


def run_all_batches(
    batches: List[Tuple[Path, Optional[dict], Optional[str]]],
    cfg: WorkerConfig,
    runner_factory: RunnerFactory,
    mp3_encoder: Mp3Encoder,
    log: LogFn = print,
) -> dict:
    """Process all READY batches with **global** model_key grouping.

    Collects every pending job of every valid batch first, then loads each
    model exactly once for the whole run — even when several batches share a
    model — and unloads it after its last section (coordinator addendum 1).
    """
    result: dict = {
        "batches_processed": 0,
        "completed": [],
        "failed": [],
        "failed_items": [],
        "models_loaded": [],
        "batch_errors": [],
    }

    work: List[WorkItem] = []
    batches_with_work: List[Path] = []
    for batch_dir, manifest, scan_error in batches:
        if manifest is None:
            result["batch_errors"].append({"batch_dir": str(batch_dir), "error": scan_error})
            continue
        batch_id = manifest.get("batch_id", batch_dir.name)
        try:
            write_progress(batch_dir, "running")
            jobs = pending_jobs(manifest, batch_dir, log)
        except Exception as exc:
            log(f"[Worker] Batch '{batch_id}' unreadable/cancelled: {exc}")
            try:
                # Never leave progress.json stuck at "running" (review m6).
                write_progress(batch_dir, "failed")
            except Exception:
                pass
            result["batch_errors"].append({"batch_dir": str(batch_dir), "error": str(exc)})
            continue
        result["batches_processed"] += 1
        if not jobs:
            log(f"[Batch {batch_id}] Nothing pending; all sections already delivered.")
            write_progress(batch_dir, "completed")
            continue
        batches_with_work.append(batch_dir)
        for job in jobs:
            job = dict(job)
            job["model_key"] = normalize_model_key(job.get("model_key") or "")
            work.append((batch_dir, manifest, job))

    groups: Dict[str, List[WorkItem]] = {}
    for item in work:
        groups.setdefault(item[2]["model_key"], []).append(item)

    try:
        for model_key, items in groups.items():
            _run_model_group(model_key, items, cfg, runner_factory, mp3_encoder, log, result)
    except BaseException:
        # Any unexpected escape must not leave progress.json stuck at
        # "running" (review m6): mark every working batch failed, then re-raise.
        for batch_dir in batches_with_work:
            try:
                write_progress(batch_dir, "failed")
            except Exception:
                pass
        raise

    # Final per-batch status.
    failed_batches = {batch_dir for batch_dir, _item in result["failed_items"]}
    for batch_dir in batches_with_work:
        status = "failed" if batch_dir in failed_batches else "completed"
        try:
            write_progress(batch_dir, status)
        except Exception as exc:
            log(f"[Worker] Could not finalize progress for {batch_dir}: {exc}")
    return result


def _run_model_group(
    model_key: str,
    items: List[WorkItem],
    cfg: WorkerConfig,
    runner_factory: RunnerFactory,
    mp3_encoder: Mp3Encoder,
    log: LogFn,
    result: dict,
) -> None:
    """Load one model once, synthesize all its sections across batches, unload."""
    log(f"[Worker] Model '{model_key}': {len(items)} section(s) pending across batches.")
    try:
        runner = runner_factory(model_key)
        runner.load(Path(cfg.models_cache_dir) / model_key)
    except Exception as exc:
        log(f"[Worker] FATAL for model '{model_key}': {exc}")
        traceback.print_exc()
        release_gpu()  # free any partially allocated VRAM before the next model (review m4)
        for batch_dir, _manifest, job in items:
            item = {"job_id": job.get("job_id"), "model_key": model_key, "error": f"model load failed: {exc}"}
            result["failed"].append(item)
            result["failed_items"].append((batch_dir, item))
        return
    result["models_loaded"].append(model_key)

    for batch_dir, _manifest, job in items:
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

            def _heartbeat(done_index: int, total: int, _job_id=job_id, _model=model_key, _batch=batch_dir) -> None:
                write_progress(
                    _batch,
                    "running",
                    active_model=_model,
                    current_job_id=_job_id,
                    chunk_done=done_index,
                    chunk_total=total,
                )

            payload = synthesize_job(runner, job, _manifest, batch_dir, cfg, mp3_encoder, _heartbeat)
            result["completed"].append(job_id)
            log(
                f"[Worker] Section {job_id} ({model_key}) delivered "
                f"({payload['duration_ms']} ms, {payload['byte_size']} bytes)."
            )
        except Exception as exc:
            log(f"[Worker] Section {job_id} FAILED: {exc}")
            traceback.print_exc()
            item = {"job_id": job_id, "model_key": model_key, "error": str(exc)}
            result["failed"].append(item)
            result["failed_items"].append((batch_dir, item))
        finally:
            release_gpu()

    try:
        runner.unload()
    except Exception as exc:
        log(f"[Worker] unload() for '{model_key}' raised: {exc}")
    release_gpu()
    log(f"[Worker] Model '{model_key}' unloaded; GPU memory released.")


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
        result = run_all_batches(batches, cfg, factory, encoder, log)
        summary["batches_processed"] = result["batches_processed"]
        summary["jobs_completed"] = len(result["completed"])
        summary["jobs_failed"] = result["failed"]
        summary["models_loaded"] = result["models_loaded"]
        summary["batch_errors"] = result["batch_errors"]
    except Exception as exc:
        summary["fatal_error"] = str(exc)
        log(f"[Worker] FATAL: {exc}")
        traceback.print_exc()

    summary["finished_at_ms"] = _now_ms()
    if shutdown_on_finish:
        summary["shutdown_performed"] = apply_shutdown_policy(summary, cfg, shutdown_fn, log)
    return summary
