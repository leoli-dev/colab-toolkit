"""Local protocol tests for taleshelf/worker.py with Fake Runners (plan COLAB-01 §4.1).

Run with:  python3 taleshelf/tests/test_worker.py

Simulates a Drive workspace in a temporary directory (never inside the repo)
and asserts, among others:
  * jobs grouped **globally** by model_key across batches, each model loaded/
    unloaded exactly once in order;
  * .done.json sha256 / byte_size / duration_ms / chunk_durations_ms are exact
    (including 22050 Hz rounding and a real ffmpeg + ffprobe integration);
  * atomic write order .tmp_*.mp3 -> replace -> .tmp_*.done.json -> replace;
  * resume semantics for all three delivery states (done / stray mp3 / acked);
  * progress.json heartbeat carries the TTS-18 fields and refreshes per chunk;
  * reference-voice-optional models (qwen3-tts / omnivoice) run without a ref
    while the other three still require one;
  * broken audio (all-zero, NaN/Inf, int16-scale, out-of-range sample rate) is
    rejected before any .done.json is written;
  * AUTO_SHUTDOWN / DESTROY_ON_ERROR gate runtime destruction correctly;
  * Drive-FUSE-tolerant directory fsync, resume-safe HF snapshot marker, and
    cancelled-batch directories are never recreated.
"""

from __future__ import annotations

import errno
import hashlib
import json
import math
import os
import shutil
import stat
import subprocess
import sys
import tempfile
from pathlib import Path
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import taleshelf.worker as worker_mod  # noqa: E402
from taleshelf.runners import build_runner, known_model_keys  # noqa: E402
from taleshelf.runners.base import (  # noqa: E402
    SNAPSHOT_COMPLETE_MARKER,
    SynthesisResult,
    ensure_hf_snapshot,
    resolve_sample_rate,
    tensor_to_floats,
    validate_waveform,
)
from taleshelf.worker import (  # noqa: E402
    INTER_CHUNK_SILENCE_MS,
    WorkerConfig,
    atomic_write_bytes,
    ffmpeg_encode_mp3,
    run_worker,
)

# Real-world sample rates keep duration rounding honest (review M6).
SAMPLE_RATE = 24000
FAKE_CHUNK_SAMPLES = 12000  # exactly 500 ms at 24 kHz
GAP_SAMPLES = int(SAMPLE_RATE * INTER_CHUNK_SILENCE_MS / 1000)  # 7200 = 300 ms
RATE_22050 = 22050

FAILURES: list[str] = []


def check(condition: bool, label: str) -> None:
    if condition:
        print(f"  [ok] {label}")
    else:
        FAILURES.append(label)
        print(f"  [FAIL] {label}")


def expect_raises(exc_type, fragment: str, fn, label: str) -> None:
    try:
        fn()
    except exc_type as exc:
        check(fragment in str(exc), f"{label} (message contains {fragment!r})")
    except Exception as exc:  # noqa: BLE001
        check(False, f"{label} (raised {type(exc).__name__}: {exc}, expected {exc_type.__name__})")
    else:
        check(False, f"{label} (nothing raised)")


# --- fakes --------------------------------------------------------------------


class FakeRunner:
    """Deterministic runner recording load/synth/unload events and heartbeats."""

    def __init__(self, events: list, model_key: str, fail_texts: dict | None = None,
                 output_fn=None, progress_dir: Path | None = None) -> None:
        self._events = events
        self._fail_texts = fail_texts or {}
        self._output_fn = output_fn
        self._progress_dir = progress_dir
        self.model_key = model_key

    def load(self, cache_dir: Path) -> None:
        self._events.append(("load", self.model_key, Path(cache_dir)))

    def synthesize(self, text, ref_wav, ref_text, lang):
        self._events.append(("synth", self.model_key, text, ref_wav, ref_text, lang))
        if self._progress_dir is not None:
            progress_file = Path(self._progress_dir) / "progress.json"
            if progress_file.is_file():
                self._events.append(("progress", json.loads(progress_file.read_text(encoding="utf-8"))))
        if self._fail_texts.get(text, 0) > 0:
            self._fail_texts[text] -= 1
            raise RuntimeError(f"simulated crash while synthesizing {text!r}")
        if self._output_fn is not None:
            return self._output_fn(text)
        return SynthesisResult(samples=[0.25] * FAKE_CHUNK_SAMPLES, sample_rate=SAMPLE_RATE)

    def unload(self) -> None:
        self._events.append(("unload", self.model_key))


class LoadFailingRunner(FakeRunner):
    def load(self, cache_dir: Path) -> None:
        raise RuntimeError("CUDA out of memory (simulated)")


def make_factory(events: list, fail_texts: dict | None = None, output_fn=None,
                 progress_dir: Path | None = None):
    def factory(model_key: str) -> FakeRunner:
        return FakeRunner(events, model_key, fail_texts, output_fn, progress_dir)

    return factory


def fake_encoder(pcm16_le: bytes, sample_rate: int, bitrate: str) -> bytes:
    return b"MP3:" + str(len(pcm16_le)).encode("ascii") + b":" + bitrate.encode("ascii")


def write_wav(path: Path, seconds: float = 0.2, rate: int = 16000) -> None:
    import wave

    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(rate)
        frames = bytearray()
        for i in range(int(rate * seconds)):
            value = int(12000 * math.sin(2 * math.pi * 440 * i / rate))
            frames += int(value).to_bytes(2, "little", signed=True)
        handle.writeframes(bytes(frames))


def make_job(job_id: str, model_key: str, chunk_texts: list, ref_sha256: str | None = "ref_a",
             chunk_indices: list | None = None, language: str = "zh") -> dict:
    indices = chunk_indices or list(range(len(chunk_texts)))
    return {
        "job_id": job_id,
        "section_revision_id": f"rev_{job_id}",
        "model_key": model_key,
        "language": language,
        "ref_sha256": ref_sha256,
        "chunks": [
            {"index": idx, "text": text, "code_point_start": 0, "code_point_end": len(text)}
            for idx, text in zip(indices, chunk_texts)
        ],
    }


REFS = {"ref_a": "参考声音甲的转写文本。", "ref_b": "参考声音乙的转写文本。"}


def build_batch(root: Path, batch_id: str, jobs: list, refs: dict | None = None,
                created_at_ms: int = 1796800000000, protocol_version=1, ready: bool = True,
                dir_name: str | None = None) -> Path:
    """Create <root>/batches/<dir_name|batch_id>/ with manifest (+READY.json) and ref wavs."""
    batch_dir = root / "batches" / (dir_name or batch_id)
    (batch_dir / "refs").mkdir(parents=True, exist_ok=True)
    (batch_dir / "outbox").mkdir(parents=True, exist_ok=True)

    reference_voices = {}
    for sha256_name, text in (refs or {}).items():
        wav = batch_dir / "refs" / f"{sha256_name}.wav"
        if not wav.exists():
            write_wav(wav)
        reference_voices[sha256_name] = {"rel_path": f"refs/{sha256_name}.wav", "language": "zh", "transcript": text}

    manifest = {
        "protocol_version": protocol_version,
        "batch_id": batch_id,
        "created_at_ms": created_at_ms,
        "reference_voices": reference_voices,
        "jobs": jobs,
    }
    (batch_dir / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False), encoding="utf-8")
    if ready:
        (batch_dir / "READY.json").write_text(json.dumps({"ready": True}), encoding="utf-8")
    (root / "models").mkdir(parents=True, exist_ok=True)
    return batch_dir


def make_config(root: Path, **kwargs) -> WorkerConfig:
    return WorkerConfig(batches_dir=root / "batches", models_cache_dir=root / "models", **kwargs)


def three_section_jobs() -> list:
    return [
        make_job("cjob_1", "cosyvoice3", ["这是第一节第一块。", "这是第一节第二块。"]),
        make_job("cjob_2", "cosyvoice3", ["这是第二节。"]),
        make_job("cjob_3", "voxcpm2", ["这是第三节第一块。", "这是第三节第二块。"], ref_sha256="ref_b"),
    ]


def ffprobe_duration(path: Path) -> float:
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "json", str(path)],
        capture_output=True, text=True,
    )
    return float(json.loads(out.stdout)["format"]["duration"])


# --- scenario 1: happy path, global grouping, exact done payloads, heartbeat --


def scenario_happy_path() -> None:
    print("scenario: happy path (3 sections across 2 models)")
    with tempfile.TemporaryDirectory(prefix="colab01_") as tmp:
        root = Path(tmp)
        batch_dir = build_batch(root, "bat_test", three_section_jobs(), REFS)
        events: list = []
        shutdown_calls = []

        summary = run_worker(
            make_config(root),
            runner_factory=make_factory(events, progress_dir=batch_dir),
            mp3_encoder=fake_encoder,
            shutdown=lambda: shutdown_calls.append(1),
            log=lambda msg: None,
        )

        load_events = [e for e in events if e[0] == "load"]
        unload_events = [e for e in events if e[0] == "unload"]
        check(load_events == [("load", "cosyvoice3", root / "models" / "cosyvoice3"),
                              ("load", "voxcpm2", root / "models" / "voxcpm2")],
              "each model loaded exactly once, in job order, cache dir per model_key")
        check([e[1] for e in unload_events] == ["cosyvoice3", "voxcpm2"],
              "unload order matches model grouping")
        first_unload = next(i for i, e in enumerate(events) if e[0] == "unload")
        second_load = next(i for i, e in enumerate(events) if e[0] == "load" and e[1] == "voxcpm2")
        check(first_unload < second_load, "voxcpm2 loads only after cosyvoice3 fully unloaded")

        check(summary["jobs_completed"] == 3 and not summary["jobs_failed"], "all 3 sections completed")
        check(summary["shutdown_performed"] and len(shutdown_calls) == 1, "AUTO_SHUTDOWN triggered exactly once")

        for job_id, chunk_counts in (("cjob_1", 2), ("cjob_2", 1), ("cjob_3", 2)):
            done_file = batch_dir / "outbox" / f"section_{job_id}.done.json"
            mp3_file = batch_dir / "outbox" / f"section_{job_id}.mp3"
            check(done_file.is_file() and mp3_file.is_file(), f"{job_id}: mp3 + done.json exist")
            done = json.loads(done_file.read_text(encoding="utf-8"))
            mp3_bytes = mp3_file.read_bytes()
            total_samples = chunk_counts * FAKE_CHUNK_SAMPLES + (chunk_counts - 1) * GAP_SAMPLES
            expected_mp3 = fake_encoder(b"\x00" * (total_samples * 2), SAMPLE_RATE, "192k")
            check(done["sha256"] == hashlib.sha256(mp3_bytes).hexdigest(), f"{job_id}: sha256 matches MP3 bytes")
            check(done["byte_size"] == len(mp3_bytes) == len(expected_mp3), f"{job_id}: byte_size exact")
            check(mp3_bytes == expected_mp3, f"{job_id}: encoder received exact PCM length ({total_samples} samples)")
            check(done["duration_ms"] == total_samples * 1000 // SAMPLE_RATE,
                  f"{job_id}: duration_ms exact ({done['duration_ms']} ms)")
            expected_chunks = [FAKE_CHUNK_SAMPLES * 1000 // SAMPLE_RATE] * chunk_counts
            if chunk_counts > 1:
                expected_chunks[-2] += INTER_CHUNK_SILENCE_MS
            check(done["chunk_durations_ms"] == expected_chunks,
                  f"{job_id}: chunk_durations_ms exact ({done['chunk_durations_ms']})")
        leftovers = [p.name for p in (batch_dir / "outbox").iterdir() if p.name.startswith(".")]
        check(not leftovers, f"no .tmp leftovers in outbox ({leftovers})")

        progress = json.loads((batch_dir / "progress.json").read_text(encoding="utf-8"))
        check(set(progress) == {"status", "active_model", "current_job_id", "chunk_done", "chunk_total", "updated_at_ms"},
              "progress.json carries the TTS-18 heartbeat fields")
        check(progress["status"] == "completed", "final progress status is completed")

        synth_events = [e for e in events if e[0] == "synth"]
        check(len(synth_events) == 5, "synthesize called once per chunk (5 chunks total)")
        j1_progress = [e[1] for e in events if e[0] == "progress" and e[1].get("current_job_id") == "cjob_1"]
        check(any(p["chunk_done"] == 0 and p["chunk_total"] == 2 for p in j1_progress)
              and any(p["chunk_done"] == 1 and p["chunk_total"] == 2 for p in j1_progress),
              "progress.json heartbeat refreshed between chunks of cjob_1")
        check(all(e[4] == REFS["ref_a"] for e in synth_events if e[1] == "cosyvoice3")
              and all(e[4] == REFS["ref_b"] for e in synth_events if e[1] == "voxcpm2"),
              "ref transcript passed from manifest reference_voices")
        check(all(isinstance(e[3], Path) for e in synth_events), "reference-voice models received a ref WAV path")


# --- scenario 2: interruption then resume --------------------------------------


def scenario_resume_after_crash() -> None:
    print("scenario: crash mid-batch, second run resumes exactly the missing section")
    with tempfile.TemporaryDirectory(prefix="colab01_") as tmp:
        root = Path(tmp)
        batch_dir = build_batch(root, "bat_test", three_section_jobs(), REFS)

        events1: list = []
        shutdown1: list = []
        summary1 = run_worker(
            make_config(root),
            runner_factory=make_factory(events1, fail_texts={"这是第二节。": 1}),
            mp3_encoder=fake_encoder,
            shutdown=lambda: shutdown1.append(1),
            log=lambda msg: None,
        )
        check(summary1["jobs_completed"] == 2 and len(summary1["jobs_failed"]) == 1, "run 1: 2 done, 1 failed")
        check(summary1["jobs_failed"][0]["job_id"] == "cjob_2", "run 1: failed job is cjob_2")
        check(not shutdown1, "run 1: runtime kept alive on failure (default)")
        check(not (batch_dir / "outbox" / "section_cjob_2.done.json").exists(), "run 1: no done.json for failed job")
        done1 = (batch_dir / "outbox" / "section_cjob_1.done.json").read_bytes()
        progress = json.loads((batch_dir / "progress.json").read_text(encoding="utf-8"))
        check(progress["status"] == "failed", "run 1: progress status failed")

        events2: list = []
        shutdown2: list = []
        summary2 = run_worker(
            make_config(root),
            runner_factory=make_factory(events2),
            mp3_encoder=fake_encoder,
            shutdown=lambda: shutdown2.append(1),
            log=lambda msg: None,
        )
        loads2 = [e for e in events2 if e[0] == "load"]
        synths2 = [e for e in events2 if e[0] == "synth"]
        check(loads2 == [("load", "cosyvoice3", root / "models" / "cosyvoice3")],
              "run 2: only the model of the missing section loads")
        check([e[2] for e in synths2] == ["这是第二节。"], "run 2: only the missing chunk is synthesized")
        check(summary2["jobs_completed"] == 1 and not summary2["jobs_failed"], "run 2: remaining section completed")
        check(len(shutdown2) == 1, "run 2: AUTO_SHUTDOWN after full success")
        check((batch_dir / "outbox" / "section_cjob_1.done.json").read_bytes() == done1,
              "run 2: previously completed section untouched")


# --- scenario 3: missing reference wav -----------------------------------------


def scenario_missing_ref_wav() -> None:
    print("scenario: missing reference WAV fails only the affected jobs")
    with tempfile.TemporaryDirectory(prefix="colab01_") as tmp:
        root = Path(tmp)
        batch_dir = build_batch(root, "bat_test", three_section_jobs(), REFS)
        (batch_dir / "refs" / "ref_a.wav").unlink()

        logs: list = []
        events: list = []
        shutdown_calls: list = []
        summary = run_worker(
            make_config(root),
            runner_factory=make_factory(events),
            mp3_encoder=fake_encoder,
            shutdown=lambda: shutdown_calls.append(1),
            log=logs.append,
        )
        failed_ids = {item["job_id"] for item in summary["jobs_failed"]}
        check(failed_ids == {"cjob_1", "cjob_2"}, "jobs referencing the missing WAV failed")
        check(summary["jobs_completed"] == 1, "unaffected section still completed")
        check(any("reference WAV missing" in line for line in logs), "clear log names the missing reference WAV")
        check(not shutdown_calls, "runtime kept alive on failure (default)")
        check((batch_dir / "outbox" / "section_cjob_3.done.json").is_file(), "completed section intact")


# --- scenario 4: protocol version mismatch (incl. JSON true) -------------------


def scenario_protocol_version() -> None:
    print("scenario: manifest protocol_version != integer 1 is rejected (incl. JSON true)")
    with tempfile.TemporaryDirectory(prefix="colab01_") as tmp:
        root = Path(tmp)
        build_batch(root, "bat_test", three_section_jobs(), REFS, protocol_version=2)
        batch_dir = root / "batches" / "bat_test"

        logs: list = []
        events: list = []
        summary = run_worker(
            make_config(root),
            runner_factory=make_factory(events),
            mp3_encoder=fake_encoder,
            shutdown=lambda: logs.append("SHUTDOWN"),
            log=logs.append,
        )
        check(summary["fatal_error"] is None and len(summary["batch_errors"]) == 1, "batch recorded as error, worker survives")
        check(not events, "no model loaded for an incompatible batch")
        check(any("protocol_version" in line for line in logs), "clear log mentions protocol_version")
        check("SHUTDOWN" not in logs, "runtime kept alive by default on batch error")

        logs2: list = []
        summary2 = run_worker(
            make_config(root, destroy_on_error=True),
            runner_factory=make_factory(events),
            mp3_encoder=fake_encoder,
            shutdown=lambda: logs2.append("SHUTDOWN"),
            log=logs2.append,
        )
        check(logs2.count("SHUTDOWN") == 1, "DESTROY_ON_ERROR=true destroys runtime despite errors")
        check(summary2["shutdown_performed"], "summary reports shutdown performed")

    # JSON `true` must not pass as protocol_version 1 (Python True == 1, review m6)
    with tempfile.TemporaryDirectory(prefix="colab01_") as tmp:
        root = Path(tmp)
        build_batch(root, "bat_true", [make_job("cjob_1", "cosyvoice3", ["这是测试。"])], REFS,
                    protocol_version=True)
        events: list = []
        summary = run_worker(
            make_config(root),
            runner_factory=make_factory(events),
            mp3_encoder=fake_encoder,
            shutdown=lambda: None,
            log=lambda msg: None,
        )
        check(len(summary["batch_errors"]) == 1 and not events,
              "protocol_version=true (bool) is rejected, not silently accepted")


# --- scenario 5: no pending batches + AUTO_SHUTDOWN switch ----------------------


def scenario_no_batches() -> None:
    print("scenario: no READY batches honors AUTO_SHUTDOWN")
    with tempfile.TemporaryDirectory(prefix="colab01_") as tmp:
        root = Path(tmp)
        (root / "batches").mkdir(parents=True)
        (root / "models").mkdir()

        calls: list = []
        summary = run_worker(
            make_config(root, auto_shutdown=True),
            runner_factory=lambda key: (_ for _ in ()).throw(AssertionError("should not load")),
            mp3_encoder=fake_encoder,
            shutdown=lambda: calls.append(1),
            log=lambda msg: None,
        )
        check(calls == [1] and summary["batches_processed"] == 0, "AUTO_SHUTDOWN=True destroys when nothing is pending")

        calls2: list = []
        run_worker(
            make_config(root, auto_shutdown=False),
            runner_factory=lambda key: (_ for _ in ()).throw(AssertionError("should not load")),
            mp3_encoder=fake_encoder,
            shutdown=lambda: calls2.append(1),
            log=lambda msg: None,
        )
        check(not calls2, "AUTO_SHUTDOWN=False keeps runtime when nothing is pending")

        # batch without READY.json is invisible to the worker
        build_batch(root, "bat_noready", three_section_jobs(), REFS, ready=False)
        calls3: list = []
        summary3 = run_worker(
            make_config(root),
            runner_factory=lambda key: (_ for _ in ()).throw(AssertionError("should not load")),
            mp3_encoder=fake_encoder,
            shutdown=lambda: calls3.append(1),
            log=lambda msg: None,
        )
        check(summary3["batches_processed"] == 0 and calls3 == [1], "batch without READY.json is never processed")


# --- scenario 6: unknown model_key ---------------------------------------------


def scenario_unknown_model_key() -> None:
    print("scenario: unknown model_key fails that job with a clear error")
    with tempfile.TemporaryDirectory(prefix="colab01_") as tmp:
        root = Path(tmp)
        jobs = three_section_jobs()
        jobs.append(make_job("cjob_9", "some-other-model", ["这是测试。"], ref_sha256="ref_b"))
        batch_dir = build_batch(root, "bat_test", jobs, REFS)

        logs: list = []
        events: list = []

        def factory(model_key: str):
            if model_key in ("cosyvoice3", "voxcpm2"):
                return FakeRunner(events, model_key)
            return build_runner(model_key)  # real registry: unknown key must raise ValueError

        summary = run_worker(
            make_config(root),
            runner_factory=factory,
            mp3_encoder=fake_encoder,
            shutdown=lambda: logs.append("SHUTDOWN"),
            log=logs.append,
        )
        failed = {item["job_id"]: item["error"] for item in summary["jobs_failed"]}
        check("cjob_9" in failed and "Unknown model_key" in failed["cjob_9"], "unknown model_key error is clear")
        check(summary["jobs_completed"] == 3, "known-model sections still completed")
        check("SHUTDOWN" not in logs, "runtime kept alive when a job failed")


# --- scenario 7: runner registry sanity -----------------------------------------


def scenario_registry() -> None:
    print("scenario: runner registry covers the five whitelisted model keys")
    keys = known_model_keys()
    check(set(keys) == {"cosyvoice3", "voxcpm2", "indextts2", "qwen3-tts", "omnivoice"}, "whitelist matches TTS-17/18")
    for key in (*keys, "qwen3_tts"):
        runner = build_runner(key)
        check(type(runner).__name__.endswith("Runner"), f"build_runner('{key}') -> {type(runner).__name__}")
    expect_raises(ValueError, "Unknown model_key", lambda: build_runner("nope"), "build_runner('nope')")


# --- scenario 8: delivery states (M4: done / stray mp3 / acked) ----------------


def scenario_delivery_states() -> None:
    print("scenario: skip semantics for done / stray-mp3 / acked states")
    with tempfile.TemporaryDirectory(prefix="colab01_") as tmp:
        root = Path(tmp)
        jobs = [
            make_job("cjob_done", "cosyvoice3", ["已交付节。"]),
            make_job("cjob_acked", "cosyvoice3", ["已消费节。"]),
            make_job("cjob_stray", "voxcpm2", ["孤立MP3节。"], ref_sha256="ref_b"),
        ]
        batch_dir = build_batch(root, "bat_states", jobs, REFS)
        outbox = batch_dir / "outbox"

        # state 1: delivered but not consumed
        (outbox / "section_cjob_done.mp3").write_bytes(b"PREVIOUS-MP3")
        (outbox / "section_cjob_done.done.json").write_text('{"pre": "written"}', encoding="utf-8")
        # state 2: consumed by TaleShelf — only the ack marker remains
        (outbox / "section_cjob_acked.acked").write_text(
            json.dumps({"acked_at_ms": 1796800001234, "sha256": "ab cd".replace(" ", "")}), encoding="utf-8")
        # state 3: stray MP3 without done/acked — must be re-synthesized and overwritten
        (outbox / "section_cjob_stray.mp3").write_bytes(b"STALE-MP3")

        done_before = (outbox / "section_cjob_done.done.json").read_bytes()
        acked_before = (outbox / "section_cjob_acked.acked").read_bytes()

        events: list = []
        summary = run_worker(
            make_config(root),
            runner_factory=make_factory(events),
            mp3_encoder=fake_encoder,
            shutdown=lambda: None,
            log=lambda msg: None,
        )
        check(summary["jobs_completed"] == 1 and not summary["jobs_failed"], "only the stray-MP3 job re-ran")
        check([e[2] for e in events if e[0] == "synth"] == ["孤立MP3节。"], "done/acked sections were not re-synthesized")
        check((outbox / "section_cjob_stray.mp3").read_bytes() != b"STALE-MP3", "stray MP3 overwritten by fresh output")
        check((outbox / "section_cjob_stray.done.json").is_file(), "stray section now has .done.json")
        check((outbox / "section_cjob_done.done.json").read_bytes() == done_before, "delivered done.json untouched")
        check((outbox / "section_cjob_acked.acked").read_bytes() == acked_before, "ack marker untouched")


# --- scenario 9: global model grouping across batches (coordinator addendum 1) --


def scenario_global_grouping() -> None:
    print("scenario: two batches sharing models load each model only once; created_at order wins")
    with tempfile.TemporaryDirectory(prefix="colab01_") as tmp:
        root = Path(tmp)
        # Directory names sort alphabetically opposite to created_at_ms on purpose.
        late_dir = build_batch(
            root, "bat_late",
            [make_job("cjob_late", "cosyvoice3", ["late-0"])], REFS,
            created_at_ms=2000, dir_name="aaa_late",
        )
        early_dir = build_batch(
            root, "bat_early",
            [make_job("cjob_e0", "cosyvoice3", ["early-0", "early-1"]),
             make_job("cjob_e2", "voxcpm2", ["vox-0"], ref_sha256="ref_b")],
            REFS, created_at_ms=1000, dir_name="zzz_early",
        )

        events: list = []
        summary = run_worker(
            make_config(root),
            runner_factory=make_factory(events),
            mp3_encoder=fake_encoder,
            shutdown=lambda: None,
            log=lambda msg: None,
        )
        loads = [e for e in events if e[0] == "load"]
        unloads = [e for e in events if e[0] == "unload"]
        synths = [e[2] for e in events if e[0] == "synth"]
        check(loads == [("load", "cosyvoice3", root / "models" / "cosyvoice3"),
                        ("load", "voxcpm2", root / "models" / "voxcpm2")],
              "shared model loaded exactly once across both batches")
        check([e[1] for e in unloads] == ["cosyvoice3", "voxcpm2"], "each model unloaded exactly once")
        check(synths == ["early-0", "early-1", "late-0", "vox-0"],
              "earlier created_at_ms batch runs first; jobs grouped per model")
        check(summary["jobs_completed"] == 3 and summary["batches_processed"] == 2, "all 3 sections across 2 batches done")
        check(summary["models_loaded"] == ["cosyvoice3", "voxcpm2"], "summary lists each model once")
        for batch_dir in (late_dir, early_dir):
            progress = json.loads((batch_dir / "progress.json").read_text(encoding="utf-8"))
            check(progress["status"] == "completed", f"progress of {batch_dir.name} finalized as completed")


# --- scenario 10: unsorted chunk indices ----------------------------------------


def scenario_unsorted_chunks() -> None:
    print("scenario: chunks are synthesized in index order regardless of manifest order")
    with tempfile.TemporaryDirectory(prefix="colab01_") as tmp:
        root = Path(tmp)
        job = make_job("cjob_unsorted", "cosyvoice3", ["t2", "t0", "t1"], chunk_indices=[2, 0, 1])
        batch_dir = build_batch(root, "bat_unsorted", [job], REFS)
        events: list = []
        summary = run_worker(
            make_config(root),
            runner_factory=make_factory(events),
            mp3_encoder=fake_encoder,
            shutdown=lambda: None,
            log=lambda msg: None,
        )
        check(summary["jobs_completed"] == 1, "unsorted-chunk job completed")
        check([e[2] for e in events if e[0] == "synth"] == ["t0", "t1", "t2"], "chunks ran in index order")
        done = json.loads((batch_dir / "outbox" / "section_cjob_unsorted.done.json").read_text(encoding="utf-8"))
        check(done["chunk_durations_ms"] == [800, 800, 500], "chunk_durations_ms follows sorted index order")


# --- scenario 11: reference-optional models (M3) ---------------------------------


def scenario_optional_reference() -> None:
    print("scenario: qwen3-tts/omnivoice run without a reference voice; others require one")
    with tempfile.TemporaryDirectory(prefix="colab01_") as tmp:
        root = Path(tmp)
        jobs = [
            make_job("cjob_qwen", "qwen3-tts", ["无参考声音。"], ref_sha256=None),
            make_job("cjob_omni", "omnivoice", ["无参考声音2。"]),  # ref_sha256 omitted entirely
            make_job("cjob_cosy", "cosyvoice3", ["缺参考报错。"], ref_sha256=None),
        ]
        del jobs[1]["ref_sha256"]
        batch_dir = build_batch(root, "bat_noref", jobs, {})

        events: list = []
        logs: list = []
        summary = run_worker(
            make_config(root),
            runner_factory=make_factory(events),
            mp3_encoder=fake_encoder,
            shutdown=lambda: logs.append("SHUTDOWN"),
            log=logs.append,
        )
        synths = {e[2]: e for e in events if e[0] == "synth"}
        failed_ids = {item["job_id"] for item in summary["jobs_failed"]}
        check(failed_ids == {"cjob_cosy"}, "only the reference-requiring model failed without a ref")
        check("requires a reference voice" in " ".join(item["error"] for item in summary["jobs_failed"]),
              "failure message explains the missing reference voice")
        check(all(synths[t][3] is None for t in ("无参考声音。", "无参考声音2。")),
              "reference-optional runners received ref_wav=None")
        check((batch_dir / "outbox" / "section_cjob_qwen.done.json").is_file()
              and (batch_dir / "outbox" / "section_cjob_omni.done.json").is_file(),
              "both reference-optional sections delivered")
        check(not (batch_dir / "outbox" / "section_cjob_cosy.done.json").exists(), "no done.json for the failed job")
        check("SHUTDOWN" not in logs, "runtime kept alive while a job failed")


# --- scenario 12: audio validation guards (M5 + coordinator addendum 3) ---------


def scenario_audio_validation() -> None:
    print("scenario: broken audio is rejected before any .done.json is written")
    with tempfile.TemporaryDirectory(prefix="colab01_") as tmp:
        root = Path(tmp)

        def output_fn(text: str) -> SynthesisResult:
            if text == "allzero":
                return SynthesisResult([0.0] * FAKE_CHUNK_SAMPLES, SAMPLE_RATE)
            if text == "nanval":
                return SynthesisResult([float("nan")] * FAKE_CHUNK_SAMPLES, SAMPLE_RATE)
            if text == "hugesignal":
                # int16-scale magnitudes must never be silently accepted (coordinator addendum 3)
                return SynthesisResult([32767.0 if i % 2 == 0 else -32767.0 for i in range(FAKE_CHUNK_SAMPLES)],
                                       SAMPLE_RATE)
            if text == "badrate":
                return SynthesisResult([0.25] * FAKE_CHUNK_SAMPLES, 800)
            return SynthesisResult([0.25] * FAKE_CHUNK_SAMPLES, SAMPLE_RATE)

        jobs = [make_job(f"cjob_{name}", "cosyvoice3", [name])
                for name in ("good", "allzero", "nanval", "hugesignal", "badrate")]
        batch_dir = build_batch(root, "bat_valid", jobs, REFS)
        events: list = []
        summary = run_worker(
            make_config(root),
            runner_factory=make_factory(events, output_fn=output_fn),
            mp3_encoder=fake_encoder,
            shutdown=lambda: None,
            log=lambda msg: None,
        )
        failed = {item["job_id"]: item["error"] for item in summary["jobs_failed"]}
        check(summary["jobs_completed"] == 1 and list(failed) == ["cjob_allzero", "cjob_nanval", "cjob_hugesignal", "cjob_badrate"],
              "only the healthy section delivered")
        check("silent" in failed.get("cjob_allzero", ""), "all-zero audio rejected as silence")
        check("NaN/Inf" in failed.get("cjob_nanval", ""), "NaN audio rejected")
        check("peak amplitude" in failed.get("cjob_hugesignal", ""), "int16-scale (±32767) audio rejected")
        check("sample rate" in failed.get("cjob_badrate", ""), "out-of-range sample rate rejected")
        for job_id in ("cjob_allzero", "cjob_nanval", "cjob_hugesignal", "cjob_badrate"):
            check(not (batch_dir / "outbox" / f"section_{job_id}.done.json").exists(),
                  f"{job_id}: no .done.json written")
        check((batch_dir / "outbox" / "section_cjob_good.done.json").is_file(), "healthy section intact")

    # Unit-level guard checks
    expect_raises(ValueError, "silent", lambda: validate_waveform([0.0] * 100, 24000), "validate_waveform(zeros)")
    expect_raises(ValueError, "NaN/Inf", lambda: validate_waveform([0.1, float("inf")], 24000), "validate_waveform(inf)")
    expect_raises(ValueError, "NaN/Inf", lambda: validate_waveform([float("nan")] * 10, 24000), "validate_waveform(nan)")
    expect_raises(ValueError, "peak amplitude", lambda: validate_waveform([3.5] * 10, 24000), "validate_waveform(peak 3.5)")
    expect_raises(ValueError, "sample rate", lambda: validate_waveform([0.5] * 10, 7999), "validate_waveform(rate 7999)")
    expect_raises(ValueError, "sample rate", lambda: validate_waveform([0.5] * 10, 192001), "validate_waveform(rate 192001)")
    expect_raises(ValueError, "empty", lambda: validate_waveform([], 24000), "validate_waveform(empty)")
    expect_raises(ValueError, "not an integer", lambda: validate_waveform([0.5] * 10, "24000x"), "validate_waveform(rate str)")
    check(validate_waveform([0.5] * 10, 24000) == 24000, "validate_waveform accepts healthy audio")

    class FakeIntTensor:
        dtype = "torch.int64"

        def is_floating_point(self):
            return False

    expect_raises(TypeError, "floating-point waveform", lambda: tensor_to_floats(FakeIntTensor()),
                  "tensor_to_floats rejects int64 token tensor")
    expect_raises(TypeError, "torch tensor", lambda: tensor_to_floats([0.1, 0.2]),
                  "tensor_to_floats rejects non-tensor input")

    class RateModel:
        tts_sample_rate = 44100

    check(resolve_sample_rate(RateModel()) == 44100, "resolve_sample_rate finds explicit attribute")
    expect_raises(RuntimeError, "refusing to guess", lambda: resolve_sample_rate(object()),
                  "resolve_sample_rate raises instead of defaulting")


# --- scenario 13: atomic write order (M6) ---------------------------------------


def scenario_atomic_write_order() -> None:
    print("scenario: atomic write order .tmp mp3 -> replace -> .tmp done.json -> replace")
    with tempfile.TemporaryDirectory(prefix="colab01_") as tmp:
        root = Path(tmp)
        batch_dir = build_batch(root, "bat_atomic", [make_job("cjob_1", "cosyvoice3", ["原子写。"])], REFS)
        events: list = []
        real_replace = os.replace
        replace_log: list = []

        def spy_replace(src, dst, *args, **kwargs):
            dst_path = Path(dst)
            replace_log.append({
                "src": Path(src).name,
                "dst": dst_path.name,
                "mp3_exists": (dst_path.parent / "section_cjob_1.mp3").exists(),
            })
            return real_replace(src, dst, *args, **kwargs)

        with mock.patch.object(os, "replace", spy_replace):
            summary = run_worker(
                make_config(root),
                runner_factory=make_factory(events),
                mp3_encoder=fake_encoder,
                shutdown=lambda: None,
                log=lambda msg: None,
            )
        check(summary["jobs_completed"] == 1, "atomic-order run completed")
        section_replaces = [e for e in replace_log if e["dst"].startswith("section_")]
        check(len(section_replaces) == 2, f"exactly two section replaces happened ({[e['dst'] for e in section_replaces]})")
        if len(section_replaces) == 2:
            check(section_replaces[0] == {"src": ".tmp_cjob_1.mp3", "dst": "section_cjob_1.mp3", "mp3_exists": False},
                  "MP3 lands first via .tmp_cjob_1.mp3 -> rename")
            check(section_replaces[1] == {"src": ".tmp_cjob_1.done.json", "dst": "section_cjob_1.done.json", "mp3_exists": True},
                  "done.json lands second via .tmp -> rename, only after the MP3 exists")

    # atomic_write_bytes must never recreate a deleted parent (review m6)
    with tempfile.TemporaryDirectory(prefix="colab01_") as tmp:
        missing = Path(tmp) / "gone" / "nested"
        expect_raises(FileNotFoundError, "refusing to write into missing directory",
                      lambda: atomic_write_bytes(missing / "file.txt", b"x"),
                      "atomic_write_bytes refuses missing parent")
        check(not (Path(tmp) / "gone").exists(), "missing parent was not recreated")


# --- scenario 14: Drive-FUSE-tolerant directory fsync (M1) ----------------------


def scenario_fsync_einval() -> None:
    print("scenario: directory fsync EINVAL (Drive FUSE) does not break atomic writes")
    with tempfile.TemporaryDirectory(prefix="colab01_") as tmp:
        root = Path(tmp)
        batch_dir = build_batch(root, "bat_fuse", [make_job("cjob_1", "cosyvoice3", ["FUSE 盘。"])], REFS)
        real_fsync = os.fsync

        def selective_fsync(fd):
            try:
                mode = os.fstat(fd).st_mode
            except OSError:
                return real_fsync(fd)
            if stat.S_ISDIR(mode):
                raise OSError(errno.EINVAL, "Invalid argument")  # DriveFS behavior
            return real_fsync(fd)

        events: list = []
        with mock.patch.object(os, "fsync", selective_fsync):
            summary = run_worker(
                make_config(root),
                runner_factory=make_factory(events),
                mp3_encoder=fake_encoder,
                shutdown=lambda: None,
                log=lambda msg: None,
            )
        check(summary["jobs_completed"] == 1 and not summary["jobs_failed"],
              "atomic write succeeds while directory fsync raises EINVAL")
        done = json.loads((batch_dir / "outbox" / "section_cjob_1.done.json").read_text(encoding="utf-8"))
        check(done["sha256"] == hashlib.sha256((batch_dir / "outbox" / "section_cjob_1.mp3").read_bytes()).hexdigest(),
              "file content still correct under EINVAL fsync")


# --- scenario 15: resume-safe HF snapshot marker (M2) ----------------------------


def scenario_snapshot_marker() -> None:
    print("scenario: HF cache is only skipped when .snapshot_complete exists (M2)")
    with tempfile.TemporaryDirectory(prefix="colab01_") as tmp:
        root = Path(tmp)
        calls: list = []

        def downloader():
            calls.append(1)

        # partial cache from an interrupted run: must re-enter the downloader
        partial = root / "models" / "cosyvoice3"
        partial.mkdir(parents=True)
        (partial / "config.json").write_text("{}", encoding="utf-8")
        ensure_hf_snapshot("example/repo", partial, downloader=downloader)
        check(calls == [1], "partial cache (no marker) triggers snapshot_download again")
        check((partial / SNAPSHOT_COMPLETE_MARKER).is_file(), "marker written only after successful download")

        # complete cache: downloader must be skipped
        ensure_hf_snapshot("example/repo", partial, downloader=downloader)
        check(calls == [1], "complete cache (marker present) skips download")

        # marker present but weights deleted -> still skipped by contract (documented)
        fresh = root / "models" / "fresh"
        ensure_hf_snapshot("example/repo", fresh, downloader=downloader)
        check(len(calls) == 2 and (fresh / SNAPSHOT_COMPLETE_MARKER).is_file(), "empty cache downloads and marks")


# --- scenario 16: cancelled batch directory is never recreated (m6) -------------


def scenario_cancelled_batch_dir() -> None:
    print("scenario: server-side batch deletion mid-run is not fought with mkdir")
    with tempfile.TemporaryDirectory(prefix="colab01_") as tmp:
        root = Path(tmp)
        batch_dir = build_batch(root, "bat_cancel", [make_job("cjob_1", "cosyvoice3", ["doomed"])], REFS)

        def output_fn(text):
            if text == "doomed":
                shutil.rmtree(batch_dir)  # TaleShelf cancels & deletes the batch
            return SynthesisResult([0.25] * FAKE_CHUNK_SAMPLES, SAMPLE_RATE)

        events: list = []
        summary = run_worker(
            make_config(root),
            runner_factory=make_factory(events, output_fn=output_fn),
            mp3_encoder=fake_encoder,
            shutdown=lambda: None,
            log=lambda msg: None,
        )
        check(len(summary["jobs_failed"]) == 1, "job fails cleanly after batch dir deletion")
        check("missing directory" in summary["jobs_failed"][0]["error"], "failure message explains the deleted directory")
        check(not batch_dir.exists(), "deleted batch directory was NOT recreated")


# --- scenario 17: real ffmpeg integration at 22050 Hz (M6 + m1) ----------------


def scenario_real_ffmpeg_integration() -> None:
    print("scenario: run_worker with real ffmpeg encoder at 22050 Hz (rounding + ffprobe)")
    if shutil.which("ffmpeg") is None or shutil.which("ffprobe") is None:
        print("  [skip] ffmpeg/ffprobe not available locally")
        return
    with tempfile.TemporaryDirectory(prefix="colab01_") as tmp:
        root = Path(tmp)

        def sine_output(text):
            n = 1000
            samples = [0.5 * math.sin(2 * math.pi * 440 * i / RATE_22050) for i in range(n)]
            return SynthesisResult(samples, RATE_22050)

        job = make_job("cjob_real", "cosyvoice3", ["真实编码第一块。", "真实编码第二块。"])
        batch_dir = build_batch(root, "bat_real", [job], REFS)
        events: list = []
        summary = run_worker(
            make_config(root, mp3_bitrate="128k"),
            runner_factory=make_factory(events, output_fn=sine_output),
            # no mp3_encoder -> real ffmpeg_encode_mp3
            shutdown=lambda: None,
            log=lambda msg: None,
        )
        check(summary["jobs_completed"] == 1 and not summary["jobs_failed"], "real-encode section completed")
        done = json.loads((batch_dir / "outbox" / "section_cjob_real.done.json").read_text(encoding="utf-8"))
        mp3_file = batch_dir / "outbox" / "section_cjob_real.mp3"
        mp3_bytes = mp3_file.read_bytes()

        # 22050 Hz: gap = int(22050*0.3) = 6615 samples; chunk ms = round(1000/22050*1000) = 45
        gap_22050 = int(RATE_22050 * INTER_CHUNK_SILENCE_MS / 1000)
        merged_samples = 1000 + gap_22050 + 1000
        expected_duration = int(round(merged_samples / RATE_22050 * 1000))  # 391
        check(done["duration_ms"] == expected_duration, f"duration_ms exact at 22050 Hz ({done['duration_ms']} ms)")
        check(done["chunk_durations_ms"] == [45 + INTER_CHUNK_SILENCE_MS, 45],
              f"chunk rounding at 22050 Hz ({done['chunk_durations_ms']})")
        check(sum(done["chunk_durations_ms"]) != done["duration_ms"],
              "sum(chunk_durations_ms) ~= duration_ms only (per-chunk rounding, review m1)")
        check(done["sha256"] == hashlib.sha256(mp3_bytes).hexdigest() and done["byte_size"] == len(mp3_bytes),
              "sha256/byte_size match the real MP3")
        check(mp3_bytes[:3] == b"ID3" or mp3_bytes[0] == 0xFF, "output is real MP3 data")
        duration = ffprobe_duration(mp3_file)
        check(0.30 < duration < 0.70, f"ffprobe duration plausible for {expected_duration} ms PCM (got {duration:.3f}s; "
              "includes lame padding frames, hence ~= PCM duration)")


# --- scenario 18: runner lifecycle guards (M6) -----------------------------------


def scenario_runner_guards() -> None:
    print("scenario: runners reject use-before-load and free GPU on unload")
    for key in known_model_keys():
        runner = build_runner(key)
        expect_raises(RuntimeError, "load() was not called",
                      lambda r=runner: r.synthesize("这是测试。", None, "", "zh"),
                      f"{key}: synthesize before load raises")
        runner.unload()  # must be safe before load
        check(True, f"{key}: unload() before load is safe")

    # reference-requiring runners reject ref_wav=None even when loaded
    from taleshelf.runners.cosyvoice3 import CosyVoice3Runner

    cosy = CosyVoice3Runner()
    cosy._model = object()  # simulate a loaded model to reach the ref guard
    expect_raises(RuntimeError, "requires a reference voice",
                  lambda: cosy.synthesize("这是测试。", None, "", "zh"),
                  "cosyvoice3: synthesize(ref_wav=None) raises on a loaded runner")


# --- scenario 19: model load failure keeps the run alive -------------------------


def scenario_model_load_failure() -> None:
    print("scenario: a model that fails to load does not block other models")
    with tempfile.TemporaryDirectory(prefix="colab01_") as tmp:
        root = Path(tmp)
        jobs = [
            make_job("cjob_oom", "cosyvoice3", ["OOM 节。"]),
            make_job("cjob_ok", "voxcpm2", ["正常节。"], ref_sha256="ref_b"),
        ]
        batch_dir = build_batch(root, "bat_oom", jobs, REFS)
        events: list = []

        def factory(model_key: str):
            if model_key == "cosyvoice3":
                return LoadFailingRunner(events, model_key)
            return FakeRunner(events, model_key)

        summary = run_worker(
            make_config(root),
            runner_factory=factory,
            mp3_encoder=fake_encoder,
            shutdown=lambda: events.append("SHUTDOWN"),
            log=lambda msg: None,
        )
        failed = {item["job_id"]: item["error"] for item in summary["jobs_failed"]}
        check("cjob_oom" in failed and "model load failed" in failed["cjob_oom"], "load failure recorded for its jobs")
        check(summary["jobs_completed"] == 1, "other model's section still completed")
        check(summary["models_loaded"] == ["voxcpm2"], "failed model not listed as loaded")
        check("SHUTDOWN" not in events, "runtime kept alive on load failure")
        progress = json.loads((batch_dir / "progress.json").read_text(encoding="utf-8"))
        check(progress["status"] == "failed", "batch progress finalized as failed")


# --- scenario 20: uncaught batch error marks progress failed (m6) ----------------


def scenario_progress_failed_on_uncaught() -> None:
    print("scenario: uncaught batch-level exception leaves progress.json at failed")
    with tempfile.TemporaryDirectory(prefix="colab01_") as tmp:
        root = Path(tmp)
        batch_dir = build_batch(root, "bat_boom", [make_job("cjob_1", "cosyvoice3", ["正常。"])], REFS)
        events: list = []

        def boom(*args, **kwargs):
            raise RuntimeError("boom (simulated uncaught batch error)")

        with mock.patch.object(worker_mod, "pending_jobs", boom):
            summary = run_worker(
                make_config(root),
                runner_factory=make_factory(events),
                mp3_encoder=fake_encoder,
                shutdown=lambda: events.append("SHUTDOWN"),
                log=lambda msg: None,
            )
        check(len(summary["batch_errors"]) == 1 and "boom" in summary["batch_errors"][0]["error"],
              "batch error captured in summary")
        check(summary["fatal_error"] is None, "worker itself did not die")
        progress = json.loads((batch_dir / "progress.json").read_text(encoding="utf-8"))
        check(progress["status"] == "failed", "progress.json finalized as failed, not stuck at running")
        check("SHUTDOWN" not in events, "runtime kept alive on batch error (default)")


# --- scenario 21: real ffmpeg unit encode ----------------------------------------


def scenario_real_ffmpeg_unit() -> None:
    print("scenario: real ffmpeg MP3 encoder unit (skipped without ffmpeg)")
    if shutil.which("ffmpeg") is None or shutil.which("ffprobe") is None:
        print("  [skip] ffmpeg/ffprobe not available locally")
        return
    rate = 24000
    seconds = 0.5
    samples = bytearray()
    for i in range(int(rate * seconds)):
        value = int(12000 * math.sin(2 * math.pi * 440 * i / rate))
        samples += int(value).to_bytes(2, "little", signed=True)
    mp3 = ffmpeg_encode_mp3(bytes(samples), rate, "128k")
    check(len(mp3) > 1000 and (mp3[:3] == b"ID3" or mp3[0] == 0xFF), "ffmpeg produced MP3 bytes")
    with tempfile.TemporaryDirectory(prefix="colab01_") as tmp:
        probe_path = Path(tmp) / "probe.mp3"
        probe_path.write_bytes(mp3)
        duration = ffprobe_duration(probe_path)
        check(abs(duration - seconds) < 0.1, f"ffprobe duration ~{seconds}s (got {duration:.3f}s)")


def main() -> int:
    scenario_happy_path()
    scenario_resume_after_crash()
    scenario_missing_ref_wav()
    scenario_protocol_version()
    scenario_no_batches()
    scenario_unknown_model_key()
    scenario_registry()
    scenario_delivery_states()
    scenario_global_grouping()
    scenario_unsorted_chunks()
    scenario_optional_reference()
    scenario_audio_validation()
    scenario_atomic_write_order()
    scenario_fsync_einval()
    scenario_snapshot_marker()
    scenario_cancelled_batch_dir()
    scenario_real_ffmpeg_integration()
    scenario_runner_guards()
    scenario_model_load_failure()
    scenario_progress_failed_on_uncaught()
    scenario_real_ffmpeg_unit()
    print()
    if FAILURES:
        print(f"[FAIL] {len(FAILURES)} assertion(s) failed:")
        for label in FAILURES:
            print(f"  - {label}")
        return 1
    print("[OK] all TaleShelf worker scenarios passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
