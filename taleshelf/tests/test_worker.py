"""Local protocol tests for taleshelf/worker.py with Fake Runners (plan COLAB-01 §4.1).

Run with:  python3 taleshelf/tests/test_worker.py

Simulates a Drive workspace in a temporary directory (never inside the repo)
and asserts:
  * jobs grouped by model_key, each model loaded/unloaded exactly once in order;
  * .done.json sha256 / byte_size / duration_ms / chunk_durations_ms are exact;
  * progress.json heartbeat carries the TTS-18 fields and refreshes per chunk;
  * an interrupted run resumes and skips exactly the completed sections;
  * AUTO_SHUTDOWN / DESTROY_ON_ERROR gate runtime destruction correctly;
  * failure paths (bad protocol_version, missing ref WAV, runner crash,
    unknown model_key) log clearly, keep completed sections intact and do not
    destroy the runtime by default;
  * the real ffmpeg MP3 encoder produces a decodable stream (when ffmpeg exists).
"""

from __future__ import annotations

import hashlib
import json
import math
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from taleshelf.runners import build_runner, known_model_keys  # noqa: E402
from taleshelf.worker import (  # noqa: E402
    INTER_CHUNK_SILENCE_MS,
    WorkerConfig,
    ffmpeg_encode_mp3,
    run_worker,
)

SAMPLE_RATE = 1000  # 1000 Hz keeps the duration math exact
FAKE_CHUNK_SAMPLES = 1000  # each fake chunk is exactly 1000 ms

FAILURES: list[str] = []


def check(condition: bool, label: str) -> None:
    if condition:
        print(f"  [ok] {label}")
    else:
        FAILURES.append(label)
        print(f"  [FAIL] {label}")


class FakeRunner:
    """Deterministic runner recording load/synth/unload events and heartbeats."""

    def __init__(self, events: list, batch_dir: Path, fail_texts: dict) -> None:
        self._events = events
        self._batch_dir = batch_dir
        self._fail_texts = fail_texts
        self.model_key = ""

    def load(self, cache_dir: Path) -> None:
        self._events.append(("load", self.model_key, Path(cache_dir)))

    def synthesize(self, text, ref_wav, ref_text, lang):
        self._events.append(("synth", self.model_key, text, str(ref_wav), ref_text, lang))
        progress_file = self._batch_dir / "progress.json"
        if progress_file.is_file():
            self._events.append(("progress", json.loads(progress_file.read_text(encoding="utf-8"))))
        if self._fail_texts.get(text, 0) > 0:
            self._fail_texts[text] -= 1
            raise RuntimeError(f"simulated crash while synthesizing {text!r}")
        from taleshelf.runners.base import SynthesisResult

        return SynthesisResult(samples=[0.25] * FAKE_CHUNK_SAMPLES, sample_rate=SAMPLE_RATE)

    def unload(self) -> None:
        self._events.append(("unload", self.model_key))


def make_factory(events: list, batch_dir: Path, fail_texts: dict):
    def factory(model_key: str) -> FakeRunner:
        runner = FakeRunner(events, batch_dir, fail_texts)
        runner.model_key = model_key
        return runner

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


def build_workspace(root: Path, *, jobs: list, refs: dict, protocol_version=1, ready=True) -> dict:
    """Create <root>/batches/bat_test with manifest (+ READY.json) and ref wavs."""
    workspace = root
    batch_dir = workspace / "batches" / "bat_test"
    (batch_dir / "refs").mkdir(parents=True, exist_ok=True)
    (batch_dir / "outbox").mkdir(parents=True, exist_ok=True)

    reference_voices = {}
    for sha256_name, text in refs.items():
        wav = batch_dir / "refs" / f"{sha256_name}.wav"
        write_wav(wav)
        reference_voices[sha256_name] = {"rel_path": f"refs/{sha256_name}.wav", "language": "zh", "transcript": text}

    manifest = {
        "protocol_version": protocol_version,
        "batch_id": "bat_test",
        "created_at_ms": 1796800000000,
        "reference_voices": reference_voices,
        "jobs": jobs,
    }
    (batch_dir / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False), encoding="utf-8")
    if ready:
        (batch_dir / "READY.json").write_text(json.dumps({"ready": True}), encoding="utf-8")
    models_dir = root / "models"
    models_dir.mkdir(parents=True, exist_ok=True)
    return {"workspace": workspace, "batch_dir": batch_dir, "models_dir": models_dir, "manifest": manifest}


def make_config(root: Path, **kwargs) -> WorkerConfig:
    return WorkerConfig(
        batches_dir=root / "batches",
        models_cache_dir=root / "models",
        **kwargs,
    )


def three_section_jobs() -> list:
    return [
        {
            "job_id": "cjob_1",
            "section_revision_id": "rev_1",
            "model_key": "cosyvoice3",
            "language": "zh",
            "ref_sha256": "ref_a",
            "chunks": [
                {"index": 0, "text": "这是第一节第一块。", "code_point_start": 0, "code_point_end": 9},
                {"index": 1, "text": "这是第一节第二块。", "code_point_start": 9, "code_point_end": 18},
            ],
        },
        {
            "job_id": "cjob_2",
            "section_revision_id": "rev_2",
            "model_key": "cosyvoice3",
            "language": "zh",
            "ref_sha256": "ref_a",
            "chunks": [{"index": 0, "text": "这是第二节。", "code_point_start": 0, "code_point_end": 6}],
        },
        {
            "job_id": "cjob_3",
            "section_revision_id": "rev_3",
            "model_key": "voxcpm2",
            "language": "zh",
            "ref_sha256": "ref_b",
            "chunks": [
                {"index": 0, "text": "这是第三节第一块。", "code_point_start": 0, "code_point_end": 10},
                {"index": 1, "text": "这是第三节第二块。", "code_point_start": 10, "code_point_end": 20},
            ],
        },
    ]


REFS = {"ref_a": "参考声音甲的转写文本。", "ref_b": "参考声音乙的转写文本。"}


# --- scenario 1: happy path, grouping, exact done payloads, heartbeat --------


def scenario_happy_path() -> None:
    print("scenario: happy path (3 sections across 2 models)")
    with tempfile.TemporaryDirectory(prefix="colab01_") as tmp:
        root = Path(tmp)
        ws = build_workspace(root, jobs=three_section_jobs(), refs=REFS)
        batch_dir = ws["batch_dir"]
        events: list = []
        shutdown_calls = []

        summary = run_worker(
            make_config(root),
            runner_factory=make_factory(events, batch_dir, {}),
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

        expected_gap_ms = INTER_CHUNK_SILENCE_MS
        for job_id, chunk_counts in (("cjob_1", 2), ("cjob_2", 1), ("cjob_3", 2)):
            done_file = batch_dir / "outbox" / f"section_{job_id}.done.json"
            mp3_file = batch_dir / "outbox" / f"section_{job_id}.mp3"
            check(done_file.is_file() and mp3_file.is_file(), f"{job_id}: mp3 + done.json exist")
            done = json.loads(done_file.read_text(encoding="utf-8"))
            mp3_bytes = mp3_file.read_bytes()
            total_samples = chunk_counts * FAKE_CHUNK_SAMPLES + (chunk_counts - 1) * SAMPLE_RATE * expected_gap_ms // 1000
            expected_mp3 = fake_encoder(b"\x00" * (total_samples * 2), SAMPLE_RATE, "192k")
            check(done["sha256"] == hashlib.sha256(mp3_bytes).hexdigest(), f"{job_id}: sha256 matches MP3 bytes")
            check(done["byte_size"] == len(mp3_bytes) == len(expected_mp3), f"{job_id}: byte_size exact")
            check(mp3_bytes == expected_mp3, f"{job_id}: encoder received exact PCM length ({total_samples} samples)")
            check(done["duration_ms"] == total_samples // (SAMPLE_RATE // 1000), f"{job_id}: duration_ms exact ({done['duration_ms']} ms)")
            expected_chunks = [FAKE_CHUNK_SAMPLES // (SAMPLE_RATE // 1000)] * chunk_counts
            if chunk_counts > 1:
                expected_chunks[-2] += expected_gap_ms
            check(done["chunk_durations_ms"] == expected_chunks, f"{job_id}: chunk_durations_ms exact ({done['chunk_durations_ms']})")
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


# --- scenario 2: interruption then resume -------------------------------------


def scenario_resume_after_crash() -> None:
    print("scenario: crash mid-batch, second run resumes exactly the missing section")
    with tempfile.TemporaryDirectory(prefix="colab01_") as tmp:
        root = Path(tmp)
        ws = build_workspace(root, jobs=three_section_jobs(), refs=REFS)
        batch_dir = ws["batch_dir"]

        events1: list = []
        shutdown1: list = []
        summary1 = run_worker(
            make_config(root),
            runner_factory=make_factory(events1, batch_dir, {"这是第二节。": 1}),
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
            runner_factory=make_factory(events2, batch_dir, {}),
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


# --- scenario 3: missing reference wav ----------------------------------------


def scenario_missing_ref_wav() -> None:
    print("scenario: missing reference WAV fails only the affected job")
    with tempfile.TemporaryDirectory(prefix="colab01_") as tmp:
        root = Path(tmp)
        ws = build_workspace(root, jobs=three_section_jobs(), refs=REFS)
        batch_dir = ws["batch_dir"]
        (batch_dir / "refs" / "ref_a.wav").unlink()

        logs: list = []
        events: list = []
        shutdown_calls: list = []
        summary = run_worker(
            make_config(root),
            runner_factory=make_factory(events, batch_dir, {}),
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


# --- scenario 4: protocol version mismatch ------------------------------------


def scenario_protocol_version_mismatch() -> None:
    print("scenario: manifest protocol_version != 1 is rejected without destroying runtime")
    with tempfile.TemporaryDirectory(prefix="colab01_") as tmp:
        root = Path(tmp)
        build_workspace(root, jobs=three_section_jobs(), refs=REFS, protocol_version=2)
        batch_dir = root / "batches" / "bat_test"

        logs: list = []
        events: list = []
        summary = run_worker(
            make_config(root),
            runner_factory=make_factory(events, batch_dir, {}),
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
            runner_factory=make_factory(events, batch_dir, {}),
            mp3_encoder=fake_encoder,
            shutdown=lambda: logs2.append("SHUTDOWN"),
            log=logs2.append,
        )
        check(logs2.count("SHUTDOWN") == 1, "DESTROY_ON_ERROR=true destroys runtime despite errors")
        check(summary2["shutdown_performed"], "summary reports shutdown performed")


# --- scenario 5: no pending batches + AUTO_SHUTDOWN switch ---------------------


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
        build_workspace(root, jobs=three_section_jobs(), refs=REFS, ready=False)
        calls3: list = []
        summary3 = run_worker(
            make_config(root),
            runner_factory=lambda key: (_ for _ in ()).throw(AssertionError("should not load")),
            mp3_encoder=fake_encoder,
            shutdown=lambda: calls3.append(1),
            log=lambda msg: None,
        )
        check(summary3["batches_processed"] == 0 and calls3 == [1], "batch without READY.json is never processed")


# --- scenario 6: unknown model_key --------------------------------------------


def scenario_unknown_model_key() -> None:
    print("scenario: unknown model_key fails that job with a clear error")
    with tempfile.TemporaryDirectory(prefix="colab01_") as tmp:
        root = Path(tmp)
        jobs = three_section_jobs()
        jobs.append({
            "job_id": "cjob_9",
            "section_revision_id": "rev_9",
            "model_key": "some-other-model",
            "language": "zh",
            "ref_sha256": "ref_b",
            "chunks": [{"index": 0, "text": "这是测试。", "code_point_start": 0, "code_point_end": 5}],
        })
        ws = build_workspace(root, jobs=jobs, refs=REFS)
        batch_dir = ws["batch_dir"]

        logs: list = []
        events: list = []

        def factory(model_key: str):
            if model_key in ("cosyvoice3", "voxcpm2"):
                runner = FakeRunner(events, batch_dir, {})
                runner.model_key = model_key
                return runner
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


# --- scenario 7: runner registry sanity ----------------------------------------


def scenario_registry() -> None:
    print("scenario: runner registry covers the five whitelisted model keys")
    keys = known_model_keys()
    check(set(keys) == {"cosyvoice3", "voxcpm2", "indextts2", "qwen3-tts", "omnivoice"}, "whitelist matches TTS-17/18")
    for key in (*keys, "qwen3_tts"):
        runner = build_runner(key)
        check(type(runner).__name__.endswith("Runner"), f"build_runner('{key}') -> {type(runner).__name__}")
    try:
        build_runner("nope")
        check(False, "unknown key raises ValueError")
    except ValueError:
        check(True, "unknown key raises ValueError")


# --- scenario 8: real ffmpeg encoder (optional) --------------------------------


def scenario_real_ffmpeg() -> None:
    print("scenario: real ffmpeg MP3 encoder (skipped without ffmpeg)")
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
        out = subprocess.run(
            ["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "json", str(probe_path)],
            capture_output=True, text=True,
        )
        duration = float(json.loads(out.stdout)["format"]["duration"])
        check(abs(duration - seconds) < 0.1, f"ffprobe duration ~{seconds}s (got {duration:.3f}s)")


def main() -> int:
    scenario_happy_path()
    scenario_resume_after_crash()
    scenario_missing_ref_wav()
    scenario_protocol_version_mismatch()
    scenario_no_batches()
    scenario_unknown_model_key()
    scenario_registry()
    scenario_real_ffmpeg()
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
