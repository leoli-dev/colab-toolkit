"""Batch CosyVoice 3 TTS inference runner with Drive output saving and optional runtime cleanup."""

from __future__ import annotations

import argparse
import json
import os
import sys
import traceback
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict

SYSTEM_PREFIX = "You are a helpful assistant."
PROMPT_DELIM = "<|endofprompt|>"


def format_cosyvoice3_prompt(text: str, system_prefix: str = SYSTEM_PREFIX) -> str:
    """Prepend the CosyVoice 3 prompt header if not already present."""
    if PROMPT_DELIM in text:
        return text
    return f"{system_prefix}{PROMPT_DELIM}{text}"


def format_cosyvoice3_instruct(instruct: str, system_prefix: str = SYSTEM_PREFIX) -> str:
    """Format instruction text with the CosyVoice 3 delimiter."""
    if PROMPT_DELIM in instruct:
        return instruct
    instruct = instruct.strip()
    prefix = f"{system_prefix} {instruct}".strip()
    return f"{prefix}{PROMPT_DELIM}"


def patch_torchaudio_io() -> None:
    """Fall back to soundfile when torchaudio 2.9+ drops legacy backends/info or lacks torchcodec."""
    import soundfile as sf
    import torch
    import torchaudio

    if getattr(torchaudio.load, "_colab_patched", False):
        return

    orig_load = torchaudio.load

    def compat_load(uri: Any, *args: Any, **kwargs: Any):
        try:
            return orig_load(uri, *args, **kwargs)
        except Exception:
            data, sr = sf.read(str(uri), dtype="float32", always_2d=True)
            tensor = torch.from_numpy(data.T.copy())
            return tensor, sr

    compat_load._colab_patched = True  # type: ignore[attr-defined]
    torchaudio.load = compat_load

    orig_info = getattr(torchaudio, "info", None)

    def compat_info(uri: Any, *args: Any, **kwargs: Any):
        if orig_info is not None:
            try:
                return orig_info(uri, *args, **kwargs)
            except Exception:
                pass
        info = sf.info(str(uri))
        return SimpleNamespace(
            sample_rate=info.samplerate,
            num_frames=info.frames,
            num_channels=info.channels,
        )

    torchaudio.info = compat_info  # type: ignore[attr-defined]


def save_wav(out_path: Path, speech_tensor: Any, sample_rate: int) -> None:
    """Save a [channels, samples] torch tensor to WAV using soundfile."""
    import soundfile as sf

    audio = speech_tensor.detach().cpu().numpy()
    if audio.ndim == 2:
        audio = audio.T
    sf.write(str(out_path), audio, sample_rate)


def run_task(cosyvoice: Any, task: Dict[str, Any], output_dir: Path, torchaudio_mod: Any = None) -> list[Path]:
    """Execute one TTS task dict and save generated audio chunks to output_dir."""
    mode = task.get("mode", "zero_shot")
    name = task.get("name", f"tts_{datetime.now().strftime('%Y%m%d_%H%M%S')}")
    tts_text = task["tts_text"]
    prompt_wav = task.get("prompt_wav", "./asset/zero_shot_prompt.wav")
    stream = bool(task.get("stream", False))

    if mode == "zero_shot":
        prompt_text = format_cosyvoice3_prompt(task.get("prompt_text", ""))
        iterator = cosyvoice.inference_zero_shot(tts_text, prompt_text, prompt_wav, stream=stream)
    elif mode == "cross_lingual":
        prompt_text = format_cosyvoice3_prompt(tts_text)
        iterator = cosyvoice.inference_cross_lingual(prompt_text, prompt_wav, stream=stream)
    elif mode == "instruct2":
        instruct_text = format_cosyvoice3_instruct(task.get("instruct_text", ""))
        iterator = cosyvoice.inference_instruct2(tts_text, instruct_text, prompt_wav, stream=stream)
    else:
        raise ValueError(f"Unsupported mode: {mode}")

    saved_files: list[Path] = []
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    for idx, chunk in enumerate(iterator):
        out_path = output_dir / f"{name}_{timestamp}_{idx}.wav"
        save_wav(out_path, chunk["tts_speech"], cosyvoice.sample_rate)
        saved_files.append(out_path)
        print(f"[Saved] {out_path}")
    return saved_files


def main() -> None:
    parser = argparse.ArgumentParser(description="Run batch CosyVoice 3 inference from a JSON config.")
    parser.add_argument("--config", required=True, help="Path to JSON config file (e.g. config.local.json)")
    parser.add_argument("--cosyvoice-dir", default="/content/CosyVoice", help="Path to cloned CosyVoice repo")
    args = parser.parse_args()

    config_path = Path(args.config).resolve()
    config = json.loads(config_path.read_text(encoding="utf-8"))

    cosyvoice_dir = Path(args.cosyvoice_dir).resolve()
    sys.path.insert(0, str(cosyvoice_dir))
    sys.path.insert(0, str(cosyvoice_dir / "third_party" / "Matcha-TTS"))

    from cosyvoice.cli.cosyvoice import AutoModel

    repo_root = Path(__file__).resolve().parent.parent
    sys.path.insert(0, str(repo_root))
    from common.colab_utils import unassign_runtime

    output_dir = Path(config.get("output_dir", "./outputs")).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    model_dir = config.get("model_dir", "pretrained_models/Fun-CosyVoice3-0.5B")

    # Resolve relative paths like ./asset/zero_shot_prompt.wav against cosyvoice_dir
    os.chdir(cosyvoice_dir)

    succeeded = False
    try:
        patch_torchaudio_io()
        print(f"[Model] Loading {model_dir}...")
        cosyvoice = AutoModel(model_dir=model_dir)
        for task in config.get("tasks", []):
            run_task(cosyvoice, task, output_dir)
        succeeded = True
    except Exception:
        traceback.print_exc()
        sys.stdout.flush()
        sys.stderr.flush()
        raise
    finally:
        if config.get("auto_unassign", False):
            if succeeded:
                unassign_runtime(delay_seconds=3)
            else:
                print("[Cleanup] Task failed; keeping runtime alive so you can inspect the traceback.")


if __name__ == "__main__":
    main()
