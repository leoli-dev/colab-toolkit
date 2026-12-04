"""Shared utilities for Google Colab notebooks (Drive persistence, GPU checks, auto-cleanup)."""

from __future__ import annotations

import os
import shutil
import sys
import time
from pathlib import Path
from typing import Dict


def is_colab() -> bool:
    """Return True when running inside a Google Colab runtime."""
    return "google.colab" in sys.modules or os.path.exists("/content")


def check_gpu() -> Dict[str, object]:
    """Inspect available CUDA GPU and return basic hardware metadata."""
    try:
        import torch
    except ImportError:
        print("[GPU] PyTorch not installed yet.")
        return {"available": False, "name": None, "vram_gb": 0.0}

    if not torch.cuda.is_available():
        print("[GPU] No CUDA GPU detected. Running on CPU.")
        return {"available": False, "name": "CPU", "vram_gb": 0.0}

    name = torch.cuda.get_device_name(0)
    vram_gb = round(torch.cuda.get_device_properties(0).total_memory / (1024**3), 2)
    print(f"[GPU] Active accelerator: {name} ({vram_gb} GB VRAM)")
    return {"available": True, "name": name, "vram_gb": vram_gb}


def mount_drive(mount_point: str = "/content/drive") -> Path:
    """Mount Google Drive in Colab; returns local workspace fallback outside Colab."""
    if not is_colab():
        fallback = Path.cwd() / "local_drive"
        fallback.mkdir(parents=True, exist_ok=True)
        print(f"[Drive] Not in Colab; using local directory: {fallback}")
        return fallback

    from google.colab import drive

    drive_path = Path(mount_point)
    if not (drive_path / "MyDrive").exists():
        drive.mount(mount_point)
    else:
        print(f"[Drive] Already mounted at {mount_point}")
    return drive_path / "MyDrive"


def setup_workspace(project_name: str, drive_root: Path | None = None) -> Dict[str, Path]:
    """Create persistent Drive directories for models, inputs, and outputs."""
    root = drive_root if drive_root is not None else mount_drive()
    base = root / "ColabWorkspace" / project_name
    dirs = {
        "base": base,
        "models": base / "models",
        "inputs": base / "inputs",
        "outputs": base / "outputs",
    }
    for path in dirs.values():
        path.mkdir(parents=True, exist_ok=True)
    print(f"[Workspace] Persistent directories ready under: {base}")
    return dirs


def ensure_symlink(target: Path, link_path: Path, overwrite: bool = False) -> None:
    """Point link_path to target directory, replacing an empty dir (or any dir if overwrite=True)."""
    link_path.parent.mkdir(parents=True, exist_ok=True)
    if link_path.is_symlink():
        if link_path.resolve() == target.resolve():
            return
        link_path.unlink()
    elif link_path.exists() and not any(link_path.iterdir()):
        link_path.rmdir()
    elif link_path.exists():
        if overwrite:
            shutil.rmtree(link_path)
        else:
            raise FileExistsError(f"Non-empty path already exists at {link_path}")

    link_path.symlink_to(target, target_is_directory=True)


def unassign_runtime(delay_seconds: int = 3) -> None:
    """Flush output, wait briefly for Drive sync, and delete the Colab runtime."""
    sys.stdout.flush()
    sys.stderr.flush()
    if delay_seconds > 0:
        print(f"[Cleanup] Waiting {delay_seconds}s for Google Drive sync before unassigning runtime...")
        time.sleep(delay_seconds)

    if not is_colab():
        print("[Cleanup] Not running in Colab; skipping runtime.unassign().")
        return

    from google.colab import runtime

    print("[Cleanup] Disconnecting and deleting Colab runtime now.")
    runtime.unassign()
