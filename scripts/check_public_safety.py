"""Pre-commit and pre-push safety checks for keeping colab-toolkit safe as a public repo."""

from __future__ import annotations

import argparse
import ast
import json
import re
import subprocess
import sys
from pathlib import Path
from typing import Iterable, List, Tuple

REPO_ROOT = Path(__file__).resolve().parent.parent

FORBIDDEN_EXACT_NAMES = {
    ".env",
    ".netrc",
    "_netrc",
    "cookies.txt",
}

FORBIDDEN_DIR_NAMES = {
    "secrets",
    "private",
    "inputs",
    "outputs",
    "local_drive",
    "private_assets",
    "samples",
    "pretrained_models",
    "models",
    "checkpoints",
    "weights",
    "logs",
}

FORBIDDEN_EXTENSIONS = {
    ".pem",
    ".key",
    ".p12",
    ".pfx",
    ".age",
    ".gpg",
    ".asc",
    ".keychain",
    ".cookies",
    ".wav",
    ".mp3",
    ".flac",
    ".m4a",
    ".ogg",
    ".aac",
    ".mp4",
    ".mov",
    ".mkv",
    ".avi",
    ".webm",
    ".safetensors",
    ".pt",
    ".pth",
    ".bin",
    ".ckpt",
    ".onnx",
    ".engine",
    ".trt",
    ".log",
}

SECRET_PATTERNS: Tuple[Tuple[str, re.Pattern[str]], ...] = (
    ("HuggingFace token", re.compile(r"\bhf_[A-Za-z0-9]{20,}\b")),
    ("OpenAI-style key", re.compile(r"\bsk-[A-Za-z0-9_-]{20,}\b")),
    ("GitHub classic/OAuth token", re.compile(r"\bgh[pousr]_[A-Za-z0-9]{20,}\b")),
    ("GitHub fine-grained PAT", re.compile(r"\bgithub_pat_[A-Za-z0-9_]{20,}\b")),
    ("Google API key", re.compile(r"\bAIza[0-9A-Za-z_-]{30,}\b")),
    ("Private key block", re.compile(r"-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----")),
    (
        "Hardcoded credential assignment",
        re.compile(
            r"""(?i)\b(hf_token|modelscope_api_token|api_key|secret_key|access_token|password)\b[ \t]*[:=][ \t]*["']?([A-Za-z0-9_\-\.]{12,})["']?"""
        ),
    ),
    ("Local macOS/Windows home path", re.compile(r"(/Users/[A-Za-z0-9._-]+|C:\\\\Users\\\\[A-Za-z0-9._-]+)")),
    ("Live Gradio session URL", re.compile(r"https://[a-f0-9]{8,}\.gradio\.live")),
)

GITIGNORE_PROBE_PATHS = (
    ".env",
    "secrets/key.json",
    "client_secret_123.json",
    "private/notes.txt",
    "cosyvoice3/config.local.json",
    "local_drive/ColabWorkspace/test.wav",
    "outputs/test.wav",
    "inputs/ref.wav",
    "pretrained_models/llm.pt",
    ".DS_Store",
)


def run_git(args: List[str]) -> str:
    """Run a git command in REPO_ROOT and return stdout."""
    res = subprocess.run(
        ["git", *args],
        cwd=REPO_ROOT,
        check=True,
        capture_output=True,
        text=True,
    )
    return res.stdout


def list_target_files(staged: bool) -> List[Path]:
    """Return tracked files or currently staged files."""
    if staged:
        out = run_git(["diff", "--cached", "--name-only", "--diff-filter=ACMR"])
    else:
        out = run_git(["ls-files"])
    return [REPO_ROOT / line for line in out.splitlines() if line.strip()]


def check_forbidden_path(rel_path: Path) -> List[str]:
    """Ensure a file path is not a sensitive, media, local-only, or weight artifact."""
    errors: List[str] = []
    name = rel_path.name
    if name in FORBIDDEN_EXACT_NAMES or (name.startswith(".env.") and name != ".env.example"):
        errors.append(f"{rel_path}: forbidden environment/credential file")
    if ".local." in name or name.startswith("config.local.") or ".private." in name:
        errors.append(f"{rel_path}: forbidden local/private config file")
    if any(part in FORBIDDEN_DIR_NAMES for part in rel_path.parts[:-1]):
        errors.append(f"{rel_path}: located inside forbidden private/cache directory")
    if rel_path.suffix.lower() in FORBIDDEN_EXTENSIONS:
        errors.append(f"{rel_path}: forbidden sensitive/media/model file extension ({rel_path.suffix})")
    return errors


def check_text_secrets(rel_path: Path, text: str) -> List[str]:
    """Scan text content for secret tokens, live URLs, and personal local paths."""
    errors: List[str] = []
    for label, pattern in SECRET_PATTERNS:
        for match in pattern.finditer(text):
            snippet = match.group(0)
            if "your_" in snippet.lower() or "example" in snippet.lower():
                continue
            errors.append(f"{rel_path}: matched {label}: {snippet[:40]}...")
    return errors


def strip_colab_magics(source: str) -> str:
    """Replace Jupyter/Colab shell and magic lines while preserving indentation."""
    cleaned: List[str] = []
    for line in source.splitlines():
        stripped = line.lstrip()
        if stripped.startswith(("!", "%")):
            indent = line[: len(line) - len(stripped)]
            cleaned.append(f"{indent}pass")
        else:
            cleaned.append(line)
    return "\n".join(cleaned)


def check_notebook(rel_path: Path, raw_text: str) -> List[str]:
    """Validate notebook JSON, stripped outputs/provenance, and Python cell syntax."""
    errors: List[str] = []
    try:
        nb = json.loads(raw_text)
    except json.JSONDecodeError as exc:
        return [f"{rel_path}: invalid JSON ({exc})"]

    provenance = nb.get("metadata", {}).get("colab", {}).get("provenance")
    if provenance:
        errors.append(f"{rel_path}: metadata.colab.provenance must be empty before commit")

    for idx, cell in enumerate(nb.get("cells", [])):
        if cell.get("cell_type") != "code":
            continue
        if cell.get("outputs"):
            errors.append(f"{rel_path}: cell {idx} has non-empty outputs (clear outputs before commit)")
        if cell.get("execution_count") is not None:
            errors.append(f"{rel_path}: cell {idx} has non-null execution_count")
        src = "".join(cell.get("source", []))
        try:
            ast.parse(strip_colab_magics(src))
        except SyntaxError as exc:
            errors.append(f"{rel_path}: cell {idx} syntax error: {exc}")
    return errors


def check_gitignore_probes() -> List[str]:
    """Verify representative sensitive paths are ignored by .gitignore."""
    errors: List[str] = []
    for probe in GITIGNORE_PROBE_PATHS:
        res = subprocess.run(
            ["git", "check-ignore", "-q", probe],
            cwd=REPO_ROOT,
            capture_output=True,
        )
        if res.returncode != 0:
            errors.append(f".gitignore probe failed: '{probe}' is NOT ignored")
    return errors


def inspect_files(paths: Iterable[Path]) -> List[str]:
    """Run path, secret, and notebook checks across target files."""
    errors: List[str] = []
    for abs_path in paths:
        rel_path = abs_path.relative_to(REPO_ROOT)
        errors.extend(check_forbidden_path(rel_path))
        if not abs_path.is_file():
            continue
        try:
            text = abs_path.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            errors.append(f"{rel_path}: non-UTF-8 binary file is not allowed in public repo")
            continue

        errors.extend(check_text_secrets(rel_path, text))
        if rel_path.suffix == ".ipynb":
            errors.extend(check_notebook(rel_path, text))
    return errors


def main() -> int:
    parser = argparse.ArgumentParser(description="Check colab-toolkit for secret/data leaks.")
    parser.add_argument("--staged", action="store_true", help="Only inspect staged files.")
    args = parser.parse_args()

    files = list_target_files(staged=args.staged)
    errors = inspect_files(files)
    if not args.staged:
        errors.extend(check_gitignore_probes())

    if errors:
        print("[FAIL] Public safety check failed:", file=sys.stderr)
        for err in errors:
            print(f"  - {err}", file=sys.stderr)
        return 1

    scope = "staged" if args.staged else "tracked"
    print(f"[OK] Public safety check passed ({len(files)} {scope} files checked).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
