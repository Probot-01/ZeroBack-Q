"""Git commit, environment-lock hash and machine info for run records (plan 9.2)."""
from __future__ import annotations

import hashlib
import platform
import subprocess
from pathlib import Path

from .config import REPO_ROOT


def git_commit(root: Path = REPO_ROOT) -> str:
    try:
        sha = subprocess.run(["git", "rev-parse", "HEAD"], cwd=root, capture_output=True,
                             text=True, check=True).stdout.strip()
        dirty = subprocess.run(["git", "status", "--porcelain"], cwd=root, capture_output=True,
                               text=True, check=True).stdout.strip()
        return sha + ("-dirty" if dirty else "")
    except (subprocess.CalledProcessError, FileNotFoundError):
        return "unknown"


def git_tag_exists(tag: str, root: Path = REPO_ROOT) -> bool:
    r = subprocess.run(["git", "rev-parse", "-q", "--verify", f"refs/tags/{tag}"], cwd=root,
                       capture_output=True, text=True)
    return r.returncode == 0


def file_sha256(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while block := f.read(chunk):
            h.update(block)
    return h.hexdigest()


def env_lock_hash(root: Path = REPO_ROOT) -> str:
    h = hashlib.sha256()
    for name in sorted(p.name for p in root.glob("requirements*.lock")):
        h.update((root / name).read_bytes())
    return h.hexdigest()


def machine_info() -> dict:
    info = {"python": platform.python_version(), "platform": platform.platform(),
            "device": "cpu"}
    try:
        import torch
        if torch.cuda.is_available():
            info["device"] = torch.cuda.get_device_name(0)
        info["torch"] = torch.__version__
    except ImportError:
        pass
    return info
