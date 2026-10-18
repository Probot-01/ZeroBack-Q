"""Stream-state snapshots every N tiles, so a killed run resumes to identical output (plan 1.1).

A stream run processes tiles in a fixed order. After every `every` tiles it writes, atomically,
the processor state plus the number of output lines written so far. On restart it loads the
latest snapshot, truncates the output file to that many lines, and continues from the next tile.
Output written after the last snapshot is discarded and recomputed, so the final file is the
same as an uninterrupted run, byte for byte, provided the processor is deterministic.
"""
from __future__ import annotations

import json
import os
import pickle
from pathlib import Path
from typing import Any, Callable, Iterable, Protocol


class StreamProcessor(Protocol):
    def step(self, tile: Any) -> dict[str, Any]: ...
    def get_state(self) -> Any: ...
    def set_state(self, state: Any) -> None: ...


def _atomic_write_bytes(path: Path, data: bytes) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "wb") as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
    tmp.replace(path)


def _truncate_lines(path: Path, n_lines: int) -> None:
    if not path.exists():
        return
    with open(path, "rb") as f:
        lines = f.readlines()[:n_lines]
    _atomic_write_bytes(path, b"".join(lines))


def run_stream(tiles: Iterable[Any], processor: StreamProcessor, out_dir: Path, every: int = 50,
               on_tile: Callable[[int], None] | None = None) -> Path:
    """Run `processor` over `tiles`, writing one JSON line per tile to out_dir/outputs.jsonl."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / "outputs.jsonl"
    snap = out_dir / "snapshot.pkl"

    start = 0
    if snap.exists():
        saved = pickle.loads(snap.read_bytes())
        processor.set_state(saved["state"])
        start = saved["next_index"]
        _truncate_lines(out, saved["lines"])
    elif out.exists():
        out.unlink()

    lines = start
    with open(out, "a") as f:
        for i, tile in enumerate(tiles):
            if i < start:
                continue
            f.write(json.dumps(processor.step(tile), sort_keys=True) + "\n")
            lines += 1
            if on_tile is not None:
                on_tile(i)
            if (i + 1) % every == 0:
                f.flush()
                os.fsync(f.fileno())
                _atomic_write_bytes(snap, pickle.dumps(
                    {"state": processor.get_state(), "next_index": i + 1, "lines": lines}))
    (out_dir / "DONE").write_text(str(lines))
    return out
