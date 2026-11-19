"""Run manifests: one append-only JSON file per step execution (DESIGN.md §1),
plus manifests/index.jsonl for fast signature lookup and lineage walking.
Losing the tracker must lose zero provenance — these files are the source of truth.
"""

from __future__ import annotations

import fcntl
import json
import os
import subprocess
import uuid
import warnings
from importlib import metadata
from pathlib import Path


def _git(*args: str, cwd: Path | None = None) -> str | None:
    try:
        out = subprocess.run(["git", *args], capture_output=True, text=True, check=True, cwd=cwd)
        return out.stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def git_commit(cwd: Path | None = None) -> str | None:
    return _git("rev-parse", "HEAD", cwd=cwd)


def git_dirty(cwd: Path | None = None) -> bool | None:
    """True if tracked files differ from HEAD: the commit alone does not describe
    what ran. None = no git."""
    out = _git("status", "--porcelain", "--untracked-files=no", cwd=cwd)
    return None if out is None else bool(out)


def mlpipe_info() -> dict:
    """Which mlpipe ran. In a host repo the project's git says nothing about it.
    commit/dirty only for a source checkout (src layout); an installed copy
    inside some other repo's venv must not report that repo's HEAD."""
    try:
        version = metadata.version("mlpipe")
    except metadata.PackageNotFoundError:
        version = None
    root = Path(__file__).resolve().parents[3]  # <checkout>/src/mlpipe/core/manifest.py
    checkout = (root / ".git").exists() and (root / "src" / "mlpipe").is_dir()
    return {
        "version": version,
        "commit": git_commit(root) if checkout else None,
        "dirty": git_dirty(root) if checkout else None,
    }


class ManifestLog:
    def __init__(self, root: Path | str) -> None:
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.index = self.root / "index.jsonl"
        # entries() cache: records parsed so far, bytes consumed, which file
        self._seen: list[dict] = []
        self._offset = 0
        self._file: tuple[int, int] | None = None

    def write(self, record: dict) -> Path:
        record = dict(record)
        record["manifest_id"] = uuid.uuid4().hex
        path = self.root / f"{record['step']}_{record['manifest_id']}.json"
        path.write_text(json.dumps(record, indent=2, sort_keys=True))
        line = json.dumps(record, sort_keys=True) + "\n"
        with self.index.open("a+b") as f:
            # concurrent writers (parallel trials, two agents) must not interleave
            fcntl.flock(f, fcntl.LOCK_EX)
            try:
                # A writer killed mid-line leaves no newline; appending straight
                # after it would merge this record into the torn one and lose both.
                size = f.seek(0, os.SEEK_END)
                if size:
                    f.seek(size - 1)
                    if f.read(1) != b"\n":
                        line = "\n" + line
                f.write(line.encode())
                f.flush()
            finally:
                fcntl.flock(f, fcntl.LOCK_UN)
        return path

    def entries(self) -> list[dict]:
        """Every record, oldest first. Every cache lookup reads the log, so only
        bytes appended since the last call are parsed; a replaced or shrunk file
        is read again from the start."""
        try:
            f = self.index.open("rb")
        except FileNotFoundError:
            self._seen, self._offset, self._file = [], 0, None
            return []
        with f:
            st = os.fstat(f.fileno())
            if (st.st_dev, st.st_ino) != self._file or st.st_size < self._offset:
                self._seen, self._offset, self._file = [], 0, (st.st_dev, st.st_ino)
            f.seek(self._offset)
            data = f.read()
        # A line without its newline may still be being written by another
        # process: leave it for the next call rather than parse half a record.
        complete = data[: data.rfind(b"\n") + 1]
        for line in complete.splitlines():
            try:
                self._seen.append(json.loads(line))
            except ValueError:  # a torn line (killed writer) must not stop every lookup
                if line.strip():
                    warnings.warn(f"{self.index}: skipping an unparsable line "
                                  f"({line[:40]!r}...)", stacklevel=2)
        self._offset += len(complete)
        return list(self._seen)

    def find_cached(self, signature: str) -> dict | None:
        """Latest completed execution with this signature, if any."""
        for m in reversed(self.entries()):
            if m["signature"] == signature and m["status"] in ("success", "cached"):
                return m
        return None

    def lineage(self, content_hash: str) -> list[dict]:
        """Manifests from the producer of content_hash back to raw inputs.
        Pass-through steps re-emit an input hash, so a hash can have several
        producers: for a manifest's inputs, the producer must come earlier."""
        done = [m for m in self.entries() if m["status"] in ("success", "cached")]
        producers: dict[str, list[int]] = {}
        for i, m in enumerate(done):
            for h in m["outputs"].values():
                producers.setdefault(h, []).append(i)
        chain: list[dict] = []
        seen: set[str] = set()
        frontier = [(content_hash, len(done))]
        while frontier:
            h, before = frontier.pop(0)
            earlier = [i for i in producers.get(h, []) if i < before]
            if not earlier:
                continue
            # the execution that computed it, not a later cache hit: its commit is
            # the provenance (numerai work/0013); same signature, same inputs
            computed = [i for i in earlier if done[i]["status"] == "success"]
            i = max(computed or earlier)
            m = done[i]
            if m["manifest_id"] in seen:
                continue
            seen.add(m["manifest_id"])
            chain.append(m)
            frontier.extend((ih, i) for ih in m["inputs"].values())
        return chain
