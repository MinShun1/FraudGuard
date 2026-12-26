"""Stage B search journals: continuing an interrupted search safely (protocol A1.12).

Each search (one model type x one strategy) has an append-only JSON Lines journal. A trial's
line is written, flushed and synced the moment the trial finishes, so a stopped run loses at
most the trial that was running. A later run continues a search from its journal only if
nothing that could change a trial's outcome has changed: the fingerprint on the journal's first
line (git commit, source files, configuration, lockfile, data, folds, search settings, sampler
seed, library versions, platform, Stage B shortlist) must equal the current one exactly.
``fraudguard.models.tuning`` then replays the search: the seeded sampler is asked for every
journaled trial again and must propose exactly the recorded parameters and reach exactly the
recorded random-number state before the recorded outcome is told to it.

Integrity: every line is canonical JSON carrying its own SHA-256 digest, its sequence number and
the digest of the line before it, so an edited, deleted, reordered or damaged line is refused.
This detects accidents and manual edits; it is not a signature: someone who recomputes every
digest can forge a journal (``docs/methodology/stage_b_resume.md``). A last line without its
newline is a write that was cut off: its trial is unfinished and runs again, and the cut-off
bytes are kept in a side file before anything is appended.

One writer at a time: a journal is written only while its lock file is held. The lock is an
operating-system lock, so it is released when its process ends, even by a crash.
"""

from __future__ import annotations

import hashlib
import json
import os
import platform
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Any, BinaryIO

import numpy as np

import fraudguard
from fraudguard.config import Project
from fraudguard.provenance import head_commit, library_versions, sha256_file

if sys.platform == "win32":
    import msvcrt
else:
    import fcntl

JOURNAL_FORMAT = 1
KINDS: frozenset[str] = frozenset({"header", "trial", "memory_abort", "resume", "end"})
_RESERVED: frozenset[str] = frozenset({"seq", "kind", "prev", "digest", "written_utc"})
#: Libraries a trial's outcome may depend on beyond those of every provenance record.
EXTRA_LIBRARIES: tuple[str, ...] = ("scipy", "pyarrow", "joblib")
#: Files outside ``configs/`` whose content decides what a run does.
ROOT_FILES: tuple[str, ...] = ("pyproject.toml", "uv.lock", "dvc.yaml")


class JournalError(RuntimeError):
    """A search journal refused the run: nothing was reused or overwritten (stop and ask)."""


class JournalLockedError(JournalError):
    """Another process holds the journal (or Stage B): two writers are never allowed."""


class JournalCorruptError(JournalError):
    """A complete line is damaged, edited, missing or out of order."""


class FingerprintMismatchError(JournalError):
    """The journal was written under other code, configuration, data or settings."""


class ReplayMismatchError(JournalError):
    """Replaying the journal did not reproduce the recorded search."""


class MemoryAbortPendingError(JournalError):
    """The search ended with a memory stop that the owner has not approved re-running."""


class ResumeRequiredError(JournalError):
    """Journals of an earlier run exist, but continuing them was not requested."""


class NothingToResumeError(JournalError):
    """Continuing was requested, but there is no journal to continue."""


class FailedTrialPendingError(JournalError):
    """The search stopped at a failed trial that the owner has not approved continuing past
    (protocol A1.14)."""


# ------------------------------------------------------------------------ canonical JSON


def _json_default(value: Any) -> Any:
    if isinstance(value, np.bool_):
        return bool(value)
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        return float(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, Path):
        return value.as_posix()
    raise TypeError(f"cannot write {type(value).__name__} to a journal")


def canonical_json(value: Any) -> str:
    """The one text form of ``value``: sorted keys, no spaces, ASCII, exact float repr."""
    return json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
        allow_nan=True,
        default=_json_default,
    )


def plain(value: Any) -> Any:
    """``value`` exactly as a journal gives it back (JSON types; floats round-trip exactly)."""
    return json.loads(canonical_json(value))


def entry_digest(entry: dict[str, Any]) -> str:
    body = {key: value for key, value in entry.items() if key != "digest"}
    return hashlib.sha256(canonical_json(body).encode("ascii")).hexdigest()


def fingerprint_sha256(fingerprint: dict[str, Any]) -> str:
    return hashlib.sha256(canonical_json(fingerprint).encode("ascii")).hexdigest()


def fingerprint_differences(recorded: Any, current: Any, prefix: str = "") -> list[str]:
    """Dotted paths of the fingerprint fields that differ (empty when equal)."""
    if isinstance(recorded, dict) and isinstance(current, dict):
        differences: list[str] = []
        for key in sorted(set(recorded) | set(current)):
            path = f"{prefix}.{key}" if prefix else str(key)
            if key not in recorded or key not in current:
                differences.append(path)
            else:
                differences.extend(fingerprint_differences(recorded[key], current[key], path))
        return differences
    return [] if canonical_json(recorded) == canonical_json(current) else [prefix or "<all>"]


def _now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


# ---------------------------------------------------------------------------- fingerprint


def _stream_sha256(path: Path) -> str | None:
    if not path.is_file():
        return None
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def code_sha256(package_dir: Path | None = None) -> str:
    """SHA-256 over the running package's files (relative path and content), without git."""
    root = package_dir or Path(fraudguard.__file__).resolve().parent
    digest = hashlib.sha256()
    for path in sorted(root.rglob("*")):
        if not path.is_file() or "__pycache__" in path.parts or path.suffix == ".pyc":
            continue
        digest.update(path.relative_to(root).as_posix().encode("utf-8") + b"\0")
        digest.update(hashlib.sha256(path.read_bytes()).digest())
    return digest.hexdigest()


def journal_libraries() -> dict[str, str]:
    versions = library_versions()
    for name in EXTRA_LIBRARIES:
        try:
            versions[name] = version(name)
        except PackageNotFoundError:
            versions[name] = "not installed"
    return versions


def environment_fingerprint(project: Project, *, shortlist: Sequence[str]) -> dict[str, Any]:
    """Everything outside a search's own settings that its trials' outcomes may depend on.

    The data entry hashes the bytes of the processed Parquet file, as DVC's own check does; no
    rows are decoded.
    """
    configs = sorted(project.path("configs").glob("*.yaml"))
    files = {f"configs/{path.name}": sha256_file(path) for path in configs}
    files |= {name: sha256_file(project.path(name)) for name in ROOT_FILES}
    dataset = project.data.dataset
    return plain(
        {
            "git_commit": head_commit(project.root),
            "code_sha256": code_sha256(),
            "files_sha256": files,
            "dataset": {
                "pinned_csv_sha256": dataset.sha256,
                "processed_file": Path(dataset.processed_path).as_posix(),
                "processed_sha256": _stream_sha256(project.path(dataset.processed_path)),
            },
            "development_folds": [
                {"fit_months": list(fold.fit_months), "eval_months": list(fold.eval_months)}
                for fold in project.data.development_folds
            ],
            "python": platform.python_version(),
            "libraries": journal_libraries(),
            "platform": {
                "system": platform.system(),
                "machine": platform.machine(),
                "processor": platform.processor(),
            },
            "stage_b_shortlist": list(shortlist),
        }
    )


# --------------------------------------------------------------------------------- locks

if sys.platform == "win32":

    def _lock(fd: int) -> None:
        os.lseek(fd, 0, os.SEEK_SET)
        msvcrt.locking(fd, msvcrt.LK_NBLCK, 1)

    def _unlock(fd: int) -> None:
        os.lseek(fd, 0, os.SEEK_SET)
        msvcrt.locking(fd, msvcrt.LK_UNLCK, 1)

else:

    def _lock(fd: int) -> None:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)

    def _unlock(fd: int) -> None:
        fcntl.flock(fd, fcntl.LOCK_UN)


class FileLock:
    """An exclusive, non-blocking operating-system lock on ``path``.

    It is released by :meth:`release` or when the holding process ends. The lock file itself
    stays (removing it could race with another process taking the lock).
    """

    def __init__(self, path: Path, what: str) -> None:
        self.path = path
        self.what = what
        self._fd: int | None = None

    def acquire(self) -> FileLock:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        fd = os.open(self.path, os.O_RDWR | os.O_CREAT, 0o644)
        try:
            _lock(fd)
        except OSError as exc:
            os.close(fd)
            raise JournalLockedError(
                f"{self.what} is in use by another process (lock {self.path.name}); "
                "two writers are never allowed"
            ) from exc
        self._fd = fd
        return self

    def release(self) -> None:
        if self._fd is None:
            return
        try:
            _unlock(self._fd)
        finally:
            os.close(self._fd)
            self._fd = None

    def __enter__(self) -> FileLock:
        return self.acquire()

    def __exit__(self, *exc_info: object) -> None:
        self.release()


def lock_path(path: Path) -> Path:
    return path.with_name(path.name + ".lock")


# ------------------------------------------------------------------------- reading


@dataclass
class JournalContents:
    """The verified complete lines of a journal and any cut-off last line."""

    path: Path
    entries: list[dict[str, Any]]
    torn_tail: bytes
    end_offset: int  # bytes up to and including the last complete line

    @property
    def header(self) -> dict[str, Any] | None:
        return self.entries[0] if self.entries else None


def parse_journal(path: Path, data: bytes) -> JournalContents:
    """Verify every complete line; a last line without its newline is returned as torn."""
    complete, newline, tail = data.rpartition(b"\n")
    lines = complete.split(b"\n") if newline else []
    entries: list[dict[str, Any]] = []
    for number, line in enumerate(lines):
        where = f"{path.name}, line {number + 1}"
        try:
            text = line.decode("ascii")
            entry = json.loads(text)
        except (UnicodeDecodeError, ValueError) as exc:
            raise JournalCorruptError(f"{where}: not a journal record ({exc})") from exc
        if not isinstance(entry, dict):
            raise JournalCorruptError(f"{where}: not a journal record")
        if canonical_json(entry) != text:
            raise JournalCorruptError(f"{where}: the line was edited (not in its written form)")
        if entry.get("digest") != entry_digest(entry):
            raise JournalCorruptError(f"{where}: the digest does not match the record")
        if entry.get("seq") != number:
            raise JournalCorruptError(f"{where}: out of sequence (a line is missing or moved)")
        expected_prev = entries[-1]["digest"] if entries else None
        if entry.get("prev") != expected_prev:
            raise JournalCorruptError(f"{where}: the chain to the previous line is broken")
        kind = entry.get("kind")
        if kind not in KINDS or (number == 0) != (kind == "header"):
            raise JournalCorruptError(f"{where}: unexpected record kind {kind!r}")
        if number == 0 and entry.get("format") != JOURNAL_FORMAT:
            raise JournalCorruptError(f"{where}: unsupported journal format {entry.get('format')}")
        entries.append(entry)
    return JournalContents(path, entries, tail, len(complete) + len(newline))


def read_journal(path: Path) -> JournalContents:
    return parse_journal(path, path.read_bytes())


def check_header(contents: JournalContents, fingerprint: dict[str, Any], search: str) -> None:
    """Refuse a journal written for another search or under another fingerprint."""
    header = contents.header
    if header is None:
        return  # created, but cut off before its first line: nothing was recorded
    if header.get("search") != search:
        raise FingerprintMismatchError(
            f"{contents.path.name} belongs to search {header.get('search')!r}, not {search!r}"
        )
    differences = fingerprint_differences(header.get("fingerprint"), fingerprint)
    if differences:
        listed = ", ".join(differences[:12]) + (" ..." if len(differences) > 12 else "")
        raise FingerprintMismatchError(
            f"{contents.path.name} was written under a different setup; nothing is reused. "
            f"Differences: {listed}"
        )


# ------------------------------------------------------------------------- writing


class SearchJournal:
    """One search's journal, open for appending under its lock."""

    def __init__(
        self,
        path: Path,
        fingerprint: dict[str, Any],
        search: str,
        lock: FileLock,
        handle: BinaryIO,
        contents: JournalContents,
        existed: bool,
    ) -> None:
        self.path = path
        self.fingerprint = fingerprint
        self.search = search
        self._lock = lock
        self._handle = handle
        self.contents = contents
        self.existed = existed
        self.entries: list[dict[str, Any]] = list(contents.entries)
        self._started = False
        self._side_name: str | None = None

    @classmethod
    def open(
        cls,
        path: Path,
        fingerprint: dict[str, Any],
        *,
        search: str,
        allow_existing: bool,
    ) -> SearchJournal:
        """Take the lock, then create the journal or read and verify the existing one.

        Nothing is written to an existing journal before :meth:`begin`, so a refusal leaves
        it byte for byte as it was.
        """
        fingerprint = plain(fingerprint)
        lock = FileLock(lock_path(path), f"the journal of {search}").acquire()
        handle: BinaryIO | None = None
        try:
            if not path.exists():
                path.parent.mkdir(parents=True, exist_ok=True)
                handle = path.open("x+b")
                empty = JournalContents(path, [], b"", 0)
                journal = cls(path, fingerprint, search, lock, handle, empty, existed=False)
                journal.begin(None)
                return journal
            if not allow_existing:
                raise ResumeRequiredError(
                    f"{path.name} already exists: continuing it needs an explicit resume "
                    "(protocol A1.12); it is never overwritten"
                )
            handle = path.open("r+b")
            contents = parse_journal(path, handle.read())
            check_header(contents, fingerprint, search)
            return cls(path, fingerprint, search, lock, handle, contents, existed=True)
        except BaseException:
            if handle is not None:
                handle.close()
            lock.release()
            raise

    def begin(self, resume: dict[str, Any] | None) -> None:
        """Start appending: keep a cut-off last line aside, write the header of a journal that
        has none, and record the resume (if any)."""
        if self._started:
            raise RuntimeError("the journal is already open for appending")
        self._started = True
        torn = self.contents.torn_tail
        if torn:
            side = self._side_file()
            with side.open("xb") as handle:
                handle.write(torn)
                handle.flush()
                os.fsync(handle.fileno())
            self._handle.seek(self.contents.end_offset)
            self._handle.truncate()
            self._sync()
        if not self.entries:
            self.append(
                "header",
                format=JOURNAL_FORMAT,
                search=self.search,
                fingerprint=self.fingerprint,
                fingerprint_sha256=fingerprint_sha256(self.fingerprint),
                created_utc=_now(),
            )
        if resume is not None:
            torn_note = {"bytes": len(torn), "kept_in": self._side_name} if torn else None
            self.append("resume", **resume, torn_tail=torn_note)

    def _side_file(self) -> Path:
        seq = len(self.contents.entries)
        for attempt in range(1000):
            suffix = f".torn-{seq}" + (f"-{attempt}" if attempt else "")
            candidate = self.path.with_name(self.path.name + suffix)
            if not candidate.exists():
                self._side_name = candidate.name
                return candidate
        raise JournalError(f"too many cut-off lines kept beside {self.path.name}")

    def _sync(self) -> None:
        self._handle.flush()
        os.fsync(self._handle.fileno())

    def append(self, kind: str, **fields: Any) -> dict[str, Any]:
        """Write one record and sync it to disk before returning."""
        if kind not in KINDS:
            raise ValueError(f"unknown journal record kind {kind!r}")
        if _RESERVED & fields.keys():
            raise ValueError(f"reserved journal fields: {sorted(_RESERVED & fields.keys())}")
        entry: dict[str, Any] = {
            "seq": len(self.entries),
            "kind": kind,
            "prev": self.entries[-1]["digest"] if self.entries else None,
            "written_utc": _now(),
            **plain(fields),
        }
        entry["digest"] = entry_digest(entry)
        self._handle.seek(0, os.SEEK_END)
        self._handle.write(canonical_json(entry).encode("ascii") + b"\n")
        self._sync()
        self.entries.append(entry)
        return entry

    def close(self) -> None:
        try:
            self._handle.close()
        finally:
            self._lock.release()

    def __enter__(self) -> SearchJournal:
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()
