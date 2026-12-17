"""Read-only lazy mountable sources, virtual path security, and file fingerprinting."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Mapping
from dataclasses import dataclass
import hashlib
import os
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .workspace import Checkpoint, Workspace


class WorkspaceError(Exception):
    """Base exception for all virtual workspace errors."""


class PathTraversalError(WorkspaceError, ValueError):
    """Raised when a virtual or host path violates workspace sandbox boundaries."""


@dataclass(frozen=True, slots=True)
class ConflictDetail:
    """Describes a single optimistic concurrency conflict detected at commit time."""

    path: str
    reason: str
    expected: FileFingerprint
    actual: FileFingerprint


class ConflictError(WorkspaceError):
    """Raised by commit_to() when an underlying source file mutated since baseline."""

    def __init__(self, conflicts: list[ConflictDetail], message: str | None = None) -> None:
        self.conflicts: tuple[ConflictDetail, ...] = tuple(conflicts)
        if message is None:
            joined = ", ".join(f"{c.path} ({c.reason})" for c in self.conflicts)
            message = f"Optimistic concurrency conflict on {len(self.conflicts)} path(s): {joined}"
        super().__init__(message)


def normalize_vpath(path: str | os.PathLike[str], *, allow_empty: bool = False) -> str:
    """Normalize a relative virtual path to canonical POSIX form safely.

    Rejects NUL bytes, Windows drive letters / colons, UNC paths, leading slashes
    (absolute paths), and any ``..`` traversal escaping above the virtual root.
    """
    if isinstance(path, os.PathLike):
        raw = os.fspath(path)
    elif isinstance(path, str):
        raw = path
    else:
        raise TypeError(f"Virtual path must be str or PathLike, got {type(path).__name__}")

    if not isinstance(raw, str):
        raise TypeError("Virtual path must be a string path, not bytes")

    if "\x00" in raw:
        raise PathTraversalError("Null byte is not permitted in virtual paths")

    if ":" in raw:
        raise PathTraversalError(f"Drive prefix or colon is not permitted in virtual path: {raw!r}")

    if raw.startswith(("\\\\", "//")):
        raise PathTraversalError(f"UNC/network path is not permitted in virtual path: {raw!r}")

    posix_raw = raw.replace("\\", "/")
    if posix_raw.startswith("/"):
        raise PathTraversalError(
            f"Absolute path is not permitted; use a relative virtual POSIX path: {raw!r}"
        )

    stack: list[str] = []
    for segment in posix_raw.split("/"):
        if segment == "" or segment == ".":
            continue
        if segment == "..":
            if not stack:
                raise PathTraversalError(
                    f"Path traversal outside virtual workspace root rejected: {raw!r}"
                )
            stack.pop()
        else:
            stack.append(segment)

    if not stack:
        if allow_empty:
            return ""
        raise PathTraversalError(f"Virtual file path cannot be empty or root: {raw!r}")

    return "/".join(stack)


def is_under_prefix(path: str, prefix: str) -> bool:
    """Return True if normalized ``path`` equals ``prefix`` or sits under ``prefix/``."""
    if prefix == "":
        return True
    return path == prefix or path.startswith(prefix + "/")


@dataclass(frozen=True, slots=True)
class FileFingerprint:
    """Content and metadata fingerprint for optimistic concurrency and fast diffing."""

    exists: bool
    size: int | None = None
    mtime_ns: int | None = None
    sha256: str | None = None

    def matches(self, other: FileFingerprint) -> bool:
        """Return True if ``other`` represents the same file state and content."""
        if self.exists != other.exists:
            return False
        if not self.exists:
            return True
        if self.size is not None and other.size is not None and self.size != other.size:
            return False
        if self.sha256 is not None and other.sha256 is not None:
            return self.sha256 == other.sha256
        if self.mtime_ns is not None and other.mtime_ns is not None:
            return self.mtime_ns == other.mtime_ns and self.size == other.size
        return self.size == other.size


@dataclass(slots=True)
class SourceStats:
    """Instrumentation counters tracking lazy I/O activity against a Source."""

    read_count: int = 0
    bytes_read: int = 0
    stat_count: int = 0
    list_count: int = 0
    fingerprint_count: int = 0

    def snapshot(self) -> SourceStats:
        """Return a detached copy of current counter values."""
        return SourceStats(
            read_count=self.read_count,
            bytes_read=self.bytes_read,
            stat_count=self.stat_count,
            list_count=self.list_count,
            fingerprint_count=self.fingerprint_count,
        )


class Source(ABC):
    """Abstract read-only mountable source performing zero upfront file copies."""

    def __init__(self) -> None:
        self._stats = SourceStats()

    @property
    def stats(self) -> SourceStats:
        """Live instrumentation counters for this source."""
        return self._stats

    @property
    def read_count(self) -> int:
        """Total number of file body reads executed by ``read_bytes``."""
        return self._stats.read_count

    @property
    def bytes_read(self) -> int:
        """Total bytes fetched via ``read_bytes``."""
        return self._stats.bytes_read

    @property
    def stat_count(self) -> int:
        """Total number of metadata existence/stat probes executed."""
        return self._stats.stat_count

    @property
    def list_count(self) -> int:
        """Total number of lazy directory listings executed."""
        return self._stats.list_count

    @property
    def fingerprint_count(self) -> int:
        """Total number of SHA-256 content digests computed on source files."""
        return self._stats.fingerprint_count

    @property
    def host_root(self) -> Path | None:
        """Resolved host directory if backed by a real filesystem directory, else None."""
        return None

    @abstractmethod
    def read_bytes(self, vpath: str) -> bytes:
        """Fetch raw bytes for normalized or unnormalized ``vpath`` lazily."""

    def read(self, vpath: str) -> bytes:
        """Alias for ``read_bytes``."""
        return self.read_bytes(vpath)

    def read_text(self, vpath: str, encoding: str = "utf-8", errors: str = "strict") -> str:
        """Fetch decoded text for ``vpath`` lazily."""
        return self.read_bytes(vpath).decode(encoding, errors=errors)

    @abstractmethod
    def file_exists(self, vpath: str) -> bool:
        """Return True if a regular file exists at ``vpath`` without reading file bytes."""

    @abstractmethod
    def dir_exists(self, vpath: str) -> bool:
        """Return True if a directory exists at ``vpath`` without reading file bytes."""

    def exists(self, vpath: str) -> bool:
        """Return True if either a file or a directory exists at ``vpath``."""
        return self.file_exists(vpath) or self.dir_exists(vpath)

    @abstractmethod
    def list_files(self, prefix: str = "") -> list[str]:
        """Lazily list all normalized virtual file paths under ``prefix`` in sorted order."""

    def list(self, prefix: str = "") -> list[str]:
        """Alias for ``list_files``."""
        return self.list_files(prefix)

    @abstractmethod
    def observe(self, vpath: str) -> FileFingerprint:
        """Return and pin the baseline fingerprint for ``vpath`` on first observation."""

    def fingerprint(self, vpath: str) -> FileFingerprint:
        """Return the baseline fingerprint for ``vpath``."""
        return self.observe(vpath)

    @abstractmethod
    def current_fingerprint(self, vpath: str) -> FileFingerprint:
        """Return the live current fingerprint for ``vpath`` for conflict detection."""


class DirSource(Source):
    """Zero-copy-on-mount host directory source with lazy reads and SHA-256 fingerprinting."""

    def __init__(self, root: str | os.PathLike[str], *, cache_reads: bool = True) -> None:
        super().__init__()
        root_path = Path(root)
        if not root_path.exists():
            raise FileNotFoundError(f"Mount directory does not exist: {root_path}")
        if not root_path.is_dir():
            raise NotADirectoryError(f"Mount path is not a directory: {root_path}")
        self._root: Path = root_path.resolve()
        self._cache_reads: bool = cache_reads
        self._byte_cache: dict[str, bytes] = {}
        self._baselines: dict[str, FileFingerprint] = {}

    @property
    def root(self) -> Path:
        """Resolved host root directory backing this source."""
        return self._root

    @property
    def host_root(self) -> Path:
        return self._root

    def _resolve_host_path(self, vpath: str, *, allow_empty: bool = False) -> tuple[str, Path]:
        norm = normalize_vpath(vpath, allow_empty=allow_empty)
        candidate = self._root if norm == "" else self._root.joinpath(*norm.split("/"))
        resolved = candidate.resolve()
        if not resolved.is_relative_to(self._root):
            raise PathTraversalError(
                f"Virtual path {vpath!r} resolves outside mounted root via symlink"
            )
        return norm, resolved

    def read_bytes(self, vpath: str) -> bytes:
        norm, host_path = self._resolve_host_path(vpath)
        if self._cache_reads and norm in self._byte_cache:
            return self._byte_cache[norm]

        if host_path.is_dir():
            raise IsADirectoryError(f"Cannot read bytes from directory: {norm!r}")

        with host_path.open("rb") as handle:
            data = handle.read()
            st = os.fstat(handle.fileno())

        self._stats.read_count += 1
        self._stats.bytes_read += len(data)
        digest = hashlib.sha256(data).hexdigest()
        self._stats.fingerprint_count += 1

        fp = FileFingerprint(
            exists=True,
            size=st.st_size,
            mtime_ns=st.st_mtime_ns,
            sha256=digest,
        )
        self._baselines.setdefault(norm, fp)
        if self._cache_reads:
            self._byte_cache[norm] = data
        return data

    def file_exists(self, vpath: str) -> bool:
        _, host_path = self._resolve_host_path(vpath)
        self._stats.stat_count += 1
        try:
            st = host_path.stat()
        except (FileNotFoundError, NotADirectoryError):
            return False
        return (st.st_mode & 0o170000) == 0o100000

    def dir_exists(self, vpath: str) -> bool:
        _, host_path = self._resolve_host_path(vpath, allow_empty=True)
        self._stats.stat_count += 1
        try:
            st = host_path.stat()
        except (FileNotFoundError, NotADirectoryError):
            return False
        return (st.st_mode & 0o170000) == 0o040000

    def list_files(self, prefix: str = "") -> list[str]:
        norm_prefix, start_path = self._resolve_host_path(prefix, allow_empty=True)
        self._stats.list_count += 1

        if not start_path.exists():
            return []
        if start_path.is_file():
            return [norm_prefix] if norm_prefix else []

        results: list[str] = []
        for dirpath, dirnames, filenames in os.walk(start_path, followlinks=False):
            current_dir = Path(dirpath)
            safe_subdirs: list[str] = []
            for dname in dirnames:
                sub = (current_dir / dname).resolve()
                if sub.is_relative_to(self._root) and not (current_dir / dname).is_symlink():
                    safe_subdirs.append(dname)
            dirnames[:] = safe_subdirs

            for fname in filenames:
                fpath = current_dir / fname
                resolved_file = fpath.resolve()
                if not resolved_file.is_relative_to(self._root):
                    continue
                if not resolved_file.is_file():
                    continue
                rel = fpath.relative_to(self._root).as_posix()
                results.append(rel)

        results.sort()
        return results

    def _probe_live_fingerprint(self, norm_vpath: str) -> FileFingerprint:
        _, host_path = self._resolve_host_path(norm_vpath)
        self._stats.stat_count += 1
        try:
            if not host_path.is_file():
                return FileFingerprint(exists=False)
            with host_path.open("rb") as handle:
                st = os.fstat(handle.fileno())
                digest = hashlib.file_digest(handle, "sha256").hexdigest()
        except (FileNotFoundError, NotADirectoryError):
            return FileFingerprint(exists=False)

        self._stats.fingerprint_count += 1
        return FileFingerprint(
            exists=True,
            size=st.st_size,
            mtime_ns=st.st_mtime_ns,
            sha256=digest,
        )

    def observe(self, vpath: str) -> FileFingerprint:
        norm, _ = self._resolve_host_path(vpath)
        existing = self._baselines.get(norm)
        if existing is not None:
            return existing
        fp = self._probe_live_fingerprint(norm)
        self._baselines[norm] = fp
        return fp

    def current_fingerprint(self, vpath: str) -> FileFingerprint:
        norm, _ = self._resolve_host_path(vpath)
        return self._probe_live_fingerprint(norm)


class MemorySource(Source):
    """In-memory read-only source storing normalized POSIX paths without disk I/O."""

    def __init__(
        self,
        files: Mapping[str, bytes | str] | None = None,
        *,
        encoding: str = "utf-8",
    ) -> None:
        super().__init__()
        self._files: dict[str, bytes] = {}
        if files:
            for raw_path, raw_value in files.items():
                norm = normalize_vpath(raw_path)
                if isinstance(raw_value, str):
                    self._files[norm] = raw_value.encode(encoding)
                elif isinstance(raw_value, (bytes, bytearray, memoryview)):
                    self._files[norm] = bytes(raw_value)
                else:
                    raise TypeError(
                        f"MemorySource value for {norm!r} must be bytes or str, "
                        f"got {type(raw_value).__name__}"
                    )
        self._dirs: frozenset[str] | None = None
        self._fingerprints: dict[str, FileFingerprint] = {}

    def _ensure_dirs(self) -> frozenset[str]:
        if self._dirs is None:
            dirs: set[str] = {""}
            for path in self._files:
                parts = path.split("/")
                for idx in range(1, len(parts)):
                    dirs.add("/".join(parts[:idx]))
            self._dirs = frozenset(dirs)
        return self._dirs

    def read_bytes(self, vpath: str) -> bytes:
        norm = normalize_vpath(vpath)
        if norm not in self._files:
            if norm in self._ensure_dirs():
                raise IsADirectoryError(f"Cannot read bytes from directory: {norm!r}")
            raise FileNotFoundError(f"No such file in MemorySource: {norm!r}")
        data = self._files[norm]
        self._stats.read_count += 1
        self._stats.bytes_read += len(data)
        return data

    def file_exists(self, vpath: str) -> bool:
        norm = normalize_vpath(vpath)
        self._stats.stat_count += 1
        return norm in self._files

    def dir_exists(self, vpath: str) -> bool:
        norm = normalize_vpath(vpath, allow_empty=True)
        self._stats.stat_count += 1
        if norm == "":
            return True
        return norm in self._ensure_dirs()

    def list_files(self, prefix: str = "") -> list[str]:
        norm_prefix = normalize_vpath(prefix, allow_empty=True)
        self._stats.list_count += 1
        matched = [p for p in self._files if is_under_prefix(p, norm_prefix)]
        matched.sort()
        return matched

    def observe(self, vpath: str) -> FileFingerprint:
        norm = normalize_vpath(vpath)
        self._stats.stat_count += 1
        cached = self._fingerprints.get(norm)
        if cached is not None:
            return cached
        data = self._files.get(norm)
        if data is None:
            fp = FileFingerprint(exists=False)
        else:
            self._stats.fingerprint_count += 1
            fp = FileFingerprint(
                exists=True,
                size=len(data),
                mtime_ns=0,
                sha256=hashlib.sha256(data).hexdigest(),
            )
        self._fingerprints[norm] = fp
        return fp

    def current_fingerprint(self, vpath: str) -> FileFingerprint:
        return self.observe(vpath)


class SnapshotSource(Source):
    """Zero-copy read-only mountable source backed by a frozen Checkpoint, Workspace, or Source.

    Capturing a ``SnapshotSource`` performs O(1) structural sharing with zero upfront file
    copies. Bytes are loaded lazily on first ``read_bytes`` and pinned immutably on read.
    """

    def __init__(self, target: Workspace | Checkpoint | Source) -> None:
        super().__init__()
        from .workspace import Checkpoint, Workspace

        if isinstance(target, Workspace):
            self._checkpoint: Checkpoint | None = target.checkpoint()
            self._backing_source: Source | None = None
        elif isinstance(target, Checkpoint):
            self._checkpoint = target
            self._backing_source = None
        elif isinstance(target, Source):
            self._checkpoint = None
            self._backing_source = target
        else:
            raise TypeError(
                "SnapshotSource target must be a Workspace, Checkpoint, or Source, "
                f"got {type(target).__name__}"
            )
        self._pinned_bytes: dict[str, bytes] = {}
        self._pinned_fps: dict[str, FileFingerprint] = {}

    @classmethod
    def from_workspace(cls, workspace: Workspace) -> SnapshotSource:
        """Create a zero-copy SnapshotSource from the current state of ``workspace``."""
        return cls(workspace)

    @classmethod
    def from_source(cls, source: Source) -> SnapshotSource:
        """Create a zero-copy lazy-pinning SnapshotSource wrapping ``source``."""
        return cls(source)

    def read_bytes(self, vpath: str) -> bytes:
        norm = normalize_vpath(vpath)
        if norm in self._pinned_bytes:
            data = self._pinned_bytes[norm]
            self._stats.read_count += 1
            self._stats.bytes_read += len(data)
            return data

        if self._checkpoint is not None:
            data = self._checkpoint.read_bytes(norm)
        else:
            assert self._backing_source is not None
            data = self._backing_source.read_bytes(norm)

        self._pinned_bytes[norm] = data
        self._stats.read_count += 1
        self._stats.bytes_read += len(data)
        return data

    def file_exists(self, vpath: str) -> bool:
        norm = normalize_vpath(vpath)
        self._stats.stat_count += 1
        if norm in self._pinned_bytes:
            return True
        if self._checkpoint is not None:
            return self._checkpoint.is_file(norm)
        assert self._backing_source is not None
        return self._backing_source.file_exists(norm)

    def dir_exists(self, vpath: str) -> bool:
        norm = normalize_vpath(vpath, allow_empty=True)
        self._stats.stat_count += 1
        if norm == "":
            return True
        if self._checkpoint is not None:
            return self._checkpoint.is_dir(norm)
        assert self._backing_source is not None
        return self._backing_source.dir_exists(norm)

    def list_files(self, prefix: str = "") -> list[str]:
        norm_prefix = normalize_vpath(prefix, allow_empty=True)
        self._stats.list_count += 1
        if self._checkpoint is not None:
            return self._checkpoint.list_files(norm_prefix)
        assert self._backing_source is not None
        return self._backing_source.list_files(norm_prefix)

    def observe(self, vpath: str) -> FileFingerprint:
        norm = normalize_vpath(vpath)
        self._stats.stat_count += 1
        cached = self._pinned_fps.get(norm)
        if cached is not None:
            return cached

        if norm in self._pinned_bytes:
            data = self._pinned_bytes[norm]
            self._stats.fingerprint_count += 1
            fp = FileFingerprint(
                exists=True,
                size=len(data),
                mtime_ns=0,
                sha256=hashlib.sha256(data).hexdigest(),
            )
        elif self._checkpoint is not None:
            fp = self._checkpoint._fingerprint(norm)
            if fp.exists and fp.sha256 is not None:
                self._stats.fingerprint_count += 1
        else:
            assert self._backing_source is not None
            fp = self._backing_source.observe(norm)

        self._pinned_fps[norm] = fp
        return fp

    def current_fingerprint(self, vpath: str) -> FileFingerprint:
        if self._backing_source is not None:
            return self._backing_source.current_fingerprint(vpath)
        return self.observe(vpath)

    @property
    def host_root(self) -> Path | None:
        if self._backing_source is not None:
            return self._backing_source.host_root
        return None
