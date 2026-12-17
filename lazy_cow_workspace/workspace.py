"""Persistent immutable-tree Copy-on-Write virtual Workspace with O(1) branch forking."""

from __future__ import annotations

from collections.abc import Iterable, Iterator, Mapping
from dataclasses import dataclass
import hashlib
import os
from types import MappingProxyType
from typing import TYPE_CHECKING, Literal

from .sources import (
    DirSource,
    FileFingerprint,
    MemorySource,
    Source,
    is_under_prefix,
    normalize_vpath,
)

if TYPE_CHECKING:
    from .diff import ChangeKind, CommitResult, FileChange


class _InheritType:
    """Sentinel indicating no explicit file override at an OverlayNode."""

    __slots__ = ()

    def __repr__(self) -> str:
        return "INHERIT"


class _TombstoneType:
    """Whiteout sentinel marking an explicit deletion of a file at an OverlayNode."""

    __slots__ = ()

    def __repr__(self) -> str:
        return "TOMBSTONE"


INHERIT = _InheritType()
TOMBSTONE = _TombstoneType()


@dataclass(frozen=True, slots=True)
class FileEntry:
    """Immutable overlay file payload with precomputed SHA-256 digest."""

    content: bytes
    sha256: str

    @classmethod
    def from_bytes(cls, data: bytes) -> FileEntry:
        return cls(content=data, sha256=hashlib.sha256(data).hexdigest())


type NodeFileState = FileEntry | _InheritType | _TombstoneType
type OverlayStateTag = Literal["OVERLAY", "DELETED", "BASE"]

_EMPTY_CHILDREN: Mapping[str, OverlayNode] = MappingProxyType({})
_EMPTY_OBS_CHILDREN: Mapping[str, ObservedTrieNode] = MappingProxyType({})


@dataclass(frozen=True, slots=True)
class OverlayNode:
    """Immutable persistent directory/file trie node supporting structural sharing.

    All mutations return new path-copied ``OverlayNode`` chains while sharing
    unmodified sibling subtrees by reference, enabling strict O(1) ``fork()``
    and ``checkpoint()`` operations with complete mutual isolation.
    """

    file_state: NodeFileState = INHERIT
    whiteout_dir: bool = False
    children: Mapping[str, OverlayNode] = _EMPTY_CHILDREN
    active_descendants: int = 0

    @property
    def is_noop(self) -> bool:
        """True if this node carries no file override, no whiteout, and no children."""
        return (
            self.file_state is INHERIT
            and not self.whiteout_dir
            and len(self.children) == 0
        )

    @property
    def active_count(self) -> int:
        """Total active overlay files rooted at or below this node (O(1))."""
        own = 1 if isinstance(self.file_state, FileEntry) else 0
        return own + self.active_descendants

    def resolve_file(self, parts: list[str]) -> tuple[OverlayStateTag, FileEntry | None]:
        """Resolve normalized path segments against this persistent overlay trie."""
        node: OverlayNode | None = self
        base_masked = self.whiteout_dir

        for part in parts:
            if node is None:
                break
            if isinstance(node.file_state, FileEntry):
                base_masked = True
            node = node.children.get(part)
            if node is not None and node.whiteout_dir:
                base_masked = True

        if node is not None:
            if isinstance(node.file_state, FileEntry):
                return ("OVERLAY", node.file_state)
            if node.file_state is TOMBSTONE or base_masked:
                return ("DELETED", None)
            if node.active_descendants > 0:
                return ("DELETED", None)
            return ("BASE", None)

        if base_masked:
            return ("DELETED", None)
        return ("BASE", None)

    def lookup_subtree(self, parts: list[str]) -> tuple[OverlayNode | None, bool]:
        """Return ``(node_at_parts, base_masked_at_or_above_parts)``."""
        node: OverlayNode | None = self
        base_masked = self.whiteout_dir
        for part in parts:
            if node is None:
                break
            if isinstance(node.file_state, FileEntry):
                base_masked = True
            node = node.children.get(part)
            if node is not None and node.whiteout_dir:
                base_masked = True
        return node, base_masked

    def put_file(
        self,
        parts: list[str],
        entry: FileEntry,
        *,
        mark_whiteout_dir: bool = False,
    ) -> OverlayNode:
        """Return a new persistent tree with ``entry`` written at ``parts``."""
        if not parts:
            return OverlayNode(
                file_state=entry,
                whiteout_dir=self.whiteout_dir or mark_whiteout_dir,
                children=_EMPTY_CHILDREN,
                active_descendants=0,
            )

        head, tail = parts[0], parts[1:]
        old_child = self.children.get(head, EMPTY_OVERLAY_NODE)
        new_child = old_child.put_file(tail, entry, mark_whiteout_dir=mark_whiteout_dir)

        new_map = dict(self.children)
        if new_child.is_noop:
            new_map.pop(head, None)
        else:
            new_map[head] = new_child

        new_active_desc = (
            self.active_descendants - old_child.active_count + new_child.active_count
        )
        return OverlayNode(
            file_state=self.file_state,
            whiteout_dir=self.whiteout_dir,
            children=MappingProxyType(new_map) if new_map else _EMPTY_CHILDREN,
            active_descendants=new_active_desc,
        )

    def remove_path(
        self,
        parts: list[str],
        *,
        needs_file_tombstone: bool,
        needs_dir_whiteout: bool,
        ancestor_masked: bool = False,
    ) -> OverlayNode:
        """Return a new persistent tree removing any file or directory subtree at ``parts``."""
        if not parts:
            if ancestor_masked:
                return EMPTY_OVERLAY_NODE
            keep_dir_whiteout = self.whiteout_dir or needs_dir_whiteout
            if keep_dir_whiteout:
                return OverlayNode(
                    file_state=TOMBSTONE,
                    whiteout_dir=True,
                    children=_EMPTY_CHILDREN,
                    active_descendants=0,
                )
            if needs_file_tombstone:
                return OverlayNode(
                    file_state=TOMBSTONE,
                    whiteout_dir=False,
                    children=_EMPTY_CHILDREN,
                    active_descendants=0,
                )
            return EMPTY_OVERLAY_NODE

        eff_masked = ancestor_masked or self.whiteout_dir
        head, tail = parts[0], parts[1:]
        old_child = self.children.get(head, EMPTY_OVERLAY_NODE)
        new_child = old_child.remove_path(
            tail,
            needs_file_tombstone=needs_file_tombstone,
            needs_dir_whiteout=needs_dir_whiteout,
            ancestor_masked=eff_masked,
        )

        new_map = dict(self.children)
        if new_child.is_noop:
            new_map.pop(head, None)
        else:
            new_map[head] = new_child

        new_active_desc = (
            self.active_descendants - old_child.active_count + new_child.active_count
        )
        return OverlayNode(
            file_state=self.file_state,
            whiteout_dir=self.whiteout_dir,
            children=MappingProxyType(new_map) if new_map else _EMPTY_CHILDREN,
            active_descendants=new_active_desc,
        )

    def iter_active_files(self, current_prefix: str = "") -> Iterator[tuple[str, FileEntry]]:
        """Yield ``(vpath, FileEntry)`` for every active overlay file under this node."""
        if current_prefix and isinstance(self.file_state, FileEntry):
            yield (current_prefix, self.file_state)
        for name in sorted(self.children):
            child = self.children[name]
            if child.active_count == 0:
                continue
            sub_prefix = f"{current_prefix}/{name}" if current_prefix else name
            yield from child.iter_active_files(sub_prefix)

    def collect_touched_overlay_paths(
        self,
        explicit_files: set[str],
        whiteout_prefixes: set[str],
        current_prefix: str = "",
    ) -> None:
        """Collect all explicit overlay file/tombstone paths and whiteout directory prefixes."""
        if current_prefix:
            if self.file_state is not INHERIT:
                explicit_files.add(current_prefix)
            if self.whiteout_dir:
                whiteout_prefixes.add(current_prefix)
        for name, child in self.children.items():
            sub_prefix = f"{current_prefix}/{name}" if current_prefix else name
            child.collect_touched_overlay_paths(explicit_files, whiteout_prefixes, sub_prefix)


EMPTY_OVERLAY_NODE = OverlayNode()


@dataclass(frozen=True, slots=True)
class ObservedTrieNode:
    """Immutable persistent trie recording baseline FileFingerprints per workspace branch."""

    fingerprint: FileFingerprint | None = None
    children: Mapping[str, ObservedTrieNode] = _EMPTY_OBS_CHILDREN

    def get(self, parts: list[str]) -> FileFingerprint | None:
        node: ObservedTrieNode | None = self
        for part in parts:
            if node is None:
                return None
            node = node.children.get(part)
        return node.fingerprint if node is not None else None

    def put_if_absent(self, parts: list[str], fp: FileFingerprint) -> ObservedTrieNode:
        if not parts:
            if self.fingerprint is not None:
                return self
            return ObservedTrieNode(fingerprint=fp, children=self.children)
        head, tail = parts[0], parts[1:]
        old_child = self.children.get(head, EMPTY_OBSERVED_NODE)
        new_child = old_child.put_if_absent(tail, fp)
        if new_child is old_child:
            return self
        new_map = dict(self.children)
        new_map[head] = new_child
        return ObservedTrieNode(
            fingerprint=self.fingerprint,
            children=MappingProxyType(new_map),
        )

    def put_replace(self, parts: list[str], fp: FileFingerprint) -> ObservedTrieNode:
        if not parts:
            return ObservedTrieNode(fingerprint=fp, children=self.children)
        head, tail = parts[0], parts[1:]
        old_child = self.children.get(head, EMPTY_OBSERVED_NODE)
        new_child = old_child.put_replace(tail, fp)
        new_map = dict(self.children)
        new_map[head] = new_child
        return ObservedTrieNode(
            fingerprint=self.fingerprint,
            children=MappingProxyType(new_map),
        )

    def iter_items(self, current_prefix: str = "") -> Iterator[tuple[str, FileFingerprint]]:
        if current_prefix and self.fingerprint is not None:
            yield (current_prefix, self.fingerprint)
        for name in sorted(self.children):
            sub_prefix = f"{current_prefix}/{name}" if current_prefix else name
            yield from self.children[name].iter_items(sub_prefix)


EMPTY_OBSERVED_NODE = ObservedTrieNode()


class _WorkspaceViewMixin:
    """Shared read-only resolution logic for Workspace and immutable Checkpoint."""

    _source: Source
    _root: OverlayNode
    _observed: ObservedTrieNode

    @property
    def source(self) -> Source:
        """Underlying read-only base mount."""
        return self._source

    def _resolve_state(self, norm_vpath: str) -> tuple[OverlayStateTag, FileEntry | None]:
        return self._root.resolve_file(norm_vpath.split("/"))

    def is_file(self, path: str | os.PathLike[str]) -> bool:
        """Return True if an active regular file exists at virtual ``path``."""
        norm = normalize_vpath(path)
        tag, _ = self._resolve_state(norm)
        if tag == "OVERLAY":
            return True
        if tag == "DELETED":
            return False
        return self._source.file_exists(norm)

    def is_dir(self, path: str | os.PathLike[str]) -> bool:
        """Return True if virtual ``path`` is an active directory containing >=1 file."""
        norm = normalize_vpath(path, allow_empty=True)
        if norm == "":
            return True

        parts = norm.split("/")
        node, base_masked = self._root.lookup_subtree(parts)
        if node is not None and isinstance(node.file_state, FileEntry):
            return False
        if node is not None and node.active_descendants > 0:
            return True
        if base_masked:
            return False
        if not self._source.dir_exists(norm):
            return False
        if node is None:
            # Fast path: no overlay tombstones exist anywhere under norm.
            return len(self._source.list_files(norm)) > 0
        for base_file in self._source.list_files(norm):
            if base_file != norm and is_under_prefix(base_file, norm):
                sub_tag, _ = self._resolve_state(base_file)
                if sub_tag != "DELETED":
                    return True
        return False

    def exists(self, path: str | os.PathLike[str]) -> bool:
        """Return True if either an active file or active directory exists at ``path``."""
        norm = normalize_vpath(path)
        return self.is_file(norm) or self.is_dir(norm)

    def list_files(self, prefix: str | os.PathLike[str] = "") -> list[str]:
        """Return a sorted list of all active virtual file paths under ``prefix``."""
        norm_prefix = normalize_vpath(prefix, allow_empty=True)
        parts = norm_prefix.split("/") if norm_prefix else []
        subtree, base_masked = self._root.lookup_subtree(parts)

        active_paths: set[str] = set()
        if not base_masked:
            for base_path in self._source.list_files(norm_prefix):
                if not is_under_prefix(base_path, norm_prefix):
                    continue
                tag, _ = self._resolve_state(base_path)
                if tag != "DELETED":
                    active_paths.add(base_path)

        if subtree is not None and subtree.active_count > 0:
            for vpath, _ in subtree.iter_active_files(norm_prefix):
                if is_under_prefix(vpath, norm_prefix):
                    active_paths.add(vpath)

        return sorted(active_paths)

    def _fingerprint(self, norm_vpath: str) -> FileFingerprint:
        tag, entry = self._resolve_state(norm_vpath)
        if tag == "OVERLAY":
            assert entry is not None
            return FileFingerprint(
                exists=True,
                size=len(entry.content),
                mtime_ns=0,
                sha256=entry.sha256,
            )
        if tag == "DELETED":
            return FileFingerprint(exists=False)
        return self._source.observe(norm_vpath)


@dataclass(frozen=True, slots=True)
class Checkpoint(_WorkspaceViewMixin):
    """Immutable O(1) point-in-time snapshot of a Workspace overlay."""

    _source: Source
    _root: OverlayNode
    _observed: ObservedTrieNode
    label: str | None = None

    def read_bytes(self, path: str | os.PathLike[str]) -> bytes:
        """Read raw bytes from this frozen checkpoint without mutating state."""
        norm = normalize_vpath(path)
        tag, entry = self._resolve_state(norm)
        if tag == "OVERLAY":
            assert entry is not None
            return entry.content
        if tag == "DELETED":
            if self.is_dir(norm):
                raise IsADirectoryError(f"Cannot read bytes from directory: {norm!r}")
            raise FileNotFoundError(f"File deleted in checkpoint: {norm!r}")
        return self._source.read_bytes(norm)

    def read_text(
        self,
        path: str | os.PathLike[str],
        encoding: str = "utf-8",
        errors: str = "strict",
    ) -> str:
        """Read decoded text from this frozen checkpoint."""
        return self.read_bytes(path).decode(encoding, errors=errors)

    def fork(self) -> Workspace:
        """Create a new writable Workspace forked from this Checkpoint in O(1) time."""
        return Workspace(self._source, _root=self._root, _observed=self._observed)

    def changes(self, since: Checkpoint | Workspace | None = None) -> list[FileChange]:
        """Compute three-state delta between this checkpoint and ``since`` (or base mount)."""
        from .diff import compute_changes

        return compute_changes(self, since=since)


class Workspace(_WorkspaceViewMixin):
    """Layered Copy-on-Write virtual workspace backed by a persistent immutable overlay trie.

    Mounting a ``Source`` performs zero upfront file copies or directory walks.
    Calling ``fork()`` or ``checkpoint()`` executes in O(1) time by sharing the
    immutable persistent overlay root pointer; subsequent writes and deletes on
    either parent or child use persistent path-copying for complete mutual isolation.
    """

    def __init__(
        self,
        source: Source,
        *,
        _root: OverlayNode = EMPTY_OVERLAY_NODE,
        _observed: ObservedTrieNode = EMPTY_OBSERVED_NODE,
    ) -> None:
        if not isinstance(source, Source):
            raise TypeError(f"Workspace requires a Source instance, got {type(source).__name__}")
        self._source: Source = source
        self._root: OverlayNode = _root
        self._observed: ObservedTrieNode = _observed

    @classmethod
    def mount(cls, source_or_dir: Source | str | os.PathLike[str]) -> Workspace:
        """Mount a ``Source`` or host directory path with zero upfront file copies."""
        if isinstance(source_or_dir, Source):
            return cls(source_or_dir)
        return cls(DirSource(source_or_dir))

    @classmethod
    def from_dir(cls, root: str | os.PathLike[str], *, cache_reads: bool = True) -> Workspace:
        """Mount a host directory lazily via ``DirSource``."""
        return cls(DirSource(root, cache_reads=cache_reads))

    @classmethod
    def from_dict(
        cls,
        files: Mapping[str, bytes | str] | None = None,
        *,
        encoding: str = "utf-8",
    ) -> Workspace:
        """Mount an in-memory dictionary via ``MemorySource``."""
        return cls(MemorySource(files, encoding=encoding))

    def _record_baseline_once(self, norm_vpath: str, fp: FileFingerprint | None = None) -> None:
        parts = norm_vpath.split("/")
        if self._observed.get(parts) is not None:
            return
        baseline = fp if fp is not None else self._source.observe(norm_vpath)
        self._observed = self._observed.put_if_absent(parts, baseline)

    def observe(self, path: str | os.PathLike[str]) -> FileFingerprint:
        """Pin and return the baseline fingerprint for ``path`` (including absent paths)."""
        norm = normalize_vpath(path)
        self._record_baseline_once(norm)
        fp = self._observed.get(norm.split("/"))
        assert fp is not None
        return fp

    def read_bytes(self, path: str | os.PathLike[str]) -> bytes:
        """Read file bytes from overlay or lazily from base source on first access."""
        norm = normalize_vpath(path)
        tag, entry = self._resolve_state(norm)
        if tag == "OVERLAY":
            assert entry is not None
            return entry.content
        if tag == "DELETED":
            if self.is_dir(norm):
                raise IsADirectoryError(f"Cannot read bytes from directory: {norm!r}")
            raise FileNotFoundError(f"No such file in virtual workspace: {norm!r}")

        data = self._source.read_bytes(norm)
        self._record_baseline_once(norm)
        return data

    def read_text(
        self,
        path: str | os.PathLike[str],
        encoding: str = "utf-8",
        errors: str = "strict",
    ) -> str:
        """Read decoded text from overlay or lazily from base source."""
        return self.read_bytes(path).decode(encoding, errors=errors)

    def write_bytes(
        self,
        path: str | os.PathLike[str],
        data: bytes | bytearray | memoryview,
    ) -> None:
        """Write raw bytes to ``path`` inside the persistent CoW overlay."""
        norm = normalize_vpath(path)
        if not isinstance(data, (bytes, bytearray, memoryview)):
            raise TypeError(
                f"write_bytes requires bytes-like object, got {type(data).__name__}"
            )
        payload = bytes(data)
        parts = norm.split("/")

        # Ensure no ancestor prefix is currently an active regular file.
        for idx in range(1, len(parts)):
            ancestor = "/".join(parts[:idx])
            if self.is_file(ancestor):
                raise NotADirectoryError(
                    f"Cannot write {norm!r}: ancestor {ancestor!r} is an existing file"
                )

        # Ensure target path itself is not currently an active directory.
        if self.is_dir(norm):
            raise IsADirectoryError(
                f"Cannot write file at active directory path {norm!r}; remove directory first"
            )

        existing_node, base_masked = self._root.lookup_subtree(parts)
        mark_whiteout_dir = (
            existing_node is not None
            and not base_masked
            and len(existing_node.children) > 0
            and self._source.dir_exists(norm)
        )

        self._record_baseline_once(norm)
        self._root = self._root.put_file(
            parts,
            FileEntry.from_bytes(payload),
            mark_whiteout_dir=mark_whiteout_dir,
        )

    def write_text(
        self,
        path: str | os.PathLike[str],
        text: str,
        encoding: str = "utf-8",
        errors: str = "strict",
    ) -> None:
        """Encode and write string ``text`` to ``path`` inside the persistent CoW overlay."""
        if not isinstance(text, str):
            raise TypeError(f"write_text requires str, got {type(text).__name__}")
        self.write_bytes(path, text.encode(encoding, errors=errors))

    def remove(self, path: str | os.PathLike[str], *, missing_ok: bool = False) -> None:
        """Delete a virtual file or entire directory prefix using whiteout tombstones."""
        norm = normalize_vpath(path)
        parts = norm.split("/")

        active_file = self.is_file(norm)
        active_dir = False if active_file else self.is_dir(norm)
        if not active_file and not active_dir:
            if missing_ok:
                return
            raise FileNotFoundError(f"No such file or directory in virtual workspace: {norm!r}")

        _, base_masked = self._root.lookup_subtree(parts[:-1])
        base_is_file = False if base_masked else self._source.file_exists(norm)
        base_is_dir = False if base_masked else self._source.dir_exists(norm)

        if base_is_file:
            self._record_baseline_once(norm)
        if base_is_dir:
            for base_child in self._source.list_files(norm):
                if is_under_prefix(base_child, norm):
                    self._record_baseline_once(base_child)

        self._root = self._root.remove_path(
            parts,
            needs_file_tombstone=base_is_file,
            needs_dir_whiteout=base_is_dir,
        )

    def checkpoint(self, label: str | None = None) -> Checkpoint:
        """Capture an immutable O(1) point-in-time Checkpoint of this workspace."""
        return Checkpoint(
            _source=self._source,
            _root=self._root,
            _observed=self._observed,
            label=label,
        )

    def fork(self) -> Workspace:
        """Fork an isolated child Workspace in O(1) time via persistent structural sharing."""
        return Workspace(
            self._source,
            _root=self._root,
            _observed=self._observed,
        )

    def changes(self, since: Checkpoint | Workspace | None = None) -> list[FileChange]:
        """Compute exact three-state delta relative to base mount or ``since``."""
        from .diff import compute_changes

        return compute_changes(self, since=since)

    def changes_dict(self, since: Checkpoint | Workspace | None = None) -> dict[str, ChangeKind]:
        """Return ``{path: ChangeKind}`` mapping for all changes relative to ``since``."""
        return {change.path: change.kind for change in self.changes(since=since)}

    def commit_to(
        self,
        target_dir: str | os.PathLike[str],
        paths: Iterable[str | os.PathLike[str]] | None = None,
    ) -> CommitResult:
        """Materialize workspace deltas to ``target_dir`` with optimistic conflict detection."""
        from .diff import commit_to

        return commit_to(self, target_dir=target_dir, paths=paths)
