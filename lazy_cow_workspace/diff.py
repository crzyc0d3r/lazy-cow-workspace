"""Three-state overlay diff engine and conflict-checked selective commit materializer."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from enum import Enum
import os
from pathlib import Path
import shutil

from .sources import (
    ConflictDetail,
    ConflictError,
    FileFingerprint,
    PathTraversalError,
    is_under_prefix,
    normalize_vpath,
)
from .workspace import (
    EMPTY_OVERLAY_NODE,
    INHERIT,
    Checkpoint,
    FileEntry,
    OverlayNode,
    Workspace,
)


class ChangeKind(str, Enum):
    """Three-state file delta classification."""

    ADDED = "ADDED"
    MODIFIED = "MODIFIED"
    DELETED = "DELETED"


@dataclass(frozen=True, slots=True)
class FileChange:
    """Single normalized POSIX path change between two workspace states."""

    path: str
    kind: ChangeKind


@dataclass(frozen=True, slots=True)
class CommitResult:
    """Summary of files materialized to a host directory by ``commit_to``."""

    target_dir: Path
    added: tuple[str, ...]
    modified: tuple[str, ...]
    deleted: tuple[str, ...]

    @property
    def total_changes(self) -> int:
        """Total number of file additions, modifications, and deletions applied."""
        return len(self.added) + len(self.modified) + len(self.deleted)


def _diff_cross_source(
    current: Workspace | Checkpoint,
    since: Workspace | Checkpoint,
) -> list[FileChange]:
    """Fallback diff when ``current`` and ``since`` do not share the same base Source."""
    prev_files = set(since.list_files())
    curr_files = set(current.list_files())
    all_paths = sorted(prev_files | curr_files)

    changes: list[FileChange] = []
    for path in all_paths:
        in_prev = path in prev_files
        in_curr = path in curr_files
        if not in_prev and in_curr:
            changes.append(FileChange(path=path, kind=ChangeKind.ADDED))
        elif in_prev and not in_curr:
            changes.append(FileChange(path=path, kind=ChangeKind.DELETED))
        else:
            fp_prev = since._fingerprint(path)
            fp_curr = current._fingerprint(path)
            if not fp_prev.matches(fp_curr):
                changes.append(FileChange(path=path, kind=ChangeKind.MODIFIED))
    return changes


def _collect_diff_candidates(
    node_a: OverlayNode | None,
    node_b: OverlayNode | None,
    masked_a: bool,
    masked_b: bool,
    candidate_paths: set[str],
    whiteout_prefixes: set[str],
    current_prefix: str = "",
) -> None:
    """Collect candidate paths differing between two persistent OverlayNode tries.

    Exploits immutable structural sharing: whenever ``node_a is node_b`` and
    their ancestor mask states agree, the entire shared subtree is skipped in O(1).
    """
    if node_a is node_b and masked_a == masked_b:
        return

    file_a = node_a.file_state if node_a is not None else INHERIT
    file_b = node_b.file_state if node_b is not None else INHERIT
    child_masked_a = masked_a or isinstance(file_a, FileEntry)
    child_masked_b = masked_b or isinstance(file_b, FileEntry)

    if current_prefix:
        if file_a is not INHERIT or file_b is not INHERIT:
            candidate_paths.add(current_prefix)
        if masked_a != masked_b:
            whiteout_prefixes.add(current_prefix)

    children_a = node_a.children if node_a is not None else {}
    children_b = node_b.children if node_b is not None else {}
    for name in children_a.keys() | children_b.keys():
        child_a = children_a.get(name)
        child_b = children_b.get(name)
        next_masked_a = child_masked_a or (child_a is not None and child_a.whiteout_dir)
        next_masked_b = child_masked_b or (child_b is not None and child_b.whiteout_dir)
        sub_prefix = f"{current_prefix}/{name}" if current_prefix else name
        _collect_diff_candidates(
            child_a,
            child_b,
            next_masked_a,
            next_masked_b,
            candidate_paths,
            whiteout_prefixes,
            sub_prefix,
        )


def compute_changes(
    current: Workspace | Checkpoint,
    since: Workspace | Checkpoint | None = None,
) -> list[FileChange]:
    """Compute exact three-state delta between ``current`` and ``since`` (or base mount).

    Collapses intermediate write-then-revert and create-then-delete sequences cleanly
    without scanning or reading untouched base files when ``current`` and ``since``
    share the same mounted ``Source``.
    """
    if not isinstance(current, (Workspace, Checkpoint)):
        raise TypeError(
            f"current must be a Workspace or Checkpoint, got {type(current).__name__}"
        )
    if since is not None and not isinstance(since, (Workspace, Checkpoint)):
        raise TypeError(
            f"since must be a Workspace, Checkpoint, or None, got {type(since).__name__}"
        )

    if since is not None and since.source is not current.source:
        return _diff_cross_source(current, since)

    base_source = current.source
    since_root = EMPTY_OVERLAY_NODE if since is None else since._root
    curr_root = current._root

    if since_root is curr_root:
        return []

    candidate_paths: set[str] = set()
    whiteout_prefixes: set[str] = set()
    _collect_diff_candidates(
        since_root,
        curr_root,
        since_root.whiteout_dir,
        curr_root.whiteout_dir,
        candidate_paths,
        whiteout_prefixes,
    )

    for prefix in whiteout_prefixes:
        if base_source.file_exists(prefix):
            candidate_paths.add(prefix)
        if base_source.dir_exists(prefix):
            for base_path in base_source.list_files(prefix):
                if is_under_prefix(base_path, prefix):
                    candidate_paths.add(base_path)

    changes: list[FileChange] = []
    for path in sorted(candidate_paths):
        parts = path.split("/")
        tag1, entry1 = since_root.resolve_file(parts)
        tag2, entry2 = curr_root.resolve_file(parts)

        if tag1 == "BASE" and tag2 == "BASE":
            continue
        if tag1 == "DELETED" and tag2 == "DELETED":
            continue

        if tag1 == "BASE" and tag2 == "DELETED":
            if base_source.file_exists(path):
                changes.append(FileChange(path=path, kind=ChangeKind.DELETED))
        elif tag1 == "DELETED" and tag2 == "BASE":
            if base_source.file_exists(path):
                changes.append(FileChange(path=path, kind=ChangeKind.ADDED))
        elif tag1 == "DELETED" and tag2 == "OVERLAY":
            changes.append(FileChange(path=path, kind=ChangeKind.ADDED))
        elif tag1 == "OVERLAY" and tag2 == "DELETED":
            changes.append(FileChange(path=path, kind=ChangeKind.DELETED))
        elif tag1 == "OVERLAY" and tag2 == "OVERLAY":
            assert entry1 is not None and entry2 is not None
            if entry1.sha256 != entry2.sha256 or entry1.content != entry2.content:
                changes.append(FileChange(path=path, kind=ChangeKind.MODIFIED))
        elif tag1 == "BASE" and tag2 == "OVERLAY":
            assert entry2 is not None
            if not base_source.file_exists(path):
                changes.append(FileChange(path=path, kind=ChangeKind.ADDED))
            else:
                fp = base_source.observe(path)
                if not fp.exists:
                    changes.append(FileChange(path=path, kind=ChangeKind.ADDED))
                elif fp.size != len(entry2.content) or fp.sha256 != entry2.sha256:
                    changes.append(FileChange(path=path, kind=ChangeKind.MODIFIED))
        elif tag1 == "OVERLAY" and tag2 == "BASE":
            assert entry1 is not None
            if not base_source.file_exists(path):
                changes.append(FileChange(path=path, kind=ChangeKind.DELETED))
            else:
                fp = base_source.observe(path)
                if not fp.exists:
                    changes.append(FileChange(path=path, kind=ChangeKind.DELETED))
                elif fp.size != len(entry1.content) or fp.sha256 != entry1.sha256:
                    changes.append(FileChange(path=path, kind=ChangeKind.MODIFIED))

    return changes


def _resolve_safe_target_path(real_target_root: Path, norm_vpath: str) -> Path:
    """Resolve ``norm_vpath`` inside ``real_target_root`` rejecting symlink escapes."""
    segments = norm_vpath.split("/")
    cursor = real_target_root
    for idx, seg in enumerate(segments):
        cursor = cursor / seg
        is_last = idx == len(segments) - 1
        if cursor.is_symlink():
            if not is_last:
                raise PathTraversalError(
                    f"Refusing to traverse symlink directory during commit: {cursor}"
                )
            resolved_link = cursor.resolve()
            if not resolved_link.is_relative_to(real_target_root):
                raise PathTraversalError(
                    f"Refusing to overwrite symlink pointing outside target root: {cursor}"
                )
        elif cursor.exists():
            resolved_cur = cursor.resolve()
            if not resolved_cur.is_relative_to(real_target_root):
                raise PathTraversalError(
                    f"Target path escapes commit root {real_target_root}: {cursor}"
                )
    return cursor


def commit_to(
    workspace: Workspace,
    target_dir: str | os.PathLike[str],
    paths: Iterable[str | os.PathLike[str]] | None = None,
) -> CommitResult:
    """Selectively materialize workspace deltas to ``target_dir`` with conflict detection.

    Verifies that every touched base file (or every touched file matching ``paths``
    during selective commit) still matches its baseline fingerprint on the mounted
    ``Source`` before applying any filesystem mutations. Raises ``ConflictError``
    atomically prior to writing if any external modification is detected.
    """
    if not isinstance(workspace, Workspace):
        raise TypeError(f"commit_to requires a Workspace, got {type(workspace).__name__}")

    selected_prefixes: list[str] | None = None
    if paths is not None:
        selected_prefixes = [normalize_vpath(p) for p in paths]

    target_path = Path(target_dir)
    if target_path.exists() and not target_path.is_dir():
        raise NotADirectoryError(f"Commit target path is not a directory: {target_path}")
    target_path.mkdir(parents=True, exist_ok=True)
    real_target = target_path.resolve()

    all_changes = compute_changes(workspace, since=None)
    if selected_prefixes is None:
        selected_changes = all_changes
    else:
        selected_changes = [
            ch
            for ch in all_changes
            if any(is_under_prefix(ch.path, sel) for sel in selected_prefixes)
        ]

    # Collect baseline fingerprints to verify prior to mutating target_dir.
    check_baselines: dict[str, FileFingerprint] = {}
    for obs_path, baseline_fp in workspace._observed.iter_items():
        if selected_prefixes is None or any(
            is_under_prefix(obs_path, sel) for sel in selected_prefixes
        ):
            check_baselines[obs_path] = baseline_fp

    for ch in selected_changes:
        if ch.path not in check_baselines:
            if ch.kind is ChangeKind.DELETED:
                # Every base file present when remove() executed was already pinned in
                # workspace._observed. An unobserved DELETED path indicates a new file
                # created externally beneath a whiteout prefix after deletion.
                check_baselines[ch.path] = FileFingerprint(exists=False)
            else:
                check_baselines[ch.path] = workspace.source.observe(ch.path)

    conflicts: list[ConflictDetail] = []
    for vpath in sorted(check_baselines):
        expected_fp = check_baselines[vpath]
        actual_fp = workspace.source.current_fingerprint(vpath)
        if not expected_fp.matches(actual_fp):
            if not expected_fp.exists and actual_fp.exists:
                reason = "created externally since mount/read"
            elif expected_fp.exists and not actual_fp.exists:
                reason = "deleted externally since mount/read"
            else:
                reason = "modified externally since mount/read"
            conflicts.append(
                ConflictDetail(
                    path=vpath,
                    reason=reason,
                    expected=expected_fp,
                    actual=actual_fp,
                )
            )

    # Pre-validate all target paths before modifying disk.
    resolved_targets: dict[str, Path] = {
        ch.path: _resolve_safe_target_path(real_target, ch.path)
        for ch in selected_changes
    }

    # Pre-flight structural type-conflict checks (competing dir-vs-file and file-vs-dir commits).
    selected_deleted_set = {
        ch.path for ch in selected_changes if ch.kind is ChangeKind.DELETED
    }
    conflict_paths_seen = {c.path for c in conflicts}

    for ch in selected_changes:
        dest = resolved_targets[ch.path]
        if dest.exists() and not dest.is_symlink() and dest.is_dir():
            unaccounted: list[str] = []
            for dirpath, dirnames, filenames in os.walk(dest, followlinks=False):
                cur_dir = Path(dirpath)
                for dname in dirnames:
                    dpath = cur_dir / dname
                    if dpath.is_symlink():
                        unaccounted.append(dpath.relative_to(real_target).as_posix())
                for fname in filenames:
                    rel = (cur_dir / fname).relative_to(real_target).as_posix()
                    if rel not in selected_deleted_set:
                        unaccounted.append(rel)
            if unaccounted and ch.path not in conflict_paths_seen:
                unaccounted.sort()
                sample = ", ".join(unaccounted[:3])
                conflicts.append(
                    ConflictDetail(
                        path=ch.path,
                        reason=(
                            "target path is an existing directory containing "
                            f"uncommitted files ({sample})"
                        ),
                        expected=FileFingerprint(exists=False),
                        actual=FileFingerprint(exists=True),
                    )
                )
                conflict_paths_seen.add(ch.path)

        if ch.kind is ChangeKind.DELETED:
            continue

        parts = ch.path.split("/")
        for idx in range(1, len(parts)):
            anc = "/".join(parts[:idx])
            if anc in selected_deleted_set:
                continue
            anc_dest = _resolve_safe_target_path(real_target, anc)
            if anc_dest.exists() and (anc_dest.is_file() or anc_dest.is_symlink()):
                if ch.path not in conflict_paths_seen:
                    conflicts.append(
                        ConflictDetail(
                            path=ch.path,
                            reason=f"ancestor path '{anc}' is an existing file on disk",
                            expected=FileFingerprint(exists=False),
                            actual=FileFingerprint(exists=True),
                        )
                    )
                    conflict_paths_seen.add(ch.path)
                break

    if conflicts:
        raise ConflictError(conflicts)

    deleted_paths: list[str] = []
    added_paths: list[str] = []
    modified_paths: list[str] = []

    # Phase 1: Apply deletions first so file<->directory replacements succeed cleanly.
    for ch in selected_changes:
        if ch.kind is not ChangeKind.DELETED:
            continue
        dest = resolved_targets[ch.path]
        if dest.is_symlink() or dest.is_file():
            dest.unlink()
        elif dest.is_dir():
            shutil.rmtree(dest)

        parent = dest.parent
        while parent != real_target and parent.is_relative_to(real_target):
            if parent.exists() and parent.is_dir() and not any(parent.iterdir()):
                parent.rmdir()
                parent = parent.parent
            else:
                break
        deleted_paths.append(ch.path)

    # Phase 2: Apply additions and modifications.
    for ch in selected_changes:
        if ch.kind is ChangeKind.DELETED:
            continue
        dest = resolved_targets[ch.path]
        payload = workspace.read_bytes(ch.path)

        if dest.is_symlink():
            dest.unlink()
        elif dest.exists() and dest.is_dir():
            shutil.rmtree(dest)

        dest.parent.mkdir(parents=True, exist_ok=True)
        if not dest.parent.resolve().is_relative_to(real_target):
            raise PathTraversalError(
                f"Parent directory escaped commit root {real_target}: {dest.parent}"
            )
        dest.write_bytes(payload)

        if ch.kind is ChangeKind.ADDED:
            added_paths.append(ch.path)
        else:
            modified_paths.append(ch.path)

    # Refresh committing workspace's own baseline if committed in-place to source host_root.
    if workspace.source.host_root is not None and workspace.source.host_root == real_target:
        for ch in selected_changes:
            updated_fp = workspace.source.current_fingerprint(ch.path)
            workspace._observed = workspace._observed.put_replace(
                ch.path.split("/"), updated_fp
            )

    return CommitResult(
        target_dir=real_target,
        added=tuple(added_paths),
        modified=tuple(modified_paths),
        deleted=tuple(deleted_paths),
    )
