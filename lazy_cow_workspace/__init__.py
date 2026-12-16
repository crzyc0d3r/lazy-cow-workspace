"""Lazy Copy-on-Write virtual workspace with O(1) branch forking and conflict-checked commit."""

from .diff import (
    ChangeKind,
    CommitResult,
    FileChange,
    commit_to,
    compute_changes,
)
from .sources import (
    ConflictDetail,
    ConflictError,
    DirSource,
    FileFingerprint,
    MemorySource,
    PathTraversalError,
    SnapshotSource,
    Source,
    SourceStats,
    WorkspaceError,
    normalize_vpath,
)
from .workspace import (
    Checkpoint,
    Workspace,
)

__all__ = [
    "ChangeKind",
    "Checkpoint",
    "CommitResult",
    "ConflictDetail",
    "ConflictError",
    "DirSource",
    "FileChange",
    "FileFingerprint",
    "MemorySource",
    "PathTraversalError",
    "SnapshotSource",
    "Source",
    "SourceStats",
    "Workspace",
    "WorkspaceError",
    "commit_to",
    "compute_changes",
    "normalize_vpath",
]
