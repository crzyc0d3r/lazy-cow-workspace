# Lazy Copy-on-Write Virtual Workspace with Instant Branch Forking

Zero-copy-on-mount virtual workspace supporting $`\mathcal{O}(1)`$ branch forking, unified overlay read/write/delete with whiteout tombstones, and selective checkpoint diffing with optimistic concurrency conflict detection.

Inspired by user-space virtual sandbox filesystem architectures such as [SandFS](https://github.com/lydakis/SandFS), `lazy-cow-workspace` provides a pure-Python, zero-dependency (standard library only), cross-platform (Windows and POSIX) Copy-on-Write overlay engine for running concurrent code-editing attempts over large repositories without duplicating directory trees on disk or risking cross-branch race conditions.

---

## Why Lazy Copy-on-Write Workspaces?

Evaluating parallel coding or refactoring strategies against a large repository presents a classic systems trade-off:
- **Full directory copying (`shutil.copytree`)** duplicates thousands of untouched files per attempt, wasting gigabytes of disk space and adding multi-second setup latency before a branch edits a single line.
- **Sharing one working directory** across concurrent workers creates read/write and write/delete race conditions, corrupting intermediate states.

`lazy-cow-workspace` resolves both problems in user space:

1. **Zero-Copy Lazy Mounts (`Source`)**: `DirSource` mounts an existing directory with **zero file copies and zero directory scans**. File bodies are fetched lazily on first `read_bytes()` / `read_text()`, directory entries are enumerated lazily on `list_files()`, and all operations record instrumented I/O counters (`read_count`, `bytes_read`, `stat_count`, `list_count`, `fingerprint_count`) alongside SHA-256 and `(mtime_ns, size)` fingerprints.
2. **Persistent-Tree $`\mathcal{O}(1)`$ Fork & Checkpoint Isolation (`Workspace`)**: Every `Workspace` stores mutations in an immutable persistent directory/file trie (`OverlayNode` with `MappingProxyType` children) plus an immutable persistent baseline-observation trie (`ObservedTrieNode`). Calling `fork()` or `checkpoint()` copies **only root pointers in $`\mathcal{O}(1)`$ time and $`\mathcal{O}(1)`$ memory**. Subsequent writes or deletes on either a parent workspace or any forked child copy each node and its child map along the affected path, guaranteeing complete mutual isolation—post-fork parent mutations never leak into already-forked children, and child mutations never leak into parents or siblings.
3. **Whiteout Tombstones & Delta Simplification (`changes`)**: Deleting an inherited file records a `TOMBSTONE` whiteout node; deleting an entire directory prefix (`remove("src/legacy")`) records a `whiteout_dir` tombstone masking all inherited descendants beneath that prefix while still permitting new files to be recreated inside that path. The three-state diff engine (`ADDED`, `MODIFIED`, `DELETED`) evaluates only touched overlay paths and whiteout prefixes—collapsing `create -> delete` and `write -> revert-to-identical-bytes` sequences to zero spurious deltas without scanning untouched repository files.
4. **Path-Traversal Sandbox & Optimistic Concurrency Commit (`commit_to`)**: All virtual paths normalize to relative POSIX paths while rejecting `..` escapes, NUL bytes, leading absolute slashes, UNC paths, Windows drive letters/colons, and host symlink escapes (`PathTraversalError`). Before writing a single byte to disk, `commit_to(target_dir, paths=None)` re-verifies every touched base file against live disk fingerprints and raises `ConflictError` atomically if an external writer or earlier winning branch mutated an underlying `DirSource` file since mount/read.
Use a disposable directory for `./my_repo`. It must already exist, and the example writes the winning branch’s changes to it.

---

## Architecture Flow

![Two lazy copy-on-write branches share a source and check disk fingerprints before committing changes.](docs/architecture.svg)

---

## CODE MAP

| File | Responsibility |
| :--- | :--- |
| `lazy_cow_workspace/__init__.py` | Public package exports (`Workspace`, `Checkpoint`, `DirSource`, `MemorySource`, `SnapshotSource`, `ChangeKind`, `FileChange`, `CommitResult`, `ConflictError`, `PathTraversalError`, `normalize_vpath`). |
| `lazy_cow_workspace/sources.py` | Read-only `Source` abstraction (`DirSource`, `MemorySource`, `SnapshotSource`), path-traversal-safe `normalize_vpath` validator, lazy read caching, I/O instrumentation (`SourceStats`), and SHA-256 / `(mtime_ns, size)` `FileFingerprint` probes. |
| `lazy_cow_workspace/workspace.py` | Persistent immutable path-copied `OverlayNode` and `ObservedTrieNode` tries, `Checkpoint` snapshots, and `Workspace` API (`read_bytes`, `read_text`, `write_bytes`, `write_text`, `remove`, `exists`, `is_file`, `is_dir`, `list_files`, `checkpoint`, $`\mathcal{O}(1)`$ `fork`). |
| `lazy_cow_workspace/diff.py` | Three-state `compute_changes(current, since=...)` delta engine (`ADDED`, `MODIFIED`, `DELETED`) with no-op simplification and pre-flight conflict-checked selective `commit_to(target_dir, paths=None)` materializer. |
| `lazy_cow_workspace/cli.py` | End-to-end demonstration mounting a 200-file synthetic repository with `0` bytes read on mount, forking 3 concurrent branches in $`\mathcal{O}(1)`$, computing diffs, committing the winner, and catching `ConflictError` on a competing branch. |
| `lazy_cow_workspace/__main__.py` | Module entrypoint enabling `python -m lazy_cow_workspace`. |
| `tests/__init__.py` | Test package marker for `unittest` discovery. |
| `tests/test_workspace.py` | Comprehensive test suite verifying fork isolation, post-fork parent edits, 200-file zero-read mount & 10-branch $`\mathcal{O}(1)`$ forking, file & directory whiteout tombstones, delta simplification, path-traversal defense, and `ConflictError` detection. |

---

## Quick Usage Example

```python
from lazy_cow_workspace import ConflictError, DirSource, Workspace

# 1. Mount a host directory with 0 upfront file copies or reads.
source = DirSource("./my_repo")
base = Workspace(source)
assert source.read_count == 0

# 2. Fork isolated parallel branches in O(1) time.
attempt_a = base.fork()
attempt_b = base.fork()

# 3. Mutate branches independently without cross-branch interference.
attempt_a.write_text("src/config.py", "TIMEOUT = 30\n")
attempt_a.remove("src/deprecated_dir", missing_ok=True)  # Directory prefix whiteout tombstone

attempt_b.write_text("src/config.py", "TIMEOUT = 5\n")

# 4. Inspect three-state deltas (ADDED, MODIFIED, DELETED).
for change in attempt_a.changes():
    print(change.kind.value, change.path)

# 5. Commit winning branch; competing branch detects optimistic concurrency conflict.
attempt_a.commit_to("./my_repo")

try:
    attempt_b.commit_to("./my_repo")
except ConflictError as err:
    print("Blocked stale overwrite:", err)
```

---

## Run & Test Instructions

Requires **Python 3.12+** using the standard library only (zero external packages to install).

Run the 200-file multi-branch CLI demonstration:

```bash
python -m lazy_cow_workspace
```

Emit machine-readable JSON output from the CLI demonstration:

```bash
python -m lazy_cow_workspace --json
```

Run the full unit test suite:

```bash
python -m unittest discover -s tests -v
```

---

## References

- [SandFS: Sandboxed Copy-on-Write Filesystem](https://github.com/lydakis/SandFS)
