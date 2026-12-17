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
| `use_cases/__init__.py` | Registry and deterministic offline runner (`run_all_use_cases`, `list_use_cases`) for the practical use-case suite. |
| `use_cases/__main__.py` | CLI entrypoint enabling `python -m use_cases` and `python -m use_cases --json`. |
| `use_cases/speculative_patch_tournament.py` | Parallel speculative patch evaluation & AST/contract tournament over a mounted `DirSource`, including sandbox quarantine, checkpoint refinement, atomic commit, and a fair `shutil.copytree` baseline. |
| `use_cases/staged_migration_rollback.py` | Multi-stage repository migration with immutable `Checkpoint` history, `changes(since=...)` stage audits, directory whiteouts, file/directory structural replacements, `SnapshotSource` golden mounts, selective commit, and a full-dict snapshot baseline. |
| `use_cases/optimistic_fleet_merger.py` | Concurrent multi-agent fleet coordinator using SHA-256 baseline fingerprinting to separate write-write collisions (selective `commit_to(paths=...)` salvage) from read-dependency invalidations, contrasted against an unguarded blind-apply baseline. |
| `benchmarks/__init__.py` | Benchmark package exports (`run_benchmarks`). |
| `benchmarks/bench_use_cases.py` | Offline latency (`time.perf_counter()`), isolated peak-memory (`tracemalloc`), scaling, and baseline-comparison harness supporting `--json`, `--runs`, and `--seed`. |
| `tests/test_use_cases.py` | End-to-end quantitative domain tests, baseline parity/differentiation assertions, strict input validation, `PYTHONHASHSEED` determinism checks, and benchmark harness CLI/schema tests. |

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

## Practical Use Cases

Three standalone offline workflows under `use_cases/` demonstrate how `lazy_cow_workspace` applies to real software-engineering pipelines:

1. **Speculative Patch Tournament & Sandboxed Verifier (`use_cases/speculative_patch_tournament.py`)**: Mounts a 240-file service repository once via `DirSource` (`0` upfront reads), forks 5 competing remediation patches in $`\mathcal{O}(1)`$, quarantines a path-traversal escape attempt via `PathTraversalError`, checks syntax/AST policy and behavioral contracts directly against each virtual `Workspace`, refines the winning patch on a forked `Checkpoint` (`changes(since=...)`), and materializes the verified delta atomically with `commit_to()`.
2. **Staged Migration with Checkpoint Audit & Snapshot Rollback (`use_cases/staged_migration_rollback.py`)**: Orchestrates a 3-stage migration featuring file-to-directory route sharding, scratch write-then-revert no-op delta collapse, automatic rollback from a failed stage to an immutable `Checkpoint`, directory-prefix whiteout retirement with nested stub recreation, directory-to-file consolidation, read-only `SnapshotSource` golden-checkpoint verification, and selective path materialization (`commit_to(paths=...)`) that holds back experimental files.
3. **Optimistic Multi-Agent Fleet Merger & Conflict Salvager (`use_cases/optimistic_fleet_merger.py`)**: Forks 6 concurrent agent workspaces over a shared 200-file `DirSource` repository while an external host edit mutates `contracts/api_schema.json` mid-flight. Uses `ConflictError` triage to preserve atomic pre-flight safety, selectively salvage disjoint files on pure write-write collisions via `commit_to(paths=...)`, and reject agents whose observed read dependencies changed rather than committing stale derived outputs.

Run all three practical use cases offline:

```bash
python -m use_cases
python -m use_cases --json
```

---

## Benchmarks

Run the reproducible offline benchmark harness (fixture setup, cold `MemorySource` creation, and between-run disk resets are excluded from timed `time.perf_counter()` loops; peak memory is measured in dedicated isolated `tracemalloc` passes for both solutions and baselines):

```bash
python -m benchmarks.bench_use_cases
python -m benchmarks.bench_use_cases --json --runs 8 --seed 42
```

Measured locally on Windows 11 / Python 3.13.9 (`--runs 8 --seed 42`; `speculative_patch_tournament` caps its slow `shutil.copytree` baseline at `baseline_runs=3`; all `quality_metrics` are deterministic across `PYTHONHASHSEED=1` and `42`):

| Use Case | Mean (ms) | P50 (ms) | P95 (ms) | Ops/s | Peak Mem (KB) | Base Mem (KB) | Baseline Comparison & Deterministic Quality |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| `speculative_patch_tournament` (160 files, 5 candidates) | 33.53 | 33.54 | 35.15 | 29.8 | 329.5 | 217.2 | **22.8x faster** vs `shutil.copytree` (764.79 ms, 3 runs); `2` body reads / `22` total touched-file SHA-256 opens vs `954` files copied (**97.69% I/O reduction**); identical winner (`cand_minimal_clean`, score `91.25`) |
| `staged_migration_rollback` (2,000 files, 3 stages, 1 rollback) | 3.11 | 3.09 | 3.19 | 321.2 | 48.9 | 206.4 | **4.2x lower peak memory** vs zero-extra-copy `dict` snapshot + bytes-equality diff (2.77 ms, `0.89x` at 3 stages); at 2,000 files / 10 stages reaches **1.27x faster** (4.62 ms vs 5.85 ms) and **7.9x lower memory** (71.5 KB vs 562.7 KB); exact diff parity, `0` snapshot mount reads, `17` diverged paths verified isolated |
| `optimistic_fleet_merger` (200 files, 6 agents + host edit) | 49.90 | 48.65 | 55.97 | 20.0 | 307.1 | 14.5 | Safety vs unguarded blind-apply (3.79 ms): catches **3/3 conflicts** (`0` silent overwrites, `0` stale read commits, `1` file salvaged) vs blind-apply's `2` silent overwrites & `1` stale commit; flat `3` body reads / `21` fingerprint opens and flat latency (`49.18 ms` at 100 files vs `47.85 ms` at 400 files) |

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
