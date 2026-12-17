"""Use Case 3: Optimistic Multi-Agent Fleet Merger & Conflict Salvager.

Coordinates a fleet of concurrent forked agent workspaces against a shared
``DirSource`` repository, using SHA-256 baseline fingerprinting and
``ConflictError`` triage to distinguish pure write-write collisions (where
disjoint non-conflicting files can be selectively salvaged via
``commit_to(..., paths=...)``) from read-dependency invalidations (which require
full agent rebase to avoid committing stale derived artifacts).
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path
import random
import shutil
import tempfile
from typing import Any, Literal

from lazy_cow_workspace import (
    ConflictError,
    DirSource,
    Workspace,
    normalize_vpath,
)

SLUG = "optimistic_fleet_merger"
TITLE = "Optimistic Multi-Agent Fleet Merger & Conflict Salvager"
SUMMARY = (
    "Coordinates concurrent forked agent workspaces against a shared DirSource "
    "repository, using SHA-256 baseline fingerprinting to detect write collisions, "
    "read-dependency invalidations, and external host edits while selectively "
    "salvaging safe non-conflicting files."
)


def _require_int(value: Any, name: str, *, minimum: int | None = None) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an int (not bool), got {type(value).__name__}")
    if minimum is not None and value < minimum:
        raise ValueError(f"{name} must be >= {minimum}, got {value}")
    return value


def _require_non_empty_str(value: Any, name: str) -> str:
    if not isinstance(value, str):
        raise TypeError(f"{name} must be str, got {type(value).__name__}")
    stripped = value.strip()
    if not stripped:
        raise ValueError(f"{name} must be a non-empty string")
    return stripped


def _materialize_sequence(items: Any, name: str) -> tuple[Any, ...]:
    if isinstance(items, (str, bytes, bytearray, Mapping)):
        raise TypeError(f"{name} must be a sequence or iterable, not {type(items).__name__}")
    if not isinstance(items, Iterable):
        raise TypeError(f"{name} must be iterable, got {type(items).__name__}")
    return tuple(items)


@dataclass(frozen=True, slots=True)
class AgentWorkSpec:
    """Declarative work plan for one concurrently forked agent workspace."""

    agent_id: str
    priority: int
    read_dependencies: tuple[str, ...] = ()
    writes: tuple[tuple[str, str], ...] = ()
    deletes: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        aid = _require_non_empty_str(self.agent_id, "agent_id")
        prio = _require_int(self.priority, "priority")

        reads = tuple(
            normalize_vpath(_require_non_empty_str(p, "read_dependencies element"))
            for p in _materialize_sequence(self.read_dependencies, "read_dependencies")
        )

        raw_writes = _materialize_sequence(self.writes, "writes")
        norm_writes: list[tuple[str, str]] = []
        for entry in raw_writes:
            if not isinstance(entry, tuple) or len(entry) != 2:
                raise TypeError("writes elements must be (path, content) 2-tuples")
            wpath, wcontent = entry
            if not isinstance(wcontent, str):
                raise TypeError(f"write content for {wpath!r} must be str")
            norm_writes.append((normalize_vpath(_require_non_empty_str(wpath, "write path")), wcontent))

        dels = tuple(
            normalize_vpath(_require_non_empty_str(p, "deletes element"))
            for p in _materialize_sequence(self.deletes, "deletes")
        )

        object.__setattr__(self, "agent_id", aid)
        object.__setattr__(self, "priority", prio)
        object.__setattr__(self, "read_dependencies", reads)
        object.__setattr__(self, "writes", tuple(norm_writes))
        object.__setattr__(self, "deletes", dels)


@dataclass(frozen=True, slots=True)
class ExternalMutation:
    """External host commit occurring on disk mid-flight during fleet integration."""

    after_agent_index: int
    path: str
    action: Literal["write", "delete"]
    content: str | None = None

    def __post_init__(self) -> None:
        idx = _require_int(self.after_agent_index, "after_agent_index", minimum=0)
        norm = normalize_vpath(_require_non_empty_str(self.path, "ExternalMutation.path"))
        if self.action not in ("write", "delete"):
            raise ValueError("ExternalMutation.action must be 'write' or 'delete'")
        if self.action == "write":
            if not isinstance(self.content, str):
                raise TypeError("ExternalMutation with action='write' requires str content")
        elif self.content is not None:
            raise ValueError("ExternalMutation with action='delete' must have content=None")
        object.__setattr__(self, "after_agent_index", idx)
        object.__setattr__(self, "path", norm)


@dataclass(frozen=True, slots=True)
class AgentCommitOutcome:
    """Structured triage and commit outcome for a single agent branch."""

    agent_id: str
    priority: int
    disposition: str
    committed_paths: tuple[str, ...]
    conflicted_paths: tuple[str, ...]
    read_dependency_conflicts: tuple[str, ...]
    sibling_diff_count: int
    atomic_preflight_verified: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "agent_id": self.agent_id,
            "priority": self.priority,
            "disposition": self.disposition,
            "committed_paths": list(self.committed_paths),
            "conflicted_paths": list(self.conflicted_paths),
            "read_dependency_conflicts": list(self.read_dependency_conflicts),
            "sibling_diff_count": self.sibling_diff_count,
            "atomic_preflight_verified": self.atomic_preflight_verified,
        }


def populate_fleet_repo(root: str | Path, *, file_count: int = 200, seed: int = 42) -> dict[str, Any]:
    """Populate a realistic multi-subsystem host repository on disk."""
    n_files = _require_int(file_count, "file_count", minimum=20)
    rng_seed = _require_int(seed, "seed")
    rng = random.Random(rng_seed)

    root_path = Path(root)
    root_path.mkdir(parents=True, exist_ok=True)

    files: dict[str, str] = {
        "contracts/api_schema.json": '{"schema_version": 1, "auth_mode": "bearer"}\n',
        "services/gateway/auth.py": (
            '"""Gateway auth guard."""\n'
            "MAX_RETRIES = 5\n"
            "ALLOW_LEGACY_TOKENS = True\n"
        ),
        "docs/api_overview.md": "# API Overview\nCurrent schema version: 1.\n",
        "infra/limits.toml": "max_concurrency = 32\ntimeout_sec = 15\n",
    }
    for dep_idx in range(4):
        files[f"services/deprecated_batch/job_{dep_idx:02d}.py"] = (
            f'"""Deprecated batch job {dep_idx:02d}."""\nJOB_ID = {dep_idx}\n'
        )

    areas = ("accounts", "billing", "events", "ingestion", "storage")
    remaining = max(0, n_files - len(files))
    for idx in range(remaining):
        area = areas[idx % len(areas)]
        val = rng.randint(1, 500)
        files[f"services/{area}/svc_{idx:03d}.py"] = (
            f'"""Service module {idx:03d} in {area}."""\n'
            f"SERVICE_ID = {idx}\n"
            f"CAPACITY = {val}\n"
        )

    for rel_path in sorted(files):
        dest = root_path.joinpath(*rel_path.split("/"))
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(files[rel_path].encode("utf-8"))

    return {
        "file_count": len(files),
        "seed": rng_seed,
        "initial_files": files,
    }


def build_default_fleet_plan(seed: int = 42) -> tuple[tuple[AgentWorkSpec, ...], tuple[ExternalMutation, ...]]:
    """Build a 6-agent concurrent fleet plan with write collisions, external mutation, and salvage."""
    _require_int(seed, "seed")
    agents = (
        AgentWorkSpec(
            agent_id="agent_1_security_hotfix",
            priority=1,
            read_dependencies=("services/gateway/auth.py",),
            writes=(
                (
                    "services/gateway/auth.py",
                    '"""Gateway auth guard (hardened)."""\nMAX_RETRIES = 3\nALLOW_LEGACY_TOKENS = False\n',
                ),
                (
                    "services/gateway/rate_guard.py",
                    '"""Per-IP token bucket guard."""\nBURST_LIMIT = 120\n',
                ),
            ),
        ),
        AgentWorkSpec(
            agent_id="agent_2_auth_metrics",
            priority=2,
            read_dependencies=("services/gateway/auth.py",),
            writes=(
                # Collides with agent_1 on auth.py, but auth_counters.py is cleanly salvageable!
                (
                    "services/gateway/auth.py",
                    '"""Gateway auth guard (metrics branch)."""\nMAX_RETRIES = 5\nMETRICS = True\n',
                ),
                (
                    "services/metrics/auth_counters.py",
                    '"""Disjoint auth latency counters."""\nCOUNTERS_ENABLED = True\n',
                ),
            ),
        ),
        AgentWorkSpec(
            agent_id="agent_3_sdk_codegen",
            priority=3,
            # Reads contracts/api_schema.json, which mutates externally before agent_3 commits!
            read_dependencies=("contracts/api_schema.json",),
            writes=(
                (
                    "clients/python_sdk.py",
                    '"""Auto-generated client pinned to schema_version=1."""\nSCHEMA_VERSION = 1\n',
                ),
            ),
        ),
        AgentWorkSpec(
            agent_id="agent_4_docs_sync",
            priority=4,
            read_dependencies=("docs/api_overview.md",),
            writes=(
                ("docs/api_overview.md", "# API Overview\nUpdated operational guidance.\n"),
                ("docs/changelog_entry.md", "## Release Notes\n- Hardened gateway auth.\n"),
            ),
        ),
        AgentWorkSpec(
            agent_id="agent_5_stale_hotfix_dup",
            priority=5,
            read_dependencies=("services/gateway/auth.py",),
            writes=(
                (
                    "services/gateway/auth.py",
                    '"""Stale duplicate edit to auth.py."""\nMAX_RETRIES = 9\n',
                ),
            ),
        ),
        AgentWorkSpec(
            agent_id="agent_6_deadcode_prune",
            priority=6,
            deletes=("services/deprecated_batch",),
        ),
    )

    # External host mutation arrives after agent index 2 (after agent_1 & agent_2) with SAME length!
    external_mutations = (
        ExternalMutation(
            after_agent_index=2,
            path="contracts/api_schema.json",
            action="write",
            content='{"schema_version": 2, "auth_mode": "oauth2"}\n',
        ),
    )
    return agents, external_mutations


def _validate_fleet_inputs(
    agents: Iterable[AgentWorkSpec],
    external_mutations: Iterable[ExternalMutation],
) -> tuple[tuple[AgentWorkSpec, ...], tuple[ExternalMutation, ...]]:
    agent_tuple = _materialize_sequence(agents, "agents")
    if not agent_tuple:
        raise ValueError("agents must contain at least one AgentWorkSpec")
    seen_ids: set[str] = set()
    for ag in agent_tuple:
        if not isinstance(ag, AgentWorkSpec):
            raise TypeError(f"agents must contain AgentWorkSpec, got {type(ag).__name__}")
        if ag.agent_id in seen_ids:
            raise ValueError(f"Duplicate agent_id: {ag.agent_id!r}")
        seen_ids.add(ag.agent_id)

    ext_tuple = _materialize_sequence(external_mutations, "external_mutations")
    for ext in ext_tuple:
        if not isinstance(ext, ExternalMutation):
            raise TypeError(
                f"external_mutations must contain ExternalMutation, got {type(ext).__name__}"
            )
    return agent_tuple, ext_tuple


def _apply_external_mutation(repo_root: Path, mut: ExternalMutation) -> list[str]:
    """Apply an external host mutation and return all affected relative file paths."""
    target = repo_root.joinpath(*mut.path.split("/"))
    affected: list[str] = [mut.path]
    if mut.action == "write":
        assert mut.content is not None
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(mut.content.encode("utf-8"))
    else:
        if target.is_dir():
            for child in sorted(target.rglob("*")):
                if child.is_file():
                    affected.append(child.relative_to(repo_root).as_posix())
            shutil.rmtree(target)
        elif target.is_file():
            target.unlink()
    return affected


def run_optimistic_fleet_merger(
    repo_dir: str | Path,
    agents: Iterable[AgentWorkSpec],
    external_mutations: Iterable[ExternalMutation] = (),
) -> dict[str, Any]:
    """Coordinate concurrent forked agent workspaces with optimistic conflict triage & salvage."""
    agent_tuple, ext_tuple = _validate_fleet_inputs(agents, external_mutations)
    repo_root = Path(repo_dir).resolve()

    source = DirSource(repo_root)
    base_ws = Workspace(source)
    mount_reads = source.read_count

    # 1. Fork all agent workspaces concurrently in O(1) before any writes or commits.
    ordered_agents = sorted(agent_tuple, key=lambda a: (a.priority, a.agent_id))
    agent_workspaces: dict[str, Workspace] = {ag.agent_id: base_ws.fork() for ag in ordered_agents}
    post_fork_reads = source.read_count

    # 2. Execute all agent reads/writes/deletes in complete mutual isolation.
    for ag in ordered_agents:
        ws = agent_workspaces[ag.agent_id]
        for rpath in ag.read_dependencies:
            if ws.is_file(rpath):
                _ = ws.read_text(rpath)
            else:
                _ = ws.observe(rpath)
        for wpath, wcontent in ag.writes:
            ws.write_text(wpath, wcontent)
        for dpath in ag.deletes:
            ws.remove(dpath, missing_ok=False)

    if base_ws.changes():
        raise RuntimeError("Base workspace leaked agent overlay mutations")

    ext_by_step: dict[int, list[ExternalMutation]] = {}
    for mut in ext_tuple:
        ext_by_step.setdefault(mut.after_agent_index, []).append(mut)

    # 3. Integrate agents in priority order with atomic ConflictError triage and selective salvage.
    outcomes: list[AgentCommitOutcome] = []
    last_committed_ws: Workspace | None = None
    total_committed_files = 0
    total_salvaged_files = 0
    conflicts_caught = 0
    read_dep_rejections = 0
    mutated_on_disk: set[str] = set()
    silent_overwrites = 0
    stale_dependency_commits = 0

    for step_idx, ag in enumerate(ordered_agents):
        for mut in ext_by_step.get(step_idx, ()):
            mutated_on_disk.update(_apply_external_mutation(repo_root, mut))

        ws = agent_workspaces[ag.agent_id]
        changes = ws.changes()
        changed_paths = {c.path for c in changes}
        read_only_deps = set(ag.read_dependencies) - changed_paths
        sibling_diff_count = (
            len(ws.changes(since=last_committed_ws)) if last_committed_ws is not None else len(changes)
        )

        if not changes:
            outcomes.append(
                AgentCommitOutcome(
                    agent_id=ag.agent_id,
                    priority=ag.priority,
                    disposition="NO_CHANGES",
                    committed_paths=(),
                    conflicted_paths=(),
                    read_dependency_conflicts=(),
                    sibling_diff_count=sibling_diff_count,
                    atomic_preflight_verified=True,
                )
            )
            continue

        # Snapshot existence of agent's newly added paths before commit to verify atomic failure.
        new_paths = [
            c.path
            for c in changes
            if c.kind.value == "ADDED" and not repo_root.joinpath(*c.path.split("/")).exists()
        ]

        try:
            res = ws.commit_to(repo_root)
            committed = tuple(sorted((*res.added, *res.modified, *res.deleted)))
            if any(dep in mutated_on_disk for dep in read_only_deps):
                stale_dependency_commits += 1
            for cpath in committed:
                if cpath in mutated_on_disk:
                    silent_overwrites += 1
                mutated_on_disk.add(cpath)
            total_committed_files += res.total_changes
            last_committed_ws = ws
            outcomes.append(
                AgentCommitOutcome(
                    agent_id=ag.agent_id,
                    priority=ag.priority,
                    disposition="COMMITTED_FULL",
                    committed_paths=committed,
                    conflicted_paths=(),
                    read_dependency_conflicts=(),
                    sibling_diff_count=sibling_diff_count,
                    atomic_preflight_verified=True,
                )
            )
        except ConflictError as exc:
            conflicts_caught += 1
            # Verify zero partial files leaked to disk on atomic ConflictError.
            atomic_ok = all(
                not repo_root.joinpath(*np.split("/")).exists() for np in new_paths
            )
            conflict_paths = sorted({c.path for c in exc.conflicts})
            conflict_set = set(conflict_paths)
            read_dep_conflicts = sorted(conflict_set - changed_paths)
            safe_paths = sorted(changed_paths - conflict_set)

            if read_dep_conflicts:
                # Never salvage derived writes when an observed read dependency mutated!
                read_dep_rejections += 1
                outcomes.append(
                    AgentCommitOutcome(
                        agent_id=ag.agent_id,
                        priority=ag.priority,
                        disposition="REJECTED_READ_DEPENDENCY",
                        committed_paths=(),
                        conflicted_paths=tuple(conflict_paths),
                        read_dependency_conflicts=tuple(read_dep_conflicts),
                        sibling_diff_count=sibling_diff_count,
                        atomic_preflight_verified=atomic_ok,
                    )
                )
            elif safe_paths:
                salvage_res = None
                remaining_safe = list(safe_paths)
                for _ in range(len(remaining_safe) + 1):
                    if not remaining_safe:
                        break
                    try:
                        salvage_res = ws.commit_to(repo_root, paths=remaining_safe)
                        break
                    except ConflictError as salvage_exc:
                        extra_conflicts = {c.path for c in salvage_exc.conflicts}
                        conflict_set |= extra_conflicts
                        conflict_paths = sorted(conflict_set)
                        next_safe = [p for p in remaining_safe if p not in conflict_set]
                        if len(next_safe) == len(remaining_safe):
                            break
                        remaining_safe = next_safe

                if salvage_res is not None and salvage_res.total_changes > 0:
                    salvaged = tuple(
                        sorted((*salvage_res.added, *salvage_res.modified, *salvage_res.deleted))
                    )
                    if any(dep in mutated_on_disk for dep in read_only_deps):
                        stale_dependency_commits += 1
                    for spath in salvaged:
                        if spath in mutated_on_disk:
                            silent_overwrites += 1
                        mutated_on_disk.add(spath)
                    total_committed_files += salvage_res.total_changes
                    total_salvaged_files += salvage_res.total_changes
                    outcomes.append(
                        AgentCommitOutcome(
                            agent_id=ag.agent_id,
                            priority=ag.priority,
                            disposition="SALVAGED_PARTIAL",
                            committed_paths=salvaged,
                            conflicted_paths=tuple(conflict_paths),
                            read_dependency_conflicts=(),
                            sibling_diff_count=sibling_diff_count,
                            atomic_preflight_verified=atomic_ok,
                        )
                    )
                else:
                    outcomes.append(
                        AgentCommitOutcome(
                            agent_id=ag.agent_id,
                            priority=ag.priority,
                            disposition="REJECTED_ALL_CONFLICTED",
                            committed_paths=(),
                            conflicted_paths=tuple(conflict_paths),
                            read_dependency_conflicts=(),
                            sibling_diff_count=sibling_diff_count,
                            atomic_preflight_verified=atomic_ok,
                        )
                    )
            else:
                outcomes.append(
                    AgentCommitOutcome(
                        agent_id=ag.agent_id,
                        priority=ag.priority,
                        disposition="REJECTED_ALL_CONFLICTED",
                        committed_paths=(),
                        conflicted_paths=tuple(conflict_paths),
                        read_dependency_conflicts=(),
                        sibling_diff_count=sibling_diff_count,
                        atomic_preflight_verified=atomic_ok,
                    )
                )

    # Apply any external mutations scheduled after the final agent index.
    for step_key in sorted(k for k in ext_by_step if k >= len(ordered_agents)):
        for mut in ext_by_step[step_key]:
            _apply_external_mutation(repo_root, mut)

    stats = source.stats.snapshot()
    return {
        "agents_total": len(outcomes),
        "full_commits": sum(1 for o in outcomes if o.disposition == "COMMITTED_FULL"),
        "partial_salvages": sum(1 for o in outcomes if o.disposition == "SALVAGED_PARTIAL"),
        "rejected_read_dependency": read_dep_rejections,
        "rejected_all_conflicted": sum(
            1 for o in outcomes if o.disposition == "REJECTED_ALL_CONFLICTED"
        ),
        "conflicts_caught": conflicts_caught,
        "silent_overwrites": silent_overwrites,
        "stale_dependency_commits": stale_dependency_commits,
        "total_committed_files": total_committed_files,
        "total_salvaged_files": total_salvaged_files,
        "all_atomic_preflight_verified": all(o.atomic_preflight_verified for o in outcomes),
        "mount_read_count": mount_reads,
        "post_fork_read_count": post_fork_reads,
        "total_disk_reads": stats.read_count,
        "total_fingerprint_reads": stats.fingerprint_count,
        "outcomes": [o.to_dict() for o in outcomes],
    }


def run_blind_fleet_baseline(
    repo_dir: str | Path,
    agents: Iterable[AgentWorkSpec],
    external_mutations: Iterable[ExternalMutation] = (),
) -> dict[str, Any]:
    """Fair unguarded blind-apply baseline without baseline fingerprint verification."""
    agent_tuple, ext_tuple = _validate_fleet_inputs(agents, external_mutations)
    repo_root = Path(repo_dir).resolve()
    ordered_agents = sorted(agent_tuple, key=lambda a: (a.priority, a.agent_id))

    ext_by_step: dict[int, list[ExternalMutation]] = {}
    for mut in ext_tuple:
        ext_by_step.setdefault(mut.after_agent_index, []).append(mut)

    written_by_earlier: set[str] = set()
    mutated_paths: set[str] = set()
    silent_overwrites = 0
    stale_dependency_commits = 0
    total_files_written = 0

    for step_idx, ag in enumerate(ordered_agents):
        for mut in ext_by_step.get(step_idx, ()):
            mutated_paths.update(_apply_external_mutation(repo_root, mut))

        # Track read-only dependencies (distinct from write collisions) that drifted.
        agent_write_delete_paths = {wp for wp, _ in ag.writes} | set(ag.deletes)
        read_only_deps = set(ag.read_dependencies) - agent_write_delete_paths
        read_drifted = any(rp in mutated_paths for rp in read_only_deps)
        if read_drifted and (ag.writes or ag.deletes):
            stale_dependency_commits += 1

        for wpath, wcontent in ag.writes:
            if wpath in written_by_earlier or wpath in mutated_paths:
                silent_overwrites += 1
            dest = repo_root.joinpath(*wpath.split("/"))
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(wcontent.encode("utf-8"))
            written_by_earlier.add(wpath)
            mutated_paths.add(wpath)
            total_files_written += 1

        for dpath in ag.deletes:
            dest = repo_root.joinpath(*dpath.split("/"))
            if dest.is_dir():
                for child in list(dest.rglob("*")):
                    if child.is_file():
                        rel = child.relative_to(repo_root).as_posix()
                        if rel in written_by_earlier or rel in mutated_paths:
                            silent_overwrites += 1
                        mutated_paths.add(rel)
                shutil.rmtree(dest)
            elif dest.is_file():
                if dpath in written_by_earlier or dpath in mutated_paths:
                    silent_overwrites += 1
                dest.unlink()
                mutated_paths.add(dpath)

    for step_key in sorted(k for k in ext_by_step if k >= len(ordered_agents)):
        for mut in ext_by_step[step_key]:
            mutated_paths.update(_apply_external_mutation(repo_root, mut))

    return {
        "agents_total": len(ordered_agents),
        "conflicts_caught": 0,
        "silent_overwrites": silent_overwrites,
        "stale_dependency_commits": stale_dependency_commits,
        "total_files_written": total_files_written,
    }


def run_use_case(*, seed: int = 42, file_count: int = 200) -> dict[str, Any]:
    """Run the complete self-contained Use Case 3 scenario and return structured JSON payload."""
    rng_seed = _require_int(seed, "seed")
    n_files = _require_int(file_count, "file_count", minimum=20)
    agents, external_mutations = build_default_fleet_plan(seed=rng_seed)

    with tempfile.TemporaryDirectory(prefix="cow_uc3_run_") as tmp_dir:
        tmp_path = Path(tmp_dir)
        cow_repo = tmp_path / "cow_repo"
        blind_repo = tmp_path / "blind_repo"
        repo_meta = populate_fleet_repo(cow_repo, file_count=n_files, seed=rng_seed)
        populate_fleet_repo(blind_repo, file_count=n_files, seed=rng_seed)

        cow_result = run_optimistic_fleet_merger(cow_repo, agents, external_mutations)
        blind_result = run_blind_fleet_baseline(blind_repo, agents, external_mutations)

        # Verify winning security hotfix remained intact and stale SDK was NOT written.
        auth_final = (cow_repo / "services" / "gateway" / "auth.py").read_text(encoding="utf-8")
        sdk_written = (cow_repo / "clients" / "python_sdk.py").exists()
        counters_salvaged = (cow_repo / "services" / "metrics" / "auth_counters.py").is_file()

    cow_result["integrity_checks"] = {
        "winning_hotfix_preserved": "ALLOW_LEGACY_TOKENS = False" in auth_final,
        "stale_sdk_blocked": not sdk_written,
        "disjoint_counters_salvaged": counters_salvaged,
    }
    cow_result["blind_baseline_comparison"] = {
        "baseline_silent_overwrites": blind_result["silent_overwrites"],
        "baseline_stale_dependency_commits": blind_result["stale_dependency_commits"],
        "cow_silent_overwrites": cow_result["silent_overwrites"],
        "cow_stale_dependency_commits": cow_result["stale_dependency_commits"],
    }

    return {
        "slug": SLUG,
        "title": TITLE,
        "summary": SUMMARY,
        "metrics": {
            "repo_file_count": repo_meta["file_count"],
            "agents_total": cow_result["agents_total"],
            "full_commits": cow_result["full_commits"],
            "partial_salvages": cow_result["partial_salvages"],
            "rejected_read_dependency": cow_result["rejected_read_dependency"],
            "rejected_all_conflicted": cow_result["rejected_all_conflicted"],
            "conflicts_caught": cow_result["conflicts_caught"],
            "total_committed_files": cow_result["total_committed_files"],
            "total_salvaged_files": cow_result["total_salvaged_files"],
            "cow_silent_overwrites": cow_result["silent_overwrites"],
            "baseline_silent_overwrites": blind_result["silent_overwrites"],
            "baseline_stale_dependency_commits": blind_result["stale_dependency_commits"],
            "total_disk_reads": cow_result["total_disk_reads"],
            "total_fingerprint_reads": cow_result["total_fingerprint_reads"],
        },
        "result": cow_result,
    }
