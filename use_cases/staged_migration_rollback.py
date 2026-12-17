"""Use Case 2: Staged Migration with Checkpoint Audit & Snapshot Rollback.

Executes a multi-stage repository migration over a mounted workspace using
immutable O(1) ``Checkpoint`` snapshots, incremental ``changes(since=...)``
audit diffs, directory prefix whiteouts with nested recreation, structural
file-to-directory and directory-to-file replacements, rollback recovery,
``SnapshotSource`` golden-base composition, and selective path materialization.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
import json
from pathlib import Path
import random
import tempfile
from typing import Any, Literal

from lazy_cow_workspace import (
    ChangeKind,
    Checkpoint,
    MemorySource,
    SnapshotSource,
    Source,
    Workspace,
    normalize_vpath,
)

SLUG = "staged_migration_rollback"
TITLE = "Staged Migration with Checkpoint Audit & Snapshot Rollback"
SUMMARY = (
    "Orchestrates a reversible multi-stage repository migration using immutable "
    "O(1) Checkpoints, incremental changes(since=...) stage audits, directory "
    "whiteouts, file/directory structural replacements, SnapshotSource golden "
    "mounts, and selective production path commits."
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
class MigrationOp:
    """Atomic file or directory mutation inside a migration stage."""

    action: Literal["write", "remove"]
    path: str
    content: str | None = None
    missing_ok: bool = False

    def __post_init__(self) -> None:
        if self.action not in ("write", "remove"):
            raise ValueError(f"MigrationOp.action must be 'write' or 'remove', got {self.action!r}")
        if not isinstance(self.missing_ok, bool):
            raise TypeError("MigrationOp.missing_ok must be bool")
        norm = normalize_vpath(_require_non_empty_str(self.path, "MigrationOp.path"))
        if self.action == "write":
            if not isinstance(self.content, str):
                raise TypeError("MigrationOp with action='write' requires str content")
        elif self.content is not None:
            raise ValueError("MigrationOp with action='remove' must have content=None")
        object.__setattr__(self, "path", norm)


@dataclass(frozen=True, slots=True)
class MigrationStage:
    """One validated migration stage with invariant gates and optional rollback fallback."""

    stage_id: str
    description: str
    operations: tuple[MigrationOp, ...]
    required_paths: tuple[str, ...] = ()
    forbidden_prefixes: tuple[str, ...] = ()
    allowed_under_forbidden: tuple[str, ...] = ()
    max_changed_files: int | None = None
    validate_json_paths: bool = True
    fallback_operations: tuple[MigrationOp, ...] | None = None

    def __post_init__(self) -> None:
        sid = _require_non_empty_str(self.stage_id, "stage_id")
        desc = _require_non_empty_str(self.description, "description")
        ops = _materialize_sequence(self.operations, "operations")
        if not ops:
            raise ValueError(f"MigrationStage {sid!r} must have at least one operation")
        for op in ops:
            if not isinstance(op, MigrationOp):
                raise TypeError(f"operations must contain MigrationOp, got {type(op).__name__}")

        req = tuple(
            normalize_vpath(_require_non_empty_str(p, "required_paths element"))
            for p in _materialize_sequence(self.required_paths, "required_paths")
        )
        forb = tuple(
            normalize_vpath(_require_non_empty_str(p, "forbidden_prefixes element"))
            for p in _materialize_sequence(self.forbidden_prefixes, "forbidden_prefixes")
        )
        allowed = tuple(
            normalize_vpath(_require_non_empty_str(p, "allowed_under_forbidden element"))
            for p in _materialize_sequence(self.allowed_under_forbidden, "allowed_under_forbidden")
        )
        if self.max_changed_files is not None:
            _require_int(self.max_changed_files, "max_changed_files", minimum=0)
        if not isinstance(self.validate_json_paths, bool):
            raise TypeError("validate_json_paths must be bool")

        fb_ops: tuple[MigrationOp, ...] | None = None
        if self.fallback_operations is not None:
            fb_seq = _materialize_sequence(self.fallback_operations, "fallback_operations")
            if not fb_seq:
                raise ValueError(f"MigrationStage {sid!r} fallback_operations cannot be empty")
            for op in fb_seq:
                if not isinstance(op, MigrationOp):
                    raise TypeError(
                        f"fallback_operations must contain MigrationOp, got {type(op).__name__}"
                    )
            fb_ops = fb_seq

        object.__setattr__(self, "stage_id", sid)
        object.__setattr__(self, "description", desc)
        object.__setattr__(self, "operations", ops)
        object.__setattr__(self, "required_paths", req)
        object.__setattr__(self, "forbidden_prefixes", forb)
        object.__setattr__(self, "allowed_under_forbidden", allowed)
        object.__setattr__(self, "fallback_operations", fb_ops)


@dataclass(frozen=True, slots=True)
class StageAuditRecord:
    """Deterministic audit record captured after each stage attempt."""

    stage_id: str
    attempt: str
    passed: bool
    violations: tuple[str, ...]
    added: tuple[str, ...]
    modified: tuple[str, ...]
    deleted: tuple[str, ...]
    total_stage_changes: int
    rolled_back_to_checkpoint: str | None

    def to_dict(self) -> dict[str, Any]:
        return {
            "stage_id": self.stage_id,
            "attempt": self.attempt,
            "passed": self.passed,
            "violations": list(self.violations),
            "added": list(self.added),
            "modified": list(self.modified),
            "deleted": list(self.deleted),
            "total_stage_changes": self.total_stage_changes,
            "rolled_back_to_checkpoint": self.rolled_back_to_checkpoint,
        }


def build_migration_repository_files(*, file_count: int = 240, seed: int = 42) -> dict[str, str]:
    """Build a deterministic in-memory multi-service repository for migration workflows."""
    n_files = _require_int(file_count, "file_count", minimum=25)
    rng_seed = _require_int(seed, "seed")
    rng = random.Random(rng_seed)

    files: dict[str, str] = {
        "config/routes.json": json.dumps(
            {
                "version": 1,
                "routes": {
                    "billing": "/v1/billing",
                    "orders": "/v1/orders",
                },
            },
            indent=2,
            sort_keys=True,
        )
        + "\n",
        "config/legacy_flags/flag_alpha.json": '{"name": "alpha", "enabled": true}\n',
        "config/legacy_flags/flag_beta.json": '{"name": "beta", "enabled": false}\n',
        "services/core/settings.py": 'API_VERSION = "v1"\nSTRICT_MODE = False\n',
        "docs/MIGRATION.md": "# Migration Runbook\nPending v2 rollout.\n",
    }

    for idx in range(10):
        files[f"services/v1_api/endpoint_{idx:02d}.py"] = (
            f'"""Legacy v1 endpoint {idx:02d}."""\nENDPOINT_ID = {idx}\n'
        )
    files["services/v1_api/legacy_auth.py"] = '"""Legacy v1 auth shim."""\nLEGACY_AUTH = True\n'

    subsystems = ("catalog", "fulfillment", "ledger", "metrics", "search", "webhooks")
    remaining = max(0, n_files - len(files))
    for idx in range(remaining):
        sub = subsystems[idx % len(subsystems)]
        token = rng.randint(1000, 9999)
        files[f"services/{sub}/handler_{idx:03d}.py"] = (
            f'"""Active {sub} handler {idx:03d}."""\n'
            f"HANDLER_ID = {idx}\n"
            f"BUILD_TOKEN = {token}\n"
        )

    return files


def build_default_migration_stages(*, rollout_waves: int = 0) -> tuple[MigrationStage, ...]:
    """Construct a realistic 3-stage migration plan (plus optional incremental rollout waves)."""
    n_waves = _require_int(rollout_waves, "rollout_waves", minimum=0)
    stage_1 = MigrationStage(
        stage_id="stage_1_shard_routes_and_v2",
        description=(
            "Replace monolithic config/routes.json file with sharded config/routes/ "
            "directory, scaffold v2 router, and verify scratch revert simplification."
        ),
        operations=(
            # Structural file-to-directory replacement: remove flat file, write nested files.
            MigrationOp("remove", "config/routes.json"),
            MigrationOp(
                "write",
                "config/routes/billing.json",
                json.dumps({"service": "billing", "prefix": "/v2/billing"}, sort_keys=True) + "\n",
            ),
            MigrationOp(
                "write",
                "config/routes/orders.json",
                json.dumps({"service": "orders", "prefix": "/v2/orders"}, sort_keys=True) + "\n",
            ),
            MigrationOp(
                "write",
                "services/v2_api/router.py",
                '"""V2 API router."""\nAPI_VERSION = "v2"\nROUTES = ("/v2/billing", "/v2/orders")\n',
            ),
            # Scratch write-then-revert & create-then-delete: must collapse to 0 deltas!
            MigrationOp("write", "services/core/settings.py", 'API_VERSION = "tmp"\n'),
            MigrationOp("write", "services/core/settings.py", 'API_VERSION = "v1"\nSTRICT_MODE = False\n'),
            MigrationOp("write", "services/v2_api/_scratch.tmp", "ephemeral\n"),
            MigrationOp("remove", "services/v2_api/_scratch.tmp"),
        ),
        required_paths=(
            "config/routes/billing.json",
            "config/routes/orders.json",
            "services/v2_api/router.py",
        ),
        forbidden_prefixes=("config/routes.json",),
        max_changed_files=5,
    )

    stage_2 = MigrationStage(
        stage_id="stage_2_retire_v1_api",
        description=(
            "Retire services/v1_api via directory whiteout while placing a deprecation "
            "README inside the retired path; recover automatically from an incomplete primary."
        ),
        # Primary attempt misses legacy_auth.py and writes malformed JSON -> triggers rollback!
        operations=(
            MigrationOp("remove", "services/v1_api/endpoint_00.py"),
            MigrationOp("write", "config/routes/orders.json", '{"service": "orders", broken_json'),
        ),
        # Fallback rolls back cleanly to cp(stage_1) and performs atomic directory whiteout.
        fallback_operations=(
            MigrationOp("remove", "services/v1_api"),
            MigrationOp(
                "write",
                "services/v1_api/README.md",
                "# Retired v1 API\nAll legacy v1 modules were removed via directory whiteout.\n",
            ),
            MigrationOp("write", "services/core/settings.py", 'API_VERSION = "v2"\nSTRICT_MODE = True\n'),
        ),
        required_paths=("services/v1_api/README.md", "services/core/settings.py"),
        forbidden_prefixes=("services/v1_api",),
        allowed_under_forbidden=("services/v1_api/README.md",),
        max_changed_files=15,
    )

    stage_3 = MigrationStage(
        stage_id="stage_3_collapse_flags_and_stage_experimental",
        description=(
            "Remove individual legacy flag files and replace config/legacy_flags with a "
            "single consolidated file, plus stage an unpromoted experimental toggle."
        ),
        operations=(
            # Remove individual children first, then replace directory with a plain file.
            MigrationOp("remove", "config/legacy_flags/flag_alpha.json"),
            MigrationOp("remove", "config/legacy_flags/flag_beta.json"),
            MigrationOp(
                "write",
                "config/legacy_flags",
                json.dumps({"alpha": True, "beta": False, "format": "consolidated_v2"}, sort_keys=True) + "\n",
            ),
            MigrationOp(
                "write",
                "experimental/canary_toggle.json",
                json.dumps({"canary_percent": 5, "hold_from_prod": True}, sort_keys=True) + "\n",
            ),
        ),
        required_paths=("config/legacy_flags", "experimental/canary_toggle.json"),
        forbidden_prefixes=("config/legacy_flags/flag_alpha.json", "config/legacy_flags/flag_beta.json"),
        max_changed_files=5,
    )

    stages: list[MigrationStage] = [stage_1, stage_2, stage_3]
    for wave_idx in range(n_waves):
        stages.append(
            MigrationStage(
                stage_id=f"stage_{wave_idx + 4}_service_wave_{wave_idx:02d}",
                description=f"Roll out incremental v2 service wave {wave_idx:02d} config.",
                operations=(
                    MigrationOp(
                        "write",
                        f"config/waves/wave_{wave_idx:02d}.json",
                        json.dumps({"wave": wave_idx, "api_version": "v2"}, sort_keys=True) + "\n",
                    ),
                ),
                required_paths=(f"config/waves/wave_{wave_idx:02d}.json",),
                max_changed_files=3,
            )
        )
    return tuple(stages)


def _apply_stage_ops_workspace(ws: Workspace, ops: tuple[MigrationOp, ...]) -> None:
    for op in ops:
        if op.action == "write":
            assert op.content is not None
            ws.write_text(op.path, op.content)
        else:
            ws.remove(op.path, missing_ok=op.missing_ok)


def _validate_stage_workspace(
    ws: Workspace,
    stage: MigrationStage,
    prev_cp: Checkpoint,
) -> tuple[list[str], list[str], list[str], list[str]]:
    changes = ws.changes(since=prev_cp)
    added = [c.path for c in changes if c.kind is ChangeKind.ADDED]
    modified = [c.path for c in changes if c.kind is ChangeKind.MODIFIED]
    deleted = [c.path for c in changes if c.kind is ChangeKind.DELETED]

    violations: list[str] = []
    for req in stage.required_paths:
        if not ws.is_file(req):
            violations.append(f"missing required file '{req}'")

    allowed_set = set(stage.allowed_under_forbidden)
    for prefix in stage.forbidden_prefixes:
        stragglers = [p for p in ws.list_files(prefix) if p not in allowed_set]
        if stragglers:
            violations.append(
                f"forbidden prefix '{prefix}' still contains {len(stragglers)} file(s): {stragglers[0]}"
            )

    if stage.max_changed_files is not None and len(changes) > stage.max_changed_files:
        violations.append(
            f"blast radius {len(changes)} exceeded max_changed_files={stage.max_changed_files}"
        )

    if stage.validate_json_paths:
        for path in sorted(set(added) | set(modified)):
            if path.endswith(".json"):
                try:
                    json.loads(ws.read_text(path))
                except json.JSONDecodeError as exc:
                    violations.append(f"invalid JSON in '{path}': {exc.msg}")

    return violations, added, modified, deleted


def _validate_migration_inputs(
    stages: Iterable[MigrationStage],
    approved_commit_prefixes: Iterable[str] | None,
) -> tuple[tuple[MigrationStage, ...], tuple[str, ...] | None]:
    stage_tuple = _materialize_sequence(stages, "stages")
    if not stage_tuple:
        raise ValueError("stages must contain at least one MigrationStage")
    seen_ids: set[str] = set()
    for st in stage_tuple:
        if not isinstance(st, MigrationStage):
            raise TypeError(f"stages must contain MigrationStage, got {type(st).__name__}")
        if st.stage_id in seen_ids:
            raise ValueError(f"Duplicate stage_id: {st.stage_id!r}")
        seen_ids.add(st.stage_id)

    prefixes: tuple[str, ...] | None = None
    if approved_commit_prefixes is not None:
        raw_prefixes = _materialize_sequence(approved_commit_prefixes, "approved_commit_prefixes")
        if not raw_prefixes:
            raise ValueError("approved_commit_prefixes cannot be empty when provided")
        prefixes = tuple(
            normalize_vpath(_require_non_empty_str(p, "approved_commit_prefixes element"))
            for p in raw_prefixes
        )

    return stage_tuple, prefixes


def run_staged_migration_rollback(
    source: Source,
    stages: Iterable[MigrationStage],
    *,
    approved_commit_prefixes: Iterable[str] | None = None,
    commit_target_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Execute a staged migration with Checkpoint audit, SnapshotSource verification, and selective commit."""
    if not isinstance(source, Source):
        raise TypeError(f"source must be a Source instance, got {type(source).__name__}")
    stage_tuple, commit_prefixes = _validate_migration_inputs(stages, approved_commit_prefixes)

    ws = Workspace(source)
    initial_cp = ws.checkpoint(label="initial")
    checkpoints: list[tuple[str, Checkpoint]] = [("initial", initial_cp)]
    last_good_label = "initial"
    last_good_cp = initial_cp

    audit_records: list[StageAuditRecord] = []
    rollbacks_triggered = 0
    snapshot_verification: dict[str, Any] = {
        "golden_checkpoint_label": None,
        "snapshot_mount_reads": 0,
        "snapshot_matches_checkpoint": False,
        "snapshot_isolated_from_later_stages": False,
        "verified_diverged_paths": [],
    }
    golden_snap_src: SnapshotSource | None = None
    golden_canary_ws: Workspace | None = None
    golden_cp: Checkpoint | None = None
    golden_required_paths: tuple[str, ...] = ()

    aborted = False
    for idx, stage in enumerate(stage_tuple):
        apply_err: str | None = None
        try:
            _apply_stage_ops_workspace(ws, stage.operations)
        except (FileNotFoundError, IsADirectoryError, NotADirectoryError) as exc:
            apply_err = f"apply error: {type(exc).__name__}: {exc}"

        violations, added, modified, deleted = _validate_stage_workspace(ws, stage, last_good_cp)
        if apply_err is not None:
            violations = [apply_err, *violations]

        if not violations:
            audit_records.append(
                StageAuditRecord(
                    stage_id=stage.stage_id,
                    attempt="primary",
                    passed=True,
                    violations=(),
                    added=tuple(added),
                    modified=tuple(modified),
                    deleted=tuple(deleted),
                    total_stage_changes=len(added) + len(modified) + len(deleted),
                    rolled_back_to_checkpoint=None,
                )
            )
            cp_ok = ws.checkpoint(label=stage.stage_id)
            checkpoints.append((stage.stage_id, cp_ok))
            last_good_label = stage.stage_id
            last_good_cp = cp_ok
        else:
            audit_records.append(
                StageAuditRecord(
                    stage_id=stage.stage_id,
                    attempt="primary",
                    passed=False,
                    violations=tuple(violations),
                    added=tuple(added),
                    modified=tuple(modified),
                    deleted=tuple(deleted),
                    total_stage_changes=len(added) + len(modified) + len(deleted),
                    rolled_back_to_checkpoint=last_good_label,
                )
            )
            # Roll back in O(1) from the immutable last-known-good checkpoint.
            rollbacks_triggered += 1
            ws = last_good_cp.fork()

            if stage.fallback_operations is None:
                aborted = True
                break

            fb_apply_err: str | None = None
            try:
                _apply_stage_ops_workspace(ws, stage.fallback_operations)
            except (FileNotFoundError, IsADirectoryError, NotADirectoryError) as exc:
                fb_apply_err = f"fallback apply error: {type(exc).__name__}: {exc}"

            fb_viol, fb_add, fb_mod, fb_del = _validate_stage_workspace(ws, stage, last_good_cp)
            if fb_apply_err is not None:
                fb_viol = [fb_apply_err, *fb_viol]
            passed_fb = len(fb_viol) == 0
            audit_records.append(
                StageAuditRecord(
                    stage_id=stage.stage_id,
                    attempt="rollback_recovery",
                    passed=passed_fb,
                    violations=tuple(fb_viol),
                    added=tuple(fb_add),
                    modified=tuple(fb_mod),
                    deleted=tuple(fb_del),
                    total_stage_changes=len(fb_add) + len(fb_mod) + len(fb_del),
                    rolled_back_to_checkpoint=last_good_label,
                )
            )
            if not passed_fb:
                ws = last_good_cp.fork()
                aborted = True
                break

            rec_label = f"{stage.stage_id}_recovered"
            cp_rec = ws.checkpoint(label=rec_label)
            checkpoints.append((rec_label, cp_rec))
            last_good_label = rec_label
            last_good_cp = cp_rec

        # After first passing stage, compose a zero-copy SnapshotSource over its golden Checkpoint.
        if idx == 0 and golden_snap_src is None:
            golden_cp = last_good_cp
            golden_snap_src = SnapshotSource(golden_cp)
            snapshot_mount_reads = golden_snap_src.read_count
            golden_canary_ws = Workspace(golden_snap_src)
            golden_required_paths = stage.required_paths
            snapshot_verification["golden_checkpoint_label"] = last_good_label
            snapshot_verification["snapshot_mount_reads"] = snapshot_mount_reads

    # Confirm bidirectional SnapshotSource isolation after all subsequent stages mutated ws.
    if golden_canary_ws is not None and golden_cp is not None:
        post_golden_changes = ws.changes(since=golden_cp)
        diverged_paths = [c.path for c in post_golden_changes]
        check_paths = sorted(set(golden_required_paths) | set(diverged_paths))

        forward_matches = True
        forward_isolated = True
        for cpath in check_paths:
            cp_has_file = golden_cp.is_file(cpath)
            canary_has_file = golden_canary_ws.is_file(cpath)
            if cp_has_file != canary_has_file:
                forward_matches = False
                forward_isolated = False
                continue
            if cp_has_file:
                cp_bytes = golden_cp.read_bytes(cpath)
                canary_bytes = golden_canary_ws.read_bytes(cpath)
                if canary_bytes != cp_bytes:
                    forward_matches = False
                    forward_isolated = False

        # Verify forward divergence on every path later mutated or deleted in ws.
        for ch in post_golden_changes:
            if ch.kind is ChangeKind.MODIFIED:
                if golden_canary_ws.read_bytes(ch.path) == ws.read_bytes(ch.path):
                    forward_isolated = False
            elif ch.kind is ChangeKind.DELETED:
                if not golden_canary_ws.is_file(ch.path) or ws.is_file(ch.path):
                    forward_isolated = False
            elif ch.kind is ChangeKind.ADDED:
                if golden_canary_ws.is_file(ch.path):
                    forward_isolated = False

        # Verify reverse isolation: mutating a fork of the canary never leaks into ws or golden_cp.
        probe_idx = 0
        while True:
            probe_dir = f"__cow_canary_probe_{probe_idx}__"
            probe_path = f"{probe_dir}/probe.txt"
            if (
                not ws.exists(probe_dir)
                and not golden_cp.exists(probe_dir)
                and not golden_canary_ws.exists(probe_dir)
            ):
                break
            probe_idx += 1
        canary_fork = golden_canary_ws.fork()
        canary_fork.write_text(probe_path, "isolated")
        reverse_isolated = (
            not ws.exists(probe_path)
            and not golden_cp.exists(probe_path)
        )

        snapshot_verification["snapshot_matches_checkpoint"] = forward_matches
        snapshot_verification["snapshot_isolated_from_later_stages"] = (
            forward_isolated and reverse_isolated
        )
        snapshot_verification["verified_diverged_paths"] = diverged_paths

    cumulative_changes = ws.changes()
    cumulative_added = [c.path for c in cumulative_changes if c.kind is ChangeKind.ADDED]
    cumulative_modified = [c.path for c in cumulative_changes if c.kind is ChangeKind.MODIFIED]
    cumulative_deleted = [c.path for c in cumulative_changes if c.kind is ChangeKind.DELETED]

    selective_commit_summary: dict[str, Any] = {
        "applied": False,
        "approved_prefixes": list(commit_prefixes) if commit_prefixes is not None else None,
        "added": [],
        "modified": [],
        "deleted": [],
        "total_committed": 0,
        "deferred_paths": [],
    }

    if not aborted and commit_target_dir is not None:
        commit_res = ws.commit_to(commit_target_dir, paths=commit_prefixes)
        committed_set = set(commit_res.added) | set(commit_res.modified) | set(commit_res.deleted)
        deferred = sorted(c.path for c in cumulative_changes if c.path not in committed_set)
        selective_commit_summary = {
            "applied": True,
            "approved_prefixes": list(commit_prefixes) if commit_prefixes is not None else None,
            "added": list(commit_res.added),
            "modified": list(commit_res.modified),
            "deleted": list(commit_res.deleted),
            "total_committed": commit_res.total_changes,
            "deferred_paths": deferred,
        }

    return {
        "completed": not aborted,
        "stages_requested": len(stage_tuple),
        "checkpoints_captured": len(checkpoints),
        "rollbacks_triggered": rollbacks_triggered,
        "final_checkpoint_label": last_good_label,
        "cumulative_changes": {
            "added": cumulative_added,
            "modified": cumulative_modified,
            "deleted": cumulative_deleted,
            "total": len(cumulative_changes),
        },
        "snapshot_verification": snapshot_verification,
        "selective_commit": selective_commit_summary,
        "stage_audits": [rec.to_dict() for rec in audit_records],
    }


def _dict_diff(prev: Mapping[str, bytes], curr: Mapping[str, bytes]) -> tuple[list[str], list[str], list[str]]:
    """Idiomatic full-tree O(N) dictionary diff baseline without transient set allocations."""
    added = sorted(p for p in curr if p not in prev)
    deleted = sorted(p for p in prev if p not in curr)
    modified = sorted(p for p, val in curr.items() if p in prev and prev[p] != val)
    return added, modified, deleted


def _apply_stage_ops_dict(state: dict[str, bytes], ops: tuple[MigrationOp, ...]) -> None:
    for op in ops:
        if op.action == "write":
            assert op.content is not None
            prefix = op.path + "/"
            if any(k.startswith(prefix) for k in state):
                raise IsADirectoryError(op.path)
            parts = op.path.split("/")
            for idx in range(1, len(parts)):
                anc = "/".join(parts[:idx])
                if anc in state:
                    raise NotADirectoryError(anc)
            state[op.path] = op.content.encode("utf-8")
        else:
            prefix = op.path + "/"
            matches = [k for k in state if k == op.path or k.startswith(prefix)]
            if not matches and not op.missing_ok:
                raise FileNotFoundError(op.path)
            for k in matches:
                del state[k]


def run_full_copy_migration_baseline(
    initial_files: Mapping[str, str | bytes],
    stages: Iterable[MigrationStage],
    *,
    pre_normalized: bool = False,
) -> dict[str, Any]:
    """Fair full-tree dict-snapshot baseline performing O(N) snapshots and O(N) stage diffs."""
    if not isinstance(initial_files, Mapping):
        raise TypeError("initial_files must be a mapping")
    if not isinstance(pre_normalized, bool):
        raise TypeError("pre_normalized must be bool")
    stage_tuple, _ = _validate_migration_inputs(stages, None)

    if pre_normalized:
        base_state: Mapping[str, bytes] = initial_files  # type: ignore[assignment]
    else:
        normalized_base: dict[str, bytes] = {}
        for k, v in initial_files.items():
            if isinstance(v, str):
                raw = v.encode("utf-8")
            elif isinstance(v, bytes):
                raw = v
            else:
                raise TypeError(
                    f"initial_files value for {k!r} must be str or bytes, got {type(v).__name__}"
                )
            normalized_base[normalize_vpath(k)] = raw
        base_state = normalized_base

    state: dict[str, bytes] = dict(base_state)
    snapshots: list[tuple[str, Mapping[str, bytes]]] = [("initial", base_state)]
    last_good_label = "initial"
    last_good_snap: Mapping[str, bytes] = base_state
    rollbacks = 0
    stage_totals: list[int] = []
    aborted = False

    def _check_dict(curr: dict[str, bytes], st: MigrationStage, prev: Mapping[str, bytes]) -> tuple[list[str], int]:
        added, modified, deleted = _dict_diff(prev, curr)
        total = len(added) + len(modified) + len(deleted)
        violations: list[str] = []
        for req in st.required_paths:
            if req not in curr:
                violations.append(f"missing '{req}'")
        allowed_set = set(st.allowed_under_forbidden)
        for pref in st.forbidden_prefixes:
            pref_slash = pref + "/"
            bad = [
                k for k in curr if (k == pref or k.startswith(pref_slash)) and k not in allowed_set
            ]
            if bad:
                violations.append(f"forbidden '{pref}'")
        if st.max_changed_files is not None and total > st.max_changed_files:
            violations.append("blast radius exceeded")
        if st.validate_json_paths:
            for p in sorted(set(added) | set(modified)):
                if p.endswith(".json"):
                    try:
                        json.loads(curr[p].decode("utf-8"))
                    except json.JSONDecodeError:
                        violations.append(f"invalid JSON '{p}'")
        return violations, total

    for stage in stage_tuple:
        apply_err: str | None = None
        try:
            _apply_stage_ops_dict(state, stage.operations)
        except (FileNotFoundError, IsADirectoryError, NotADirectoryError) as exc:
            apply_err = f"apply error: {type(exc).__name__}: {exc}"
        violations, total = _check_dict(state, stage, last_good_snap)
        if apply_err is not None:
            violations = [apply_err, *violations]
        stage_totals.append(total)
        if not violations:
            snap_ok = dict(state)
            snapshots.append((stage.stage_id, snap_ok))
            last_good_label = stage.stage_id
            last_good_snap = snap_ok
        else:
            rollbacks += 1
            state = dict(last_good_snap)
            if stage.fallback_operations is None:
                aborted = True
                break
            fb_err: str | None = None
            try:
                _apply_stage_ops_dict(state, stage.fallback_operations)
            except (FileNotFoundError, IsADirectoryError, NotADirectoryError) as exc:
                fb_err = f"fallback apply error: {type(exc).__name__}: {exc}"
            fb_viol, fb_total = _check_dict(state, stage, last_good_snap)
            if fb_err is not None:
                fb_viol = [fb_err, *fb_viol]
            stage_totals.append(fb_total)
            if fb_viol:
                state = dict(last_good_snap)
                aborted = True
                break
            rec_label = f"{stage.stage_id}_recovered"
            snap_rec = dict(state)
            snapshots.append((rec_label, snap_rec))
            last_good_label = rec_label
            last_good_snap = snap_rec

    cum_add, cum_mod, cum_del = _dict_diff(base_state, state)
    return {
        "completed": not aborted,
        "checkpoints_captured": len(snapshots),
        "rollbacks_triggered": rollbacks,
        "final_checkpoint_label": last_good_label,
        "cumulative_total_changes": len(cum_add) + len(cum_mod) + len(cum_del),
        "stage_change_counts": stage_totals,
    }


def run_use_case(*, seed: int = 42, file_count: int = 240) -> dict[str, Any]:
    """Run the complete self-contained Use Case 2 scenario and return structured JSON payload."""
    rng_seed = _require_int(seed, "seed")
    n_files = _require_int(file_count, "file_count", minimum=25)
    files = build_migration_repository_files(file_count=n_files, seed=rng_seed)
    stages = build_default_migration_stages()
    source = MemorySource(files)

    with tempfile.TemporaryDirectory(prefix="cow_uc2_run_") as tmp_dir:
        target_dir = Path(tmp_dir) / "prod_mirror"
        # Seed initial files on target_dir so selective commit materializes realistic deltas.
        for rel, content in sorted(files.items()):
            if rel.startswith(("config/", "services/v1_api/", "services/core/")):
                dest = target_dir.joinpath(*rel.split("/"))
                dest.parent.mkdir(parents=True, exist_ok=True)
                dest.write_text(content, encoding="utf-8", newline="\n")

        result = run_staged_migration_rollback(
            source,
            stages,
            approved_commit_prefixes=("config", "services"),
            commit_target_dir=target_dir,
        )

    return {
        "slug": SLUG,
        "title": TITLE,
        "summary": SUMMARY,
        "metrics": {
            "repo_file_count": len(files),
            "stages_requested": result["stages_requested"],
            "completed": result["completed"],
            "checkpoints_captured": result["checkpoints_captured"],
            "rollbacks_triggered": result["rollbacks_triggered"],
            "cumulative_changes": result["cumulative_changes"]["total"],
            "selective_committed_changes": result["selective_commit"]["total_committed"],
            "deferred_experimental_paths": len(result["selective_commit"]["deferred_paths"]),
            "snapshot_mount_reads": result["snapshot_verification"]["snapshot_mount_reads"],
            "snapshot_isolated": result["snapshot_verification"]["snapshot_isolated_from_later_stages"],
        },
        "result": result,
    }
