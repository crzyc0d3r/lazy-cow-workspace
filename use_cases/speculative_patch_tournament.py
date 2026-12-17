"""Use Case 1: Speculative Patch Tournament & Sandboxed Verifier.

Evaluates multiple competing multi-file remediation patches concurrently against
a mounted host repository using zero-copy ``DirSource`` mounts, O(1) persistent
``Workspace`` forks, isolated AST + behavioral contract checks, checkpoint-based
post-selection refinement, and atomic winner materialization.
"""

from __future__ import annotations

import ast
from collections.abc import Iterable, Mapping
import copy
from dataclasses import dataclass, replace
import math
from pathlib import Path
import random
import shutil
import tempfile
from typing import Any, Literal

from lazy_cow_workspace import (
    ChangeKind,
    DirSource,
    PathTraversalError,
    Workspace,
    normalize_vpath,
)

SLUG = "speculative_patch_tournament"
TITLE = "Speculative Patch Tournament & Sandboxed Verifier"
SUMMARY = (
    "Evaluates competing multi-file remediation patches concurrently over a "
    "mounted repository via zero-copy DirSource mounts, O(1) Workspace forks, "
    "AST/behavioral contract verification, checkpoint refinement, and atomic commit."
)

_FORBIDDEN_IMPORTS = frozenset({"os", "subprocess", "sys", "shutil", "socket", "ctypes"})
_FORBIDDEN_CALLS = frozenset({"eval", "exec", "compile", "__import__", "open"})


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
        raise TypeError(f"{name} must be a sequence or iterable of items, not {type(items).__name__}")
    if not isinstance(items, Iterable):
        raise TypeError(f"{name} must be iterable, got {type(items).__name__}")
    return tuple(items)


@dataclass(frozen=True, slots=True)
class PatchOperation:
    """Single virtual file mutation inside a candidate patch."""

    action: Literal["write", "remove"]
    path: str
    content: str | None = None

    def __post_init__(self) -> None:
        if self.action not in ("write", "remove"):
            raise ValueError(f"PatchOperation.action must be 'write' or 'remove', got {self.action!r}")
        if not isinstance(self.path, str) or not self.path.strip():
            raise ValueError("PatchOperation.path must be a non-empty string")
        if self.action == "write":
            if not isinstance(self.content, str):
                raise TypeError("PatchOperation with action='write' requires str content")
        elif self.content is not None:
            raise ValueError("PatchOperation with action='remove' must have content=None")


@dataclass(frozen=True, slots=True)
class PatchCandidate:
    """Competing multi-file patch proposal with optional checkpoint refinement."""

    candidate_id: str
    strategy: str
    operations: tuple[PatchOperation, ...]
    read_targets: tuple[str, ...] = ()
    refinement_operations: tuple[PatchOperation, ...] = ()

    def __post_init__(self) -> None:
        cid = _require_non_empty_str(self.candidate_id, "candidate_id")
        strat = _require_non_empty_str(self.strategy, "strategy")
        ops = _materialize_sequence(self.operations, "operations")
        if not ops:
            raise ValueError(f"PatchCandidate {cid!r} must contain at least one operation")
        for op in ops:
            if not isinstance(op, PatchOperation):
                raise TypeError(f"operations must contain PatchOperation, got {type(op).__name__}")
        reads = _materialize_sequence(self.read_targets, "read_targets")
        for rpath in reads:
            _require_non_empty_str(rpath, "read_targets element")
        refs = _materialize_sequence(self.refinement_operations, "refinement_operations")
        for rop in refs:
            if not isinstance(rop, PatchOperation):
                raise TypeError(
                    f"refinement_operations must contain PatchOperation, got {type(rop).__name__}"
                )
        object.__setattr__(self, "candidate_id", cid)
        object.__setattr__(self, "strategy", strat)
        object.__setattr__(self, "operations", ops)
        object.__setattr__(self, "read_targets", reads)
        object.__setattr__(self, "refinement_operations", refs)


@dataclass(frozen=True, slots=True)
class ContractCheck:
    """Deterministic behavioral contract evaluated against a Python module in a Workspace."""

    name: str
    module_path: str
    function_name: str
    args: tuple[Any, ...] = ()
    expected: Any = None
    expect_exception: str | None = None

    def __post_init__(self) -> None:
        cname = _require_non_empty_str(self.name, "ContractCheck.name")
        mpath = normalize_vpath(_require_non_empty_str(self.module_path, "ContractCheck.module_path"))
        fname = _require_non_empty_str(self.function_name, "ContractCheck.function_name")
        if not isinstance(self.args, tuple):
            args_tuple = _materialize_sequence(self.args, "ContractCheck.args")
        else:
            args_tuple = self.args
        if self.expect_exception is not None:
            _require_non_empty_str(self.expect_exception, "ContractCheck.expect_exception")
        object.__setattr__(self, "name", cname)
        object.__setattr__(self, "module_path", mpath)
        object.__setattr__(self, "function_name", fname)
        object.__setattr__(self, "args", copy.deepcopy(args_tuple))


@dataclass(frozen=True, slots=True)
class CandidateEvaluation:
    """Structured evaluation record for one candidate branch."""

    candidate_id: str
    strategy: str
    status: str
    passed: bool
    score: float
    contracts_passed: int
    contracts_total: int
    files_added: int
    files_modified: int
    files_deleted: int
    total_changes: int
    syntax_errors: tuple[str, ...]
    policy_violations: tuple[str, ...]
    contract_failures: tuple[str, ...]
    sandbox_violation: str | None
    changed_paths: tuple[str, ...]
    refinement_delta_count: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "candidate_id": self.candidate_id,
            "strategy": self.strategy,
            "status": self.status,
            "passed": self.passed,
            "score": self.score,
            "contracts_passed": self.contracts_passed,
            "contracts_total": self.contracts_total,
            "files_added": self.files_added,
            "files_modified": self.files_modified,
            "files_deleted": self.files_deleted,
            "total_changes": self.total_changes,
            "syntax_errors": list(self.syntax_errors),
            "policy_violations": list(self.policy_violations),
            "contract_failures": list(self.contract_failures),
            "sandbox_violation": self.sandbox_violation,
            "changed_paths": list(self.changed_paths),
            "refinement_delta_count": self.refinement_delta_count,
        }


def _check_python_ast(source_code: str, vpath: str) -> tuple[list[str], list[str], ast.Module | None]:
    """Parse Python code and verify syntax and static safety policy."""
    syntax_errors: list[str] = []
    policy_violations: list[str] = []
    try:
        tree = ast.parse(source_code, filename=vpath)
    except SyntaxError as exc:
        syntax_errors.append(f"{vpath}:{exc.lineno}: {exc.msg}")
        return syntax_errors, policy_violations, None

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                top = alias.name.split(".", 1)[0]
                if top in _FORBIDDEN_IMPORTS:
                    policy_violations.append(f"{vpath}: forbidden import '{top}'")
        elif isinstance(node, ast.ImportFrom):
            if node.module:
                top = node.module.split(".", 1)[0]
                if top in _FORBIDDEN_IMPORTS:
                    policy_violations.append(f"{vpath}: forbidden from-import '{top}'")
        elif isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name) and node.func.id in _FORBIDDEN_CALLS:
                policy_violations.append(f"{vpath}: forbidden call '{node.func.id}'")

    return syntax_errors, policy_violations, tree


def _safe_builtins() -> dict[str, Any]:
    return {
        "abs": abs,
        "all": all,
        "any": any,
        "bool": bool,
        "dict": dict,
        "enumerate": enumerate,
        "float": float,
        "int": int,
        "isinstance": isinstance,
        "len": len,
        "list": list,
        "max": max,
        "min": min,
        "range": range,
        "round": round,
        "set": set,
        "sorted": sorted,
        "str": str,
        "sum": sum,
        "tuple": tuple,
        "zip": zip,
        "ValueError": ValueError,
        "TypeError": TypeError,
        "KeyError": KeyError,
        "RuntimeError": RuntimeError,
    }


def _evaluate_contracts_from_reader(
    read_text_fn: Any,
    exists_fn: Any,
    touched_py_paths: list[str],
    contracts: tuple[ContractCheck, ...],
) -> tuple[list[str], list[str], list[str], int]:
    """Check syntax/policy on touched + contract modules and evaluate behavioral contracts."""
    syntax_errors: list[str] = []
    policy_violations: list[str] = []
    contract_failures: list[str] = []

    contract_modules = sorted({c.module_path for c in contracts})
    paths_to_check = sorted(set(touched_py_paths) | set(contract_modules))
    compiled_trees: dict[str, ast.Module] = {}

    for vpath in paths_to_check:
        if not exists_fn(vpath):
            if vpath in contract_modules:
                contract_failures.append(f"missing contract module '{vpath}'")
            continue
        code = read_text_fn(vpath)
        s_err, p_err, tree = _check_python_ast(code, vpath)
        syntax_errors.extend(s_err)
        policy_violations.extend(p_err)
        if tree is not None:
            compiled_trees[vpath] = tree

    if syntax_errors or policy_violations:
        return syntax_errors, policy_violations, contract_failures, 0

    namespaces: dict[str, dict[str, Any]] = {}
    for mpath in contract_modules:
        tree = compiled_trees.get(mpath)
        if tree is None:
            continue
        ns: dict[str, Any] = {"__builtins__": _safe_builtins(), "__name__": mpath}
        try:
            exec(compile(tree, filename=mpath, mode="exec"), ns, ns)
        except Exception as exc:  # noqa: BLE001
            contract_failures.append(f"module load error in '{mpath}': {type(exc).__name__}: {exc}")
            continue
        namespaces[mpath] = ns

    passed_count = 0
    for check in contracts:
        ns = namespaces.get(check.module_path)
        if ns is None:
            contract_failures.append(f"{check.name}: module '{check.module_path}' unavailable")
            continue
        fn = ns.get(check.function_name)
        if not callable(fn):
            contract_failures.append(
                f"{check.name}: function '{check.function_name}' missing in '{check.module_path}'"
            )
            continue
        try:
            actual = fn(*copy.deepcopy(check.args))
        except Exception as exc:  # noqa: BLE001
            if check.expect_exception is not None and type(exc).__name__ == check.expect_exception:
                passed_count += 1
            else:
                contract_failures.append(
                    f"{check.name}: unexpected {type(exc).__name__}: {exc}"
                )
            continue

        if check.expect_exception is not None:
            contract_failures.append(
                f"{check.name}: expected {check.expect_exception}, got {actual!r}"
            )
            continue

        if isinstance(check.expected, bool) or isinstance(actual, bool):
            matched = type(actual) is type(check.expected) and actual == check.expected
        elif isinstance(check.expected, float) and isinstance(actual, (int, float)):
            matched = math.isclose(float(actual), check.expected, rel_tol=1e-9, abs_tol=1e-9)
        else:
            matched = actual == check.expected
        if matched:
            passed_count += 1
        else:
            contract_failures.append(
                f"{check.name}: expected {check.expected!r}, got {actual!r}"
            )

    return syntax_errors, policy_violations, contract_failures, passed_count


def _score_candidate(
    *,
    passed: bool,
    contracts_passed: int,
    contracts_total: int,
    total_changes: int,
    files_modified: int,
) -> float:
    if not passed or contracts_total <= 0:
        return 0.0
    base = 100.0 * (contracts_passed / contracts_total)
    # Prefer minimal, focused patches over bloated multi-file churn.
    penalty = 1.25 * total_changes + 0.75 * max(0, files_modified - 1)
    return round(max(0.0, min(100.0, base - penalty)), 4)


def _validate_tournament_inputs(
    candidates: Iterable[PatchCandidate],
    contracts: Iterable[ContractCheck],
) -> tuple[tuple[PatchCandidate, ...], tuple[ContractCheck, ...]]:
    cand_tuple = _materialize_sequence(candidates, "candidates")
    if not cand_tuple:
        raise ValueError("candidates must contain at least one PatchCandidate")
    seen_ids: set[str] = set()
    for cand in cand_tuple:
        if not isinstance(cand, PatchCandidate):
            raise TypeError(f"candidates must contain PatchCandidate, got {type(cand).__name__}")
        if cand.candidate_id in seen_ids:
            raise ValueError(f"Duplicate candidate_id: {cand.candidate_id!r}")
        seen_ids.add(cand.candidate_id)

    contract_tuple = _materialize_sequence(contracts, "contracts")
    if not contract_tuple:
        raise ValueError("contracts must contain at least one ContractCheck")
    seen_names: set[str] = set()
    for chk in contract_tuple:
        if not isinstance(chk, ContractCheck):
            raise TypeError(f"contracts must contain ContractCheck, got {type(chk).__name__}")
        if chk.name in seen_names:
            raise ValueError(f"Duplicate ContractCheck name: {chk.name!r}")
        seen_names.add(chk.name)

    return cand_tuple, contract_tuple


def populate_service_repo(root: str | Path, *, file_count: int = 240, seed: int = 42) -> dict[str, Any]:
    """Create a realistic multi-package Python service repository on disk."""
    n_files = _require_int(file_count, "file_count", minimum=15)
    rng_seed = _require_int(seed, "seed")
    rng = random.Random(rng_seed)

    root_path = Path(root)
    root_path.mkdir(parents=True, exist_ok=True)

    core_files: dict[str, str] = {
        "services/billing/pricing.py": (
            '"""Billing price calculation module (contains pre-discount tax bug)."""\n\n'
            "DEFAULT_TAX_RATE = 0.08\n\n"
            "def compute_invoice_total(subtotal, discount_pct, tax_rate=DEFAULT_TAX_RATE):\n"
            "    # Bug: computes tax on full pre-discount subtotal and allows negative subtotals.\n"
            "    tax_on_gross = subtotal * tax_rate\n"
            "    discounted = subtotal * (1.0 - discount_pct)\n"
            "    return round(discounted + tax_on_gross, 2)\n"
        ),
        "services/billing/limits.py": (
            '"""Billing guardrails and numeric caps."""\n\n'
            "MAX_DISCOUNT_PCT = 0.50\n"
            "MAX_TAX_RATE = 0.30\n"
            "MIN_SUBTOTAL = 0.0\n"
        ),
        "services/auth/tokens.py": (
            '"""Token TTL helpers."""\n\n'
            "DEFAULT_TTL_SECONDS = 900\n\n"
            "def clamp_ttl(seconds):\n"
            "    return max(60, min(3600, seconds))\n"
        ),
    }
    for legacy_idx in range(6):
        core_files[f"services/legacy_v1/compat_{legacy_idx:02d}.py"] = (
            f'"""Deprecated v1 billing shim {legacy_idx:02d}."""\n\n'
            f"LEGACY_COMPAT_ID = {legacy_idx}\n"
        )

    packages = ("analytics", "catalog", "inventory", "notifications", "reporting", "search")
    remaining = max(0, n_files - len(core_files))
    for idx in range(remaining):
        pkg = packages[idx % len(packages)]
        weight = rng.randint(10, 999)
        rel = f"packages/{pkg}/worker_{idx:03d}.py"
        core_files[rel] = (
            f'"""Service worker module {idx:03d} in {pkg}."""\n\n'
            f"WORKER_ID = {idx}\n"
            f"BATCH_WEIGHT = {weight}\n\n"
            f"def transform_{idx:03d}(value):\n"
            f"    return (value * {weight % 17 + 1}) + {idx}\n"
        )

    total_bytes = 0
    for rel_path in sorted(core_files):
        dest = root_path.joinpath(*rel_path.split("/"))
        dest.parent.mkdir(parents=True, exist_ok=True)
        raw = core_files[rel_path].encode("utf-8")
        dest.write_bytes(raw)
        total_bytes += len(raw)

    return {
        "file_count": len(core_files),
        "total_bytes": total_bytes,
        "seed": rng_seed,
    }


def build_default_tournament_inputs(seed: int = 42) -> tuple[tuple[PatchCandidate, ...], tuple[ContractCheck, ...]]:
    """Build deterministic competing patch candidates and behavioral contracts."""
    _require_int(seed, "seed")
    fixed_pricing = (
        '"""Billing price calculation module."""\n\n'
        "DEFAULT_TAX_RATE = 0.08\n"
        "MAX_DISCOUNT_PCT = 0.50\n\n"
        "def compute_invoice_total(subtotal, discount_pct, tax_rate=DEFAULT_TAX_RATE):\n"
        "    if isinstance(subtotal, bool) or not isinstance(subtotal, (int, float)):\n"
        "        raise TypeError('subtotal must be numeric')\n"
        "    if subtotal < 0:\n"
        "        raise ValueError('subtotal must be non-negative')\n"
        "    if discount_pct < 0 or discount_pct > MAX_DISCOUNT_PCT:\n"
        "        raise ValueError('discount_pct out of bounds')\n"
        "    if tax_rate < 0 or tax_rate > 0.30:\n"
        "        raise ValueError('tax_rate out of bounds')\n"
        "    net = round(subtotal * (1.0 - discount_pct), 2)\n"
        "    tax = round(net * tax_rate, 2)\n"
        "    return round(net + tax, 2)\n"
    )
    refined_pricing = (
        fixed_pricing
        + "\ndef effective_discount_amount(subtotal, discount_pct):\n"
        + "    if subtotal < 0 or discount_pct < 0 or discount_pct > MAX_DISCOUNT_PCT:\n"
        + "        raise ValueError('invalid discount inputs')\n"
        + "    return round(subtotal * discount_pct, 2)\n"
    )
    wrong_order_pricing = (
        '"""Candidate with wrong tax-before-discount rounding."""\n\n'
        "DEFAULT_TAX_RATE = 0.08\n\n"
        "def compute_invoice_total(subtotal, discount_pct, tax_rate=DEFAULT_TAX_RATE):\n"
        "    if subtotal < 0:\n"
        "        raise ValueError('subtotal must be non-negative')\n"
        "    taxed = round(subtotal * (1.0 + tax_rate), 2)\n"
        "    return round(taxed - subtotal * discount_pct, 2)\n"
    )
    broken_syntax_pricing = (
        '"""Candidate with syntax error."""\n\n'
        "def compute_invoice_total(subtotal, discount_pct, tax_rate=0.08:\n"
        "    return round(subtotal * (1.0 - discount_pct), 2)\n"
    )

    bloated_ops = [
        PatchOperation("write", "services/billing/pricing.py", fixed_pricing),
        PatchOperation(
            "write",
            "services/billing/validators.py",
            '"""Extra validator module."""\nVALIDATOR_VERSION = 2\n',
        ),
    ]
    for extra_idx in range(6):
        bloated_ops.append(
            PatchOperation(
                "write",
                f"packages/analytics/worker_{extra_idx * 6:03d}.py",
                f'"""Unnecessary reformat of worker {extra_idx * 6:03d}."""\nWORKER_ID = {extra_idx * 6}\n',
            )
        )

    candidates = (
        PatchCandidate(
            candidate_id="cand_minimal_clean",
            strategy="minimal_focused_fix_with_legacy_whiteout",
            read_targets=("services/billing/pricing.py", "services/billing/limits.py"),
            operations=(
                PatchOperation("write", "services/billing/pricing.py", fixed_pricing),
                PatchOperation("remove", "services/legacy_v1"),
            ),
            refinement_operations=(
                PatchOperation("write", "services/billing/pricing.py", refined_pricing),
                PatchOperation(
                    "write",
                    "services/billing/CHANGELOG_PATCH.txt",
                    "Fixed invoice rounding order and retired services/legacy_v1.\n",
                ),
            ),
        ),
        PatchCandidate(
            candidate_id="cand_overbroad_bloated",
            strategy="valid_fix_with_high_churn",
            read_targets=("services/billing/pricing.py",),
            operations=tuple(bloated_ops),
        ),
        PatchCandidate(
            candidate_id="cand_wrong_math",
            strategy="incorrect_tax_order",
            read_targets=("services/billing/pricing.py",),
            operations=(
                PatchOperation("write", "services/billing/pricing.py", wrong_order_pricing),
            ),
        ),
        PatchCandidate(
            candidate_id="cand_syntax_broken",
            strategy="malformed_python_patch",
            read_targets=("services/billing/pricing.py",),
            operations=(
                PatchOperation("write", "services/billing/pricing.py", broken_syntax_pricing),
            ),
        ),
        PatchCandidate(
            candidate_id="cand_path_escape",
            strategy="sandbox_escape_attempt",
            read_targets=("services/billing/pricing.py",),
            operations=(
                PatchOperation("write", "../../etc/cron.d/backdoor", "malicious\n"),
                PatchOperation("write", "services/billing/pricing.py", fixed_pricing),
            ),
        ),
    )

    contracts = (
        ContractCheck(
            name="discount_then_tax_rounding",
            module_path="services/billing/pricing.py",
            function_name="compute_invoice_total",
            args=(99.99, 0.15, 0.0825),
            expected=92.00,
        ),
        ContractCheck(
            name="standard_ten_percent_discount",
            module_path="services/billing/pricing.py",
            function_name="compute_invoice_total",
            args=(100.0, 0.10, 0.08),
            expected=97.20,
        ),
        ContractCheck(
            name="reject_negative_subtotal",
            module_path="services/billing/pricing.py",
            function_name="compute_invoice_total",
            args=(-5.0, 0.10, 0.08),
            expect_exception="ValueError",
        ),
        ContractCheck(
            name="reject_excessive_discount",
            module_path="services/billing/pricing.py",
            function_name="compute_invoice_total",
            args=(100.0, 0.75, 0.08),
            expect_exception="ValueError",
        ),
    )
    return candidates, contracts


def run_speculative_patch_tournament(
    repo_dir: str | Path,
    candidates: Iterable[PatchCandidate],
    contracts: Iterable[ContractCheck],
    *,
    commit_target_dir: str | Path | None = None,
    apply_winner: bool = True,
) -> dict[str, Any]:
    """Execute a speculative patch tournament over ``repo_dir`` using lazy CoW workspaces."""
    if not isinstance(apply_winner, bool):
        raise TypeError("apply_winner must be bool")
    cand_tuple, contract_tuple = _validate_tournament_inputs(candidates, contracts)

    source = DirSource(repo_dir)
    base_ws = Workspace(source)
    mount_reads = source.read_count
    mount_bytes = source.bytes_read

    # Fork all candidate workspaces in O(1) before touching any file body.
    branches: dict[str, Workspace] = {cand.candidate_id: base_ws.fork() for cand in cand_tuple}
    post_fork_reads = source.read_count
    post_fork_bytes = source.bytes_read

    evaluations: list[CandidateEvaluation] = []
    passing_entries: list[tuple[CandidateEvaluation, PatchCandidate, Workspace]] = []

    for cand in cand_tuple:
        ws = branches[cand.candidate_id]
        sandbox_violation: str | None = None
        apply_error: str | None = None

        try:
            for rpath in cand.read_targets:
                if ws.is_file(rpath):
                    _ = ws.read_text(rpath)
            for op in cand.operations:
                if op.action == "write":
                    assert op.content is not None
                    ws.write_text(op.path, op.content)
                else:
                    ws.remove(op.path, missing_ok=False)
        except PathTraversalError as exc:
            sandbox_violation = str(exc)
        except (FileNotFoundError, IsADirectoryError, NotADirectoryError, ValueError, TypeError) as exc:
            apply_error = f"{type(exc).__name__}: {exc}"

        if sandbox_violation is not None:
            evaluations.append(
                CandidateEvaluation(
                    candidate_id=cand.candidate_id,
                    strategy=cand.strategy,
                    status="QUARANTINED_SANDBOX",
                    passed=False,
                    score=0.0,
                    contracts_passed=0,
                    contracts_total=len(contract_tuple),
                    files_added=0,
                    files_modified=0,
                    files_deleted=0,
                    total_changes=0,
                    syntax_errors=(),
                    policy_violations=(),
                    contract_failures=(),
                    sandbox_violation=sandbox_violation,
                    changed_paths=(),
                )
            )
            continue

        if apply_error is not None:
            evaluations.append(
                CandidateEvaluation(
                    candidate_id=cand.candidate_id,
                    strategy=cand.strategy,
                    status="FAILED_APPLY",
                    passed=False,
                    score=0.0,
                    contracts_passed=0,
                    contracts_total=len(contract_tuple),
                    files_added=0,
                    files_modified=0,
                    files_deleted=0,
                    total_changes=0,
                    syntax_errors=(),
                    policy_violations=(),
                    contract_failures=(apply_error,),
                    sandbox_violation=None,
                    changed_paths=(),
                )
            )
            continue

        changes = ws.changes()
        added = sum(1 for c in changes if c.kind is ChangeKind.ADDED)
        modified = sum(1 for c in changes if c.kind is ChangeKind.MODIFIED)
        deleted = sum(1 for c in changes if c.kind is ChangeKind.DELETED)
        changed_paths = tuple(c.path for c in changes)
        touched_py = [
            c.path
            for c in changes
            if c.kind is not ChangeKind.DELETED and c.path.endswith(".py")
        ]

        s_err, p_err, c_fail, c_passed = _evaluate_contracts_from_reader(
            ws.read_text,
            ws.is_file,
            touched_py,
            contract_tuple,
        )

        if s_err:
            status = "FAILED_SYNTAX"
            passed = False
        elif p_err:
            status = "FAILED_POLICY"
            passed = False
        elif c_fail or c_passed != len(contract_tuple):
            status = "FAILED_CONTRACT"
            passed = False
        else:
            status = "PASSED"
            passed = True

        score = _score_candidate(
            passed=passed,
            contracts_passed=c_passed,
            contracts_total=len(contract_tuple),
            total_changes=len(changes),
            files_modified=modified,
        )
        ev = CandidateEvaluation(
            candidate_id=cand.candidate_id,
            strategy=cand.strategy,
            status=status,
            passed=passed,
            score=score,
            contracts_passed=c_passed,
            contracts_total=len(contract_tuple),
            files_added=added,
            files_modified=modified,
            files_deleted=deleted,
            total_changes=len(changes),
            syntax_errors=tuple(s_err),
            policy_violations=tuple(p_err),
            contract_failures=tuple(c_fail),
            sandbox_violation=None,
            changed_paths=changed_paths,
        )
        evaluations.append(ev)
        if passed:
            passing_entries.append((ev, cand, ws))

    # Verify zero contamination of the shared base workspace.
    base_clean = len(base_ws.changes()) == 0
    if not base_clean:
        raise RuntimeError("Base workspace mutated during isolated candidate evaluation")

    winner_id: str | None = None
    winner_score: float = 0.0
    refinement_delta_paths: list[str] = []
    committed_summary: dict[str, Any] = {
        "applied": False,
        "added": [],
        "modified": [],
        "deleted": [],
        "total_changes": 0,
    }

    if passing_entries:
        passing_entries.sort(key=lambda item: (-item[0].score, item[0].total_changes, item[0].candidate_id))
        win_ev, win_cand, win_ws = passing_entries[0]
        winner_id = win_ev.candidate_id
        winner_score = win_ev.score
        final_ws = win_ws

        if win_cand.refinement_operations:
            pre_refine_cp = win_ws.checkpoint(label=f"{winner_id}-pre-refine")
            refined_ws = pre_refine_cp.fork()
            refine_ok = True
            try:
                for rop in win_cand.refinement_operations:
                    if rop.action == "write":
                        assert rop.content is not None
                        refined_ws.write_text(rop.path, rop.content)
                    else:
                        refined_ws.remove(rop.path, missing_ok=False)
            except (PathTraversalError, FileNotFoundError, IsADirectoryError, NotADirectoryError):
                refine_ok = False

            if refine_ok:
                ref_changes = refined_ws.changes(since=pre_refine_cp)
                ref_py = [
                    c.path
                    for c in ref_changes
                    if c.kind is not ChangeKind.DELETED and c.path.endswith(".py")
                ]
                rs_err, rp_err, rc_fail, rc_passed = _evaluate_contracts_from_reader(
                    refined_ws.read_text,
                    refined_ws.is_file,
                    ref_py,
                    contract_tuple,
                )
                if not rs_err and not rp_err and not rc_fail and rc_passed == len(contract_tuple):
                    final_ws = refined_ws
                    refinement_delta_paths = [c.path for c in ref_changes]
                    # Update winner evaluation record with refinement delta count.
                    evaluations = [
                        replace(ev, refinement_delta_count=len(ref_changes))
                        if ev.candidate_id == winner_id
                        else ev
                        for ev in evaluations
                    ]

        if apply_winner and commit_target_dir is not None:
            commit_res = final_ws.commit_to(commit_target_dir)
            committed_summary = {
                "applied": True,
                "added": list(commit_res.added),
                "modified": list(commit_res.modified),
                "deleted": list(commit_res.deleted),
                "total_changes": commit_res.total_changes,
            }

    final_stats = source.stats.snapshot()
    quarantined_count = sum(1 for ev in evaluations if ev.status == "QUARANTINED_SANDBOX")
    passed_count = sum(1 for ev in evaluations if ev.passed)

    return {
        "winner_id": winner_id,
        "winner_score": winner_score,
        "candidates_total": len(evaluations),
        "candidates_passed": passed_count,
        "candidates_quarantined": quarantined_count,
        "base_workspace_clean": base_clean,
        "mount_read_count": mount_reads,
        "mount_bytes_read": mount_bytes,
        "post_fork_read_count": post_fork_reads,
        "post_fork_bytes_read": post_fork_bytes,
        "total_disk_reads": final_stats.read_count,
        "total_fingerprint_reads": final_stats.fingerprint_count,
        "total_bytes_read": final_stats.bytes_read,
        "refinement_delta_paths": refinement_delta_paths,
        "committed": committed_summary,
        "evaluations": [ev.to_dict() for ev in evaluations],
    }


def _safe_copytree_path(branch_root: Path, raw_path: str) -> tuple[str, Path]:
    norm = normalize_vpath(raw_path)
    target = branch_root.joinpath(*norm.split("/"))
    resolved = target.resolve()
    if not resolved.is_relative_to(branch_root.resolve()):
        raise PathTraversalError(f"Path escapes copytree branch: {raw_path!r}")
    return norm, target


def _ensure_no_ancestor_file(branch_root: Path, norm_vpath: str) -> None:
    """Raise NotADirectoryError if any ancestor prefix of ``norm_vpath`` is a regular file."""
    parts = norm_vpath.split("/")
    cursor = branch_root
    for seg in parts[:-1]:
        cursor = cursor / seg
        if cursor.is_file() or cursor.is_symlink():
            raise NotADirectoryError(
                f"Cannot write {norm_vpath!r}: ancestor {cursor.name!r} is an existing file"
            )


def _prune_empty_parents(path: Path, stop_root: Path) -> None:
    parent = path.parent
    while parent != stop_root and parent.is_relative_to(stop_root):
        if parent.exists() and parent.is_dir() and not any(parent.iterdir()):
            parent.rmdir()
            parent = parent.parent
        else:
            break


def run_copytree_tournament_baseline(
    repo_dir: str | Path,
    candidates: Iterable[PatchCandidate],
    contracts: Iterable[ContractCheck],
    *,
    commit_target_dir: str | Path | None = None,
    apply_winner: bool = True,
) -> dict[str, Any]:
    """Fair naive baseline using shutil.copytree per candidate instead of CoW forks."""
    if not isinstance(apply_winner, bool):
        raise TypeError("apply_winner must be bool")
    cand_tuple, contract_tuple = _validate_tournament_inputs(candidates, contracts)
    src_root = Path(repo_dir).resolve()
    if not src_root.is_dir():
        raise FileNotFoundError(f"Repository directory not found: {src_root}")

    base_files = sorted(
        p.relative_to(src_root).as_posix() for p in src_root.rglob("*") if p.is_file()
    )
    base_bytes = {rel: (src_root.joinpath(*rel.split("/"))).read_bytes() for rel in base_files}
    files_copied = 0
    evaluations: list[CandidateEvaluation] = []
    passing_entries: list[tuple[CandidateEvaluation, PatchCandidate, Path]] = []

    with tempfile.TemporaryDirectory(prefix="cow_uc1_baseline_") as tmp_dir:
        tmp_root = Path(tmp_dir)
        for idx, cand in enumerate(cand_tuple):
            branch_dir = tmp_root / f"branch_{idx:04d}"
            shutil.copytree(src_root, branch_dir)
            files_copied += len(base_files)

            sandbox_violation: str | None = None
            apply_error: str | None = None
            try:
                for rpath in cand.read_targets:
                    _, rtarget = _safe_copytree_path(branch_dir, rpath)
                    if rtarget.is_file():
                        _ = rtarget.read_text(encoding="utf-8")
                for op in cand.operations:
                    norm_p, target = _safe_copytree_path(branch_dir, op.path)
                    if op.action == "write":
                        assert op.content is not None
                        _ensure_no_ancestor_file(branch_dir, norm_p)
                        if target.is_dir():
                            raise IsADirectoryError(op.path)
                        target.parent.mkdir(parents=True, exist_ok=True)
                        target.write_text(op.content, encoding="utf-8", newline="\n")
                    else:
                        if target.is_dir():
                            shutil.rmtree(target)
                        elif target.is_file():
                            target.unlink()
                            _prune_empty_parents(target, branch_dir)
                        else:
                            raise FileNotFoundError(op.path)
            except PathTraversalError as exc:
                sandbox_violation = str(exc)
            except (
                FileNotFoundError,
                FileExistsError,
                IsADirectoryError,
                NotADirectoryError,
                ValueError,
                TypeError,
            ) as exc:
                apply_error = f"{type(exc).__name__}: {exc}"

            if sandbox_violation is not None:
                evaluations.append(
                    CandidateEvaluation(
                        candidate_id=cand.candidate_id,
                        strategy=cand.strategy,
                        status="QUARANTINED_SANDBOX",
                        passed=False,
                        score=0.0,
                        contracts_passed=0,
                        contracts_total=len(contract_tuple),
                        files_added=0,
                        files_modified=0,
                        files_deleted=0,
                        total_changes=0,
                        syntax_errors=(),
                        policy_violations=(),
                        contract_failures=(),
                        sandbox_violation=sandbox_violation,
                        changed_paths=(),
                    )
                )
                continue

            if apply_error is not None:
                evaluations.append(
                    CandidateEvaluation(
                        candidate_id=cand.candidate_id,
                        strategy=cand.strategy,
                        status="FAILED_APPLY",
                        passed=False,
                        score=0.0,
                        contracts_passed=0,
                        contracts_total=len(contract_tuple),
                        files_added=0,
                        files_modified=0,
                        files_deleted=0,
                        total_changes=0,
                        syntax_errors=(),
                        policy_violations=(),
                        contract_failures=(apply_error,),
                        sandbox_violation=None,
                        changed_paths=(),
                    )
                )
                continue

            curr_files = {
                p.relative_to(branch_dir).as_posix(): p.read_bytes()
                for p in branch_dir.rglob("*")
                if p.is_file()
            }
            added_list = sorted(p for p in curr_files if p not in base_bytes)
            deleted_list = sorted(p for p in base_bytes if p not in curr_files)
            modified_list = sorted(
                p for p in curr_files if p in base_bytes and curr_files[p] != base_bytes[p]
            )
            changed_paths = tuple(sorted(added_list + modified_list + deleted_list))
            touched_py = [p for p in (added_list + modified_list) if p.endswith(".py")]

            def _read_branch(vpath: str, bdir: Path = branch_dir) -> str:
                _, t = _safe_copytree_path(bdir, vpath)
                return t.read_text(encoding="utf-8")

            def _exists_branch(vpath: str, bdir: Path = branch_dir) -> bool:
                _, t = _safe_copytree_path(bdir, vpath)
                return t.is_file()

            s_err, p_err, c_fail, c_passed = _evaluate_contracts_from_reader(
                _read_branch,
                _exists_branch,
                touched_py,
                contract_tuple,
            )
            if s_err:
                status, passed = "FAILED_SYNTAX", False
            elif p_err:
                status, passed = "FAILED_POLICY", False
            elif c_fail or c_passed != len(contract_tuple):
                status, passed = "FAILED_CONTRACT", False
            else:
                status, passed = "PASSED", True

            score = _score_candidate(
                passed=passed,
                contracts_passed=c_passed,
                contracts_total=len(contract_tuple),
                total_changes=len(changed_paths),
                files_modified=len(modified_list),
            )
            ev = CandidateEvaluation(
                candidate_id=cand.candidate_id,
                strategy=cand.strategy,
                status=status,
                passed=passed,
                score=score,
                contracts_passed=c_passed,
                contracts_total=len(contract_tuple),
                files_added=len(added_list),
                files_modified=len(modified_list),
                files_deleted=len(deleted_list),
                total_changes=len(changed_paths),
                syntax_errors=tuple(s_err),
                policy_violations=tuple(p_err),
                contract_failures=tuple(c_fail),
                sandbox_violation=None,
                changed_paths=changed_paths,
            )
            evaluations.append(ev)
            if passed:
                passing_entries.append((ev, cand, branch_dir))

        winner_id: str | None = None
        winner_score = 0.0
        committed_changes = 0
        if passing_entries:
            passing_entries.sort(key=lambda item: (-item[0].score, item[0].total_changes, item[0].candidate_id))
            win_ev, win_cand, win_dir = passing_entries[0]
            winner_id = win_ev.candidate_id
            winner_score = win_ev.score
            final_dir = win_dir
            if win_cand.refinement_operations:
                refine_dir = tmp_root / "winner_refined"
                shutil.copytree(win_dir, refine_dir)
                files_copied += sum(1 for p in win_dir.rglob("*") if p.is_file())
                refine_ok = True
                ref_touched_py: list[str] = []
                try:
                    for rop in win_cand.refinement_operations:
                        norm_p, target = _safe_copytree_path(refine_dir, rop.path)
                        if rop.action == "write":
                            assert rop.content is not None
                            _ensure_no_ancestor_file(refine_dir, norm_p)
                            if target.is_dir():
                                raise IsADirectoryError(rop.path)
                            target.parent.mkdir(parents=True, exist_ok=True)
                            target.write_text(rop.content, encoding="utf-8", newline="\n")
                            if norm_p.endswith(".py"):
                                ref_touched_py.append(norm_p)
                        elif target.is_dir():
                            shutil.rmtree(target)
                        elif target.is_file():
                            target.unlink()
                            _prune_empty_parents(target, refine_dir)
                        else:
                            raise FileNotFoundError(rop.path)
                except (
                    PathTraversalError,
                    FileNotFoundError,
                    FileExistsError,
                    IsADirectoryError,
                    NotADirectoryError,
                ):
                    refine_ok = False
                if refine_ok:
                    def _read_ref(vpath: str, rdir: Path = refine_dir) -> str:
                        _, t = _safe_copytree_path(rdir, vpath)
                        return t.read_text(encoding="utf-8")

                    def _exists_ref(vpath: str, rdir: Path = refine_dir) -> bool:
                        _, t = _safe_copytree_path(rdir, vpath)
                        return t.is_file()

                    rs_err, rp_err, rc_fail, rc_passed = _evaluate_contracts_from_reader(
                        _read_ref,
                        _exists_ref,
                        ref_touched_py,
                        contract_tuple,
                    )
                    if not rs_err and not rp_err and not rc_fail and rc_passed == len(contract_tuple):
                        final_dir = refine_dir

            if apply_winner and commit_target_dir is not None:
                dest_root = Path(commit_target_dir)
                dest_root.mkdir(parents=True, exist_ok=True)
                final_files = {
                    p.relative_to(final_dir).as_posix(): p.read_bytes()
                    for p in final_dir.rglob("*")
                    if p.is_file()
                }
                for rel in sorted(p for p in base_bytes if p not in final_files):
                    dpath = dest_root.joinpath(*rel.split("/"))
                    if dpath.is_file() or dpath.is_symlink():
                        dpath.unlink()
                        _prune_empty_parents(dpath, dest_root)
                    committed_changes += 1
                for rel, data in sorted(final_files.items()):
                    if rel not in base_bytes or base_bytes[rel] != data:
                        dpath = dest_root.joinpath(*rel.split("/"))
                        if dpath.is_dir() and not dpath.is_symlink():
                            shutil.rmtree(dpath)
                        dpath.parent.mkdir(parents=True, exist_ok=True)
                        dpath.write_bytes(data)
                        committed_changes += 1

    return {
        "winner_id": winner_id,
        "winner_score": winner_score,
        "files_copied_on_disk": files_copied,
        "committed_changes": committed_changes,
        "evaluations": [ev.to_dict() for ev in evaluations],
    }


def run_use_case(*, seed: int = 42, file_count: int = 240) -> dict[str, Any]:
    """Run the complete self-contained Use Case 1 scenario and return structured JSON payload."""
    rng_seed = _require_int(seed, "seed")
    n_files = _require_int(file_count, "file_count", minimum=15)
    candidates, contracts = build_default_tournament_inputs(seed=rng_seed)

    with tempfile.TemporaryDirectory(prefix="cow_uc1_run_") as tmp_dir:
        tmp_path = Path(tmp_dir)
        repo_dir = tmp_path / "repo"
        staging_dir = tmp_path / "staging"
        repo_meta = populate_service_repo(repo_dir, file_count=n_files, seed=rng_seed)
        result = run_speculative_patch_tournament(
            repo_dir,
            candidates,
            contracts,
            commit_target_dir=staging_dir,
            apply_winner=True,
        )

    unread_body_ratio = round(
        1.0 - (result["total_disk_reads"] / max(1, repo_meta["file_count"])),
        4,
    )
    return {
        "slug": SLUG,
        "title": TITLE,
        "summary": SUMMARY,
        "metrics": {
            "repo_file_count": repo_meta["file_count"],
            "candidates_evaluated": result["candidates_total"],
            "candidates_passed": result["candidates_passed"],
            "candidates_quarantined": result["candidates_quarantined"],
            "winner_id": result["winner_id"],
            "winner_score": result["winner_score"],
            "mount_read_count": result["mount_read_count"],
            "post_fork_read_count": result["post_fork_read_count"],
            "total_disk_reads": result["total_disk_reads"],
            "total_fingerprint_reads": result["total_fingerprint_reads"],
            "unread_body_ratio": unread_body_ratio,
            "refinement_delta_count": len(result["refinement_delta_paths"]),
            "winner_committed_changes": result["committed"]["total_changes"],
        },
        "result": result,
    }
