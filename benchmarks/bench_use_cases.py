"""Offline latency, peak-memory, and baseline-comparison benchmarks.

Measures every practical use case in ``use_cases/`` using ``time.perf_counter()``
with fixture setup and between-run resets strictly excluded from timed loops,
plus dedicated isolated ``tracemalloc`` peak-memory passes for both the
``lazy_cow_workspace`` solutions and their baselines.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
from pathlib import Path
import shutil
import sys
import tempfile
import time
import tracemalloc
from typing import Any, Callable

from lazy_cow_workspace import MemorySource, normalize_vpath
from use_cases import (
    optimistic_fleet_merger as uc3,
    speculative_patch_tournament as uc1,
    staged_migration_rollback as uc2,
)


def _require_int(value: Any, name: str, *, minimum: int | None = None) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an int (not bool), got {type(value).__name__}")
    if minimum is not None and value < minimum:
        raise ValueError(f"{name} must be >= {minimum}, got {value}")
    return value


def _percentile(sorted_samples: list[float], q: float) -> float:
    if not sorted_samples:
        raise ValueError("sorted_samples must not be empty")
    if len(sorted_samples) == 1:
        return sorted_samples[0]
    pos = (len(sorted_samples) - 1) * q
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    if lo == hi:
        return sorted_samples[lo]
    frac = pos - lo
    return sorted_samples[lo] * (1.0 - frac) + sorted_samples[hi] * frac


def _summarize_timings(samples_ms: list[float]) -> dict[str, float]:
    ordered = sorted(samples_ms)
    mean_ms = sum(ordered) / len(ordered)
    p50_ms = _percentile(ordered, 0.50)
    p95_ms = _percentile(ordered, 0.95)
    ops_per_sec = 1000.0 / mean_ms if mean_ms > 0 else 0.0
    return {
        "mean_ms": round(mean_ms, 4),
        "p50_ms": round(p50_ms, 4),
        "p95_ms": round(p95_ms, 4),
        "ops_per_sec": round(ops_per_sec, 2),
    }


def _measure_timing(
    fn: Callable[[], Any],
    *,
    runs: int,
    reset_fn: Callable[[], None] | None = None,
) -> tuple[dict[str, float], Any]:
    # Warmup pass excluded from timing.
    if reset_fn is not None:
        reset_fn()
    last_out = fn()

    samples_ms: list[float] = []
    for _ in range(runs):
        if reset_fn is not None:
            reset_fn()
        t0 = time.perf_counter()
        last_out = fn()
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        samples_ms.append(elapsed_ms)

    return _summarize_timings(samples_ms), last_out


def _measure_peak_memory_kb(
    fn: Callable[[], Any],
    *,
    reset_fn: Callable[[], None] | None = None,
) -> float:
    """Run one isolated pass under tracemalloc so allocation hooks never distort timing."""
    if reset_fn is not None:
        reset_fn()
    gc.collect()
    was_tracing = tracemalloc.is_tracing()
    if was_tracing:
        tracemalloc.reset_peak()
    else:
        tracemalloc.start()
    try:
        fn()
        _, peak_bytes = tracemalloc.get_traced_memory()
    finally:
        if not was_tracing:
            tracemalloc.stop()
    return round(peak_bytes / 1024.0, 2)


def _benchmark_uc1(*, runs: int, seed: int) -> dict[str, Any]:
    file_count = 160
    candidates, contracts = uc1.build_default_tournament_inputs(seed=seed)

    with tempfile.TemporaryDirectory(prefix="cow_bench_uc1_") as tmp_dir:
        tmp_path = Path(tmp_dir)
        repo_dir = tmp_path / "repo"
        staging_cow = tmp_path / "staging_cow"
        staging_base = tmp_path / "staging_base"
        uc1.populate_service_repo(repo_dir, file_count=file_count, seed=seed)

        def _reset_cow() -> None:
            if staging_cow.exists():
                shutil.rmtree(staging_cow)
            staging_cow.mkdir(parents=True, exist_ok=True)

        def _run_cow() -> dict[str, Any]:
            return uc1.run_speculative_patch_tournament(
                repo_dir,
                candidates,
                contracts,
                commit_target_dir=staging_cow,
                apply_winner=True,
            )

        cow_stats, cow_out = _measure_timing(_run_cow, runs=runs, reset_fn=_reset_cow)
        peak_kb = _measure_peak_memory_kb(_run_cow, reset_fn=_reset_cow)

        # Fair shutil.copytree baseline over the exact same repo, candidates, and contracts.
        baseline_runs = max(1, min(runs, 3))

        def _reset_base() -> None:
            if staging_base.exists():
                shutil.rmtree(staging_base)
            staging_base.mkdir(parents=True, exist_ok=True)

        def _run_base() -> dict[str, Any]:
            return uc1.run_copytree_tournament_baseline(
                repo_dir,
                candidates,
                contracts,
                commit_target_dir=staging_base,
                apply_winner=True,
            )

        base_stats, base_out = _measure_timing(_run_base, runs=baseline_runs, reset_fn=_reset_base)
        base_peak_kb = _measure_peak_memory_kb(_run_base, reset_fn=_reset_base)

    speedup = round(base_stats["mean_ms"] / cow_stats["mean_ms"], 2) if cow_stats["mean_ms"] > 0 else 0.0
    # Conservative I/O reduction using total host file opens (fingerprint_count includes read_bytes + live probes).
    io_reduction = round(
        1.0 - (cow_out["total_fingerprint_reads"] / max(1, base_out["files_copied_on_disk"])),
        4,
    )
    return {
        "slug": uc1.SLUG,
        "runs": runs,
        "mean_ms": cow_stats["mean_ms"],
        "p50_ms": cow_stats["p50_ms"],
        "p95_ms": cow_stats["p95_ms"],
        "ops_per_sec": cow_stats["ops_per_sec"],
        "peak_memory_kb": peak_kb,
        "baseline_name": "shutil_copytree_per_candidate",
        "baseline_runs": baseline_runs,
        "baseline_mean_ms": base_stats["mean_ms"],
        "baseline_p50_ms": base_stats["p50_ms"],
        "baseline_p95_ms": base_stats["p95_ms"],
        "baseline_peak_memory_kb": base_peak_kb,
        "speedup_vs_baseline": speedup,
        "quality_metrics": {
            "repo_file_count": file_count,
            "candidates_evaluated": cow_out["candidates_total"],
            "winner_id": cow_out["winner_id"],
            "winner_score": cow_out["winner_score"],
            "winner_matches_baseline": cow_out["winner_id"] == base_out["winner_id"],
            "mount_read_count": cow_out["mount_read_count"],
            "post_fork_read_count": cow_out["post_fork_read_count"],
            "cow_body_reads": cow_out["total_disk_reads"],
            "cow_fingerprint_reads": cow_out["total_fingerprint_reads"],
            "baseline_files_copied": base_out["files_copied_on_disk"],
            "io_read_reduction_ratio": io_reduction,
            "candidates_quarantined": cow_out["candidates_quarantined"],
            "winner_committed_changes": cow_out["committed"]["total_changes"],
        },
    }


def _benchmark_uc2(*, runs: int, seed: int) -> dict[str, Any]:
    """Symmetric cold-source UC2 benchmark against an idiomatic dict-snapshot + equality-diff baseline."""
    file_count = 2000
    stages = uc2.build_default_migration_stages()
    files = uc2.build_migration_repository_files(file_count=file_count, seed=seed)
    base_bytes = {normalize_vpath(k): v.encode("utf-8") for k, v in files.items()}

    # Build a fresh cold MemorySource outside timing before every iteration so no cached
    # _dirs/_fingerprints leak across runs, matching pre-normalized base_bytes symmetrically.
    state_holder: dict[str, MemorySource] = {}

    def _reset_cow() -> None:
        state_holder["source"] = MemorySource(base_bytes)

    def _run_cow() -> dict[str, Any]:
        return uc2.run_staged_migration_rollback(
            state_holder["source"],
            stages,
            approved_commit_prefixes=("config", "services"),
            commit_target_dir=None,
        )

    def _run_base() -> dict[str, Any]:
        return uc2.run_full_copy_migration_baseline(
            base_bytes,
            stages,
            pre_normalized=True,
        )

    cow_stats, cow_out = _measure_timing(_run_cow, runs=runs, reset_fn=_reset_cow)
    peak_kb = _measure_peak_memory_kb(_run_cow, reset_fn=_reset_cow)
    base_stats, base_out = _measure_timing(_run_base, runs=runs)
    base_peak_kb = _measure_peak_memory_kb(_run_base)

    # Multi-scale & multi-checkpoint crossover sweep (symmetric cold source & fair bytes-equality diff).
    scale_metrics: list[dict[str, Any]] = []
    scale_runs = max(1, min(runs, 5))
    for scale_n, extra_waves in ((300, 0), (2000, 0), (2000, 7)):
        s_stages = uc2.build_default_migration_stages(rollout_waves=extra_waves)
        s_files = uc2.build_migration_repository_files(file_count=scale_n, seed=seed)
        s_bytes = {normalize_vpath(k): v.encode("utf-8") for k, v in s_files.items()}
        s_holder: dict[str, MemorySource] = {}

        def _reset_s(bmap: dict[str, bytes] = s_bytes, h: dict[str, MemorySource] = s_holder) -> None:
            h["source"] = MemorySource(bmap)

        def _run_s_cow(
            h: dict[str, MemorySource] = s_holder,
            st: tuple[uc2.MigrationStage, ...] = s_stages,
        ) -> dict[str, Any]:
            return uc2.run_staged_migration_rollback(h["source"], st)

        def _run_s_base(
            bmap: dict[str, bytes] = s_bytes,
            st: tuple[uc2.MigrationStage, ...] = s_stages,
        ) -> dict[str, Any]:
            return uc2.run_full_copy_migration_baseline(bmap, st, pre_normalized=True)

        s_cow, _ = _measure_timing(_run_s_cow, runs=scale_runs, reset_fn=_reset_s)
        s_cow_pk = _measure_peak_memory_kb(_run_s_cow, reset_fn=_reset_s)
        s_base, _ = _measure_timing(_run_s_base, runs=scale_runs)
        s_base_pk = _measure_peak_memory_kb(_run_s_base)
        scale_metrics.append(
            {
                "file_count": scale_n,
                "stages": len(s_stages),
                "cow_mean_ms": s_cow["mean_ms"],
                "baseline_mean_ms": s_base["mean_ms"],
                "speedup": round(s_base["mean_ms"] / s_cow["mean_ms"], 2) if s_cow["mean_ms"] > 0 else 0.0,
                "cow_peak_memory_kb": s_cow_pk,
                "baseline_peak_memory_kb": s_base_pk,
                "memory_reduction_factor": round(s_base_pk / s_cow_pk, 2) if s_cow_pk > 0 else 0.0,
            }
        )

    speedup = round(base_stats["mean_ms"] / cow_stats["mean_ms"], 2) if cow_stats["mean_ms"] > 0 else 0.0
    mem_factor = round(base_peak_kb / peak_kb, 2) if peak_kb > 0 else 0.0
    matches_baseline = (
        cow_out["completed"] == base_out["completed"]
        and cow_out["rollbacks_triggered"] == base_out["rollbacks_triggered"]
        and cow_out["checkpoints_captured"] == base_out["checkpoints_captured"]
        and cow_out["cumulative_changes"]["total"] == base_out["cumulative_total_changes"]
    )
    return {
        "slug": uc2.SLUG,
        "runs": runs,
        "mean_ms": cow_stats["mean_ms"],
        "p50_ms": cow_stats["p50_ms"],
        "p95_ms": cow_stats["p95_ms"],
        "ops_per_sec": cow_stats["ops_per_sec"],
        "peak_memory_kb": peak_kb,
        "baseline_name": "fair_dict_snapshot_bytes_equality_diff",
        "baseline_runs": runs,
        "baseline_mean_ms": base_stats["mean_ms"],
        "baseline_p50_ms": base_stats["p50_ms"],
        "baseline_p95_ms": base_stats["p95_ms"],
        "baseline_peak_memory_kb": base_peak_kb,
        "speedup_vs_baseline": speedup,
        "memory_reduction_vs_baseline": mem_factor,
        "scale_comparison": scale_metrics,
        "quality_metrics": {
            "repo_file_count": file_count,
            "stages_requested": cow_out["stages_requested"],
            "completed": cow_out["completed"],
            "checkpoints_captured": cow_out["checkpoints_captured"],
            "rollbacks_triggered": cow_out["rollbacks_triggered"],
            "cumulative_changes": cow_out["cumulative_changes"]["total"],
            "matches_baseline_exact": matches_baseline,
            "snapshot_mount_reads": cow_out["snapshot_verification"]["snapshot_mount_reads"],
            "snapshot_isolated": cow_out["snapshot_verification"]["snapshot_isolated_from_later_stages"],
            "verified_diverged_paths_count": len(
                cow_out["snapshot_verification"]["verified_diverged_paths"]
            ),
        },
    }


def _reset_fleet_touched_files(
    repo_root: Path,
    initial_files: dict[str, str],
    touched_prefixes: tuple[str, ...],
    created_paths: tuple[str, ...],
) -> None:
    """Restore only fleet-mutated paths outside timing so every run starts from identical disk state."""
    for rel in created_paths:
        target = repo_root.joinpath(*rel.split("/"))
        if target.is_file():
            target.unlink()
    for rel, content in initial_files.items():
        if any(rel == p or rel.startswith(p + "/") for p in touched_prefixes):
            dest = repo_root.joinpath(*rel.split("/"))
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(content.encode("utf-8"))


def _benchmark_uc3(*, runs: int, seed: int) -> dict[str, Any]:
    file_count = 200
    agents, external_mutations = uc3.build_default_fleet_plan(seed=seed)

    touched_prefixes = (
        "contracts/api_schema.json",
        "services/gateway/auth.py",
        "docs/api_overview.md",
        "services/deprecated_batch",
    )
    created_paths = (
        "services/gateway/rate_guard.py",
        "services/metrics/auth_counters.py",
        "clients/python_sdk.py",
        "docs/changelog_entry.md",
    )

    with tempfile.TemporaryDirectory(prefix="cow_bench_uc3_") as tmp_dir:
        tmp_path = Path(tmp_dir)
        cow_repo = tmp_path / "cow_repo"
        blind_repo = tmp_path / "blind_repo"
        meta = uc3.populate_fleet_repo(cow_repo, file_count=file_count, seed=seed)
        uc3.populate_fleet_repo(blind_repo, file_count=file_count, seed=seed)
        initial_files = meta["initial_files"]

        def _reset_cow() -> None:
            _reset_fleet_touched_files(cow_repo, initial_files, touched_prefixes, created_paths)

        def _run_cow() -> dict[str, Any]:
            return uc3.run_optimistic_fleet_merger(cow_repo, agents, external_mutations)

        cow_stats, cow_out = _measure_timing(_run_cow, runs=runs, reset_fn=_reset_cow)
        peak_kb = _measure_peak_memory_kb(_run_cow, reset_fn=_reset_cow)

        def _reset_blind() -> None:
            _reset_fleet_touched_files(blind_repo, initial_files, touched_prefixes, created_paths)

        def _run_blind() -> dict[str, Any]:
            return uc3.run_blind_fleet_baseline(blind_repo, agents, external_mutations)

        base_stats, base_out = _measure_timing(_run_blind, runs=runs, reset_fn=_reset_blind)
        base_peak_kb = _measure_peak_memory_kb(_run_blind, reset_fn=_reset_blind)

        # Multi-scale O(|Delta|) invariance check: 100 vs 400 host files open identical touched counts.
        scale_comparison: list[dict[str, Any]] = []
        scale_runs = max(1, min(runs, 4))
        for scale_n in (100, 400):
            s_dir = tmp_path / f"scale_{scale_n}"
            s_meta = uc3.populate_fleet_repo(s_dir, file_count=scale_n, seed=seed)
            s_init = s_meta["initial_files"]

            def _reset_s(rdir: Path = s_dir, init_map: dict[str, str] = s_init) -> None:
                _reset_fleet_touched_files(rdir, init_map, touched_prefixes, created_paths)

            def _run_s(rdir: Path = s_dir) -> dict[str, Any]:
                return uc3.run_optimistic_fleet_merger(rdir, agents, external_mutations)

            s_stats, s_out = _measure_timing(_run_s, runs=scale_runs, reset_fn=_reset_s)
            scale_comparison.append(
                {
                    "file_count": scale_n,
                    "cow_mean_ms": s_stats["mean_ms"],
                    "cow_body_reads": s_out["total_disk_reads"],
                    "cow_fingerprint_reads": s_out["total_fingerprint_reads"],
                }
            )

    speedup = round(base_stats["mean_ms"] / cow_stats["mean_ms"], 2) if cow_stats["mean_ms"] > 0 else 0.0
    return {
        "slug": uc3.SLUG,
        "runs": runs,
        "mean_ms": cow_stats["mean_ms"],
        "p50_ms": cow_stats["p50_ms"],
        "p95_ms": cow_stats["p95_ms"],
        "ops_per_sec": cow_stats["ops_per_sec"],
        "peak_memory_kb": peak_kb,
        "baseline_name": "unguarded_blind_apply",
        "baseline_runs": runs,
        "baseline_mean_ms": base_stats["mean_ms"],
        "baseline_p50_ms": base_stats["p50_ms"],
        "baseline_p95_ms": base_stats["p95_ms"],
        "baseline_peak_memory_kb": base_peak_kb,
        "speedup_vs_baseline": speedup,
        "scale_comparison": scale_comparison,
        "quality_metrics": {
            "repo_file_count": file_count,
            "agents_total": cow_out["agents_total"],
            "full_commits": cow_out["full_commits"],
            "partial_salvages": cow_out["partial_salvages"],
            "rejected_read_dependency": cow_out["rejected_read_dependency"],
            "conflicts_caught": cow_out["conflicts_caught"],
            "cow_silent_overwrites": cow_out["silent_overwrites"],
            "baseline_silent_overwrites": base_out["silent_overwrites"],
            "cow_stale_dependency_commits": cow_out["stale_dependency_commits"],
            "baseline_stale_dependency_commits": base_out["stale_dependency_commits"],
            "total_salvaged_files": cow_out["total_salvaged_files"],
            "cow_body_reads": cow_out["total_disk_reads"],
            "cow_fingerprint_reads": cow_out["total_fingerprint_reads"],
            "all_atomic_preflight_verified": cow_out["all_atomic_preflight_verified"],
        },
    }


def run_benchmarks(*, runs: int = 8, seed: int = 42) -> dict[str, Any]:
    """Execute all offline use-case benchmarks and return structured JSON payload."""
    n_runs = _require_int(runs, "runs", minimum=1)
    rng_seed = _require_int(seed, "seed")
    results = [
        _benchmark_uc1(runs=n_runs, seed=rng_seed),
        _benchmark_uc2(runs=n_runs, seed=rng_seed),
        _benchmark_uc3(runs=n_runs, seed=rng_seed),
    ]
    return {
        "seed": rng_seed,
        "runs": n_runs,
        "benchmarks": results,
    }


def _parse_int_arg(raw: str) -> int:
    try:
        return int(raw)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"expected integer, got {raw!r}") from exc


def _print_human_report(payload: dict[str, Any]) -> None:
    print(f"=== Offline Benchmarks (runs={payload['runs']}, seed={payload['seed']}) ===")
    header = (
        f"{'Use Case':<30} {'Mean(ms)':>9} {'P50(ms)':>9} {'P95(ms)':>9} "
        f"{'Ops/s':>8} {'PeakKB':>8} {'BaseKB':>8} {'Base(ms)':>9} {'Ratio':>7}"
    )
    print(header)
    print("-" * len(header))
    for item in payload["benchmarks"]:
        print(
            f"{item['slug']:<30} "
            f"{item['mean_ms']:>9.3f} "
            f"{item['p50_ms']:>9.3f} "
            f"{item['p95_ms']:>9.3f} "
            f"{item['ops_per_sec']:>8.1f} "
            f"{item['peak_memory_kb']:>8.1f} "
            f"{item['baseline_peak_memory_kb']:>8.1f} "
            f"{item['baseline_mean_ms']:>9.3f} "
            f"{item['speedup_vs_baseline']:>6.2f}x"
        )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="benchmarks.bench_use_cases",
        description="Run offline latency, peak-memory, and baseline benchmarks for lazy-cow-workspace.",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Emit machine-readable JSON output.",
    )
    parser.add_argument(
        "--runs",
        type=_parse_int_arg,
        default=8,
        help="Number of timed iterations per use case (default: 8).",
    )
    parser.add_argument(
        "--seed",
        type=_parse_int_arg,
        default=42,
        help="Deterministic RNG seed (default: 42).",
    )
    args = parser.parse_args(argv)
    if args.runs < 1:
        parser.error("--runs must be >= 1")

    payload = run_benchmarks(runs=args.runs, seed=args.seed)
    if args.json:
        json.dump(payload, sys.stdout, indent=2, sort_keys=True)
        sys.stdout.write("\n")
    else:
        _print_human_report(payload)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
