"""Command-line demonstration of lazy Copy-on-Write virtual workspaces and O(1) branch forking."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import tempfile
import time
from typing import Any

from .diff import ChangeKind, FileChange
from .sources import ConflictError, DirSource
from .workspace import Workspace


def _populate_synthetic_repo(root: Path, file_count: int) -> int:
    """Create a multi-directory synthetic Python repository on disk and return total bytes."""
    modules = ("core", "parser", "runtime", "storage", "legacy")
    total_bytes = 0
    for idx in range(file_count):
        mod = modules[idx % len(modules)]
        dest = root / "src" / mod / f"module_{idx:03d}.py"
        dest.parent.mkdir(parents=True, exist_ok=True)
        body = (
            f'"""Synthetic module {idx:03d} in package {mod}."""\n\n'
            f"MODULE_ID = {idx}\n\n"
            f"def compute_{idx:03d}(x: int) -> int:\n"
            f"    return x + {idx}\n"
        )
        raw = body.encode("utf-8")
        dest.write_bytes(raw)
        total_bytes += len(raw)
    return total_bytes


def _format_changes(changes: list[FileChange]) -> dict[str, list[str]]:
    grouped: dict[str, list[str]] = {
        ChangeKind.ADDED.value: [],
        ChangeKind.MODIFIED.value: [],
        ChangeKind.DELETED.value: [],
    }
    for item in changes:
        grouped[item.kind.value].append(item.path)
    return grouped


def run_demo(*, file_count: int = 200) -> dict[str, Any]:
    """Execute an end-to-end 200-file lazy mount, 3-branch O(1) fork, diff, and commit demo."""
    if file_count < 15:
        raise ValueError("file_count must be at least 15 for the multi-branch demo")

    with tempfile.TemporaryDirectory(prefix="lazy_cow_demo_") as tmp_dir:
        repo_dir = Path(tmp_dir) / "repo"
        repo_dir.mkdir(parents=True, exist_ok=True)
        total_repo_bytes = _populate_synthetic_repo(repo_dir, file_count)

        # 1. Mount DirSource with zero upfront file copies.
        t_mount_start = time.perf_counter_ns()
        source = DirSource(repo_dir)
        base_ws = Workspace(source)
        mount_elapsed_us = (time.perf_counter_ns() - t_mount_start) / 1_000.0
        mount_stats = source.stats.snapshot()

        if mount_stats.read_count != 0 or mount_stats.bytes_read != 0:
            raise AssertionError("Expected 0 file reads on DirSource mount")

        # 2. Fork 3 isolated parallel agent branches in O(1) time.
        t_fork_start = time.perf_counter_ns()
        branch_alpha = base_ws.fork()
        branch_beta = base_ws.fork()
        branch_gamma = base_ws.fork()
        fork_elapsed_us = (time.perf_counter_ns() - t_fork_start) / 1_000.0
        post_fork_stats = source.stats.snapshot()

        if post_fork_stats.read_count != 0 or post_fork_stats.bytes_read != 0:
            raise AssertionError("Expected 0 file reads after O(1) branch forking")

        # 3. Mutate branches concurrently on overlapping paths + whiteout deletes.
        # Branch Alpha (winning refactor): reads 2 files, edits module_000, adds helper, deletes module_005.
        orig_000 = branch_alpha.read_text("src/core/module_000.py")
        _ = branch_alpha.read_text("src/parser/module_001.py")
        cp_alpha_pre = branch_alpha.checkpoint(label="alpha-after-read")
        branch_alpha.write_text(
            "src/core/module_000.py",
            orig_000 + "\ndef optimized_entry(x: int) -> int:\n    return compute_000(x) * 2\n",
        )
        branch_alpha.write_text(
            "src/core/fast_cache.py",
            '"""New cache helper added by Branch Alpha."""\nCACHE_LIMIT = 512\n',
        )
        branch_alpha.remove("src/core/module_005.py")

        # Write-then-revert & create-then-delete simplification on Alpha.
        branch_alpha.write_text("src/core/scratch.tmp", "ephemeral")
        branch_alpha.remove("src/core/scratch.tmp")

        # Branch Beta (conflicting edit on module_000 + independent new utility).
        branch_beta.write_text(
            "src/core/module_000.py",
            '"""Conflicting rewrite by Branch Beta."""\nMODULE_ID = 0\n',
        )
        branch_beta.write_text(
            "src/runtime/beta_metrics.py",
            '"""Non-conflicting telemetry helper from Branch Beta."""\nENABLED = True\n',
        )

        # Branch Gamma (directory prefix whiteout deletion of src/legacy + recreate 1 file).
        branch_gamma.remove("src/legacy")
        branch_gamma.write_text(
            "src/legacy/README.md",
            "# Legacy package retired\nAll legacy modules removed via directory whiteout.\n",
        )

        # Verify base workspace remained completely untouched by all 3 branches.
        if base_ws.changes():
            raise AssertionError("Base workspace leaked child mutations")

        reads_after_work = source.stats.snapshot()

        # 4. Compute exact three-state diffs.
        alpha_changes = branch_alpha.changes()
        alpha_since_cp = branch_alpha.changes(since=cp_alpha_pre)
        beta_changes = branch_beta.changes()
        gamma_changes = branch_gamma.changes()
        beta_vs_alpha = branch_beta.changes(since=branch_alpha)

        # 5. Commit winning branch (Alpha) to repo_dir, then verify conflict detection on Beta.
        alpha_commit = branch_alpha.commit_to(repo_dir)

        beta_conflict_paths: list[str] = []
        try:
            branch_beta.commit_to(repo_dir)
        except ConflictError as exc:
            beta_conflict_paths = [c.path for c in exc.conflicts]

        # Selective commit salvages Beta's non-conflicting new file cleanly.
        beta_salvage_commit = branch_beta.commit_to(
            repo_dir,
            paths=["src/runtime/beta_metrics.py"],
        )

        return {
            "synthetic_repo": {
                "file_count": file_count,
                "total_bytes": total_repo_bytes,
            },
            "mount": {
                "elapsed_us": round(mount_elapsed_us, 2),
                "read_count": mount_stats.read_count,
                "bytes_read": mount_stats.bytes_read,
            },
            "fork_3_branches": {
                "elapsed_us": round(fork_elapsed_us, 2),
                "read_count": post_fork_stats.read_count,
                "bytes_read": post_fork_stats.bytes_read,
            },
            "lazy_io_during_edits": {
                "files_read_from_disk": reads_after_work.read_count,
                "bytes_read_from_disk": reads_after_work.bytes_read,
                "unread_files_skipped": file_count - reads_after_work.read_count,
            },
            "diffs": {
                "branch_alpha": _format_changes(alpha_changes),
                "branch_alpha_since_checkpoint": len(alpha_since_cp),
                "branch_beta": _format_changes(beta_changes),
                "branch_gamma_legacy_whiteout": {
                    "added_count": sum(1 for c in gamma_changes if c.kind is ChangeKind.ADDED),
                    "deleted_count": sum(1 for c in gamma_changes if c.kind is ChangeKind.DELETED),
                },
                "beta_since_alpha_delta_count": len(beta_vs_alpha),
            },
            "commit_and_conflict_detection": {
                "winner_branch": "branch_alpha",
                "winner_committed_changes": alpha_commit.total_changes,
                "competing_branch_full_commit_conflicts": beta_conflict_paths,
                "competing_branch_selective_salvage_added": list(beta_salvage_commit.added),
            },
        }


def _print_human_report(report: dict[str, Any]) -> None:
    repo = report["synthetic_repo"]
    mount = report["mount"]
    fork_info = report["fork_3_branches"]
    lazy_io = report["lazy_io_during_edits"]
    diffs = report["diffs"]
    commit_info = report["commit_and_conflict_detection"]

    print("=== Lazy Copy-on-Write Virtual Workspace Demo ===")
    print(
        f"1. Mounted synthetic repository ({repo['file_count']} files, "
        f"{repo['total_bytes']:,} bytes on disk)"
    )
    print(
        f"   -> Mount time: {mount['elapsed_us']:.2f} us | "
        f"disk reads: {mount['read_count']} | bytes copied: {mount['bytes_read']}"
    )
    print(
        f"2. Forked 3 isolated branches (alpha, beta, gamma) in O(1) structural sharing"
    )
    print(
        f"   -> Fork time:  {fork_info['elapsed_us']:.2f} us | "
        f"disk reads: {fork_info['read_count']} | bytes copied: {fork_info['bytes_read']}"
    )
    print(
        f"3. Executed concurrent overlapping edits, file deletes, and directory whiteouts"
    )
    print(
        f"   -> Lazy disk body reads: {lazy_io['files_read_from_disk']}/{repo['file_count']} files "
        f"({lazy_io['bytes_read_from_disk']} bytes; {lazy_io['unread_files_skipped']} files untouched)"
    )
    print("4. Computed exact three-state branch deltas:")
    print(
        f"   -> Branch Alpha: +{len(diffs['branch_alpha']['ADDED'])} added, "
        f"~{len(diffs['branch_alpha']['MODIFIED'])} modified, "
        f"-{len(diffs['branch_alpha']['DELETED'])} deleted"
    )
    print(
        f"   -> Branch Beta:  +{len(diffs['branch_beta']['ADDED'])} added, "
        f"~{len(diffs['branch_beta']['MODIFIED'])} modified, "
        f"-{len(diffs['branch_beta']['DELETED'])} deleted "
        f"({diffs['beta_since_alpha_delta_count']} deltas vs Alpha)"
    )
    gamma_info = diffs["branch_gamma_legacy_whiteout"]
    print(
        f"   -> Branch Gamma: +{gamma_info['added_count']} added, "
        f"-{gamma_info['deleted_count']} deleted via 'src/legacy' directory whiteout"
    )
    print("5. Conflict-checked materialization:")
    print(
        f"   -> Committed winning {commit_info['winner_branch']} "
        f"({commit_info['winner_committed_changes']} changes materialized)"
    )
    print(
        f"   -> Full commit of competing branch_beta rejected by ConflictError on: "
        f"{commit_info['competing_branch_full_commit_conflicts']}"
    )
    print(
        f"   -> Selective commit_to(paths=...) salvaged non-conflicting paths: "
        f"{commit_info['competing_branch_selective_salvage_added']}"
    )


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint for ``python -m lazy_cow_workspace``."""
    parser = argparse.ArgumentParser(
        prog="lazy_cow_workspace",
        description=(
            "Demonstrate zero-copy-on-mount virtual workspaces, O(1) branch forking, "
            "whiteout tombstones, three-state diffing, and conflict-checked commits."
        ),
    )
    parser.add_argument(
        "--files",
        type=int,
        default=200,
        help="Number of files in the synthetic repository (default: 200)",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Emit machine-readable JSON summary",
    )
    args = parser.parse_args(argv)

    report = run_demo(file_count=args.files)
    if args.json:
        json.dump(report, sys.stdout, indent=2)
        sys.stdout.write("\n")
    else:
        _print_human_report(report)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
