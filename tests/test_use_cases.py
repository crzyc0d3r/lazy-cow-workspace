"""Comprehensive unit tests for practical use cases and offline benchmarks."""

from __future__ import annotations

import copy
import io
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from benchmarks.bench_use_cases import _print_human_report, main as bench_main, run_benchmarks
from lazy_cow_workspace import MemorySource
from use_cases import (
    USE_CASE_REGISTRY,
    list_use_cases,
    optimistic_fleet_merger as uc3,
    run_all_use_cases,
    speculative_patch_tournament as uc1,
    staged_migration_rollback as uc2,
)
from use_cases.__main__ import main as uc_main


class TestSpeculativePatchTournament(unittest.TestCase):
    """End-to-end, oracle, baseline parity, edge-case, and validation tests for Use Case 1."""

    def test_end_to_end_tournament_lazy_io_sandbox_and_refinement(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            repo_dir = tmp_path / "repo"
            staging_dir = tmp_path / "staging"
            meta = uc1.populate_service_repo(repo_dir, file_count=120, seed=42)
            candidates, contracts = uc1.build_default_tournament_inputs(seed=42)

            report = uc1.run_speculative_patch_tournament(
                repo_dir,
                candidates,
                contracts,
                commit_target_dir=staging_dir,
                apply_winner=True,
            )

            # Zero upfront reads on mount and after O(1) forks.
            self.assertEqual(report["mount_read_count"], 0)
            self.assertEqual(report["mount_bytes_read"], 0)
            self.assertEqual(report["post_fork_read_count"], 0)
            self.assertEqual(report["post_fork_bytes_read"], 0)
            self.assertEqual(report["total_disk_reads"], 2)
            self.assertGreaterEqual(report["total_fingerprint_reads"], report["total_disk_reads"])
            self.assertLess(report["total_disk_reads"], meta["file_count"] // 20)
            self.assertTrue(report["base_workspace_clean"])

            # Verify exact per-candidate classifications and hand-verified scores.
            by_id = {ev["candidate_id"]: ev for ev in report["evaluations"]}
            self.assertEqual(by_id["cand_minimal_clean"]["status"], "PASSED")
            self.assertEqual(by_id["cand_minimal_clean"]["score"], 91.25)
            self.assertEqual(by_id["cand_minimal_clean"]["refinement_delta_count"], 2)
            self.assertEqual(by_id["cand_overbroad_bloated"]["status"], "PASSED")
            self.assertEqual(by_id["cand_overbroad_bloated"]["score"], 85.5)
            self.assertEqual(by_id["cand_wrong_math"]["status"], "FAILED_CONTRACT")
            self.assertEqual(by_id["cand_wrong_math"]["contracts_passed"], 1)
            self.assertEqual(by_id["cand_syntax_broken"]["status"], "FAILED_SYNTAX")
            self.assertTrue(by_id["cand_syntax_broken"]["syntax_errors"])
            self.assertEqual(by_id["cand_path_escape"]["status"], "QUARANTINED_SANDBOX")
            self.assertIsNotNone(by_id["cand_path_escape"]["sandbox_violation"])

            # Verify winning selection, refinement diff, and materialized files.
            self.assertEqual(report["winner_id"], "cand_minimal_clean")
            self.assertEqual(report["winner_score"], 91.25)
            self.assertEqual(
                report["refinement_delta_paths"],
                ["services/billing/CHANGELOG_PATCH.txt", "services/billing/pricing.py"],
            )
            self.assertTrue(report["committed"]["applied"])
            self.assertEqual(report["committed"]["total_changes"], 8)
            self.assertEqual(
                report["committed"]["added"],
                ["services/billing/CHANGELOG_PATCH.txt"],
            )
            self.assertEqual(
                report["committed"]["modified"],
                ["services/billing/pricing.py"],
            )
            self.assertEqual(len(report["committed"]["deleted"]), 6)

            # Confirm host staging directory received refined pricing helper and changelog.
            staged_pricing = (staging_dir / "services" / "billing" / "pricing.py").read_text("utf-8")
            self.assertIn("def effective_discount_amount", staged_pricing)
            self.assertTrue((staging_dir / "services" / "billing" / "CHANGELOG_PATCH.txt").is_file())
            # Confirm original host repo remained completely unmodified.
            orig_pricing = (repo_dir / "services" / "billing" / "pricing.py").read_text("utf-8")
            self.assertIn("tax_on_gross", orig_pricing)

    def test_cow_and_copytree_baseline_select_identical_winner_with_massive_io_savings(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            repo_dir = tmp_path / "repo"
            cow_out_dir = tmp_path / "cow_out"
            base_out_dir = tmp_path / "base_out"
            uc1.populate_service_repo(repo_dir, file_count=80, seed=11)
            candidates, contracts = uc1.build_default_tournament_inputs(seed=11)

            cow_res = uc1.run_speculative_patch_tournament(
                repo_dir,
                candidates,
                contracts,
                commit_target_dir=cow_out_dir,
                apply_winner=True,
            )
            base_res = uc1.run_copytree_tournament_baseline(
                repo_dir,
                candidates,
                contracts,
                commit_target_dir=base_out_dir,
                apply_winner=True,
            )

            self.assertEqual(cow_res["winner_id"], base_res["winner_id"])
            self.assertEqual(cow_res["winner_score"], base_res["winner_score"])
            self.assertEqual(
                {e["candidate_id"]: e["status"] for e in cow_res["evaluations"]},
                {e["candidate_id"]: e["status"] for e in base_res["evaluations"]},
            )
            self.assertEqual(cow_res["total_disk_reads"], 2)
            self.assertGreaterEqual(base_res["files_copied_on_disk"], 400)
            self.assertEqual(
                (cow_out_dir / "services" / "billing" / "pricing.py").read_bytes(),
                (base_out_dir / "services" / "billing" / "pricing.py").read_bytes(),
            )

    def test_generator_inputs_all_failing_candidates_and_forbidden_policy_detection(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            repo_dir = Path(tmp) / "repo"
            uc1.populate_service_repo(repo_dir, file_count=20, seed=7)
            bad_cands = (
                c
                for c in (
                    uc1.PatchCandidate(
                        candidate_id="cand_uses_os",
                        strategy="forbidden_import",
                        operations=(
                            uc1.PatchOperation(
                                "write",
                                "services/billing/pricing.py",
                                "import os\ndef compute_invoice_total(a, b, c=0.08): return 0\n",
                            ),
                        ),
                    ),
                    uc1.PatchCandidate(
                        candidate_id="cand_uses_eval",
                        strategy="forbidden_call",
                        operations=(
                            uc1.PatchOperation(
                                "write",
                                "services/billing/pricing.py",
                                "def compute_invoice_total(a, b, c=0.08): return eval('97.2')\n",
                            ),
                        ),
                    ),
                    uc1.PatchCandidate(
                        candidate_id="cand_remove_missing",
                        strategy="bad_delete",
                        operations=(uc1.PatchOperation("remove", "services/does_not_exist.py"),),
                    ),
                )
            )
            contracts = (
                c
                for c in (
                    uc1.ContractCheck(
                        name="basic",
                        module_path="services/billing/pricing.py",
                        function_name="compute_invoice_total",
                        args=(100.0, 0.10, 0.08),
                        expected=97.20,
                    ),
                )
            )
            report = uc1.run_speculative_patch_tournament(
                repo_dir, bad_cands, contracts, apply_winner=False
            )
            self.assertIsNone(report["winner_id"])
            self.assertEqual(report["candidates_passed"], 0)
            by_id = {e["candidate_id"]: e for e in report["evaluations"]}
            self.assertEqual(by_id["cand_uses_os"]["status"], "FAILED_POLICY")
            self.assertEqual(by_id["cand_uses_eval"]["status"], "FAILED_POLICY")
            self.assertTrue(any("eval" in msg for msg in by_id["cand_uses_eval"]["policy_violations"]))
            self.assertEqual(by_id["cand_remove_missing"]["status"], "FAILED_APPLY")

    def test_baseline_candidate_id_containment_dir_read_parity_and_bool_contract(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            repo_dir = tmp_path / "repo"
            uc1.populate_service_repo(repo_dir, file_count=20, seed=5)
            special_cands = (
                uc1.PatchCandidate(
                    candidate_id="../escaped_baseline_dir",
                    strategy="traversal_id",
                    read_targets=("services",),  # Directory path must behave identically in CoW & baseline.
                    operations=(
                        uc1.PatchOperation(
                            "write",
                            "services/billing/pricing.py",
                            "def compute_invoice_total(a, b, c=0.08): return 1\n",
                        ),
                    ),
                ),
                uc1.PatchCandidate(
                    candidate_id="cand:1",
                    strategy="colon_id_bool_return",
                    operations=(
                        uc1.PatchOperation(
                            "write",
                            "services/billing/pricing.py",
                            "def compute_invoice_total(a, b, c=0.08): return True\n",
                        ),
                    ),
                ),
            )
            contracts = (
                uc1.ContractCheck(
                    name="expect_int_one",
                    module_path="services/billing/pricing.py",
                    function_name="compute_invoice_total",
                    args=(10.0, 0.0, 0.0),
                    expected=1,
                ),
            )
            cow_res = uc1.run_speculative_patch_tournament(
                repo_dir, special_cands, contracts, apply_winner=False
            )
            base_res = uc1.run_copytree_tournament_baseline(
                repo_dir, special_cands, contracts, apply_winner=False
            )
            self.assertEqual(cow_res["winner_id"], "../escaped_baseline_dir")
            self.assertEqual(base_res["winner_id"], cow_res["winner_id"])
            cow_by_id = {e["candidate_id"]: e for e in cow_res["evaluations"]}
            base_by_id = {e["candidate_id"]: e for e in base_res["evaluations"]}
            # Bool True must NOT satisfy integer expected=1.
            self.assertEqual(cow_by_id["cand:1"]["status"], "FAILED_CONTRACT")
            self.assertEqual(base_by_id["cand:1"]["status"], "FAILED_CONTRACT")
            self.assertFalse((Path(tempfile.gettempdir()) / "escaped_baseline_dir").exists())

    def test_mutable_contract_args_isolation_write_under_file_refinement_fallback_and_dir_to_file_commit(
        self,
    ) -> None:
        # 1. Mutable ContractCheck.args must NOT leak mutations across candidates or to caller.
        with tempfile.TemporaryDirectory() as tmp:
            repo_dir = Path(tmp) / "repo"
            uc1.populate_service_repo(repo_dir, file_count=20, seed=13)
            shared_list = [10, 20, 30]
            mut_cands = (
                uc1.PatchCandidate(
                    candidate_id="cand_mutator_bad",
                    strategy="mutates_arg",
                    operations=(
                        uc1.PatchOperation(
                            "write",
                            "services/billing/pricing.py",
                            "def sum_items(xs):\n    xs.append(999)\n    return sum(xs)\n",
                        ),
                    ),
                ),
                uc1.PatchCandidate(
                    candidate_id="cand_pure_good",
                    strategy="pure_sum",
                    operations=(
                        uc1.PatchOperation(
                            "write",
                            "services/billing/pricing.py",
                            "def sum_items(xs):\n    return sum(xs)\n",
                        ),
                    ),
                    # Bad refinement breaking the contract must fall back to pre-refinement winner.
                    refinement_operations=(
                        uc1.PatchOperation(
                            "write",
                            "services/billing/pricing.py",
                            "def sum_items(xs):\n    return -1\n",
                        ),
                    ),
                ),
            )
            mut_contracts = (
                uc1.ContractCheck(
                    name="sum_items_contract",
                    module_path="services/billing/pricing.py",
                    function_name="sum_items",
                    args=(shared_list,),
                    expected=60,
                ),
            )
            cow_out = Path(tmp) / "cow_out"
            base_out = Path(tmp) / "base_out"
            cow_r = uc1.run_speculative_patch_tournament(
                repo_dir, mut_cands, mut_contracts, commit_target_dir=cow_out, apply_winner=True
            )
            base_r = uc1.run_copytree_tournament_baseline(
                repo_dir, mut_cands, mut_contracts, commit_target_dir=base_out, apply_winner=True
            )
            self.assertEqual(shared_list, [10, 20, 30])
            self.assertEqual(cow_r["winner_id"], "cand_pure_good")
            self.assertEqual(base_r["winner_id"], "cand_pure_good")
            self.assertEqual(cow_r["refinement_delta_paths"], [])
            self.assertIn("return sum(xs)", (cow_out / "services" / "billing" / "pricing.py").read_text("utf-8"))
            self.assertIn("return sum(xs)", (base_out / "services" / "billing" / "pricing.py").read_text("utf-8"))

        # 2. Write-under-file candidate/refinement & dir-to-file winner in-place commit parity.
        with tempfile.TemporaryDirectory() as tmp:
            repo_cow = Path(tmp) / "repo_cow"
            repo_base = Path(tmp) / "repo_base"
            uc1.populate_service_repo(repo_cow, file_count=20, seed=17)
            uc1.populate_service_repo(repo_base, file_count=20, seed=17)
            edge_cands = (
                uc1.PatchCandidate(
                    candidate_id="cand_write_under_file",
                    strategy="bad_ancestor",
                    operations=(
                        uc1.PatchOperation("write", "services/billing/pricing.py/sub.py", "X = 1\n"),
                    ),
                ),
                uc1.PatchCandidate(
                    candidate_id="cand_dir_to_file_winner",
                    strategy="dir_to_file_with_bad_refine",
                    operations=(
                        uc1.PatchOperation("remove", "services/legacy_v1"),
                        uc1.PatchOperation("write", "services/legacy_v1", "RETIRED = True\n"),
                        uc1.PatchOperation(
                            "write",
                            "services/billing/pricing.py",
                            "def compute_invoice_total(a, b, c=0.08):\n    return 97.2\n",
                        ),
                    ),
                    refinement_operations=(
                        uc1.PatchOperation("write", "services/billing/limits.py/bad.py", "BROKEN = 1\n"),
                    ),
                ),
            )
            edge_contracts = (
                uc1.ContractCheck(
                    name="fixed_val",
                    module_path="services/billing/pricing.py",
                    function_name="compute_invoice_total",
                    args=(100.0, 0.1, 0.08),
                    expected=97.2,
                ),
            )
            c_res = uc1.run_speculative_patch_tournament(
                repo_cow, edge_cands, edge_contracts, commit_target_dir=repo_cow, apply_winner=True
            )
            b_res = uc1.run_copytree_tournament_baseline(
                repo_base, edge_cands, edge_contracts, commit_target_dir=repo_base, apply_winner=True
            )
            self.assertEqual(c_res["winner_id"], "cand_dir_to_file_winner")
            self.assertEqual(b_res["winner_id"], "cand_dir_to_file_winner")
            self.assertEqual(
                {e["candidate_id"]: e["status"] for e in c_res["evaluations"]},
                {e["candidate_id"]: e["status"] for e in b_res["evaluations"]},
            )
            self.assertTrue((repo_cow / "services" / "legacy_v1").is_file())
            self.assertTrue((repo_base / "services" / "legacy_v1").is_file())
            self.assertEqual(
                (repo_cow / "services" / "legacy_v1").read_text("utf-8"),
                (repo_base / "services" / "legacy_v1").read_text("utf-8"),
            )

    def test_strict_validation_rejects_malformed_and_bool_inputs(self) -> None:
        with self.assertRaises(TypeError):
            uc1.run_use_case(seed=True)
        with self.assertRaises(TypeError):
            uc1.run_use_case(file_count=False)
        with self.assertRaises(ValueError):
            uc1.run_use_case(file_count=5)
        with self.assertRaises(ValueError):
            uc1.PatchOperation("invalid", "a.py", "x")  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            uc1.PatchOperation("write", "a.py", None)
        with self.assertRaises(ValueError):
            uc1.PatchOperation("remove", "a.py", "unexpected")
        with self.assertRaises(ValueError):
            uc1.PatchCandidate("   ", "strat", (uc1.PatchOperation("write", "a.py", "x"),))
        with self.assertRaises(ValueError):
            uc1.PatchCandidate("c1", "strat", ())
        with self.assertRaises(TypeError):
            uc1.run_speculative_patch_tournament(".", "not-a-list", ())  # type: ignore[arg-type]

        cand = uc1.PatchCandidate("dup", "s", (uc1.PatchOperation("write", "a.py", "x"),))
        chk = uc1.ContractCheck("k", "a.py", "f")
        with self.assertRaises(ValueError):
            uc1.run_speculative_patch_tournament(".", [cand, cand], [chk])
        with self.assertRaises(ValueError):
            uc1.run_speculative_patch_tournament(".", [cand], [])


class TestStagedMigrationRollback(unittest.TestCase):
    """End-to-end, rollback, whiteout, SnapshotSource, and baseline parity tests for Use Case 2."""

    def test_end_to_end_staged_migration_rollback_snapshot_and_selective_commit(self) -> None:
        files = uc2.build_migration_repository_files(file_count=120, seed=42)
        stages = uc2.build_default_migration_stages()
        source = MemorySource(files)

        with tempfile.TemporaryDirectory() as tmp:
            target = Path(tmp) / "prod"
            for rel, content in sorted(files.items()):
                if rel.startswith(("config/", "services/v1_api/", "services/core/")):
                    dest = target.joinpath(*rel.split("/"))
                    dest.parent.mkdir(parents=True, exist_ok=True)
                    dest.write_text(content, encoding="utf-8", newline="\n")

            report = uc2.run_staged_migration_rollback(
                source,
                stages,
                approved_commit_prefixes=("config", "services"),
                commit_target_dir=target,
            )

            self.assertTrue(report["completed"])
            self.assertEqual(report["stages_requested"], 3)
            self.assertEqual(report["rollbacks_triggered"], 1)
            self.assertEqual(report["checkpoints_captured"], 4)

            # Audit stage 1: file->dir replacement + scratch write/revert collapsed to zero delta.
            audits = report["stage_audits"]
            self.assertEqual(len(audits), 4)  # stage 1, stage 2 primary (fail), stage 2 recovery, stage 3
            s1 = audits[0]
            self.assertTrue(s1["passed"])
            self.assertEqual(s1["deleted"], ["config/routes.json"])
            self.assertEqual(
                s1["added"],
                ["config/routes/billing.json", "config/routes/orders.json", "services/v2_api/router.py"],
            )
            self.assertEqual(s1["modified"], [])  # scratch write+revert collapsed cleanly!

            # Audit stage 2: primary fails both forbidden prefix & invalid JSON, rolls back to stage 1.
            s2_fail = audits[1]
            self.assertFalse(s2_fail["passed"])
            self.assertEqual(s2_fail["attempt"], "primary")
            self.assertEqual(s2_fail["rolled_back_to_checkpoint"], "stage_1_shard_routes_and_v2")
            self.assertGreaterEqual(len(s2_fail["violations"]), 2)

            s2_rec = audits[2]
            self.assertTrue(s2_rec["passed"])
            self.assertEqual(s2_rec["attempt"], "rollback_recovery")
            self.assertEqual(s2_rec["added"], ["services/v1_api/README.md"])
            self.assertEqual(s2_rec["modified"], ["services/core/settings.py"])
            self.assertEqual(len(s2_rec["deleted"]), 11)

            # Audit stage 3: dir->file replacement after individual child removals reports all deltas.
            s3 = audits[3]
            self.assertTrue(s3["passed"])
            self.assertEqual(s3["added"], ["config/legacy_flags", "experimental/canary_toggle.json"])
            self.assertEqual(
                s3["deleted"],
                ["config/legacy_flags/flag_alpha.json", "config/legacy_flags/flag_beta.json"],
            )

            # SnapshotSource zero-copy mount & bidirectional post-mutation isolation verified.
            snap = report["snapshot_verification"]
            self.assertEqual(snap["golden_checkpoint_label"], "stage_1_shard_routes_and_v2")
            self.assertEqual(snap["snapshot_mount_reads"], 0)
            self.assertTrue(snap["snapshot_matches_checkpoint"])
            self.assertTrue(snap["snapshot_isolated_from_later_stages"])
            self.assertIn("services/core/settings.py", snap["verified_diverged_paths"])
            self.assertIn("services/v1_api/endpoint_00.py", snap["verified_diverged_paths"])
            self.assertIn("config/legacy_flags", snap["verified_diverged_paths"])

            # Selective commit materialized config + services but withheld experimental/.
            sel = report["selective_commit"]
            self.assertTrue(sel["applied"])
            self.assertEqual(sel["total_committed"], 20)
            self.assertEqual(sel["deferred_paths"], ["experimental/canary_toggle.json"])
            self.assertFalse((target / "experimental" / "canary_toggle.json").exists())
            self.assertTrue((target / "config" / "legacy_flags").is_file())
            self.assertTrue((target / "config" / "routes" / "billing.json").is_file())
            self.assertTrue((target / "services" / "v1_api" / "README.md").is_file())
            self.assertFalse((target / "services" / "v1_api" / "legacy_auth.py").exists())
            # Ensure broken JSON from failed stage 2 primary never contaminated orders.json!
            orders_parsed = json.loads((target / "config" / "routes" / "orders.json").read_text("utf-8"))
            self.assertEqual(orders_parsed["prefix"], "/v2/orders")

    def test_cow_matches_full_copy_migration_baseline_exactly(self) -> None:
        files = uc2.build_migration_repository_files(file_count=150, seed=19)
        stages = uc2.build_default_migration_stages()

        cow_res = uc2.run_staged_migration_rollback(MemorySource(files), stages)
        base_res = uc2.run_full_copy_migration_baseline(files, stages)

        self.assertEqual(cow_res["completed"], base_res["completed"])
        self.assertEqual(cow_res["checkpoints_captured"], base_res["checkpoints_captured"])
        self.assertEqual(cow_res["rollbacks_triggered"], base_res["rollbacks_triggered"])
        self.assertEqual(cow_res["final_checkpoint_label"], base_res["final_checkpoint_label"])
        self.assertEqual(cow_res["cumulative_changes"]["total"], base_res["cumulative_total_changes"])
        self.assertEqual(
            [a["total_stage_changes"] for a in cow_res["stage_audits"]],
            base_res["stage_change_counts"],
        )

    def test_abort_when_failed_stage_has_no_fallback_and_validation(self) -> None:
        src = MemorySource({"a.json": '{"ok": true}\n'})
        stage_no_fb = uc2.MigrationStage(
            stage_id="broken_only",
            description="Write invalid JSON with no fallback.",
            operations=(uc2.MigrationOp("write", "a.json", "{bad json"),),
            fallback_operations=None,
        )
        res = uc2.run_staged_migration_rollback(src, (s for s in (stage_no_fb,)))
        self.assertFalse(res["completed"])
        self.assertEqual(res["rollbacks_triggered"], 1)
        self.assertEqual(res["cumulative_changes"]["total"], 0)
        # No golden snapshot was created on Stage-0 abort: booleans must NOT default to True.
        self.assertIsNone(res["snapshot_verification"]["golden_checkpoint_label"])
        self.assertFalse(res["snapshot_verification"]["snapshot_matches_checkpoint"])
        self.assertFalse(res["snapshot_verification"]["snapshot_isolated_from_later_stages"])

        # Checkpoint labels matching 'initial' or '<prev>_recovered' must not collide.
        s_init = uc2.MigrationStage(
            stage_id="initial",
            description="Primary remove-missing error triggers fallback recovery.",
            operations=(uc2.MigrationOp("remove", "missing.txt"),),
            fallback_operations=(uc2.MigrationOp("write", "a.json", '{"ok": 2}\n'),),
            required_paths=("a.json",),
        )
        s_rec_name = uc2.MigrationStage(
            stage_id="initial_recovered",
            description="Stage named identically to prior recovery label.",
            operations=(uc2.MigrationOp("write", "b.json", '{"b": 1}\n'),),
            required_paths=("b.json",),
        )
        col_cow = uc2.run_staged_migration_rollback(MemorySource({"a.json": '{"ok": 1}\n'}), [s_init, s_rec_name])
        col_base = uc2.run_full_copy_migration_baseline({"a.json": '{"ok": 1}\n'}, [s_init, s_rec_name])
        self.assertTrue(col_cow["completed"])
        self.assertEqual(col_cow["checkpoints_captured"], 3)
        self.assertEqual(col_base["checkpoints_captured"], 3)
        self.assertEqual(col_cow["rollbacks_triggered"], 1)
        self.assertEqual(col_base["rollbacks_triggered"], 1)

        # Repositories pre-containing 'canary_only' (file) or 'canary_only/probe.txt' must not collide.
        for extra in ({"canary_only": "plain file\n"}, {"canary_only/probe.txt": "preexisting\n"}):
            pre_files = {"a.json": '{"v": 1}\n', **extra}
            st_one = uc2.MigrationStage(
                stage_id="s1",
                description="Update a.json",
                operations=(uc2.MigrationOp("write", "a.json", '{"v": 2}\n'),),
                required_paths=("a.json",),
            )
            st_two = uc2.MigrationStage(
                stage_id="s2",
                description="Mutate a.json again",
                operations=(uc2.MigrationOp("write", "a.json", '{"v": 3}\n'),),
                required_paths=("a.json",),
            )
            out = uc2.run_staged_migration_rollback(MemorySource(pre_files), [st_one, st_two])
            self.assertTrue(out["completed"])
            self.assertTrue(out["snapshot_verification"]["snapshot_matches_checkpoint"])
            self.assertTrue(out["snapshot_verification"]["snapshot_isolated_from_later_stages"])

        with self.assertRaises(TypeError):
            uc2.run_staged_migration_rollback("not_a_source", [stage_no_fb])  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            uc2.run_use_case(seed=True)
        with self.assertRaises(ValueError):
            uc2.run_use_case(file_count=10)
        with self.assertRaises(ValueError):
            uc2.run_staged_migration_rollback(src, [])
        with self.assertRaises(ValueError):
            uc2.run_staged_migration_rollback(src, [stage_no_fb, stage_no_fb])
        with self.assertRaises(TypeError):
            uc2.MigrationStage("s1", "d", (uc2.MigrationOp("write", "a.txt", "1"),), max_changed_files=True)


class TestOptimisticFleetMerger(unittest.TestCase):
    """End-to-end conflict detection, read-dependency gating, salvage, and blind baseline tests."""

    def test_fleet_merger_catches_write_and_read_conflicts_and_beats_blind_baseline(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            cow_repo = tmp_path / "cow_repo"
            blind_repo = tmp_path / "blind_repo"
            uc3.populate_fleet_repo(cow_repo, file_count=100, seed=42)
            uc3.populate_fleet_repo(blind_repo, file_count=100, seed=42)
            agents, exts = uc3.build_default_fleet_plan(seed=42)

            cow = uc3.run_optimistic_fleet_merger(cow_repo, agents, exts)
            blind = uc3.run_blind_fleet_baseline(blind_repo, agents, exts)

            self.assertEqual(cow["mount_read_count"], 0)
            self.assertEqual(cow["post_fork_read_count"], 0)
            self.assertEqual(cow["total_disk_reads"], 3)
            self.assertGreaterEqual(cow["total_fingerprint_reads"], cow["total_disk_reads"])
            self.assertTrue(cow["all_atomic_preflight_verified"])

            # Verify exact triage dispositions across all 6 agents.
            by_id = {o["agent_id"]: o for o in cow["outcomes"]}
            self.assertEqual(by_id["agent_1_security_hotfix"]["disposition"], "COMMITTED_FULL")
            self.assertEqual(by_id["agent_2_auth_metrics"]["disposition"], "SALVAGED_PARTIAL")
            self.assertEqual(
                by_id["agent_2_auth_metrics"]["committed_paths"],
                ["services/metrics/auth_counters.py"],
            )
            self.assertEqual(
                by_id["agent_2_auth_metrics"]["conflicted_paths"],
                ["services/gateway/auth.py"],
            )
            self.assertEqual(by_id["agent_3_sdk_codegen"]["disposition"], "REJECTED_READ_DEPENDENCY")
            self.assertEqual(
                by_id["agent_3_sdk_codegen"]["read_dependency_conflicts"],
                ["contracts/api_schema.json"],
            )
            self.assertEqual(by_id["agent_4_docs_sync"]["disposition"], "COMMITTED_FULL")
            self.assertEqual(by_id["agent_5_stale_hotfix_dup"]["disposition"], "REJECTED_ALL_CONFLICTED")
            self.assertEqual(by_id["agent_6_deadcode_prune"]["disposition"], "COMMITTED_FULL")

            # Verify safety metrics: CoW has 0 corruptions while blind baseline corrupts disk.
            self.assertEqual(cow["conflicts_caught"], 3)
            self.assertEqual(cow["silent_overwrites"], 0)
            self.assertEqual(cow["stale_dependency_commits"], 0)
            self.assertEqual(blind["conflicts_caught"], 0)
            self.assertEqual(blind["silent_overwrites"], 2)
            self.assertEqual(blind["stale_dependency_commits"], 1)

            # Confirm on-disk integrity on CoW repo vs corruption on blind repo.
            cow_auth = (cow_repo / "services" / "gateway" / "auth.py").read_text("utf-8")
            blind_auth = (blind_repo / "services" / "gateway" / "auth.py").read_text("utf-8")
            self.assertIn("ALLOW_LEGACY_TOKENS = False", cow_auth)
            self.assertNotIn("ALLOW_LEGACY_TOKENS = False", blind_auth)
            self.assertFalse((cow_repo / "clients" / "python_sdk.py").exists())
            self.assertTrue((blind_repo / "clients" / "python_sdk.py").is_file())
            self.assertTrue((cow_repo / "services" / "metrics" / "auth_counters.py").is_file())
            self.assertFalse((cow_repo / "services" / "deprecated_batch").exists())

    def test_generator_inputs_and_strict_validation(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp) / "repo"
            uc3.populate_fleet_repo(repo, file_count=25, seed=3)
            gen_agents = (
                a
                for a in (
                    uc3.AgentWorkSpec("a_noop", priority=1),
                    uc3.AgentWorkSpec("a_writer", priority=2, writes=(("docs/new.md", "hi\n"),)),
                )
            )
            res = uc3.run_optimistic_fleet_merger(repo, gen_agents, (e for e in ()))
            self.assertEqual(res["agents_total"], 2)
            self.assertEqual(res["outcomes"][0]["disposition"], "NO_CHANGES")
            self.assertEqual(res["outcomes"][1]["disposition"], "COMMITTED_FULL")

        # Structural competing dir-vs-file, absent read-dep creation, and external dir deletion.
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp) / "repo_struct"
            uc3.populate_fleet_repo(repo, file_count=25, seed=9)
            struct_agents = (
                uc3.AgentWorkSpec("ag1_dir", priority=1, writes=(("newpkg/core.py", "X = 1\n"),)),
                uc3.AgentWorkSpec(
                    "ag2_file_clash",
                    priority=2,
                    writes=(("newpkg", "file clash\n"), ("docs/safe_from_ag2.md", "ok\n")),
                ),
                uc3.AgentWorkSpec(
                    "ag3_absent_dep",
                    priority=3,
                    read_dependencies=("config/override.json",),
                    writes=(("out/from_default.txt", "default\n"),),
                ),
            )
            struct_exts = (
                uc3.ExternalMutation(2, "config/override.json", "write", '{"override": true}\n'),
            )
            s_res = uc3.run_optimistic_fleet_merger(repo, struct_agents, struct_exts)
            by_id = {o["agent_id"]: o for o in s_res["outcomes"]}
            self.assertEqual(by_id["ag1_dir"]["disposition"], "COMMITTED_FULL")
            self.assertEqual(by_id["ag2_file_clash"]["disposition"], "SALVAGED_PARTIAL")
            self.assertEqual(by_id["ag2_file_clash"]["committed_paths"], ["docs/safe_from_ag2.md"])
            self.assertTrue((repo / "newpkg" / "core.py").is_file())
            self.assertEqual(by_id["ag3_absent_dep"]["disposition"], "REJECTED_READ_DEPENDENCY")
            self.assertFalse((repo / "out" / "from_default.txt").exists())
            self.assertEqual(s_res["silent_overwrites"], 0)
            self.assertEqual(s_res["stale_dependency_commits"], 0)

        # Blind baseline expands external directory deletions into mutated_paths.
        with tempfile.TemporaryDirectory() as tmp:
            repo_b = Path(tmp) / "repo_ext_dir"
            uc3.populate_fleet_repo(repo_b, file_count=25, seed=9)
            dep_agents = (
                uc3.AgentWorkSpec(
                    "ag_reader",
                    priority=1,
                    read_dependencies=("services/deprecated_batch/job_00.py",),
                    writes=(("out/derived.py", "V = 1\n"),),
                ),
            )
            dir_ext = (uc3.ExternalMutation(0, "services/deprecated_batch", "delete"),)
            b_res = uc3.run_blind_fleet_baseline(repo_b, dep_agents, dir_ext)
            self.assertEqual(b_res["stale_dependency_commits"], 1)

        # Mid-flight external creation inside a whiteout-deleted directory raises ConflictError & preserves file.
        with tempfile.TemporaryDirectory() as tmp:
            repo_w = Path(tmp) / "repo_whiteout_race"
            repo_wb = Path(tmp) / "repo_whiteout_blind"
            uc3.populate_fleet_repo(repo_w, file_count=25, seed=11)
            uc3.populate_fleet_repo(repo_wb, file_count=25, seed=11)
            race_agents = (
                uc3.AgentWorkSpec("ag_prune", priority=1, deletes=("services/deprecated_batch",)),
            )
            race_exts = (
                uc3.ExternalMutation(
                    0, "services/deprecated_batch/critical_new_job.py", "write", "KEEP = True\n"
                ),
                uc3.ExternalMutation(5, "docs/after_all.md", "write", "trailing\n"),
            )
            w_cow = uc3.run_optimistic_fleet_merger(repo_w, race_agents, race_exts)
            w_blind = uc3.run_blind_fleet_baseline(repo_wb, race_agents, race_exts)
            self.assertEqual(w_cow["conflicts_caught"], 1)
            self.assertEqual(w_cow["silent_overwrites"], 0)
            self.assertTrue((repo_w / "services" / "deprecated_batch" / "critical_new_job.py").is_file())
            self.assertTrue((repo_w / "docs" / "after_all.md").is_file())
            self.assertGreaterEqual(w_blind["silent_overwrites"], 1)
            self.assertFalse((repo_wb / "services" / "deprecated_batch" / "critical_new_job.py").exists())
            self.assertTrue((repo_wb / "docs" / "after_all.md").is_file())

        with self.assertRaises(TypeError):
            uc3.run_use_case(seed=False)
        with self.assertRaises(ValueError):
            uc3.run_use_case(file_count=5)
        with self.assertRaises(TypeError):
            uc3.AgentWorkSpec("a", priority=True)
        with self.assertRaises(ValueError):
            uc3.AgentWorkSpec("   ", priority=1)
        with self.assertRaises(TypeError):
            uc3.AgentWorkSpec("a", priority=1, writes="bad")  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            uc3.ExternalMutation(-1, "a.txt", "write", "x")
        with self.assertRaises(ValueError):
            uc3.run_optimistic_fleet_merger(".", [])
        dup = uc3.AgentWorkSpec("dup", priority=1)
        with self.assertRaises(ValueError):
            uc3.run_optimistic_fleet_merger(".", [dup, dup])


class TestUseCasesPackageAndBenchmarks(unittest.TestCase):
    """Determinism, isolation, CLI, ASCII/cp437 safety, and benchmark schema tests."""

    def test_determinism_defensive_isolation_and_cli_modes(self) -> None:
        meta = list_use_cases()
        self.assertEqual(len(meta), 3)
        self.assertEqual(
            [m["slug"] for m in meta],
            [
                "speculative_patch_tournament",
                "staged_migration_rollback",
                "optimistic_fleet_merger",
            ],
        )

        run1 = run_all_use_cases(seed=42)
        run1_snapshot = copy.deepcopy(run1)
        # Mutate returned dict heavily to confirm no shared mutable state leaks into next call.
        run1["use_cases"][0]["metrics"]["winner_id"] = "MUTATED"
        run1["use_cases"].clear()

        run2 = run_all_use_cases(seed=42)
        self.assertEqual(run1_snapshot, run2)

        # CLI --json output validity + cp437/ASCII human output safety.
        buf_json = io.StringIO()
        with patch("sys.stdout", buf_json):
            rc = uc_main(["--json", "--seed", "42"])
        self.assertEqual(rc, 0)
        parsed = json.loads(buf_json.getvalue())
        self.assertEqual(parsed, run2)

        buf_text = io.StringIO()
        with patch("sys.stdout", buf_text):
            rc_text = uc_main(["--seed", "42"])
        self.assertEqual(rc_text, 0)
        buf_text.getvalue().encode("cp437")  # Must encode cleanly on Windows cp437 consoles.

        # Single-use-case selection & invalid input rejection.
        single = run_all_use_cases(seed=42, only="staged_migration_rollback")
        self.assertEqual(len(single["use_cases"]), 1)
        self.assertEqual(single["use_cases"][0]["slug"], "staged_migration_rollback")
        with self.assertRaises(ValueError):
            run_all_use_cases(seed=42, only="unknown_slug")
        with self.assertRaises(TypeError):
            run_all_use_cases(seed=True)

    def test_pythonhashseed_invariance_across_subprocesses(self) -> None:
        repo_root = Path(__file__).resolve().parent.parent
        outputs: list[str] = []
        for hseed in ("1", "42"):
            env = dict(os.environ)
            env["PYTHONHASHSEED"] = hseed
            env["PYTHONUTF8"] = "1"
            env["PYTHONDONTWRITEBYTECODE"] = "1"
            proc = subprocess.run(
                [sys.executable, "-B", "-m", "use_cases", "--json", "--seed", "42"],
                cwd=str(repo_root),
                env=env,
                capture_output=True,
                text=True,
                check=True,
            )
            outputs.append(proc.stdout)
        self.assertEqual(outputs[0], outputs[1])

    def test_benchmark_harness_schema_timings_and_cli(self) -> None:
        buf = io.StringIO()
        with patch("sys.stdout", buf):
            rc = bench_main(["--json", "--runs", "2", "--seed", "7"])
        self.assertEqual(rc, 0)
        payload = json.loads(buf.getvalue())
        self.assertEqual(payload["runs"], 2)
        self.assertEqual(payload["seed"], 7)

        benches = payload["benchmarks"]
        self.assertEqual(len(benches), 3)
        self.assertEqual(
            {b["slug"] for b in benches},
            set(USE_CASE_REGISTRY.keys()),
        )

        for entry in benches:
            for field in (
                "mean_ms",
                "p50_ms",
                "p95_ms",
                "ops_per_sec",
                "peak_memory_kb",
                "baseline_mean_ms",
                "baseline_peak_memory_kb",
            ):
                val = entry[field]
                self.assertIsInstance(val, (int, float))
                self.assertTrue(math.isfinite(val), f"{entry['slug']}.{field} not finite")
                self.assertGreater(val, 0.0, f"{entry['slug']}.{field} must be > 0")
            self.assertGreaterEqual(entry["p95_ms"], entry["p50_ms"])
            self.assertIsInstance(entry["quality_metrics"], dict)
            self.assertTrue(entry["quality_metrics"])

        by_slug = {b["slug"]: b for b in benches}
        self.assertGreaterEqual(
            by_slug["speculative_patch_tournament"]["quality_metrics"]["cow_fingerprint_reads"],
            by_slug["speculative_patch_tournament"]["quality_metrics"]["cow_body_reads"],
        )
        self.assertGreater(by_slug["staged_migration_rollback"]["memory_reduction_vs_baseline"], 1.0)
        self.assertTrue(by_slug["staged_migration_rollback"]["quality_metrics"]["snapshot_isolated"])
        self.assertGreaterEqual(
            by_slug["optimistic_fleet_merger"]["quality_metrics"]["cow_fingerprint_reads"],
            by_slug["optimistic_fleet_merger"]["quality_metrics"]["cow_body_reads"],
        )

        # Confirm deterministic quality_metrics repeat identically across calls.
        payload2 = run_benchmarks(runs=1, seed=7)
        self.assertEqual(
            [b["quality_metrics"] for b in payload["benchmarks"]],
            [b["quality_metrics"] for b in payload2["benchmarks"]],
        )

        # Human table output formatting must be cp437-safe; invalid --runs rejected.
        buf_human = io.StringIO()
        with patch("sys.stdout", buf_human):
            _print_human_report(payload2)
        self.assertIn("speculative_patch_tournament", buf_human.getvalue())
        buf_human.getvalue().encode("cp437")

        with self.assertRaises(TypeError):
            run_benchmarks(runs=True)
        with self.assertRaises(ValueError):
            run_benchmarks(runs=0)


if __name__ == "__main__":
    unittest.main()
