"""Unit and adversarial tests for lazy_cow_workspace."""

from __future__ import annotations

import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from lazy_cow_workspace import (
    ChangeKind,
    ConflictError,
    DirSource,
    FileChange,
    MemorySource,
    PathTraversalError,
    SnapshotSource,
    Workspace,
    normalize_vpath,
)
from lazy_cow_workspace.cli import main as cli_main, run_demo


class TestForkIsolationAndLayeredOverlays(unittest.TestCase):
    """1. Isolation across parallel forks and post-fork parent mutations."""

    def test_parallel_forks_and_post_fork_parent_mutations_are_isolated(self) -> None:
        source = MemorySource(
            {
                "README.md": "# Base Repo\n",
                "src/app.py": "VERSION = 1\n",
                "src/shared.py": "MODE = 'base'\n",
                "src/remove_me.py": "LEGACY = True\n",
            }
        )
        base = Workspace(source)
        base.write_text("src/pre_fork.py", "STAGE = 'from_base_before_fork'\n")

        # Fork two sibling branches from base after an initial overlay write.
        attempt_a = base.fork()
        attempt_b = base.fork()

        # Mutate parent AFTER fork(): must NOT leak into attempt_a or attempt_b.
        base.write_text("src/app.py", "VERSION = 999  # parent post-fork edit\n")
        base.write_text("src/pre_fork.py", "STAGE = 'mutated_in_parent_after_fork'\n")
        base.write_text("src/parent_only.py", "PARENT_SECRET = 1\n")
        base.remove("README.md")

        # Mutate attempt_a on overlapping paths (writes + deletes).
        attempt_a.write_text("src/app.py", "VERSION = 2  # attempt_a\n")
        attempt_a.write_text("src/shared.py", "MODE = 'attempt_a'\n")
        attempt_a.write_text("src/only_a.py", "A = True\n")
        attempt_a.remove("src/remove_me.py")

        # Fork a grandchild from attempt_a, then keep mutating attempt_a.
        grandchild_a1 = attempt_a.fork()
        attempt_a.write_text("src/app.py", "VERSION = 3  # attempt_a second edit\n")

        # Mutate attempt_b on overlapping paths with conflicting edits/deletes.
        attempt_b.remove("src/app.py")
        attempt_b.write_text("src/shared.py", "MODE = 'attempt_b'\n")
        attempt_b.write_text("src/remove_me.py", "LEGACY = False  # kept by b\n")
        attempt_b.write_text("src/only_b.py", "B = True\n")

        # Verify base state.
        self.assertFalse(base.exists("README.md"))
        self.assertEqual(base.read_text("src/app.py"), "VERSION = 999  # parent post-fork edit\n")
        self.assertEqual(
            base.read_text("src/pre_fork.py"),
            "STAGE = 'mutated_in_parent_after_fork'\n",
        )
        self.assertTrue(base.exists("src/parent_only.py"))
        self.assertFalse(base.exists("src/only_a.py"))
        self.assertFalse(base.exists("src/only_b.py"))

        # Verify attempt_a state (unaffected by parent post-fork edits or attempt_b).
        self.assertEqual(attempt_a.read_text("README.md"), "# Base Repo\n")
        self.assertEqual(attempt_a.read_text("src/app.py"), "VERSION = 3  # attempt_a second edit\n")
        self.assertEqual(attempt_a.read_text("src/pre_fork.py"), "STAGE = 'from_base_before_fork'\n")
        self.assertEqual(attempt_a.read_text("src/shared.py"), "MODE = 'attempt_a'\n")
        self.assertFalse(attempt_a.exists("src/remove_me.py"))
        self.assertFalse(attempt_a.exists("src/parent_only.py"))
        self.assertTrue(attempt_a.exists("src/only_a.py"))
        self.assertFalse(attempt_a.exists("src/only_b.py"))

        # Verify grandchild_a1 froze attempt_a's earlier state at fork time.
        self.assertEqual(grandchild_a1.read_text("src/app.py"), "VERSION = 2  # attempt_a\n")
        self.assertFalse(grandchild_a1.exists("src/remove_me.py"))

        # Verify attempt_b state.
        self.assertEqual(attempt_b.read_text("README.md"), "# Base Repo\n")
        self.assertFalse(attempt_b.exists("src/app.py"))
        with self.assertRaises(FileNotFoundError):
            attempt_b.read_text("src/app.py")
        self.assertEqual(attempt_b.read_text("src/pre_fork.py"), "STAGE = 'from_base_before_fork'\n")
        self.assertEqual(attempt_b.read_text("src/shared.py"), "MODE = 'attempt_b'\n")
        self.assertEqual(attempt_b.read_text("src/remove_me.py"), "LEGACY = False  # kept by b\n")
        self.assertFalse(attempt_b.exists("src/parent_only.py"))
        self.assertFalse(attempt_b.exists("src/only_a.py"))
        self.assertTrue(attempt_b.exists("src/only_b.py"))

    def test_checkpoint_immutability_and_snapshot_source_composition(self) -> None:
        base = Workspace.from_dict({"a.txt": "v1", "dir/b.txt": "v1"})
        base.write_text("a.txt", "v2")
        cp = base.checkpoint(label="milestone-1")

        # Further mutations to base do not alter checkpoint or SnapshotSource(cp).
        base.write_text("a.txt", "v3")
        base.remove("dir/b.txt")

        self.assertEqual(cp.label, "milestone-1")
        self.assertEqual(cp.read_text("a.txt"), "v2")
        self.assertEqual(cp.read_text("dir/b.txt"), "v1")

        snap_src = SnapshotSource(cp)
        self.assertEqual(snap_src.read_count, 0)
        layered_ws = Workspace(snap_src)
        self.assertEqual(snap_src.read_count, 0)
        self.assertEqual(layered_ws.read_text("a.txt"), "v2")
        self.assertEqual(snap_src.read_count, 1)


class TestLazyMountAndO1ForkInstrumentation(unittest.TestCase):
    """2. O(1) fork and zero-upfront-read lazy DirSource instrumentation."""

    def test_200_file_mount_and_10_forks_read_zero_file_bodies_until_read(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for idx in range(200):
                sub = root / f"pkg_{idx % 10}" / f"file_{idx:03d}.py"
                sub.parent.mkdir(parents=True, exist_ok=True)
                sub.write_text(f"VALUE = {idx}\n", encoding="utf-8", newline="\n")

            source = DirSource(root)
            self.assertEqual(source.read_count, 0)
            self.assertEqual(source.bytes_read, 0)
            self.assertEqual(source.list_count, 0)
            self.assertEqual(source.stat_count, 0)

            ws = Workspace(source)
            self.assertEqual(source.read_count, 0)
            self.assertEqual(source.bytes_read, 0)

            branches = [ws.fork() for _ in range(10)]
            self.assertEqual(len(branches), 10)
            self.assertEqual(source.read_count, 0)
            self.assertEqual(source.bytes_read, 0)
            self.assertEqual(source.list_count, 0)
            self.assertEqual(source.stat_count, 0)

            # Writing a new file or checking existence still reads 0 file bodies via read_bytes.
            branches[0].write_text("pkg_0/new_helper.py", "HELPER = 1\n")
            self.assertTrue(branches[1].exists("pkg_0/file_000.py"))
            self.assertEqual(source.read_count, 0)
            self.assertEqual(source.bytes_read, 0)

            # Explicit read_text triggers lazy loading of ONLY that single file.
            text_0 = branches[2].read_text("pkg_0/file_000.py")
            self.assertEqual(text_0, "VALUE = 0\n")
            self.assertEqual(source.read_count, 1)
            self.assertGreater(source.bytes_read, 0)

            # Reading the same unmodified base file from another branch reuses cached bytes.
            self.assertEqual(branches[3].read_text("pkg_0/file_000.py"), "VALUE = 0\n")
            self.assertEqual(source.read_count, 1)

            # Reading a second distinct file increments read_count to 2.
            self.assertEqual(branches[4].read_text("pkg_7/file_157.py"), "VALUE = 157\n")
            self.assertEqual(source.read_count, 2)

            # Lazy directory listing walks metadata without reading the remaining 198 file bodies.
            listed = branches[0].list_files()
            self.assertEqual(len(listed), 201)
            self.assertEqual(source.read_count, 2)
            self.assertGreaterEqual(source.list_count, 1)


class TestWhiteoutsAndDeltaSimplification(unittest.TestCase):
    """3. Whiteout tombstones, directory prefix deletions, and delta simplification."""

    def test_whiteout_deletion_and_noop_delta_simplification(self) -> None:
        ws = Workspace.from_dict(
            {
                "keep.txt": "keep",
                "delete_me.txt": "gone",
                "revert_me.txt": "original-bytes",
                "recreate_me.txt": "same-after-recreate",
            }
        )

        # 1. Deleting a base file hides it from exists/list_files and emits DELETED.
        ws.remove("delete_me.txt")
        self.assertFalse(ws.exists("delete_me.txt"))
        self.assertNotIn("delete_me.txt", ws.list_files())
        with self.assertRaises(FileNotFoundError):
            ws.read_bytes("delete_me.txt")

        # 2. Creating then deleting a brand-new file emits NO spurious delta.
        ws.write_text("ephemeral/temp.txt", "transient")
        self.assertTrue(ws.exists("ephemeral/temp.txt"))
        self.assertTrue(ws.exists("ephemeral"))
        ws.remove("ephemeral/temp.txt")
        self.assertFalse(ws.exists("ephemeral/temp.txt"))
        self.assertFalse(ws.exists("ephemeral"))

        # 3. Modifying a base file and reverting back to identical bytes simplifies cleanly.
        ws.write_text("revert_me.txt", "intermediate-mutation")
        self.assertEqual(ws.changes_dict()["revert_me.txt"], ChangeKind.MODIFIED)
        ws.write_text("revert_me.txt", "original-bytes")

        # 4. Deleting a base file and writing back identical bytes simplifies cleanly.
        ws.remove("recreate_me.txt")
        ws.write_text("recreate_me.txt", "same-after-recreate")

        self.assertEqual(
            ws.changes(),
            [FileChange(path="delete_me.txt", kind=ChangeKind.DELETED)],
        )

    def test_directory_prefix_whiteout_and_recreation_inside_whiteout(self) -> None:
        ws = Workspace.from_dict(
            {
                "src/legacy/old_a.py": "A = 1",
                "src/legacy/sub/old_b.py": "B = 2",
                "src/legacy_v2/keep.py": "KEEP = True",
                "src/main.py": "MAIN = True",
            }
        )

        # Remove directory prefix 'src/legacy'; sibling 'src/legacy_v2' must remain intact!
        ws.remove("src/legacy")
        self.assertFalse(ws.exists("src/legacy"))
        self.assertFalse(ws.exists("src/legacy/old_a.py"))
        self.assertFalse(ws.exists("src/legacy/sub/old_b.py"))
        self.assertTrue(ws.exists("src/legacy_v2/keep.py"))

        # Recreate a brand-new file inside the whiteout-deleted directory.
        ws.write_text("src/legacy/replacement.py", "NEW = 42")
        self.assertTrue(ws.exists("src/legacy"))
        self.assertTrue(ws.exists("src/legacy/replacement.py"))
        self.assertFalse(ws.exists("src/legacy/old_a.py"))
        self.assertFalse(ws.exists("src/legacy/sub/old_b.py"))

        self.assertEqual(
            ws.list_files(),
            [
                "src/legacy/replacement.py",
                "src/legacy_v2/keep.py",
                "src/main.py",
            ],
        )
        self.assertEqual(
            ws.changes_dict(),
            {
                "src/legacy/old_a.py": ChangeKind.DELETED,
                "src/legacy/replacement.py": ChangeKind.ADDED,
                "src/legacy/sub/old_b.py": ChangeKind.DELETED,
            },
        )

    def test_changes_since_ancestor_checkpoint_and_sibling_branch(self) -> None:
        base = Workspace.from_dict({"a.txt": "base_a", "b.txt": "base_b", "c.txt": "base_c"})
        base.write_text("a.txt", "v1_a")
        cp1 = base.checkpoint("cp1")

        branch_left = base.fork()
        branch_right = base.fork()

        branch_left.write_text("b.txt", "left_b")
        branch_left.write_text("a.txt", "v2_a")
        branch_left.write_text("a.txt", "v1_a")  # reverted back to cp1 value!

        # Relative to cp1, only b.txt changed on branch_left.
        self.assertEqual(
            branch_left.changes(since=cp1),
            [FileChange(path="b.txt", kind=ChangeKind.MODIFIED)],
        )

        # Sibling diff: branch_right deleted c.txt and added d.txt.
        branch_right.remove("c.txt")
        branch_right.write_text("d.txt", "right_d")

        self.assertEqual(
            branch_right.changes(since=branch_left),
            [
                FileChange(path="b.txt", kind=ChangeKind.MODIFIED),
                FileChange(path="c.txt", kind=ChangeKind.DELETED),
                FileChange(path="d.txt", kind=ChangeKind.ADDED),
            ],
        )

    def test_file_to_directory_and_directory_to_file_replacements_commit_cleanly(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp)
            (repo / "was_file").write_text("plain file", encoding="utf-8")
            (repo / "was_dir").mkdir()
            (repo / "was_dir" / "child.txt").write_text("nested", encoding="utf-8")

            ws = Workspace.from_dir(repo)

            # Writing under an active file without removing it first fails cleanly.
            with self.assertRaises(NotADirectoryError):
                ws.write_text("was_file/sub.txt", "fail")

            # Writing a file over an active directory without removing it first fails cleanly.
            with self.assertRaises(IsADirectoryError):
                ws.write_text("was_dir", "fail")

            # Removing first allows clean type replacement in both directions.
            ws.remove("was_file")
            ws.write_text("was_file/sub.txt", "now inside dir")

            ws.remove("was_dir")
            ws.write_text("was_dir", "now plain file")

            res = ws.commit_to(repo)
            self.assertEqual(res.total_changes, 4)
            self.assertTrue((repo / "was_file" / "sub.txt").is_file())
            self.assertEqual((repo / "was_file" / "sub.txt").read_text("utf-8"), "now inside dir")
            self.assertTrue((repo / "was_dir").is_file())
            self.assertEqual((repo / "was_dir").read_text("utf-8"), "now plain file")

    def test_dir_to_file_after_removing_individual_children_preserves_deleted_deltas(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp)
            (repo / "cfg").mkdir()
            (repo / "cfg" / "a.json").write_text('{"a": 1}', encoding="utf-8")
            (repo / "cfg" / "b.json").write_text('{"b": 2}', encoding="utf-8")

            ws = Workspace.from_dir(repo)
            ws.remove("cfg/a.json")
            ws.remove("cfg/b.json")
            self.assertFalse(ws.is_dir("cfg"))

            ws.write_text("cfg", '{"consolidated": true}')
            self.assertEqual(
                ws.changes_dict(),
                {
                    "cfg": ChangeKind.ADDED,
                    "cfg/a.json": ChangeKind.DELETED,
                    "cfg/b.json": ChangeKind.DELETED,
                },
            )

            # Before committing in-place, removing the replacement file keeps base children hidden.
            ws_removed = ws.fork()
            ws_removed.remove("cfg")
            self.assertEqual(ws_removed.list_files(), [])
            self.assertEqual(
                ws_removed.changes_dict(),
                {
                    "cfg/a.json": ChangeKind.DELETED,
                    "cfg/b.json": ChangeKind.DELETED,
                },
            )

            res = ws.commit_to(repo)
            self.assertEqual(res.added, ("cfg",))
            self.assertEqual(res.deleted, ("cfg/a.json", "cfg/b.json"))
            self.assertTrue((repo / "cfg").is_file())
            self.assertEqual((repo / "cfg").read_text("utf-8"), '{"consolidated": true}')

    def test_crlf_and_lf_text_roundtrip_preserves_exact_bytes_and_zero_delta(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp)
            (repo / "crlf.py").write_bytes(b"A = 1\r\nB = 2\r\n")
            (repo / "lf.py").write_bytes(b"A = 1\nB = 2\n")

            ws = Workspace.from_dir(repo)
            orig_crlf = ws.read_text("crlf.py")
            orig_lf = ws.read_text("lf.py")

            ws.write_text("crlf.py", "temporary edit")
            ws.write_text("lf.py", "temporary edit")
            self.assertEqual(len(ws.changes()), 2)

            # Reverting back to read_text() output restores exact bytes for both CRLF and LF.
            ws.write_text("crlf.py", orig_crlf)
            ws.write_text("lf.py", orig_lf)
            self.assertEqual(ws.changes(), [])


class TestPathTraversalSecurityAndConflictDetection(unittest.TestCase):
    """4. Path-traversal protection and optimistic concurrency ConflictError checking."""

    def test_rejects_path_traversal_drive_letters_leading_slashes_and_null_bytes(self) -> None:
        ws = Workspace.from_dict({"safe/file.txt": "ok"})
        malicious_paths = [
            "../../outside.txt",
            "../outside.txt",
            "safe/../../outside.txt",
            r"..\..\outside.txt",
            "/etc/passwd",
            r"\Windows\System32\drivers\etc\hosts",
            "C:/Windows/win.ini",
            r"C:\outside.txt",
            "D:relative_drive.txt",
            r"\\server\share\secret.txt",
            "//server/share/secret.txt",
            "safe/bad\x00name.txt",
            "",
            ".",
        ]

        for bad in malicious_paths:
            with self.subTest(bad_path=bad):
                with self.assertRaises(PathTraversalError):
                    normalize_vpath(bad)
                with self.assertRaises(PathTraversalError):
                    ws.read_text(bad)
                with self.assertRaises(PathTraversalError):
                    ws.write_text(bad, "pwn")
                with self.assertRaises(PathTraversalError):
                    ws.remove(bad)
                with self.assertRaises(PathTraversalError):
                    ws.exists(bad)

        # Safe internal relative normalization works as expected.
        self.assertEqual(normalize_vpath("safe/sub/../file.txt"), "safe/file.txt")
        self.assertEqual(ws.read_text(r"safe\sub\..\file.txt"), "ok")

        with tempfile.TemporaryDirectory() as tmp:
            ws.write_text("safe/file.txt", "updated")
            with self.assertRaises(PathTraversalError):
                ws.commit_to(tmp, paths=["../../outside.txt"])

    def test_optimistic_concurrency_detects_external_disk_edit_and_remains_atomic(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp)
            (repo / "config.py").write_text("PORT = 8000\n", encoding="utf-8")
            (repo / "service.py").write_text("TIMEOUT = 10\n", encoding="utf-8")

            ws = Workspace(DirSource(repo))
            _ = ws.read_text("config.py")
            ws.write_text("config.py", "PORT = 9000\n")
            ws.write_text("new_module.py", "READY = True\n")

            # Simulate an external writer changing config.py with SAME byte length (12 bytes)
            # immediately on the same filesystem clock tick.
            (repo / "config.py").write_text("PORT = 8001\n", encoding="utf-8")

            with self.assertRaises(ConflictError) as ctx:
                ws.commit_to(repo)

            self.assertEqual([c.path for c in ctx.exception.conflicts], ["config.py"])
            # Atomic pre-flight failure: new_module.py must NOT have been partially written!
            self.assertFalse((repo / "new_module.py").exists())
            self.assertEqual((repo / "config.py").read_text("utf-8"), "PORT = 8001\n")

            # Selective commit of non-conflicting new_module.py succeeds cleanly.
            salvage = ws.commit_to(repo, paths=["new_module.py"])
            self.assertEqual(salvage.added, ("new_module.py",))
            self.assertTrue((repo / "new_module.py").is_file())

    def test_conflict_detected_on_blind_overwrite_and_competing_fork_commits(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp)
            (repo / "target.txt").write_text("baseline_v1", encoding="utf-8")

            base = Workspace.from_dir(repo)
            attempt_a = base.fork()
            attempt_b = base.fork()

            # Blind write without prior read_text still pins baseline fingerprint!
            attempt_a.write_text("target.txt", "winner_from_a")
            attempt_b.write_text("target.txt", "stale_from_b")

            # First branch commits cleanly.
            res_a = attempt_a.commit_to(repo)
            self.assertEqual(res_a.modified, ("target.txt",))
            self.assertEqual((repo / "target.txt").read_text("utf-8"), "winner_from_a")

            # Second branch fails optimistic concurrency validation against live disk.
            with self.assertRaises(ConflictError) as ctx:
                attempt_b.commit_to(repo)
            self.assertEqual([c.path for c in ctx.exception.conflicts], ["target.txt"])
            self.assertEqual((repo / "target.txt").read_text("utf-8"), "winner_from_a")

    def test_conflict_detected_on_read_dependency_and_deleted_directory_mutation(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp)
            (repo / "schema.json").write_text('{"v": 1}', encoding="utf-8")
            (repo / "old_pkg").mkdir()
            (repo / "old_pkg" / "dep.py").write_text("X = 1\n", encoding="utf-8")

            # Case A: Branch reads schema.json, writes derived.py; schema.json mutates externally.
            ws_read = Workspace.from_dir(repo)
            _ = ws_read.read_text("schema.json")
            ws_read.write_text("derived.py", "SCHEMA_V = 1\n")
            (repo / "schema.json").write_text('{"v": 2}', encoding="utf-8")

            with self.assertRaises(ConflictError) as ctx_a:
                ws_read.commit_to(repo)
            self.assertEqual([c.path for c in ctx_a.exception.conflicts], ["schema.json"])

            # Case B: Branch deletes directory old_pkg; old_pkg/dep.py mutates externally.
            ws_del = Workspace.from_dir(repo)
            ws_del.remove("old_pkg")
            (repo / "old_pkg" / "dep.py").write_text("X = 999\n", encoding="utf-8")

            with self.assertRaises(ConflictError) as ctx_b:
                ws_del.commit_to(repo)
            self.assertEqual([c.path for c in ctx_b.exception.conflicts], ["old_pkg/dep.py"])

    def test_competing_dir_vs_file_and_file_vs_dir_commits_raise_conflict_atomically(self) -> None:
        # Case A: competing dir-vs-file must NOT shutil.rmtree() earlier committed directory.
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp)
            base = Workspace.from_dir(repo)
            branch_dir = base.fork()
            branch_file = base.fork()

            branch_dir.write_text("pkg/important.py", "CRITICAL = 1\n")
            branch_file.write_text("pkg", "overwriting file\n")

            branch_dir.commit_to(repo)
            with self.assertRaises(ConflictError) as ctx_a:
                branch_file.commit_to(repo)
            self.assertEqual([c.path for c in ctx_a.exception.conflicts], ["pkg"])
            self.assertTrue((repo / "pkg" / "important.py").is_file())
            self.assertEqual((repo / "pkg" / "important.py").read_text("utf-8"), "CRITICAL = 1\n")

        # Case B: competing file-vs-dir must fail atomically BEFORE leaking earlier files to disk.
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp)
            base = Workspace.from_dir(repo)
            branch_file = base.fork()
            branch_dir = base.fork()

            branch_file.write_text("pkg", "blocking file\n")
            branch_dir.write_text("a_leak.py", "SHOULD_NOT_WRITE = True\n")
            branch_dir.write_text("pkg/sub.py", "SUB = 1\n")

            branch_file.commit_to(repo)
            with self.assertRaises(ConflictError) as ctx_b:
                branch_dir.commit_to(repo)
            self.assertEqual([c.path for c in ctx_b.exception.conflicts], ["pkg/sub.py"])
            self.assertFalse((repo / "a_leak.py").exists())
            self.assertEqual((repo / "pkg").read_text("utf-8"), "blocking file\n")

    def test_observe_pins_absent_path_and_detects_external_creation(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp)
            ws = Workspace.from_dir(repo)
            fp = ws.observe("config/override.json")
            self.assertFalse(fp.exists)
            ws.write_text("out/generated.txt", "default\n")

            (repo / "config").mkdir()
            (repo / "config" / "override.json").write_text('{"override": true}\n', encoding="utf-8")

            with self.assertRaises(ConflictError) as ctx:
                ws.commit_to(repo)
            self.assertEqual([c.path for c in ctx.exception.conflicts], ["config/override.json"])
            self.assertFalse((repo / "out" / "generated.txt").exists())

    def test_whiteout_and_dir_to_file_reject_externally_created_files_and_protect_unrelated_dirs(
        self,
    ) -> None:
        # 1. External file created inside a whiteout-deleted directory must raise ConflictError.
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp)
            (repo / "old_dir").mkdir()
            (repo / "old_dir" / "legacy.py").write_text("OLD = 1\n", encoding="utf-8")

            ws = Workspace.from_dir(repo)
            ws.remove("old_dir")
            (repo / "old_dir" / "critical_new.py").write_text("NEW = 1\n", encoding="utf-8")

            with self.assertRaises(ConflictError) as ctx1:
                ws.commit_to(repo)
            self.assertEqual([c.path for c in ctx1.exception.conflicts], ["old_dir/critical_new.py"])
            self.assertTrue((repo / "old_dir" / "critical_new.py").is_file())
            self.assertTrue((repo / "old_dir" / "legacy.py").is_file())

        # 2. External child file created inside a dir->file replaced directory raises ConflictError.
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp)
            (repo / "cfg").mkdir()
            (repo / "cfg" / "a.json").write_text('{"a": 1}\n', encoding="utf-8")

            ws = Workspace.from_dir(repo)
            ws.remove("cfg/a.json")
            ws.write_text("cfg", '{"consolidated": true}\n')
            (repo / "cfg" / "b.json").write_text('{"b": 2}\n', encoding="utf-8")

            with self.assertRaises(ConflictError) as ctx2:
                ws.commit_to(repo)
            self.assertIn("cfg/b.json", [c.path for c in ctx2.exception.conflicts])
            self.assertTrue((repo / "cfg" / "b.json").is_file())
            self.assertTrue((repo / "cfg").is_dir())

        # 3. Committing a regular-file deletion to an unrelated target dir containing a directory raises ConflictError.
        with tempfile.TemporaryDirectory() as tmp:
            target = Path(tmp) / "unrelated"
            (target / "item").mkdir(parents=True)
            (target / "item" / "precious.txt").write_text("keep\n", encoding="utf-8")

            ws = Workspace.from_dict({"item": "was a file"})
            ws.remove("item")
            with self.assertRaises(ConflictError) as ctx3:
                ws.commit_to(target)
            self.assertEqual([c.path for c in ctx3.exception.conflicts], ["item"])
            self.assertTrue((target / "item" / "precious.txt").is_file())

    def test_remove_missing_behavior_and_cross_source_diff(self) -> None:
        ws1 = Workspace.from_dict({"a.txt": "1", "b.txt": "2"})
        ws2 = Workspace.from_dict({"a.txt": "1_changed", "c.txt": "3"})

        with self.assertRaises(FileNotFoundError):
            ws1.remove("nonexistent.txt")
        ws1.remove("nonexistent.txt", missing_ok=True)

        self.assertEqual(
            ws2.changes(since=ws1),
            [
                FileChange(path="a.txt", kind=ChangeKind.MODIFIED),
                FileChange(path="b.txt", kind=ChangeKind.DELETED),
                FileChange(path="c.txt", kind=ChangeKind.ADDED),
            ],
        )


class TestCliDemonstration(unittest.TestCase):
    """5. End-to-end verification of runnable CLI module."""

    def test_cli_demo_json_and_zero_mount_reads(self) -> None:
        report = run_demo(file_count=40)
        self.assertEqual(report["mount"]["read_count"], 0)
        self.assertEqual(report["mount"]["bytes_read"], 0)
        self.assertEqual(report["fork_3_branches"]["read_count"], 0)
        self.assertIn(
            "src/core/module_000.py",
            report["commit_and_conflict_detection"]["competing_branch_full_commit_conflicts"],
        )

        buf = io.StringIO()
        with patch("sys.stdout", buf):
            exit_code = cli_main(["--files", "30", "--json"])
        self.assertEqual(exit_code, 0)
        parsed = json.loads(buf.getvalue())
        self.assertEqual(parsed["synthetic_repo"]["file_count"], 30)


if __name__ == "__main__":
    unittest.main()
