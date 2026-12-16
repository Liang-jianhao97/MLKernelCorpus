"""CPU-only coverage for the fixed workload and its AITER manifest."""

import argparse
import json
import shlex
import subprocess
import tempfile
import unittest
from pathlib import Path

import build_v41_flash_manifest as builder


class ManifestTests(unittest.TestCase):
    def setUp(self):
        self.work = json.loads(builder.WORKLOAD.read_text(encoding="utf-8"))

    def test_historical_reference(self):
        builder.validate(self.work)
        self.assertEqual(
            {
                (
                    c["shapes"]["M"],
                    c["shapes"]["N"],
                    c["shapes"]["K"],
                    c["output_dtype"],
                    c["config"]["kernel_type"],
                    c["config"]["num_warps"],
                )
                for c in self.work["cases"]
            },
            {
                (m, n, 5120, out, kind, warps)
                for m in (7168, 8192)
                for n, out, kind, warps in [
                    (512, "bfloat16", "compute_bound", 8),
                    (1024, "float32", "bandwidth_bound", 2),
                ]
            },
        )

    def test_incomplete_or_duplicate_workload(self):
        cases = self.work["cases"]
        saved = cases.pop()
        with self.assertRaises(ValueError):
            builder.validate(self.work)
        cases.append(cases[0])
        with self.assertRaises(ValueError):
            builder.validate(self.work)
        cases[-1] = saved
        saved["reference"]["roofline"]["logical_bytes"] += 1
        with self.assertRaises(ValueError):
            builder.validate(self.work)

    def test_resolve_on_clean_checkout(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()

            def git(*args):
                subprocess.run(
                    ["git", "-C", str(root), *args], check=True, capture_output=True
                )

            git("init", "-q")
            (root / "op.py").write_text(
                "@gluon.jit()\ndef renamed(): pass\ndef wrapper(): pass\n"
            )
            (root / "checks.py").write_text("def test_native(): pass\n")
            git("add", "op.py", "checks.py")
            git(
                "-c",
                "user.name=Test",
                "-c",
                "user.email=test@example.com",
                "-c",
                "commit.gpgsign=false",
                "commit",
                "-qm",
                "test",
            )
            overrides = [
                case["case_id"] + "=op.py:renamed" for case in self.work["cases"]
            ]
            args = argparse.Namespace(
                aiter_root=root,
                workload=builder.WORKLOAD,
                output=Path("out dir/generated.json"),
                resolve=overrides,
                wrapper="op.py:wrapper",
                test="checks.py:test_native",
            )
            manifest = builder.build(args)
            entries = manifest["models"]["v41-flash"]["kernels"]
            self.assertEqual(len(entries), 4)
            for entry, ref in zip(entries, self.work["cases"], strict=True):
                self.assertEqual(entry["shapes"], ref["shapes"])
                self.assertEqual(entry["gluon"]["entry_point"], "renamed")
                cmd = shlex.split(entry["gluon"]["run_command"])
                self.assertEqual(cmd[cmd.index("--case") + 1], entry["case_id"])
                self.assertEqual(
                    cmd[cmd.index("--manifest") + 1], args.output.as_posix()
                )
            args.resolve = [*overrides, "invalid=op.py:renamed"]
            with self.assertRaisesRegex(ValueError, "Unknown"):
                builder.build(args)
            args.resolve = overrides
            with self.assertRaisesRegex(ValueError, "Gluon JIT"):
                builder.resolve(root, {}, "op.py:wrapper", jit=True)
            (root / "op.py").write_text("def wrapper(): pass\n")
            with self.assertRaisesRegex(ValueError, "Uncommitted"):
                builder.build(args)
            with self.assertRaisesRegex(ValueError, "Invalid source"):
                builder.resolve(root, {}, "../other.py:renamed")
