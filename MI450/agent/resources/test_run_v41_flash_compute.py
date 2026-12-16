"""Exercise target capture without importing PyTorch, Triton or AITER."""

import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import run_v41_flash_compute as runner


class CaptureTests(unittest.TestCase):
    def setUp(self):
        self.case = json.loads(runner.DEFAULT.read_text(encoding="utf-8"))["models"][
            "v41-flash"
        ]["kernels"][0]
        cfg = self.case["config"]
        self.args = (None, None, None, None, 7168, 512, 5120, 5120, 1, 1, 5120, 512, 1)
        self.kw = {k: v for k, v in cfg.items() if k != "kernel_type"}
        self.kw.update(
            warmup=False,
            grid=(224, 1),
            LAYOUT="TN",
            ADD_BIAS=False,
            USE_ACTIVATION=False,
        )
        self.native = Mock()
        self.kernel = SimpleNamespace(run=self.native)
        self.sync = Mock()
        self.result = {"gpu_completion_confirmed": False, "target_kernel_launches": 0}

    def launch(self):
        return self.kernel.run(*self.args, **self.kw)

    def extract(self, cross=False, invoke=None):
        return runner.extract(
            self.kernel, invoke or self.launch, self.case, cross, self.sync, self.result
        )

    def tearDown(self):
        self.assertIs(self.kernel.run, self.native)

    def test_native(self):
        self.extract()
        self.sync.assert_called_once()
        self.assertTrue(self.result["gpu_completion_confirmed"])
        self.assertEqual(self.result["target_kernel_launches"], 1)
        self.assertFalse(self.native.call_args.kwargs["warmup"])

    def test_compile_only(self):
        with patch.dict(os.environ, clear=True):
            runner.configure(True)
            self.assertEqual(os.environ["TRITON_OVERRIDE_ARCH"], "gfx1250")
            self.extract(True)
        self.assertTrue(self.native.call_args.kwargs["warmup"])
        self.sync.assert_not_called()
        self.assertFalse(self.result["gpu_completion_confirmed"])
        self.assertEqual(self.result["target_kernel_launches"], 0)

    def test_no_false_completion(self):
        with self.assertRaisesRegex(RuntimeError, "did not dispatch"):
            self.extract(invoke=lambda: None)
        self.sync.side_effect = RuntimeError("sync error")
        with self.assertRaisesRegex(RuntimeError, "sync error"):
            self.extract()
        self.assertFalse(self.result["gpu_completion_confirmed"])

    def test_repeated_target(self):
        with self.assertRaisesRegex(RuntimeError, "Multiple"):
            self.extract(invoke=lambda: (self.launch(), self.launch()))
        self.native.assert_called_once()
        self.assertFalse(self.result["gpu_completion_confirmed"])

    def test_changed_dispatch(self):
        self.kw["num_warps"] = 4
        with self.assertRaisesRegex(RuntimeError, "recorded TN"):
            self.extract()
        self.native.assert_not_called()

    def test_host_wave_size_does_not_override_compiled_wave(self):
        target = SimpleNamespace(backend="hip", arch="gfx1250", warp_size=64)
        meta = SimpleNamespace(target=target, warp_size=32, num_warps=8)
        compiled = SimpleNamespace(
            metadata=meta, asm={"llir": "define void @kernel() {}"}
        )
        self.assertEqual(runner.validate_ir(compiled)[1]["warp_size"], 32)
        target.arch = "gfx950"
        with self.assertRaisesRegex(RuntimeError, "Unexpected compiled target"):
            runner.validate_ir(compiled)
        target.arch = "gfx1250"
        compiled.asm["llir"] = ""
        with self.assertRaisesRegex(RuntimeError, "No target"):
            runner.validate_ir(compiled)

    def test_source_mismatch(self):
        spec = {
            "source": "run_v41_flash_compute.py",
            "entry_point": "extract",
            "source_sha256": "stale",
        }
        with self.assertRaisesRegex(RuntimeError, "source mismatch"):
            runner.load_symbol(spec)

    def test_native_overrides(self):
        with (
            patch.dict(os.environ, {"TRITON_OVERRIDE_ARCH": "gfx950"}, clear=True),
            self.assertRaisesRegex(ValueError, "Conflicting"),
        ):
            runner.configure(False)
        with (
            patch.dict(os.environ, {"AITER_GFX1250_A16W16_STORE": "1"}, clear=True),
            self.assertRaisesRegex(ValueError, "STORE"),
        ):
            runner.configure(False)


class MappingTests(unittest.TestCase):
    def test_cross_compiled_cases_survive_dedup(self):
        entries = json.loads(runner.DEFAULT.read_text(encoding="utf-8"))["models"][
            "v41-flash"
        ]["kernels"]
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            target = root / "v41_flash"
            target.mkdir()
            records = []
            for entry in entries:
                name = entry["case_id"] + ".llir"
                # Simulate shared IR within each pair of M values.
                (target / name).write_text(entry["gluon"]["entry_point"])
                records.append(
                    {
                        "case_id": entry["case_id"],
                        "filename": name,
                        "status": "cross_compiled",
                    }
                )
            path = target / "mapping.json"
            path.write_text(json.dumps({"kernels": records}))
            script = Path(__file__).resolve().with_name("dedup_kernels.py")
            subprocess.run(
                [sys.executable, str(script), str(root)],
                check=True,
                capture_output=True,
            )
            mapping = json.loads(path.read_text())
            self.assertEqual(mapping["summary"]["unique_ir"], 2)
            self.assertEqual(mapping["summary"]["deduplicated"], 2)
            self.assertEqual(
                [r["case_id"] for r in mapping["kernels"]],
                [e["case_id"] for e in entries],
            )
            for record in mapping["kernels"]:
                if record["status"] == "deduplicated":
                    self.assertTrue((root / record["deduplicated_to"]).is_file())
