#!/usr/bin/env python3
"""Export one V4.1 Flash GEMM from the selected AITER implementation."""

import argparse
import hashlib
import importlib
import inspect
import json
import os
from pathlib import Path

DEFAULT = Path(__file__).resolve().parents[1] / "v41_flash_model_manifest.json"
ARCH = "gfx1250"


def load_symbol(spec):
    name = spec["source"].removesuffix(".py").replace("/", ".")
    mod = importlib.import_module(name)
    path = Path(inspect.getfile(mod))
    if hashlib.sha256(path.read_bytes()).hexdigest() != spec["source_sha256"]:
        raise RuntimeError(
            f"AITER source mismatch: {path}. Regenerate the manifest against this checkout."
        )
    return getattr(mod, spec["entry_point"])


def configure(cross):
    # Both libraries read these settings during import.
    if cross:
        os.environ["TRITON_OVERRIDE_ARCH"] = ARCH
        os.environ["AITER_AOT_REPLAY"] = "1"
    elif os.environ.get("TRITON_OVERRIDE_ARCH") not in (None, "", ARCH):
        raise ValueError("Conflicting TRITON_OVERRIDE_ARCH for native execution")
    if "AITER_GFX1250_A16W16_STORE" in os.environ:
        raise ValueError(
            "Unset AITER_GFX1250_A16W16_STORE to replay the recorded policy"
        )
    os.environ["GPU_ARCHS"] = ARCH


def check_launch(case, pos, kw):
    m, n, k = (case["shapes"][d] for d in "MNK")
    cfg = case["config"]
    expected = {k: v for k, v in cfg.items() if k != "kernel_type"}
    expected.update(LAYOUT=case["layout"], USE_ACTIVATION=False, ADD_BIAS=False)
    grid = (
        (m + cfg["BLOCK_M"] - 1)
        // cfg["BLOCK_M"]
        * ((n + cfg["BLOCK_N"] - 1) // cfg["BLOCK_N"]),
        1,
    )
    if (
        tuple(pos[3:]) != (None, m, n, k, k, 1, 1, k, n, 1)
        or tuple(kw["grid"]) != grid
        or any(kw.get(key) != val for key, val in expected.items())
    ):
        raise RuntimeError("AITER launch differs from the recorded TN workload")


def extract(kernel, invoke, case, cross, synchronize, result):
    # AITER launches through the shared Gluon JIT object. Calling warmup()
    # would re-enter this hook, so pass warmup to the saved method instead.
    native_run = kernel.run
    captured = []

    def capture(*pos, **kw):
        if captured:
            raise RuntimeError("Multiple target launches")
        check_launch(case, pos, kw)
        if cross:
            kw["warmup"] = True
        compiled = native_run(*pos, **kw)
        captured.append(compiled)
        result["target_kernel_launches"] = 0 if cross else 1
        return compiled

    kernel.run = capture
    try:
        output = invoke()
    finally:
        kernel.run = native_run
    if not captured:
        raise RuntimeError("AITER did not dispatch the requested Gluon kernel")
    if not cross:
        synchronize()
        result["gpu_completion_confirmed"] = True
    return captured[0], output


def validate_ir(compiled):
    meta = compiled.metadata
    target = meta.target
    wave = getattr(meta, "warp_size", target.warp_size)
    if (target.backend, target.arch, wave) != ("hip", ARCH, 32):
        raise RuntimeError(f"Unexpected compiled target: {target}, wave{wave}")
    ir = compiled.asm["llir"]
    if not ir.strip():
        raise RuntimeError("No target LLVM IR")
    return ir, {
        "backend": target.backend,
        "architecture": target.arch,
        "warp_size": wave,
        "num_warps": meta.num_warps,
    }


def run(args, result):
    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    entries = manifest["models"]["v41-flash"]["kernels"]
    (case,) = [entry for entry in entries if entry["case_id"] == args.case]
    cross = args.target_arch is not None
    configure(cross)
    import torch
    import triton

    if not torch.version.hip or not torch.cuda.is_available():
        raise RuntimeError("A visible HIP GPU is required for tensor allocation")
    host = torch.cuda.get_device_properties(torch.cuda.current_device()).gcnArchName
    result["host_architecture"] = host
    if not cross and host.split(":")[0] != ARCH:
        raise RuntimeError(
            "Native execution requires gfx1250. Use --target-arch gfx1250 for compile-only extraction."
        )
    gemm = load_symbol(manifest["metadata"]["wrapper"])
    kernel = load_symbol(case["gluon"])
    m, n, k = (case["shapes"][d] for d in "MNK")
    dtype = getattr(torch, case["input_dtype"])
    out_dtype = getattr(torch, case["output_dtype"])
    if not cross:
        torch.manual_seed(0)
    allocate = torch.empty if cross else torch.randn
    x = allocate((m, k), dtype=dtype, device="cuda")
    w = allocate((n, k), dtype=dtype, device="cuda")

    def invoke():
        return gemm(
            x, w, dtype=out_dtype, backend="gluon", config=case["config"].copy()
        )

    compiled, y = extract(kernel, invoke, case, cross, torch.cuda.synchronize, result)
    if y.shape != (m, n) or y.dtype != out_dtype:
        raise RuntimeError("Unexpected output contract")
    llir, target = validate_ir(compiled)
    if target["num_warps"] != case["config"]["num_warps"]:
        raise RuntimeError("Unexpected warp count")
    dst = args.output_dir / (args.case.replace(".", "_") + ".llir")
    dst.write_bytes(llir.encode("utf-8"))
    result.update(
        status="cross_compiled" if cross else "success",
        cross_compiled=cross,
        filename=dst.name,
        llir_sha256=hashlib.sha256(dst.read_bytes()).hexdigest(),
        compiled_target=target,
        source_commit=case["gluon"]["source_commit"],
        versions={
            "torch": torch.__version__,
            "triton": triton.__version__,
            "hip": torch.version.hip,
        },
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--manifest", type=Path, default=DEFAULT)
    p.add_argument("--case", required=True)
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument(
        "--target-arch",
        choices=[ARCH],
        help="Compile only. Tensor allocation requires a HIP GPU.",
    )
    args = p.parse_args()
    if (
        not args.case.startswith("v41_flash.")
        or not args.case.replace(".", "").replace("_", "").isalnum()
    ):
        p.error("Invalid V4.1 Flash case ID")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    result = {
        "case_id": args.case,
        "status": "error",
        "cross_compiled": False,
        "gpu_completion_confirmed": False,
        "target_kernel_launches": 0,
        "filename": None,
    }
    try:
        run(args, result)
    except Exception as exc:
        result["error"] = f"{type(exc).__name__}: {exc}"
        raise
    finally:
        path = args.output_dir / (args.case.replace(".", "_") + ".json")
        path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
