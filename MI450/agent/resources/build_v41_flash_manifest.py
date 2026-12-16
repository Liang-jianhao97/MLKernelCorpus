#!/usr/bin/env python3
"""Resolve the fixed V4.1 Flash prefill workload against a clean AITER checkout."""

import argparse
import ast
import hashlib
import json
import math
import shlex
import subprocess
from pathlib import Path

AGENT = Path(__file__).resolve().parents[1]
WORKLOAD = AGENT / "workloads/v41_flash.json"
OUTPUT = Path("MI450/agent/v41_flash_model_manifest.json")
REPO = "https://github.com/ROCm/aiter.git"
RUNNER = "MI450/agent/resources/run_v41_flash_compute.py"


def git(root, *args):
    return subprocess.check_output(["git", "-C", str(root), *args], text=True).strip()


def file_hash(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def resolve(root, hint, override=None, *, jit=False):
    path, symbol = (
        override.rsplit(":", 1) if override else (hint["source"], hint["entry_point"])
    )
    file = (root / path).resolve()
    if not file.is_relative_to(root) or not file.is_file() or file.suffix != ".py":
        raise ValueError(f"Invalid source path: {path}")
    relative = file.relative_to(root).as_posix()
    git(root, "ls-files", "--error-unmatch", "--", relative)
    if git(root, "status", "--porcelain", "--", relative):
        raise ValueError(f"Uncommitted source changes: {relative}")
    funcs = [
        n
        for n in ast.parse(file.read_text(encoding="utf-8")).body
        if isinstance(n, ast.FunctionDef) and n.name == symbol
    ]
    if len(funcs) != 1:
        raise ValueError(f"Expected one definition of {symbol} in {relative}")
    if jit and not any(
        ast.unparse(d.func if isinstance(d, ast.Call) else d) == "gluon.jit"
        for d in funcs[0].decorator_list
    ):
        raise ValueError(f"Expected a Gluon JIT kernel at {relative}:{symbol}")
    return {"source": relative, "entry_point": symbol, "source_sha256": file_hash(file)}


def validate(workload):
    if (workload["target_arch"], workload["model"]) != ("gfx1250", "v41-flash"):
        raise ValueError("Expected the gfx1250 V4.1 Flash workload")
    sel = workload["selection"]
    ridge = sel["peak_tflops"] / sel["streaming_tb_s"]
    if not math.isclose(ridge, sel["ridge_flop_per_byte"], abs_tol=1e-6):
        raise ValueError("Invalid roofline ridge")
    ids = set()
    for case in workload["cases"]:
        key = case["case_id"]
        m, n, k = (case["shapes"][d] for d in "MNK")
        if key != f"v41_flash.m{m}_n{n}_k{k}" or key in ids or min(m, n, k) <= 0:
            raise ValueError(f"Invalid or duplicate case: {key}")
        ids.add(key)
        if case["layout"] != "TN" or case["input_dtype"] != "bfloat16":
            raise ValueError(f"Unexpected input contract for {key}")
        width = {"bfloat16": 2, "float32": 4}[case["output_dtype"]]
        flops = 2 * m * n * k
        size = 2 * (m + n) * k + width * m * n
        roof = case["reference"]["roofline"]
        perf = case["reference"]["performance"]
        if not (
            flops == roof["flops"]
            and size == roof["logical_bytes"]
            and flops / size > ridge
            and roof["bound"] == "compute"
            and math.isclose(flops / size, roof["flop_per_byte"], abs_tol=1e-6)
            and math.isclose(
                flops / perf["median_us"] / 1e6, perf["tflops"], rel_tol=1e-6
            )
        ):
            raise ValueError(f"Inconsistent historical reference for {key}")
    if len(ids) != 4:
        raise ValueError("Expected all four prefill cases")
    return ids


def build(args):
    root = args.aiter_root.resolve()
    workload = json.loads(args.workload.read_text(encoding="utf-8"))
    ids = validate(workload)
    overrides = dict(item.split("=", 1) for item in args.resolve)
    if overrides.keys() - ids or len(overrides) != len(args.resolve):
        raise ValueError("Unknown or duplicate --resolve case")
    commit = git(root, "rev-parse", "HEAD")
    wrapper = resolve(root, workload["wrapper"], args.wrapper)
    test = resolve(root, workload["accuracy_test"], args.test)
    test["run_command"] = shlex.join(
        [
            "python3",
            "-m",
            "pytest",
            "-q",
            test["source"] + "::" + test["entry_point"],
            "-k",
            "gluon",
        ]
    )
    kernels = []
    for case in workload["cases"]:
        key = case["case_id"]
        kernel = resolve(root, case["kernel_hint"], overrides.get(key), jit=True)
        command = shlex.join(
            [
                "python3",
                RUNNER,
                "--manifest",
                args.output.as_posix(),
                "--case",
                key,
                "--output-dir",
                "/tmp/v41-flash-corpus",
            ]
        )
        kernels.append(
            {
                **{
                    name: case[name]
                    for name in (
                        "case_id",
                        "op_type",
                        "shapes",
                        "layout",
                        "input_dtype",
                        "output_dtype",
                        "config",
                        "workload_evidence",
                    )
                },
                "framework": "gluon",
                "aiter_kernel_name": kernel["entry_point"],
                "gluon": {
                    **kernel,
                    "source_repo": "aiter",
                    "source_commit": commit,
                    "target": "hip:gfx1250:32",
                    "run_command": command,
                },
                "correctness_test_files": [test["source"]],
                "roofline": case["reference"]["roofline"],
                "performance": {
                    **case["reference"]["performance"],
                    "role": "historical_reference",
                },
            }
        )
    return {
        "metadata": {
            "workload_file": "MI450/agent/workloads/v41_flash.json"
            if args.workload.resolve() == WORKLOAD.resolve()
            else args.workload.as_posix(),
            "workload_sha256": file_hash(args.workload),
            "target_arch": workload["target_arch"],
            "aiter_repo": REPO,
            "aiter_commit": commit,
            "wrapper": wrapper,
            "correctness_tests": test,
            "selection_rule": workload["selection"],
            "reference": workload["reference"],
            "working_directory": "Corpus root for extraction. AITER root for the native test.",
        },
        "models": {
            workload["model"]: {
                "model_source": workload["workload_source"],
                "kernels": kernels,
            }
        },
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--aiter-root", type=Path, required=True)
    p.add_argument("--workload", type=Path, default=WORKLOAD)
    p.add_argument("--output", type=Path, default=OUTPUT)
    p.add_argument("--resolve", action="append", default=[], metavar="CASE=PATH:SYMBOL")
    p.add_argument("--wrapper", metavar="PATH:SYMBOL")
    p.add_argument("--test", metavar="PATH:SYMBOL")
    args = p.parse_args()
    if args.output.resolve() == args.workload.resolve():
        p.error("Manifest output must differ from the workload")
    manifest = build(args)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    stage = args.output.with_suffix(args.output.suffix + ".tmp")
    stage.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    stage.replace(args.output)


if __name__ == "__main__":
    main()
