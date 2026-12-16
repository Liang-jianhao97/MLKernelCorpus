# V4.1 Flash prefill GEMMs on MI450

Run the corpus commands from the repository root. Use the AITER checkout selected
in Stage B. The reference wrapper and Gluon kernel files match public
[ROCm/aiter at a97f50d](https://github.com/ROCm/aiter/tree/a97f50d2672788dafa4ce22c13cc09cd90913681).
No weights, serving process or trace files are needed.

## Fixed workload

`workloads/v41_flash.json` records four local GEMMs from prefill at concurrency
64. TP1 and TP4 share these shapes. Each row uses contiguous BF16 X[M,K] and
W[N,K] with Y = X @ W.T. There is no bias or activation. The reference times
are historical medians for the original dispatch. The extractor measures no
new timings.

| M × N × K | Output | AITER kernel | Warps | FLOP/byte | Reference µs |
|---|---|---|---:|---:|---:|
| 7168 × 512 × 5120 | BF16 | compute_bound | 8 | 437.07 | 30.211 |
| 8192 × 512 × 5120 | BF16 | compute_bound | 8 | 440.43 | 31.562 |
| 7168 × 1024 × 5120 | FP32 | bandwidth_bound | 2 | 663.70 | 45.779 |
| 8192 × 1024 × 5120 | FP32 | bandwidth_bound | 2 | 671.48 | 52.318 |

Selection uses 2MNK FLOPs and logical traffic of 2MK + 2NK + sizeof(Y)MN
bytes. All four exceed the modeled ridge of about 189 FLOP/byte
(3470 TFLOP/s divided by 18.398 TB/s), including the two that dispatch to
AITER's bandwidth kernel. This describes a model of the workload. It does
not establish hardware saturation. Preserve the captured shapes, dtypes,
configurations and historical results when refreshing the source mapping.

## Regenerate from AITER

Use the AITER repository in `forks.txt`. For exact reproduction select the
revision above. For a refresh inspect the current wrapper, Gluon JIT symbols
and upstream tests first. Generate the manifest on CPU with Python 3.10+ and Git.

```bash
python3 MI450/agent/resources/build_v41_flash_manifest.py \
  --aiter-root /root/KernelExtract/aiter \
  --output MI450/agent/v41_flash_model_manifest.json
python3 -m unittest discover -s MI450/agent/resources -p 'test_*v41_flash*.py'
```

The generated example is disposable. The builder reads the workload and
tracked files from the selected checkout. It checks for uncommitted changes
in the selected files, records their hashes and replaces the manifest only
after resolving all four cases.

For a reviewed move or rename use `--resolve CASE=PATH:SYMBOL`,
`--wrapper PATH:SYMBOL` or `--test PATH:SYMBOL`. Paths are checkout-relative.
If the API changes, update the host adapter and check the real launch before
publishing a refresh. If an exact shape or dispatch is unavailable, report it
as unsupported. Do not substitute another configuration or omit the case.

## Validate and extract

Install the selected AITER checkout with compatible PyTorch and Triton. Ensure
its modules are first on PYTHONPATH. Leave `AITER_GFX1250_A16W16_STORE` unset.

1. On gfx1250 run `metadata.correctness_tests.run_command` in the selected
   AITER root. Report native test results separately. That upstream suite
   exercises its own BF16 shapes and does not cover every recorded dtype.
2. In the corpus root execute each `models.v41-flash.kernels[].gluon.run_command`
   in a fresh process. The native path calls the AITER wrapper with a copy of
   the recorded config, checks the actual target launch and synchronizes.
   Compare the JSON status, filename and SHA-256 with the file on disk.
   Success requires one target launch, confirmed completion, HIP gfx1250,
   wave32 and the recorded warp count. These commands extract IR only.
3. To compile without launching, append `--target-arch gfx1250` to each
   command. The runner sets the architecture override before importing Triton.
   A visible HIP GPU is still needed to allocate tensors. Expect
   `cross_compiled`, zero target launches and
   `gpu_completion_confirmed=false`. Report native tests as skipped on other
   architectures. Without a HIP device, mark all four entries skipped.
4. Each case writes a JSON record and, on success, a single target
   `.llir` under `/tmp/v41-flash-corpus`. Only collect the file named by a
   successful invocation. Preserve four case records even if code generation
   produces identical IR for different M values. Phase 6 handles deduplication.

A compiler change can change an IR hash. Use the recorded source hashes to
detect checkout drift and regenerate from the selected sources after review.
