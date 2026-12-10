# fp8-tiny-gemm

A batch of tiny matrix multiplications can be dominated by call setup rather than arithmetic. This repository tests that regime with FP8 inputs: eight-bit floating-point matrices that reduce storage and bandwidth while relying on FP32 accumulation for the dot products.

The CUDA implementation assigns one warp, or a sub-warp tile, to each independent square matrix multiplication. Matrices stay in registers. It uses ordinary CUDA cores rather than tensor cores, so the experiment is about fixed call and launch costs, not peak floating-point throughput. cuBLASLt provides the vendor comparison with its best returned FP8 algorithm for the same strided batches.

## A narrow win zone

At `n=16`, the custom kernel took **0.65x to 0.87x of cuBLASLt's time** at every measured batch size. At `n=32` and `n=64`, cuBLASLt won everywhere.

Selected medians of 21 repetitions on an RTX 5060 Laptop with CUDA 13.2:

| n | Batch | Custom kernel | cuBLASLt | Custom / vendor time | Winner |
|--:|--:|--:|--:|--:|---|
| 16 | 1 | 5.9 us | 6.8 us | 0.86x | Custom |
| 16 | 64 | 5.7 us | 8.8 us | 0.65x | Custom |
| 16 | 65,536 | 720.6 us | 828.4 us | 0.87x | Custom, unstable |
| 32 | 1 | 20.8 us | 6.8 us | 3.07x | cuBLASLt |
| 64 | 1 | 109.6 us | 6.0 us | 18.12x | cuBLASLt |

The large-batch `n=16` result needs its caveat: custom-kernel repetitions ranged from **707.5 to 2,282.3 us** within one run, and one of four repeated runs lost there. The other three `n=16` batch sizes won in all four runs.

At batch 1, the fixed-cost difference is visible directly: approximately `5.9 us` for the custom path and `6.8 us` for cuBLASLt. As matrix size grows, arithmetic dominates and cuBLASLt's tensor-core path takes over. The [complete 12-cell table](docs/RUNGS.md) includes all repetition ranges and losses. Raw data are in [`data/fp8_bench.json`](data/fp8_bench.json).

## Accuracy checks

Tests compare against an FP64 matrix-multiplication reference.

- For FP8 e4m3 inputs, relative L2 error is `7%` to `14%` of the derived `u*sqrt(K)` bound.
- The e5m2/e4m3 error ratio is `2.0`, matching the mantissa-width prediction.
- cuBLASLt and the custom kernel agree in error to printed precision.
- FP4 e2m1 is an accuracy-only appendix. Its error is `11.1x` to `11.3x` the e4m3 error; there is no FP4 performance claim.

On this software stack, cuBLASLt offered no e5m2 algorithm for the tested row-major strided-batch layout. That limits the vendor comparison for e5m2, not the e4m3 results above.

## Build and test

Requires CMake, a CUDA toolchain with FP8 support, and a compatible NVIDIA GPU. The recorded toolchain is CUDA 13.2 with an RTX 5060 Laptop.

```bash
cmake -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build
ctest --test-dir build --output-on-failure
```

Kernel interfaces are in `include/ftg/`. Benchmarks write JSON under `data/`; plotting utilities are in `tools/`.

[docs/SPEC.md](docs/SPEC.md) defines the data layout, vendor baseline, and numerical bounds. [docs/RUNGS.md](docs/RUNGS.md) contains the full timing and accuracy record.
