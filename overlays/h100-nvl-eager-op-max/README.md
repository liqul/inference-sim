# H100 NVL Opt-In Overlays (`eager-op-max`)

Opt-in catalog and coefficient overlays for **NVIDIA H100 NVL (94 GB)** with per-op eager host/device composition (`BLIS_PRIVATE_EAGER_COMPOSITION=op`) and explicit FlashInfer TRT-LLM TP all-reduce lowering.

Stock BLIS defaults (`substrate/catalog/`, `substrate/registry/coefficients/`, and unset `BLIS_PRIVATE_EAGER_COMPOSITION`) are untouched and remain bit-for-bit identical.

## Directory Layout

- `catalog/hardware/h100-nvl.yaml` — Public NVIDIA H100 NVL 94 GB hardware definition (835.5 BF16 TFLOPS, 1670.5 FP8 TFLOPS, 3.9 TB/s HBM3, 300 GB/s per-GPU unidirectional NV12 NVLink, 132 SMs, CC 9.0).
- `base/coefficients/` — Unscaled GH100/SM90 transfer of stock v0.22.0 `h100` registry entries to `h100-nvl`, keeping the stock `7.0 us` eager launch baseline (`host_launch_eager_per_layer`, `method: assumed`).
- `E1-op-abs/coefficients/cost-model-host-overheads.yaml` — Minimal 2-entry override on top of `base` (stock GEMM):
  - `host_launch_eager_per_layer`: `23.464 us` (`us_per_layer`)
  - `host_launch_eager_per_all_reduce_flashinfer_trtllm`: `124.519 us` (`us_per_transfer`)
- `E2-op-abs/coefficients/` — Minimal override on top of `base` combining shape-aware BF16 decoder GEMM parameters with per-op max host tariffs:
  - `cost-model-host-overheads.yaml`: `host_launch_eager_per_layer = 31.495 us`, `host_launch_eager_per_all_reduce_flashinfer_trtllm = 110.653 us`
  - `cost-model-primitives.yaml`: `gemm_eps_max_decoder_bf16 = 1.0`, `gemm_m_half_decoder_bf16 = 60`, `gemm_n_half_decoder_bf16 = 1024`, `gemm_k_half_decoder_bf16 = 512` (decoder layers only; vocabulary head unchanged)

## Usage

### 1. Build `blis`

```bash
go build -o blis main.go
```

### 2. Scenario requirements for H100 NVL + FlashInfer TRT-LLM TP All-Reduce

In your scenario YAML:
- Set `cluster.hardware: h100-nvl`.
- For TP >= 2 deployments using FlashInfer TRT-LLM all-reduce, declare the explicit environment variables under `pools[0].engine.env`:

```yaml
env:
  VLLM_ALLREDUCE_USE_FLASHINFER: "1"
  VLLM_FLASHINFER_ALLREDUCE_BACKEND: "trtllm"
```

### 3. Run with layered overlays

**Stock H100 NVL baseline (additive host, 7.0 us eager launch):**

```bash
./blis run \
  --scenario <scenario.yaml> --scenarios <dir> \
  --catalog-overlay overlays/h100-nvl-eager-op-max/catalog \
  --registry-overlay overlays/h100-nvl-eager-op-max/base
```

**`E1-op-abs` preset (stock GEMM + per-op max):**

```bash
BLIS_PRIVATE_EAGER_COMPOSITION=op ./blis run \
  --scenario <scenario.yaml> --scenarios <dir> \
  --catalog-overlay overlays/h100-nvl-eager-op-max/catalog \
  --registry-overlay overlays/h100-nvl-eager-op-max/base \
  --registry-overlay overlays/h100-nvl-eager-op-max/E1-op-abs
```

**`E2-op-abs` preset (decoder BF16 shape-C GEMM + per-op max):**

```bash
BLIS_PRIVATE_EAGER_COMPOSITION=op ./blis run \
  --scenario <scenario.yaml> --scenarios <dir> \
  --catalog-overlay overlays/h100-nvl-eager-op-max/catalog \
  --registry-overlay overlays/h100-nvl-eager-op-max/base \
  --registry-overlay overlays/h100-nvl-eager-op-max/E2-op-abs
```

Because `--registry-overlay` is repeatable and merges entries by `(set, name, scope, method, kernel_impls)`, passing `base` followed by `E1-op-abs` (or `E2-op-abs`) replaces `host_launch_eager_per_layer` in place and appends the FlashInfer all-reduce and decoder GEMM overrides cleanly.

## Opt-In Composition Modes (`BLIS_PRIVATE_EAGER_COMPOSITION`)

- Unset or `add` (default): stock additive eager host/device composition.
- `op`: per-op `max(0, issue - device)` exposed host time for eager steps (`!graphed`), leaving captured `FULL` and `PIECEWISE` CUDA-graph steps untouched.
- `blend:<alpha>` (`0 <= alpha <= 1`): step-level blend between overlap and additive host issue for eager steps.

## Smoke Verification on v0.22.0 (512 -> 128, C=1)

| Model | Preset | Mode | TP1 TPOT / TTFT (ms) | TP2 TPOT / TTFT (ms) | Winner |
| --- | --- | --- | --- | --- | --- |
| `qwen2.5-7b-instruct` | `stock` (`base`) | `eager` | 7.529 / 54.693 | 5.892 / 51.312 | TP2 |
| `qwen2.5-7b-instruct` | `stock` (`base`) | `FULL` | 5.954 / 54.693 | 3.925 / 51.312 | TP2 |
| `qwen2.5-7b-instruct` | `E1-op-abs` | `eager` | 8.965 / 54.941 | 14.056 / 57.035 | **TP1** |
| `qwen2.5-7b-instruct` | `E1-op-abs` | `FULL` | 5.954 / 54.941 | 3.925 / 57.035 | **TP2** |
| `qwen2.5-7b-instruct` | `E2-op-abs` | `eager` | 10.323 / 56.396 | 14.862 / 57.840 | **TP1** |
| `qwen2.5-7b-instruct` | `E2-op-abs` | `FULL` | 5.954 / 56.396 | 3.925 / 57.840 | **TP2** |
| `mistral-nemo-instruct-2407` | `stock` (`base`) | `eager` | 11.649 / 63.492 | 8.849 / 58.384 | TP2 |
| `mistral-nemo-instruct-2407` | `stock` (`base`) | `FULL` | 9.402 / 63.492 | 6.042 / 58.384 | TP2 |
| `mistral-nemo-instruct-2407` | `E1-op-abs` | `eager` | 13.086 / 63.623 | 20.132 / 64.802 | **TP1** |
| `mistral-nemo-instruct-2407` | `E1-op-abs` | `FULL` | 9.402 / 63.623 | 6.042 / 64.802 | **TP2** |
| `mistral-nemo-instruct-2407` | `E2-op-abs` | `eager` | 15.021 / 64.952 | 21.277 / 65.640 | **TP1** |
| `mistral-nemo-instruct-2407` | `E2-op-abs` | `FULL` | 9.402 / 64.952 | 6.042 / 65.640 | **TP2** |

### Note on Upstream v0.22.0 `hideGEMMCompute`

Upstream BLIS v0.22.0 introduced `hideGEMMCompute` for dense BF16 models (`max(gemmSM, gemmHBM)` instead of `gemmSM + gemmHBM`). That lowers the dense BF16 decode device baseline relative to pre-v0.22.0 fits (e.g., Qwen2.5-7B FULL TP1/TP2 decode falls from 8.672 / 5.286 ms to 5.954 / 3.925 ms, and memory-bound BF16 FULL decode is no longer shifted by `E2-op-abs`'s compute ramp while prefill TTFT still is). The per-op ledger conserves `hideGEMMCompute` exactly, and both `E1-op-abs` and `E2-op-abs` preserve the expected TP ranking (TP1 wins eager, TP2 wins FULL replay) on both Qwen2.5-7B-Instruct and Mistral-Nemo-Instruct-2407.

## Maintenance & Upstream Strategy

- **Branch hygiene:** Keep `main` tracking upstream `inference-sim/inference-sim:main` untouched and periodically rebase `eager-op-max` onto upstream releases to pick up cost-model improvements cleanly (for example, `v0.22.0` already added `hideGEMMCompute`).
- **Stay isolated until gates are met:** Keep `eager-op-max` on `liqul/inference-sim` (no premature full upstream PR) until:
  1. DeepSeek-V4.1 (`2d11219`) `c32` mixed-step behavior is re-anchored and verified under per-op `max`.
  2. `TP4` and cross-architecture scaling are validated.
  3. `v0.22.0+` tariffs are re-anchored on the updated `hideGEMMCompute` baseline.
- **Upstream engagement order:** Open a concise upstream issue on `inference-sim/inference-sim` referencing `#2389`, `#2393`, and `blis-latency-kernel` `2d11219` to align with maintainers on per-op `max` composition and split eager AllReduce tariffs before submitting a full PR. Track Qwen2.5's missing `replicated: true` RMSNorm graph tag separately as a small standalone fix.
- **Rebase recipe** (with `upstream` → `inference-sim/inference-sim` and `origin` → `liqul/inference-sim`):

```bash
git checkout eager-op-max
git fetch upstream && git rebase upstream/main
git push --force-with-lease origin eager-op-max
```
