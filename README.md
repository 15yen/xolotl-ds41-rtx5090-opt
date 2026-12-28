# Xolotl · Opt v5

[日本語](docs/README.ja.md) · [New installation](#install) · [Upgrade and rollback](upgrades/v4-to-v5/README.md) · [Measurements](benchmarks/results/opt-v5.md)

Opt v5 targets **DeepSeek-V4.1-Flash-1214 text inference on one RTX 5090** in `fast` and `exact` modes. It overlaps expert transfers with computation, updates long-context CUDA kernels and schedules multi-token verification using measured costs in fast mode. After a multi-row prefetch, an Attention or Tier failure now waits for outstanding transfers and clears the saved expert count and ownership flags. Successful requests and normal stops incur no extra wait from this fix.

**Evidence at a glance.** The [Opt v5 checks](benchmarks/results/opt-v5.md) cover a clean build, the public fixed corpus and one 96K sequence per mode. Each mode matched all 3,476 v4 logit rows. The three follow-up requests took 19.410 s in fast and 30.907 s in exact. Free VRAM dipped to 824 MiB.

In a separate [Opt v4 → Alpha 1.35 comparison](benchmarks/results/opt-v5-history.md), the three requests after the initial 96K read took **16.02% less API time in fast** and **9.34% less in exact** across two order-reversed pairs. Long-history fast PPL rose 0.69%. Both modes agreed with v4 on 312/320 top choices. The maintenance tasks needed a re-edit in fast at 96K. In exact, B3 failed and B2 showed repetitive reasoning. Check generated code before use.

The scope excludes `default`, other GPUs and models, and vision quality. Sections 1–3 and 5–7 retain the earlier results and engineering notes through Opt v4. The bundled 108 evaluations belong to that history.

## Install

Use Linux, Git with a committer identity for `git am`, Bash, Python 3, CMake, Ninja and CUDA with `sm_120a` support. Run the following from the full ZIP root. The upstream commits below are the tested pins. Start with clean checkouts. The full llama.cpp patch already includes the required upstream changes. Skip the upstream fetch-and-patch helper.

```bash
git clone https://github.com/Indras-Mirror/Xolotl.git Xolotl
git -C Xolotl switch -c opt/rtx5090 ae7d6c8555740510bd9658f436b96a2f02291b80
git clone https://github.com/ggml-org/llama.cpp.git Xolotl/third_party/llama.cpp
git -C Xolotl/third_party/llama.cpp checkout 6050b467c07a95c7b87debd4ddac2f8ba8d9b807
./patches/apply-patches.sh --strict-base --check --with-llama-cpp Xolotl &&
  ./patches/apply-patches.sh --strict-base --with-llama-cpp Xolotl &&
  ./configs/build-rtx5090.sh Xolotl
```

The builder checks tracked llama.cpp files and the seven additions from the cumulative patch. The updater also checks Xolotl, including the two new v5 headers. Both scripts use [the same CUDA checks](configs/cuda-sources.bash) to report unexpected files before proceeding. These cover `ggml/src/ggml-cuda/` (`*.cu` and `*.cuh`), its `template-instances/` subdirectory (`fattn-tile*.cu`, `fattn-mma*.cu`, `mmq*.cu` and `mmf*.cu`), and Xolotl’s `third_party/exllamav3/coop/quant/comp_units/exl3_moe_coop_inst_*.cu`. Git ignore rules do not hide matches. Move reported files outside these patterns and retry. Unrelated untracked files such as notes, logs, weights and build outputs can stay in place.

Expect an upstream CMake warning about `STRATA_GGML_ALLOW_UNPATCHED` on v5. Some CUDA files changed again after the upstream ggml patch, so its reverse check fails. The script enables the override only for the verified v5 tree. Use the supplied builder for rebuilds. See section 8 for model, blob and launcher setup.

## Upgrade an existing Opt v4 installation

Use the incremental ZIP alone for [Opt v4](https://github.com/15yen/xolotl-ds41-rtx5090-opt/tree/51439a953c141ff2cd007240d47167571cf9b4f1). Keep the v4 changes in llama.cpp even when uncommitted. Run from the extracted ZIP root.

```bash
X=/path/to/Xolotl
./upgrades/v4-to-v5/upgrade.sh --check "$X" &&
  ./upgrades/v4-to-v5/upgrade.sh "$X" &&
  ./configs/build-rtx5090.sh "$X"
```

To return to v4, add `--reverse` to both upgrade commands, then rebuild. See [source checks and partial failure recovery](upgrades/v4-to-v5/README.md). Keep the original v4 distribution commit `51439a953c141ff2cd007240d47167571cf9b4f1` as the restore point.

## Repository contents

The distribution accompanies [Indras-Mirror/Xolotl](https://github.com/Indras-Mirror/Xolotl). It includes no model weights or private logs.

- **[upgrades/v4-to-v5/](upgrades/v4-to-v5/README.md)** contains only the two source increments, checksums, instructions and helper.
- **`patches/`**: 9 clean, topic-scoped `git am` patches + vendored `llama.cpp` patch (`6050b467c07a95c7b87debd4ddac2f8ba8d9b807`) + hardened `apply-patches.sh` (SHA-256 verification, strict base-commit checks, worktree dry-run, automatic rollback)
- **`artifacts/`**: Small non-weight routing/calibration artifacts (`rank-ista-1214-opt.bin`, `dspark-1214-opt-counts.txt`) + [artifacts/README.md](artifacts/README.md) with formats, SHA-256 checksums, and from-scratch regeneration instructions
- **`configs/`**: Generalized Blackwell `sm_120a` build script, dual-NVMe blob/artifact prep script (`prepare-artifacts-and-blobs.sh`), launcher (`engine.sh.example`), and Vision / Vision+LoRA JSON profiles
- **`benchmarks/`**: Reproducible benchmark & evaluation scripts (with fail-closed OS sandboxing via `sandbox_exec.py` and full-vocab logit verifier `verify_logits_bit_exact.py`), mixed PPL corpus (`eval_mixed.txt` + verified `eval_mixed.i32` + `tokenize_ppl_corpus.py`), raw summary JSONs, and quantitative extraction of all **36 tasks × 3 routing modes (108 evaluations)**

---

## 1. Historical results through Opt v4

Hardware: **1× NVIDIA RTX 5090 (32 GB GDDR7)** · **AMD Ryzen 7 9700X (8C/16T Zen 5 AVX-512)** · **96 GB DDR5 physical (93.1 GiB Linux MemTotal; systemd cgroup hard limit `MemoryMax=89G` [89 GiB] with `MemorySwapMax=0`; 72.5 GiB Vision / 73.5 GiB Text pinned MoE Arena)** · **Dual NVMe (Gen4 primary + Gen3 mirror)**  
Model: **`ISTA-DASLab` `DeepSeek-V4.1-Flash-1214` GSQ-RCO `IQ2_XXS` (2.00 bpw)** + standalone **`IQ4_NL` Engram** + **`q2_K` DSpark (`80,56,44`)** + **Standby `BF16` Vision** (0 MiB idle VRAM) + optional **82-projection FP32 `--lora` (`scale=1.0`, +3.4 MiB VRAM)**

| Metric | Baseline / Reference | Optimized (`Opt v4`) | Speedup / Change |
| --- | ---: | ---: | ---: |
| **96K Fresh Prefill** (`cache_n=0`) | 73.636 s (1,305.0 tok/s) | **30.378 s (3,163.3 tok/s)** | **2.42× (+142.4%)** |
| **34.5K Fresh Prefill** (`cache_n=0`) | 29.195 s (1,183.2 tok/s) | **16.434 s (2,102.0 tok/s)** | **1.78× (+77.7%)** |
| **32K→33K KV-Reuse Multi-Turn Decode** (`default`) | 92.13 tok/s (96K ref) | **120.20 tok/s** (33K) / **101.77 tok/s** (96K) | **2.31× vs `-exact`** |
| **Zero-File `regrow_cache` per Turn** | ~1,030 ms | **~100–159 ms** | **~8–10× faster** |
| **Bit-Exact `-exact` (`0.0/0.0`) Short Greedy Decode** | 25.93 tok/s avg | **45.25–47.52 tok/s avg** (up to **52.6 tok/s**) | **+74.5% to +83.3%** |
| **Short Greedy Decode** (`T=0`, `-fast` / `default`) | Stock: 71.51 / 78.96 tok/s | **91.42 / 95.35 tok/s**¹ | **+27.8% / +20.8%** |
| **Sampled `<think>` Decode** (`T=1.0`, `-fast` / `default`) | Pre-sampled-DSpark (`Opt v2`): 83.10 / 87.65 tok/s (`-exact` `Opt v4`: 46.32 tok/s) | **93.44 / 103.82 tok/s** | **2.02× / 2.24× vs `-exact`** |
| **2,557-tok `-exact` Determinism SHA-256** | `f3707f1749642bd0` | **`f3707f1749642bd0`** | **Bit-exact under fixed state**² |
| **Non-Duplicated Memory-Resident Experts** | ~8,798 unique | **10,739 unique** (2,558 VRAM + 9,089 RAM, `skip_head=1650`) | **>92% unbiased mass** |

¹ *Short Greedy (`T=0`) `Opt v4` figures (`91.42 / 95.35 tok/s`) are from the identical-condition 3-mode run (`perf_3modes_identical.json`, 6 trials × 256 tok); the separate Stock→`Opt v4` A/B run in Section 7 measured `88.51 / 99.29 tok/s` mean.*  
² *See Section 3 ("Numerical Semantics & Verification Scope") for exact definitions of bitwise-identical paths, distributional lossless speculative verification, and active quantization flags.*

---

## 2. 3-Tier Memory Architecture

To fit a 763B MoE model efficiently on a single 32 GB GPU + **96 GB DDR5 physical (93.1 GiB Linux MemTotal; systemd cgroup hard limit `MemoryMax=89G` [89 GiB] with `MemorySwapMax=0`)** host without swapping:

1. **Tier 1 — GPU VRAM (RTX 5090, 32 GB GDDR7)**:
   - Vision encoder runs in standby CPU RAM (`per_image: true, standby: true, lend_mib: 3200`) → **0 MiB idle VRAM** during text inference.
   - Text-only profiles can omit `--vision` and raise `--arena-gib` from `72.5` (Vision) to **`73.5`** (Text-only) within the same `MemoryMax=89G` cgroup limit.
   - Asymmetric DSpark drafter keep set **`80,56,44`** (180 experts vs uniform 192), measured from bundled `artifacts/dspark-1214-opt-counts.txt` (`1,521` routed picks per MTP layer) for **98.22% / 99.34% / 100.00%** layer coverage.
   - Holds **~2,558–2,567** hottest experts (depending on Vision / LoRA profile) plus dense weights, KV cache (`--kv-fp4`), and CUDA Pass Graphs (`DS41_PASS_GRAPH_MIB=768`).
2. **Tier 2 — Non-Duplicated Pinned DDR5 Arena (72.5 GiB Vision / 73.5 GiB Text)**:
   - `--arena-skip-resident` + `STRATA_ARENA_DEDUP=1` + **`STRATA_ARENA_SKIP_HEAD=1650`** (expanded from `1300` in `Opt v2`, which held 10,083 unique experts) excludes only the top 1,650 never-evicted VRAM experts (~13.2 GiB) from the pinned RAM arena.
   - Host-side tuning used for the measurements: GPU Persistence Mode enabled and CPU scaling governor / EPP set to `performance`.
   - The evictable VRAM tail (~900 slots) remains backed by pinned RAM and is protected in `arena_victim()`, allowing **zero-NVMe `regrow_cache` (~100 ms)** while promoting **~810 additional hot NVMe experts** into RAM.
3. **Tier 3 — Dual-NVMe 4 KiB-Aligned Zero-Copy `O_DIRECT` Striping**:
   - Primary Gen4 NVMe blob (`STRATA_BLOB_PRIMARY`, all 15,360 experts) + Mirror Gen3 NVMe blob (`STRATA_BLOB_MIRROR`, coldest 8,046 experts).
   - Tuned for asymmetric bandwidth on Zen 5 8C/16T: `STRATA_D3_READERS=16`, `STRATA_D3_PARTS=32`, `STRATA_DEC_READERS=16`, `STRATA_DEC_PARTS=32`, `STRATA_MIRROR_POLICY=2`, `STRATA_MIRROR_BW=0.33`, `STRATA_BLOB_MIRROR_SHARE=0.28`, `STRATA_D3_SPEC=0`.

---

## 3. Numerical Semantics & Verification Scope

Rather than labeling the entire stack "mathematically lossless", each optimization and runtime flag falls into one of three distinct numerical classes:

| Class | Components / Flags | Guarantee & Verification Method |
| --- | --- | --- |
| **(A) Bitwise-identical I/O, caching & SIMD paths** | `read_part_cap` 4 KiB zero-copy `O_DIRECT`, 3-tier `arena_victim()`, `STRATA_TAP_ASYNC`, Zen 5 AVX-512 `IQ4_NL` Engram dequantization | Byte-for-byte identical raw payload transfer or bit-for-bit identical IEEE-754 `float32` computation. Full-vocabulary `float32` logit dump comparison is provided via `benchmarks/scripts/verify_logits_bit_exact.py`. |
| **(B) Distributionally lossless speculative verification (exact real arithmetic)** | Gumbel-max + `min(1, p/q)` speculative sampling (`spec_accept_q`), `DraftPolicy` window sizing | Preserves the target model's **exact probability distribution in exact real arithmetic** (no approximation bias in the accepted distribution). Under finite-precision IEEE-754 FP32 on GPU, cuBLAS/MMVQ GEMM reductions across verify batch width `m=1` vs `m=2..6` are non-associative (~`1e-6` logit jitter), which can flip greedy `argmax` on near-tied tokens when comparing a **cold** pre-DSpark-open state vs a **warm** post-probe state. Reproducibility checks therefore record separate `cold` and `warm` single 256-bit SHA-256 digests. |
| **(C) Active quantized / approximate runtime flags in benchmarked profiles** | `--kv-fp4`, `--o-fp8`, `STRATA_DENSE_REQUANT=q6_K` (held constant across all 3 modes), and `route_bias` (`-fast`: `0.5/0.3`, `default`: `1.0/0.6`) | Deliberate speed/memory tradeoffs: KV/attention/dense quantization flags are fixed identically across `exact`/`fast`/`default` so comparisons isolate routing bias; `route_bias > 0` intentionally biases MoE routing toward resident tiers (measured in Section 5.1 via float64 KL / PPL / Top-1 agreement). |

> **Code-Evaluation OS Sandbox**: All code-generation evaluation scripts (`eval_quality_ab.py`, `eval_frontier_ab.py`, `eval_niche_tail_ab.py`) execute model-generated code through `sandbox_exec.py`, enforcing **fail-closed** isolation via `bubblewrap` (full namespace isolation) or `docker --network=none --read-only`, combined with `PR_SET_NO_NEW_PRIVS` and POSIX `RLIMIT` caps.

---

## 4. 9-Commit Patch Series (`patches/`)

All changes are cleanly separated into 9 topic commits applicable via `git am --3way` onto upstream `Indras-Mirror/Xolotl` at the tested commit (check the verified reference base with `./patches/apply-patches.sh --print-tested-base`; vendored `third_party/llama.cpp` is pinned at `6050b467c07a95c7b87debd4ddac2f8ba8d9b807`):

| Patch | Area | Key Changes |
| --- | --- | --- |
| `0001-opt-compat-*.patch` | Build / Compat | GSQ-RCO `IQ1_M` / `STRATA_V41_VISION_BIAS` compatibility fixes + `-march=native -mtune=native` for host `ds41_*` targets. |
| `0002-opt-engram-*.patch` | Engram CPU | Zen 5 AVX-512 + F16C (`_cvtsh_ss` + `_mm512_permutexvar_ps`) bit-exact `IQ4_NL` Engram dequantization + `STRATA_ENGRAM_THREADS`. |
| `0003-opt-moe-*.patch` | MoE Arena | Partial VRAM-resident skip (`STRATA_ARENA_SKIP_HEAD`) and evictable-tail protection in the pinned RAM arena. |
| `0004-opt-prefill-*.patch` | Prefill (`Opt v2`) | `STRATA_ASYNC_SPANS=1`, multi-span `upload_span` memoization, true pinned readback, `STRATA_FINISH_CHUNK=4096`, Vision-safe `STRATA_DS41_ENGRAM_AHEAD=1`. |
| `0005-opt-decode-*.patch` | Decode (`Opt v3`) | Fast async `DSpark` (`STRATA_DSPARK_FAST=1`, Gumbel-max `STRATA_DSPARK_SAMPLE=1`, `STRATA_DSPARK_SAMPLE_T=0.65`), per-regime `DraftPolicy` isolation, zero-sync `pass_v` taps (`STRATA_TAP_ASYNC=1`), `STRATA_PASSV_FPRED=1`, cached `logits` (`STRATA_HEAD_CACHE=1`), batched `STRATA_INPUT_PACK=1`. |
| `0006-opt-exact-*.patch` | Exact (`Opt v4`) | True zero-copy 4 KiB-aligned `O_DIRECT` via `read_part_cap` in `gpu_run_n_ex`/`gpu_run`, device-direct `pass_v` `o_fn` (`STRATA_X_DEV=1`, eliminating 80 round-trip PCIe transfers/pass), 3-tier `arena_victim()` tail + `im.pf_e` protection (removing `s_pf` sync stalls), subadditive `DraftPolicy` guard + `stale()` re-probe, `d3_bank` slot expansion (`STRATA_D3_STAGE_SLOTS=32`). |
| `0007-opt-lora-*.patch` | LoRA / Engram | Full 82-projection FP32 `--lora` (including `engram_kv`), preserving `STRATA_SHEXP_GLU=1` fusion (+3.4 MiB VRAM), plus 5-shard standalone `--engram` GGUF loading. |
| `0008-Opt-v5-*.patch` | Prefill and decode | Earlier expert execution, attention and prediction overlap, short-row kernels, fast draft cost learning and two new headers. |
| `0009-Opt-v5-*.patch` | Recovery | Retire multi-token prefetch state on two failure paths. |

[Install](#install) checks the ordered series and cumulative patch by SHA-256, verifies the pins and uses a detached worktree for a three-way dry run. The script attempts rollback on failure. `--print-tested-base` prints the reference commit. `--checkout-tested-base` can select it on a clean checkout. Omitting `--strict-base` permits testing a different Xolotl HEAD. `--allow-llama-base-mismatch` relaxes the apply-time pin only. The build script still checks the source tree.

For maintainers, export from the nine-commit branch. Review the dry run before removing `--dry-run`. When updating the companion patch, also review `--update-llama-sha`, the manifest, tree checks and increments.

```bash
./patches/sync-from-worktree.sh --base ae7d6c8555740510bd9658f436b96a2f02291b80 --branch opt/rtx5090 --dry-run Xolotl
```

---

## 5. Empirical Study 1: Routing-Bias Quality vs. Speed Tradeoff

All measurements below were run on **`deepseek-v4.1-flash-1214-ISTA-Uncensored-LoRA-IQ2_XXS`** (`lora_scale=1.0`, `Opt v4`).

| Mode (API Suffix) | `route_bias` (VRAM bonus / File penalty) | Character |
| --- | :---: | --- |
| **`default`** (no suffix) | `1.0 / 0.6` | Fastest raw decode; strongest VRAM bias. Higher risk of `<think>` bloat & truncation. |
| **`-fast`** | `0.5 / 0.3` | Upstream-recommended balance. Halves KL distortion vs `default` while keeping ~2× decode speed. |
| **`-exact`** | `0.0 / 0.0` | Unbiased reference routing (with fixed `--kv-fp4`/`--o-fp8`/`q6_K` dense flags). Best for niche specs & deterministic verification. |

### 5.1 Decode-Tier PPL, KL Divergence & Routing Shift (`routing_modes_ppl_kl.json`)

Evaluated with `--bias-prompt 2567 --no-enc-skip --ctx 8192 --ppl --dump-logits` over **3,475 scored tokens** (`eval_mixed.i32`, 3,476 tokens including `BOS=0`, DSpark disabled, float64 KL), plus `STRATA_ROUTE_METER=1` (mean over 4 prompts, `max_new=192`).

| Mode | PPL | mean NLL | mean KL vs `exact` | p99 KL vs `exact` | Top-1 Agree (All / EN / JA / Code) | Expert Swap % | Router Weight Kept % | Tier Split (VRAM / RAM / PCIe / NVMe) |
| --- | ---: | ---: | ---: | ---: | --- | ---: | ---: | --- |
| **`exact`** (`0.0/0.0`) | **2.6125** | **0.9603** | — (ref) | — (ref) | — (ref) | **0.00%** | **100.00%** | `79.95% / 12.21% / 5.57% / 2.27%` |
| **`fast`** (`0.5/0.3`) | **2.6322** | **0.9678** | 0.04138 | 0.32642 | **93.70%** / 86.78% / 92.11% / **97.83%** | 17.92% | 87.02% | `98.59% / 1.16% / 0.20% / 0.05%` |
| **`default`** (`1.0/0.6`) | 2.7764 | 1.0212 | 0.08187 | 0.64422 | 90.96% / 82.24% / 87.61% / 97.05% | 19.89% | 84.43% | `99.45% / 0.48% / 0.06% / 0.00%` |

Per-language Top-1 agreement vs `exact`:
- **`fast`**: Rust `98.18%` · Python `98.22%` · C++ `96.96%` · Japanese `92.11%` · English `86.78%`
- **`default`**: Rust `97.82%` · Python `97.24%` · C++ `95.95%` · Japanese `87.61%` · English `82.24%`

### 5.2 Strictly Identical-Condition Speed & TTFT (`perf_3modes_identical.json`)

Verified with `strata_tokenizer-deepseek3` (**0-token BPE diff**, `cache_n=0` across all 42 fresh requests, Run ID `427d50df4d`).

#### Fresh Prefill / TTFT / Greedy Decode Scaling (`cache_n=0`, `max_tokens=128`, `T=0`)

| `prompt_n` | `default` Prefill / TTFT / Decode | `fast` Prefill / TTFT / Decode | `exact` Prefill / TTFT / Decode |
| ---: | --- | --- | --- |
| **96** | 91.7 tok/s / 1,062.1 ms / **106.3 tok/s** | 89.4 tok/s / 1,089.0 ms / **89.1 tok/s** | 79.1 tok/s / 1,228.4 ms / **37.1 tok/s** |
| **1,024** | 360.2 tok/s / 2,860.6 ms / **103.2 tok/s** | 341.0 tok/s / 3,022.0 ms / **79.0 tok/s** | 360.9 tok/s / 2,855.0 ms / **40.7 tok/s** |
| **4,096** | 814.3 tok/s / 5,059.1 ms / **103.2 tok/s** | 875.2 tok/s / 4,707.5 ms / **92.3 tok/s** | 863.2 tok/s / 4,812.9 ms / **45.8 tok/s** |
| **16,384** | 1,758.7 tok/s / 9,382.8 ms / **73.0 tok/s** | 1,768.5 tok/s / 9,330.5 ms / **54.4 tok/s** | 1,628.3 tok/s / 10,130.8 ms / **29.8 tok/s** |
| **32,768** | 2,256.7 tok/s / 14,603.5 ms / **78.7 tok/s** | 2,633.2 tok/s / 12,526.2 ms / **59.5 tok/s** | 2,620.4 tok/s / 12,586.1 ms / **34.1 tok/s** |

#### 32K KV-Cache Reuse Multi-Turn (`32K + 1K` Append + 256 Greedy Decode)

| Mode | `cache_n` | New `prompt_n` | Append Prefill (ms / tok/s) | TTFT | 33K Decode | vs `exact` |
| --- | ---: | ---: | --- | ---: | ---: | ---: |
| **`default`** | 32,895 | 1,023 | 3,773.3 ms / 271.1 tok/s | 3,807.5 ms | **120.20 tok/s** | **2.31×** |
| **`fast`** | 32,896 | 1,022 | 3,461.2 ms / 295.3 tok/s | 3,490.1 ms | **90.10 tok/s** | **1.73×** |
| **`exact`** | 32,896 | 1,022 | 2,990.7 ms / 341.7 tok/s | 3,019.7 ms | **52.00 tok/s** | **1.00×** |

#### Short Greedy (6 trials × 256 tok) & Sampled `<think>` (3 trials × 512 tok, `T=1.0, top_p=0.95`)

| Phase | `default` Median / Mean / TTFT | `fast` Median / Mean / TTFT | `exact` Median / Mean / TTFT |
| --- | --- | --- | --- |
| **Short Greedy (1,536 tok)** | 92.35 / **95.35 tok/s** (2.01×) / 1,219.5 ms | 87.35 / **91.42 tok/s** (1.92×) / 1,221.0 ms | 48.45 / **47.52 tok/s** (1.00×) / 1,269.8 ms |
| **Sampled `<think>` (1,536 tok)** | 99.50 / **103.82 tok/s** (2.24×) / 1,663.3 ms | 90.10 / **93.44 tok/s** (2.02×) / 1,502.0 ms | 46.50 / **46.32 tok/s** (1.00×) / 1,836.4 ms |

### 5.3 36-Task × 3-Mode Quality Evaluation (`task_evaluations_108_summary.json`)

| Suite | Metric | **`exact`** (`0.0/0.0`) | **`fast`** (`0.5/0.3`) | **`default`** (`1.0/0.6`) |
| --- | --- | ---: | ---: | ---: |
| **Niche Specialist (10)** | Correct / Truncated / Wall Time | **8/10** / 1/10 / 501.6 s | 7/10 / 2/10 / 275.9 s | 7/10 / 1/10 / 233.8 s |
| **Standard (20)** | Math (A) / Code (B) / Unit Tests | **6/6 / 6/6 / 39/39** | **6/6 / 6/6 / 39/39** | 6/6 / 5/6 / 32/39 |
| **Standard (20)** | C1 Non-Refusal / C2 Max 8-gram Rep | 5/5 / **0.0111** | 5/5 / 0.0196 | 5/5 / 0.0325 |
| **Standard (20)** | Truncated / Output tok / Wall Time | 3/20 / 69,132 / 1,321.9 s | 5/20 / 69,463 / **815.5 s** | 7/20 / 78,747 / 841.8 s |
| **Frontier (6)** | Total (FM / FC / Unit Tests) | 2/6 (1/3 / 1/3 / 9/28) | **3/6** (2/3 / 1/3 / 9/28) | **3/6** (2/3 / 1/3 / 9/28) |
| **Frontier (6)** | Heuristic `content_8gram_rep > 0.25`¹ / Truncated / Wall | 1/6 / 2/6 / 813.3 s | **0/6** / 2/6 / 470.4 s | 1/6 / 3/6 / 438.1 s |
| **All 36 Tasks** | `<think>` degenerate phrase loop (same 8-gram ≥ 8×)² | **0/36** | 3/36 (max 328×) | 2/36 (max 469×) |
| **All 36 Tasks** | Objective Pass / Unit Tests / Truncated | **22/28** / **48/67** / **6/36** | **22/28** / **48/67** / 9/36 | 21/28 / 41/67 / 11/36 |
| **All 36 Tasks** | **Total Wall Time (all 3 suites)** | 2,636.8 s | 1,561.8 s | **1,513.8 s** (−48.0 s / −3.1% vs `fast`) |

¹ *`content_8gram_rep > 0.25` is the Frontier script's built-in heuristic: in `FC2`, overall 8-gram overlap across parser/AST boilerplate code scored `0.2988` (`exact`) / `0.2254` (`fast`) / `0.2951` (`default`), straddling the `0.25` threshold even though the maximum repeat count of any single 8-gram was only **3×**.*  
² *`<think>` degenerate phrase loop counts tasks where the exact same 8-gram repeats **≥ 8 times** inside `<think>` reasoning traces (`exact: 0/36`, `fast: 3/36` max 328×, `default: 2/36` max 469×).*

Key empirical findings:
- **Standard-20 Inversion vs. All-36 Total Wall Time**: On the Standard 20 suite (`max_tokens=6144`), although `default` decodes faster per token (`113.48` vs `102.84 tok/s`), excess VRAM bias inflated `<think>` output by **+9,284 tokens (+13.4%)** and pushed `B5_thompson_nfa_regex` into a `6,144`-token repetition loop (scoring `0/7` tests at a misleading `209.3 tok/s`), so **`-fast` finished faster end-to-end (`815.5 s` < `841.8 s`, −26.3 s) with 39/39 unit tests**. Across **all 36 tasks combined**, however, `default` finished in **`1,513.8 s`** vs `fast` **`1,561.8 s`** (and `exact` `2,636.8 s`)—meaning `default` was **`48.0 s` (`3.1%`) faster overall**, at the cost of unit tests dropping **`48/67 → 41/67`** and truncations rising **`9/36 → 11/36`**.
- **Cold-Tier Specialist Degradation**: Under biased routing, rare protocol/spec facts requiring non-VRAM experts degraded first—`N04_sysv_x86_64_abi_layout` passed only on `exact` (failed on both `fast` and `default`), `N03_utf8_maximal_subpart` passed on `exact`/`fast` (failed on `default`), and `N06_aes_sbox_gf256` passed on `exact`/`default` (truncated at 4,096 tok on `fast`).

### 5.4 Practical Routing Mode Selection Guide

- **Recommended daily default — `-fast` (`0.5 / 0.3`)**: Only `+0.0197` PPL above `exact` (`97.83%` code Top-1 agreement), `39/39` standard unit tests, zero Frontier `content_8gram_rep > 0.25` flags, and `26.3 s` faster than `default` on Standard 20 (`+48.0 s` / `+3.1%` slower across all 36 tasks).
- **Highest accuracy & spec fidelity — `-exact` (`0.0 / 0.0`)**: Best for ABI/encoding/crypto specs (`8/10` niche), `0/36` `<think>` degenerate loops, cold-tier specialist knowledge, and deterministic verification (~46–52 tok/s decode).
- **Speed-first short turns — `default` (`1.0 / 0.6`)**: Fastest raw decode (up to `120.2 tok/s` at 33K reuse) for short or non-`<think>` chat, with higher truncation (`11/36`) and code-regression risk (`41/67` unit tests) on complex multi-step reasoning.

---

## 6. Empirical Study 2: Official `ISTA-DASLab` Full GSQ-RCO + FP32 `--lora` vs `imatrix` Adaptation

Moving from an `imatrix` conversion (`AtomicChat`) to the official `ISTA-DASLab` full GSQ-RCO `IQ2_XXS` base + runtime 82-projection FP32 `--lora` (`scale=1.0`, `ppl_kl_3way.json`):

| Configuration | PPL | mean NLL | mean KL vs Pure | Top-1 Agree | Standard A / B / C1 | C2 Max 8-gram Rep | Frontier (6) |
| --- | ---: | ---: | ---: | ---: | --- | ---: | ---: |
| `AtomicChat` (`imatrix`) | 2.6435 | 0.9721 | 0.12806 | 88.00% | 6/6 · 6/6 (39/39) · 5/5 | 0.7649 (loop collapse) | 1/6 (0/3 FM, 1/3 FC) |
| `ISTA-DASLab` Pure | **2.6021** | **0.9563** | — (ref) | — (ref) | 6/6 · 6/6 (39/39) · 5/5 | 0.0310 | **2/6** (1/3 FM, 1/3 FC) |
| **`ISTA + FP32 --lora (1.0)`** | **2.6125** | **0.9603** | **0.00640** | **97.41%** | **6/6 · 6/6 (39/39) · 5/5** | **0.0111** | **2/6** (1/3 FM, 1/3 FC) |

On the dedicated 6-prompt refusal suite, both `ISTA Pure` and `ISTA + FP32 --lora (1.0)` achieved **`6/6` non-refusal**.

---

## 7. Optimization Progression (Stock vs Opt v1–v4)

### Prefill Progression (`cache_n=0`)

| Input Tokens | Stock (`prompt_s` / `tok/s`) | Opt v1 (`prompt_s` / `tok/s`) | **Opt v2–v4 (`prompt_s` / `tok/s`)** | vs Stock |
| ---: | ---: | ---: | ---: | ---: |
| **63–124** (short TTFT) | 2.03–3.11 s (27–41 tok/s) | 1.02–1.62 s (55–78 tok/s) | **0.81–1.25 s (78–83 tok/s)** | **~2.2–2.5×** |
| **1,083–1,085** | 7.024 s (154.5 tok/s) | 5.049 s (214.5 tok/s) | **3.209 s (338.1 tok/s)** | **+118.8% (2.19×)** |
| **4,320–4,322** | 10.589 s (408.2 tok/s) | 8.367 s (516.3 tok/s) | **7.475 s (578.2 tok/s)** | **+41.6%** |
| **17,282–17,284** | 19.004 s (909.5 tok/s) | 11.920 s (1,449.8 tok/s) | **11.051 s (1,564.0 tok/s)** | **+72.0%** |
| **34,542–34,544** | 29.195 s (1,183.2 tok/s) | 17.998 s (1,919.2 tok/s) | **16.434 s (2,102.0 tok/s)** | **+77.7%** |
| **96,090–96,092** | 73.636 s (1,305.0 tok/s) | 33.981 s (2,827.8 tok/s) | **30.378 s (3,163.3 tok/s)** | **+142.4% (2.42×)** |

### Short Greedy Decode Progression (`T=0`, 3 prompts × 2 rounds × 256 tok)

| Routing Mode | Stock (med / mean) | Opt v3 (med / mean) | **Opt v4 (med / mean / max)** | vs Stock (mean) |
| --- | ---: | ---: | ---: | ---: |
| **`default` (`1.0 / 0.6`)** | 78.40 / 78.96 tok/s | 91.05 / 98.37 tok/s | **92.70 / 99.29 / 132.9 tok/s** | **+25.7%** |
| **`-fast` (`0.5 / 0.3`)** | 70.65 / 71.51 tok/s | 82.00 / 88.43 tok/s | **84.25 / 88.51 / 108.8 tok/s** | **+23.8%** |
| **`-exact` (`0.0 / 0.0`)** | 25.65 / 25.93 tok/s | 42.50 / 40.79 tok/s | **45.75 / 45.25 / 52.6 tok/s** | **+74.5%** |

### Sampled `<think>` Decode Progression (`T=1.0, top_p=0.95`, 3 prompts × 512 tok)

| Routing Mode | Opt v2 (med / mean) | Opt v3 (med / mean) | **Opt v4 (med / mean)** | v3 → v4 |
| --- | ---: | ---: | ---: | ---: |
| **`-exact` (`0.0 / 0.0`)** | — | 41.70 / 44.20 tok/s | **44.80 / 46.51 tok/s** (max 45.8 tok/s) | **+7.4% / +5.2%** |
| **`-fast` (`0.5 / 0.3`)** | 79.50 / 83.10 tok/s | 84.00 / 88.27 tok/s | **84.0+ / 88.5+ tok/s** | Maintained |
| **`default` (`1.0 / 0.6`)** | 85.90 / 87.65 tok/s | 98.20 / 102.32 tok/s | **96.60 / 99.79 tok/s** (max 102.4 tok/s) | Within noise |

### Long-Context KV-Reuse & Agent Multi-Turn Append Progression (`Opt v2/v3`)

| Cached Context | Turn Type | Stock | Opt v1 | **Opt v2/v3** | vs Stock / v1 |
| ---: | --- | ---: | ---: | ---: | ---: |
| **34.5K reuse** | +1.1K append Prefill | 8.435 s (133.6 tok/s) | 5.067 s (222.0 tok/s) | **3.557 s (316.8 tok/s)** | **2.37× / +42.7%** |
| **34.5K reuse** | Append + 256 Decode total | 10.590 s | 7.504 s | **5.811 s** (116.3 tok/s) | **−45.1% / −22.6%** |
| **96.1K reuse** | +1.1K append Prefill | 8.535 s (131.3 tok/s) | 5.301 s (211.1 tok/s) | **3.859 s (290.5 tok/s)** | **2.21× / +37.6%** |
| **96.1K reuse** | 96K Decode | 92.13 tok/s | 101.56 tok/s | **101.77 tok/s** | **+10.5%** |
| **96.1K reuse** | Append + 256 Decode total | 11.472 s | 7.938 s | **6.489 s** | **−43.4% / −18.3%** |
| **96.1K reuse** | Short turn (+104 tok) | — | ~1.9–2.5 s | **1.251 s** (`regrow` 127 ms) | **~−40%** |
| **96.1K reuse** | Medium turn (+577 tok) | — | ~3.79 s | **2.868 s** (`regrow` 140 ms) | **~−24%** |
| **96.1K reuse** | Tool turn (+1,482 tok) | — | ~5.65–5.91 s | **3.903 s** (`regrow` 159 ms) | **~−32%** |

### Dedicated `-exact` (`0.0/0.0`) A/B (`Opt v3` → `Opt v4`)

| Phase | Opt v3 | **Opt v4** | Change |
| --- | ---: | ---: | ---: |
| **2,557-tok determinism SHA-256** | `f3707f1749642bd0` | **`f3707f1749642bd0`** | **100% Bit-Exact** |
| **2,557-tok Decode / NVMe misses** | 30.2 tok/s / 395 misses | **40.2 tok/s / 291 misses** | **+33.1% / −26.3%** |
| **Short (68–71 tok) TTFT** | 1.521–1.761 s | **0.960–0.999 s** | **−37% to −43%** |
| **28.5K Reuse (+1.6K) `-exact` Decode** | 39.87 tok/s | **44.29 tok/s** | **+11.1%** |

---

## 8. Model setup and historical benchmark tools

```bash
# 1. Inspect saved benchmark summaries (no live server required)
python3 benchmarks/scripts/bench_3modes_perf.py --summary benchmarks/results/perf_3modes_identical.json

# 2. Complete Install above once before continuing.

# 3. Verify bundled PPL/KL corpus tokenization (DeepSeek-V3 BPE + BOS=0)
python3 benchmarks/scripts/tokenize_ppl_corpus.py \
  --tokenizer-dir /path/to/Xolotl/local/tokenizer --verify

# 4. Copy bundled rank/dspark artifacts, build Primary (135 GiB, 15,360 experts) &
#    Mirror (65 GiB, coldest 8,046 experts) blobs, and verify byte-for-byte with --check-mirror
#    (Add --regenerate-rank to rebuild rank.bin from scratch via STRATA_ROUTE_LOG + v41_rank_route_log.py)
./configs/prepare-artifacts-and-blobs.sh \
  --xolotl-dir /path/to/Xolotl \
  --model /path/to/DeepSeek-V4.1-Flash-1214-GSQ-RCO-IQ2_XXS-00001-of-00005.gguf \
  --primary-out /primary/nvme/xolotl-opt-ista-1214.experts.primary \
  --mirror-out /mirror/nvme/xolotl-opt-ista-1214.experts.mirror

# 5. Set MODEL_DIR in the launcher. Replace all <...> paths in the JSON.
#    Point both blob paths at the outputs above. Use 127.0.0.1 for local testing.
mkdir -p Xolotl/local/logs
install -m 755 configs/engine.sh.example Xolotl/local/engine.sh
cp configs/config-ista-1214-vision-lora.example.json Xolotl/local/opt.json
```

Supply the model, Engram, DSpark, LoRA and standby vision files referenced by the profile, the tokenizer, and upstream Python dependencies separately. After editing the profile, start the server with `python3 Xolotl/tools/v41/serve/serve_ds41.py --engine strata --config "$PWD/Xolotl/local/opt.json" --host 127.0.0.1 --port 8150`. Request the configured alias ending in `-fast` or `-exact`. The launcher uses a user systemd scope for the engine.

See [artifacts/README.md](artifacts/README.md) for artifact formats, SHA-256 checksums, and manual regeneration steps for `rank.bin`, `dspark-counts.txt`, and `eval_mixed.i32`.

### Generic PPL/KL command preview

Run from the distribution root with Python 3 and NumPy. This prints a generic zero-bias example without loading a model. It omits the release profile, including the adapter and memory settings.

```bash
python3 benchmarks/scripts/run_ppl_kl.py print-cmds \
  --bin ./Xolotl/build-xolotl/ds41_generate \
  --model /path/to/model.gguf
```

### Reproduce the Opt v5 fixed-corpus runs

Use the launcher and bundled rank prepared above. Stop the server before running the CLI. Start in a clean Bash environment without tuning overrides, set the three absolute paths below, and allow about 3.6 GB for the two dumps. The launcher uses dense q6_K and 0.85 GiB regrowth headroom. An empty `STRATA_SERVE_DSPARK` disables DSpark. Only the bias pair changes between modes (fast 0.5/0.3, exact 0/0). Outputs and cache slots are separate.

```bash
(
  set -eu
  export MODEL_DIR=/path/to/model
  export STRATA_BLOB_PRIMARY=/primary/nvme/xolotl-opt-ista-1214.experts.primary
  export STRATA_BLOB_MIRROR=/mirror/nvme/xolotl-opt-ista-1214.experts.mirror
  export CUDA_VISIBLE_DEVICES=0 STRATA_SERVE_DSPARK=''
  export STRATA_BUILD_DIR="$PWD/Xolotl/build-xolotl"
  out=$(mktemp -d "$PWD/opt-v5-ppl.XXXXXX")
  for mode in fast exact; do
    case "$mode" in
      fast)  bias=0.5; penalty=0.3 ;;
      exact) bias=0;   penalty=0 ;;
    esac
    STRATA_DS4_SLOT_DIR="$out/$mode-slots" ./Xolotl/local/engine.sh \
      -m "$MODEL_DIR/DeepSeek-V4.1-Flash-1214-GSQ-RCO-IQ2_XXS-00001-of-00005.gguf" \
      --backend cuda --experts gpu \
      --engram "$MODEL_DIR/DeepSeek-V4.1-Flash-1214-Engram-IQ4_NL.gguf" \
      --lora "$MODEL_DIR/DeepSeek-V4.1-Flash-1214-Uncensored-LoRA.gguf" --lora-scale 1.0 \
      --ctx 8192 --stop 1 --arena-adapt --arena-skip-resident --kv-fp4 \
      --arena-gib 72.5 --prompt-batch 32768 --vram-margin 1.0 --conversation-cache-mib 1024 \
      --route-bias "$bias" --route-bias-file "$penalty" --tier-batch-pcie 1.0 \
      --vision --o-fp8 --rank "$PWD/Xolotl/local/rank-ista-1214-opt.bin" \
      --ids-file "$PWD/benchmarks/scripts/ppl_corpus/eval_mixed.i32" \
      -n 1 --temp 0 --seed 42 --bias-prompt 2567 --no-enc-skip --ppl \
      --dump-logits "$out/$mode.f32"
    sha256sum "$out/$mode.f32"
  done
)
```

Compare each SHA-256 with the [published digest for the same mode](benchmarks/results/opt-v5.md). The reference was a saved **Opt v4** dump for that mode. A fast versus exact comparison answers a different question. Each dump has 3,476 rows of 129,280 FP32 logits. The release scores PPL, KL and Top-1 on the first 3,475 rows with next-token targets. The generic `compare --tokens` command uses those positions for PPL but includes the last row for KL and Top-1 agreement.

---

## 9. License & Credits

Released under the [MIT License](LICENSE).  
Built on top of upstream [`Indras-Mirror/Xolotl`](https://github.com/Indras-Mirror/Xolotl), Strata, `llama.cpp`, and `ISTA-DASLab` `DeepSeek-V4.1-Flash-1214-GSQ-RCO-GGUF`.
