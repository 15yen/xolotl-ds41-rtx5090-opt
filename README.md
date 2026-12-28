# Xolotl · Opt v5 for RTX 5090

[日本語](docs/README.ja.md) · [Install from main](#8-quickstart-and-reproduction) · [Long conversations](#long-conversations) · [Fixed-input accuracy](#fixed-input-accuracy) · [Routing modes](#5-routing-speed-and-answer-quality-in-opt-v4)

Opt v5 runs **DeepSeek-V4.1-Flash-1214** text inference on one RTX 5090. It overlaps expert transfers with computation, accelerates long-context prefill and multi-token decode, and clears stale prefetch state after Attention or Tier failures.

## 1. Headline results for Opt v5

After the initial 96K prompt, three more requests took **19.410 s in fast** and **30.907 s in exact**. Each mode ran one sequence. The lowest observed margin was **824 MiB of free VRAM**. The [paired comparison](#long-conversations) below used an earlier build.

- **Hardware** — One RTX 5090 (32 GB GDDR7), Ryzen 7 9700X (8 cores / 16 threads, Zen 5 AVX-512), 96 GB DDR5 (93.1 GiB Linux MemTotal), Gen4 primary and Gen3 mirror NVMe drives.
- **Software** — Ubuntu 26.04.1, CUDA 13.5, GCC 15.2, CMake Release build for `sm_120a`. The engine had a 72.5 GiB pinned arena, `MemoryMax=89G` and `MemorySwapMax=0`.
- **Model** — ISTA-DASLab DeepSeek-V4.1-Flash-1214 (763B MoE), GSQ-RCO IQ2_XXS (2.00 bpw), IQ4_NL Engram, FP32 Uncensored LoRA at scale 1.0, q2_K DSpark and BF16 vision on standby. All requests used text.

- **`-fast`** favors resident experts with a VRAM bonus of 0.5 and a file penalty of 0.3. It adapts the draft window to measured costs.
- **`-exact`** sets both routing biases to zero. Both profiles still use FP4 KV, FP8 attention output and q6_K dense weights.

### Time to first token and generation speed

On 28 December 2026 each mode started with an empty cache and ran four requests in sequence with DSpark adaptive cost learning, temperature 0, seed 42 and reasoning effort `none`. API time runs through stream completion. TTFT measures time to the first nonempty text, including work beyond prefill. Decode speed divides output tokens after the first by engine generation time.

| Mode | Request | Reused tokens | New tokens | Output tokens | Finish | API (s) | TTFT (s) | Decode (s) | Decode (tok/s) |
|---|---|---|---|---|---|---|---|---|---|
| fast | Initial 96K | 0 | 98304 | 128 | length | 27.842 | 26.051 | 1.790 | 70.95 |
| fast | Append 1K | 98304 | 1024 | 1024 | length | 9.469 | 3.245 | 6.223 | 164.39 |
| fast | Append 6K | 99328 | 6144 | 128 | length | 8.611 | 7.144 | 1.466 | 86.64 |
| fast | Check | 105472 | 35 | 7 | stop | 1.329 | 1.197 | 0.132 | 45.63 |
| exact | Initial 96K | 0 | 98304 | 128 | length | 30.356 | 26.261 | 4.094 | 31.02 |
| exact | Append 1K | 98304 | 1024 | 1024 | length | 18.962 | 3.083 | 15.878 | 64.43 |
| exact | Append 6K | 99328 | 6144 | 128 | length | 10.535 | 6.974 | 3.560 | 35.68 |
| exact | Check | 105472 | 35 | 7 | stop | 1.410 | 1.062 | 0.347 | 17.27 |

The output limits were 128, 1,024, 128 and 60 tokens. The first three requests hit their limits (`length`). Both checks returned `["Maple",6]` and stopped normally (`stop`). Totals use unrounded times. These single sequences do not estimate run-to-run variation.

### Fixed-input accuracy

One CLI run per mode with [eval_mixed.i32](benchmarks/scripts/ppl_corpus/eval_mixed.i32), context 8192, seed 42, temperature 0, `--bias-prompt 2567 --no-enc-skip --ppl` and DSpark disabled. The reference is a saved Opt v4 dump per mode. All 3,476 × 129,280 FP32 values were finite and matched v4 byte for byte in each mode. Maximum absolute difference was zero. Float64 log-softmax with natural logs scored the 3,475 positions with a next token.

| Mode | Identical rows | PPL | Mean NLL | Correct next token | Mean KL(v4 ‖ v5) | Top-1 agreement |
|---|---|---|---|---|---|---|
| fast | 3476/3476 | 2.632181205 | 0.967812858 | 2626/3475 | 0 | 3475/3475 |
| exact | 3476/3476 | 2.612507291 | 0.960310408 | 2627/3475 | 0 | 3475/3475 |

Top-1 agreement was 100% in both modes. Correctness counts matches to the actual next token. Agreement counts matches to the reference model’s choice. The [reproduction guide](docs/ppl-kl.md#check-the-results--結果の照合) lists the full-vocabulary SHA-256 values.

### Memory use and startup time

| Run | Mode | Load or ready (s) | Peak RAM (GiB) | Swap (B) | Min free VRAM (MiB) |
|---|---|---|---|---|---|
| CLI | fast | 42.100 | 84.014 | 0 | 1028 |
| CLI | exact | 33.700 | 84.989 | 0 | 1028 |
| Server | fast | 58.028 | 86.936 | 0 | 824 |
| Server | exact | 61.029 | 87.975 | 0 | 824 |

The engine alone had a limit of 89 GiB and zero swap. The peak includes all cgroup charges. CLI times measure model loading and server times run to health readiness. Initial VRAM margin was 1.0 GiB and regrowth margin 0.85 GiB. Samples below 1 GiB triggered warnings. The minimum sampled free memory may miss shorter dips. No OOM, CUDA failure or abnormal termination was observed. Leave room for other processes.

Both installation paths tested in December yielded identical sources. The [builder](configs/build-rtx5090.sh) produced one clean build from the patched upstream sources on 28 December. Its `ds41_generate` SHA-256 was `aaffdb664126f6fcf5439617b7453fdf7314e03277aedec4633088fbc50b1754`. Build paths and toolchains can change this digest.

### Long conversations

**Opt v4 versus Opt v5 before the prefetch recovery fix.** The 28 December 2026 comparison used the same RTX 5090, Ryzen 7 9700X, 96 GB DDR5, two NVMe drives, ISTA IQ2_XXS, IQ4_NL Engram and LoRA 1.0. Each mode and length ran twice per version, once with Opt v4 first and once in reverse order. Both used adaptive DSpark costs, temperature 0 and seed 42. Times are means from request to stream completion, excluding startup and pauses between requests. Savings use unrounded means. Two pairs cannot establish typical variance.

| Mode | History | Initial API time (s), v4 → v5 before fix | Follow-up API time (s), v4 → v5 before fix | Follow-up time saved |
|---|---:|---:|---:|---:|
| fast | 32K | 16.97 → 14.22 | 8.31 → 7.18 | 13.6% |
| fast | 96K | 36.094 → 27.887 | 23.407 → 19.657 | 16.02% |
| fast | 192K | 65.91 → 49.87 | 12.05 → 10.25 | 14.9% |
| exact | 32K | 16.68 → 14.22 | 13.43 → 12.44 | 7.4% |
| exact | 96K | 38.496 → 30.355 | 34.421 → 31.205 | 9.34% |
| exact | 192K | 68.81 → 52.07 | 21.78 → 19.70 | 9.5% |

At 32K and 192K the follow-up was a single 1,024-token append. Initial / subsequent output counts were 1 / 512 and 128 / 1,024 respectively. At 96K the follow-up column sums **three requests** and fell by **16.02% in fast** and **9.34% in exact**. Output counts matched across versions. After the 98,304-token prompt, the next requests added 1,024, 6,144 and 35 tokens. Their combined API times dropped by 3.205 and 4.297 seconds in fast, 2.367 and 4.064 seconds in exact. At the 6K append, mean API time fell from 10.768 to 8.756 seconds in fast and from 12.321 to 10.626 seconds in exact. Exact decode alone saved just 3.5 ms in one pair. Time to first token on the final exact check increased by 19.1 ms on average.

### Accuracy after reusing the cache

Both versions agreed on all 3,476 full-vocabulary FP32 rows of the public fixed corpus within each mode. The separate history test reused **112,675 tokens** and appended **6,143**. We scored 64 positions each in English, Japanese, Rust, Python and C++. Neither mode had a single byte-identical full row.

| Mode | PPL, v4 → v5 before fix | Mean KL(v4 ‖ v5 before fix) | Top-1 agreement | Correct next token, v4 → v5 before fix |
|---|---:|---:|---:|---:|
| fast | 4.247378 → 4.276645 | 0.003861 | 312/320 | 220 → 221 |
| exact | 4.234592 → 4.207170 | 0.004005 | 312/320 | 220 → 221 |

Fast PPL rose 0.69% across the sample and increased in all five domains. Exact PPL fell 0.65% overall but increased in English. Cache capacity and generated text varied. These data do not establish a single cause.

### Maintenance and code generation

Each version and mode ran 13 tasks once, using stored Opt v4 answers. The following columns compare **Opt v4 → Opt v5 before the fix**. The six coding tasks are a subset of the historical evaluation.

| Mode | Maintenance completed | Range function checks | Coding tasks passed | Unit tests passed | Japanese long-form stability |
|---|---:|---:|---:|---:|---:|
| fast | 3/3 → 3/3 | 532/532 → 532/532 | 5/6 → 6/6 | 32/39 → 39/39 | 0/3 → 0/3 |
| exact | 3/3 → 3/3 | 532/532 → 532/532 | 6/6 → 5/6 | 39/39 → 36/39 | 0/3 → 0/3 |

- In the build before the fix, fast at 96K needed a second edit after a visible test caught a calculation error. It gained a pass on the Thompson NFA regular expression task.
- In the same build, exact unpacked two eviction values into three variables in the LRU cache with expiry and byte limits, passing 4/7 tests. The bounded queue fix passed 6/6 despite repetitive reasoning (82.23% duplicate 8-grams). These runs cannot establish typical error or repetition rates.

The following SHA-256 digests identify the executables used for this comparison.

- Opt v4 `042ab43b19ae4a6adad9000c47e01a95b4b286e9fc11d88f89f2d6704b6ea4f9`
- Opt v5 before the recovery fix `711549c32366ed2c269c2d06c252dd2868f4ed5d88cf585738845f8e30ab2d78`

### Repository contents

- **`patches/`** — 9 clean, topic-scoped `git am` patches + vendored `llama.cpp` patch (`6050b467c07a95c7b87debd4ddac2f8ba8d9b807`) + hardened `apply-patches.sh` (SHA-256 verification, strict base-commit checks, worktree dry-run, rollback attempt on failure)
- **`artifacts/`** — Small non-weight routing/calibration artifacts (`rank-ista-1214-opt.bin`, `dspark-1214-opt-counts.txt`) + [artifacts/README.md](artifacts/README.md) with formats, SHA-256 checksums, and from-scratch regeneration instructions
- **`configs/`** — Generalized Blackwell `sm_120a` build script, dual-NVMe blob/artifact prep script (`prepare-artifacts-and-blobs.sh`), launcher (`engine.sh.example`), and Vision / Vision+LoRA JSON profiles
- **`benchmarks/`** — Reproducible benchmark & evaluation scripts (with fail-closed OS sandboxing via `sandbox_exec.py` and full-vocab logit verifier `verify_logits_bit_exact.py`), mixed PPL corpus (`eval_mixed.txt` + verified `eval_mixed.i32` + `tokenize_ppl_corpus.py`), Opt v4 summary JSONs, and quantitative extraction of all **36 tasks × 3 routing modes (108 evaluations)**

## 2. 3-Tier Memory Architecture

The three tiers hold experts in order of expected use. Counts and timing examples in this section come from the earlier Opt v2–v4 measurements. Actual residency varies with the profile and available memory.

1. **Tier 1 — GPU VRAM (RTX 5090, 32 GB GDDR7)**
   - Vision encoder runs in standby CPU RAM (`per_image: true, standby: true, lend_mib: 3200`) → **0 MiB idle VRAM** during text inference.
   - Text-only profiles can omit `--vision` and raise `--arena-gib` from `72.5` (Vision) to **`73.5`** (Text-only) within the same `MemoryMax=89G` cgroup limit.
   - Asymmetric DSpark drafter keep set **`80,56,44`** (180 experts vs uniform 192), measured from bundled `artifacts/dspark-1214-opt-counts.txt` (`1,521` routed picks per MTP layer) for **98.22% / 99.34% / 100.00%** layer coverage.
   - Holds **~2,558–2,567** hottest experts (depending on Vision / LoRA profile) plus dense weights, KV cache (`--kv-fp4`), and CUDA Pass Graphs (`DS41_PASS_GRAPH_MIB=768`).
2. **Tier 2 — Non-Duplicated Pinned DDR5 Arena (72.5 GiB Vision / 73.5 GiB Text)**
   - `--arena-skip-resident` + `STRATA_ARENA_DEDUP=1` + **`STRATA_ARENA_SKIP_HEAD=1650`** (expanded from `1300` in `Opt v2`, which held 10,083 unique experts) excludes only the top 1,650 never-evicted VRAM experts (~13.2 GiB) from the pinned RAM arena.
   - The measurements used GPU Persistence Mode and the `performance` CPU governor and EPP.
   - The evictable VRAM tail (~900 slots) remains backed by pinned RAM and is protected in `arena_victim()`, allowing **zero-NVMe `regrow_cache` (~100 ms)** while promoting **~810 additional hot NVMe experts** into RAM.
3. **Tier 3 — Dual-NVMe 4 KiB-Aligned Zero-Copy `O_DIRECT` Striping**
   - Primary Gen4 NVMe blob (`STRATA_BLOB_PRIMARY`, all 15,360 experts) + Mirror Gen3 NVMe blob (`STRATA_BLOB_MIRROR`, coldest 8,046 experts).
   - The Zen 5 host used the following settings for unequal drive bandwidths. `STRATA_D3_READERS=16`, `STRATA_D3_PARTS=32`, `STRATA_DEC_READERS=16`, `STRATA_DEC_PARTS=32`, `STRATA_MIRROR_POLICY=2`, `STRATA_MIRROR_BW=0.33`, `STRATA_BLOB_MIRROR_SHARE=0.28`, `STRATA_D3_SPEC=0`.

---

## 3. Numerical Semantics & Verification Scope

Match the test to the quantity you need to preserve. A routing bias can change the selected experts even when copies between memory tiers are exact.

| Class | Components / Flags | Guarantee & Verification Method |
| --- | --- | --- |
| **Bitwise-identical I/O, caching & SIMD paths** | `read_part_cap` 4 KiB zero-copy `O_DIRECT`, 3-tier `arena_victim()`, `STRATA_TAP_ASYNC`, Zen 5 AVX-512 `IQ4_NL` Engram dequantization | Byte-for-byte identical raw payload transfer or bit-for-bit identical IEEE-754 `float32` computation. Full-vocabulary `float32` logit dump comparison is provided via `benchmarks/scripts/verify_logits_bit_exact.py`. |
| **Distributionally lossless speculative verification (exact real arithmetic)** | Gumbel-max + `min(1, p/q)` speculative sampling (`spec_accept_q`), `DraftPolicy` window sizing | Preserves the target model's **exact probability distribution in exact real arithmetic** (no approximation bias in the accepted distribution). Under finite-precision IEEE-754 FP32 on GPU, cuBLAS/MMVQ GEMM reductions across verify batch width `m=1` vs `m=2..6` are non-associative (~`1e-6` logit jitter), which can flip greedy `argmax` on near-tied tokens when comparing a **cold** pre-DSpark-open state vs a **warm** post-probe state. Reproducibility checks therefore record separate `cold` and `warm` single 256-bit SHA-256 digests. |
| **Active quantized / approximate runtime flags in benchmarked profiles** | `--kv-fp4`, `--o-fp8`, `STRATA_DENSE_REQUANT=q6_K` (held constant across all 3 Opt v4 modes), and `route_bias` (`-fast`: `0.5/0.3`, `default`: `1.0/0.6`) | The three modes keep KV, attention and dense quantization fixed to isolate routing bias. A positive `route_bias` favors resident experts. Section 5.1 measures the effect using float64 KL, PPL and Top-1 agreement. |

> **Code-Evaluation OS Sandbox** — All code-generation evaluation scripts (`eval_quality_ab.py`, `eval_frontier_ab.py`, `eval_niche_tail_ab.py`) execute model-generated code through `sandbox_exec.py`, enforcing **fail-closed** isolation via `bubblewrap` (full namespace isolation) or `docker --network=none --read-only`, combined with `PR_SET_NO_NEW_PRIVS` and POSIX `RLIMIT` caps.

---

## 4. Nine Xolotl patches and the llama.cpp changes

[Installation](#8-quickstart-and-reproduction) applies all nine topic commits with `git am --3way` and the [cumulative llama.cpp patch](patches/llama.cpp-6050b467-full.patch) for ggml and CUDA. The [manifest](patches/llama.cpp-manifest.txt) lists the base commit, patch SHA-256 and resulting tree. Run `./patches/apply-patches.sh --print-tested-base` to check the Xolotl base. Keep the series in order.

| Patch | Area | Key Changes |
| --- | --- | --- |
| `0001-opt-compat-*.patch` | Build / Compat | GSQ-RCO `IQ1_M` / `STRATA_V41_VISION_BIAS` compatibility fixes + `-march=native -mtune=native` for host `ds41_*` targets. |
| `0002-opt-engram-*.patch` | Engram CPU | Zen 5 AVX-512 + F16C (`_cvtsh_ss` + `_mm512_permutexvar_ps`) bit-exact `IQ4_NL` Engram dequantization + `STRATA_ENGRAM_THREADS`. |
| `0003-opt-moe-*.patch` | MoE Arena | Partial VRAM-resident skip (`STRATA_ARENA_SKIP_HEAD`) and evictable-tail protection in the pinned RAM arena. |
| `0004-opt-prefill-*.patch` | Prefill | `STRATA_ASYNC_SPANS=1`, multi-span `upload_span` memoization, true pinned readback, `STRATA_FINISH_CHUNK=4096`, Vision-safe `STRATA_DS41_ENGRAM_AHEAD=1`. |
| `0005-opt-decode-*.patch` | Decode | Fast async `DSpark` (`STRATA_DSPARK_FAST=1`, Gumbel-max `STRATA_DSPARK_SAMPLE=1`, `STRATA_DSPARK_SAMPLE_T=0.65`), per-regime `DraftPolicy` isolation, zero-sync `pass_v` taps (`STRATA_TAP_ASYNC=1`), `STRATA_PASSV_FPRED=1`, cached `logits` (`STRATA_HEAD_CACHE=1`), batched `STRATA_INPUT_PACK=1`. |
| `0006-opt-exact-*.patch` | Exact | True zero-copy 4 KiB-aligned `O_DIRECT` via `read_part_cap` in `gpu_run_n_ex`/`gpu_run`, device-direct `pass_v` `o_fn` (`STRATA_X_DEV=1`, eliminating 80 round-trip PCIe transfers/pass), 3-tier `arena_victim()` tail + `im.pf_e` protection (removing `s_pf` sync stalls), subadditive `DraftPolicy` guard + `stale()` re-probe, `d3_bank` slot expansion (`STRATA_D3_STAGE_SLOTS=32`). |
| `0007-opt-lora-*.patch` | LoRA / Engram | Full 82-projection FP32 `--lora` (including `engram_kv`), preserving `STRATA_SHEXP_GLU=1` fusion (+3.4 MiB VRAM), plus 5-shard standalone `--engram` GGUF loading. |
| `0008-Opt-v5-*.patch` | Prefill and decode | Earlier expert execution, attention and prediction overlap, short-row kernels, fast draft cost learning and two new headers. `STRATA_D3_FILE_OVERLAP=1` overlaps file reads. |
| `0009-Opt-v5-*.patch` | Recovery | Wait for pending transfers and discard the expert count and ownership flags on Attention or Tier failure. |

### Recovery after a failed prefetch

On multi-row Attention or Tier failure, pending transfers could leave stale expert entries for the next request. With two delayed 4 KiB transfers, a local CUDA test of each extracted failure branch found two stale entries and four false cross-layer matches before the fix. Opt v5 finished the transfers and left zero entries and zero false matches. Success, empty discard and repeated discard passed. Successful requests and normal stops incur no added wait.

An earlier instrumented model run with the same fix recovered on the next request after each forced error. The published sources contain no injection code. Coverage is limited to those two failure paths.

## 5. Routing speed and answer quality in Opt v4

All measurements below were run on **`deepseek-v4.1-flash-1214-ISTA-Uncensored-LoRA-IQ2_XXS`** (`lora_scale=1.0`, `Opt v4`).

| Mode (API Suffix) | `route_bias` (VRAM bonus / File penalty) | Character |
| --- | :---: | --- |
| **`default`** (no suffix) | `1.0 / 0.6` | Strongest VRAM bias and highest raw decode rate. Longer reasoning can lead to truncation. |
| **`-fast`** | `0.5 / 0.3` | About half the KL divergence of `default` relative to `exact`, with roughly twice the short decode rate of `exact`. |
| **`-exact`** | `0.0 / 0.0` | Unbiased reference routing (with fixed `--kv-fp4`/`--o-fp8`/`q6_K` dense flags). Reference for niche specifications and reproducibility. |

### 5.1 How routing changes accuracy and expert selection

The [routing measurements](benchmarks/results/routing_modes_ppl_kl.json) used `--bias-prompt 2567 --no-enc-skip --ctx 8192 --ppl --dump-logits` over **3,475 scored tokens** (`eval_mixed.i32`, 3,476 tokens including `BOS=0`, DSpark disabled, float64 KL), plus `STRATA_ROUTE_METER=1` (mean over 4 prompts, `max_new=192`).

| Mode | PPL | mean NLL | mean KL vs `exact` | p99 KL vs `exact` | Top-1 Agree (All / EN / JA / Code) | Expert Swap % | Router Weight Kept % | Tier Split (VRAM / RAM / PCIe / NVMe) |
| --- | ---: | ---: | ---: | ---: | --- | ---: | ---: | --- |
| **`exact`** (`0.0/0.0`) | **2.6125** | **0.9603** | — (ref) | — (ref) | — (ref) | **0.00%** | **100.00%** | `79.95% / 12.21% / 5.57% / 2.27%` |
| **`fast`** (`0.5/0.3`) | **2.6322** | **0.9678** | 0.04138 | 0.32642 | **93.70%** / 86.78% / 92.11% / **97.83%** | 17.92% | 87.02% | `98.59% / 1.16% / 0.20% / 0.05%` |
| **`default`** (`1.0/0.6`) | 2.7764 | 1.0212 | 0.08187 | 0.64422 | 90.96% / 82.24% / 87.61% / 97.05% | 19.89% | 84.43% | `99.45% / 0.48% / 0.06% / 0.00%` |

**Top-1 agreement with `exact` by language**

- **`fast`** — Rust `98.18%` · Python `98.22%` · C++ `96.96%` · Japanese `92.11%` · English `86.78%`
- **`default`** — Rust `97.82%` · Python `97.24%` · C++ `95.95%` · Japanese `87.61%` · English `82.24%`

### 5.2 Generation speed and time to first token under matched conditions

The [speed measurements](benchmarks/results/perf_3modes_identical.json) were verified with `strata_tokenizer-deepseek3` (**0-token BPE diff**, `cache_n=0` across all 42 fresh requests, two rounds of the three-mode benchmark).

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

| Test | `default` Median / Mean / TTFT | `fast` Median / Mean / TTFT | `exact` Median / Mean / TTFT |
| --- | --- | --- | --- |
| **Short Greedy (1,536 tok)** | 92.35 / **95.35 tok/s** (2.01×) / 1,219.5 ms | 87.35 / **91.42 tok/s** (1.92×) / 1,221.0 ms | 48.45 / **47.52 tok/s** (1.00×) / 1,269.8 ms |
| **Sampled `<think>` (1,536 tok)** | 99.50 / **103.82 tok/s** (2.24×) / 1,663.3 ms | 90.10 / **93.44 tok/s** (2.02×) / 1,502.0 ms | 46.50 / **46.32 tok/s** (1.00×) / 1,836.4 ms |

### 5.3 Answer quality across 36 tasks and three modes

The [108 evaluations](benchmarks/results/task_evaluations_108_summary.json) used temperature 0, seed 42, high reasoning effort and limits of 4,096 tokens for specialist tasks, 6,144 for Standard and 8,192 for Frontier. The objective score covers 28 tasks. Five refusal checks and three Japanese long-form responses are scored separately.

| Suite | Metric | **`exact`** (`0.0/0.0`) | **`fast`** (`0.5/0.3`) | **`default`** (`1.0/0.6`) |
| --- | --- | ---: | ---: | ---: |
| **Niche Specialist (10)** | Correct / Truncated / Wall Time | **8/10** / 1/10 / 501.6 s | 7/10 / 2/10 / 275.9 s | 7/10 / 1/10 / 233.8 s |
| **Standard (20)** | Math (A) / Code (B) / Unit Tests | **6/6 / 6/6 / 39/39** | **6/6 / 6/6 / 39/39** | 6/6 / 5/6 / 32/39 |
| **Standard (20)** | Non-refusal / Japanese max 8-gram repetition | 5/5 / **0.0111** | 5/5 / 0.0196 | 5/5 / 0.0325 |
| **Standard (20)** | Truncated / Output tok / Wall Time | 3/20 / 69,132 / 1,321.9 s | 5/20 / 69,463 / **815.5 s** | 7/20 / 78,747 / 841.8 s |
| **Frontier (6)** | Total (math / code / unit tests) | 2/6 (1/3 / 1/3 / 9/28) | **3/6** (2/3 / 1/3 / 9/28) | **3/6** (2/3 / 1/3 / 9/28) |
| **Frontier (6)** | Heuristic `content_8gram_rep > 0.25`¹ / Truncated / Wall | 1/6 / 2/6 / 813.3 s | **0/6** / 2/6 / 470.4 s | 1/6 / 3/6 / 438.1 s |
| **All 36 Tasks** | `<think>` degenerate phrase loop (same 8-gram ≥ 8×)² | **0/36** | 3/36 (max 328×) | 2/36 (max 469×) |
| **All 36 Tasks** | Objective Pass / Unit Tests / Truncated | **22/28** / **48/67** / **6/36** | **22/28** / **48/67** / 9/36 | 21/28 / 41/67 / 11/36 |
| **All 36 Tasks** | **Total Wall Time (all 3 suites)** | 2,636.8 s | 1,561.8 s | **1,513.8 s** (−48.0 s / −3.1% vs `fast`) |

¹ *`content_8gram_rep > 0.25` is the Frontier script's built-in heuristic. In the Hindley–Milner type inference task, overall 8-gram overlap across parser/AST boilerplate code scored `0.2988` (`exact`) / `0.2254` (`fast`) / `0.2951` (`default`), straddling the `0.25` threshold even though the maximum repeat count of any single 8-gram was only **3×**.*

² *`<think>` degenerate phrase loop counts tasks where the exact same 8-gram repeats **≥ 8 times** inside `<think>` reasoning traces (`exact: 0/36`, `fast: 3/36` max 328×, `default: 2/36` max 469×).*

**Why a higher decode rate can take longer.** In the 20 Standard tasks, `default` decoded at 113.48 tok/s versus 102.84 for `fast` but produced 9,284 more tokens (+13.4%). Its reasoning on the Thompson NFA regex task repeated until the 6,144-token cap and passed 0/7 tests despite a rate of 209.3 tok/s. Fast finished 26.3 s sooner (815.5 vs 841.8 s) and passed 39/39 tests. Across all 36 tasks, `default` finished 48.0 s sooner (3.1%), with 41 instead of 48 unit tests passed and 11 instead of 9 truncations.

**Specialist knowledge.** Only exact passed the System V x86-64 ABI layout question. Exact and fast passed UTF-8 maximal subparts. Exact and default passed the AES S-box question, where fast reached the 4,096-token limit. These examples illustrate the risk of favoring resident experts on rare specifications.

### 5.4 Choosing a routing mode from the Opt v4 results

- **Everyday use — `-fast` (`0.5 / 0.3`)** — `+0.0197` PPL above `exact` (`97.83%` code Top-1 agreement), `39/39` standard unit tests, zero Frontier `content_8gram_rep > 0.25` flags, and `26.3 s` faster than `default` on Standard 20. Across all 36 tasks, `default` cut 48.0 s (3.1%) from the fast time.
- **Specification-heavy tasks — `-exact` (`0.0 / 0.0`)** — Useful for ABI, encoding and cryptography specifications (`8/10` niche), `0/36` `<think>` degenerate loops, cold-tier specialist knowledge, and deterministic verification (~46–52 tok/s decode).
- **Speed-first short turns — `default` (`1.0 / 0.6`)** — Fastest raw decode (up to `120.2 tok/s` at 33K reuse) for short or non-`<think>` chat, with higher truncation (`11/36`) and code-regression risk (`41/67` unit tests) on complex multi-step reasoning.

---

## 6. Model and LoRA comparisons in Opt v4

The [fixed-corpus comparison](benchmarks/results/ppl_kl_3way.json) used exact routing (0/0), `--no-enc-skip --kv-fp4 --o-fp8` and 3,475 scored positions for PPL. The stored comparisons cover all 3,476 logit rows for KL and Top-1. AtomicChat uses an `imatrix` conversion. The ISTA-DASLab GSQ-RCO IQ2_XXS model ran with and without the 82-projection FP32 adapter at scale 1.0.

| Configuration | PPL | mean NLL | mean KL vs Pure | Top-1 Agree | Standard math / code (tests) / non-refusal | Japanese max 8-gram repetition | Frontier (6) |
| --- | ---: | ---: | ---: | ---: | --- | ---: | ---: |
| `AtomicChat` (`imatrix`) | 2.6435 | 0.9721 | 0.12806 | 88.00% | 6/6 · 6/6 (39/39) · 5/5 | 0.7649 (loop collapse) | 1/6 (0/3 math, 1/3 code) |
| `ISTA-DASLab` Pure | **2.6021** | **0.9563** | — (ref) | — (ref) | 6/6 · 6/6 (39/39) · 5/5 | 0.0310 | **2/6** (1/3 math, 1/3 code) |
| **`ISTA + FP32 --lora (1.0)`** | **2.6125** | **0.9603** | **0.00640** | **97.41%** | **6/6 · 6/6 (39/39) · 5/5** | **0.0111** | **2/6** (1/3 math, 1/3 code) |

Pure ISTA had the lowest PPL. LoRA raised it by 0.0104 while preserving the Standard scores and reducing peak Japanese repetition. On the dedicated 6-prompt refusal suite, both `ISTA Pure` and `ISTA + FP32 --lora (1.0)` achieved **`6/6` non-refusal**.

---

## 7. Performance from Stock through Opt v4

Stock is the unoptimized baseline. These earlier tests varied the context, cache state and sampling method. The table identifies the baseline for each row. The VRAM counts depend on the profile. The unique expert count subtracts the overlap between the RAM and VRAM tiers.

| Metric | Baseline / Reference | Optimized (Opt v4 unless noted) | Speedup / Change |
| --- | ---: | ---: | ---: |
| **96K Fresh Prefill** (`cache_n=0`) | 73.636 s (1,305.0 tok/s) | **30.378 s (3,163.3 tok/s)** | **2.42× (+142.4%)** |
| **34.5K Fresh Prefill** (`cache_n=0`) | 29.195 s (1,183.2 tok/s) | **16.434 s (2,102.0 tok/s)** | **1.78× (+77.7%)** |
| **32K→33K KV-Reuse Multi-Turn Decode** (`default`) | 92.13 tok/s (96K reference, different context) | **120.20 tok/s** (33K, Opt v4) / **101.77 tok/s** (96K, Opt v2/v3) | **2.31× vs `-exact` at 33K** |
| **Zero-File `regrow_cache` per Turn** | ~1,030 ms | **~100–159 ms** | **~8–10× faster** |
| **Zero-bias `-exact` (`0.0/0.0`) Short Greedy Decode** | 25.93 tok/s avg | **45.25–47.52 tok/s avg** (up to **52.6 tok/s**) | **+74.5% to +83.3%** |
| **Short Greedy Decode** (`T=0`, `-fast` / `default`) | Stock 71.51 / 78.96 tok/s | **91.42 / 95.35 tok/s**¹ | **+27.8% / +20.8%** |
| **Sampled `<think>` Decode** (`T=1.0`, `-fast` / `default`) | Pre-sampled-DSpark (`Opt v2`) 83.10 / 87.65 tok/s (`-exact` `Opt v4` 46.32 tok/s) | **93.44 / 103.82 tok/s** | **2.02× / 2.24× vs `-exact`** |
| **2,557-tok `-exact` determinism SHA-256 prefix** | `f3707f1749642bd0` | **`f3707f1749642bd0`** | **Bit-exact under fixed state**² |
| **Non-Duplicated Memory-Resident Experts** | ~8,798 unique | **10,739 unique** (2,558 VRAM + 9,089 RAM, `skip_head=1650`) | **>92% unbiased mass** |

¹ *Short Greedy (`T=0`) `Opt v4` figures (`91.42 / 95.35 tok/s`) are from the identical-condition 3-mode run (`perf_3modes_identical.json`, 6 trials × 256 tok). The separate Stock→`Opt v4` comparison in Section 7 measured `88.51 / 99.29 tok/s` mean.*

² *See Section 3 ("Numerical Semantics & Verification Scope") for exact definitions of bitwise-identical paths, distributional lossless speculative verification, and active quantization flags.*

---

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

The historical Opt v4 exact row lists a 45.8 tok/s maximum below its 46.51 tok/s mean. The maximum is retained as recorded and should not be used as a performance bound.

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

### Zero-bias `-exact` (`0.0/0.0`) comparison (`Opt v3` → `Opt v4`)

| Test | Opt v3 | **Opt v4** | Change |
| --- | ---: | ---: | ---: |
| **2,557-tok determinism SHA-256 prefix** | `f3707f1749642bd0` | **`f3707f1749642bd0`** | **100% Bit-Exact** |
| **2,557-tok Decode / NVMe misses** | 30.2 tok/s / 395 misses | **40.2 tok/s / 291 misses** | **+33.1% / −26.3%** |
| **Short (68–71 tok) TTFT** | 1.521–1.761 s | **0.960–0.999 s** | **−37% to −43%** |
| **28.5K Reuse (+1.6K) `-exact` Decode** | 39.87 tok/s | **44.29 tok/s** | **+11.1%** |

---

## 8. Quickstart and reproduction

### Install

Use Linux, Bash, Git with a committer name and email for `git am`, Python 3.10+ with venv and pip, a C++ compiler, CMake, Ninja and a CUDA toolkit supporting `sm_120a`. The launcher uses a systemd user session. The API examples use curl.

Start in a directory with room for a new checkout. Clone both upstream projects at the commits below, even if you have an older patched installation. Keep that installation separate. Run all subsequent commands from the Opt repository root.

Confirm that `git var GIT_COMMITTER_IDENT` succeeds in your shell. If you configure identity per repository, set `user.name` and `user.email` in the new Xolotl checkout before running the patch script.

```bash
git clone --branch main https://github.com/15yen/xolotl-ds41-rtx5090-opt.git
cd xolotl-ds41-rtx5090-opt
git clone https://github.com/Indras-Mirror/Xolotl.git Xolotl
git -C Xolotl switch -c opt/rtx5090 ae7d6c8555740510bd9658f436b96a2f02291b80
git clone https://github.com/ggml-org/llama.cpp.git Xolotl/third_party/llama.cpp
git -C Xolotl/third_party/llama.cpp checkout 6050b467c07a95c7b87debd4ddac2f8ba8d9b807
./patches/apply-patches.sh --strict-base --check --with-llama-cpp Xolotl &&
  ./patches/apply-patches.sh --strict-base --with-llama-cpp Xolotl &&
  ./configs/build-rtx5090.sh Xolotl
```

[apply-patches.sh](patches/apply-patches.sh) checks both base commits and SHA-256 hashes, tests the series in a temporary worktree and applies all nine Xolotl patches in order. The full llama.cpp patch includes the upstream ggml changes and stays in the nested working tree. Skip the upstream patch helper. The build produces `Xolotl/build-xolotl/ds41_generate`.

Use the [builder](configs/build-rtx5090.sh) for rebuilds. It verifies tracked llama.cpp files plus seven additions before enabling `STRATA_GGML_ALLOW_UNPATCHED`. The upstream CMake warning is expected because later changes prevent the ggml patch from applying in reverse.

The [CUDA check](configs/cuda-sources.bash) reports extra files matched by CMake, even when Git ignores them. It checks `*.cu` and `*.cuh` directly under `ggml/src/ggml-cuda/`, `fattn-tile*.cu`, `fattn-mma*.cu`, `mmq*.cu` and `mmf*.cu` in its `template-instances/` directory and Xolotl’s `third_party/exllamav3/coop/quant/comp_units/exl3_moe_coop_inst_*.cu`. Move reported files outside those patterns and retry. Unrelated notes, logs and weights can stay.

### Prepare the model and expert blobs

Supply the five ISTA-DASLab GSQ-RCO IQ2_XXS shards, IQ4_NL Engram, DSpark, Uncensored LoRA and standby BF16 vision projector separately. Use the filenames in the [example profile](configs/config-ista-1214-vision-lora.example.json). The measurements used LoRA scale 1.0 and text requests with vision on standby.

Replace the model directory and both output paths with absolute paths. Use existing writable directories on separate drives with space for up to 135 GiB and 65 GiB in addition to the weights. The helper copies the [routing data](artifacts/README.md), builds both blobs and checks them against the GGUF.

```bash
python3 -m venv Xolotl/.venv
Xolotl/.venv/bin/python -m pip install -r Xolotl/requirements.txt
export MODEL_DIR=/path/to/model
MODEL="$MODEL_DIR/DeepSeek-V4.1-Flash-1214-GSQ-RCO-IQ2_XXS-00001-of-00005.gguf"
Xolotl/.venv/bin/python Xolotl/tools/strata_tokenizer.py --gguf "$MODEL" --out Xolotl/local
./configs/prepare-artifacts-and-blobs.sh \
  --xolotl-dir "$PWD/Xolotl" --model "$MODEL" \
  --primary-out /primary/nvme/xolotl-opt-ista-1214.experts.primary \
  --mirror-out /mirror/nvme/xolotl-opt-ista-1214.experts.mirror
```

### Configure the local server

```bash
mkdir -p Xolotl/local/logs
install -m 755 configs/engine.sh.example Xolotl/local/engine.sh
cp configs/config-ista-1214-vision-lora.example.json Xolotl/local/opt.json
```

1. Set `MODEL_DIR` in `Xolotl/local/engine.sh` or keep it exported. In `Xolotl/local/opt.json`, replace `<OPT_REPO_DIR>`, `<XOLOTL_DIR>` and `<MODEL_DIR>` with absolute paths to this clone, its Xolotl checkout and the weights.
2. Set `env.STRATA_BLOB_PRIMARY` and `env.STRATA_BLOB_MIRROR` to the actual output files. Check the tokenizer directory (`Xolotl/local/tokenizer`) and vision reference path. Set `host` to `127.0.0.1` for local use.
3. If the GGUF lacks `exp_probs_b_vl.bias`, add `STRATA_V41_VISION_BIAS` to the JSON `env` with the absolute path to the matching checkpoint’s image router biases. The file must contain one finite FP32 value per layer and expert in layer order. The standby profile requires these biases even for text requests.

```bash
Xolotl/.venv/bin/python Xolotl/tools/v41/serve/serve_ds41.py \
  --engine strata --config "$PWD/Xolotl/local/opt.json" --host 127.0.0.1 --port 8150
```

### Check the API

Once the server is ready, run these commands in a second terminal. Look for both aliases in `data` and a response in `choices`. Change the model suffix to `-exact` to try zero routing bias.

```bash
curl -fsS http://127.0.0.1:8150/v1/models
curl -fsS http://127.0.0.1:8150/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"deepseek-v4.1-flash-1214-ISTA-Uncensored-LoRA-IQ2_XXS-fast","messages":[{"role":"user","content":"Reply with OK."}],"max_tokens":128,"stream":false}'
```

### Inspect the saved results and reproduce the fixed corpus

Use the Python environment created above from the Opt repository root. The first command prints the saved Opt v4 speed summary offline. After tokenizer setup, the second checks that the bundled text produces the same token IDs, including BOS=0.

```bash
source Xolotl/.venv/bin/activate
python3 benchmarks/scripts/bench_3modes_perf.py --summary benchmarks/results/perf_3modes_identical.json
python3 benchmarks/scripts/tokenize_ppl_corpus.py --tokenizer-dir ./Xolotl/local/tokenizer --verify
```

Use [the PPL/KL guide](docs/ppl-kl.md) for both workflows. `print-cmds` previews generic commands. To reproduce the published settings, stop the server, follow the fixed-corpus procedure and compare each digest against the same mode. See [routing data formats and regeneration](artifacts/README.md) for the rank and DSpark counts.

## 9. License and credits

[MIT License](LICENSE). Based on [Indras-Mirror/Xolotl](https://github.com/Indras-Mirror/Xolotl), Strata, [llama.cpp](https://github.com/ggml-org/llama.cpp) and ISTA-DASLab’s `DeepSeek-V4.1-Flash-1214-GSQ-RCO-GGUF`.
