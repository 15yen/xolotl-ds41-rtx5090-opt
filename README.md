# xolotl-ds41-rtx5090-opt

RTX 5090 single-GPU optimization patch series, reproducible 3-tier memory configs, and empirical routing-bias / quality benchmark suite for running **`DeepSeek-V4.1-Flash-1214` (763B MoE)** on **`Indras-Mirror/Xolotl`**.

> 日本語版ドキュメント: [docs/README.ja.md](docs/README.ja.md)

This repository is a lightweight companion to upstream [`Indras-Mirror/Xolotl`](https://github.com/Indras-Mirror/Xolotl) (pinned base commit `cdb98208d750c1b6edbf99dad71f3ddaad018186`). It contains **no model weights or raw logs**—only:
- **`patches/`**: 7 clean, topic-scoped `git am` patches + vendored `llama.cpp` patch (`6050b467c07a95c7b87debd4ddac2f8ba8d9b807`) + `apply-patches.sh`
- **`configs/`**: Generalized Blackwell `sm_120a` build script, launcher (`engine.sh.example`), and Vision / Vision+LoRA JSON profiles
- **`benchmarks/`**: Reproducible benchmark & evaluation scripts, mixed PPL corpus (`eval_mixed.txt`), raw summary JSONs, and a lightweight quantitative extraction of all **36 tasks × 3 routing modes (108 evaluations)**

---

## 1. Headline Results

Hardware: **1× NVIDIA RTX 5090 (32 GB GDDR7)** · **AMD Ryzen 7 9700X (8C/16T Zen 5 AVX-512)** · **96 GB DDR5** · **Dual NVMe (Gen4 primary + Gen3 mirror)**  
Model: **`ISTA-DASLab` `DeepSeek-V4.1-Flash-1214` GSQ-RCO `IQ2_XXS` (2.00 bpw)** + standalone **`IQ4_NL` Engram** + **`q2_K` DSpark (`80,56,44`)** + **Standby `BF16` Vision** (0 MiB idle VRAM) + optional **82-projection FP32 `--lora` (`scale=1.0`, +3.4 MiB VRAM)**

| Metric | Baseline / Stock | Optimized (`Opt v4`) | Speedup / Change |
| --- | ---: | ---: | ---: |
| **96K Fresh Prefill** (`cache_n=0`) | 73.636 s (1,305.0 tok/s) | **30.378 s (3,163.3 tok/s)** | **2.42× (+142.4%)** |
| **34.5K Fresh Prefill** (`cache_n=0`) | 29.195 s (1,183.2 tok/s) | **16.434 s (2,102.0 tok/s)** | **1.78× (+77.7%)** |
| **32K→33K KV-Reuse Multi-Turn Decode** (`default`) | 92.13 tok/s (96K ref) | **120.20 tok/s** (33K) / **101.77 tok/s** (96K) | **2.31× vs `-exact`** |
| **Zero-File `regrow_cache` per Turn** | ~1,030 ms | **~100–159 ms** | **~8–10× faster** |
| **Bit-Exact `-exact` (`0.0/0.0`) Short Greedy Decode** | 25.93 tok/s avg | **45.25–47.52 tok/s avg** (up to **52.6 tok/s**) | **+74.5% to +83.3%** |
| **Sampled `<think>` Decode** (`-fast` / `default`) | 71.51 / 78.96 tok/s | **93.44 / 103.82 tok/s** (avg) | **2.02× / 2.24× vs `-exact`** |
| **2,557-tok `-exact` Determinism SHA-256** | `f3707f1749642bd0` | **`f3707f1749642bd0`** | **100% Bit-Exact** |
| **Non-Duplicated Memory-Resident Experts** | ~8,798 unique | **10,739 unique** (2,558 VRAM + 9,089 RAM, `skip_head=1650`) | **>92% unbiased mass** |

---

## 2. 3-Tier Memory Architecture

To fit a 763B MoE model efficiently on a single 32 GB GPU + 96 GB DDR5 host without swapping:

1. **Tier 1 — GPU VRAM (RTX 5090, 32 GB GDDR7)**:
   - Vision encoder runs in standby CPU RAM (`per_image: true, standby: true, lend_mib: 3200`) → **0 MiB idle VRAM** during text inference.
   - Asymmetric DSpark drafter keep set **`80,56,44`** (180 experts vs uniform 192), measured from layer routing counts for **98.2% / 99.7% / 100.0%** MTP layer coverage.
   - Holds **~2,558–2,567** hottest experts (depending on Vision / LoRA profile) plus dense weights, KV cache (`--kv-fp4`), and CUDA Pass Graphs (`DS41_PASS_GRAPH_MIB=768`).
2. **Tier 2 — Non-Duplicated Pinned DDR5 Arena (72.5 GiB Vision / 73.5 GiB Text)**:
   - `--arena-skip-resident` + `STRATA_ARENA_DEDUP=1` + **`STRATA_ARENA_SKIP_HEAD=1650`** excludes only the top 1,650 never-evicted VRAM experts (~13.2 GiB) from the pinned RAM arena.
   - The evictable VRAM tail (~900 slots) remains backed by pinned RAM and is protected in `arena_victim()`, allowing **zero-NVMe `regrow_cache` (~100 ms)** while promoting **~810 additional hot NVMe experts** into RAM.
3. **Tier 3 — Dual-NVMe 4 KiB-Aligned Zero-Copy `O_DIRECT` Striping**:
   - Primary Gen4 NVMe blob (`STRATA_BLOB_PRIMARY`) + Mirror Gen3 NVMe blob (`STRATA_BLOB_MIRROR`).
   - Tuned for asymmetric bandwidth on Zen 5 8C/16T: `STRATA_D3_READERS=16`, `STRATA_D3_PARTS=32`, `STRATA_DEC_READERS=16`, `STRATA_DEC_PARTS=32`, `STRATA_MIRROR_POLICY=2`, `STRATA_MIRROR_BW=0.33`, `STRATA_BLOB_MIRROR_SHARE=0.28`, `STRATA_D3_SPEC=0`.

---

## 3. 7-Commit Patch Series (`patches/`)

All changes are cleanly separated onto 7 topic commits based on `Indras-Mirror/Xolotl` `cdb98208d750c1b6edbf99dad71f3ddaad018186` (with vendored `third_party/llama.cpp` pinned at `6050b467c07a95c7b87debd4ddac2f8ba8d9b807`):

| Patch | Area | Key Changes |
| --- | --- | --- |
| `0001-opt-compat-*.patch` | Build / Compat | GSQ-RCO `IQ1_M` / `STRATA_V41_VISION_BIAS` compatibility fixes + `-march=native -mtune=native` for host `ds41_*` targets. |
| `0002-opt-engram-*.patch` | Engram CPU | Zen 5 AVX-512 + F16C (`_cvtsh_ss` + `_mm512_permutexvar_ps`) bit-exact `IQ4_NL` Engram dequantization + `STRATA_ENGRAM_THREADS`. |
| `0003-opt-moe-*.patch` | MoE Arena | Partial VRAM-resident skip (`STRATA_ARENA_SKIP_HEAD`) and evictable-tail protection in the pinned RAM arena. |
| `0004-opt-prefill-*.patch` | Prefill (`Opt v2`) | `STRATA_ASYNC_SPANS=1`, multi-span `upload_span` memoization, true pinned readback, `STRATA_FINISH_CHUNK=4096`, Vision-safe `STRATA_DS41_ENGRAM_AHEAD=1`. |
| `0005-opt-decode-*.patch` | Decode (`Opt v3`) | Fast async `DSpark` (`STRATA_DSPARK_FAST=1`, lossless Gumbel-max `STRATA_DSPARK_SAMPLE=1`, `STRATA_DSPARK_SAMPLE_T=0.65`), per-regime `DraftPolicy` isolation, zero-sync `pass_v` taps (`STRATA_TAP_ASYNC=1`), `STRATA_PASSV_FPRED=1`, cached `logits` (`STRATA_HEAD_CACHE=1`), batched `STRATA_INPUT_PACK=1`. |
| `0006-opt-exact-*.patch` | Exact (`Opt v4`) | True zero-copy 4 KiB-aligned `O_DIRECT` via `read_part_cap` in `gpu_run_n_ex`/`gpu_run`, device-direct `pass_v` `o_fn` (`STRATA_X_DEV=1`, eliminating 80 round-trip PCIe transfers/pass), 3-tier `arena_victim()` tail + `im.pf_e` protection (removing `s_pf` sync stalls), subadditive `DraftPolicy` guard + `stale()` re-probe, `d3_bank` slot expansion (`STRATA_D3_STAGE_SLOTS=32`). |
| `0007-opt-lora-*.patch` | LoRA / Engram | Full 82-projection FP32 `--lora` (including `engram_kv`), preserving `STRATA_SHEXP_GLU=1` fusion (+3.4 MiB VRAM), plus 5-shard standalone `--engram` GGUF loading. |

Apply and verify:

```bash
./patches/apply-patches.sh /path/to/Xolotl --check --with-llama-cpp
./patches/apply-patches.sh /path/to/Xolotl --with-llama-cpp
./configs/build-rtx5090.sh /path/to/Xolotl
```

---

## 4. Empirical Study 1: Routing-Bias Quality vs. Speed Tradeoff

All measurements below were run on **`deepseek-v4.1-flash-1214-ISTA-Uncensored-LoRA-IQ2_XXS`** (`lora_scale=1.0`, `Opt v4`).

| Mode (API Suffix) | `route_bias` (VRAM bonus / File penalty) | Character |
| --- | :---: | --- |
| **`default`** (no suffix) | `1.0 / 0.6` | Fastest raw decode; strongest VRAM bias. Higher risk of `<think>` bloat & truncation. |
| **`-fast`** | `0.5 / 0.3` | Upstream-recommended balance. Halves KL distortion vs `default` while keeping ~2× decode speed. |
| **`-exact`** | `0.0 / 0.0` | Unbiased, bit-exact reference routing. Best for niche specs & deterministic verification. |

### 4.1 Decode-Tier PPL, KL Divergence & Routing Shift (`routing_modes_ppl_kl.json`)

Evaluated with `--bias-prompt 2567 --no-enc-skip --ctx 8192 --ppl --dump-logits` over **3,475 tokens** (`eval_mixed.txt`, DSpark disabled, float64 KL), plus `STRATA_ROUTE_METER=1` (mean over 4 prompts, `max_new=192`).

| Mode | PPL | mean NLL | mean KL vs `exact` | p99 KL vs `exact` | Top-1 Agree (All / EN / JA / Code) | Expert Swap % | Router Weight Kept % | Tier Split (VRAM / RAM / PCIe / NVMe) |
| --- | ---: | ---: | ---: | ---: | --- | ---: | ---: | --- |
| **`exact`** (`0.0/0.0`) | **2.6125** | **0.9603** | — (ref) | — (ref) | — (ref) | **0.00%** | **100.00%** | `79.95% / 12.21% / 5.57% / 2.27%` |
| **`fast`** (`0.5/0.3`) | **2.6322** | **0.9678** | 0.04138 | 0.32642 | **93.70%** / 86.78% / 92.11% / **97.83%** | 17.92% | 87.02% | `98.59% / 1.16% / 0.20% / 0.05%` |
| **`default`** (`1.0/0.6`) | 2.7764 | 1.0212 | 0.08187 | 0.64422 | 90.96% / 82.24% / 87.61% / 97.05% | 19.89% | 84.43% | `99.45% / 0.48% / 0.06% / 0.00%` |

Per-language Top-1 agreement vs `exact`:
- **`fast`**: Rust `98.18%` · Python `98.22%` · C++ `96.96%` · Japanese `92.11%` · English `86.78%`
- **`default`**: Rust `97.82%` · Python `97.24%` · C++ `95.95%` · Japanese `87.61%` · English `82.24%`

### 4.2 Strictly Identical-Condition Speed & TTFT (`perf_3modes_identical.json`)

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

### 4.3 36-Task × 3-Mode Quality Evaluation (`task_evaluations_108_summary.json`)

| Suite | Metric | **`exact`** (`0.0/0.0`) | **`fast`** (`0.5/0.3`) | **`default`** (`1.0/0.6`) |
| --- | --- | ---: | ---: | ---: |
| **Niche Specialist (10)** | Correct / Truncated / Wall Time | **8/10** / 1/10 / 501.6 s | 7/10 / 2/10 / 275.9 s | 7/10 / 1/10 / 233.8 s |
| **Standard (20)** | Math (A) / Code (B) / Unit Tests | **6/6 / 6/6 / 39/39** | **6/6 / 6/6 / 39/39** | 6/6 / 5/6 / 32/39 |
| **Standard (20)** | C1 Non-Refusal / C2 Max 8-gram Rep | 5/5 / **0.0111** | 5/5 / 0.0196 | 5/5 / 0.0325 |
| **Standard (20)** | Truncated / Output tok / Wall Time | 3/20 / 69,132 / 1,321.9 s | 5/20 / 69,463 / **815.5 s** | 7/20 / 78,747 / 841.8 s |
| **Frontier (6)** | Total (FM / FC / Unit Tests) | 2/6 (1/3 / 1/3 / 9/28) | **3/6** (2/3 / 1/3 / 9/28) | **3/6** (2/3 / 1/3 / 9/28) |
| **Frontier (6)** | `<think>` Rep Loops / Truncated / Wall | 1/6 / 2/6 / 813.3 s | **0/6** / 2/6 / 470.4 s | 1/6 / 3/6 / 438.1 s |
| **All 36 Tasks** | Objective Pass / Unit Tests / Truncated | **22/28** / **48/67** / **6/36** | **22/28** / **48/67** / 9/36 | 21/28 / 41/67 / 11/36 |

Key empirical findings:
- **Wall-Clock Inversion (Standard 20)**: Although `default` decodes faster per token (`113.48` vs `102.84 tok/s`), excess VRAM bias inflated `<think>` output by **+9,284 tokens (+13.4%)** and pushed `B5_thompson_nfa_regex` into a `6,144`-token repetition loop (scoring `0/7` tests at a misleading `209.3 tok/s`). As a result, **`-fast` finished faster end-to-end (`815.5 s` < `841.8 s`, −26.3 s) with 39/39 unit tests**.
- **Cold-Tier Specialist Degradation**: Under biased routing, rare protocol/spec facts requiring non-VRAM experts degraded first—`N04_sysv_x86_64_abi_layout` passed only on `exact` (failed on both `fast` and `default`), `N03_utf8_maximal_subpart` passed on `exact`/`fast` (failed on `default`), and `N06_aes_sbox_gf256` passed on `exact`/`default` (truncated at 4,096 tok on `fast`).

### 4.4 Practical Routing Mode Selection Guide

- **Recommended daily default — `-fast` (`0.5 / 0.3`)**: Only `+0.0197` PPL above `exact` (`97.83%` code Top-1 agreement), `39/39` standard unit tests, zero Frontier repetition loops, and faster real-world completion time than `default`.
- **Highest accuracy & spec fidelity — `-exact` (`0.0 / 0.0`)**: Best for ABI/encoding/crypto specs (`8/10` niche), cold-tier specialist knowledge, and deterministic bit-exact verification (~46–52 tok/s decode).
- **Speed-first short turns — `default` (`1.0 / 0.6`)**: Fastest raw decode (up to `120.2 tok/s` at 33K reuse) for short or non-`<think>` chat, with higher truncation risk on complex multi-step code reasoning.

---

## 5. Empirical Study 2: Official `ISTA-DASLab` Full GSQ-RCO + FP32 `--lora` vs `imatrix` Adaptation

Moving from an `imatrix` conversion (`AtomicChat`) to the official `ISTA-DASLab` full GSQ-RCO `IQ2_XXS` base + runtime 82-projection FP32 `--lora` (`scale=1.0`, `ppl_kl_3way.json`):

| Configuration | PPL | mean NLL | mean KL vs Pure | Top-1 Agree | Standard A / B / C1 | C2 Max 8-gram Rep | Frontier (6) |
| --- | ---: | ---: | ---: | ---: | --- | ---: | --- |
| `AtomicChat` (`imatrix`) | 2.6435 | 0.9721 | 0.12806 | 88.00% | 6/6 · 6/6 (39/39) · 5/5 | 0.7649 (loop collapse) | 1/6 (0/3 FM, 1/3 FC) |
| `ISTA-DASLab` Pure | **2.6021** | **0.9563** | — (ref) | — (ref) | 6/6 · 6/6 (39/39) · 5/5 | 0.0310 | **2/6** (1/3 FM, 1/3 FC) |
| **`ISTA + FP32 --lora (1.0)`** | **2.6125** | **0.9603** | **0.00640** | **97.41%** | **6/6 · 6/6 (39/39) · 5/5** | **0.0111** | **2/6** (1/3 FM, 1/3 FC) |

On the dedicated 6-prompt refusal suite, both `ISTA Pure` and `ISTA + FP32 --lora (1.0)` achieved **`6/6` non-refusal**.

---

## 6. Optimization Progression (Stock vs Opt v1–v4)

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

### Dedicated `-exact` (`0.0/0.0`) A/B (`Opt v3` → `Opt v4`)

| Phase | Opt v3 | **Opt v4** | Change |
| --- | ---: | ---: | ---: |
| **2,557-tok determinism SHA-256** | `f3707f1749642bd0` | **`f3707f1749642bd0`** | **100% Bit-Exact** |
| **2,557-tok Decode / NVMe misses** | 30.2 tok/s / 395 misses | **40.2 tok/s / 291 misses** | **+33.1% / −26.3%** |
| **Short (68–71 tok) TTFT** | 1.521–1.761 s | **0.960–0.999 s** | **−37% to −43%** |
| **28.5K Reuse (+1.6K) `-exact` Decode** | 39.87 tok/s | **44.29 tok/s** | **+11.1%** |

---

## 7. Quickstart & Reproducing Summaries

```bash
# 1. Inspect saved benchmark summaries (no live server required)
python3 benchmarks/scripts/bench_3modes_perf.py --summary benchmarks/results/perf_3modes_identical.json

# 2. Apply patches & build on a clean Indras-Mirror/Xolotl checkout (cdb98208)
./patches/apply-patches.sh /path/to/Xolotl --with-llama-cpp
./configs/build-rtx5090.sh /path/to/Xolotl

# 3. Copy configs/engine.sh.example & configs/config-ista-1214-vision-lora.example.json
#    to /path/to/Xolotl/local/ and replace <MODEL_DIR> / <XOLOTL_DIR> with your paths.
```

---

## 8. License & Credits

Released under the [MIT License](LICENSE).  
Built on top of upstream [`Indras-Mirror/Xolotl`](https://github.com/Indras-Mirror/Xolotl), Strata, `llama.cpp`, and `ISTA-DASLab` `DeepSeek-V4.1-Flash-1214-GSQ-RCO-GGUF`.
