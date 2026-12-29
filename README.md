# Xolotl Opt v6 for RTX 5090

[日本語](docs/README.ja.md) · [Choose a mode](#2-choosing-between-fast-and-exact) · [Hardware and memory](#3-hardware-and-memory) · [Install from main](#6-quickstart-and-reproduction)

Run **DeepSeek-V4.1-Flash-1214** (763B MoE) text inference with [Xolotl](https://github.com/Indras-Mirror/Xolotl) on one 32 GB RTX 5090. The tested system pairs a Ryzen 7 9700X with 96 GB of DDR5 and two NVMe drives.

## 1. What changes in Opt v6?

Opt v6 speeds up long prompts and follow-up edits by reusing experts on the GPU and overlapping reads with transfers. GSQ-RCO IQ2_XXS and the default, fast and exact model names are unchanged.

**The standard setup uses about 15.1 GiB more SSD space than v5** for the larger mirror (+13.15 GiB) and the DSpark cache (+1.95 GiB). Extra RAM retention is optional and off by default. When upgrading, keep your Primary blob and [regenerate the mirror at a new path](#prepare-the-model-and-expert-blobs).

### Standard prefill performance in fast mode

The first request processed **98,304 uncached tokens at 5,276.4 tok/s** and generated 128 tokens. The next three requests extended the same conversation. Both versions used LoRA at 1.0, vision on standby and greedy decoding with reasoning off.

| New input | Reused tokens | v5 (tok/s) | v6 (tok/s) | Speed increase |
|---|---:|---:|---:|---:|
| 98,304 tokens | 0 | 3,770.3 | 5,276.4 | +39.9% |
| +1,024 tokens | 98,304 | 327.9 | 359.6 | +9.7% |
| +6,144 tokens | 99,328 | 860.8 | 1,143.3 | +32.8% |
| +35 tokens | 105,472 | 29.6 | 32.0 | +8.2% |

The v5 baseline uses the median of three runs on a local build after an upstream update. We measured v6 once with one mirror, a warm DSpark cache and extra RAM retention off. Percentages use unrounded prefill times. The older 96,092-token test below used a different prompt and a one-token reply.

### Previous standard benchmarks

In fast mode, the Opt v5 release increased decode speed with reasoning from **93.44 to 106.78 tok/s (+14.3%)** and prefill speed on a fresh 32K prompt from **2,633.2 to 3,307.1 tok/s (+25.6%)**.

Each column shows **Opt v4 → published Opt v5**. Rates are in tok/s and time to first token (TTFT) is in seconds. We compared one [saved v4 run](benchmarks/results/perf_3modes_identical.json) with one new run of the [same benchmark](benchmarks/scripts/bench_3modes_perf.py) on a single RTX 5090 capped at 450 W.

| Workload | fast | exact | default (no suffix) |
|---|---:|---:|---:|
| Decode with reasoning | 93.44 → 106.78 | 46.32 → 53.13 | 103.82 → 126.07 |
| Fresh 32K prefill | 2,633.2 → 3,307.1 | 2,620.4 → 3,234.4 | 2,256.7 → 2,736.3 |
| Fresh 32K TTFT (s) | 12.53 → 9.99 | 12.59 → 10.21 | 14.60 → 12.06 |
| Short greedy decode | 91.42 → 105.69 | 47.52 → 51.14 | 95.35 → 109.96 |
| Decode after adding ~1K to 32K | 90.10 → 102.40 | 52.00 → 54.20 | 120.20 → 119.30 |

- For **decode with reasoning** (3 × 512 tokens, high effort, temperature 1.0, `top_p` 0.95) and **short greedy decode** (6 × 256 tokens, no reasoning, temperature 0), we divided total output tokens by total generation time for each set. In fast mode, median TTFT for short greedy replies rose by about 10 ms.
- **Prefill** measures input processing. The fresh request read 32,768 tokens with no reuse and generated 128. TTFT runs from request submission to the first nonempty text. The greedy reply after the append was 256 tokens long. In default mode, decode slowed slightly and v5 reused one extra token. Reuse matched in fast and exact.

In a separate prefill test, the Opt v5 release in fast mode processed **96,092 uncached tokens at 4,016.9 tok/s** with a one-token reply.

### Loading and extending long conversations (Opt v4 → v5)

With 96K of history, **the first response started about eight seconds sooner** in fast and exact. The three follow-ups that reused the history took **3.75 s less in fast** and **3.22 s less in exact**.

We compared Opt v4 with **the build just before the Opt v5 release**. The release added recovery after a failed prefetch.

| 96K conversation | fast (v4 → v5) | exact (v4 → v5) |
|---|---:|---:|
| Initial prefill (98,304 in, 128 out, tok/s) | 2,904 → 3,791 | 2,901 → 3,764 |
| Initial TTFT | 34.01 s → 26.09 s | 34.05 s → 26.27 s |
| Decode after a 1K append (1,024 out, tok/s) | 132.9 → 162.6 | 59.6 → 64.1 |
| Total API time for three follow-ups | 23.41 s → 19.66 s (16.02% less time) | 34.42 s → 31.21 s (9.34% less time) |

Each long-context result averages two pairs run in opposite version order. Both versions used adaptive DSpark cost learning, temperature 0 and seed 42 with reasoning off. Input, reuse and output lengths matched. **Decode here excludes the first token.**

After the 96K read, we added 1,024 tokens, then 6,144 (128 out), then a 35-token check (7 out). API time runs from submission to stream completion, excluding startup and pauses. Both orders showed overall savings, but two pairs cannot establish typical variation. Percentages use unrounded means.

On the 6K append, fast cut API time from 10.768 to 8.756 s as decode rose from 71.33 to 86.77 tok/s. In exact mode, API time fell from 12.321 to 10.626 s, mostly because the first token arrived sooner. The decode rate rose from 34.60 to 35.73 tok/s. On the short check, exact TTFT **increased by 19.1 ms** on average.

For **32K and 192K**, we timed the initial request and a single 1,024-token append. The two replies contained 1 and 512 tokens at 32K, and 128 and 1,024 at 192K. Compare versions within each row.

| History | Mode | Initial API time (v4 → v5) | 1K append (v4 → v5) | Append time saved |
|---|---|---:|---:|---:|
| 32K | fast | 16.97 s → 14.22 s | 8.31 s → 7.18 s | 13.59% |
| 32K | exact | 16.68 s → 14.22 s | 13.43 s → 12.44 s | 7.39% |
| 192K | fast | 65.91 s → 49.87 s | 12.05 s → 10.25 s | 14.94% |
| 192K | exact | 68.81 s → 52.07 s | 21.78 s → 19.70 s | 9.51% |

## 2. Choosing between fast and exact

Use the suffix on the model name in your API request. The two aliases share the weights, KV cache format and quantized dense layers. They differ in how strongly the router favors experts already on the GPU.

| API suffix | VRAM bonus / file penalty | When to use it |
|---|---:|---|
| `-fast` | 0.5 / 0.3 | Iterating on a large codebase, reading documents or producing long responses where expert transfers add latency. |
| `-exact` | 0 / 0 | Checking a response without residency bias, especially when a rarely selected expert could matter. |
| No suffix (default) | 1.0 / 0.6 | The routing settings in the supplied profiles. |

A positive bias makes transfers less frequent by changing expert selection. Exact removes that bias while retaining FP4 KV, FP8 attention output and q6_K dense weights. It can take longer to answer and can still produce errors.

### Fixed-input accuracy

In a fixed CLI comparison with DSpark disabled, the v6 engine matched v5 byte for byte on all 3,476 rows of full-vocabulary FP32 logits within each mode. On 3,475 scored positions, PPL was **2.632181 in fast** and **2.612507 in exact**. Fast and exact agreed on the top token at 3,256 positions (93.70%). With live DSpark and long histories, draft lengths and outputs can vary.

In separate fast tests with extra RAM enabled and the same experts stored across two mirror files, all five coding tasks passed (32/32 tests). All five English and Japanese maintenance tasks passed after one required a second edit. These small samples complement the historical benchmarks below.

On the [mixed public corpus](benchmarks/scripts/ppl_corpus/eval_mixed.i32), fast PPL was **0.75% higher than exact** in both versions across 3,475 scored positions. Within each mode, all 3,476 full-vocabulary rows of FP32 logits matched byte for byte between Opt v4 and the Opt v5 release.

| Mode | PPL (v4 → v5) | Mean KL(v4 ‖ v5) | Top-1 agreement |
|---|---:|---:|---:|
| fast | 2.632181 → 2.632181 | 0 | 100% |
| exact | 2.612507 → 2.612507 | 0 | 100% |

Lower PPL means the model assigned more probability to the actual continuation on average. Top-1 agreement here means both versions preferred the same next token. They can agree on an incorrect answer. See the [PPL/KL guide](docs/ppl-kl.md) for the CLI settings, reference digests and scoring range.

### What changes with a long conversation?

We used the same pre-release Opt v5 build as in the long conversation tests. We reused 112,675 cached tokens and appended a separate 6,143-token input. The sample covered 64 positions each in English, Japanese, Rust, Python and C++.

| Mode | PPL (v4 → v5) | Mean KL(v4 ‖ v5) | Top-1 agreement | Correct next tokens (v4 → v5) |
|---|---:|---:|---:|---:|
| fast | 4.2474 → 4.2766 (+0.69%) | 0.003861 | 312/320 | 220 → 221 |
| exact | 4.2346 → 4.2072 (−0.65%) | 0.004005 | 312/320 | 220 → 221 |

Fast PPL rose in all five domains. Exact improved overall but also rose in English. Neither mode had a byte-identical full row in this sample. Cache capacity and generated text varied, so these data cannot isolate a single cause. Matching the fixed corpus does not guarantee identical free-form answers in a running conversation.

### Code generation and maintenance

In the [standard coding benchmark](benchmarks/scripts/eval_quality_ab.py), fast passed **6/6 tasks and 39/39 unit tests** in both Opt v4 and the Opt v5 release. These tasks differ from the three prompts used to time reasoning.

The table shows **a separate run** with saved Opt v4 answers and answers from the pre-release Opt v5 build. We scored 13 tasks once per mode and version. Maintenance required finding, reading, editing and submitting code. The six coding tasks have their own unit tests.

| Outcome | fast (v4 → v5) | exact (v4 → v5) |
|---|---:|---:|
| Maintenance completed at 32K, 96K and 192K | 3/3 → 3/3 | 3/3 → 3/3 |
| Coding tasks passed | 5/6 → 6/6 | 6/6 → 5/6 |
| Coding unit tests passed | 32/39 → 39/39 | 39/39 → 36/39 |
| Range function checks passed | 532/532 → 532/532 | 532/532 → 532/532 |
| Japanese long-form responses meeting the stability criteria | 0/3 → 0/3 | 0/3 → 0/3 |

- **Fast** gained a pass on the Thompson NFA regular expression engine. On the 96K maintenance task, a visible test caught a calculation error and a second edit was needed.
- **Exact** unpacked two eviction values into three variables in an LRU cache with expiry and byte limits. It passed 4/7 tests. Its bounded queue fix passed all six tests despite repeated reasoning.

Some Japanese responses hit the output limit. Use tests to decide whether to accept a code change. The sample is too small to estimate how often either mode makes errors or repeats itself.

## 3. Hardware and memory

The supplied [launcher](configs/engine.sh.example) targets a single-GPU Linux host. It keeps frequently selected experts close to the GPU and reads less frequent ones from disk. Drive bandwidth, available memory and the model profile all affect latency.

| Component | Tested configuration |
|---|---|
| GPU | NVIDIA RTX 5090, 32 GB GDDR7, Blackwell `sm_120a` |
| CPU | AMD Ryzen 7 9700X, 8 cores / 16 threads, Zen 5 AVX-512 and F16C |
| Host memory | 96 GB DDR5, 93.1 GiB Linux MemTotal, 72.5 GiB pinned expert arena |
| Storage | Gen4 primary and Gen3 mirror NVMe drives, with a 135 GiB Primary budget, a 78.15 GiB mirror and a separate 1.95 GiB DSpark cache, plus model weights |
| Toolchain | Ubuntu 26.04.1, CUDA 13.5, GCC 15.2, CMake 4.4.3 and Ninja |
| Model | ISTA-DASLab GSQ-RCO IQ2_XXS (2.00 bpw), standalone IQ4_NL Engram, FP32 Uncensored LoRA at scale 1.0, q2_K DSpark, BF16 vision on standby |

**Optional RAM retention.** To keep frequently reread expert data in RAM, add `"STRATA_SEED_HOST_MIB": "3584"` to the profile’s `env` and restart. This uses up to 3.5 GiB within the existing limit. The engine skips allocation if host or cgroup headroom is low. Leave the setting out to preserve headroom for vision.

**Separate tests with `STRATA_SEED_HOST_MIB=3584`.** With the same experts split across two mirror files, fast reached 4,084.5 / 5,432.7 / 5,730.9 tok/s at 32K / 96K / 192K, and exact reached 5,576.3 tok/s at 96K. The 96K fast figure is the median of three runs. The memory guard skipped extra retention in one of them. Each other figure is from one run. The different mirror layout also affects this comparison.

**Check memory headroom before launching.** The engine’s systemd scope peaked at 86.85 GiB in the v6 standard 96K session above. In Opt v5, free VRAM dipped to 824 MiB in the 96K release tests and 708 MiB during the series that included the standard benchmarks. The v5 scope peaked at 87.975 GiB in the release tests. `MemoryMax=89G` and `MemorySwapMax=0` apply to the entire scope. Leave room for other applications. Sampling can miss shorter dips.

The profile starts with a 1.0 GiB VRAM margin and reserves 0.85 GiB for cache regrowth. Those settings guide placement and cannot guarantee that much free memory throughout a conversation. The measurements cover text requests on this hardware. They do not establish image quality or performance on other GPUs.

### How the three memory tiers work

**VRAM holds the working set.** Dense weights, the KV cache, CUDA graphs (`DS41_PASS_GRAPH_MIB=768`) and the hottest experts share the card. The vision profile uses `per_image: true`, `standby: true` and `lend_mib: 3200` so the encoder stays off the GPU between images. The number of experts that fit changes as the cache and other allocations grow.

**Pinned RAM backs the evictable experts.** Copying every resident expert into RAM would reduce the space available for the next most useful experts. The launcher combines `--arena-skip-resident`, `STRATA_ARENA_DEDUP=1` and `STRATA_ARENA_SKIP_HEAD=1650`. Only the most stable 1,650 entries skip the RAM copy. The evictable tail retains its backing, so the engine can rebuild that part of the cache without rereading it from NVMe.

Earlier measurements illustrate the tradeoff. With Opt v4, 2,558 GPU entries and 9,089 RAM entries covered 10,739 distinct experts after accounting for overlap. The smaller skip setting of 1,300 in Opt v2 covered 10,083. These counts describe those profiles. The supplied standby profile uses `--arena-gib 72.5`. Earlier text-only configurations without `--vision` used 73.5 GiB.

**NVMe supplies the remaining weights.** The primary blob holds all 15,360 experts. One mirror holds 9,696 experts, the bottom 8,046 and top 1,650 in the bundled ranking. This also lets both drives serve the highest-ranked experts when the GPU cache needs refilling. The engine uses 4 KiB-aligned `O_DIRECT` reads and splits work between drives. The mirror is a partial copy intended for parallel reads. Keep the original GGUF shards available.

The [engine settings](configs/engine.sh.example) use 16 readers and 32 parts in each of the two read paths (`STRATA_D3_READERS`, `STRATA_DEC_READERS`, `STRATA_D3_PARTS` and `STRATA_DEC_PARTS`). The tested drives have different bandwidths. `STRATA_MIRROR_POLICY=2`, `STRATA_MIRROR_BW=0.33` and `STRATA_BLOB_MIRROR_SHARE=0.28` reflect that pairing.

## 4. What the patches do

The [patch script](patches/apply-patches.sh) applies twelve Xolotl patches and the [cumulative llama.cpp patch](patches/llama.cpp-6050b467-full.patch) for ggml and CUDA. The [manifest](patches/llama.cpp-manifest.txt) lists the llama.cpp base and checksums.

| [Patch](patches/) | Area | Function and relevant settings |
|---|---|---|
| 0001 | Model compatibility | Handles GSQ-RCO and IQ1_M, supports external `STRATA_V41_VISION_BIAS` and enables `-march=native -mtune=native` for the host targets. |
| 0002 | CPU Engram | Vectorizes IQ4_NL dequantization with AVX-512 and F16C. `STRATA_ENGRAM_THREADS` controls the worker count. |
| 0003 | Expert placement | Skips duplicate copies of the most stable GPU entries and protects the RAM backing of the evictable tail. |
| 0004 | Prefill | Batches asynchronous spans, reuses upload ranges, pins readback buffers and starts Engram work early. See `STRATA_ASYNC_SPANS`, `STRATA_FINISH_CHUNK` and `STRATA_DS41_ENGRAM_AHEAD`. |
| 0005 | Speculative decode | Runs DSpark asynchronously, keeps separate draft policies by routing mode and reuses logits. Includes `STRATA_TAP_ASYNC`, `STRATA_HEAD_CACHE` and `STRATA_INPUT_PACK`. |
| 0006 | I/O and verification | Adds aligned direct reads, keeps `pass_v` on the GPU with `STRATA_X_DEV=1` and protects experts during verification. `STRATA_D3_STAGE_SLOTS=32` sets the staging capacity. |
| 0007 | LoRA and Engram | Applies FP32 LoRA to all 82 projection pairs including `engram_kv`, retains fused shared-expert processing and supports separate Engram weights. |
| 0008 | Long prompts and multi-token batches | Overlaps expert execution, attention, prediction and file reads. Updates small-batch kernels and learns draft costs in fast mode. |
| 0009 | Recovery | If Attention or Tier fails after multi-row prefetch, waits for pending transfers and clears the saved expert count and ownership flags. Successful requests avoid this extra wait. |
| 0010 | Prefill | Batches quantized expert work and streamlines dense and Engram operations. |
| 0011 | DSpark | Caches the converted draft weights locally and checks memory headroom. |
| 0012 | Expert transfers | Reuses GPU data across prompt stages and overlaps cache refills with file reads. Includes optional host retention. |

### How DSpark chooses a draft length

Each extra draft token costs work, even if the model rejects it. DSpark estimates whether extending the draft is likely to save more time than it costs to draft and verify. The fast profile updates its estimate from observed costs. This matters when the cache changes which experts must travel over PCIe.

The drafter keeps `80,56,44` experts across its three layers. In the [bundled routing counts](artifacts/README.md), 1,521 selections per layer gave coverage of 98.22%, 99.34% and 100.00% respectively. That places 180 experts instead of 192 under a uniform allocation. The coverage figures describe the calibration sample.

### Precision and repeatability

Three mechanisms affect different parts of the computation.

| Mechanism | What to expect |
|---|---|
| Data movement and CPU decoding | Direct reads and cache copies preserve the underlying bytes. The vectorized IQ4_NL Engram path matches the reference FP32 dequantization bit for bit. |
| Speculative verification | With target distribution p and draft distribution q, acceptance with `min(1, p/q)` and the rejection correction preserve the target distribution in exact arithmetic. Draft length controls the work done per pass. |
| Quantization and routing | Quantization affects the target model itself. Biasing the router can change which experts contribute. Setting both routing biases to zero keeps the other quantization settings in place. |

In FP32, verifying one row or a batch of two to six rows can change the order of GPU reductions. Differences around `1e-6` in the logits can change the greedy choice for a near tie. When checking repeatability, compare the same cache and DSpark state. A cold start and a warmed-up run may use different verification widths. The [full-vocabulary verifier](benchmarks/scripts/verify_logits_bit_exact.py) compares saved outputs.

## 5. Benchmarks for choosing a configuration

The following measurements through Opt v4 help separate the effects of cache reuse, routing and model choice. The [earlier standard benchmarks](#previous-standard-benchmarks) compare Opt v4 and Opt v5.

### Should you keep a long conversation open?

Keeping the prefix intact lets the engine process only the added input. Rebuilding the whole prompt exercises a different path. Earlier tests measured both with the following workloads.

| Workload | Unoptimized Xolotl | With the earlier patches | What the time covers |
|---|---:|---:|---|
| Fresh 96,092-token prompt | 73.636 s | 30.378 s (3,163.3 tok/s, Opt v2 with AtomicChat) | Prefill with an empty cache |
| Reuse 96.1K and add about 1.1K | 8.535 s | 3.859 s (Opt v2/v3) | Prefill of the added tokens |
| Same reuse and append, then generate 256 tokens | 11.472 s | 6.489 s (Opt v2/v3) | Append and generation together |

If a follow-up takes as long as a fresh read, check how much of the original prefix the server reused before changing the routing mode. When measuring interactive latency, compare TTFT for the same input and reuse lengths. When measuring work completed, compare total API time at the same output budget.

### How much does routing affect useful throughput?

The [Opt v4 speed tests](benchmarks/results/perf_3modes_identical.json) and [routing measurements](benchmarks/results/routing_modes_ppl_kl.json) used ISTA with LoRA at 1.0. The unsuffixed default gives a 1.0 VRAM bonus and a 0.6 file penalty.

| Opt v4 mode | Decode at 32K + 1K | Short greedy mean | Sampled reasoning mean | Code Top-1 agreement with exact | Mean KL from exact |
|---|---:|---:|---:|---:|---:|
| exact | 52.00 tok/s | 47.52 tok/s | 46.32 tok/s | Reference | Reference |
| fast | 90.10 tok/s | 91.42 tok/s | 93.44 tok/s | 97.83% | 0.04138 |
| default | 120.20 tok/s | 95.35 tok/s | 103.82 tok/s | 97.05% | 0.08187 |

The last two columns compare modes **within Opt v4**. Top-1 agreement covers code positions and mean KL covers the full corpus.

The [108 task evaluations](benchmarks/results/task_evaluations_108_summary.json) show why tokens per second alone can mislead. The same three modes answered 10 specialist questions, 20 standard tasks and six advanced tasks with temperature 0, seed 42 and high reasoning effort. The corresponding output budgets were 4,096, 6,144 and 8,192 tokens.

| Opt v4 mode | Specialist correct | Objective tasks passed | Unit tests passed | Truncated answers | Total wall time for 36 tasks |
|---|---:|---:|---:|---:|---:|
| exact | 8/10 | 22/28 | 48/67 | 6/36 | 2,636.8 s |
| fast | 7/10 | 22/28 | 48/67 | 9/36 | 1,561.8 s |
| default | 7/10 | 21/28 | 41/67 | 11/36 | 1,513.8 s |

On the 20 standard tasks, default generated 9,284 more tokens than fast. Its regular expression implementation repeated until it hit the output cap. Fast finished that set 26.3 s sooner despite its lower decode rate. Across all 36 tasks, default finished 48.0 s sooner but passed seven fewer unit tests. For a code assistant, compare the time to a passing edit as well as raw generation speed.

### Which weights and adapter should you use?

The [Opt v4 model comparison](benchmarks/results/ppl_kl_3way.json) held routing at zero bias. Pure ISTA gave the lowest PPL. Adding the runtime adapter kept the standard coding tests at 39/39 and changed some next-token choices.

| Weights in exact mode | PPL | Mean KL from pure ISTA | Top-1 agreement with pure ISTA |
|---|---:|---:|---:|
| AtomicChat imatrix conversion | 2.6435 | 0.12806 | 88.00% |
| ISTA-DASLab GSQ-RCO IQ2_XXS | 2.6021 | Reference | Reference |
| ISTA with FP32 Uncensored LoRA at 1.0 | 2.6125 | 0.00640 | 97.41% |

Use the last row’s configuration to compare your results with the Opt v5 and v6 measurements. For a base-model comparison, use the [profile without LoRA](configs/config-ista-1214-vision.example.json) and keep the routing mode fixed. The supplied rank data and blobs are specific to the target model. Rebuild blobs from the weights you plan to serve.

## 6. Quickstart and reproduction

### Install

Use Linux, Bash, Git with a committer name and email for `git am`, Python 3.10+ with venv and pip, a C++ compiler, CMake, Ninja and a CUDA toolkit supporting `sm_120a`. The launcher uses a systemd user session. The vision setup and API examples use curl.

Start in a directory with room for a new checkout. Clone both upstream projects at the commits below, even if you already have an earlier Opt version. Keep that installation separate. Run all subsequent commands from the Opt repository root.

Confirm that `git var GIT_COMMITTER_IDENT` succeeds in your shell. If you configure identity per repository, set `user.name` and `user.email` in the new Xolotl checkout before running the patch script.

```bash
git clone --branch main https://github.com/15yen/xolotl-ds41-rtx5090-opt.git
cd xolotl-ds41-rtx5090-opt
git clone https://github.com/Indras-Mirror/Xolotl.git Xolotl
git -C Xolotl switch -c opt/rtx5090 9325d07c0442c4478e37bdb08be7552303f2bdc3
git clone https://github.com/ggml-org/llama.cpp.git Xolotl/third_party/llama.cpp
git -C Xolotl/third_party/llama.cpp checkout 6050b467c07a95c7b87debd4ddac2f8ba8d9b807
python3 -m venv Xolotl/.venv
Xolotl/.venv/bin/python -m pip install -r Xolotl/requirements-build.txt -r Xolotl/requirements.txt
./patches/apply-patches.sh --strict-base --check --with-llama-cpp Xolotl &&
  ./patches/apply-patches.sh --strict-base --with-llama-cpp Xolotl &&
  ./configs/build-rtx5090.sh Xolotl
```

The [patch script](patches/apply-patches.sh) checks both upstream revisions and patch hashes before applying the series. It includes the upstream ggml changes, so skip the upstream patch helper. The build produces `Xolotl/build-xolotl/ds41_generate`.

Use the [same builder](configs/build-rtx5090.sh) for rebuilds. A CMake warning about the upstream patch is expected after the source checks pass. If the [CUDA check](configs/cuda-sources.bash) flags extra files, move the listed files outside the build’s source directories and retry.

### Prepare the model and expert blobs

Supply the five ISTA-DASLab GSQ-RCO IQ2_XXS shards, IQ4_NL Engram, DSpark, Uncensored LoRA and standby BF16 vision projector separately. Use the filenames in the [example profile](configs/config-ista-1214-vision-lora.example.json). The measurements used LoRA scale 1.0 and text requests with vision on standby.

Replace the model directory and both output paths with absolute paths. Use existing writable directories on separate drives with space for 135 GiB on Primary and 79 GiB on the mirror drive. Allow another 1.95 GiB under `Xolotl/local/dspark-cache` and about 242 GiB for the listed model files. Leave room for the build and other caches. The launcher creates the private DSpark cache on first use and reuses matching tensors on later starts. It contains model weights and must stay local.

**Opt v5 users must regenerate the mirror.** Pass the existing matching Primary path and an unused mirror path. The helper checks the Primary or creates it if missing. It uses the [bundled rank](artifacts/README.md) to build one 78.15 GiB mirror directly, verifies both indexes and compares each blob with the GGUF. Raising the old byte cap alone selects different experts. The old mirror remains untouched. If you keep it, allow space for both files.

```bash
export MODEL_DIR=/path/to/model
MODEL="$MODEL_DIR/DeepSeek-V4.1-Flash-1214-GSQ-RCO-IQ2_XXS-00001-of-00005.gguf"
Xolotl/.venv/bin/python Xolotl/tools/strata_tokenizer.py --gguf "$MODEL" --out Xolotl/local
./configs/prepare-artifacts-and-blobs.sh \
  --xolotl-dir "$PWD/Xolotl" --model "$MODEL" \
  --primary-out /primary/nvme/xolotl-opt-ista-1214.experts.primary \
  --mirror-out /mirror/nvme/xolotl-opt-ista-1214.experts.mirror
```

### Configure the local server

Both example profiles start the vision encoder in standby, even for text requests. Install the tested CUDA build of PyTorch and fetch the two reference modules from DeepSeek. The 1017 revision below supplies the encoder code used with the 1214 weights. Check that both hashes pass before starting the server.

```bash
Xolotl/.venv/bin/python -m pip install 'torch==2.14.1+cu130' \
  --index-url https://download.pytorch.org/whl/cu130
(
  set -e
  mkdir -p Xolotl/local/vision-reference
  cd Xolotl/local/vision-reference
  rev=1bae0e1088993b9b82de08f59de5be5a34e42170
  for f in vision.py image_processor.py; do
    curl -fsSL "https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017/resolve/$rev/inference/$f" -o "$f"
  done
  sha256sum -c <<'HASHES'
5d49edc196a4ef22384abe76d35a40098cbe1e74b586c8f66a2edff4f076b26c  vision.py
482759e3bcc4e9bb5ee582b244cc563f5d0e163d8b48dda91ebb7106e62f9272  image_processor.py
HASHES
)
```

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

## 7. License and credits

[MIT License](LICENSE). Based on [Indras-Mirror/Xolotl](https://github.com/Indras-Mirror/Xolotl), Strata, [llama.cpp](https://github.com/ggml-org/llama.cpp) and ISTA-DASLab’s `DeepSeek-V4.1-Flash-1214-GSQ-RCO-GGUF`.
