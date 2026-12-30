# Xolotl Opt v7 for RTX 5090

[日本語](docs/README.ja.md) · [Choose a mode](#2-choosing-between-fast-and-exact) · [Hardware and memory](#3-hardware-and-memory) · [Install from main](#6-quickstart-and-reproduction)

Run **DeepSeek-V4.1-Flash-1214** (763B MoE) text inference with [Xolotl](https://github.com/Indras-Mirror/Xolotl) on one 32 GB RTX 5090. The tested system pairs a Ryzen 7 9700X with 96 GB of DDR5 and two NVMe drives.

## 1. What changes in Opt v7?

Opt v7 finished the 45 requests in the [three-mode benchmark](benchmarks/scripts/bench_3modes_perf.py) in **244.53 s, down from 275.55 s in Opt v6 (11.26% less time)**. It batches expert work on the GPU, reuses weights during cache refills and processes fewer tokens when switching from reasoning to the answer. The model names, quantization and routing settings stay the same.

**Storage and memory requirements are unchanged from v6.** The standard setup uses one 78.15 GiB mirror and a separate 1.95 GiB DSpark cache, about 15.1 GiB more in total than v5. Extra RAM retention remains optional and off by default. If you still use a v5 mirror, keep the matching Primary blob and [regenerate the mirror at a new path](#prepare-the-model-and-expert-blobs).

### Standard prefill performance in fast mode

Fast processed **98,304 uncached tokens at 5,710.3 tok/s** and generated 128 tokens. Three follow-ups extended the same conversation. Both versions used GSQ-RCO IQ2_XXS, the Uncensored LoRA at 1.0, vision on standby and greedy decoding with reasoning off.

| New input | Reused tokens | v6 (tok/s) | v7 (tok/s) | Speed increase |
|---|---:|---:|---:|---:|
| 98,304 tokens | 0 | 5,306.9 | 5,710.3 | +7.6% |
| +1,024 tokens | 98,304 | 367.2 | 370.4 | +0.9% |
| +6,144 tokens | 99,328 | 1,163.7 | 1,503.1 | +29.2% |
| +35 tokens | 105,472 | 32.3 | 37.7 | +16.6% |

These are medians of three runs per version with the standard mirror, a warm DSpark cache and no extra RAM retention. Prefill counts only new input. The last request checks the answer after a long conversation. Fixed overhead accounts for much of the time on such a short input.

### Standard benchmarks

Each column shows **Opt v6 → v7** on one RTX 5090 capped at 450 W. Rates are in tok/s. Time to first token (TTFT) runs from request submission to the first text or reasoning fragment. The benchmark uses 15 requests per mode and excludes one warm-up per mode.

| Measurement | fast | exact | default |
|---|---:|---:|---:|
| Decode with reasoning | 109.26 → 115.22 | 52.03 → 54.70 | 124.88 → 135.53 |
| Short greedy decode | 102.68 → 111.00 | 52.64 → 54.64 | 112.11 → 122.92 |
| Fresh 4K TTFT (s) | 3.969 → 3.157 | 3.969 → 3.293 | 4.070 → 3.350 |
| Fresh 32K prefill | 4,310.0 → 4,767.5 | 4,247.0 → 4,753.7 | 3,973.2 → 4,426.0 |
| Fresh 32K TTFT (s) | 7.684 → 6.946 | 7.801 → 6.961 | 8.330 → 7.473 |
| Decode after adding ~1K to 32K | 104.14 → 114.15 | 50.68 → 50.73 | 134.07 → 147.82 |
| Time to complete the 32K follow-up (s) | 5.534 → 5.370 | 7.593 → 7.638 | 5.183 → 5.029 |
| Total for 15 requests (s) | 79.73 → 69.61 | 120.38 → 110.78 | 74.55 → 64.67 |

- **Decode with reasoning** uses three 512-token outputs with high effort, temperature 1.0 and `top_p` 0.95. **Short greedy decode** uses six 256-token replies at temperature 0 with reasoning off. For each group we divided total output tokens by total generation time before taking the median across runs.
- **Fresh prompts** share no cached prefix. Each of the five sizes from 96 to 32,768 tokens generates 128 tokens. At 4,096 tokens the first response arrived **17.0–20.5% sooner** across the three modes.
- **The 32K follow-up** includes the preceding answer, adds about 1K tokens and generates 256 tokens. Default finished sooner in two of three runs. In exact, completion took 12–67 ms longer in all three. In fast, median TTFT rose from 3.061 to 3.127 s even though the reply finished sooner overall.

Both versions generated 11,904 tokens per run. Across all modes, the 36 requests without reasoning took 194.61 → 176.60 s and the nine with reasoning took 81.20 → 68.01 s. Startup is separate. With converted weights cached, median time to readiness fell from 25.01 to 20.01 s across 24 launches per version. The readiness check polls about once a second.

### Loading and extending long conversations

These tests use the same saved follow-up inputs on both versions. At 32K the initial reply is one token and the next is 512. At 192K the replies are 128 and 1,024 tokens. Both conversations add 1,024 input tokens. At 96K the three follow-ups above generate 1,024, 128 and 7 tokens.

| Conversation | Mode | API time v6 | API time v7 | Time saved |
|---|---|---:|---:|---:|
| 32K | fast | 15.254 s | 14.459 s | 5.21% |
| 32K | exact | 20.891 s | 19.309 s | 7.57% |
| 96K | fast | 37.692 s | 34.757 s | 7.79% |
| 96K | exact | 50.966 s | 48.168 s | 5.49% |
| 192K | fast | 45.719 s | 43.533 s | 4.78% |
| 192K | exact | 56.815 s | 54.267 s | 4.48% |
| 522,240 → 524,224 | fast | 132.066 s | 95.373 s | 27.78% |

For each conversation, we added the request times within each run and took the median of the three totals. At 96K, adding 6,144 tokens cut TTFT from **5.364 to 4.146 s in fast** and **5.362 to 4.411 s in exact**. At 192K, the exact follow-up alone took 18.578 s in both versions to three decimal places. Most of the gain came from loading the prompt.

Near the 524,288-token limit, fast processed 522,240 new tokens, then reused them and added 1,984. Initial TTFT fell from **126.39 to 90.93 s**. Each version passed all 12 short-answer checks across the 96K and near-limit tests.

We ran each scenario three times per version, alternating which version went first across scenarios. Each scenario had one version first twice and the other first once. Of 189 matched requests, 175 finished sooner and 14 took longer. Output lengths matched in every pair. The text can vary even between runs of the same version, so we check correctness separately.

## 2. Choosing between fast and exact

Use the suffix on the model name in your API request. The two aliases share the weights, KV cache format and quantized dense layers. They differ in how strongly the router favors experts already on the GPU.

| API suffix | VRAM bonus / file penalty | When to use it |
|---|---:|---|
| `-fast` | 0.5 / 0.3 | Iterating on a large codebase, reading documents or producing long responses where expert transfers add latency. |
| `-exact` | 0 / 0 | Checking a response without residency bias, especially when a rarely selected expert could matter. |
| No suffix (default) | 1.0 / 0.6 | The routing settings in the supplied profiles. |

A positive bias makes transfers less frequent by changing expert selection. Exact removes that bias while retaining FP4 KV, FP8 attention output and q6_K dense weights. It can take longer to answer and can still produce errors.

### Fixed-input accuracy

With DSpark disabled, **all 3,476 rows of full-vocabulary FP32 logits matched byte for byte** between Opt v6 and v7 in each routing mode. We scored next-token predictions at 3,475 positions in the [mixed public corpus](benchmarks/scripts/ppl_corpus/eval_mixed.i32). See the [PPL/KL guide](docs/ppl-kl.md) for the CLI settings and reference digests.

| Mode | PPL (v6 → v7) | Mean KL (v6 ‖ v7) | Top-1 agreement | Correct next tokens per version |
|---|---:|---:|---:|---:|
| fast | 2.632181 → 2.632181 | 0 | 100% | 2,626 / 3,475 |
| exact | 2.612507 → 2.612507 | 0 | 100% | 2,627 / 3,475 |
| default | 2.776391 → 2.776391 | 0 | 100% | 2,591 / 3,475 |

Lower PPL means the model assigned more probability to the actual continuation on average. Top-1 agreement means both versions preferred the same token, which can still be wrong. Comparing modes within a version, fast and exact agreed at 3,256 positions (93.70%). Fast PPL was 0.75% higher than exact.

With the server in fast mode, the first prediction also matched across the full vocabulary at 22 points covering short prompts, a 96K conversation and inputs near the context limit. Eight additional prompts, including two different 4,096-token inputs, matched as well.

### What changes with a long conversation?

With DSpark active, we reused 112,675 tokens after six turns and appended a fixed 6,143-token input. We scored the same 64 positions each in English, Japanese, Rust, Python and C++ twice. The table compares saved v6 results with v7 under the same settings.

| Mode and run | PPL (v6 → v7) | Mean KL (v6 ‖ v7) | Top-1 agreement | Correct next tokens (v6 → v7) |
|---|---:|---:|---:|---:|
| fast, run 1 | 4.21216 → 4.23683 | 0.003932 | 311 / 320 | 222 → 221 |
| fast, run 2 | 4.25769 → 4.24437 | 0.004105 | 312 / 320 | 220 → 221 |
| exact, run 1 | 4.24920 → 4.22312 | 0.003509 | 311 / 320 | 219 → 222 |
| exact, run 2 | 4.26474 → 4.24902 | 0.004033 | 315 / 320 | 221 → 219 |

Fast PPL rose 0.59% in the first run and fell 0.31% in the second. Repeating the same version also changed the predictions. Top-1 agreement between repeats ranged from 309 to 313 of 320 positions. No position matched across the entire vocabulary after this history, even between repeats. These small samples do not establish a general quality advantage.

### Code generation and maintenance

In fast mode, both versions passed **6/6 [standard coding tasks](benchmarks/scripts/eval_quality_ab.py) and 39/39 unit tests**. These are separate from the prompts used to time reasoning. We also tested five maintenance tasks in English and Japanese with initial inputs ranging from 32,768 to 196,608 tokens. Each required finding a change request, reading the file, making an edit and submitting the result.

| Task | Opt v6 | Opt v7 |
|---|---:|---:|
| Maintenance tasks passed | 5/5 | 5/5 |
| Maintenance time including retries | 140.77 s | 127.77 s |
| Five coding tasks (32 tests) | 177.92 s | 141.97 s |
| Regular expression engine (7 tests, separate launch) | 49.95 s | 44.21 s |
| Updated requirements in a 96K conversation | 11/12 | 12/12 |

Both versions needed a second edit on the 96K retry-delay task. The five coding answers used 21,294 → 18,044 tokens including reasoning. The interval scheduling and LRU cache tasks took longer in v7. Each task ran once per version, using saved v6 answers. The last row counts three questions in fast and exact, repeated twice. The one failed response was a fee function in the second exact run on v6.

In separate fast checks, both versions passed eight conversation, JSON, tool and reasoning checks, four image and follow-up checks, and a retry after disconnecting during a 192K prompt. Both returned HTTP 400 for `structured_outputs.choice` because the server does not support GBNF grammars.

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

**Prefill with the standard configuration.** Opt v7 used one mirror, no extra RAM retention and 128 output tokens per initial request. Fast reached 4,767.5 tok/s at 32K in the standard benchmark and 5,710.3 / 6,165.5 tok/s at 96K / 192K in the long-context tests. Exact reached 5,713.1 tok/s at 96K. These medians of three runs exclude earlier tests with two mirror files. They do not measure the effect of enabling extra RAM retention.

**Check memory headroom before launching.** In the standard and long-context tests, peak engine scope usage was 86.08 → 85.93 GiB and the lowest observed free VRAM was 702 → 638 MiB (v6 → v7). In the separate five-task coding test, free VRAM dipped to 294 MiB in v6 and 302 MiB in v7. With `MemoryMax=89G` and `MemorySwapMax=0`, neither version ran out of memory. Leave room for other applications. Sampling can miss shorter dips.

The profile starts with a 1.0 GiB VRAM margin and reserves 0.85 GiB for cache regrowth. Those settings guide placement and cannot guarantee that much free memory throughout a conversation. The speed measurements cover text requests on this hardware. They do not establish image quality or performance on other GPUs.

### How the three memory tiers work

**VRAM holds the working set.** Dense weights, the KV cache, CUDA graphs (`DS41_PASS_GRAPH_MIB=768`) and the hottest experts share the card. The vision profile uses `per_image: true`, `standby: true` and `lend_mib: 3200` so the encoder stays off the GPU between images. The number of experts that fit changes as the cache and other allocations grow.

**Pinned RAM backs the evictable experts.** Copying every resident expert into RAM would reduce the space available for the next most useful experts. The launcher combines `--arena-skip-resident`, `STRATA_ARENA_DEDUP=1` and `STRATA_ARENA_SKIP_HEAD=1650`. Only the most stable 1,650 entries skip the RAM copy. The evictable tail retains its backing, so the engine can rebuild that part of the cache without rereading it from NVMe.

Earlier measurements illustrate the tradeoff. With Opt v4, 2,558 GPU entries and 9,089 RAM entries covered 10,739 distinct experts after accounting for overlap. The smaller skip setting of 1,300 in Opt v2 covered 10,083. These counts describe those profiles. The supplied standby profile uses `--arena-gib 72.5`. Earlier text-only configurations without `--vision` used 73.5 GiB.

**NVMe supplies the remaining weights.** The primary blob holds all 15,360 experts. One mirror holds 9,696 experts, the bottom 8,046 and top 1,650 in the bundled ranking. This also lets both drives serve the highest-ranked experts when the GPU cache needs refilling. The engine uses 4 KiB-aligned `O_DIRECT` reads and splits work between drives. The mirror is a partial copy intended for parallel reads. Keep the original GGUF shards available.

The [engine settings](configs/engine.sh.example) use 16 readers and 32 parts in each of the two read paths (`STRATA_D3_READERS`, `STRATA_DEC_READERS`, `STRATA_D3_PARTS` and `STRATA_DEC_PARTS`). The tested drives have different bandwidths. `STRATA_MIRROR_POLICY=2`, `STRATA_MIRROR_BW=0.33` and `STRATA_BLOB_MIRROR_SHARE=0.28` reflect that pairing.

## 4. What the patches do

The [patch script](patches/apply-patches.sh) applies 16 Xolotl patches and the [cumulative llama.cpp patch](patches/llama.cpp-6050b467-full.patch) for ggml and CUDA. Patches 0001–0012 are unchanged from v6. Patches 0013–0016 contain the v7 changes to Xolotl. The [manifest](patches/llama.cpp-manifest.txt) lists the llama.cpp base and checksums.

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
| 0013 | Prefill | Shares inputs across quantized expert operations, streamlines dense computation and transfers Engram data in packed IQ4 form. |
| 0014 | Expert transfers | Reads from NVMe in parallel and reuses evicted weights to refill the GPU cache as space becomes available. |
| 0015 | DSpark | Loads draft weights alongside other startup work and speeds up sampling. |
| 0016 | Decode | Reuses verified conversation history and adjusts draft length to the cost of drafting and verification. |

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

The following measurements through Opt v4 help separate the effects of cache reuse, routing and model choice. The [standard benchmarks](#standard-benchmarks) compare Opt v6 and Opt v7.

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

Use the last row’s configuration to compare your results with the Opt v6 and v7 measurements. For a base-model comparison, use the [profile without LoRA](configs/config-ista-1214-vision.example.json) and keep the routing mode fixed. The supplied rank data and blobs are specific to the target model. Rebuild blobs from the weights you plan to serve.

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

**If you have verified standard v6 blobs for the same model and ranking**, replace both output options below with `--skip-blobs` to install only the rank and DSpark counts. Point the profile at the existing Primary and mirror. This option also skips blob verification.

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

Use [the PPL/KL guide](docs/ppl-kl.md) for both workflows. `print-cmds` previews generic commands. To reproduce the published settings, stop the server, follow the fixed-corpus procedure and compare the default, fast and exact digests with the reference for each mode. See [routing data formats and regeneration](artifacts/README.md) for the rank and DSpark counts.

## 7. License and credits

[MIT License](LICENSE). Based on [Indras-Mirror/Xolotl](https://github.com/Indras-Mirror/Xolotl), Strata, [llama.cpp](https://github.com/ggml-org/llama.cpp) and ISTA-DASLab’s `DeepSeek-V4.1-Flash-1214-GSQ-RCO-GGUF`.
