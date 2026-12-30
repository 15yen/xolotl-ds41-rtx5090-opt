# Xolotl Opt v8 for RTX 5090

[日本語](docs/README.ja.md) · [Choose a mode](#2-choosing-between-fast-and-exact) · [Hardware and memory](#3-hardware-and-memory) · [Install from main](#6-quickstart-and-reproduction)

Run **DeepSeek-V4.1-Flash-1214** (763B MoE) text inference with [Xolotl](https://github.com/Indras-Mirror/Xolotl) on one 32 GB RTX 5090. The tested system pairs a Ryzen 7 9700X with 96 GB of DDR5 and two NVMe drives.

## 1. What changes in Opt v8?

Opt v8 completed the 45 requests in the [three-mode benchmark](benchmarks/scripts/bench_3modes_perf.py) in **232.54 s, down from 243.53 s in Opt v7 (4.5% less time)**. The largest time savings came from reading long prompts. The model names, quantization and routing settings stay the same.

**Opt v8 can use up to 2 GiB more host RAM by default.** When memory permits, it keeps copies of frequently requested experts to reduce repeated NVMe reads. See [hardware and memory](#3-hardware-and-memory) to disable this or keep a manual setting. Storage requirements are unchanged from v7. The standard setup uses one 78.15 GiB mirror and a separate 1.95 GiB DSpark cache. If you still use a v5 mirror, keep the matching Primary blob and [regenerate the mirror at a new path](#prepare-the-model-and-expert-blobs).

### Standard prefill performance in fast mode

Fast processed **98,304 uncached tokens at 6,451.6 tok/s** and generated 128 tokens. Three follow-ups extended the same conversation. Both versions used GSQ-RCO IQ2_XXS, the Uncensored LoRA at 1.0, vision on standby and greedy decoding with reasoning off.

| New input | Reused tokens | v7 (tok/s) | v8 (tok/s) | Speed increase |
|---|---:|---:|---:|---:|
| 98,304 tokens | 0 | 5,803.9 | 6,451.6 | +11.2% |
| +1,024 tokens | 98,304 | 372.9 | 384.4 | +3.1% |
| +6,144 tokens | 99,328 | 1,518.2 | 1,653.4 | +8.9% |
| +35 tokens | 105,472 | 38.2 | 40.4 | +5.6% |

These rates divide new tokens by total prefill time over two runs per version. We used one mirror, cached DSpark weights and each version’s default RAM policy. The last request checks a short answer after a long conversation. Fixed costs account for much of the time on such a small input.

### Standard benchmarks

Each column shows **Opt v7 → v8** on the same RTX 5090 capped at 450 W. We ran v7 first, then reversed the order for a second comparison. Each run includes 15 requests per mode and excludes one warm-up per mode. Rates in tok/s use total tokens divided by the corresponding engine time. TTFT is the median time from submission to the first text or reasoning fragment. Completion times are means of the two runs.

| Measurement | fast | exact | default |
|---|---:|---:|---:|
| Decode with reasoning | 116.46 → 121.80 | 55.88 → 56.59 | 134.59 → 143.38 |
| Short greedy decode | 112.44 → 115.85 | 54.89 → 55.62 | 119.85 → 131.22 |
| Fresh 4K TTFT (s) | 3.232 → 2.861 | 3.267 → 2.951 | 3.345 → 3.029 |
| Fresh 32K prefill | 4,783.0 → 5,367.8 | 4,783.2 → 5,384.9 | 4,447.2 → 4,843.8 |
| Fresh 32K TTFT (s) | 6.919 → 6.171 | 6.919 → 6.151 | 7.438 → 6.833 |
| Decode after adding ~1K to 32K | 111.02 → 117.67 | 51.38 → 54.09 | 167.82 → 182.19 |
| Time to complete the 32K follow-up (s) | 5.393 → 5.040 | 7.572 → 7.697 | 4.768 → 4.395 |
| Total for 15 requests (s) | 69.34 → 65.36 | 109.42 → 106.94 | 64.77 → 60.24 |

- **Decode with reasoning** uses three 512-token outputs with high effort, temperature 1.0 and `top_p` 0.95. **Short greedy decode** uses six 256-token replies at temperature 0 with reasoning off.
- **Fresh prompts** share no cached prefix. Each of the five sizes from 96 to 32,768 tokens generates 128 tokens. For fresh 32K prompts across modes, prefill improved 11.2% but decode slowed 5.1%.
- **The 32K follow-up** includes the previous answer, adds about 1K tokens and generates 256. Fast and default finished sooner. Exact took 1.6% longer as median TTFT rose from 2.589 to 2.963 s.

Both versions generated 11,904 tokens per run. Across the 90 matched requests, 87 returned the first token sooner and 78 finished sooner. Startup is separate. Median time to readiness was 20.01 s for both versions across nine benchmark and long-context launches each, with checks about once a second.

### Loading and extending long conversations

Both versions reused the preceding prompt and appended the same fixed sequence of tokens prepared in advance. We excluded generated responses from subsequent inputs. The 32K and 192K conversations each add 1,024 input tokens. Output lengths are 1 and 512 tokens at 32K, and 128 and 1,024 at 192K. The three 96K follow-ups above generate 1,024, 128 and 7 tokens. Times below show **v7 → v8**. For repeated runs we averaged the per-conversation totals.

| Conversation | Mode | Runs each | Initial TTFT (s) | Total API time (s) | Time saved |
|---|---:|---:|---:|---:|---:|
| 32K | fast | 1 | 7.490 → 7.042 | 14.106 → 13.285 | 5.8% |
| 96K | fast | 2 | 17.083 → 15.349 | 34.251 → 31.727 | 7.4% |
| 96K | exact | 1 | 16.922 → 14.949 | 47.304 → 44.978 | 4.9% |
| 192K | fast | 2 | 31.877 → 27.850 | 43.129 → 37.926 | 12.1% |
| 522,240 → 524,224 | fast | 1 | 90.783 → 78.710 | 95.224 → 82.325 | 13.5% |

On the initial prompt, prefill rose from 6,215.0 to 7,097.5 tok/s at 192K in fast mode and from 5,859.6 to 6,622.3 tok/s at 96K in exact mode.

For the 6,144-token follow-up at 96K in fast mode, TTFT fell from **4.105 to 3.771 s**. In exact mode the 1K follow-up finished in 17.533 → 17.539 s, essentially unchanged. At 192K, the first token arrived about four seconds sooner in fast mode. The follow-up also needed fewer verification passes, so the gain includes changes in the generated text.

Near the 524,288-token limit, fast reused 522,240 tokens and added 1,984. Both versions answered both short checks correctly. Across the 20 matched long-context requests, all returned the first token sooner and 19 finished sooner. Output lengths matched throughout. Text can vary even between runs of the same version, so we check correctness separately.

## 2. Choosing between fast and exact

Use the suffix on the model name in your API request. The two aliases share the weights, KV cache format and quantized dense layers. They differ in how strongly the router favors experts already on the GPU.

| API suffix | VRAM bonus / file penalty | When to use it |
|---|---:|---|
| `-fast` | 0.5 / 0.3 | Iterating on a large codebase, reading documents or producing long responses where expert transfers add latency. |
| `-exact` | 0 / 0 | Checking a response without residency bias, especially when a rarely selected expert could matter. |
| No suffix (default) | 1.0 / 0.6 | The routing settings in the supplied profiles. |

A positive bias makes transfers less frequent by changing expert selection. Exact removes that bias while retaining FP4 KV, FP8 attention output and q6_K dense weights. It can take longer to answer and can still produce errors.

### Fixed-input accuracy

With DSpark disabled, **all 3,476 rows of full-vocabulary FP32 logits matched byte for byte** between Opt v7 and v8 in each routing mode. We scored next-token predictions at 3,475 positions in the [mixed public corpus](benchmarks/scripts/ppl_corpus/eval_mixed.i32). See the [PPL/KL guide](docs/ppl-kl.md) for the CLI settings and reference digests.

| Mode | PPL (v7 → v8) | Mean KL (v7 ‖ v8) | Top-1 agreement | Correct next tokens per version |
|---|---:|---:|---:|---:|
| fast | 2.632181 → 2.632181 | 0 | 100% | 2,626 / 3,475 |
| exact | 2.612507 → 2.612507 | 0 | 100% | 2,627 / 3,475 |
| default | 2.776391 → 2.776391 | 0 | 100% | 2,591 / 3,475 |

Lower PPL means the model assigned more probability to the actual continuation on average. Top-1 agreement means both versions preferred the same token, which can still be wrong. Comparing modes within a version, fast and exact agreed at 3,256 positions (93.70%). Fast PPL was 0.75% higher than exact.

With the server running, the first prediction matched across the full vocabulary at 30 points in fast mode, covering short prompts, cache boundaries, a 96K conversation and inputs near the context limit. Three more checks in exact mode used synthetic vision embeddings and a text follow-up. In a separate fast test, the scores matched at 527 positions across 188 speculative verification passes with the same inputs and acceptance counts.

### What changes with a long conversation?

With DSpark active, we reused 112,675 tokens after six turns and appended 6,143 fixed tokens. We scored the same 64 positions each in English, Japanese, Rust, Python and C++ twice, switching which version ran first.

| Mode and run | PPL (v7 → v8) | Mean KL (v7 ‖ v8) | Top-1 agreement | Correct next tokens (v7 → v8) |
|---|---:|---:|---:|---:|
| fast, run 1 | 4.25076 → 4.24363 | 0.004405 | 313 / 320 | 222 → 223 |
| fast, run 2 | 4.25513 → 4.23683 | 0.003695 | 311 / 320 | 221 → 221 |
| exact, run 1 | 4.22537 → 4.20897 | 0.003651 | 314 / 320 | 222 → 222 |
| exact, run 2 | 4.22312 → 4.25569 | 0.004134 | 308 / 320 | 222 → 217 |

Pooling the two runs, fast PPL fell 0.30% and exact PPL rose 0.19%. No position matched across the entire vocabulary after this history, even between repeats of the same version. One fast repeat on v8 skipped automatic RAM retention because headroom was low. With time-based draft adaptation disabled on both versions (`STRATA_DSPARK_COST=0`), all 320 positions matched byte for byte in both modes. These small samples do not establish a general quality advantage.

### Code generation and maintenance

In fast mode both versions passed **6/6 [standard coding tasks](benchmarks/scripts/eval_quality_ab.py) and 39/39 unit tests**. Five synthetic maintenance tasks in English and Japanese started with 32,768 to 196,608 tokens. Each required finding a change request, reading a file, editing it and submitting the result.

| Task | Opt v7 | Opt v8 |
|---|---:|---:|
| Maintenance tasks passed | 5/5 | 5/5 |
| Maintenance time including retries | 126.42 s | 110.55 s |
| API time after the first request of each task | 35.39 s | 32.17 s |
| Five coding tasks (32 tests, mean of two runs) | 128.47 s | 127.69 s |
| Regular expression engine (7 tests, separate launch) | 42.67 s | 40.05 s |

Maintenance took **12.5% less time**. All 21 replies and tool results matched, including a second edit on the 96K retry-delay task. Each task ran once per version. On the five coding tasks v8 took 9.1% longer in the first run and 10.2% less time in the second. Generation speed rose 3.0% overall, but 2.7% more output left only a 0.6% reduction in time.

In a separate ten-turn conversation in default mode, both versions supplied the correct arguments on every call to the single available function (`tool_choice=auto`). Total API time fell from 43.20 to 38.50 s. Both versions passed eight fast checks covering conversation, JSON, tools and reasoning. Both returned HTTP 400 for `structured_outputs.choice` because the server lacks GBNF support. Opt v8 also answered a new request after a disconnect during 4K and 192K input processing. We did not test the image encoder with real images.

## 3. Hardware and memory

The supplied [launcher](configs/engine.sh.example) targets a single-GPU Linux host. It keeps frequently selected experts close to the GPU and reads less frequent ones from disk. Drive bandwidth, available memory and the model profile all affect latency.

| Component | Tested configuration |
|---|---|
| GPU | NVIDIA RTX 5090, 32 GB GDDR7, Blackwell `sm_120a` |
| CPU | AMD Ryzen 7 9700X, 8 cores / 16 threads, Zen 5 AVX-512 and F16C |
| Host memory | 96 GB DDR5, 93.1 GiB Linux MemTotal, 72.5 GiB pinned expert arena and up to 2 GiB of automatic retention in ordinary RAM |
| Storage | Gen4 primary and Gen3 mirror NVMe drives, with a 135 GiB Primary budget, a 78.15 GiB mirror and a separate 1.95 GiB DSpark cache, plus model weights |
| Toolchain | Ubuntu 26.04.1, CUDA 13.5, GCC 15.2, CMake 4.4.3 and Ninja |
| Model | ISTA-DASLab GSQ-RCO IQ2_XXS (2.00 bpw), standalone IQ4_NL Engram, FP32 Uncensored LoRA at scale 1.0, q2_K DSpark, BF16 vision on standby |

**RAM retention.** Leave `STRATA_SEED_HOST_MIB` unset to let the engine choose experts based on demand during the first wide prompt. On the tested dual-drive setup it reserves up to 2 GiB of ordinary RAM and fills the copies during normal reads. It skips the allocation if the headroom check fails. The check allows for 7 GiB on the host and 5 GiB inside the engine scope after allocation, including reclaimable clean file pages in the scope estimate. Available memory can change after this check.

To leave more room for other applications or vision, set `"STRATA_SEED_HOST_MIB": "0"` in the profile’s `env` and restart. An explicit positive value keeps the previous rank-based policy. For example, `"3584"` requests up to 3.5 GiB in place of the automatic allocation, subject to the existing memory checks.

**When does it help?** With retention disabled, the five maintenance tasks took 114.39 s. With automatic retention they took 110.55 s. After the initial request of each task, 14 of 16 calls finished sooner and their total fell from 33.72 to 32.17 s (4.6%). The ordinary 96K conversation took 31.79 → 31.73 s, within the spread of the two automatic runs. These comparisons use one extra run per workload with retention disabled. The override also changes initial cache loading. Available host RAM during the maintenance tests dipped to 10.34 GiB with retention disabled and 8.19 GiB on automatic.

**Check memory headroom before launching.** In the standard and long-context tests, peak anonymous memory rose from 77.24 to 79.17 GiB (v7 → v8). Peak scope usage including file cache was 88.31 → 88.15 GiB. These peaks can occur at different times. The lowest observed free VRAM was 710 → 700 MiB in those tests and 310 → 326 MiB across the wider set of normal engine runs. With `MemoryMax=89G` and `MemorySwapMax=0` we saw no out-of-memory events or swap use. Sampling can miss shorter dips.

The profile starts with a 1.0 GiB VRAM margin and reserves 0.85 GiB for cache regrowth. Those settings guide placement and cannot guarantee that much free memory throughout a conversation. The speed measurements cover text requests on this hardware. They do not establish image quality or performance on other GPUs.

### How the three memory tiers work

**VRAM holds the working set.** Dense weights, the KV cache, CUDA graphs (`DS41_PASS_GRAPH_MIB=768`) and the hottest experts share the card. The vision profile uses `per_image: true`, `standby: true` and `lend_mib: 3200` so the encoder stays off the GPU between images. The number of experts that fit changes as the cache and other allocations grow.

**Pinned RAM backs the evictable experts.** Copying every resident expert into RAM would reduce the space available for the next most useful experts. The launcher combines `--arena-skip-resident`, `STRATA_ARENA_DEDUP=1` and `STRATA_ARENA_SKIP_HEAD=1650`. Only the most stable 1,650 entries skip the RAM copy. The evictable tail retains its backing, so the engine can rebuild that part of the cache without rereading it from NVMe.

Earlier measurements illustrate the tradeoff. With Opt v4, 2,558 GPU entries and 9,089 RAM entries covered 10,739 distinct experts after accounting for overlap. The smaller skip setting of 1,300 in Opt v2 covered 10,083. These counts describe those profiles. The supplied standby profile uses `--arena-gib 72.5`. Earlier text-only configurations without `--vision` used 73.5 GiB.

**NVMe supplies the remaining weights.** The primary blob holds all 15,360 experts. One mirror holds 9,696 experts, the bottom 8,046 and top 1,650 in the bundled ranking. This also lets both drives serve the highest-ranked experts when the GPU cache needs refilling. The engine uses 4 KiB-aligned `O_DIRECT` reads and splits work between drives. The mirror is a partial copy intended for parallel reads. Keep the original GGUF shards available.

The [engine settings](configs/engine.sh.example) use 16 readers and 32 parts in each of the two read paths (`STRATA_D3_READERS`, `STRATA_DEC_READERS`, `STRATA_D3_PARTS` and `STRATA_DEC_PARTS`). The tested drives have different bandwidths. `STRATA_MIRROR_POLICY=2`, `STRATA_MIRROR_BW=0.33` and `STRATA_BLOB_MIRROR_SHARE=0.28` reflect that pairing.

## 4. What the patches do

The [patch script](patches/apply-patches.sh) applies 22 Xolotl patches. Patches 0001–0016 and the [cumulative llama.cpp patch](patches/llama.cpp-6050b467-full.patch) are unchanged from v7. Opt v8 adds 0017–0022 and three llama.cpp patches after the cumulative one. Use `--with-llama-cpp` for the complete set. The [manifest](patches/llama.cpp-manifest.txt) lists the application order, checksums and final tree.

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
| 0017 | Tokenizer | Reuses repeated text spans between numbers when splitting long prompts. |
| 0018 | Prefill | Overlaps tile loads and fuses compatible gate and up projections, SwiGLU and quantization. |
| 0019 | Decode | Shares work across IQ rows, keeps router casts close to their consumers and preserves tie order when ranking predicted experts. |
| 0020 | Expert reads | Schedules short batches of GPU transfers in the order of the corresponding read requests. |
| 0021 | Cache refills | Reuses GPU staging space and unused pinned memory to restore evicted experts without changing routing residency. |
| 0022 | Host memory | Retains frequently read expert data when there is room and honors explicit `STRATA_SEED_HOST_MIB` settings. |

The three llama.cpp additions reuse indexer keys and expand only the selected K/V rows for long attention, share router and quantized weight loads during decode, and speed up dense projections and quantization during prefill.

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

The following measurements through Opt v4 help separate the effects of cache reuse, routing and model choice. The [standard benchmarks](#standard-benchmarks) compare Opt v7 and Opt v8.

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

Use the last row’s configuration to compare your results with the Opt v7 and v8 measurements. For a base-model comparison, use the [profile without LoRA](configs/config-ista-1214-vision.example.json) and keep the routing mode fixed. The supplied rank data and blobs are specific to the target model. Rebuild blobs from the weights you plan to serve.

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

**If you have verified standard v6 or v7 blobs for the same model and ranking**, replace both output options below with `--skip-blobs` to install only the rank and DSpark counts. Point the profile at the existing Primary and mirror. This option also skips blob verification.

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
python3 benchmarks/scripts/tokenize_ppl_corpus.py --xolotl-dir ./Xolotl --verify
```

Use [the PPL/KL guide](docs/ppl-kl.md) for both workflows. `print-cmds` previews generic commands. To reproduce the published settings, stop the server, follow the fixed-corpus procedure and compare the default, fast and exact digests with the reference for each mode. See [routing data formats and regeneration](artifacts/README.md) for the rank and DSpark counts.

## 7. License and credits

[MIT License](LICENSE). Based on [Indras-Mirror/Xolotl](https://github.com/Indras-Mirror/Xolotl), Strata, [llama.cpp](https://github.com/ggml-org/llama.cpp) and ISTA-DASLab’s `DeepSeek-V4.1-Flash-1214-GSQ-RCO-GGUF`.
