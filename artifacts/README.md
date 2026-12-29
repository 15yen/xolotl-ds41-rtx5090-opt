# Bundled Reproducibility Artifacts

This directory bundles the small, non-weight routing/calibration artifacts required to reproduce our 3-tier MoE placement, asymmetric DSpark keep-set, and PPL/KL measurements from scratch. None of these files contain model weights, user prompts, or host-specific paths.

## File Inventory & SHA-256

| File | Size | Format | SHA-256 |
| --- | ---: | --- | --- |
| `rank-ista-1214-opt.bin` | 122,880 B | 15,360 × `(int32 layer, int32 expert)` pairs (40 layers × 384 experts, hottest first, little-endian) | `d4c581c093a3dec71ca323c6ed5efa05a9b36ca014c4b1c4d2f18079da176c9b` |
| `dspark-1214-opt-counts.txt` | 886 B | 3 lines × 128 space-separated integer routing counts (1,521 routed picks per MTP layer) | `ece45cac19c8c79c9a7ce32384fd94aa9d121fbcd7f0e940c20fa6c42869b0fe` |
| `../benchmarks/scripts/ppl_corpus/eval_mixed.i32` | 13,904 B | 3,476 little-endian `int32` token IDs (`BOS=0` + DeepSeek-V3 BPE of `eval_mixed.txt`) | `bd87fa396ce8647f7e1a62248b0949c5a5ed7304950966408cf60aa6a36c24ff` |
| `../benchmarks/scripts/ppl_corpus/eval_mixed.txt` | 14,185 B | UTF-8 mixed evaluation corpus (EN / JA / Rust / Python / C++) | `2b032bf7ca0f7d267bee85a835b998f67200c10cdb5e1e2a50a88d45298dde27` |

Verify checksums:

```bash
sha256sum artifacts/rank-ista-1214-opt.bin \
  artifacts/dspark-1214-opt-counts.txt \
  benchmarks/scripts/ppl_corpus/eval_mixed.i32 \
  benchmarks/scripts/ppl_corpus/eval_mixed.txt
```

## Artifact Details

### 1. `rank-ista-1214-opt.bin` (3-Tier Expert Placement Ranking)
- Encodes the global ranking of all **15,360** MoE experts (`40` layers × `384` routed experts per layer), ordered hottest-first by routed token count divided by each layer's actual `gate + up + down` expert byte size.
- Consumed by `--rank` in `ds41_generate` (both runtime tier placement and `--build-mirror` Primary/Mirror blob generation).
- Used with `STRATA_ARENA_SKIP_HEAD=1650` so only the top 1,650 never-evicted VRAM experts are excluded from the pinned DDR5 arena.

### 2. `dspark-1214-opt-counts.txt` (Asymmetric DSpark MTP Keep Counts)
- 3 lines corresponding to DSpark's 3 MTP layers (`128` experts each, `1,521` routed picks per layer).
- Non-zero experts per layer in the measured run: `96 / 66 / 40`.
- At `STRATA_DSPARK_KEEP=<path>:80,56,44` (180 total experts kept vs. uniform 192), cumulative routed mass covered by the kept set is:
  - Layer 0 (`keep=80`): **98.22%**
  - Layer 1 (`keep=56`): **99.34%**
  - Layer 2 (`keep=44`): **100.00%**

### 3. `eval_mixed.i32` (Tokenized PPL/KL Corpus)
- Deterministic tokenization of `eval_mixed.txt` with `BOS=0` prepended, using DeepSeek-V3 byte-level BPE.
- Produces **3,476** tokens (**3,475** scored next-token positions).
- Verify byte-for-byte reproduction using either `tools/strata_tokenizer.py` (with `regex`) or the pure-stdlib fallback:

```bash
python3 benchmarks/scripts/tokenize_ppl_corpus.py \
  --tokenizer-dir <XOLOTL_DIR>/local/tokenizer \
  --verify
```

## Using Bundled Artifacts to Build Dual-NVMe Blobs

```bash
./configs/prepare-artifacts-and-blobs.sh \
  --xolotl-dir <XOLOTL_DIR> \
  --model <MODEL_DIR>/DeepSeek-V4.1-Flash-1214-GSQ-RCO-IQ2_XXS-00001-of-00005.gguf \
  --primary-out <PRIMARY_NVME_DIR>/xolotl-opt-ista-1214.experts.primary \
  --mirror-out <MIRROR_NVME_DIR>/xolotl-opt-ista-1214.experts.mirror
```

This verifies the SHA-256 checksums, copies `rank-ista-1214-opt.bin` and `dspark-1214-opt-counts.txt` into `<XOLOTL_DIR>/local/` and prepares two blobs.
- Primary aligned blob (`--mirror-gib 135`, all **15,360** experts, reused if present)
- One mirror (~78.15 GiB under a 79 GiB cap, **9,696** experts)

The engine reads the rank in reverse when building blobs. A temporary mirror rank selects the bottom 8,046 and top 1,650 experts, preserving the full rank for Primary and runtime use. The helper checks both indexes and validates both blobs byte-for-byte against the source GGUF via `ds41_generate --check-mirror`. Use a new mirror path when upgrading from v5. Regenerating the ranking can change membership.

## Regenerating Every Artifact From Scratch

### A. Regenerate `rank.bin` via `STRATA_ROUTE_LOG` + `v41_rank_route_log.py`

Automated via `--regenerate-rank`:

```bash
./configs/prepare-artifacts-and-blobs.sh \
  --xolotl-dir <XOLOTL_DIR> \
  --model <MODEL_DIR>/DeepSeek-V4.1-Flash-1214-GSQ-RCO-IQ2_XXS-00001-of-00005.gguf \
  --engram <MODEL_DIR>/DeepSeek-V4.1-Flash-1214-Engram-IQ4_NL.gguf \
  --primary-out <PRIMARY_NVME_DIR>/xolotl-opt-ista-1214.experts.primary \
  --mirror-out <MIRROR_NVME_DIR>/xolotl-opt-ista-1214.experts.mirror \
  --regenerate-rank \
  --calib-ids benchmarks/scripts/ppl_corpus/eval_mixed.i32
```

Manually:

```bash
STRATA_ROUTE_LOG=<XOLOTL_DIR>/local/route-calib.log \
  <XOLOTL_DIR>/build-xolotl/ds41_generate \
  -m <MODEL_DIR>/DeepSeek-V4.1-Flash-1214-GSQ-RCO-IQ2_XXS-00001-of-00005.gguf \
  --backend cuda --experts gpu \
  --engram <MODEL_DIR>/DeepSeek-V4.1-Flash-1214-Engram-IQ4_NL.gguf \
  --no-enc-skip --ctx 8192 -n 0 \
  --ids-file benchmarks/scripts/ppl_corpus/eval_mixed.i32

python3 <XOLOTL_DIR>/tools/v41/engine/v41_rank_route_log.py \
  --log <XOLOTL_DIR>/local/route-calib.log \
  --gguf <MODEL_DIR>/DeepSeek-V4.1-Flash-1214-GSQ-RCO-IQ2_XXS-00001-of-00005.gguf \
  --out <XOLOTL_DIR>/local/rank-ista-1214-opt.bin
```

`v41_rank_route_log.py` sums routed `(layer, expert)` counts and orders experts by `routed_tokens / expert_blob_bytes` (using each layer's actual `gate + up + down` tensor types).

### B. Regenerate `dspark-counts.txt` via `STRATA_DSPARK_COUNT`

Set `STRATA_DSPARK_COUNT` to a writable output path when running `ds41_generate` with `STRATA_SERVE_DSPARK` enabled (both one-shot exits and `--serve` shutdown via `dsp->save_counts()` write the 3-line count matrix):

```bash
STRATA_SERVE_DSPARK=<MODEL_DIR>/DeepSeek-V4.1-Flash-1214-DSpark-xolotl.gguf \
STRATA_DSPARK_COUNT=<XOLOTL_DIR>/local/dspark-counts-fresh.txt \
  <XOLOTL_DIR>/build-xolotl/ds41_generate \
  -m <MODEL_DIR>/DeepSeek-V4.1-Flash-1214-GSQ-RCO-IQ2_XXS-00001-of-00005.gguf \
  --backend cuda --experts gpu \
  --engram <MODEL_DIR>/DeepSeek-V4.1-Flash-1214-Engram-IQ4_NL.gguf \
  --ctx 8192 -n 512 \
  --ids-file benchmarks/scripts/ppl_corpus/eval_mixed.i32
```

Then pass `STRATA_DSPARK_KEEP=<XOLOTL_DIR>/local/dspark-counts-fresh.txt:80,56,44` (or adjust per-layer keep counts to hit your target VRAM budget and coverage).

### C. Regenerate `eval_mixed.i32`

```bash
python3 benchmarks/scripts/tokenize_ppl_corpus.py \
  --tokenizer-dir <XOLOTL_DIR>/local/tokenizer \
  --input benchmarks/scripts/ppl_corpus/eval_mixed.txt \
  --out benchmarks/scripts/ppl_corpus/eval_mixed.i32
```
