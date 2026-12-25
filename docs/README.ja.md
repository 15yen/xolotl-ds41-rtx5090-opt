# RTX 5090 単体GPU向け Xolotl DS4.1 最適化パッチ＆ベンチマーク（日本語版）

> English README: [../README.md](../README.md)

このリポジトリは、上流 [`Indras-Mirror/Xolotl`](https://github.com/Indras-Mirror/Xolotl)（ベースコミット `cdb98208d750c1b6edbf99dad71f3ddaad018186`、`third_party/llama.cpp` `6050b467c07a95c7b87debd4ddac2f8ba8d9b807`）上で **`DeepSeek-V4.1-Flash-1214` (763B MoE)** を **RTX 5090 (32 GB) + Ryzen 7 9700X (Zen 5 AVX-512) + 96 GB DDR5 + デュアル NVMe** で高速・高精度に動作させるための最適化パッチ群・設定テンプレート・実測ベンチマーク＆品質分析データ集です。

---

## ディレクトリ構成

- `patches/`: 機能別の7コミットパッチ（`0001..0007-*.patch`）、ベンダー `llama.cpp` パッチ、`apply-patches.sh`
- `configs/`: `build-rtx5090.sh`、`engine.sh.example`、Vision / Vision+LoRA プロファイル例
- `benchmarks/scripts/`: 速度・PPL/KL・品質評価スクリプト一式と `ppl_corpus/eval_mixed.txt`
- `benchmarks/results/`: `routing_modes_ppl_kl.json`、`perf_3modes_identical.json`、`ppl_kl_3way.json`、および全36課題×3モード（108評価）の定量サマリー `task_evaluations_108_summary.json`

---

## 主な最適化内容（7コミット構成）

1. **`0001-opt-compat-*.patch`**: GSQ-RCO `IQ1_M` / `STRATA_V41_VISION_BIAS` 互換修正＋`-march=native -mtune=native` 有効化。
2. **`0002-opt-engram-*.patch`**: Zen 5 AVX-512 + F16C による `IQ4_NL` Engram 逆量子化の bit-exact ベクトル化＋`STRATA_ENGRAM_THREADS`。
3. **`0003-opt-moe-*.patch`**: `STRATA_ARENA_SKIP_HEAD` による VRAM 常駐エキスパート上位1,650個のみの部分スキップと退避末尾保護（非重複 **10,739** 個をメモリ常駐）。
4. **`0004-opt-prefill-*.patch`（Opt v2）**: `STRATA_ASYNC_SPANS=1`、`upload_span` メモ化、真の Pinned Readback、`STRATA_FINISH_CHUNK=4096`、Vision 対応 `STRATA_DS41_ENGRAM_AHEAD=1`。
5. **`0005-opt-decode-*.patch`（Opt v3）**: 非同期高速 `DSpark`（`STRATA_DSPARK_FAST=1`、数学的ロスレス Gumbel-max `STRATA_DSPARK_SAMPLE=1`）、ルーティング別 `DraftPolicy` 分離、`STRATA_TAP_ASYNC=1`、`STRATA_PASSV_FPRED=1`、`STRATA_HEAD_CACHE=1`。
6. **`0006-opt-exact-*.patch`（Opt v4）**: `gpu_run_n_ex` / `gpu_run` の真のゼロコピー 4 KiB アライン `O_DIRECT`（`read_part_cap`）、`pass_v` デバイス直結 `STRATA_X_DEV=1`（層あたり往復 PCIe 80 回/pass 削減）、3階層 `arena_victim()` 退避末尾＋`im.pf_e` 保護、`DraftPolicy` 部分加法性ガード＋`stale()` 再プローブ。
7. **`0007-opt-lora-*.patch`**: 全82射影ペア FP32 `--lora`（`engram_kv` 含む、`STRATA_SHEXP_GLU=1` 融合維持・VRAM増 +3.4 MiB）、5分割スタンドアロン `--engram` GGUF 対応。

---

## 主要実測結果サマリー

### 1. Prefill / Decode 最適化の到達点（`Opt v4`）

| 計測項目 | Stock | Opt v4（現行） | 改善幅 |
| --- | ---: | ---: | ---: |
| **96K 新規 Prefill** (`cache_n=0`) | 73.636 s (1,305.0 tok/s) | **30.378 s (3,163.3 tok/s)** | **2.42× (+142.4%)** |
| **34.5K 新規 Prefill** (`cache_n=0`) | 29.195 s (1,183.2 tok/s) | **16.434 s (2,102.0 tok/s)** | **1.78× (+77.7%)** |
| **0-file `regrow_cache`** | ~1,030 ms | **~100–159 ms** | **約 8–10×** |
| **短文 Greedy `-exact` (`0.0/0.0`)** | 25.93 tok/s 平均 | **45.25–47.52 tok/s 平均**（最大 52.6） | **+74.5〜83.3%** |
| **2,557 tok 決定論チェック（SHA-256）** | `f3707f1749642bd0` | **`f3707f1749642bd0`** | **100% Bit-Exact 一致** |

### 2. ルーティング3モード同条件比較（`ISTA-DASLab` + FP32 `--lora 1.0`）

| モード (`route_bias`) | PPL (3,475 tok) | 対 `exact` mean KL | Top-1 一致率 (全体 / コード) | 32K+1K 再利用 Decode | 短文 Greedy / Sampled `<think>` 平均 |
| --- | ---: | ---: | ---: | ---: | ---: |
| **`exact`** (`0.0 / 0.0`) | **2.6125** | — (ref) | — (ref) | 52.00 tok/s (1.00×) | 47.52 / 46.32 tok/s |
| **`fast`** (`0.5 / 0.3`) | **2.6322** | 0.04138 | **93.70% / 97.83%** | 90.10 tok/s (1.73×) | 91.42 / 93.44 tok/s |
| **`default`** (`1.0 / 0.6`) | 2.7764 | 0.08187 | 90.96% / 97.05% | **120.20 tok/s (2.31×)** | **95.35 / 103.82 tok/s** |

### 3. 全36課題 × 3モード（108評価）品質サマリー

| 評価スイート | 指標 | **`exact`** | **`fast`** | **`default`** |
| --- | --- | ---: | ---: | ---: |
| **ニッチ専門知識 10問** | 正解 / 途中切れ / 総時間 | **8/10** / 1/10 / 501.6 s | 7/10 / 2/10 / 275.9 s | 7/10 / 1/10 / 233.8 s |
| **標準 20問** | 数学(A) / コード(B) / 単体テスト | **6/6 / 6/6 / 39/39** | **6/6 / 6/6 / 39/39** | 6/6 / 5/6 / 32/39 |
| **標準 20問** | 途中切れ / 総出力 tok / 実時間 | 3/20 / 69,132 / 1,321.9 s | 5/20 / 69,463 / **815.5 s** | 7/20 / 78,747 / 841.8 s |
| **Frontier 6問** | 合計 / 反復ループ / 実時間 | 2/6 / 1/6 / 813.3 s | **3/6** / **0/6** / 470.4 s | **3/6** / 1/6 / 438.1 s |
| **全36課題 合計** | 客観正解 / 単体テスト / 途中切れ | **22/28 / 48/67 / 6/36** | **22/28 / 48/67** / 9/36 | 21/28 / 41/67 / 11/36 |

- **実時間逆転現象**: 標準20問では `default` の `<think>` 出力が **+9,284 tok（+13.4%）** 膨張し、`B5_thompson_nfa_regex` が反復ループで `0/7` に脱落した結果、完了時間は **`fast` `815.5 s` < `default` `841.8 s`** と逆転しました。
- **使い分け指針**: 普段使いのデフォルトは **`-fast`**（精度・安定性・実時間のバランス最良）、ABI・文字コード・暗号仕様など厳密性重視時は **`-exact`**、短文・非思考タスクの最高速重視時のみ **`default`** を推奨します。

### 4. 本家 `ISTA-DASLab` GSQ-RCO + FP32 `--lora` vs 旧 `AtomicChat`

| 構成 | PPL | 対純正 mean KL | Top-1 一致率 | C2 最大8-gram反復 | Frontier 6問 | 検閲トリガー6問 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `AtomicChat`（旧） | 2.6435 | 0.12806 | 88.00% | 0.7649（ループ崩壊） | 1/6 | — |
| `ISTA 純正` | **2.6021** | — (ref) | — (ref) | 0.0310 | **2/6** | **6/6** |
| **`ISTA + FP32 --lora (1.0)`** | **2.6125** | **0.00640** | **97.41%** | **0.0111** | **2/6** | **6/6** |

---

## パッチ適用・サマリー確認コマンド

```bash
# 保存済みベンチマーク JSON からの表再表示
python3 benchmarks/scripts/bench_3modes_perf.py --summary benchmarks/results/perf_3modes_identical.json

# 上流 Indras-Mirror/Xolotl (cdb98208) へのパッチ適用チェック＆ビルド
./patches/apply-patches.sh <XOLOTL_DIR> --check --with-llama-cpp
./patches/apply-patches.sh <XOLOTL_DIR> --with-llama-cpp
./configs/build-rtx5090.sh <XOLOTL_DIR>
```
