# RTX 5090 単体GPU向け Xolotl DS4.1 最適化パッチ＆ベンチマーク（日本語版）

> English README: [../README.md](../README.md)

このリポジトリは、上流 [`Indras-Mirror/Xolotl`](https://github.com/Indras-Mirror/Xolotl)（`main` ブランチへ `git am --3way` 適用可。検証済みリファレンスベースは `patches/apply-patches.sh` の `XOLOTL_BASE` に一元管理され、`./patches/apply-patches.sh --print-tested-base` で確認可能。`third_party/llama.cpp` は `6050b467c07a95c7b87debd4ddac2f8ba8d9b807`）上で **`DeepSeek-V4.1-Flash-1214` (763B MoE)** を **RTX 5090 (32 GB GDDR7) + Ryzen 7 9700X (8C/16T Zen 5 AVX-512) + 96 GB DDR5 物理メモリ（Linux MemTotal 93.1 GiB / systemd cgroup 上限 `MemoryMax=89G` [89 GiB]・`MemorySwapMax=0` / Pinned MoE Arena 72.5 GiB Vision・73.5 GiB Text）+ デュアル NVMe** で高速・高精度に動作させるための最適化パッチ群・同梱成果物・設定テンプレート・実測ベンチマーク＆品質分析データ集です。

---

## ディレクトリ構成

- `patches/`: 機能別の7コミットパッチ（`0001..0007-*.patch`）、ベンダー `llama.cpp` パッチ、堅牢化済み `apply-patches.sh`（SHA-256 検証・ベースコミット厳格一致・一時 worktree 事前ドライラン・失敗時自動ロールバック）、ワークツリーからのサニタイズ付き再出力・SHA-256 更新スクリプト `sync-from-worktree.sh`
- `artifacts/`: 第三者再現用の小型非重み成果物（`rank-ista-1214-opt.bin`, `dspark-1214-opt-counts.txt`）と形式・SHA-256・再生成手順 [../artifacts/README.md](../artifacts/README.md)
- `configs/`: `build-rtx5090.sh`、`prepare-artifacts-and-blobs.sh`（Primary/Mirror Blob 構築＆`--check-mirror` 検証、`--regenerate-rank` 対応）、`engine.sh.example`、Vision / Vision+LoRA プロファイル例
- `benchmarks/scripts/`: 速度・PPL/KL・品質評価スクリプト一式（`sandbox_exec.py` による Fail-Closed OS サンドボックス実行、`verify_logits_bit_exact.py`）、`ppl_corpus/eval_mixed.txt`・同梱 `eval_mixed.i32`・決定論的トークナイズ検証 `tokenize_ppl_corpus.py`
- `benchmarks/results/`: `routing_modes_ppl_kl.json`、`perf_3modes_identical.json`、`ppl_kl_3way.json`、全36課題×3モード（108評価）の定量サマリー `task_evaluations_108_summary.json`

---

## 数値精度・決定論・ロスレス性の3区分（Verification Scope）

| 区分 | 対象機能 / フラグ | 保証内容と検証方法 |
| --- | --- | --- |
| **(A) Bitwise-identical I/O・キャッシュ・SIMD** | `read_part_cap` 4 KiB ゼロコピー `O_DIRECT`、3階層 `arena_victim()`、`STRATA_TAP_ASYNC`、Zen 5 AVX-512 `IQ4_NL` 逆量子化 | 生バイト転送または IEEE-754 float32 単精度演算と **bit-for-bit 同一**。全語彙 float32 ダンプ比較用の `verify_logits_bit_exact.py` を同梱。 |
| **(B) 実数演算下で分布保存の投機検証** | Gumbel-max + `min(1, p/q)` 投機サンプリング（`spec_accept_q`）、`DraftPolicy` ウィンドウ制御 | **厳密な実数演算下でターゲットモデルの確率分布を保存**。ただし有限精度 IEEE-754 FP32（GPU）の cuBLAS/MMVQ GEMM リダクションは検証バッチ幅 `m=1` vs `m=2..6` 間で非結合（約 `1e-6` の logit 揺らぎ）のため、DSpark オープン前の `cold` 状態とプローブ後の `warm` 状態の比較では僅差トークンの greedy `argmax` が反転し得る（`cold` / `warm` それぞれの単一 256-bit SHA-256 で検証）。 |
| **(C) ベンチマーク構成で有効な量子化・近似フラグ** | `--kv-fp4`、`--o-fp8`、`STRATA_DENSE_REQUANT=q6_K`（3モード間で共通固定）、`-fast` (`0.5/0.3`) / `default` (`1.0/0.6`) の選択バイアス `route_bias` | 速度・メモリ制約との意図的なトレードオフ。量子化フラグは3モード間で完全に固定し、ルーティングバイアスによる分布シフトは float64 KL / PPL / Top-1 一致率で定量測定。 |

> **コード評価の OS サンドボックス隔離**: `eval_quality_ab.py`、`eval_frontier_ab.py`、`eval_niche_tail_ab.py` は生成コードを `sandbox_exec.py`（`bubblewrap` 全名前空間隔離 / `docker --network=none --read-only` + `PR_SET_NO_NEW_PRIVS` + POSIX `RLIMIT`、Fail-Closed）で隔離実行します。

---

## 主な最適化内容（7コミット構成）

1. **`0001-opt-compat-*.patch`**: GSQ-RCO `IQ1_M` / `STRATA_V41_VISION_BIAS` 互換修正＋`-march=native -mtune=native` 有効化。
2. **`0002-opt-engram-*.patch`**: Zen 5 AVX-512 + F16C による `IQ4_NL` Engram 逆量子化の bit-exact ベクトル化＋`STRATA_ENGRAM_THREADS`。
3. **`0003-opt-moe-*.patch`**: `STRATA_ARENA_SKIP_HEAD` による VRAM 常駐エキスパート上位1,650個のみの部分スキップと退避末尾保護（Opt v2 の `1300` [10,083個] から Opt v4 で `1650` [非重複 **10,739個**] へ拡大）。
   - Vision 有効プロファイルは `--arena-gib 72.5`、テキスト専用プロファイル（`--vision` なし）は `--arena-gib 73.5` が目安。
   - 計測環境のホスト設定: GPU Persistence Mode 有効化、CPU スケーリングガバナ / EPP を `performance` に設定。
4. **`0004-opt-prefill-*.patch`（Opt v2）**: `STRATA_ASYNC_SPANS=1`、`upload_span` メモ化、真の Pinned Readback、`STRATA_FINISH_CHUNK=4096`、Vision 対応 `STRATA_DS41_ENGRAM_AHEAD=1`。
5. **`0005-opt-decode-*.patch`（Opt v3）**: 非同期高速 `DSpark`（`STRATA_DSPARK_FAST=1`、実数演算下で分布保存の Gumbel-max `STRATA_DSPARK_SAMPLE=1`、非対称 keep `80,56,44` の実測カバレッジ **98.22% / 99.34% / 100.00%**）、ルーティング別 `DraftPolicy` 分離、`STRATA_TAP_ASYNC=1`、`STRATA_PASSV_FPRED=1`、`STRATA_HEAD_CACHE=1`。
6. **`0006-opt-exact-*.patch`（Opt v4）**: `gpu_run_n_ex` / `gpu_run` の真のゼロコピー 4 KiB アライン `O_DIRECT`（`read_part_cap`）、`pass_v` デバイス直結 `STRATA_X_DEV=1`（層あたり往復 PCIe 80 回/pass 削減）、3階層 `arena_victim()` 退避末尾＋`im.pf_e` 保護、`DraftPolicy` 部分加法性ガード＋`stale()` 再プローブ。
7. **`0007-opt-lora-*.patch`**: 全82射影ペア FP32 `--lora`（`engram_kv` 含む、`STRATA_SHEXP_GLU=1` 融合維持・VRAM増 +3.4 MiB）、5分割スタンドアロン `--engram` GGUF 対応。

---

## 主要実測結果サマリー

### 1. Prefill / Decode 最適化の到達点（`Opt v4`）

| 計測項目 | 基準値 / Stock | Opt v4（現行） | 改善幅 |
| --- | ---: | ---: | ---: |
| **96K 新規 Prefill** (`cache_n=0`) | 73.636 s (1,305.0 tok/s) | **30.378 s (3,163.3 tok/s)** | **2.42× (+142.4%)** |
| **34.5K 新規 Prefill** (`cache_n=0`) | 29.195 s (1,183.2 tok/s) | **16.434 s (2,102.0 tok/s)** | **1.78× (+77.7%)** |
| **0-file `regrow_cache`** | ~1,030 ms | **~100–159 ms** | **約 8–10×** |
| **短文 Greedy `-exact` (`0.0/0.0`)** | 25.93 tok/s 平均 | **45.25–47.52 tok/s 平均**（最大 52.6） | **+74.5〜83.3%** |
| **Short Greedy Decode** (`T=0`, `-fast` / `default`) | Stock: 71.51 / 78.96 tok/s | **91.42 / 95.35 tok/s**¹ | **+27.8% / +20.8%** |
| **Sampled `<think>` Decode** (`T=1.0`, `-fast` / `default`) | Pre-sampled-DSpark (`Opt v2`): 83.10 / 87.65 tok/s（`-exact` `Opt v4`: 46.32 tok/s） | **93.44 / 103.82 tok/s** | **2.02× / 2.24× vs `-exact`** |
| **2,557 tok 決定論チェック（SHA-256）** | `f3707f1749642bd0` | **`f3707f1749642bd0`** | **同一状態下で Bit-Exact** |

¹ *3モード同条件計測（`perf_3modes_identical.json`、6試行×256 tok）の値。別計測の Stock→Opt v4 A/B（3プロンプト×2巡）では `-fast: 88.51 / default: 99.29 tok/s` 平均。*

### 1b. 長文 KV 再利用・マルチターン追記（`Opt v2/v3`）＆ Sampled `<think>` Decode（`Opt v3` → `Opt v4`）

| 既存コンテキスト | 項目 | Stock | Opt v1 | **Opt v2/v3** | Stock 比 / v1 比 |
| ---: | --- | ---: | ---: | ---: | ---: |
| **34.5K 再利用** | +1.1K 追記 Prefill | 8.435 s (133.6 tok/s) | 5.067 s (222.0 tok/s) | **3.557 s (316.8 tok/s)** | **2.37× / +42.7%** |
| **34.5K 再利用** | 追記＋256生成 総時間 | 10.590 s | 7.504 s | **5.811 s**（Decode 116.3 tok/s） | **−45.1% / −22.6%** |
| **96.1K 再利用** | +1.1K 追記 Prefill | 8.535 s (131.3 tok/s) | 5.301 s (211.1 tok/s) | **3.859 s (290.5 tok/s)** | **2.21× / +37.6%** |
| **96.1K 再利用** | 96K 長文 Decode | 92.13 tok/s | 101.56 tok/s | **101.77 tok/s** | **+10.5%** |
| **96.1K 再利用** | 追記＋256生成 総時間 | 11.472 s | 7.938 s | **6.489 s** | **−43.4% / −18.3%** |
| **96.1K 再利用** | 短文追記 (+104 tok) | — | ~1.9〜2.5 s | **1.251 s**（`regrow` 127 ms） | **約 −40%** |
| **96.1K 再利用** | 中文追記 (+577 tok) | — | ~3.79 s | **2.868 s**（`regrow` 140 ms） | **約 −24%** |
| **96.1K 再利用** | ツール追記 (+1,482 tok) | — | ~5.65〜5.91 s | **3.903 s**（`regrow` 159 ms） | **約 −32%** |

| Sampled `<think>` (`T=1.0, top_p=0.95`, 3プロンプト×512 tok) | Opt v2（中央値 / 平均） | Opt v3（中央値 / 平均） | **Opt v4（中央値 / 平均）** | v3 → v4 |
| --- | ---: | ---: | ---: | ---: |
| **`-exact` (`0.0 / 0.0`)** | — | 41.70 / 44.20 tok/s | **44.80 / 46.51 tok/s**（最大 45.8 tok/s） | **+7.4% / +5.2%** |
| **`-fast` (`0.5 / 0.3`)** | 79.50 / 83.10 tok/s | 84.00 / 88.27 tok/s | **84.0+ / 88.5+ tok/s** | 維持 |
| **`default` (`1.0 / 0.6`)** | 85.90 / 87.65 tok/s | 98.20 / 102.32 tok/s | **96.60 / 99.79 tok/s**（最大 102.4 tok/s） | 誤差範囲内 |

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
| **Frontier 6問** | 合計 / `content_8gram_rep > 0.25`¹ / 実時間 | 2/6 / 1/6 / 813.3 s | **3/6** / **0/6** / 470.4 s | **3/6** / 1/6 / 438.1 s |
| **全36課題** | `<think>` 退行フレーズループ（同一8-gram ≥ 8回）² | **0/36** | 3/36（最大328回） | 2/36（最大469回） |
| **全36課題 合計** | 客観正解 / 単体テスト / 途中切れ | **22/28 / 48/67 / 6/36** | **22/28 / 48/67** / 9/36 | 21/28 / 41/67 / 11/36 |
| **全36課題 合計** | **総実時間（3スイート合算）** | 2,636.8 s | 1,561.8 s | **1,513.8 s**（`fast` 比 −48.0 s / −3.1%） |

¹ *Frontier スクリプト内蔵ヒューリスティック `content_8gram_rep > 0.25`：`FC2` のパーサ/AST ボイラープレート全体の 8-gram 重複率が `0.2988` (`exact`) / `0.2254` (`fast`) / `0.2951` (`default`) となり閾値 `0.25` を跨いだもので、同一 8-gram の最大出現回数は **3回のみ**。*  
² *`<think>` 内で同一 8-gram が 8回以上反復した課題数（全36問合計）：`exact: 0/36`、`fast: 3/36`（最大328回）、`default: 2/36`（最大469回）。*

- **標準20問の実時間逆転 vs 全36問合計実時間**: 標準20問（`max_tokens=6144`）では `default` の `<think>` 膨張（**+9,284 tok, +13.4%**）と `B5_thompson_nfa_regex` の反復ループ脱落（`0/7`）により **`fast` `815.5 s` < `default` `841.8 s`**（−26.3 s）と逆転しました。一方、**全36課題合計の実時間では `exact: 2,636.8 s` / `fast: 1,561.8 s` / `default: 1,513.8 s`** であり、`default` が `fast` より **`48.0 s`（`3.1%`）速い**結果です（ただしその約3%の時間短縮と引き換えに単体テスト通過数が `48 → 41` へ低下し、途中切れが `9 → 11` 件へ増加）。
- **使い分け指針**: 普段使いのデフォルトは **`-fast`**（精度・安定性・実時間のバランス最良）、ABI・文字コード・暗号仕様など厳密性重視時は **`-exact`**、短文・非思考タスクの最高速重視時のみ **`default`** を推奨します。

### 4. 本家 `ISTA-DASLab` GSQ-RCO + FP32 `--lora` vs 旧 `AtomicChat`

| 構成 | PPL | 対純正 mean KL | Top-1 一致率 | C2 最大8-gram反復 | Frontier 6問 | 検閲トリガー6問 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `AtomicChat`（旧） | 2.6435 | 0.12806 | 88.00% | 0.7649（ループ崩壊） | 1/6 | — |
| `ISTA 純正` | **2.6021** | — (ref) | — (ref) | 0.0310 | **2/6** | **6/6** |
| **`ISTA + FP32 --lora (1.0)`** | **2.6125** | **0.00640** | **97.41%** | **0.0111** | **2/6** | **6/6** |

---

## パッチ適用・成果物準備・サマリー確認コマンド

```bash
# 保存済みベンチマーク JSON からの表再表示
python3 benchmarks/scripts/bench_3modes_perf.py --summary benchmarks/results/perf_3modes_identical.json

# 1. 新規クローン準備（ローカル main を上流追従用にクリーン維持するため opt/rtx5090 を作成し、pinned llama.cpp を配置）
git clone https://github.com/Indras-Mirror/Xolotl.git
git -C Xolotl switch -c opt/rtx5090 origin/main

git clone https://github.com/ggml-org/llama.cpp.git \
  Xolotl/third_party/llama.cpp
git -C Xolotl/third_party/llama.cpp checkout \
  6050b467c07a95c7b87debd4ddac2f8ba8d9b807

# 2. パッチ整合検証＆適用・ビルド
# （現在の HEAD [= opt/rtx5090] に対し一時 worktree 上の git am --3way ドライラン成功を基準に適用。
#   Xolotl ベース厳密一致強制は --strict-base、llama.cpp は常に 6050b467 固定［緩和は --allow-llama-base-mismatch 明示時のみ］）
./patches/apply-patches.sh --check --with-llama-cpp Xolotl
./patches/apply-patches.sh --with-llama-cpp Xolotl
./configs/build-rtx5090.sh Xolotl

# ベンチマーク厳密再現や上流競合時は、検証済みリファレンスベースへ自動チェックアウトして適用
./patches/apply-patches.sh --checkout-tested-base --with-llama-cpp Xolotl

# 開発者向け: パッチ自体のコード変更や上流競合解消を行った時のみ再エクスポート
# （日常の上流追従では再出力やドキュメントのハッシュ更新は不要）
./patches/sync-from-worktree.sh --base main --branch opt/rtx5090 --dry-run <PATCHED_XOLOTL_DIR>
./patches/sync-from-worktree.sh --base main --branch opt/rtx5090 <PATCHED_XOLOTL_DIR>

# 同梱 PPL/KL コーパス (eval_mixed.i32) の決定論的再現検証
python3 benchmarks/scripts/tokenize_ppl_corpus.py \
  --tokenizer-dir <XOLOTL_DIR>/local/tokenizer --verify

# 同梱 rank / dspark-counts の配置と Primary (135 GiB) / Mirror (65 GiB) Blob 構築＆バイト検証
# （ゼロから rank を再生成する場合は --regenerate-rank を追加）
./configs/prepare-artifacts-and-blobs.sh \
  --xolotl-dir <XOLOTL_DIR> \
  --model <MODEL_DIR>/DeepSeek-V4.1-Flash-1214-GSQ-RCO-IQ2_XXS-00001-of-00005.gguf \
  --primary-out <PRIMARY_NVME_DIR>/xolotl-opt-ista-1214.experts.primary \
  --mirror-out <MIRROR_NVME_DIR>/xolotl-opt-ista-1214.experts.mirror

# 厳格条件 PPL/KL 計測コマンドの出力
python3 benchmarks/scripts/run_ppl_kl.py cmd
```
