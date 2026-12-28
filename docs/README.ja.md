# Xolotl · Opt v5 日本語版

[English](../README.md) ・ [新規導入](#新規導入) ・ [更新と切戻し](../upgrades/v4-to-v5/README.md#日本語) ・ [配布版の実測](../benchmarks/results/opt-v5.md)

対象は **RTX 5090 単体で動かす DeepSeek-V4.1-Flash-1214 の fast・exact テキスト推論**です。Expert 転送と演算の重ね合わせ、長文脈向け CUDA カーネル、fast の実測費用に基づく検証幅の選択を更新しました。複数行の先読み後に Attention または Tier が失敗した場合、発行済みの転送完了を待って件数と所有フラグを消します。この修正による成功時や通常停止時の追加待機はありません。

[配布版の確認](../benchmarks/results/opt-v5.md)はクリーンビルド、公開固定列と96K系列を各モード1回です。公開列は v4 と全3,476行が一致し、96K初回後3要求の合計は fast 19.410秒、exact 30.907秒でした。空き VRAM の最小観測値は824 MiB です。

[開発基点 Alpha 1.35 と Opt v4 の比較](../benchmarks/results/opt-v5-history.md)では、順序を反転した2組で96K初回後3要求の API 合計が **fast 16.02%、exact 9.34% 短縮**しました。履歴付きの fast PPL は約0.69%上昇し、版間 Top-1 は両モードとも312/320一致。保守は最終的に全件完遂しましたが、fast の96Kで再編集を要し、exact では B3 の失敗と B2 の思考反復がありました。生成コードは利用前に確認してください。

測定機は Ryzen 7 9700X、RTX 5090 32 GB、DDR5 96 GB、NVMe 2台です。`default`、他の GPU やモデル、画像処理の品質は今回の検証対象外です。既存の数値精度の解説や108評価を含む旧実測表は Opt v4 までの資料です。

## 新規導入

Linux、コミット用の名前とメールを設定した Git、Bash、Python 3、CMake、Ninja、`sm_120a` 対応 CUDA を用意し、完全版 ZIP の展開先で実行します。下記の固定コミットから始めます。llama.cpp の全差分には上流の変更も含まれるため、上流の取得・適用スクリプトは実行しません。

```bash
git clone https://github.com/Indras-Mirror/Xolotl.git Xolotl
git -C Xolotl switch -c opt/rtx5090 ae7d6c8555740510bd9658f436b96a2f02291b80
git clone https://github.com/ggml-org/llama.cpp.git Xolotl/third_party/llama.cpp
git -C Xolotl/third_party/llama.cpp checkout 6050b467c07a95c7b87debd4ddac2f8ba8d9b807
./patches/apply-patches.sh --strict-base --check --with-llama-cpp Xolotl &&
  ./patches/apply-patches.sh --strict-base --with-llama-cpp Xolotl &&
  ./configs/build-rtx5090.sh Xolotl
```

SHA-256、件数、適用順、両基点を確認し、一時 worktree で検査します。失敗時には自動復旧を試みます。基点表示は `--print-tested-base`、適用前に検証済み基点へ移るには `--checkout-tested-base` を使えます。

ビルド時は llama.cpp の追跡済みファイルと累積パッチの追加7件を照合します。更新時は v5 の新規ヘッダー2件を含む Xolotl 側も照合します。両スクリプトは[共通の CUDA 検査](../configs/cuda-sources.bash)で、CMake が拾う余分なファイルのパスを表示して停止します。対象は `ggml/src/ggml-cuda/` 直下の `*.cu` と `*.cuh`、その下の `template-instances/` の `fattn-tile*.cu`、`fattn-mma*.cu`、`mmq*.cu`、`mmf*.cu`、および Xolotl の `third_party/exllamav3/coop/quant/comp_units/exl3_moe_coop_inst_*.cu` です。Git の無視対象も検出します。自動削除は行わないため、表示されたファイルを対象外に移動してから再実行してください。無関係な未追跡のメモ、ログ、モデル、ビルド成果物は残せます。

v5 の CUDA 変更が上流パッチの逆適用検査と競合するため、配布スクリプトは llama.cpp の照合結果が v5 と一致した場合だけ `STRATA_GGML_ALLOW_UNPATCHED` を有効にします。この場合の CMake 警告は想定内です。再ビルドにも同梱スクリプトを使います。

## Opt v4 からの更新と切戻し

[公開 v4](https://github.com/15yen/xolotl-ds41-rtx5090-opt/tree/51439a953c141ff2cd007240d47167571cf9b4f1) の復元先は `51439a953c141ff2cd007240d47167571cf9b4f1` です。llama.cpp の未コミットの v4 適用分も残し、更新用 ZIP だけを展開して実行します。

```bash
X=/path/to/Xolotl
./upgrades/v4-to-v5/upgrade.sh --check "$X" &&
  ./upgrades/v4-to-v5/upgrade.sh "$X" &&
  ./configs/build-rtx5090.sh "$X"
```

切戻しは両方の `upgrade.sh` に `--reverse` を追加して再ビルドします。[片側で失敗した場合の復旧手順](../upgrades/v4-to-v5/README.md#日本語)も参照してください。

## ディレクトリ構成

- [upgrades/v4-to-v5/](../upgrades/v4-to-v5/README.md) に本体と llama.cpp の増分、検査・適用・撤回用スクリプトを収録。
- `patches/`: 機能別の9コミットパッチ（`0001..0009-*.patch`）、ベンダー `llama.cpp` パッチ、堅牢化済み `apply-patches.sh`（SHA-256 検証・ベースコミット厳格一致・一時 worktree 事前ドライラン・失敗時自動ロールバック）、ワークツリーからのサニタイズ付き再出力・SHA-256 更新スクリプト `sync-from-worktree.sh`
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

## 主な最適化内容（9コミット構成）

1. **`0001-opt-compat-*.patch`**: GSQ-RCO `IQ1_M` / `STRATA_V41_VISION_BIAS` 互換修正＋`-march=native -mtune=native` 有効化。
2. **`0002-opt-engram-*.patch`**: Zen 5 AVX-512 + F16C による `IQ4_NL` Engram 逆量子化の bit-exact ベクトル化＋`STRATA_ENGRAM_THREADS`。
3. **`0003-opt-moe-*.patch`**: `STRATA_ARENA_SKIP_HEAD` による VRAM 常駐エキスパート上位1,650個のみの部分スキップと退避末尾保護（Opt v2 の `1300` [10,083個] から Opt v4 で `1650` [非重複 **10,739個**] へ拡大）。
   - Vision 有効プロファイルは `--arena-gib 72.5`、テキスト専用プロファイル（`--vision` なし）は `--arena-gib 73.5` が目安。
   - 計測環境のホスト設定: GPU Persistence Mode 有効化、CPU スケーリングガバナ / EPP を `performance` に設定。
4. **`0004-opt-prefill-*.patch`（Opt v2）**: `STRATA_ASYNC_SPANS=1`、`upload_span` メモ化、真の Pinned Readback、`STRATA_FINISH_CHUNK=4096`、Vision 対応 `STRATA_DS41_ENGRAM_AHEAD=1`。
5. **`0005-opt-decode-*.patch`（Opt v3）**: 非同期高速 `DSpark`（`STRATA_DSPARK_FAST=1`、実数演算下で分布保存の Gumbel-max `STRATA_DSPARK_SAMPLE=1`、非対称 keep `80,56,44` の実測カバレッジ **98.22% / 99.34% / 100.00%**）、ルーティング別 `DraftPolicy` 分離、`STRATA_TAP_ASYNC=1`、`STRATA_PASSV_FPRED=1`、`STRATA_HEAD_CACHE=1`。
6. **`0006-opt-exact-*.patch`（Opt v4）**: `gpu_run_n_ex` / `gpu_run` の真のゼロコピー 4 KiB アライン `O_DIRECT`（`read_part_cap`）、`pass_v` デバイス直結 `STRATA_X_DEV=1`（層あたり往復 PCIe 80 回/pass 削減）、3階層 `arena_victim()` 退避末尾＋`im.pf_e` 保護、`DraftPolicy` 部分加法性ガード＋`stale()` 再プローブ。
7. **`0007-opt-lora-*.patch`**: 全82射影ペア FP32 `--lora`（`engram_kv` 含む、`STRATA_SHEXP_GLU=1` 融合維持・VRAM増 +3.4 MiB）、5分割スタンドアロン `--engram` GGUF 対応。
8. **`0008-Opt-v5-*.patch`** で Expert 演算の先行、Attention と予測の並行処理、少数行の演算、fast の費用学習を更新。新規ヘッダー2件を含みます。
9. **`0009-Opt-v5-*.patch`** でエラー時の先読み破棄を追加。

---

## Opt v4 までの実測結果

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

## モデルの準備と既存ベンチマーク

新規導入とビルドの後、モデル、Engram、DSpark、LoRA、待機用 Vision ファイル、トークナイザー、上流の Python 依存関係を別途用意します。配布ルートで例示パスを実際のパスに置き換えて実行します。

```bash
python3 benchmarks/scripts/bench_3modes_perf.py --summary benchmarks/results/perf_3modes_identical.json
# 同梱 PPL/KL コーパス (eval_mixed.i32) の決定論的再現検証
python3 benchmarks/scripts/tokenize_ppl_corpus.py \
  --tokenizer-dir Xolotl/local/tokenizer --verify

# 同梱 rank / dspark-counts の配置と Primary (135 GiB) / Mirror (65 GiB) Blob 構築＆バイト検証
# （ゼロから rank を再生成する場合は --regenerate-rank を追加）
./configs/prepare-artifacts-and-blobs.sh \
  --xolotl-dir Xolotl \
  --model /path/to/model/DeepSeek-V4.1-Flash-1214-GSQ-RCO-IQ2_XXS-00001-of-00005.gguf \
  --primary-out /primary/nvme/xolotl-opt-ista-1214.experts.primary \
  --mirror-out /mirror/nvme/xolotl-opt-ista-1214.experts.mirror
```

```bash
mkdir -p Xolotl/local/logs
install -m 755 configs/engine.sh.example Xolotl/local/engine.sh
cp configs/config-ista-1214-vision-lora.example.json Xolotl/local/opt.json
```

`engine.sh` の `MODEL_DIR` と JSON の各パス、Blob の出力先を実環境に合わせます。エンジンの制限には systemd のユーザースコープを使います。起動後はモデル名の末尾に `-fast` または `-exact` を指定します。

```bash
python3 Xolotl/tools/v41/serve/serve_ds41.py --engine strata --config "$PWD/Xolotl/local/opt.json" --host 127.0.0.1 --port 8150
```

### 汎用の PPL/KL コマンドを表示する

配布ルートから Python 3 と NumPy で実行します。モデルは読み込まず、バイアス両方が0の汎用例を表示します。公開測定で使った LoRA やメモリ設定などは省略されています。

```bash
python3 benchmarks/scripts/run_ppl_kl.py print-cmds \
  --bin ./Xolotl/build-xolotl/ds41_generate \
  --model /path/to/model.gguf
```

### Opt v5 の公開固定列を再現する

前述のランチャーと同梱 rank を使用します。サーバーを停止し、調整用の環境変数を引き継がない Bash から、下記3か所の絶対パスを実環境に合わせて実行してください。出力2本で約3.6 GB 必要です。ランチャー既定の dense q6_K、再拡張余裕0.85 GiB を使い、`STRATA_SERVE_DSPARK` を空にして DSpark を無効化します。モード間で変える推論条件は fast 0.5/0.3、exact 0/0 のバイアス2値です。出力とキャッシュ用スロットは分けます。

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

SHA-256 は[同じモードの公開値](../benchmarks/results/opt-v5.md)と照合します。公開時は各モードをそれぞれ **Opt v4 の同モードの保存分**と比較しました。fast と exact の相互比較ではありません。ダンプは全3,476行×129,280語の FP32 で、公開した PPL・KL・Top-1 は次トークンがある先頭3,475行で採点しました。汎用の `compare --tokens` は PPL にこの3,475行を使い、KL と Top-1 一致率には最終行も含めます。

### パッチの保守

保守用の再出力は9コミットのブランチから行います。以下の結果を確認した上で `--dry-run` を外します。llama.cpp 側も変更した場合は `--update-llama-sha`、マニフェスト、ツリー検査と更新差分も確認します。

```bash
./patches/sync-from-worktree.sh --base ae7d6c8555740510bd9658f436b96a2f02291b80 --branch opt/rtx5090 --dry-run Xolotl
```
