# RTX 5090 単体向け Xolotl Opt v5 最適化パッチとベンチマーク

[English](../README.md) · [main から新規導入](#パッチ適用と再現手順) · [長い会話の比較](#長い会話を再利用したときの応答時間) · [固定入力の精度](#固定入力での数値精度) · [過去の実測](#主要実測結果サマリー)

Opt v5 は RTX 5090 1枚で **DeepSeek-V4.1-Flash-1214** のテキスト推論を行います。Expert の転送と演算を重ね、長文脈のプリフィルと複数トークンのデコードを高速化します。Attention または Tier の失敗時には、先読みした古い状態を破棄します。

## Opt v5 の性能と測定環境

96K の初回入力後、続く3要求の API 合計は **fast 19.410 秒、exact 30.907 秒**でした。各モード1系列で、空き VRAM の最小観測値は **824 MiB** です。後述の[旧版との直接比較](#長い会話を再利用したときの応答時間)には、復旧修正前の実行ファイルを使いました。

- **機材** — RTX 5090（32 GB GDDR7）1枚、Ryzen 7 9700X（8コア16スレッド、Zen 5 AVX-512）、DDR5 96 GB（Linux MemTotal 93.1 GiB）、NVMe 2台（主系 Gen4、ミラー Gen3）。
- **環境** — Ubuntu 26.04.1、CUDA 13.5、GCC 15.2、CMake Release ビルド（`sm_120a`）。エンジンの固定メモリ領域は 72.5 GiB、`MemoryMax=89G`、`MemorySwapMax=0`。
- **モデル** — ISTA-DASLab の DeepSeek-V4.1-Flash-1214（763B MoE）、GSQ-RCO IQ2_XXS（2.00 bpw）、IQ4_NL Engram、FP32 Uncensored LoRA（係数 1.0）、q2_K DSpark、BF16 Vision 待機構成。入力はテキストのみです。

- **`-fast`** は VRAM 加点 0.5、ファイル減点 0.3 で常駐 Expert を優先し、実測コストに応じて草稿の長さを調整します。
- **`-exact`** は両方のルーティングバイアスを 0 にします。KV の FP4、Attention 出力の FP8、Dense 重みの q6_K は両モードで共通です。

### 最初の応答までの時間と生成速度

2026年12月28日、各モードで空のキャッシュから4要求を順に実行しました。DSpark のコスト学習を有効にし、温度 0、seed 42、推論労力 `none` を指定しました。API 時間はストリーム完了まで、TTFT は空でない本文が最初に届くまでの時間です。TTFT には Prefill 以外の処理も含まれます。Decode 速度は最初の1トークンを除いた出力数をエンジンの生成時間で割った値です。

| モード | 要求 | 再利用 tok | 新規 tok | 出力 tok | 終了理由 | API (秒) | TTFT (秒) | Decode (秒) | Decode (tok/s) |
|---|---|---|---|---|---|---|---|---|---|
| fast | 96K 初回 | 0 | 98304 | 128 | length | 27.842 | 26.051 | 1.790 | 70.95 |
| fast | 1K 追記 | 98304 | 1024 | 1024 | length | 9.469 | 3.245 | 6.223 | 164.39 |
| fast | 6K 追記 | 99328 | 6144 | 128 | length | 8.611 | 7.144 | 1.466 | 86.64 |
| fast | 確認 | 105472 | 35 | 7 | stop | 1.329 | 1.197 | 0.132 | 45.63 |
| exact | 96K 初回 | 0 | 98304 | 128 | length | 30.356 | 26.261 | 4.094 | 31.02 |
| exact | 1K 追記 | 98304 | 1024 | 1024 | length | 18.962 | 3.083 | 15.878 | 64.43 |
| exact | 6K 追記 | 99328 | 6144 | 128 | length | 10.535 | 6.974 | 3.560 | 35.68 |
| exact | 確認 | 105472 | 35 | 7 | stop | 1.410 | 1.062 | 0.347 | 17.27 |

出力上限は順に 128、1,024、128、60 トークンです。最初の3要求は上限終了（`length`）、確認要求は両モードとも `["Maple",6]` を返し正常終了（`stop`）しました。合計は丸め前の時間から算出しました。各1系列のため試行間のばらつきは分かりません。

### 固定入力での数値精度

[eval_mixed.i32](../benchmarks/scripts/ppl_corpus/eval_mixed.i32) を使い、`--ctx 8192 --seed 42 --temp 0 --bias-prompt 2567 --no-enc-skip --ppl`、DSpark 無効で各モード1回ずつ CLI を実行しました。比較対象は **Opt v4 の同一モード**の保存値です。全 3,476 行 × 129,280 語の FP32 logits はすべて有限でバイト単位で一致し、最大絶対差は 0 でした。次トークンがある 3,475 位置を自然対数の float64 log-softmax で採点しました。

| モード | 一致行 | PPL | 平均 NLL | 次トークン正解数 | 平均 KL(v4 ‖ v5) | Top-1 一致数 |
|---|---|---|---|---|---|---|
| fast | 3476/3476 | 2.632181205 | 0.967812858 | 2626/3475 | 0 | 3475/3475 |
| exact | 3476/3476 | 2.612507291 | 0.960310408 | 2627/3475 | 0 | 3475/3475 |

Top-1 一致率は両モード 100% です。正解数は実際の次トークンと一致した数、一致数は参照モデルと第1候補が同じだった数です。全語彙の SHA-256 は[再現手順の結果の照合](ppl-kl.md#check-the-results--結果の照合)に掲載しています。

### 起動時間とメモリ使用量

| 実行方法 | モード | ロードまたは起動 (秒) | RAM 最大 (GiB) | swap (B) | 空き VRAM 最小 (MiB) |
|---|---|---|---|---|---|
| CLI | fast | 42.100 | 84.014 | 0 | 1028 |
| CLI | exact | 33.700 | 84.989 | 0 | 1028 |
| サーバー | fast | 58.028 | 86.936 | 0 | 824 |
| サーバー | exact | 61.029 | 87.975 | 0 | 824 |

CLI はモデル読み込みまで、サーバーはヘルスチェック成功までの時間です。RAM はエンジンの cgroup に計上された全使用量で、上限 89 GiB、swap 無効です。VRAM の余裕は初期 1.0 GiB、キャッシュ再拡張時 0.85 GiB に設定し、空き 1 GiB 未満の標本で警告が出ました。短時間の低下は観測から漏れるため、他のプロセスとの同時使用に注意してください。メモリ不足、CUDA 障害、異常終了はありませんでした。

当時検証した2つの導入経路でソースは一致しました。12月28日にパッチ適用済み上流から[同梱スクリプト](../configs/build-rtx5090.sh)で1回クリーンビルドした `ds41_generate` の SHA-256 は `aaffdb664126f6fcf5439617b7453fdf7314e03277aedec4633088fbc50b1754` です。ビルドパスやツールチェーンにより変わり得ます。

### 長い会話を再利用したときの応答時間

**Opt v4 と、先読み失敗時の復旧修正を加える前の Opt v5** を2026年12月28日に比較しました。機材は同じ RTX 5090、Ryzen 7 9700X、DDR5 96 GB、NVMe 2台で、ISTA IQ2_XXS、IQ4_NL Engram、LoRA 係数 1.0 を使用しました。各履歴長・モードで v4 を先に実行する組と逆順の組を1回ずつ測定し、版ごとに平均しました。両版とも DSpark のコスト学習を有効にし、温度 0、seed 42 で実行しました。要求送信からストリーム完了までを計時し、起動時間と要求間の待機は除外しました。短縮率は丸め前の平均値から求めました。2組では通常のばらつきは推定できません。

| モード | 履歴長 | 初回 API 秒数（v4 → 修正前 v5） | 初回後の API 秒数（v4 → 修正前 v5） | 初回後の短縮率 |
|---|---:|---:|---:|---:|
| fast | 32K | 16.97 → 14.22 | 8.31 → 7.18 | 13.6% |
| fast | 96K | 36.094 → 27.887 | 23.407 → 19.657 | 16.02% |
| fast | 192K | 65.91 → 49.87 | 12.05 → 10.25 | 14.9% |
| exact | 32K | 16.68 → 14.22 | 13.43 → 12.44 | 7.4% |
| exact | 96K | 38.496 → 30.355 | 34.421 → 31.205 | 9.34% |
| exact | 192K | 68.81 → 52.07 | 21.78 → 19.70 | 9.5% |

32K・192K の初回後は 1,024 トークンの追記1要求です。初回／追記の出力数は順に 1／512、128／1,024 でした。96K は初回 98,304 トークンに 1,024、6,144、35 トークンを追加しました。出力数は両版で一致しました。

- 96K 初回後の**3要求合計**は fast で **16.02%**（各組 3.205 秒、4.297 秒）、exact で **9.34%**（2.367 秒、4.064 秒）短縮しました。
- 6K 追記の平均 API 時間は fast で 10.768 → 8.756 秒、exact で 12.321 → 10.626 秒でした。exact の生成時間だけでは一方の組で短縮が 3.5 ms にとどまり、最後の確認要求の TTFT は平均 19.1 ms 増えました。

### 長い履歴を使ったときの精度

この比較でも公開固定列は同一モード同士で全 3,476 行の FP32 logits が一致しました。別の履歴付き試験では **112,675 トークンを再利用し、6,143 トークンを追記**しました。英語、日本語、Rust、Python、C++ の各64位置を採点し、全語彙がバイト単位で一致した行は両モードとも 0 行でした。

| モード | PPL（v4 → 修正前 v5） | 平均 KL(v4 ‖ 修正前 v5) | Top-1 一致数 | 正解数（v4 → 修正前 v5） |
|---|---:|---:|---:|---:|
| fast | 4.247378 → 4.276645 | 0.003861 | 312/320 | 220 → 221 |
| exact | 4.234592 → 4.207170 | 0.004005 | 312/320 | 220 → 221 |

fast の PPL は全5分野で上昇し、全体で 0.69% 上昇しました。exact は英語で上昇し、全体では 0.65% 低下しました。キャッシュ容量と生成文も変わるため、差を単一の原因に帰すことはできません。

### 保守とコード生成の成否

各モード・各版で13課題を1回ずつ評価し、Opt v4 は保存済みの回答を使いました。表の矢印は **Opt v4 → 復旧修正前の Opt v5** です。コード6問は過去の評価からの抜粋です。

| モード | 保守完遂 | 範囲処理関数の検査 | コード課題合格 | 単体テスト合格 | 日本語長文の安定性合格 |
|---|---:|---:|---:|---:|---:|
| fast | 3/3 → 3/3 | 532/532 → 532/532 | 5/6 → 6/6 | 32/39 → 39/39 | 0/3 → 0/3 |
| exact | 3/3 → 3/3 | 532/532 → 532/532 | 6/6 → 5/6 | 39/39 → 36/39 | 0/3 → 0/3 |

- 修正前の Opt v5 の fast は 96K の保守で計算ミスが可視テストで見つかり、再編集が必要でした。Thompson NFA による正規表現の課題は新たに合格しました。
- 同じ版の exact は有効期限とバイト上限のある LRU キャッシュで、追い出し時の2値を3変数に展開して失敗し、4/7 テスト合格でした。有界キューの修正では思考の 8-gram 重複率が 82.23% に達しましたが、テストは 6/6 合格でした。誤答や反復の頻度を一般化できる試行数ではありません。

この直接比較に使用した実行ファイルの SHA-256 は次のとおりです。

- Opt v4 `042ab43b19ae4a6adad9000c47e01a95b4b286e9fc11d88f89f2d6704b6ea4f9`
- 復旧修正前の Opt v5 `711549c32366ed2c269c2d06c252dd2868f4ed5d88cf585738845f8e30ab2d78`

## ディレクトリ構成

- `patches/` — 機能別の9コミットパッチ（`0001..0009-*.patch`）、同梱の `llama.cpp` パッチ、堅牢化済み `apply-patches.sh`（SHA-256 検証・ベースコミット厳格一致・一時 worktree 事前ドライラン・失敗時にロールバックを試行）、ワークツリーからのサニタイズ付き再出力・SHA-256 更新スクリプト `sync-from-worktree.sh`
- `artifacts/` — 第三者再現用の小型非重み成果物（`rank-ista-1214-opt.bin`, `dspark-1214-opt-counts.txt`）と形式・SHA-256・再生成手順 [../artifacts/README.md](../artifacts/README.md)
- `configs/` — `build-rtx5090.sh`、`prepare-artifacts-and-blobs.sh`（Primary/Mirror Blob 構築＆`--check-mirror` 検証、`--regenerate-rank` 対応）、`engine.sh.example`、Vision / Vision+LoRA プロファイル例
- `benchmarks/scripts/` — 速度・PPL/KL・品質評価スクリプト一式（`sandbox_exec.py` による Fail-Closed OS サンドボックス実行、`verify_logits_bit_exact.py`）、`ppl_corpus/eval_mixed.txt`・同梱 `eval_mixed.i32`・決定論的トークナイズ検証 `tokenize_ppl_corpus.py`
- `benchmarks/results/` の Opt v4 保存データ — `routing_modes_ppl_kl.json`、`perf_3modes_identical.json`、`ppl_kl_3way.json`、全36課題×3モード（108評価）の定量サマリー `task_evaluations_108_summary.json`

---

## VRAM・RAM・NVMe の3階層配置

使用頻度の高い Expert から順に配置します。以下の常駐数と所要時間は Opt v2〜v4 当時の測定例です。Opt v5 の実際の常駐数はプロファイルと空き容量で変わります。

1. **VRAM** — Vision は `per_image: true`、`standby: true`、`lend_mib: 3200` で待機し、待機時 VRAM は 0 MiB でした。上位約 2,558〜2,567 Expert と Dense 重み、FP4 KV、CUDA グラフ（`DS41_PASS_GRAPH_MIB=768`）を配置します。DSpark は各層 1,521 選択の記録を基に均等配置の192個から計180個に絞りました。
2. **固定 RAM** — `--arena-skip-resident` と `STRATA_ARENA_DEDUP=1` で常駐上位 1,650 個（約 13.2 GiB）の重複を避けます。退避可能な末尾約900枠は RAM にも保持し、`arena_victim()` で保護します。NVMe から約810個を追加で RAM に移し、ファイル読み込みなしの `regrow_cache` は約 100 ms でした。
3. **NVMe** — 4 KiB 境界の `O_DIRECT` で主系（`STRATA_BLOB_PRIMARY`、全 15,360 個）とミラー（`STRATA_BLOB_MIRROR`、低頻度の 8,046 個）から並行転送します。帯域差に合わせ `STRATA_D3_READERS=16`、`STRATA_D3_PARTS=32`、`STRATA_DEC_READERS=16`、`STRATA_DEC_PARTS=32`、`STRATA_MIRROR_POLICY=2`、`STRATA_MIRROR_BW=0.33`、`STRATA_BLOB_MIRROR_SHARE=0.28`、`STRATA_D3_SPEC=0` を使用しました。

## 数値精度・決定論・ロスレス性の3区分（Verification Scope）

| 区分 | 対象機能 / フラグ | 保証内容と検証方法 |
| --- | --- | --- |
| **Bitwise-identical I/O・キャッシュ・SIMD** | `read_part_cap` 4 KiB ゼロコピー `O_DIRECT`、3階層 `arena_victim()`、`STRATA_TAP_ASYNC`、Zen 5 AVX-512 `IQ4_NL` 逆量子化 | 生バイト転送または IEEE-754 float32 単精度演算と **bit-for-bit 同一**。全語彙 float32 ダンプ比較用の `verify_logits_bit_exact.py` を同梱。 |
| **実数演算下で分布保存の投機検証** | Gumbel-max + `min(1, p/q)` 投機サンプリング（`spec_accept_q`）、`DraftPolicy` ウィンドウ制御 | **厳密な実数演算下でターゲットモデルの確率分布を保存**。ただし有限精度 IEEE-754 FP32（GPU）の cuBLAS/MMVQ GEMM リダクションは検証バッチ幅 `m=1` vs `m=2..6` 間で非結合（約 `1e-6` の logit 揺らぎ）のため、DSpark オープン前の `cold` 状態とプローブ後の `warm` 状態の比較では僅差トークンの greedy `argmax` が反転し得る（`cold` / `warm` それぞれの単一 256-bit SHA-256 で検証）。 |
| **ベンチマーク構成で有効な量子化・近似フラグ** | `--kv-fp4`、`--o-fp8`、`STRATA_DENSE_REQUANT=q6_K`（Opt v4 の3モード間で共通固定）、`-fast` (`0.5/0.3`) / `default` (`1.0/0.6`) の選択バイアス `route_bias` | 速度・メモリ制約との意図的なトレードオフ。量子化フラグはOpt v4 の3モード間で完全に固定し、ルーティングバイアスによる分布シフトは float64 KL / PPL / Top-1 一致率で定量測定。 |

> **コード評価の OS サンドボックス隔離** — `eval_quality_ab.py`、`eval_frontier_ab.py`、`eval_niche_tail_ab.py` は生成コードを `sandbox_exec.py`（`bubblewrap` 全名前空間隔離 / `docker --network=none --read-only` + `PR_SET_NO_NEW_PRIVS` + POSIX `RLIMIT`、Fail-Closed）で隔離実行します。

---

## 主な最適化内容（9コミット構成）

1. **`0001-opt-compat-*.patch`** — GSQ-RCO `IQ1_M` / `STRATA_V41_VISION_BIAS` 互換修正＋`-march=native -mtune=native` 有効化。
2. **`0002-opt-engram-*.patch`** — Zen 5 AVX-512 + F16C による `IQ4_NL` Engram 逆量子化の bit-exact ベクトル化＋`STRATA_ENGRAM_THREADS`。
3. **`0003-opt-moe-*.patch`** — `STRATA_ARENA_SKIP_HEAD` による VRAM 常駐エキスパート上位1,650個のみの部分スキップと退避末尾保護（Opt v2 の `1300` [10,083個] から Opt v4 で `1650` [非重複 **10,739個**] へ拡大）。
   - Vision 有効プロファイルは `--arena-gib 72.5`、テキスト専用プロファイル（`--vision` なし）は `--arena-gib 73.5` が目安。
   - 測定時には GPU Persistence Mode を有効にし、CPU スケーリングガバナ / EPP を `performance` に設定。
4. **`0004-opt-prefill-*.patch`** — `STRATA_ASYNC_SPANS=1`、`upload_span` メモ化、真の Pinned Readback、`STRATA_FINISH_CHUNK=4096`、Vision 対応 `STRATA_DS41_ENGRAM_AHEAD=1`。
5. **`0005-opt-decode-*.patch`** — 非同期高速 `DSpark`（`STRATA_DSPARK_FAST=1`、実数演算下で分布保存の Gumbel-max `STRATA_DSPARK_SAMPLE=1`、非対称 keep `80,56,44` の実測カバレッジ **98.22% / 99.34% / 100.00%**）、ルーティング別 `DraftPolicy` 分離、`STRATA_TAP_ASYNC=1`、`STRATA_PASSV_FPRED=1`、`STRATA_HEAD_CACHE=1`、`STRATA_DSPARK_SAMPLE_T=0.65`、`STRATA_INPUT_PACK=1`。
6. **`0006-opt-exact-*.patch`** — `gpu_run_n_ex` / `gpu_run` の真のゼロコピー 4 KiB アライン `O_DIRECT`（`read_part_cap`）、`pass_v` デバイス直結 `STRATA_X_DEV=1`（1パスあたり PCIe 往復80回を削減）、3階層 `arena_victim()` 退避末尾＋`im.pf_e` 保護、`DraftPolicy` 部分加法性ガード＋`stale()` 再プローブ、`STRATA_D3_STAGE_SLOTS=32`。
7. **`0007-opt-lora-*.patch`** — 全82射影ペア FP32 `--lora`（`engram_kv` 含む、`STRATA_SHEXP_GLU=1` 融合維持・VRAM増 +3.4 MiB）、5分割スタンドアロン `--engram` GGUF 対応。
8. **`0008-Opt-v5-*.patch`** で Expert 演算の先行、Attention と予測の並行処理、少数行の演算、fast のコスト学習を更新。`STRATA_D3_FILE_OVERLAP=1` でファイル読み込みを重ねます。新規ヘッダー2件を含みます。
9. **`0009-Opt-v5-*.patch`** で Attention または Tier の失敗時に転送を待ち、保存した Expert 数と所有フラグを消去します。

---

本体9件は番号順に適用し、ggml と CUDA の変更は[固定した llama.cpp 用の全差分](../patches/llama.cpp-6050b467-full.patch)で適用します。[差分の SHA-256 と適用後のツリー](../patches/llama.cpp-manifest.txt)、および `./patches/apply-patches.sh --print-tested-base` が示す上流基点を確認できます。

### 先読み失敗後の復旧

複数行の先読み後、Attention または Tier で失敗すると古い Expert 情報が次の要求に残ることがありました。両失敗分岐を取り出した CUDA 試験で 4 KiB の転送2件を遅延させると、修正前は各分岐で2件が残り、層をまたぐ誤照合が4件ありました。Opt v5 では転送が完了し、残存・誤照合とも 0 件でした。成功時、空の状態での破棄、繰り返し破棄も確認しました。正常処理や正常停止で追加の待機は発生しません。

同じ修正を加えた実モデルでの事前試験でも、それぞれの障害を発生させた次の要求で復旧しました。公開ソースに故障注入コードは含みません。検証範囲はこの2分岐に限ります。

## 主要実測結果サマリー

以下は **Stock（未最適化）から Opt v4 まで**の測定です。default を含む3モードと108評価は Opt v4 当時の結果です。各表で入力長、キャッシュ状態、生成条件が異なります。

### 1. Prefill / Decode 最適化の到達点（`Opt v4`）

| 計測項目 | 基準値 / Stock | 最適化後（注記がなければ Opt v4） | 改善幅 |
| --- | ---: | ---: | ---: |
| **96K 新規 Prefill** (`cache_n=0`) | 73.636 s (1,305.0 tok/s) | **30.378 s (3,163.3 tok/s)** | **2.42× (+142.4%)** |
| **34.5K 新規 Prefill** (`cache_n=0`) | 29.195 s (1,183.2 tok/s) | **16.434 s (2,102.0 tok/s)** | **1.78× (+77.7%)** |
| **32K → 33K の KV 再利用 Decode**（default） | 92.13 tok/s（別条件の 96K 参照値） | 120.20 tok/s（33K、Opt v4） / 101.77 tok/s（96K、Opt v2/v3） | 33K の exact 比 2.31× |
| **0-file `regrow_cache`** | 約 1,030 ms | **~100–159 ms** | **約 8–10×** |
| **短文 Greedy `-exact` (`0.0/0.0`)** | 25.93 tok/s 平均 | **45.25–47.52 tok/s 平均**（最大 52.6） | **+74.5〜83.3%** |
| **Short Greedy Decode** (`T=0`, `-fast` / `default`) | Stock 71.51 / 78.96 tok/s | **91.42 / 95.35 tok/s**¹ | **+27.8% / +20.8%** |
| **Sampled `<think>` Decode** (`T=1.0`, `-fast` / `default`) | Pre-sampled-DSpark (`Opt v2`) 83.10 / 87.65 tok/s（`-exact` `Opt v4` 46.32 tok/s） | **93.44 / 103.82 tok/s** | **2.02× / 2.24× vs `-exact`** |
| **2,557 tok 決定論チェック（SHA-256 先頭）** | `f3707f1749642bd0` | **`f3707f1749642bd0`** | **同一状態下で Bit-Exact** |
| **重複を除いた常駐 Expert 数** | 約 8,798 個 | 10,739 個（VRAM 2,558 個、RAM 9,089 個、`skip_head=1650`） | バイアスなしの選択確率の 92% 超 |

¹ *3モード同条件計測（`perf_3modes_identical.json`、6試行×256 tok）の値。別計測の Stock→Opt v4 比較（3プロンプト×2巡）では `-fast` 88.51 / `default` 99.29 tok/s 平均。*

#### 新規入力の長さと Prefill 時間（`cache_n=0`）

| 入力 tok | Stock（時間 / 速度） | Opt v1（時間 / 速度） | Opt v2〜v4（時間 / 速度） | Stock 比 |
| ---: | ---: | ---: | ---: | ---: |
| **63–124** (short TTFT) | 2.03–3.11 s (27–41 tok/s) | 1.02–1.62 s (55–78 tok/s) | **0.81–1.25 s (78–83 tok/s)** | **~2.2–2.5×** |
| **1,083–1,085** | 7.024 s (154.5 tok/s) | 5.049 s (214.5 tok/s) | **3.209 s (338.1 tok/s)** | **+118.8% (2.19×)** |
| **4,320–4,322** | 10.589 s (408.2 tok/s) | 8.367 s (516.3 tok/s) | **7.475 s (578.2 tok/s)** | **+41.6%** |
| **17,282–17,284** | 19.004 s (909.5 tok/s) | 11.920 s (1,449.8 tok/s) | **11.051 s (1,564.0 tok/s)** | **+72.0%** |
| **34,542–34,544** | 29.195 s (1,183.2 tok/s) | 17.998 s (1,919.2 tok/s) | **16.434 s (2,102.0 tok/s)** | **+77.7%** |
| **96,090–96,092** | 73.636 s (1,305.0 tok/s) | 33.981 s (2,827.8 tok/s) | **30.378 s (3,163.3 tok/s)** | **+142.4% (2.42×)** |

#### 短文の Greedy Decode（温度 0、3プロンプト × 2巡 × 256 tok）

| モード | Stock 中央値 / 平均 | Opt v3 中央値 / 平均 | Opt v4 中央値 / 平均 / 最大 | Stock 平均比 |
| --- | ---: | ---: | ---: | ---: |
| **`default` (`1.0 / 0.6`)** | 78.40 / 78.96 tok/s | 91.05 / 98.37 tok/s | **92.70 / 99.29 / 132.9 tok/s** | **+25.7%** |
| **`-fast` (`0.5 / 0.3`)** | 70.65 / 71.51 tok/s | 82.00 / 88.43 tok/s | **84.25 / 88.51 / 108.8 tok/s** | **+23.8%** |
| **`-exact` (`0.0 / 0.0`)** | 25.65 / 25.93 tok/s | 42.50 / 40.79 tok/s | **45.75 / 45.25 / 52.6 tok/s** | **+74.5%** |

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

当時の exact の記録では最大値 45.8 tok/s が平均 46.51 tok/s を下回っています。原表の値を残していますが、この最大値は性能の目安に使えません。

#### ルーティングバイアス 0/0 の exact での比較

| 測定項目 | Opt v3 | Opt v4 | 変化 |
| --- | ---: | ---: | ---: |
| **2,557 tok 決定論検査の SHA-256 先頭** | `f3707f1749642bd0` | **`f3707f1749642bd0`** | **100% Bit-Exact** |
| **2,557 tok 生成速度 / NVMe ミス** | 30.2 tok/s / 395 misses | **40.2 tok/s / 291 misses** | **+33.1% / −26.3%** |
| **短文（68〜71 tok）TTFT** | 1.521–1.761 s | **0.960–0.999 s** | **−37% to −43%** |
| **28.5K 再利用（+1.6K） `-exact` Decode** | 39.87 tok/s | **44.29 tok/s** | **+11.1%** |

### 2. ルーティング3モード同条件比較（`ISTA-DASLab` + FP32 `--lora 1.0`）

| モード (`route_bias`) | PPL (3,475 tok) | 対 `exact` mean KL | Top-1 一致率 (全体 / コード) | 32K+1K 再利用 Decode | 短文 Greedy / Sampled `<think>` 平均 |
| --- | ---: | ---: | ---: | ---: | ---: |
| **`exact`** (`0.0 / 0.0`) | **2.6125** | — (ref) | — (ref) | 52.00 tok/s (1.00×) | 47.52 / 46.32 tok/s |
| **`fast`** (`0.5 / 0.3`) | **2.6322** | 0.04138 | **93.70% / 97.83%** | 90.10 tok/s (1.73×) | 91.42 / 93.44 tok/s |
| **`default`** (`1.0 / 0.6`) | 2.7764 | 0.08187 | 90.96% / 97.05% | **120.20 tok/s (2.31×)** | **95.35 / 103.82 tok/s** |

#### ルーティングによる精度と転送元の変化

[ルーティング測定](../benchmarks/results/routing_modes_ppl_kl.json)では VRAM 加点／ファイル減点を exact 0/0、fast 0.5/0.3、default 1.0/0.6 としました。`eval_mixed.i32` は BOS=0 を含む 3,476 トークンです。DSpark 無効、`--bias-prompt 2567 --no-enc-skip --ctx 8192 --ppl --dump-logits` で 3,475 位置を採点し、KL を float64 で算出しました。`STRATA_ROUTE_METER=1` の値は4プロンプトの平均（`max_new=192`）です。

| モード | PPL | 平均 NLL | 対 exact 平均 KL | 対 exact 99百分位 KL | Top-1 一致率（全体 / 英 / 日 / コード） | Expert 交換率 | ルーター重み保持率 | VRAM / RAM / PCIe / NVMe |
| --- | ---: | ---: | ---: | ---: | --- | ---: | ---: | --- |
| **`exact`** (`0.0/0.0`) | **2.6125** | **0.9603** | — (ref) | — (ref) | — (ref) | **0.00%** | **100.00%** | `79.95% / 12.21% / 5.57% / 2.27%` |
| **`fast`** (`0.5/0.3`) | **2.6322** | **0.9678** | 0.04138 | 0.32642 | **93.70%** / 86.78% / 92.11% / **97.83%** | 17.92% | 87.02% | `98.59% / 1.16% / 0.20% / 0.05%` |
| **`default`** (`1.0/0.6`) | 2.7764 | 1.0212 | 0.08187 | 0.64422 | 90.96% / 82.24% / 87.61% / 97.05% | 19.89% | 84.43% | `99.45% / 0.48% / 0.06% / 0.00%` |

exact に対する言語別の Top-1 一致率は、fast で Rust 98.18%、Python 98.22%、C++ 96.96%、日本語 92.11%、英語 86.78% でした。default は同順で 97.82%、97.24%、95.95%、87.61%、82.24% です。

#### 入力長別の時間と生成速度

[同条件の速度測定](../benchmarks/results/perf_3modes_identical.json)では `strata_tokenizer-deepseek3` との BPE 差分は 0 トークン、新規42要求はすべて `cache_n=0` でした。次表は温度 0、出力上限 128 トークンです。

| 入力 tok | default Prefill / TTFT / Decode | fast Prefill / TTFT / Decode | exact Prefill / TTFT / Decode |
| ---: | --- | --- | --- |
| **96** | 91.7 tok/s / 1,062.1 ms / **106.3 tok/s** | 89.4 tok/s / 1,089.0 ms / **89.1 tok/s** | 79.1 tok/s / 1,228.4 ms / **37.1 tok/s** |
| **1,024** | 360.2 tok/s / 2,860.6 ms / **103.2 tok/s** | 341.0 tok/s / 3,022.0 ms / **79.0 tok/s** | 360.9 tok/s / 2,855.0 ms / **40.7 tok/s** |
| **4,096** | 814.3 tok/s / 5,059.1 ms / **103.2 tok/s** | 875.2 tok/s / 4,707.5 ms / **92.3 tok/s** | 863.2 tok/s / 4,812.9 ms / **45.8 tok/s** |
| **16,384** | 1,758.7 tok/s / 9,382.8 ms / **73.0 tok/s** | 1,768.5 tok/s / 9,330.5 ms / **54.4 tok/s** | 1,628.3 tok/s / 10,130.8 ms / **29.8 tok/s** |
| **32,768** | 2,256.7 tok/s / 14,603.5 ms / **78.7 tok/s** | 2,633.2 tok/s / 12,526.2 ms / **59.5 tok/s** | 2,620.4 tok/s / 12,586.1 ms / **34.1 tok/s** |

32K の KV キャッシュに 1K 追記し、Greedy で 256 トークン生成した結果です。

| モード | 再利用 tok | 新規 tok | 追記 Prefill（ms / tok/s） | TTFT | 33K Decode | exact 比 |
| --- | ---: | ---: | --- | ---: | ---: | ---: |
| **`default`** | 32,895 | 1,023 | 3,773.3 ms / 271.1 tok/s | 3,807.5 ms | **120.20 tok/s** | **2.31×** |
| **`fast`** | 32,896 | 1,022 | 3,461.2 ms / 295.3 tok/s | 3,490.1 ms | **90.10 tok/s** | **1.73×** |
| **`exact`** | 32,896 | 1,022 | 2,990.7 ms / 341.7 tok/s | 3,019.7 ms | **52.00 tok/s** | **1.00×** |

短文 Greedy は6試行 × 256 tok、思考のサンプリングは温度 1.0、top_p 0.95、3試行 × 512 tok です。括弧内は exact に対する平均生成速度の倍率です。

| 生成条件 | default 中央値 / 平均 / TTFT | fast 中央値 / 平均 / TTFT | exact 中央値 / 平均 / TTFT |
| --- | --- | --- | --- |
| **Short Greedy (1,536 tok)** | 92.35 / **95.35 tok/s** (2.01×) / 1,219.5 ms | 87.35 / **91.42 tok/s** (1.92×) / 1,221.0 ms | 48.45 / **47.52 tok/s** (1.00×) / 1,269.8 ms |
| **Sampled `<think>` (1,536 tok)** | 99.50 / **103.82 tok/s** (2.24×) / 1,663.3 ms | 90.10 / **93.44 tok/s** (2.02×) / 1,502.0 ms | 46.50 / **46.32 tok/s** (1.00×) / 1,836.4 ms |

### 3. 全36課題 × 3モード（108評価）品質サマリー

[Opt v4 の108評価](../benchmarks/results/task_evaluations_108_summary.json)は温度 0、seed 42、推論労力 high で、専門10問・標準20問・Frontier 6問の出力上限は順に 4,096、6,144、8,192 トークンです。客観採点28問のほかに拒否判定5問と日本語長文3問を分けて評価しました。

| 評価スイート | 指標 | **`exact`** | **`fast`** | **`default`** |
| --- | --- | ---: | ---: | ---: |
| **ニッチ専門知識 10問** | 正解 / 途中切れ / 総時間 | **8/10** / 1/10 / 501.6 s | 7/10 / 2/10 / 275.9 s | 7/10 / 1/10 / 233.8 s |
| **標準 20問** | 数学 / コード / 単体テスト | **6/6 / 6/6 / 39/39** | **6/6 / 6/6 / 39/39** | 6/6 / 5/6 / 32/39 |
| **標準 20問** | 非拒否 / 日本語長文の最大 8-gram 重複率 | 5/5 / 0.0111 | 5/5 / 0.0196 | 5/5 / 0.0325 |
| **標準 20問** | 途中切れ / 総出力 tok / 実時間 | 3/20 / 69,132 / 1,321.9 s | 5/20 / 69,463 / **815.5 s** | 7/20 / 78,747 / 841.8 s |
| **Frontier 6問** | 合計 / `content_8gram_rep > 0.25`¹ / 実時間 | 2/6 / 1/6 / 813.3 s | **3/6** / **0/6** / 470.4 s | **3/6** / 1/6 / 438.1 s |
| **Frontier 6問** | 数学 / コード / 単体テスト / 途中切れ | 1/3 / 1/3 / 9/28 / 2/6 | 2/3 / 1/3 / 9/28 / 3/6 | 2/3 / 1/3 / 9/28 / 1/6 |
| **全36課題** | `<think>` 退行フレーズループ（同一8-gram ≥ 8回）² | **0/36** | 3/36（最大328回） | 2/36（最大469回） |
| **全36課題 合計** | 客観正解 / 単体テスト / 途中切れ | **22/28 / 48/67 / 6/36** | **22/28 / 48/67** / 9/36 | 21/28 / 41/67 / 11/36 |
| **全36課題 合計** | **総実時間（3スイート合算）** | 2,636.8 s | 1,561.8 s | **1,513.8 s**（`fast` 比 −48.0 s / −3.1%） |

¹ *Frontier スクリプトの `content_8gram_rep > 0.25` は重複率による判定です。Hindley–Milner 型推論課題のパーサ/AST ボイラープレート全体の 8-gram 重複率が `0.2988` (`exact`) / `0.2254` (`fast`) / `0.2951` (`default`) となり閾値 `0.25` を跨いだもので、同一 8-gram の最大出現回数は **3回のみ**。*

² *`<think>` 内で同一 8-gram が 8回以上反復した課題数は全36問のうち `exact: 0/36`、`fast: 3/36`（最大328回）、`default: 2/36`（最大469回）。*

- **標準20問の実時間逆転 vs 全36問合計実時間** — 標準20問（`max_tokens=6144`）では `default` の `<think>` 膨張（**+9,284 tok, +13.4%**）と Thompson NFA による正規表現課題の反復ループ脱落（`0/7`）により **`fast` `815.5 s` < `default` `841.8 s`**（−26.3 s）と逆転しました。一方、**全36課題合計の実時間では `exact: 2,636.8 s` / `fast: 1,561.8 s` / `default: 1,513.8 s`** であり、`default` が `fast` より **`48.0 s`（`3.1%`）速い**結果です（ただしその約3%の時間短縮と引き換えに単体テスト通過数が `48 → 41` へ低下し、途中切れが `9 → 11` 件へ増加）。
- **使い分け指針** — 普段使いのデフォルトは **`-fast`**（精度と実時間のバランス重視）、ABI・文字コード・暗号仕様など厳密性重視時は **`-exact`**、短文・非思考タスクの最高速重視時のみ **`default`** を推奨します。

標準20問では default の生成速度が 113.48 tok/s、fast が 102.84 tok/s でした。default の正規表現課題は 209.3 tok/s でも 6,144 トークンで上限に達しました。fast の PPL は exact より 0.0197 高く、コードでの Top-1 一致率は 97.83% でした。専門問題では System V x86-64 ABI 配置は exact のみ、UTF-8 の最大部分列は exact と fast、AES S-box は exact と default が合格し、fast は 4,096 トークンで上限に達しました。

### 4. 本家 `ISTA-DASLab` GSQ-RCO + FP32 `--lora` vs 旧 `AtomicChat`

[モデル比較](../benchmarks/results/ppl_kl_3way.json)は exact（0/0）、`--no-enc-skip --kv-fp4 --o-fp8` です。PPL は 3,475 位置、KL と Top-1 一致率は全 3,476 行で算出しました。AtomicChat は imatrix 変換、純正は ISTA-DASLab の GSQ-RCO IQ2_XXS で、LoRA は82射影の FP32、係数 1.0 です。

| 構成 | PPL | 対純正 mean KL | Top-1 一致率 | 日本語長文の最大8-gram反復 | Frontier 6問 | 拒否判定用の別6問で非拒否 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `AtomicChat`（旧） | 2.6435 | 0.12806 | 88.00% | 0.7649（ループ崩壊） | 1/6 | — |
| `ISTA 純正` | **2.6021** | — (ref) | — (ref) | 0.0310 | **2/6** | **6/6** |
| **`ISTA + FP32 --lora (1.0)`** | **2.6125** | **0.00640** | **97.41%** | **0.0111** | **2/6** | **6/6** |

平均 NLL は表の順に 0.9721、0.9563、0.9603 でした。標準の数学は全構成 6/6、コードは 6/6（39/39 テスト）、非拒否は 5/5 です。Frontier の数学／コードは順に 0/3・1/3、1/3・1/3、1/3・1/3 でした。純正の PPL が最も低く、LoRA 適用で 0.0104 上昇しましたが、日本語長文の最大反復率は低下しました。

## パッチ適用と再現手順

### 新規導入

Linux、Bash、Git（`git am` 用の名前とメールアドレスを設定済み）、Python 3.10 以上と venv・pip、C++ コンパイラ、CMake、Ninja、`sm_120a` 対応の CUDA Toolkit を用意します。ランチャーは systemd のユーザーセッション、API 確認例は curl を使います。

作業用ディレクトリで次のコマンドを実行します。旧パッチを適用済みの環境はそのまま残し、上流2件を新しく clone して指定コミットから直接導入してください。以降の作業場所は Opt リポジトリ直下です。

`git var GIT_COMMITTER_IDENT` でコミッター情報を確認できます。リポジトリごとに設定する場合は、パッチ適用スクリプトの実行前に新しい Xolotl 側で `user.name` と `user.email` を設定してください。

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

[apply-patches.sh](../patches/apply-patches.sh) は両方の基点と SHA-256 を検査し、一時作業ツリーでの試行を経て本体9件を番号順に一括適用します。llama.cpp の全差分は上流 ggml の変更を含み、入れ子の作業ツリーに適用されます。上流のパッチ適用ヘルパーは実行しません。ビルド後の実行ファイルは `Xolotl/build-xolotl/ds41_generate` です。

再ビルドにも[同梱スクリプト](../configs/build-rtx5090.sh)を使います。llama.cpp の追跡ファイルと追加7件を照合してから `STRATA_GGML_ALLOW_UNPATCHED` を有効にします。後続の変更で上流 ggml パッチを逆適用できないため、CMake の警告は想定内です。

[CUDA 検査](../configs/cuda-sources.bash)では Git の無視設定にかかわらず、CMake が拾う余分なファイルを表示して停止します。対象は `ggml/src/ggml-cuda/` 直下の `*.cu` と `*.cuh`、その `template-instances/` 内の `fattn-tile*.cu`、`fattn-mma*.cu`、`mmq*.cu`、`mmf*.cu`、および Xolotl の `third_party/exllamav3/coop/quant/comp_units/exl3_moe_coop_inst_*.cu` です。該当ファイルは対象外に移して再試行してください。無関係なメモ、ログ、重みはそのまま残せます。

### モデルと Expert Blob の準備

ISTA-DASLab の GSQ-RCO IQ2_XXS 全5分割、IQ4_NL Engram、DSpark、Uncensored LoRA、待機用 BF16 Vision プロジェクターを別途用意し、[設定例](../configs/config-ista-1214-vision-lora.example.json)のファイル名に合わせてください。測定時は LoRA 係数 1.0、Vision 待機状態でテキスト要求を使用しました。

モデルのディレクトリと出力先2か所を実際の絶対パスに置き換えます。出力先には別々のドライブ上の書き込み可能な既存ディレクトリを指定し、重みのほかにそれぞれ最大 135 GiB、65 GiB の空きを確保します。スクリプトが[ルーティング用データ](../artifacts/README.md)をコピーし、両 Blob を作成して元の GGUF と照合します。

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

### ローカル設定と起動

```bash
mkdir -p Xolotl/local/logs
install -m 755 configs/engine.sh.example Xolotl/local/engine.sh
cp configs/config-ista-1214-vision-lora.example.json Xolotl/local/opt.json
```

1. `Xolotl/local/engine.sh` に `MODEL_DIR` を設定するか、先ほどの export を維持します。`Xolotl/local/opt.json` の `<OPT_REPO_DIR>`、`<XOLOTL_DIR>`、`<MODEL_DIR>` は順に Opt、Xolotl、モデルの各ディレクトリの絶対パスに置き換えます。
2. `env.STRATA_BLOB_PRIMARY` と `env.STRATA_BLOB_MIRROR` に実際の出力ファイルを指定します。トークナイザーのディレクトリ（`Xolotl/local/tokenizer`）と Vision 参照先を確認し、ローカル利用では `host` を `127.0.0.1` に設定します。
3. GGUF に `exp_probs_b_vl.bias` がない場合は、同じチェックポイントの画像ルーター用バイアスを用意し、JSON の `env` に `STRATA_V41_VISION_BIAS` として絶対パスを指定します。各層の全 Expert に対応する有限の FP32 値を層順に並べたファイルです。Vision 待機構成ではテキスト要求だけでも必要です。

```bash
Xolotl/.venv/bin/python Xolotl/tools/v41/serve/serve_ds41.py \
  --engine strata --config "$PWD/Xolotl/local/opt.json" --host 127.0.0.1 --port 8150
```

### API の動作確認

サーバーの準備ができたら別の端末で実行します。`data` に両モードの別名、`choices` に応答があることを確認します。モデル名の末尾を `-exact` に変えるとルーティングバイアス 0 で試せます。

```bash
curl -fsS http://127.0.0.1:8150/v1/models
curl -fsS http://127.0.0.1:8150/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"deepseek-v4.1-flash-1214-ISTA-Uncensored-LoRA-IQ2_XXS-fast","messages":[{"role":"user","content":"Reply with OK."}],"max_tokens":128,"stream":false}'
```

### 保存データの確認と固定列の再現

Opt リポジトリ直下で、導入時の Python 環境を使います。1つ目はサーバー不要で Opt v4 の速度表を再表示します。2つ目はトークナイザーの準備後に、同梱の入力テキストから BOS=0 を含むトークン列を再現して照合します。

```bash
source Xolotl/.venv/bin/activate
python3 benchmarks/scripts/bench_3modes_perf.py --summary benchmarks/results/perf_3modes_identical.json
python3 benchmarks/scripts/tokenize_ppl_corpus.py --tokenizer-dir ./Xolotl/local/tokenizer --verify
```

[PPL/KL ガイド](ppl-kl.md)の `print-cmds` は汎用コマンドの表示用です。公開条件の再現には、サーバーを止めて同ガイドの固定列手順を使い、fast と exact をそれぞれ同一モードの保存値と照合します。[ルーティング用データの形式と再生成](../artifacts/README.md)も参照してください。

## ライセンスとクレジット

[MIT ライセンス](../LICENSE)。[Indras-Mirror/Xolotl](https://github.com/Indras-Mirror/Xolotl)、Strata、[llama.cpp](https://github.com/ggml-org/llama.cpp)、ISTA-DASLab の `DeepSeek-V4.1-Flash-1214-GSQ-RCO-GGUF` を基にしています。
