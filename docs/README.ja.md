# Xolotl Opt v5 — RTX 5090 での DeepSeek-V4.1 推論

[English](../README.md) · [モード選択と品質](#fast-と-exact-の選び方) · [必要な機材](#必要な機材とメモリ配分) · [パッチ適用と起動](#パッチ適用と再現手順)

**DeepSeek-V4.1-Flash-1214**（763B MoE）のテキスト推論を RTX 5090 32 GB 1枚、Ryzen 7 9700X、DDR5 96 GB、NVMe 2台で動かすためのパッチと設定例です。

## Opt v4 から更新すると何が速くなるか

### 標準ベンチマーク

公開版 Opt v5 の fast では、思考ありの生成速度が **93.44 → 106.78 tok/s（+14.3%）**、新規 32K の入力処理速度が **2,633.2 → 3,307.1 tok/s（+25.6%）** に向上しました。

各列は **Opt v4 → 公開版 Opt v5**（速度は tok/s、TTFT は秒）。[v4 の保存値](../benchmarks/results/perf_3modes_identical.json)と、RTX 5090 1枚（上限 450 W）で[同じ標準試験](../benchmarks/scripts/bench_3modes_perf.py)を実行した v5 の結果を各1系列で比較しました。

| 測定項目 | fast | exact | default（接尾辞なし） |
|---|---:|---:|---:|
| 思考あり Decode | 93.44 → 106.78 | 46.32 → 53.13 | 103.82 → 126.07 |
| 新規 32K Prefill | 2,633.2 → 3,307.1 | 2,620.4 → 3,234.4 | 2,256.7 → 2,736.3 |
| 新規 32K TTFT（秒） | 12.53 → 9.99 | 12.59 → 10.21 | 14.60 → 12.06 |
| 短文 Greedy Decode | 91.42 → 105.69 | 47.52 → 51.14 | 95.35 → 109.96 |
| 32K に約 1K 追記後の Decode | 90.10 → 102.40 | 52.00 → 54.20 | 120.20 → 119.30 |

- **思考あり**（3問 × 512 トークン、high、温度 1.0、`top_p` 0.95）と **短文 Greedy**（6試行 × 256 トークン、思考なし、温度 0）の生成速度は、各試験の総出力数÷総生成時間です。fast の短文 Greedy では TTFT 中央値が約 10 ms 延びました。
- **新規 32K** は再利用なしの 32,768 入力・128 出力。TTFT は送信から最初の空でない本文が届くまでの時間です。追記後は Greedy で 256 トークンを生成。default のみ再利用が1トークン増え、生成速度がわずかに下がりました。

別試験の新規 96,092 トークン（1トークン出力）では、公開版 v5 の fast で Prefill が **4,016.9 tok/s** に達しました。

### 長い会話の読み込みと追記

96K の会話では fast、exact ともに最初の応答が **約8秒** 早まりました。履歴を再利用した後続3要求の合計時間は **fast で 3.75 秒、exact で 3.22 秒** 短くなりました。

長い会話の比較には、**先読み失敗時の復旧処理を加える直前の Opt v5** を使いました。

| 96K の会話 | fast（v4 → v5） | exact（v4 → v5） |
|---|---:|---:|
| 初回 Prefill（98,304 入力・128 出力、tok/s） | 2,904 → 3,791 | 2,901 → 3,764 |
| 初回 TTFT | 34.01秒 → 26.09秒 | 34.05秒 → 26.27秒 |
| 1K 追記後の Decode（1,024 出力、tok/s） | 132.9 → 162.6 | 59.6 → 64.1 |
| 後続3要求の合計 API 時間 | 23.41秒 → 19.66秒（16.02%短縮） | 34.42秒 → 31.21秒（9.34%短縮） |

思考なし、温度 0、seed 42、DSpark のコスト学習ありで、入出力数と再利用量をそろえました。実行順を入れ替えた2組の平均で、生成速度は **先頭トークンを除いて** 計算しています。短縮率は丸め前の平均に基づきます。

初回後は 1,024 → 6,144 → 35 トークンを追記し、順に 1,024、128、7 トークンを生成しました。API 時間は送信からストリーム完了までで、起動や要求間の待機を除きます。

6K 追記時の API 時間は fast で 10.768 → 8.756 秒、exact で 12.321 → 10.626 秒でした。exact は主に応答開始が早まりましたが、最後の短い確認では TTFT が平均 19.1 ms 延びました。

**32K と 192K** では初回と 1,024 トークン追記後の API 時間を比べました。初回／追記後の出力数は 32K で 1／512、192K で 128／1,024 トークンです。

| 履歴 | モード | 初回（v4 → v5） | 1K 追記（v4 → v5） | 追記の短縮率 |
|---|---|---:|---:|---:|
| 32K | fast | 16.97秒 → 14.22秒 | 8.31秒 → 7.18秒 | 13.59% |
| 32K | exact | 16.68秒 → 14.22秒 | 13.43秒 → 12.44秒 | 7.39% |
| 192K | fast | 65.91秒 → 49.87秒 | 12.05秒 → 10.25秒 | 14.94% |
| 192K | exact | 68.81秒 → 52.07秒 | 21.78秒 → 19.70秒 | 9.51% |

## fast と exact の選び方

- **`-fast`** は調査やコード編集を繰り返すときの第一候補です。VRAM 上の Expert に 0.5 を加点し、ファイルから読む Expert を 0.3 減点して転送待ちを減らします。
- **`-exact`** は常駐先による選択の偏りを避けたいときに使います。両バイアスは 0 です。KV の FP4、Attention 出力の FP8、Dense 重みの q6_K は両モード共通です。

### 固定入力での数値精度

[公開コーパス](../benchmarks/scripts/ppl_corpus/eval_mixed.i32)の 3,475 位置で、fast の PPL は両版とも **同じ版の exact 比で +0.75%** でした。Opt v4 と公開版 Opt v5 を同じモード同士で比べると、全 3,476 行で全語彙の FP32 logits が一致しました。

| モード | PPL（v4 → v5） | 平均 KL | Top-1 一致率 |
|---|---:|---:|---:|
| fast | 2.632181 → 2.632181 | 0 | 100% |
| exact | 2.612507 → 2.612507 | 0 | 100% |

PPL は低いほど実際の続きに高い確率を割り当てたことを示し、Top-1 一致率は両版で第1候補が同じだった割合です。自由生成で同じ回答になる保証はありません。[PPL/KL の再現手順と照合値](ppl-kl.md)に測定条件をまとめています。

### 長い履歴での数値精度

v4 と公開直前の v5 で、112,675 トークンの履歴に別の 6,143 トークンを追記しました。英語、日本語、Rust、Python、C++ から各64位置を比較しています。

| モード | 履歴付き PPL（v4 → v5） | 平均 KL | Top-1 一致数 |
|---|---:|---:|---:|
| fast | 4.2474 → 4.2766（+0.69%） | 0.003861 | 312/320 |
| exact | 4.2346 → 4.2072（−0.65%） | 0.004005 | 312/320 |

fast の PPL は5分野すべてで上昇し、exact も英語では上昇しました。生成文やキャッシュ容量も異なり、原因は一つに絞れません。

### コード生成と保守

[標準コード試験](../benchmarks/scripts/eval_quality_ab.py)では v4 と公開版 v5 の fast がともに **6問中6問、単体テスト 39/39** に合格しました。思考ありの速度試験とは別の6問です。

下表は **別の試行** で得た v4 の保存回答と公開直前の v5 の回答を比較しています（各版・各モードで13問を各1回）。

| 課題 | fast | exact |
|---|---:|---:|
| 32K・96K・192K の保守完遂 | 3/3 → 3/3 | 3/3 → 3/3 |
| コード課題合格 | 5/6 → 6/6 | 6/6 → 5/6 |
| コードの単体テスト合格 | 32/39 → 39/39 | 39/39 → 36/39 |
| 範囲処理関数の検査合格 | 532/532 → 532/532 | 532/532 → 532/532 |
| 日本語長文の安定性基準を満たした回答 | 0/3 → 0/3 | 0/3 → 0/3 |

- **fast** は正規表現エンジンの実装に新たに合格しました。96K の保守では計算ミスがテストで見つかり、再編集が必要でした。
- **exact** は容量・有効期限付き LRU キャッシュで値の展開を誤り、7テスト中4件の合格にとどまりました。有界キューの修正は6テストすべてに合格したものの、思考中に反復がありました。

日本語長文には出力上限で途切れた回答もあります。この試行数から誤答や反復の頻度は推定できません。重要なコードはどちらのモードでもテストで確認してください。

## 必要な機材とメモリ配分

確認環境は Ubuntu 26.04.1、CUDA 13.5、GCC 15.2、Blackwell `sm_120a` です。モデルは ISTA-DASLab GSQ-RCO IQ2_XXS、IQ4_NL Engram、Uncensored LoRA（係数 1.0）、q2_K DSpark を使用し、BF16 Vision を待機させてテキスト推論を測定しました。画像品質や他の GPU は評価対象外です。

| 配置先 | 主な用途 | 設定と容量 |
|---|---|---|
| RTX 5090 の VRAM | 高頻度の Expert、Dense 重み、KV キャッシュ、CUDA グラフ | 32 GB。Vision は待機中に GPU メモリを解放 |
| DDR5 の固定メモリ | VRAM から退避可能な Expert と次に使用頻度の高い Expert | 物理 96 GB のうち、Vision 待機構成は `--arena-gib 72.5` |
| NVMe 2台 | 主系から全 Expert、ミラーから低頻度 Expert を並行読み込み | 主系 Gen4 は最大 135 GiB、ミラー Gen3 は最大 65 GiB。モデル保存領域は別途必要 |

**メモリの余裕は小さめです。** 空き VRAM の最小値は公開時の 96K 試験で 824 MiB、標準試験を含む一連の測定で 708 MiB でした。公開時のエンジンは cgroup 内で最大 87.975 GiB を使用しました（上限 89 GiB、swap 無効）。瞬間的な空きの減少や他の GPU 利用にもご注意ください。

### 3階層での転送とキャッシュ

- `STRATA_ARENA_SKIP_HEAD=1650` で VRAM に常駐する上位 1,650 個だけを RAM への重複配置から外します。退避可能な末尾は RAM に残すため、会話の切り替えでキャッシュを再拡張するときに NVMe の再読み込みを減らせます。
- 低頻度の Expert は 4 KiB 境界の `O_DIRECT` で読みます。主系に全 15,360 個、ミラーに低頻度の 8,046 個を置き、帯域に応じて転送を分けます。実際の VRAM 常駐数は空き容量とモデル構成で変わります。
- DSpark は草稿用の Expert を3層それぞれ 80、56、44 個保持します。[同梱の選択回数](../artifacts/README.md)に対するカバー率は順に 98.22%、99.34%、100% です。fast は処理時間の実測値を使い、一度に検証する草稿の長さを調整します。

### 数値精度と再現性

データ転送とキャッシュは元のバイト列を維持します。Zen 5 の AVX-512 を使う IQ4_NL Engram 逆量子化は、基準の FP32 演算とビット単位で一致します。全語彙の出力を比較する [verify_logits_bit_exact.py](../benchmarks/scripts/verify_logits_bit_exact.py) を同梱しています。

一方、投機的デコードでは草稿分布を q、対象分布を p とし、受理確率 `min(1, p/q)` と棄却時の補正によって、厳密な実数演算では対象分布を保ちます。GPU の FP32 演算では検証する行数によって加算順が変わり、僅差の候補が入れ替わることがあります。再現性を調べる際は、ルーティングだけでなく、キャッシュや DSpark の初期状態もそろえてください。

## 機能別パッチとディレクトリ構成

[patches/](../patches/) の本体9件と llama.cpp の全差分を一括適用します。v4 を使っていた場合も、上流の新しい作業ツリーから始めてください。

| 本体 | 処理 | 主な変更 |
|---|---|---|
| 0001 | モデル互換性 | GSQ-RCO、IQ1_M、外部 Vision バイアス、ホスト向けコンパイル設定 |
| 0002 | Engram | AVX-512 と F16C による IQ4_NL 逆量子化、`STRATA_ENGRAM_THREADS` |
| 0003 | Expert 配置 | 常駐部分の重複排除と退避可能な末尾の保護 |
| 0004 | Prefill | 非同期の一括転送、転送範囲の再利用、Engram の先行処理 |
| 0005 | Decode | 非同期 DSpark、モード別の草稿長制御、logits の再利用 |
| 0006 | I/O と検証 | NVMe 直接読み込み、`pass_v` の GPU 直接転送、検証中の Expert 保護 |
| 0007 | LoRA | `engram_kv` を含む全82射影への FP32 LoRA、独立した Engram の読み込み |
| 0008 | 長文と複数トークン処理 | Expert 転送と演算、Attention と予測の並行処理、少数行向け CUDA 処理、fast のコスト学習 |
| 0009 | エラー復旧 | Attention または Tier の失敗時に先読み転送を待ち、古い Expert 情報が次の要求に残るのを防止 |

[configs/](../configs/) にビルド・Blob 作成・起動スクリプトと設定例、[artifacts/](../artifacts/) に重みを含まないルーティング用データ、[benchmarks/](../benchmarks/) に測定ツール、公開コーパス、保存結果があります。

## 構成選びに役立つ過去のベンチマーク

以下は Opt v4 までの結果です。

- **初回と追記** — 新規 96K Prefill は未最適化で 73.636 秒、Opt v2 の AtomicChat で 30.378 秒（96,092 入力、3,163.3 tok/s）でした。96.1K を再利用して約 1.1K 追記し 256 トークン生成した別試験では、未最適化の 11.472 秒に対し Opt v2/v3 は 6.489 秒でした。
- **ルーティング** — [v4 の速度](../benchmarks/results/perf_3modes_identical.json)は 32K に 1K 追記後の Greedy 生成、[Top-1](../benchmarks/results/routing_modes_ppl_kl.json) はコード部分での exact との一致率です。

| Opt v4 | Decode（tok/s） | コード Top-1 一致率 | 全36課題の合計時間 | 単体テスト合格 | 出力上限到達 |
|---|---:|---:|---:|---:|---:|
| exact | 52.00 | 基準 | 2,636.8 秒 | 48/67 | 6/36 |
| fast | 90.10 | 97.83% | 1,561.8 秒 | 48/67 | 9/36 |
| default | 120.20 | 97.05% | 1,513.8 秒 | 41/67 | 11/36 |

[36課題 × 3モードの108評価](../benchmarks/results/task_evaluations_108_summary.json)では、バイアスが最も強い default（1.0/0.6）が全体で最速でした。ただし標準20問に限ると出力が長くなり、fast の方が 26.3 秒早く完了しました。生成速度と課題完了までの時間は分けて見る必要があります。

**モデルと LoRA** — [Opt v4 の exact での比較](../benchmarks/results/ppl_kl_3way.json)では、PPL は AtomicChat の imatrix 変換で 2.6435、ISTA 単体で 2.6021、ISTA と FP32 LoRA の併用で 2.6125 でした。ISTA 単体に対する LoRA 適用後の Top-1 一致率は 97.41% で、標準コード課題の単体テストは両方とも 39/39 合格でした。アダプターを使わない場合は [LoRA なしの設定例](../configs/config-ista-1214-vision.example.json)を参照してください。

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
