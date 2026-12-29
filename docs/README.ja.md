# Xolotl Opt v6 — RTX 5090 での DeepSeek-V4.1 推論

[English](../README.md) · [モード選択と品質](#fast-と-exact-の選び方) · [必要な機材](#必要な機材とメモリ配分) · [パッチ適用と起動](#パッチ適用と再現手順)

**DeepSeek-V4.1-Flash-1214**（763B MoE）のテキスト推論を RTX 5090 32 GB 1枚、Ryzen 7 9700X、DDR5 96 GB、NVMe 2台で動かすためのパッチと設定例です。

## Opt v6 の変更点

GPU 上の Expert を再利用し、読み込みと転送を並行させることで、長い入力や追記の待ち時間を短縮します。GSQ-RCO IQ2_XXS と default・fast・exact のモデル名は従来どおりです。

**標準構成の SSD 使用量は v5 比で約 15.1 GiB 増えます。** 内訳はミラー拡張分が約 13.15 GiB、DSpark キャッシュが約 1.95 GiB です。RAM への追加保持は任意で、既定では無効です。v5 からの更新時は既存の Primary を残し、[ミラーを新しいパスに再生成](#モデルと-expert-blob-の準備)してください。

### 標準設定での Prefill 性能（fast）

初回は再利用なしの **98,304 トークンを 5,276.4 tok/s** で処理し、128 トークンを生成しました。その後、同じ会話に3回追記しました。両版とも LoRA 1.0、Vision 待機、思考なしの Greedy 生成です。

| 新規入力 | 再利用トークン | v5（tok/s） | v6（tok/s） | 速度向上率 |
|---|---:|---:|---:|---:|
| 98,304 | 0 | 3,770.3 | 5,276.4 | +39.9% |
| +1,024 | 98,304 | 327.9 | 359.6 | +9.7% |
| +6,144 | 99,328 | 860.8 | 1,143.3 | +32.8% |
| +35 | 105,472 | 29.6 | 32.0 | +8.2% |

比較元の v5 は上流更新後のローカルビルドで、3回の測定の中央値です。v6 は単一ミラー、DSpark キャッシュ再利用、RAM 追加保持なしで1回測定しました。向上率は丸め前の Prefill 時間から算出しています。後述の 96,092 トークンの試験は入力が異なり、生成は1トークンです。

### 従来の標準ベンチマーク（Opt v4 → v5）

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

### 長い会話の読み込みと追記（Opt v4 → v5）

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
- **default** は接尾辞なしのモデル名です。設定例では VRAM に 1.0 を加点し、ファイルから読む Expert を 0.6 減点します。

### 固定入力での数値精度

DSpark を無効にした固定 CLI 比較では、v6 エンジンと v5 の同一モード間で全 3,476 行の全語彙 FP32 logits がバイト単位で一致しました。採点対象 3,475 位置での PPL は **fast 2.632181、exact 2.612507**。fast と exact の Top-1 一致率は 3,256 / 3,475（93.70%）です。通常の長い会話では DSpark の草稿長や生成結果に揺れがあります。

追加 RAM 保持を有効にし、同じ Expert 集合をミラー2ファイルに分けた fast の別試験では、コード課題5問で 32/32 テストに合格しました。日英の保守課題も5問すべてに合格し、うち1問は再編集を要しました。以下は従来のベンチマークです。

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
| NVMe 2台 | 主系から全 Expert、ミラーから順位の上位・下位を並行読み込み | 主系 Gen4 は上限 135 GiB、ミラー Gen3 は約 78.15 GiB。別途 DSpark キャッシュ約 1.95 GiB とモデル保存領域が必要 |

**RAM への追加保持（任意）**　繰り返し読み込む Expert を RAM に残すには、設定 JSON の `env` に `"STRATA_SEED_HOST_MIB": "3584"` を追加して再起動します。既存の上限内で最大 3.5 GiB を使い、ホストまたは cgroup の空きが不足すると確保を見送ります。Vision 用の余裕を優先する場合は未設定のままにしてください。

**`STRATA_SEED_HOST_MIB=3584` を指定した別測定**では、同じ Expert を2ファイルに分けたミラーを使用しました。fast は 32K / 96K / 192K で順に 4,084.5 / 5,432.7 / 5,730.9 tok/s、96K exact は 5,576.3 tok/s です。96K fast は3回の中央値で、うち1回はメモリ保護により追加保持を見送りました。ほかは各1回です。ミラー構成も異なるため、標準設定との差には RAM 以外の要因も含まれます。

**メモリの余裕は小さめです。** 上記の v6 標準設定での 96K セッションでは、エンジンの cgroup 使用量は最大 86.85 GiB でした。v5 の空き VRAM の最小値は公開時の 96K 試験で 824 MiB、標準試験を含む一連の測定で 708 MiB でした。v5 公開時のエンジンは cgroup 内で最大 87.975 GiB を使用しました（上限 89 GiB、swap 無効）。瞬間的な空きの減少や他の GPU 利用にもご注意ください。

### 3階層での転送とキャッシュ

- `STRATA_ARENA_SKIP_HEAD=1650` で VRAM に常駐する上位 1,650 個だけを RAM への重複配置から外します。退避可能な末尾は RAM に残すため、会話の切り替えでキャッシュを再拡張するときに NVMe の再読み込みを減らせます。
- ファイルからの読み込みには 4 KiB 境界の `O_DIRECT` で読みます。主系に全 15,360 個、単一ミラーに同梱順位表の下位 8,046 個と上位 1,650 個の計 9,696 個を置きます。GPU キャッシュの再配置で上位の Expert が必要になったときにも、2台の帯域を活用できます。実際の VRAM 常駐数は空き容量とモデル構成で変わります。
- DSpark は草稿用の Expert を3層それぞれ 80、56、44 個保持します。[同梱の選択回数](../artifacts/README.md)に対するカバー率は順に 98.22%、99.34%、100% です。fast は処理時間の実測値を使い、一度に検証する草稿の長さを調整します。

### 数値精度と再現性

データ転送とキャッシュは元のバイト列を維持します。Zen 5 の AVX-512 を使う IQ4_NL Engram 逆量子化は、基準の FP32 演算とビット単位で一致します。全語彙の出力を比較する [verify_logits_bit_exact.py](../benchmarks/scripts/verify_logits_bit_exact.py) を同梱しています。

一方、投機的デコードでは草稿分布を q、対象分布を p とし、受理確率 `min(1, p/q)` と棄却時の補正によって、厳密な実数演算では対象分布を保ちます。GPU の FP32 演算では検証する行数によって加算順が変わり、僅差の候補が入れ替わることがあります。再現性を調べる際は、ルーティングだけでなく、キャッシュや DSpark の初期状態もそろえてください。

## 機能別パッチとディレクトリ構成

[patches/](../patches/) の本体12件と llama.cpp の全差分を一括適用します。v5 から更新する場合も、上流の新しい作業ツリーから始めてください。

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
| 0010 | Prefill | 量子化 Expert の演算をまとめ、Dense と Engram の処理を効率化 |
| 0011 | DSpark | 変換済みの草稿モデルの重みをローカルに保存し、メモリの余裕を確認 |
| 0012 | Expert 転送 | GPU 内でデータを再利用し、キャッシュの再配置とファイル読み込みを並列化。任意の RAM 追加保持にも対応 |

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

Linux、Bash、Git（`git am` 用の名前とメールアドレスを設定済み）、Python 3.10 以上と venv・pip、C++ コンパイラ、CMake、Ninja、`sm_120a` 対応の CUDA Toolkit を用意します。ランチャーは systemd のユーザーセッション、Vision の準備と API 確認例は curl を使います。

作業用ディレクトリで次のコマンドを実行します。旧パッチを適用済みの環境はそのまま残し、上流2件を新しく clone して指定コミットから直接導入してください。以降の作業場所は Opt リポジトリ直下です。

`git var GIT_COMMITTER_IDENT` でコミッター情報を確認できます。リポジトリごとに設定する場合は、パッチ適用スクリプトの実行前に新しい Xolotl 側で `user.name` と `user.email` を設定してください。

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

[適用スクリプト](../patches/apply-patches.sh)は両方の上流リビジョンとパッチの SHA-256 を検査してから順に適用します。上流 ggml の変更も含むため、上流のパッチ適用ヘルパーは実行しません。ビルド後の実行ファイルは `Xolotl/build-xolotl/ds41_generate` です。

再ビルドにも[同梱スクリプト](../configs/build-rtx5090.sh)を使います。ソースの検査に合格した後に出る上流パッチ関連の CMake 警告は想定内です。[CUDA 検査](../configs/cuda-sources.bash)で余分なファイルが報告されたら、表示されたファイルをビルド対象のディレクトリ外に移して再実行してください。

### モデルと Expert Blob の準備

ISTA-DASLab の GSQ-RCO IQ2_XXS 全5分割、IQ4_NL Engram、DSpark、Uncensored LoRA、待機用 BF16 Vision プロジェクターを別途用意し、[設定例](../configs/config-ista-1214-vision-lora.example.json)のファイル名に合わせてください。測定時は LoRA 係数 1.0、Vision 待機状態でテキスト要求を使用しました。

モデルのディレクトリと出力先2か所を実際の絶対パスに置き換えます。出力先には別々のドライブ上の書き込み可能な既存ディレクトリを指定し、主系に 135 GiB、ミラー側に 79 GiB の空きを確保します。別途、上記モデル一式に約 242 GiB、`Xolotl/local/dspark-cache` に約 1.95 GiB、ビルドやその他のキャッシュにも空きが必要です。DSpark の初回利用時に専用キャッシュを自動生成し、次回以降は一致する変換済み重みを再利用します。モデルの重みを含むため、キャッシュはローカルで管理してください。

**v5 のミラーは再生成が必要です。** 同じモデルと順位表の既存 Primary を指定し、ミラーには未使用のパスを指定してください。Primary は既存なら検査し、なければ生成します。[同梱順位表](../artifacts/README.md)から約 78.15 GiB のミラー1本を直接生成し、両方の索引を確認して元の GGUF と照合します。容量上限を増やすだけでは収録対象が変わります。旧ミラーは削除しないため、併存中は新旧両方の容量が必要です。

```bash
export MODEL_DIR=/path/to/model
MODEL="$MODEL_DIR/DeepSeek-V4.1-Flash-1214-GSQ-RCO-IQ2_XXS-00001-of-00005.gguf"
Xolotl/.venv/bin/python Xolotl/tools/strata_tokenizer.py --gguf "$MODEL" --out Xolotl/local
./configs/prepare-artifacts-and-blobs.sh \
  --xolotl-dir "$PWD/Xolotl" --model "$MODEL" \
  --primary-out /primary/nvme/xolotl-opt-ista-1214.experts.primary \
  --mirror-out /mirror/nvme/xolotl-opt-ista-1214.experts.mirror
```

### ローカル設定と起動

どちらの設定例でも、テキスト利用時に Vision エンコーダーを待機させます。検証に使った CUDA 版 PyTorch と DeepSeek の参照実装2ファイルを用意します。1214 の重みに対して、エンコーダーのコードは下記の 1017 版を使用します。両ファイルのハッシュが一致してから起動してください。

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
