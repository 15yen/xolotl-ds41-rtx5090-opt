# Xolotl Opt v7 — RTX 5090 での DeepSeek-V4.1 推論

[English](../README.md) · [モード選択と品質](#fast-と-exact-の選び方) · [必要な機材](#必要な機材とメモリ配分) · [パッチ適用と起動](#パッチ適用と再現手順)

**DeepSeek-V4.1-Flash-1214**（763B MoE）のテキスト推論を RTX 5090 32 GB 1枚、Ryzen 7 9700X、DDR5 96 GB、NVMe 2台で動かすためのパッチと設定例です。

## Opt v7 の変更点

[3モードの標準ベンチマーク](../benchmarks/scripts/bench_3modes_perf.py) 45件の完了時間は、Opt v6 の **275.55 秒から 244.53 秒へ 11.26% 短縮**しました。GPU 上で Expert の演算をまとめ、キャッシュの再配置時に重みを再利用します。思考から回答へ移る際に処理し直すトークンも減らしました。モデル名、量子化、ルーティング設定は従来どおりです。

**必要な SSD・RAM 容量は v6 と同じです。** 標準構成は約 78.15 GiB のミラー1本と、別途約 1.95 GiB の DSpark キャッシュを使います。v5 と比べると合計で約 15.1 GiB 増えます。RAM への追加保持は任意で、既定では無効です。v5 のミラーを使っている場合は、同じモデルと順位表の Primary を残し、[ミラーを新しいパスに再生成](#モデルと-expert-blob-の準備)してください。

### 標準設定での Prefill 性能（fast）

新規 **98,304 トークンを 5,710.3 tok/s** で処理し、128 トークンを生成した後、同じ会話に3回追記しました。両版とも GSQ-RCO IQ2_XXS、Uncensored LoRA 係数 1.0、Vision 待機、思考なしの Greedy 生成です。

| 新規入力 | 再利用トークン | v6（tok/s） | v7（tok/s） | 速度向上率 |
|---|---:|---:|---:|---:|
| 98,304 トークン | 0 | 5,306.9 | 5,710.3 | +7.6% |
| +1,024 トークン | 98,304 | 367.2 | 370.4 | +0.9% |
| +6,144 トークン | 99,328 | 1,163.7 | 1,503.1 | +29.2% |
| +35 トークン | 105,472 | 32.3 | 37.7 | +16.6% |

標準ミラー1本、DSpark キャッシュ再利用、RAM 追加保持なしで各版3回測定した中央値です。Prefill 速度は新規入力分だけを対象にしています。最後の35トークンは長い会話の末尾で答えを確認するための短い質問で、固定の待ち時間が大きく影響します。

### 標準ベンチマーク

各列は RTX 5090 1枚（上限 450 W）での **Opt v6 → v7** です。速度は tok/s、TTFT は送信から本文または思考の最初の断片が届くまでの秒数です。各モード15件を測定し、準備用の各1件は除きました。

| 測定項目 | fast | exact | default |
|---|---:|---:|---:|
| 思考ありの生成 | 109.26 → 115.22 | 52.03 → 54.70 | 124.88 → 135.53 |
| 短文の Greedy 生成 | 102.68 → 111.00 | 52.64 → 54.64 | 112.11 → 122.92 |
| 新規 4K の TTFT（秒） | 3.969 → 3.157 | 3.969 → 3.293 | 4.070 → 3.350 |
| 新規 32K の Prefill | 4,310.0 → 4,767.5 | 4,247.0 → 4,753.7 | 3,973.2 → 4,426.0 |
| 新規 32K の TTFT（秒） | 7.684 → 6.946 | 7.801 → 6.961 | 8.330 → 7.473 |
| 32K に約 1K 追記後の生成 | 104.14 → 114.15 | 50.68 → 50.73 | 134.07 → 147.82 |
| 32K 追記の完了時間（秒） | 5.534 → 5.370 | 7.593 → 7.638 | 5.183 → 5.029 |
| 15件の合計時間（秒） | 79.73 → 69.61 | 120.38 → 110.78 | 74.55 → 64.67 |

- **思考ありの生成**は3件 × 512 トークン（high、温度 1.0、`top_p` 0.95）、**短文の Greedy 生成**は6件 × 256 トークン（思考なし、温度 0）です。各組の総生成数を生成時間の合計で割り、3回の中央値を取りました。
- **新規入力**は 96～32,768 トークンの5段階で、履歴を再利用せず各128トークン生成します。4,096 トークン入力の TTFT は全モードで **17.0～20.5% 短縮**しました。
- **32K 会話への追記**は直前の生成文を含む会話に約 1K を加え、256 トークンを生成します。default の完了時間は3回中2回短縮、exact は3回とも 12～67 ミリ秒延びました。fast は完了までの時間が短くなった一方、TTFT の中央値は 3.061 → 3.127 秒に延びました。

1周の生成数は両版とも計 11,904 トークンです。3モード合計で思考なし36件は 194.61 → 176.60 秒、思考あり9件は 81.20 → 68.01 秒でした。起動は別計測です。変換済みキャッシュがある状態で、起動から読み込み完了の確認までの中央値は 25.01 → 20.01 秒でした（各版24起動、約1秒間隔で確認）。

### 長い会話の読み込みと追記

ここでは両版に同じ追加入力を送ります。32K と 192K は初回の後に 1,024 トークン追記します。初回と追記後の生成数は 32K で1、512 トークン、192K で128、1,024 トークンです。上記 96K 会話の追記3回は順に 1,024、128、7 トークンを生成しました。

| 会話 | モード | API 完了時間 v6 | API 完了時間 v7 | 短縮率 |
|---|---|---:|---:|---:|
| 32K | fast | 15.254 秒 | 14.459 秒 | 5.21% |
| 32K | exact | 20.891 秒 | 19.309 秒 | 7.57% |
| 96K | fast | 37.692 秒 | 34.757 秒 | 7.79% |
| 96K | exact | 50.966 秒 | 48.168 秒 | 5.49% |
| 192K | fast | 45.719 秒 | 43.533 秒 | 4.78% |
| 192K | exact | 56.815 秒 | 54.267 秒 | 4.48% |
| 522,240 → 524,224 | fast | 132.066 秒 | 95.373 秒 | 27.78% |

表は会話ごとに各要求の完了時間を合計した後の中央値です。96K 会話に 6,144 トークン追記したときの TTFT は **fast で 5.364 → 4.146 秒、exact で 5.362 → 4.411 秒**に短縮しました。192K の exact は追記だけを見ると完了まで両版とも約 18.578 秒で、主に初回の読み込みが速くなりました。

上限 524,288 トークンに近い試験では、fast で 522,240 トークンを入力し、その全体を再利用して 1,984 トークン追記しました。初回の TTFT は **126.39 → 90.93 秒**でした。96K 末尾と上限付近の短い回答は、両版とも各12件すべてで指定の答えと一致しました。

各シナリオは両版3回ずつ測定しました。試験ごとに先行する版を入れ替え、同じシナリオ内では一方が先行2回、他方が先行1回です。全189対で生成数が一致し、175対で完了時間が短縮、14対で延長しました。同じ版を再実行しても出力内容が変わるため、正答は別に評価しています。

## fast と exact の選び方

- **`-fast`** は調査やコード編集を繰り返すときの第一候補です。VRAM 上の Expert に 0.5 を加点し、ファイルから読む Expert を 0.3 減点して転送待ちを減らします。
- **`-exact`** は常駐先による選択の偏りを避けたいときに使います。両バイアスは 0 です。KV の FP4、Attention 出力の FP8、Dense 重みの q6_K は両モード共通です。
- **default** は接尾辞なしのモデル名です。設定例では VRAM に 1.0 を加点し、ファイルから読む Expert を 0.6 減点します。

### 固定入力での数値精度

DSpark を無効にし、Opt v6 と v7 を同じモード同士で比較しました。3モードすべてで **全 3,476 行の全語彙 FP32 logits がバイト単位で一致**しました。[公開コーパス](../benchmarks/scripts/ppl_corpus/eval_mixed.i32)のうち、次トークンがある 3,475 位置を採点しています。CLI の設定と照合値は [PPL/KL ガイド](ppl-kl.md)にあります。

| モード | PPL（v6 → v7） | 平均 KL（v6 ‖ v7） | Top-1 一致率 | 各版の正解数 |
|---|---:|---:|---:|---:|
| fast | 2.632181 → 2.632181 | 0 | 100% | 2,626 / 3,475 |
| exact | 2.612507 → 2.612507 | 0 | 100% | 2,627 / 3,475 |
| default | 2.776391 → 2.776391 | 0 | 100% | 2,591 / 3,475 |

PPL が低いほど、実際の続きに平均して高い確率を割り当てています。Top-1 一致率は最も高い確率を付けたトークンが両版で同じ割合で、両方が間違う場合もあります。同じ版の fast と exact を比べると、Top-1 一致数は 3,256 / 3,475（93.70%）、fast の PPL は exact 比で +0.75% でした。

通常サーバーの fast でも短文、96K 会話、上限付近の計22か所で、最初の予測が全語彙で一致しました。内容の異なる 4,096 トークンの入力2件を含む追加8件も一致しました。

### 長い履歴での数値精度

DSpark を有効にして6回のやり取りを行い、112,675 トークンを再利用して固定の 6,143 トークンを追記しました。英語、日本語、Rust、Python、C++ の各64位置を2回ずつ採点し、同じ条件で保存した v6 の結果と比較しています。

| モード・回 | PPL（v6 → v7） | 平均 KL（v6 ‖ v7） | Top-1 一致数 | 正解数（v6 → v7） |
|---|---:|---:|---:|---:|
| fast 1回目 | 4.21216 → 4.23683 | 0.003932 | 311 / 320 | 222 → 221 |
| fast 2回目 | 4.25769 → 4.24437 | 0.004105 | 312 / 320 | 220 → 221 |
| exact 1回目 | 4.24920 → 4.22312 | 0.003509 | 311 / 320 | 219 → 222 |
| exact 2回目 | 4.26474 → 4.24902 | 0.004033 | 315 / 320 | 221 → 219 |

fast の PPL は1回目に 0.59% 上昇し、2回目に 0.31% 低下しました。同じ版を繰り返した場合も Top-1 一致数は 309～313 / 320 です。履歴を経た後は同じ版の反復も含め、全語彙の値が完全に一致した位置はありませんでした。少数の試行から品質の優劣は判断できません。

### コード生成と保守

fast の[標準コード試験](../benchmarks/scripts/eval_quality_ab.py)は両版とも **6問中6問、単体テスト 39/39** に合格しました。思考ありの速度試験とは別の課題です。日英の保守5問では、初回 32,768～196,608 トークンの資料から変更票を探し、対象ファイルを読んで修正し、テスト後に提出します。

| 課題 | Opt v6 | Opt v7 |
|---|---:|---:|
| 保守課題の合格数 | 5/5 | 5/5 |
| 再試行を含む保守の合計時間 | 140.77 秒 | 127.77 秒 |
| コード5問（32テスト） | 177.92 秒 | 141.97 秒 |
| 正規表現エンジン（別起動、7テスト） | 49.95 秒 | 44.21 秒 |
| 96K 会話中の仕様変更への対応 | 11/12 | 12/12 |

96K の再試行間隔の課題では両版とも再編集が1回必要でした。コード5問の生成量は思考を含め 21,294 → 18,044 トークンで、区間スケジューリングと LRU キャッシュの2問は v7 の方が時間を要しました。各版各1回で、v6 は保存済みの回答を採点しました。最終行は3問を fast と exact で各2回確認した結果です。v6 の exact の2回目で料金計算関数が不正解でした。

fast での機能確認では、会話・JSON・ツール・思考の8件、画像とその後の会話4件、192K 入力の処理中に切断してからの再送1件に両版とも合格しました。`structured_outputs.choice` は両版とも GBNF 未対応のため HTTP 400 を返します。

## 必要な機材とメモリ配分

確認環境は Ubuntu 26.04.1、CUDA 13.5、GCC 15.2、Blackwell `sm_120a` です。モデルは ISTA-DASLab GSQ-RCO IQ2_XXS、IQ4_NL Engram、Uncensored LoRA（係数 1.0）、q2_K DSpark を使用し、BF16 Vision を待機させてテキスト推論を測定しました。画像品質や他の GPU は評価対象外です。

| 配置先 | 主な用途 | 設定と容量 |
|---|---|---|
| RTX 5090 の VRAM | 高頻度の Expert、Dense 重み、KV キャッシュ、CUDA グラフ | 32 GB。Vision は待機中に GPU メモリを解放 |
| DDR5 の固定メモリ | VRAM から退避可能な Expert と次に使用頻度の高い Expert | 物理 96 GB のうち、Vision 待機構成は `--arena-gib 72.5` |
| NVMe 2台 | 主系から全 Expert、ミラーから順位の上位・下位を並行読み込み | 主系 Gen4 は上限 135 GiB、ミラー Gen3 は約 78.15 GiB。別途 DSpark キャッシュ約 1.95 GiB とモデル保存領域が必要 |

**RAM への追加保持（任意）**　繰り返し読み込む Expert を RAM に残すには、設定 JSON の `env` に `"STRATA_SEED_HOST_MIB": "3584"` を追加して再起動します。既存の上限内で最大 3.5 GiB を使い、ホストまたは cgroup の空きが不足すると確保を見送ります。Vision 用の余裕を優先する場合は未設定のままにしてください。

**標準構成での Prefill 速度**　Opt v7 でミラー1本、RAM 追加保持なし、初回の生成長を 128 トークンとして測定しました。fast は標準試験の 32K で 4,767.5 tok/s、長文脈試験の 96K / 192K で 5,710.3 / 6,165.5 tok/s、exact は 96K で 5,713.1 tok/s でした。いずれも3回の中央値です。ミラーを2ファイルに分けた旧構成での測定は除外しており、RAM 追加保持による効果はこの比較からは分かりません。

**メモリの余裕は小さめです。** 標準・長文試験でエンジンの cgroup 使用量は最大 86.08 → 85.93 GiB、空き VRAM の最小値は 702 → 638 MiB（v6 → v7）でした。別のコード5問では空きが v6 で 294 MiB、v7 で 302 MiB まで下がりました。上限 89 GiB、swap 無効で、メモリ不足による終了はありません。配置時の余裕 1.0 GiB と再拡張時の 0.85 GiB は常時確保される空き容量ではありません。短時間の変動や他の GPU 利用にもご注意ください。

### 3階層での転送とキャッシュ

- `STRATA_ARENA_SKIP_HEAD=1650` で VRAM に常駐する上位 1,650 個だけを RAM への重複配置から外します。退避可能な末尾は RAM に残すため、会話の切り替えでキャッシュを再拡張するときに NVMe の再読み込みを減らせます。
- ファイルは 4 KiB 境界の `O_DIRECT` で読みます。主系に全 15,360 個、単一ミラーに同梱順位表の下位 8,046 個と上位 1,650 個の計 9,696 個を置きます。GPU キャッシュの再配置で上位の Expert が必要になったときにも、2台の帯域を活用できます。実際の VRAM 常駐数は空き容量とモデル構成で変わります。
- DSpark は草稿用の Expert を3層それぞれ 80、56、44 個保持します。[同梱の選択回数](../artifacts/README.md)に対するカバー率は順に 98.22%、99.34%、100% です。fast は処理時間の実測値を使い、一度に検証する草稿の長さを調整します。

### 数値精度と再現性

データ転送とキャッシュは元のバイト列を維持します。Zen 5 の AVX-512 を使う IQ4_NL Engram 逆量子化は、基準の FP32 演算とビット単位で一致します。全語彙の出力を比較する [verify_logits_bit_exact.py](../benchmarks/scripts/verify_logits_bit_exact.py) を同梱しています。

一方、投機的デコードでは草稿分布を q、対象分布を p とし、受理確率 `min(1, p/q)` と棄却時の補正によって、厳密な実数演算では対象分布を保ちます。GPU の FP32 演算では検証する行数によって加算順が変わり、僅差の候補が入れ替わることがあります。再現性を調べる際は、ルーティングだけでなく、キャッシュや DSpark の初期状態もそろえてください。

## 機能別パッチとディレクトリ構成

[適用スクリプト](../patches/apply-patches.sh)で本体16件と [llama.cpp の累積パッチ1件](../patches/llama.cpp-6050b467-full.patch)を一括適用します。0001～0012 は v6 と同じで、0013～0016 が v7 の変更分です。v6 から更新する場合も、上流の新しい作業ツリーから始めてください。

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
| 0013 | Prefill | 量子化 Expert の演算で入力を共有し、Dense の処理と Engram の IQ4 転送を効率化 |
| 0014 | Expert 転送 | NVMe の並列読み込みと退避した重みの再利用により、空きに合わせて GPU キャッシュを復元 |
| 0015 | DSpark | 草稿モデルの重みを起動時の他の処理と並行して読み込み、サンプリングを高速化 |
| 0016 | Decode | 検証済みの会話履歴を再利用し、生成と検証のコストに応じて草稿長を調整 |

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

**v6 と同じモデル・順位表・検査済みの標準 Blob を使う場合**は、下記の2つの出力指定を `--skip-blobs` に置き換え、同梱の順位表と DSpark 選択回数だけを配置できます。設定では既存の Primary とミラーを指定してください。このオプションは Blob の検査も省略します。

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

[PPL/KL ガイド](ppl-kl.md)の `print-cmds` は汎用コマンドの表示用です。公開条件の再現には、サーバーを止めて同ガイドの固定列手順を使い、default・fast・exact の3モードをそれぞれ同一モードの保存値と照合します。[ルーティング用データの形式と再生成](../artifacts/README.md)も参照してください。

## ライセンスとクレジット

[MIT ライセンス](../LICENSE)。[Indras-Mirror/Xolotl](https://github.com/Indras-Mirror/Xolotl)、Strata、[llama.cpp](https://github.com/ggml-org/llama.cpp)、ISTA-DASLab の `DeepSeek-V4.1-Flash-1214-GSQ-RCO-GGUF` を基にしています。
