# Xolotl Opt v8 — RTX 5090 での DeepSeek-V4.1 推論

[English](../README.md) · [モード選択と品質](#fast-と-exact-の選び方) · [必要な機材](#必要な機材とメモリ配分) · [パッチ適用と起動](#パッチ適用と再現手順)

**DeepSeek-V4.1-Flash-1214**（763B MoE）のテキスト推論を RTX 5090 32 GB 1枚、Ryzen 7 9700X、DDR5 96 GB、NVMe 2台で動かすためのパッチと設定例です。

## Opt v8 の変更点

[3モードの標準ベンチマーク](../benchmarks/scripts/bench_3modes_perf.py) 45件の完了時間は、Opt v7 の **243.53 秒から 232.54 秒へ 4.5% 短縮**しました。特に長い入力の読み込みが速くなりました。モデル名、量子化、ルーティング設定は従来どおりです。

**空きがあれば、既定で通常 RAM を最大 2 GiB 追加使用します。** 繰り返し使う Expert の重みを保持して NVMe からの再読み込みを減らします。無効化と手動指定は[メモリ配分](#必要な機材とメモリ配分)を参照してください。SSD の要件は v7 と同じで、約 78.15 GiB のミラー1本と別途約 1.95 GiB の DSpark キャッシュを使います。v5 のミラーを使っている場合は、同じモデルと順位表の Primary を残し、[ミラーを新しいパスに再生成](#モデルと-expert-blob-の準備)してください。

### 標準設定での Prefill 性能（fast）

**新規 98,304 トークンを 6,451.6 tok/s** で処理し、128 トークン生成後に同じ会話へ3回追記しました。両版とも GSQ-RCO IQ2_XXS、Uncensored LoRA（係数 1.0）、Vision 待機、思考なしの Greedy 生成です。

| 新規入力 | 再利用トークン | v7（tok/s） | v8（tok/s） | 速度向上率 |
|---|---:|---:|---:|---:|
| 98,304 | 0 | 5,803.9 | 6,451.6 | +11.2% |
| +1,024 | 98,304 | 372.9 | 384.4 | +3.1% |
| +6,144 | 99,328 | 1,518.2 | 1,653.4 | +8.9% |
| +35 | 105,472 | 38.2 | 40.4 | +5.6% |

各版2回分の新規入力トークン数を Prefill 時間の合計で割りました。ミラーは1本、DSpark は変換済みのキャッシュを使い、RAM 追加保持は各版の既定設定です。最後の短い追記は回答の確認用で、固定費の影響が大きくなります。

### 標準ベンチマーク

各列は同じ RTX 5090 1枚（上限 450 W）での **Opt v7 → v8** です。1回目は v7、2回目は v8 を先に実行しました。各回ともモードごとに15件を測定し、準備用の各1件を除きました。速度はトークン数の合計をエンジン内の対応時間で割った値（tok/s）、TTFT は送信から本文または思考の最初の断片が届くまでの中央値、完了時間は2回の平均です。

| 測定項目 | fast | exact | default |
|---|---:|---:|---:|
| 思考ありの Decode | 116.46 → 121.80 | 55.88 → 56.59 | 134.59 → 143.38 |
| 短文 Greedy の Decode | 112.44 → 115.85 | 54.89 → 55.62 | 119.85 → 131.22 |
| 新規 4K の TTFT（秒） | 3.232 → 2.861 | 3.267 → 2.951 | 3.345 → 3.029 |
| 新規 32K の Prefill | 4,783.0 → 5,367.8 | 4,783.2 → 5,384.9 | 4,447.2 → 4,843.8 |
| 新規 32K の TTFT（秒） | 6.919 → 6.171 | 6.919 → 6.151 | 7.438 → 6.833 |
| 32K に約 1K 追記後の Decode | 111.02 → 117.67 | 51.38 → 54.09 | 167.82 → 182.19 |
| 32K 追記の完了時間（秒） | 5.393 → 5.040 | 7.572 → 7.697 | 4.768 → 4.395 |
| 15件の合計（秒） | 69.34 → 65.36 | 109.42 → 106.94 | 64.77 → 60.24 |

- **思考あり**は high、温度 1.0、`top_p` 0.95 で各512トークンの3件、**短文 Greedy** は思考なし、温度 0 で各256トークンの6件です。
- **新規入力**は 96～32,768 トークンの5種類で、キャッシュを再利用せず各128トークン生成します。新規 32K の全モード合計で Prefill は 11.2% 向上し、Decode は 5.1% 低下しました。
- **32K への追記**は直前の回答を含め約 1K を追加して256トークン生成します。fast と default は完了までが短くなりました。exact は TTFT の中央値が 2.589 → 2.963 秒に延び、完了までに 1.6% 長くかかりました。

各版とも1回に 11,904 トークンを生成しました。対応する90件中、TTFT は87件、完了時間は78件で短縮しました。起動は別計測です。標準試験と長文試験の各版9回の起動で、準備完了までの中央値は両版とも 20.01 秒でした。確認間隔は約1秒です。

### 長い会話の読み込みと追記

両版とも、それまでの入力を再利用し、事前に用意した同じ固定トークン列を追記しました。生成した回答は次の入力に含めていません。32K と 192K は 1,024 トークンを追記し、初回・追記後の生成数は 32K が1・512、192K が128・1,024 トークンです。上記の 96K の追記3回は順に 1,024・128・7 トークン生成しました。時間は **v7 → v8** で、複数回の計測では会話ごとに合計して平均しました。

| 会話 | モード | 各版の回数 | 初回 TTFT（秒） | API 完了時間の合計（秒） | 短縮率 |
|---|---:|---:|---:|---:|---:|
| 32K | fast | 1 | 7.490 → 7.042 | 14.106 → 13.285 | 5.8% |
| 96K | fast | 2 | 17.083 → 15.349 | 34.251 → 31.727 | 7.4% |
| 96K | exact | 1 | 16.922 → 14.949 | 47.304 → 44.978 | 4.9% |
| 192K | fast | 2 | 31.877 → 27.850 | 43.129 → 37.926 | 12.1% |
| 522,240 → 524,224 | fast | 1 | 90.783 → 78.710 | 95.224 → 82.325 | 13.5% |

初回の Prefill は fast の 192K で 6,215.0 → 7,097.5 tok/s、exact の 96K で 5,859.6 → 6,622.3 tok/s に向上しました。

fast の 96K で 6,144 トークンを追記した際の TTFT は **4.105 → 3.771 秒**に短縮しました。exact の 96K で 1K 追記した際の完了時間は 17.533 → 17.539 秒とほぼ同じです。fast の 192K は初回の待ち時間が約4秒短くなりました。追記後は生成文が変わり、投機検証の回数も減っています。

上限 524,288 付近では、fast で初回 522,240 トークンを再利用し、1,984 トークンを追記しました。両版とも初回・追記後の短答は正解です。長文試験の20要求すべてで TTFT が短縮し、19件で完了も早まりました。生成数は全件で同じでしたが、同じ版でも本文が変わるため、正確さは別に確認しました。

## fast と exact の選び方

- **`-fast`** は調査やコード編集を繰り返すときの第一候補です。VRAM 上の Expert に 0.5 を加点し、ファイルから読む Expert を 0.3 減点して転送待ちを減らします。
- **`-exact`** は常駐先による選択の偏りを避けたいときに使います。両バイアスは 0 です。KV の FP4、Attention 出力の FP8、Dense 重みの q6_K は両モード共通です。
- **default** は接尾辞なしのモデル名です。設定例では VRAM に 1.0 を加点し、ファイルから読む Expert を 0.6 減点します。

### 固定入力での数値精度

DSpark を無効にし、Opt v7 と v8 を同じモード同士で比較しました。3モードすべてで **全 3,476 行の全語彙 FP32 logits がバイト単位で一致**しました。[公開コーパス](../benchmarks/scripts/ppl_corpus/eval_mixed.i32)のうち、次トークンがある 3,475 位置を採点しています。CLI の設定と照合値は [PPL/KL ガイド](ppl-kl.md)にあります。

| モード | PPL（v7 → v8） | 平均 KL（v7 ‖ v8） | Top-1 一致率 | 各版の正解数 |
|---|---:|---:|---:|---:|
| fast | 2.632181 → 2.632181 | 0 | 100% | 2,626 / 3,475 |
| exact | 2.612507 → 2.612507 | 0 | 100% | 2,627 / 3,475 |
| default | 2.776391 → 2.776391 | 0 | 100% | 2,591 / 3,475 |

PPL が低いほど、実際の続きに平均して高い確率を割り当てています。Top-1 一致率は最も高い確率を付けたトークンが両版で同じ割合で、両方が間違う場合もあります。同じ版の fast と exact を比べると、Top-1 一致数は 3,256 / 3,475（93.70%）、fast の PPL は exact 比で +0.75% でした。

サーバーの fast では、短文、キャッシュ退避の境界、96K 会話、上限付近の計30か所で最初の予測が全語彙で一致しました。exact では合成した画像埋め込みと直後のテキスト入力の計3か所で一致しました。別の fast 試験で投機検証の入力と受理数を揃えたところ、188パスの527位置も一致しました。

### 長い履歴での数値精度

DSpark を有効にして6回のやり取りを行い、112,675 トークンを再利用して固定の 6,143 トークンを追記しました。英語、日本語、Rust、Python、C++ の各64位置を、両版の実行順を入れ替えて2回ずつ採点しました。

| モード・回 | PPL（v7 → v8） | 平均 KL（v7 ‖ v8） | Top-1 一致数 | 正解数（v7 → v8） |
|---|---:|---:|---:|---:|
| fast 1回目 | 4.25076 → 4.24363 | 0.004405 | 313 / 320 | 222 → 223 |
| fast 2回目 | 4.25513 → 4.23683 | 0.003695 | 311 / 320 | 221 → 221 |
| exact 1回目 | 4.22537 → 4.20897 | 0.003651 | 314 / 320 | 222 → 222 |
| exact 2回目 | 4.22312 → 4.25569 | 0.004134 | 308 / 320 | 222 → 217 |

2回分の平均負対数尤度から求めた PPL は fast で 0.30% 低下、exact で 0.19% 上昇しました。通常の時間適応では同じ版を繰り返しても、この履歴の後で全語彙が一致した位置はありません。v8 の fast の再測定では空き容量の判定で RAM 追加保持を見送りました。両版で草稿長の時間適応を止めた試験（`STRATA_DSPARK_COST=0`）では、両モードとも320位置すべてで全語彙がバイト一致しました。この規模の試験では、品質の優劣は判断できません。

### コード生成と保守

fast で両版とも[標準コード課題](../benchmarks/scripts/eval_quality_ab.py) **6問中6問、単体テスト39件中39件に合格**しました。別に英語3件・日本語2件の保守作業を模した課題で、32,768～196,608 トークンの入力から変更依頼を探し、対象ファイルを読んで編集し、提出するまでを測定しました。

| 課題 | Opt v7 | Opt v8 |
|---|---:|---:|
| 保守課題の完遂数 | 5/5 | 5/5 |
| 再試行を含む保守作業時間 | 126.42 秒 | 110.55 秒 |
| 各課題の初回要求を除く API 時間 | 35.39 秒 | 32.17 秒 |
| コード5問（32検査、2回平均） | 128.47 秒 | 127.69 秒 |
| 正規表現エンジン（7検査、別起動） | 42.67 秒 | 40.05 秒 |

保守作業は **12.5% 短縮**しました。各課題を各版1回実行し、96K の再試行間隔の課題で再編集が1回必要になった点を含め、全21ターンの生成本文とツール応答が一致しました。コード5問は v8 の方が1回目は 9.1% 遅く、2回目は 10.2% 速くなりました。2回分の生成速度は 3.0% 上がりましたが、生成量も 2.7% 増え、全体の短縮は 0.6% でした。

別の default の会話では、関数1種類を提示して `tool_choice=auto` に設定し、10回すべて両版で正しい引数を受け取りました。API 完了時間の合計は 43.20 → 38.50 秒でした。fast では両版とも会話・JSON・ツール・思考の8件に合格し、`structured_outputs.choice` は従来どおり GBNF 非対応のため HTTP 400 を返しました。v8 では 4K と 192K の入力処理中に切断した後、新しい要求に応答できました。実画像を使ったエンコーダーの動作は未検証です。

## 必要な機材とメモリ配分

確認環境は Ubuntu 26.04.1、CUDA 13.5、GCC 15.2、Blackwell `sm_120a` です。モデルは ISTA-DASLab GSQ-RCO IQ2_XXS、IQ4_NL Engram、Uncensored LoRA（係数 1.0）、q2_K DSpark を使用し、BF16 Vision を待機させてテキスト推論を測定しました。画像品質や他の GPU は評価対象外です。

| 配置先 | 主な用途 | 設定と容量 |
|---|---|---|
| RTX 5090 の VRAM | 高頻度の Expert、Dense 重み、KV キャッシュ、CUDA グラフ | 32 GB。Vision は待機中に GPU メモリを解放 |
| DDR5 の固定メモリ | VRAM から退避可能な Expert と次に使用頻度の高い Expert | 物理 96 GB のうち、Vision 待機構成は `--arena-gib 72.5`。通常 RAM に最大 2 GiB を自動で追加保持 |
| NVMe 2台 | 主系から全 Expert、ミラーから順位の上位・下位を並行読み込み | 主系 Gen4 は上限 135 GiB、ミラー Gen3 は約 78.15 GiB。別途 DSpark キャッシュ約 1.95 GiB とモデル保存領域が必要 |

**RAM への追加保持**　`STRATA_SEED_HOST_MIB` が未設定なら、最初の長い入力でよく使った Expert を選びます。測定した NVMe 2台構成では通常 RAM に最大 2 GiB を確保し、通常の読み込み時に複製します。確保後もホストに 7 GiB、エンジンの cgroup 内に 5 GiB の余裕を見込める場合に限ります。後者は回収可能なクリーンなファイルページも考慮します。判定は確保時に行うため、その後も同じ空きが続く保証はありません。

ほかのアプリや Vision 用の余裕を優先する場合は、設定 JSON の `env` に `"STRATA_SEED_HOST_MIB": "0"` を追加して再起動します。正の値を指定すると従来の順位表に基づく手動設定が優先されます。例えば `"3584"` なら、従来の空き容量チェックを通った場合に自動分に代えて最大 3.5 GiB を使います。

**追加保持の効果**　保守5件の完了時間は無効時の 114.39 秒から自動設定で 110.55 秒に短縮しました。初回要求を除く16件中14件が速くなり、合計は 33.72 → 32.17 秒（4.6% 短縮）でした。通常の 96K 会話は 31.79 → 31.73 秒で、自動設定2回のばらつきの範囲内です。無効時は各系列を1回だけ追加測定しました。無効化すると初回のキャッシュ配置に使う読み込み経路も変わります。保守課題中のホストの利用可能 RAM は最小で無効時 10.34 GiB、自動設定時 8.19 GiB でした。

**メモリの余裕は小さめです。** 標準・長文試験の匿名メモリの最大値は 77.24 → 79.17 GiB、ファイルキャッシュ等を含む cgroup 全体の最大値は 88.31 → 88.15 GiB（v7 → v8）でした。両者のピーク時刻は異なります。空き VRAM の最小値は同試験で 710 → 700 MiB、通常の実行ファイルを使った他の試験も含めると 310 → 326 MiB でした。上限 89 GiB、swap 無効で、メモリ不足による終了や swap 使用はありません。配置時の余裕 1.0 GiB と再拡張時の 0.85 GiB は常時確保される空き容量ではありません。短時間の変動や他の GPU 利用にもご注意ください。

### 3階層での転送とキャッシュ

- `STRATA_ARENA_SKIP_HEAD=1650` で VRAM に常駐する上位 1,650 個だけを RAM への重複配置から外します。退避可能な末尾は RAM に残すため、会話の切り替えでキャッシュを再拡張するときに NVMe の再読み込みを減らせます。
- ファイルは 4 KiB 境界の `O_DIRECT` で読みます。主系に全 15,360 個、単一ミラーに同梱順位表の下位 8,046 個と上位 1,650 個の計 9,696 個を置きます。GPU キャッシュの再配置で上位の Expert が必要になったときにも、2台の帯域を活用できます。実際の VRAM 常駐数は空き容量とモデル構成で変わります。
- DSpark は草稿用の Expert を3層それぞれ 80、56、44 個保持します。[同梱の選択回数](../artifacts/README.md)に対するカバー率は順に 98.22%、99.34%、100% です。fast は処理時間の実測値を使い、一度に検証する草稿の長さを調整します。

### 数値精度と再現性

データ転送とキャッシュは元のバイト列を維持します。Zen 5 の AVX-512 を使う IQ4_NL Engram 逆量子化は、基準の FP32 演算とビット単位で一致します。全語彙の出力を比較する [verify_logits_bit_exact.py](../benchmarks/scripts/verify_logits_bit_exact.py) を同梱しています。

一方、投機的デコードでは草稿分布を q、対象分布を p とし、受理確率 `min(1, p/q)` と棄却時の補正によって、厳密な実数演算では対象分布を保ちます。GPU の FP32 演算では検証する行数によって加算順が変わり、僅差の候補が入れ替わることがあります。再現性を調べる際は、ルーティングだけでなく、キャッシュや DSpark の初期状態もそろえてください。

## 機能別パッチとディレクトリ構成

[適用スクリプト](../patches/apply-patches.sh)で本体22件を適用します。0001～0016 と [llama.cpp の累積パッチ](../patches/llama.cpp-6050b467-full.patch)は v7 と同じです。v8 では本体の 0017～0022 と、累積パッチの後に適用する llama.cpp 用の3件を追加しました。`--with-llama-cpp` で一括適用できます。llama.cpp の適用順、照合値、適用後のツリーは[マニフェスト](../patches/llama.cpp-manifest.txt)にあります。旧版からの更新時も上流の新しい作業ツリーから始めてください。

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
| 0017 | トークナイザ | 長文の分割時に数字の間で繰り返し現れる文字列の処理結果を再利用 |
| 0018 | Prefill | タイルの読み込みと計算を重ね、対応する gate・up 射影、SwiGLU、量子化を融合 |
| 0019 | Decode | IQ 演算で複数行の処理を共有し、ルーターの型変換と同順位を保つ Expert 予測の並べ替えを効率化 |
| 0020 | Expert 読み込み | 短い入力での GPU 転送をファイルの読み込み予約順に投入 |
| 0021 | キャッシュ復元 | ルーティング上の常駐範囲を維持し、GPU 転送領域と固定メモリの余りを退避・復元に活用 |
| 0022 | ホストメモリ | 頻繁に読み込む Expert を空きに応じて追加保持し、`STRATA_SEED_HOST_MIB` の明示指定を優先 |

llama.cpp の追加3件は、長文 Attention でのキー再利用と参照先の K/V 行の選択展開、Decode でのルーターと量子化重みの読み込み共有、Prefill での Dense 射影と量子化の高速化を担当します。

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

**v6 または v7 と同じモデル・順位表・検査済みの標準 Blob を使う場合**は、下記の2つの出力指定を `--skip-blobs` に置き換え、同梱の順位表と DSpark 選択回数だけを配置できます。設定では既存の Primary とミラーを指定してください。このオプションは Blob の検査も省略します。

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
python3 benchmarks/scripts/tokenize_ppl_corpus.py --xolotl-dir ./Xolotl --verify
```

[PPL/KL ガイド](ppl-kl.md)の `print-cmds` は汎用コマンドの表示用です。公開条件の再現には、サーバーを止めて同ガイドの固定列手順を使い、default・fast・exact の3モードをそれぞれ同一モードの保存値と照合します。[ルーティング用データの形式と再生成](../artifacts/README.md)も参照してください。

## ライセンスとクレジット

[MIT ライセンス](../LICENSE)。[Indras-Mirror/Xolotl](https://github.com/Indras-Mirror/Xolotl)、Strata、[llama.cpp](https://github.com/ggml-org/llama.cpp)、ISTA-DASLab の `DeepSeek-V4.1-Flash-1214-GSQ-RCO-GGUF` を基にしています。
