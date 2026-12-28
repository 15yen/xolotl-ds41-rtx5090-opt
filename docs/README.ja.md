# Xolotl · Opt v5

[English](../README.md) · [main から新規導入](#新規導入) · [測定結果](#測定結果) · [PPL/KL の手順](ppl-kl.md)

Opt v5 は RTX 5090 1枚で **DeepSeek-V4.1-Flash-1214** のテキスト推論を行います。Expert の転送と演算を重ね、長文脈のプリフィルと複数トークンのデコードを高速化します。Attention または Tier の失敗時には、先読みした古い状態を破棄します。

**確認環境** — RTX 5090 32 GB、Ryzen 7 9700X、DDR5 96 GB、NVMe 2台、Ubuntu 26.04.1、CUDA 13.5、GCC 15.2。

- **`-fast`** は VRAM 加点 0.5、ファイル減点 0.3 で常駐 Expert を優先し、実測コストに応じて草稿の長さを調整します。
- **`-exact`** は両方のルーティングバイアスを 0 にします。KV の FP4、Attention 出力の FP8、Dense 重みの q6_K は両モードで共通です。

## 新規導入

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

<details>
<summary>機能別パッチとビルド前検査の範囲</summary>

| [パッチ一式](../patches/) | 機能 |
|---|---|
| 0001–0003 | GSQ-RCO 互換性、AVX-512 による Engram 復号、固定メモリ上の Expert キャッシュ |
| 0004–0006 | プリフィルのバッチ化、非同期 DSpark デコード、NVMe 直接読み込みと GPU 転送 |
| 0007 | 82射影への FP32 LoRA 適用、独立した Engram の読み込み |
| 0008–0009 | プリフィル・検証時の並行処理、草稿コストの推定、先読み失敗時の復帰 |
| llama.cpp | 固定コミットに対する ggml と CUDA の全差分 |

再ビルドにも[同梱スクリプト](../configs/build-rtx5090.sh)を使います。llama.cpp の追跡ファイルと追加7件を照合してから `STRATA_GGML_ALLOW_UNPATCHED` を有効にします。後続の変更で上流 ggml パッチを逆適用できないため、CMake の警告は想定内です。

[CUDA 検査](../configs/cuda-sources.bash)では Git の無視設定にかかわらず、CMake が拾う余分なファイルを表示して停止します。対象は `ggml/src/ggml-cuda/` 直下の `*.cu` と `*.cuh`、その `template-instances/` 内の `fattn-tile*.cu`、`fattn-mma*.cu`、`mmq*.cu`、`mmf*.cu`、および Xolotl の `third_party/exllamav3/coop/quant/comp_units/exl3_moe_coop_inst_*.cu` です。該当ファイルは対象外に移して再試行してください。無関係なメモ、ログ、重みはそのまま残せます。

</details>

## モデルと Expert Blob の準備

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

## ローカル設定と起動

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

## API の動作確認

サーバーの準備ができたら別の端末で実行します。`data` に両モードの別名、`choices` に応答があることを確認します。モデル名の末尾を `-exact` に変えるとルーティングバイアス 0 で試せます。

```bash
curl -fsS http://127.0.0.1:8150/v1/models
curl -fsS http://127.0.0.1:8150/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"deepseek-v4.1-flash-1214-ISTA-Uncensored-LoRA-IQ2_XXS-fast","messages":[{"role":"user","content":"Reply with OK."}],"max_tokens":128,"stream":false}'
```

## 測定結果

| Opt v5 | fast | exact |
|---|---:|---:|
| 96K 初回後の3要求の API 合計 | 19.410 秒 | 30.907 秒 |
| 公開固定列の PPL | 2.632181 | 2.612507 |

[Opt v5 の測定](../benchmarks/results/opt-v5.md)は **96K 各モード1系列**です。空き VRAM の最小標本は 824 MiB、エンジンのメモリ使用量は上限 89 GiB、swap 無効の条件で最大 87.975 GiB でした。他のプロセスが使うメモリにも注意してください。

固定列の FP32 logits は各モードで保存済みの同モードの参照値と全 3,476 行が一致しました。採点対象 3,475 位置の平均 KL は 0、Top-1 一致率は 100% です。[PPL/KL の手順](ppl-kl.md)では汎用の `print-cmds` と公開測定の設定を分けて説明しています。

[開発時の比較](../benchmarks/results/opt-v5-history.md)は別の測定です。長い履歴を使うと fast の PPL は 0.69% 上昇し、両モードで以前の参照値と第1候補が一致したのは 320 位置中 312 位置でした。生成コードの再編集や思考の反復もあったため、出力を確認してください。結果は検証したテキスト推論条件に限ります。

## ライセンスとクレジット

[MIT ライセンス](../LICENSE)。[Indras-Mirror/Xolotl](https://github.com/Indras-Mirror/Xolotl)、Strata、[llama.cpp](https://github.com/ggml-org/llama.cpp)、ISTA-DASLab の `DeepSeek-V4.1-Flash-1214-GSQ-RCO-GGUF` を基にしています。
