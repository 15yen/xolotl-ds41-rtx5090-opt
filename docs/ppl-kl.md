# Opt v7 · PPL / KL

[English setup](../README.md) · [日本語の導入手順](README.ja.md) · [Fixed-input results](../README.md#fixed-input-accuracy) · [測定結果](README.ja.md#固定入力での数値精度)

## Generic preview / 汎用コマンドの表示

Run this at the Opt repository root with Python 3 and NumPy. If you followed the setup guide, activate the environment with `source Xolotl/.venv/bin/activate` first. It prints a generic zero-bias example without loading weights. It omits the LoRA and memory settings used for the published measurements.

Opt リポジトリ直下で Python 3 と NumPy を使います。導入手順の仮想環境を使う場合は、先に `source Xolotl/.venv/bin/activate` を実行します。モデルを読み込まず、バイアスが両方とも 0 の汎用例を表示します。公開測定で使った LoRA やメモリ設定などは省略されています。

```bash
python3 benchmarks/scripts/run_ppl_kl.py print-cmds \
  --bin ./Xolotl/build-xolotl/ds41_generate \
  --model /path/to/model.gguf
```

## Reproduce the fixed corpus / 公開固定列の再現

Use the launcher, model files and bundled rank from the installation guide. Keep the same standby vision configuration. If your GGUF needs external router biases, export `STRATA_V41_VISION_BIAS` in this shell as well. Stop the API server first. Run from the Opt root in a clean Bash shell without tuning overrides. Set the three absolute paths below and allow about 5.4 GB for all three dumps.

導入手順で準備したランチャー、モデル一式、同梱の rank を使い、Vision 待機構成を維持します。外部のルーター用バイアスが必要な GGUF では、このシェルでも `STRATA_V41_VISION_BIAS` を export してください。API サーバーを停止し、調整用の環境変数を引き継がない Bash で Opt 直下から実行します。次の絶対パス3か所を環境に合わせ、出力3本分の空き約5.4 GB を確保してください。

The launcher uses dense q6_K and 0.85 GiB regrowth headroom. Empty `STRATA_SERVE_DSPARK` disables DSpark. Only the routing bias pair changes between modes. Each mode gets separate cache slots and output.

ランチャー既定の dense q6_K、再拡張余裕 0.85 GiB を使い、`STRATA_SERVE_DSPARK` を空にして DSpark を無効化します。モード間で変える推論条件はルーティング用のバイアス2値だけです。出力とキャッシュ用スロットは分けます。

```bash
(
  set -eu
  export MODEL_DIR=/path/to/model
  export STRATA_BLOB_PRIMARY=/primary/nvme/xolotl-opt-ista-1214.experts.primary
  export STRATA_BLOB_MIRROR=/mirror/nvme/xolotl-opt-ista-1214.experts.mirror
  export CUDA_VISIBLE_DEVICES=0 STRATA_SERVE_DSPARK=''
  export STRATA_BUILD_DIR="$PWD/Xolotl/build-xolotl"
  out=$(mktemp -d "$PWD/opt-ppl.XXXXXX")
  printf 'Output: %s\n' "$out"
  for mode in default fast exact; do
    case "$mode" in
      default) bias=1;   penalty=0.6 ;;
      fast)    bias=0.5; penalty=0.3 ;;
      exact)   bias=0;   penalty=0 ;;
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

## Check the results / 結果の照合

| Mode / モード | `--route-bias` | `--route-bias-file` | PPL (v6 = v7) | SHA-256 (FP32) |
|---|---:|---:|---:|---|
| default | 1 | 0.6 | 2.776391 | `032964218b04cc9298fc896509e8db725dbdd7b3f2ac12ef74548835f00be05b` |
| fast | 0.5 | 0.3 | 2.632181 | `f3efa22ced86245040906ff6552907e6bb6547d96fa14ee9cf38dcd3edc4279a` |
| exact | 0 | 0 | 2.612507 | `4bff94f416cef5d6950518e2070acbafb491332ba5e3a45d53b9b3020e6f40f4` |

Compare the full-vocabulary SHA-256 for each mode with the value above and see the [fixed-input results](../README.md#fixed-input-accuracy). The reference was a saved **Opt v6** dump for that mode. In all three modes the mean KL divergence was 0 and Top-1 agreement was 100% between versions. Each dump has 3,476 rows of 129,280 FP32 logits. The published evaluation scores PPL, KL and Top-1 on the first 3,475 rows with next-token targets. The generic `compare --tokens` command uses those positions for PPL but includes the last row for KL and Top-1 agreement.

全語彙の SHA-256 は上記のモード別の値と照合します。[固定入力での測定結果](README.ja.md#固定入力での数値精度)も参照してください。公開時は各モードをそれぞれ **Opt v6 の同モードの保存分**と比較しました。3モードともバージョン間の平均 KL は 0、Top-1 一致率は 100% です。ダンプは全3,476行×129,280語の FP32 で、公開した PPL・KL・Top-1 は次トークンがある先頭3,475行で採点しました。汎用の `compare --tokens` は PPL にこの3,475行を使い、KL と Top-1 一致率には最終行も含めます。
