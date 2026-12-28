# Opt v5 · Release checks / 配布版の確認

2026-12-28 · [Installation](../../README.md) · [日本語の手順](../../docs/README.ja.md) · [Earlier comparison](opt-v5-history.md)

The fresh installation and the incremental update produced identical source trees. We built the fresh installation once using the [supplied builder](../../configs/build-rtx5090.sh). The local `ds41_generate` SHA-256 was `aaffdb664126f6fcf5439617b7453fdf7314e03277aedec4633088fbc50b1754`. Build paths and toolchains may change this digest.

One RTX 5090 32 GB, Ryzen 7 9700X, 96 GB DDR5, dual NVMe, Ubuntu 26.04.1, CUDA 13.5, GCC 15.2, Release `sm_120a`. Text only with ISTA DS4.1 Flash 1214 GSQ-RCO IQ2_XXS, IQ4_NL Engram, Uncensored LoRA 1.0 and the standby vision profile. Both modes used KV FP4, attention output FP8 and dense q6_K. Fast used routing bias 0.50/0.30 and exact 0/0.

## Public fixed corpus / 公開固定列

One CLI run per mode with [eval_mixed.i32](../scripts/ppl_corpus/eval_mixed.i32), context 8192, seed 42, temperature 0, `--bias-prompt 2567 --no-enc-skip --ppl` and DSpark disabled. The reference is a saved Opt v4 dump per mode. All 3,476 × 129,280 FP32 values were finite and matched v4 byte for byte in each mode. Maximum absolute difference was zero. Float64 log-softmax with natural logs scored the 3,475 positions with a next token.

| Mode | Identical rows | PPL | NLL | Correct top-1 | KL(v4‖v5) | Top-1 agreement |
|---|---|---|---|---|---|---|
| fast | 3476/3476 | 2.632181205 | 0.967812858 | 2626/3475 | 0 | 3475/3475 |
| exact | 3476/3476 | 2.612507291 | 0.960310408 | 2627/3475 | 0 | 3475/3475 |

The full logit SHA-256 values below match across versions within each mode.

- fast `f3efa22ced86245040906ff6552907e6bb6547d96fa14ee9cf38dcd3edc4279a`
- exact `4bff94f416cef5d6950518e2070acbafb491332ba5e3a45d53b9b3020e6f40f4`

## Normal server / 通常サーバー

One serial sequence per mode, empty initial cache, DSpark on with adaptive cost learning, temperature 0, seed 42 and reasoning effort none. Output caps were 128, 1,024, 128 and 60. API time ends at stream completion. TTFT ends at first nonempty text. Decode throughput uses output tokens after the first divided by engine generation time.

| Mode | Request | Reused | New | Output | Finish | API(s) | TTFT(s) | Decode(s) | Decode(tok/s) |
|---|---|---|---|---|---|---|---|---|---|
| fast | 96-initial | 0 | 98304 | 128 | length | 27.842 | 26.051 | 1.790 | 70.95 |
| fast | 96-1k | 98304 | 1024 | 1024 | length | 9.469 | 3.245 | 6.223 | 164.39 |
| fast | 96-6k | 99328 | 6144 | 128 | length | 8.611 | 7.144 | 1.466 | 86.64 |
| fast | 96-check | 105472 | 35 | 7 | stop | 1.329 | 1.197 | 0.132 | 45.63 |
| exact | 96-initial | 0 | 98304 | 128 | length | 30.356 | 26.261 | 4.094 | 31.02 |
| exact | 96-1k | 98304 | 1024 | 1024 | length | 18.962 | 3.083 | 15.878 | 64.43 |
| exact | 96-6k | 99328 | 6144 | 128 | length | 10.535 | 6.974 | 3.560 | 35.68 |
| exact | 96-check | 105472 | 35 | 7 | stop | 1.410 | 1.062 | 0.347 | 17.27 |

The three requests after the first took 19.410 s in fast and 30.907 s in exact. Both checks returned `["Maple",6]` and stopped. The first three outputs in each sequence reached their limits. These are single-run operating checks. See the separate [development comparison](opt-v5-history.md) for paired timings and long-history quality.

## Resource use / 使用資源

| Run | Mode | Load/health(s) | Peak(GiB) | Swap(B) | Min free VRAM(MiB) |
|---|---|---|---|---|---|
| CLI | fast | 42.100 | 84.014 | 0 | 1028 |
| CLI | exact | 33.700 | 84.989 | 0 | 1028 |
| SERVER | fast | 58.028 | 86.936 | 0 | 824 |
| SERVER | exact | 61.029 | 87.975 | 0 | 824 |

The engine alone had a limit of 89 GiB and zero swap. The peak includes all cgroup charges. CLI times measure model loading and server times run to health readiness. Initial VRAM margin was 1.0 GiB and regrowth margin 0.85 GiB. Samples below 1 GiB triggered warnings. The minimum sampled free memory may miss shorter dips. No OOM, CUDA failure or abnormal termination was observed.

## Recovery / エラー復帰

A local CUDA test extracted the two failure branches from the distributed sources. With two delayed 4 KiB transfers, each failure left two entries and four false cross-layer matches in Alpha 1.35. Opt v5 finished the transfers and left zero entries and zero false matches. Success, empty discard and repeated discard passed. An earlier instrumented model run on the matching fix recovered on the next request after each forced error. The distributed engine contains no injection code. This check covers multi-row Attention and Tier returns only.

新規導入と増分更新の両経路で同じソースを確認し、新規側をクリーンビルドしました。公開固定列は fast・exact 各1回で同モードの保存 v4 と全行一致。96K は各モード1系列のみで、初回後の3要求合計は fast 19.410秒、exact 30.907秒。確認回答は両方とも `["Maple",6]` で正常停止しました。残りの要求は出力上限に到達しています。最小空き VRAM は標本上 824 MiB、エンジンの最大メモリ課金は 87.975 GiB。余裕が小さいため同時使用に注意してください。

今回の局所試験では両失敗分岐で転送完了、誤照合0件を確認しました。実モデルの故障注入は同一修正に対する開発時の結果を参照しています。長い履歴や自由生成の品質については[開発基点の比較](opt-v5-history.md#日本語)を参照してください。
