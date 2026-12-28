# Opt v4 → Alpha 1.35 · Development measurements

[Opt v5 release checks](opt-v5.md) · [日本語](#日本語)

These measurements compare [Opt v4](https://github.com/15yen/xolotl-ds41-rtx5090-opt/tree/51439a953c141ff2cd007240d47167571cf9b4f1) with the development baseline before the prefetch recovery fix. The Dec 28, 2026 comparison used one RTX 5090, a Ryzen 7 9700X, 96 GB DDR5, two NVMe drives and DS4.1 Flash 1214 ISTA IQ2_XXS with IQ4_NL Engram and Uncensored LoRA 1.0. The Opt v4 executable SHA-256 was `042ab43b19ae4a6adad9000c47e01a95b4b286e9fc11d88f89f2d6704b6ea4f9`. Alpha 1.35 used `711549c32366ed2c269c2d06c252dd2868f4ed5d88cf585738845f8e30ab2d78`.

## API time with history reuse

Each length and mode ran once in order A → B and once B → A, where A is Opt v4 and B is Alpha 1.35. Both used normal DSpark cost learning, temperature 0 and seed 42. Times run from request to stream completion. The initial request excludes server startup. The next column group sums the following three requests at 96K and one at 32K or 192K. Percentages use unrounded means. Output counts matched across versions. Two pairs do not establish typical variance.

| Mode | Context | Initial A → B (s) | Subsequent A → B (s) | Time saved |
|---|---:|---:|---:|---:|
| fast | 32K | 16.97 → 14.22 | 8.31 → 7.18 | 13.6% |
| fast | 96K | 36.094 → 27.887 | 23.407 → 19.657 | 16.02% |
| fast | 192K | 65.91 → 49.87 | 12.05 → 10.25 | 14.9% |
| exact | 32K | 16.68 → 14.22 | 13.43 → 12.44 | 7.4% |
| exact | 96K | 38.496 → 30.355 | 34.421 → 31.205 | 9.34% |
| exact | 192K | 68.81 → 52.07 | 21.78 → 19.70 | 9.5% |

After the 98,304-token prompt, the next requests added 1,024, 6,144 and 35 tokens. Their combined API times dropped by 3.205 and 4.297 seconds in fast, 2.367 and 4.064 seconds in exact. At the 6K append, mean API time fell from 10.768 to 8.756 seconds in fast and from 12.321 to 10.626 seconds in exact. Exact decode alone saved just 3.5 ms in one pair. Time to first token on the final exact check increased by 19.1 ms on average.

## Fixed targets and generated answers

For the [public corpus](../scripts/ppl_corpus/eval_mixed.i32), each mode matched all 3,476 rows of v4 FP32 logits. The history test used a **different** 6,143-token append after 112,675 cached tokens. It scored 64 positions per domain across English, Japanese, Rust, Python and C++. No full row matched byte for byte in that test.

| History | PPL A → B | Mean KL(A ‖ B) | Same top choice | Correct top choice A → B |
|---|---:|---:|---:|---:|
| fast | 4.247378 → 4.276645 | 0.003861 | 312/320 | 220 → 221 |
| exact | 4.234592 → 4.207170 | 0.004005 | 312/320 | 220 → 221 |

Fast PPL rose 0.69% across the sample and increased in all five domains. Exact PPL fell 0.65% overall but increased in English. Cache capacity and generated text varied. These data do not establish a single cause.

Each mode and version had one run of 13 tasks, using stored v4 answers. Both versions completed all three maintenance tasks in both modes. At 96K, Alpha fast needed a second edit after a visible test caught a wrong calculation. On the six Standard coding tasks, fast improved from 5/6 to 6/6 (B5), while exact fell from 6/6 to 5/6. Alpha exact B3 unpacked two eviction values into three variables and passed 4/7 tests. B2 passed 6/6 despite repetitive reasoning (82.23% duplicate 8-grams). All range functions passed 532/532 checks. Each condition scored 0/3 on the public Japanese long-form criteria. This sample covers only part of the historical suite.

## 日本語

2026年12月28日の開発基点の比較です。A は公開 Opt v4、B は復帰修正前の Alpha 1.35。表の時間は各条件で順序を反転した2組の平均です。初回はサーバー起動を除き、初回後は96Kのみ3要求、32Kと192Kは1要求を集計しました。96Kの初回後は fast 16.02%、exact 9.34% 短縮。exact の6K追記の生成時間だけを見ると、片方の組で短縮は3.5 ms にとどまり、最終確認の TTFT は平均19.1 ms 増えました。

公開固定列の全行一致に対し、履歴付きは112,675トークンを再利用し、別の6,143トークン追記中の5分野各64位置を採点しました。全語彙がバイト一致した行は両モードとも0件、版間 Top-1 一致は312/320。fast PPL は全分野で上昇し全体で約+0.69%、exact は英語で上昇し全体で約−0.65%でした。

実用13課題は各条件1回で v4 は保存応答を使用。保守は全条件3/3完遂、B の fast では96Kで再編集が必要でした。コード抜粋は fast 5/6→6/6、exact 6/6→5/6。B の exact は B3 で値の展開に失敗し4/7テスト、B2 は思考反復があっても6/6テスト合格です。日本語長文は全条件で公開判定0/3。生成の正確さや反復頻度を一般化できる試行数ではありません。
