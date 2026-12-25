#!/usr/bin/env python3
"""Phase 3 Decode Optimization A/B Benchmark & Bit-Exact Determinism Suite.
Never accesses logs, user conversations, or media files.
Covers:
  1. Bit-exact greedy output check on `-exact` (temperature=0, seed=42, expected sha256 f3707f1749642bd0).
  2. Apples-to-apples greedy Short Decode suite (temperature=0, reasoning_effort=none) across
     default (1.0/0.6), fast (0.5/0.3), and exact (0.0/0.0) — directly comparable to Codex & Opt v1/v2.
  3. Production realistic sampled Reasoning (<think>) + Code Generation Decode suite
     (temperature=1.0, top_p=0.95, reasoning_effort=high) measuring real-world throughput and
     speculative acceptance under STRATA_DSPARK_SAMPLE=1 + STRATA_DSPARK_DEPTH=5 + STRATA_DSPARK_COST=1.
"""
import argparse
import json
import statistics
import sys
import time
import urllib.request
import uuid
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from bench_suite import DECODE_PROMPTS, make_synthetic_context, post_chat  # noqa: E402

# Cold-start first request (before DSpark cache open) -> f3707f1749642bd0; warm server (after probe/cache open) -> 0996664c65e574ae
EXPECTED_EXACT_SHA256S = {"f3707f1749642bd0", "0996664c65e574ae"}

REASONING_DECODE_PROMPTS = [
    (
        "think_algo_rust",
        "Design and implement a lock-free bounded MPMC ring buffer in Rust using atomic sequence numbers (Vyukov queue). "
        "Carefully reason about ABA prevention, memory ordering (Acquire/Release vs Relaxed), false sharing padding, "
        "and wrap-around arithmetic, then provide a complete compilable implementation with unit tests.",
    ),
    (
        "think_arch_moe_ja",
        "PCIe 5.0 x16 接続の 32GB GPU・96GB DDR5・NVMe 2基という構成で、総パラメータ 200B 超の MoE モデルを "
        "Speculative Decoding（ブロック幅 5）でサービングする際、温度 T=1.0 における採択率と 1 パスあたりの検証コストの "
        "トレードオフを数式（期待スループット E[acc+1] / T_pass(k)）で定式化し、最適な動的ドラフト幅制御アルゴリズムを設計してください。",
    ),
    (
        "think_bugfix_py",
        "An async Python HTTP proxy using asyncio streams occasionally deadlocks under half-closed TCP connections "
        "when upstream sends a large body while downstream aborts early. Analyze every failure mode (backpressure, "
        "drain() cancellation, transport close vs write_eof, task leak) and write a rock-solid bidirectional pipe helper.",
    ),
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8150")
    ap.add_argument("--decode-tokens", type=int, default=256)
    ap.add_argument("--rounds", type=int, default=2)
    ap.add_argument("--routing-modes", default="default,fast,exact")
    ap.add_argument("--sampled-tokens", type=int, default=512)
    ap.add_argument("--sampled-modes", default="default,fast")
    ap.add_argument("--skip-sampled", action="store_true")
    ap.add_argument("--out", default=str(Path(__file__).resolve().parent.parent / "results" / "opt_v3_decode.json"))
    args = ap.parse_args()

    with urllib.request.urlopen(args.url + "/health", timeout=10) as r:
        health = json.load(r)
    base_model = health["model"]
    exact_model = base_model + "-exact"
    run_id = uuid.uuid4().hex[:10]
    report = {
        "run_id": run_id,
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "health": health,
        "results": [],
    }

    # 1. Deterministic bit-exact greedy output check on `-exact` (matches v1/v2 f3707f1749642bd0)
    det_ctx = make_synthetic_context(1200, "FIXED_V2_DETERMINISM_CHECK", block_offset=42000)
    det_payload = {
        "model": exact_model,
        "messages": [
            {
                "role": "user",
                "content": f"{det_ctx}\n\nQuestion: Look up Entry 042005 and Entry 042030 above and compute the exact sum "
                "of their latency_us values. Show the arithmetic in 2 lines.",
            }
        ],
        "max_tokens": 96,
        "temperature": 0,
        "seed": 42,
        "reasoning_effort": "none",
        "strata_tune": {"route_bias": 0.0, "route_bias_file": 0.0},
    }
    det_res, det_wall, _ = post_chat(args.url, det_payload, timeout=600)
    det_tm = det_res["timings"]
    det_row = {
        "phase": "exact_determinism_check",
        "prompt_n": det_tm.get("prompt_n"),
        "cache_n": det_tm.get("cache_n"),
        "prompt_s": round(det_tm.get("prompt_ms", 0.0) / 1000.0, 3),
        "predicted_n": det_tm.get("predicted_n"),
        "decode_tok_s": round(det_tm.get("predicted_per_second", 0.0), 2),
        "draft_n": det_tm.get("draft_n", 0),
        "draft_accepted": det_tm.get("draft_n_accepted", 0),
        "sha256": det_res["sha256"],
        "expected_sha256s": sorted(EXPECTED_EXACT_SHA256S),
        "bit_exact_match": det_res["sha256"] in EXPECTED_EXACT_SHA256S,
        "wall_s": round(det_wall, 3),
    }
    report["results"].append(det_row)
    print(json.dumps(det_row, ensure_ascii=False), flush=True)

    mode_map = {
        "default": (base_model, {"route_bias": 1.0, "route_bias_file": 0.6}),
        "fast": (base_model + "-fast", {"route_bias": 0.5, "route_bias_file": 0.3}),
        "exact": (base_model + "-exact", {"route_bias": 0.0, "route_bias_file": 0.0}),
    }

    # 2. Apples-to-apples Greedy Short Decode suite (temperature=0, reasoning_effort=none)
    for rmode in [m.strip() for m in args.routing_modes.split(",") if m.strip()]:
        mname, tune = mode_map[rmode]
        rates = []
        tot_tok = 0
        tot_ms = 0.0
        tot_draft = 0
        tot_acc = 0
        for rnd in range(1, args.rounds + 1):
            for pname, ptext in DECODE_PROMPTS:
                nonce = f"{run_id}-g-{rmode}-r{rnd}-{pname}"
                payload = {
                    "model": mname,
                    "messages": [{"role": "user", "content": f"[Session {nonce}]\n{ptext}"}],
                    "max_tokens": args.decode_tokens,
                    "temperature": 0,
                    "seed": 42,
                    "reasoning_effort": "none",
                    "strata_tune": tune,
                }
                res, wall, ttft = post_chat(args.url, payload, timeout=1200)
                tm = res["timings"]
                pred_n = tm.get("predicted_n") or res["usage"].get("completion_tokens", 0)
                pred_ms = tm.get("predicted_ms", 0.0)
                pred_tps = tm.get("predicted_per_second") or (1000.0 * pred_n / pred_ms if pred_ms else 0.0)
                dr_n = tm.get("draft_n", 0)
                dr_acc = tm.get("draft_n_accepted", 0)
                rates.append(pred_tps)
                tot_tok += pred_n
                tot_ms += pred_ms
                tot_draft += dr_n
                tot_acc += dr_acc
                row = {
                    "phase": "short_decode_greedy",
                    "round": rnd,
                    "routing": rmode,
                    "prompt": pname,
                    "wall_s": round(wall, 3),
                    "ttft_s": round(ttft, 3),
                    "prompt_n": tm.get("prompt_n"),
                    "prompt_ms": round(tm.get("prompt_ms", 0.0), 1),
                    "cache_n": tm.get("cache_n"),
                    "predicted_n": pred_n,
                    "predicted_ms": round(pred_ms, 1),
                    "decode_tok_s": round(pred_tps, 2),
                    "draft_n": dr_n,
                    "draft_accepted": dr_acc,
                    "draft_accept_pct": round(100.0 * dr_acc / dr_n, 1) if dr_n else 0.0,
                    "sha256": res["sha256"],
                }
                report["results"].append(row)
                print(json.dumps(row, ensure_ascii=False), flush=True)
        summary = {
            "phase": "short_decode_greedy_summary",
            "routing": rmode,
            "median_decode_tok_s": round(statistics.median(rates), 2) if rates else 0.0,
            "aggregate_decode_tok_s": round(1000.0 * tot_tok / tot_ms, 2) if tot_ms else 0.0,
            "total_tokens": tot_tok,
            "total_draft_n": tot_draft,
            "total_draft_accepted": tot_acc,
            "draft_accept_pct": round(100.0 * tot_acc / tot_draft, 1) if tot_draft else 0.0,
        }
        report["results"].append(summary)
        print(json.dumps(summary, ensure_ascii=False), flush=True)

    # 3. Realistic Production Sampled Reasoning (<think>) + Code Decode (temperature=1.0, top_p=0.95)
    if not args.skip_sampled:
        for rmode in [m.strip() for m in args.sampled_modes.split(",") if m.strip()]:
            mname, tune = mode_map[rmode]
            rates = []
            tot_tok = 0
            tot_ms = 0.0
            tot_draft = 0
            tot_acc = 0
            for pname, ptext in REASONING_DECODE_PROMPTS:
                nonce = f"{run_id}-s-{rmode}-{pname}"
                payload = {
                    "model": mname,
                    "messages": [{"role": "user", "content": f"[Session {nonce}]\n{ptext}"}],
                    "max_tokens": args.sampled_tokens,
                    "temperature": 1.0,
                    "top_p": 0.95,
                    "seed": 42,
                    "reasoning_effort": "high",
                    "strata_tune": tune,
                }
                res, wall, ttft = post_chat(args.url, payload, timeout=1800)
                tm = res["timings"]
                pred_n = tm.get("predicted_n") or res["usage"].get("completion_tokens", 0)
                pred_ms = tm.get("predicted_ms", 0.0)
                pred_tps = tm.get("predicted_per_second") or (1000.0 * pred_n / pred_ms if pred_ms else 0.0)
                dr_n = tm.get("draft_n", 0)
                dr_acc = tm.get("draft_n_accepted", 0)
                rates.append(pred_tps)
                tot_tok += pred_n
                tot_ms += pred_ms
                tot_draft += dr_n
                tot_acc += dr_acc
                row = {
                    "phase": "sampled_reasoning_decode",
                    "routing": rmode,
                    "prompt": pname,
                    "wall_s": round(wall, 3),
                    "ttft_s": round(ttft, 3),
                    "prompt_n": tm.get("prompt_n"),
                    "cache_n": tm.get("cache_n"),
                    "predicted_n": pred_n,
                    "predicted_ms": round(pred_ms, 1),
                    "decode_tok_s": round(pred_tps, 2),
                    "draft_n": dr_n,
                    "draft_accepted": dr_acc,
                    "draft_accept_pct": round(100.0 * dr_acc / dr_n, 1) if dr_n else 0.0,
                }
                report["results"].append(row)
                print(json.dumps(row, ensure_ascii=False), flush=True)
            summary = {
                "phase": "sampled_reasoning_decode_summary",
                "routing": rmode,
                "median_decode_tok_s": round(statistics.median(rates), 2) if rates else 0.0,
                "aggregate_decode_tok_s": round(1000.0 * tot_tok / tot_ms, 2) if tot_ms else 0.0,
                "total_tokens": tot_tok,
                "total_draft_n": tot_draft,
                "total_draft_accepted": tot_acc,
                "draft_accept_pct": round(100.0 * tot_acc / tot_draft, 1) if tot_draft else 0.0,
            }
            report["results"].append(summary)
            print(json.dumps(summary, ensure_ascii=False), flush=True)

    if args.out:
        out_p = Path(args.out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
