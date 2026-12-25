#!/usr/bin/env python3
"""Phase 4 Exact-Routing Optimization A/B Benchmark & Bit-Exact Determinism Suite.
Never accesses user conversations or media files.
Covers:
  1. Bit-exact greedy output check on `-exact` (temperature=0, seed=42, expected sha256 f3707f1749642bd0 / 0996664c65e574ae).
  2. Greedy Short Decode suite (temperature=0, reasoning_effort=none) across exact (0.0/0.0), fast (0.5/0.3), default (1.0/0.6).
  3. Sampled Reasoning (<think>) + Code Generation Decode suite on `-exact` (and optional default/fast)
     at temperature=1.0, top_p=0.95, reasoning_effort=high.
  4. Multi-turn ~28K Context Reuse + Keep-Cache Regrow + Long-Context `-exact` Decode test.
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
from bench_decode_v3 import EXPECTED_EXACT_SHA256S, REASONING_DECODE_PROMPTS  # noqa: E402
from bench_suite import DECODE_PROMPTS, make_synthetic_context, post_chat  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8150")
    ap.add_argument("--label", default="v4")
    ap.add_argument("--decode-tokens", type=int, default=256)
    ap.add_argument("--rounds", type=int, default=2)
    ap.add_argument("--routing-modes", default="exact,default,fast")
    ap.add_argument("--sampled-tokens", type=int, default=512)
    ap.add_argument("--sampled-modes", default="exact,default")
    ap.add_argument("--skip-sampled", action="store_true")
    ap.add_argument("--skip-long", action="store_true")
    ap.add_argument("--long-scale", type=int, default=13500)  # ~28K BPE tokens (>24K bucket!)
    ap.add_argument("--out", default=str(Path(__file__).resolve().parent.parent / "results" / "opt_v4_exact.json"))
    args = ap.parse_args()

    with urllib.request.urlopen(args.url + "/health", timeout=10) as r:
        health = json.load(r)
    base_model = health["model"]
    exact_model = base_model + "-exact"
    run_id = uuid.uuid4().hex[:10]
    report = {
        "label": args.label,
        "run_id": run_id,
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "health": health,
        "results": [],
    }

    # 1. Deterministic bit-exact greedy output check on `-exact`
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

    # 2. Greedy Short Decode suite (temperature=0)
    for rmode in [m.strip() for m in args.routing_modes.split(",") if m.strip()]:
        mname, tune = mode_map[rmode]
        rates = []
        tot_tok = 0
        tot_ms = 0.0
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
                rates.append(pred_tps)
                tot_tok += pred_n
                tot_ms += pred_ms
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
        }
        report["results"].append(summary)
        print(json.dumps(summary, ensure_ascii=False), flush=True)

    # 3. Sampled Reasoning (<think>) + Code Decode (temperature=1.0, top_p=0.95)
    if not args.skip_sampled:
        for rmode in [m.strip() for m in args.sampled_modes.split(",") if m.strip()]:
            mname, tune = mode_map[rmode]
            rates = []
            tot_tok = 0
            tot_ms = 0.0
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
                rates.append(pred_tps)
                tot_tok += pred_n
                tot_ms += pred_ms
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
                }
                report["results"].append(row)
                print(json.dumps(row, ensure_ascii=False), flush=True)
            summary = {
                "phase": "sampled_reasoning_decode_summary",
                "routing": rmode,
                "median_decode_tok_s": round(statistics.median(rates), 2) if rates else 0.0,
                "aggregate_decode_tok_s": round(1000.0 * tot_tok / tot_ms, 2) if tot_ms else 0.0,
                "total_tokens": tot_tok,
            }
            report["results"].append(summary)
            print(json.dumps(summary, ensure_ascii=False), flush=True)

    # 4. ~28K Long-Context Reuse + Keep-Cache Regrow + Exact Decode
    if not args.skip_long:
        nonce = f"{run_id}-long-exact"
        ctx_text = make_synthetic_context(args.long_scale, nonce, block_offset=500000)
        user_msg = (
            f"{ctx_text}\n\n"
            "Instruction: Confirm you read the synthetic log table above by replying with the single word OK."
        )
        p1 = {
            "model": exact_model,
            "messages": [{"role": "user", "content": user_msg}],
            "max_tokens": 1,
            "temperature": 0,
            "seed": 42,
            "reasoning_effort": "none",
            "strata_tune": {"route_bias": 0.0, "route_bias_file": 0.0},
        }
        r1, w1, _ = post_chat(args.url, p1, timeout=1800)
        tm1 = r1["timings"]
        row1 = {
            "phase": "long_exact_prefill",
            "prompt_n": tm1.get("prompt_n"),
            "prompt_s": round(tm1.get("prompt_ms", 0.0) / 1000.0, 3),
            "prefill_tok_s": round(tm1.get("prompt_per_second", 0.0), 2),
            "wall_s": round(w1, 3),
        }
        report["results"].append(row1)
        print(json.dumps(row1, ensure_ascii=False), flush=True)

        follow_ctx = make_synthetic_context(750, nonce + "-turn2", block_offset=950000)
        msgs2 = [
            {"role": "user", "content": user_msg},
            {"role": "assistant", "content": "OK"},
            {
                "role": "user",
                "content": f"{follow_ctx}\n\nNow write a complete, well-typed Python script that parses these log entries, "
                "computes p50/p95/p99 latency per subsystem and shard, detects anomalies, and prints a summary table.",
            },
        ]
        p2 = {
            "model": exact_model,
            "messages": msgs2,
            "max_tokens": 256,
            "temperature": 0,
            "seed": 42,
            "reasoning_effort": "none",
            "strata_tune": {"route_bias": 0.0, "route_bias_file": 0.0},
        }
        r2, w2, ttft2 = post_chat(args.url, p2, timeout=1800)
        tm2 = r2["timings"]
        d2_n = tm2.get("predicted_n", 0)
        d2_ms = tm2.get("predicted_ms", 0.0)
        row2 = {
            "phase": "long_exact_cached_turn_decode",
            "reused_cache_n": tm2.get("cache_n"),
            "new_prompt_n": tm2.get("prompt_n"),
            "turn_prefill_s": round(tm2.get("prompt_ms", 0.0) / 1000.0, 3),
            "ttft_s": round(ttft2, 3),
            "predicted_n": d2_n,
            "predicted_ms": round(d2_ms, 1),
            "long_exact_decode_tok_s": round(1000.0 * d2_n / d2_ms, 2) if d2_ms else 0.0,
            "wall_s": round(w2, 3),
            "sha256": r2["sha256"],
        }
        report["results"].append(row2)
        print(json.dumps(row2, ensure_ascii=False), flush=True)

    if args.out:
        out_p = Path(args.out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
