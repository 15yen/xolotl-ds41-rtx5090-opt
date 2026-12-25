#!/usr/bin/env python3
"""Phase 2 Prefill Optimization A/B Benchmark & Bit-Exact Determinism Suite.
Never accesses logs, user conversations, or media files.
Covers:
  1. Bit-exact greedy output check on `-exact` (temperature=0, seed=42).
  2. Fresh prefill across 1.1K, 4.3K, 17.3K, 34.5K, and 96.1K tokens (cache_n = 0).
  3. Everyday multi-turn incremental prefill on top of 96.1K cached context:
     - Short turn (+~105 tokens: tests 80..144 batch threshold)
     - Medium turn (+~580 tokens: tests keep-cache + PCIe RAM regrow)
     - Tool-output turn (+~1,550 tokens: tests multi-span async upload + keep-cache)
  4. Short decode spot-check across default (1.0/0.6) and exact (0.0/0.0) to verify no decode regression.
"""
import argparse
import hashlib
import json
import sys
import time
import urllib.request
import uuid
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from bench_suite import DECODE_PROMPTS, make_synthetic_context, post_chat  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8150")
    ap.add_argument("--prefill-scales", default="512,2048,8192,16384,45600")
    ap.add_argument("--turn-scales", default="45,250,680")
    ap.add_argument("--skip-decode", action="store_true")
    ap.add_argument("--out", default="benchmarks/results/opt_v2_prefill.json")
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

    # 1. Deterministic quality & exactness check (> 1,024 tokens so multi-span async_spans is exercised on `-exact`)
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
    det_res, det_wall, det_ttft = post_chat(args.url, det_payload, timeout=600)
    det_row = {
        "phase": "exact_determinism_check",
        "prompt_n": det_res["timings"].get("prompt_n"),
        "cache_n": det_res["timings"].get("cache_n"),
        "prompt_s": round(det_res["timings"].get("prompt_ms", 0.0) / 1000.0, 3),
        "predicted_n": det_res["timings"].get("predicted_n"),
        "decode_tok_s": round(det_res["timings"].get("predicted_per_second", 0.0), 2),
        "sha256": det_res["sha256"],
        "wall_s": round(det_wall, 3),
    }
    report["results"].append(det_row)
    print(json.dumps(det_row, ensure_ascii=False), flush=True)

    # 2. Fresh prefill across scales + multi-turn incremental prefill chain on largest scale
    scales = [int(x.strip()) for x in args.prefill_scales.split(",") if x.strip()]
    turn_scales = [int(x.strip()) for x in args.turn_scales.split(",") if x.strip()]
    max_scale = max(scales) if scales else 0

    for idx, target in enumerate(scales):
        nonce = f"{run_id}-pf2-{target}"
        ctx_text = make_synthetic_context(target, nonce, block_offset=idx * 100000)
        user_msg = (
            f"{ctx_text}\n\n"
            "Instruction: Confirm you read the synthetic log table above by replying with the single word OK."
        )
        payload = {
            "model": base_model,
            "messages": [{"role": "user", "content": user_msg}],
            "max_tokens": 1,
            "temperature": 0,
            "seed": 42,
            "reasoning_effort": "none",
        }
        res, wall, ttft = post_chat(args.url, payload, timeout=3600)
        tm = res["timings"]
        p_n = tm.get("prompt_n") or res["usage"].get("prompt_tokens", 0)
        p_ms = tm.get("prompt_ms", 0.0)
        p_tps = tm.get("prompt_per_second") or (1000.0 * p_n / p_ms if p_ms else 0.0)
        row = {
            "phase": "fresh_prefill",
            "target_scale": target,
            "prompt_n": p_n,
            "cache_n": tm.get("cache_n"),
            "prompt_s": round(p_ms / 1000.0, 3),
            "wall_s": round(wall, 3),
            "ttft_s": round(ttft, 3),
            "prefill_tok_s": round(p_tps, 2),
            "sha256": res["sha256"],
        }
        report["results"].append(row)
        print(json.dumps(row, ensure_ascii=False), flush=True)

        # Compatibility cached turn (+~1,120 tokens + 256 decode) on 16384 and 45600 scales (matches bench_suite.py!)
        if target in (16384, max_scale):
            follow_ctx = make_synthetic_context(512, nonce + "-turn2", block_offset=900000 + idx * 50000)
            msgs_compat = [
                {"role": "user", "content": user_msg},
                {"role": "assistant", "content": "OK"},
                {
                    "role": "user",
                    "content": f"{follow_ctx}\n\nNow write a detailed Python script that parses and aggregates "
                    "these log entries by module and shard, computes percentiles, and prints a formatted report.",
                },
            ]
            res2, wall2, ttft2 = post_chat(
                args.url,
                {
                    "model": base_model,
                    "messages": msgs_compat,
                    "max_tokens": 256,
                    "temperature": 0,
                    "seed": 42,
                    "reasoning_effort": "none",
                },
                timeout=3600,
            )
            tm2 = res2["timings"]
            p2_n = tm2.get("prompt_n", 0)
            p2_ms = tm2.get("prompt_ms", 0.0)
            d2_n = tm2.get("predicted_n", 0)
            d2_ms = tm2.get("predicted_ms", 0.0)
            row2 = {
                "phase": "cached_turn_and_long_decode",
                "base_scale": target,
                "context_reused_cache_n": tm2.get("cache_n"),
                "turn_new_prompt_n": p2_n,
                "turn_prefill_s": round(p2_ms / 1000.0, 3),
                "turn_prefill_tok_s": round(1000.0 * p2_n / p2_ms, 2) if p2_ms else 0.0,
                "ttft_s": round(ttft2, 3),
                "predicted_n": d2_n,
                "long_decode_tok_s": round(1000.0 * d2_n / d2_ms, 2) if d2_ms else 0.0,
                "wall_s": round(wall2, 3),
            }
            report["results"].append(row2)
            print(json.dumps(row2, ensure_ascii=False), flush=True)

        # Chained realistic agent incremental turns (+~105, +~580, +~1,550 new tokens) on top of the largest context
        if target == max_scale and turn_scales:
            chain_msgs = [
                {"role": "user", "content": user_msg},
                {"role": "assistant", "content": "OK"},
            ]
            for tidx, tscale in enumerate(turn_scales):
                t_ctx = make_synthetic_context(tscale, f"{nonce}-inc{tidx}", block_offset=1200000 + tidx * 10000)
                chain_msgs.append(
                    {
                        "role": "user",
                        "content": f"{t_ctx}\nAcknowledge receipt of incremental batch {tidx} with OK.",
                    }
                )
                tres, twall, tttft = post_chat(
                    args.url,
                    {
                        "model": base_model,
                        "messages": chain_msgs,
                        "max_tokens": 1,
                        "temperature": 0,
                        "seed": 42,
                        "reasoning_effort": "none",
                    },
                    timeout=3600,
                )
                ttm = tres["timings"]
                tp_n = ttm.get("prompt_n", 0)
                tp_ms = ttm.get("prompt_ms", 0.0)
                trow = {
                    "phase": "incremental_agent_turn",
                    "turn_index": tidx + 1,
                    "reused_cache_n": ttm.get("cache_n"),
                    "new_tokens": tp_n,
                    "turn_prefill_s": round(tp_ms / 1000.0, 3),
                    "turn_prefill_tok_s": round(1000.0 * tp_n / tp_ms, 2) if tp_ms else 0.0,
                    "ttft_s": round(tttft, 3),
                    "wall_s": round(twall, 3),
                }
                report["results"].append(trow)
                print(json.dumps(trow, ensure_ascii=False), flush=True)
                chain_msgs.append({"role": "assistant", "content": "OK"})

    # 3. Quick decode sanity check (default + exact)
    if not args.skip_decode:
        for rmode, suffix, tune in [
            ("default", "", {"route_bias": 1.0, "route_bias_file": 0.6}),
            ("exact", "-exact", {"route_bias": 0.0, "route_bias_file": 0.0}),
        ]:
            pname, ptext = DECODE_PROMPTS[0]
            dres, dwall, dttft = post_chat(
                args.url,
                {
                    "model": base_model + suffix,
                    "messages": [{"role": "user", "content": f"[Session {run_id}-dec-{rmode}]\n{ptext}"}],
                    "max_tokens": 256,
                    "temperature": 0,
                    "seed": 42,
                    "reasoning_effort": "none",
                    "strata_tune": tune,
                },
                timeout=600,
            )
            dtm = dres["timings"]
            drow = {
                "phase": "decode_sanity_check",
                "routing": rmode,
                "prompt_ms": round(dtm.get("prompt_ms", 0.0), 1),
                "predicted_n": dtm.get("predicted_n"),
                "decode_tok_s": round(dtm.get("predicted_per_second", 0.0), 2),
                "wall_s": round(dwall, 3),
            }
            report["results"].append(drow)
            print(json.dumps(drow, ensure_ascii=False), flush=True)

    if args.out:
        out_p = Path(args.out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
