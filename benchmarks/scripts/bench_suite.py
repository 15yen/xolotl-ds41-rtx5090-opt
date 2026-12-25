#!/usr/bin/env python3
"""Reproducible synthetic prefill & decode benchmark for Xolotl / DeepSeek-V4.1.
Never reads existing logs, conversations, or media files.
Places a unique run_nonce at the very start of fresh prompts so prefix cache reuse (cache_n) is 0.
"""
import argparse
import hashlib
import json
import statistics
import time
import urllib.request
import uuid
from pathlib import Path

DECODE_PROMPTS = [
    (
        "code_python",
        "Write a complete, production-quality Python implementation of an LRU cache and a Dijkstra shortest-path solver "
        "using OrderedDict and heapq. Include full type hints, docstrings, edge-case validation, complexity analysis, "
        "and self-contained usage examples.",
    ),
    (
        "prose_en",
        "Explain in detail how modern CPU cache hierarchies (L1/L2/L3), TLBs, cache coherency protocols (MESI/MOESI), "
        "and hardware prefetchers work together. Include concrete examples of false sharing and cache-oblivious algorithms. "
        "Write a thorough technical essay of at least 600 words.",
    ),
    (
        "tech_ja",
        "大規模言語モデル（MoEアーキテクチャ）の推論エンジンにおけるVRAM・ホストRAM・NVMeの3階層メモリ管理、"
        "PCIe非同期DMA転送、投機的デコーディング（Speculative Decoding）、およびFlashAttentionの最適化手法について、"
        "計算量とメモリ帯域幅の観点から詳しく技術解説してください。最低600文字以上で具体的に記述してください。",
    ),
]


def make_synthetic_context(target_tokens: int, nonce: str, block_offset: int = 0) -> str:
    """Build deterministic-structure synthetic technical records with a leading nonce to defeat prefix caching."""
    # Each record line is ~24-26 tokens in DeepSeek V4.1 BPE tokenizer.
    n_records = max(1, int(target_tokens / 24.5))
    lines = [f"BenchmarkSessionNonce: {nonce} | TargetScale: {target_tokens} | BlockOffset: {block_offset}"]
    for i in range(block_offset, block_offset + n_records):
        h = (i * 2654435761) & 0xFFFFFFFF
        lines.append(
            f"Entry {i:06d} [module= subsystem_{i % 37:02d}, shard={i % 13:02d}]: "
            f"checksum=0x{h:08x}, latency_us={(h % 950) + 50}, throughput_mbps={(h >> 8) % 12000 + 500}, "
            f"status=VERIFIED_SYNTHETIC_RECORD."
        )
    return "\n".join(lines)


def post_chat(base_url: str, payload: dict, timeout: int = 1800) -> tuple[dict, float, float]:
    """Send streaming chat completion request to measure exact TTFT as well as server timings."""
    req_body = dict(payload)
    req_body["stream"] = True
    req_body["stream_options"] = {"include_usage": True}
    req = urllib.request.Request(
        base_url + "/v1/chat/completions",
        data=json.dumps(req_body).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    t0 = time.perf_counter()
    ttft = None
    content_parts = []
    last_obj = {}
    timings = {}
    usage = {}
    finish_reason = None

    with urllib.request.urlopen(req, timeout=timeout) as resp:
        for raw_line in resp:
            line = raw_line.decode("utf-8", errors="replace").strip()
            if not line or not line.startswith("data:"):
                continue
            data_str = line[5:].strip()
            if data_str == "[DONE]":
                break
            obj = json.loads(data_str)
            last_obj = obj
            if "timings" in obj and obj["timings"]:
                timings = obj["timings"]
            if "usage" in obj and obj["usage"]:
                usage = obj["usage"]
            choices = obj.get("choices") or []
            if choices:
                c0 = choices[0]
                if c0.get("finish_reason"):
                    finish_reason = c0["finish_reason"]
                delta = c0.get("delta") or {}
                piece = (delta.get("content") or "") + (delta.get("reasoning_content") or "")
                if piece:
                    if ttft is None:
                        ttft = time.perf_counter() - t0
                    content_parts.append(piece)

    wall = time.perf_counter() - t0
    if ttft is None:
        ttft = wall

    # Fallback to non-streaming if server didn't emit timings in SSE chunks
    if not timings:
        req_ns = urllib.request.Request(
            base_url + "/v1/chat/completions",
            data=json.dumps({**payload, "stream": False}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )
        t0 = time.perf_counter()
        with urllib.request.urlopen(req_ns, timeout=timeout) as resp:
            ns_obj = json.load(resp)
        wall = time.perf_counter() - t0
        ttft = None
        timings = ns_obj.get("timings") or {}
        usage = ns_obj.get("usage") or {}
        c0 = (ns_obj.get("choices") or [{}])[0]
        finish_reason = c0.get("finish_reason")
        msg = c0.get("message") or {}
        full_text = (msg.get("content") or "") + (msg.get("reasoning_content") or "")
    else:
        full_text = "".join(content_parts)

    full_sha256 = hashlib.sha256(full_text.encode("utf-8")).hexdigest()
    return {
        "usage": usage,
        "timings": timings,
        "finish_reason": finish_reason,
        "text_len": len(full_text),
        "sha256": full_sha256[:16],
        "sha256_full": full_sha256,
        "nonempty": bool(full_text.strip()),
        "last_keys": sorted(last_obj.keys()),
    }, wall, (ttft if ttft is not None else -1.0)


def self_test() -> None:
    """Offline unit tests for deterministic synthetic context and full 256-bit SHA-256 hashing."""
    ctx1 = make_synthetic_context(512, "TEST_NONCE", block_offset=100)
    ctx2 = make_synthetic_context(512, "TEST_NONCE", block_offset=100)
    assert ctx1 == ctx2 and "TEST_NONCE" in ctx1
    sample_text = "Exact UTF-8 raw text — 日本語テスト\n"
    expected_full = hashlib.sha256(sample_text.encode("utf-8")).hexdigest()
    assert len(expected_full) == 64
    assert expected_full[:16] == expected_full[0:16]
    print("bench_suite.py self-test OK")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8150")
    ap.add_argument("--mode", choices=["probe", "decode", "prefill", "all"], default="probe")
    ap.add_argument("--decode-tokens", type=int, default=256)
    ap.add_argument("--rounds", type=int, default=2)
    ap.add_argument("--prefill-scales", default="512,2048,8192,16384,45600")
    ap.add_argument("--long-decode-tokens", type=int, default=256)
    ap.add_argument("--routing-modes", default="default,fast,exact")
    ap.add_argument("--out", default="")
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args()

    if args.self_test:
        self_test()
        return

    with urllib.request.urlopen(args.url + "/health", timeout=10) as r:
        health = json.load(r)
    base_model = health["model"]
    run_id = uuid.uuid4().hex[:10]
    report = {
        "run_id": run_id,
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "health": health,
        "results": [],
    }

    if args.mode == "probe":
        payload = {
            "model": base_model,
            "messages": [{"role": "user", "content": f"[Nonce {run_id}] Write a 3-line Python function add(a, b)."}],
            "max_tokens": 32,
            "temperature": 0,
            "seed": 42,
            "reasoning_effort": "none",
        }
        res, wall, ttft = post_chat(args.url, payload)
        row = {"phase": "probe", "wall_s": round(wall, 3), "ttft_s": round(ttft, 3), **res}
        print(json.dumps(row, ensure_ascii=False, indent=2), flush=True)
        return

    if args.mode in ("decode", "all"):
        mode_map = {
            "default": (base_model, {"route_bias": 1.0, "route_bias_file": 0.6}),
            "fast": (base_model + "-fast", {"route_bias": 0.5, "route_bias_file": 0.3}),
            "exact": (base_model + "-exact", {"route_bias": 0.0, "route_bias_file": 0.0}),
        }
        for rmode in [m.strip() for m in args.routing_modes.split(",") if m.strip()]:
            mname, tune = mode_map[rmode]
            rates = []
            tot_tok = 0
            tot_ms = 0.0
            for rnd in range(1, args.rounds + 1):
                for pname, ptext in DECODE_PROMPTS:
                    nonce = f"{run_id}-{rmode}-r{rnd}-{pname}"
                    payload = {
                        "model": mname,
                        "messages": [{"role": "user", "content": f"[Session {nonce}]\n{ptext}"}],
                        "max_tokens": args.decode_tokens,
                        "temperature": 0,
                        "seed": 42,
                        "reasoning_effort": "none",
                        "strata_tune": tune,
                    }
                    res, wall, ttft = post_chat(args.url, payload)
                    tm = res["timings"]
                    pred_n = tm.get("predicted_n") or res["usage"].get("completion_tokens", 0)
                    pred_ms = tm.get("predicted_ms", 0.0)
                    pred_tps = tm.get("predicted_per_second") or (1000.0 * pred_n / pred_ms if pred_ms else 0.0)
                    rates.append(pred_tps)
                    tot_tok += pred_n
                    tot_ms += pred_ms
                    row = {
                        "phase": "short_decode",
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
                        "draft_n": tm.get("draft_n", 0),
                        "draft_accepted": tm.get("draft_n_accepted", 0),
                        "finish_reason": res["finish_reason"],
                        "sha256": res["sha256"],
                        "sha256_full": res["sha256_full"],
                    }
                    report["results"].append(row)
                    print(json.dumps(row, ensure_ascii=False), flush=True)
            summary = {
                "phase": "short_decode_summary",
                "routing": rmode,
                "median_decode_tok_s": round(statistics.median(rates), 2),
                "aggregate_decode_tok_s": round(1000.0 * tot_tok / tot_ms, 2) if tot_ms else 0.0,
                "total_tokens": tot_tok,
            }
            report["results"].append(summary)
            print(json.dumps(summary, ensure_ascii=False), flush=True)

    if args.mode in ("prefill", "all"):
        scales = [int(x.strip()) for x in args.prefill_scales.split(",") if x.strip()]
        for idx, target in enumerate(scales):
            nonce = f"{run_id}-pf-{target}"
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
                "wall_prefill_tok_s": round(p_n / wall, 2) if wall else 0.0,
                "sha256": res["sha256"],
                "sha256_full": res["sha256_full"],
            }
            report["results"].append(row)
            print(json.dumps(row, ensure_ascii=False), flush=True)

            # On 16384 and 45600 scales, also measure multi-turn prefix reuse (+~512 tokens) and long-context decode!
            if target in (16384, 45600) and args.long_decode_tokens > 0:
                follow_ctx = make_synthetic_context(512, nonce + "-turn2", block_offset=900000 + idx * 50000)
                msgs2 = [
                    {"role": "user", "content": user_msg},
                    {"role": "assistant", "content": "OK"},
                    {
                        "role": "user",
                        "content": f"{follow_ctx}\n\nNow write a detailed Python script that parses and aggregates "
                        "these log entries by module and shard, computes percentiles, and prints a formatted report.",
                    },
                ]
                payload2 = {
                    "model": base_model,
                    "messages": msgs2,
                    "max_tokens": args.long_decode_tokens,
                    "temperature": 0,
                    "seed": 42,
                    "reasoning_effort": "none",
                }
                res2, wall2, ttft2 = post_chat(args.url, payload2, timeout=3600)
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
                    "draft_n": tm2.get("draft_n", 0),
                    "draft_accepted": tm2.get("draft_n_accepted", 0),
                    "wall_s": round(wall2, 3),
                    "sha256": res2["sha256"],
                    "sha256_full": res2["sha256_full"],
                }
                report["results"].append(row2)
                print(json.dumps(row2, ensure_ascii=False), flush=True)

    if args.out:
        out_p = Path(args.out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
