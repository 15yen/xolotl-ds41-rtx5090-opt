#!/usr/bin/env python3
"""Offline Perplexity (PPL) & KL-Divergence / Top-1 Agreement Comparison Tool for ds41_generate.

Works with raw outputs produced by:
  ds41_generate -m MODEL.gguf --ids-file prompt.i32 -n 1 --ppl --dump-logits out.logits \
      --route-bias 0 --route-bias-file 0 --no-enc-skip

Features:
  - parse-ppl: parse `ds41_generate --ppl` stdout text (`PPL X  mean NLL Y over N tokens, top-1 Z`)
  - compare: compare two (or more vs reference) float32 `[n_tokens, n_vocab]` logits dumps produced by
             `--dump-logits`, reporting mean/median/p95/p99/max KL(ref || cand), JS divergence,
             Top-1 agreement, and optional PPL of each when `--ids prompt.i32` is provided.
  - cmd: print ready-to-run `ds41_generate` commands for the fixed corpus (does NOT start ds41_generate).
  - self-test: generate synthetic float32 logits + sample `--ppl` log in a temp dir and verify all metrics.

NOTE: This script never starts or stops the serving process on port 8150.
"""
import argparse
import json
import re
import sys
import tempfile
from pathlib import Path

import numpy as np

DEFAULT_VOCAB = 129280
PPL_RE = re.compile(
    r"PPL\s+([0-9]+(?:\.[0-9]+)?)\s+mean NLL\s+([0-9]+(?:\.[0-9]+)?)\s+over\s+(\d+)\s+tokens,\s+top-1\s+([0-9]+(?:\.[0-9]+)?)"
)


def parse_ppl_output(text: str) -> dict:
    """Parse stdout/stderr emitted by `ds41_generate --ppl`."""
    matches = list(PPL_RE.finditer(text))
    if not matches:
        raise ValueError("No `PPL ... mean NLL ... over N tokens, top-1 ...` line found")
    m = matches[-1]
    return {
        "ppl": float(m.group(1)),
        "mean_nll": float(m.group(2)),
        "n_tokens": int(m.group(3)),
        "top1": float(m.group(4)),
    }


def _log_softmax(x: np.ndarray) -> np.ndarray:
    m = x.max(axis=1, keepdims=True)
    z = x - m
    return z - np.log(np.exp(z).sum(axis=1, keepdims=True))


def compare_logits_files(
    ref_path: str | Path,
    cand_path: str | Path,
    vocab: int = DEFAULT_VOCAB,
    ids_path: str | Path | None = None,
    chunk: int = 128,
) -> dict:
    """Stream-compare two `ds41_generate --dump-logits` float32 files [n_tokens, vocab]."""
    ref_p = Path(ref_path)
    cand_p = Path(cand_path)
    elem_bytes = 4
    ref_size = ref_p.stat().st_size
    cand_size = cand_p.stat().st_size
    if ref_size % (vocab * elem_bytes) != 0:
        raise ValueError(f"{ref_p} size {ref_size} is not divisible by vocab*4 ({vocab * elem_bytes})")
    if cand_size % (vocab * elem_bytes) != 0:
        raise ValueError(f"{cand_p} size {cand_size} is not divisible by vocab*4 ({vocab * elem_bytes})")

    ref_rows = ref_size // (vocab * elem_bytes)
    cand_rows = cand_size // (vocab * elem_bytes)
    n = min(ref_rows, cand_rows)
    if n == 0:
        raise ValueError("Empty logits dump")

    A = np.memmap(ref_p, dtype=np.float32, mode="r", shape=(ref_rows, vocab))
    B = np.memmap(cand_p, dtype=np.float32, mode="r", shape=(cand_rows, vocab))
    ids = np.fromfile(ids_path, dtype=np.int32) if ids_path else None

    kls = []
    kls_rev = []
    top1_agree = 0
    nll_a = []
    nll_b = []

    for r0 in range(0, n, chunk):
        r1 = min(n, r0 + chunk)
        la = _log_softmax(np.asarray(A[r0:r1], dtype=np.float64))
        lb = _log_softmax(np.asarray(B[r0:r1], dtype=np.float64))
        pa = np.exp(la)
        pb = np.exp(lb)
        kls.append((pa * (la - lb)).sum(axis=1))
        kls_rev.append((pb * (lb - la)).sum(axis=1))
        top1_agree += int((la.argmax(axis=1) == lb.argmax(axis=1)).sum())
        if ids is not None:
            for t in range(r0, r1):
                if t + 1 < len(ids):
                    tid = int(ids[t + 1])
                    if 0 <= tid < vocab:
                        nll_a.append(-float(la[t - r0, tid]))
                        nll_b.append(-float(lb[t - r0, tid]))

    kl = np.concatenate(kls)
    kl_rev = np.concatenate(kls_rev)
    res = {
        "ref_file": str(ref_p),
        "cand_file": str(cand_p),
        "rows_compared": n,
        "vocab": vocab,
        "kl_mean": float(kl.mean()),
        "kl_median": float(np.median(kl)),
        "kl_p95": float(np.quantile(kl, 0.95)),
        "kl_p99": float(np.quantile(kl, 0.99)),
        "kl_max": float(kl.max()),
        "kl_rev_mean": float(kl_rev.mean()),
        "top1_agreement": float(top1_agree / n),
    }
    if ids is not None and nll_a:
        res["ppl_ref"] = float(np.exp(np.mean(nll_a)))
        res["ppl_cand"] = float(np.exp(np.mean(nll_b)))
        res["mean_nll_ref"] = float(np.mean(nll_a))
        res["mean_nll_cand"] = float(np.mean(nll_b))
        res["ppl_tokens"] = len(nll_a)
    return res


def format_compare_table(rows: list[dict]) -> str:
    lines = [
        "| Candidate | Rows | KL mean | KL p99 | KL max | Top-1 agree | PPL (ref) | PPL (cand) |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for r in rows:
        pr = f"{r['ppl_ref']:.4f}" if "ppl_ref" in r else "-"
        pc = f"{r['ppl_cand']:.4f}" if "ppl_cand" in r else "-"
        lines.append(
            f"| `{Path(r['cand_file']).name}` | {r['rows_compared']} | {r['kl_mean']:.3e} | "
            f"{r['kl_p99']:.3e} | {r['kl_max']:.3e} | {r['top1_agreement']:.4f} | {pr} | {pc} |"
        )
    return "\n".join(lines)


def self_test() -> None:
    sample = (
        "prompt: 1200 tokens in 1.23 s\n"
        "PPL 2.3812  mean NLL 0.8676 over 1199 tokens, top-1 0.742\n"
    )
    parsed = parse_ppl_output(sample)
    assert abs(parsed["ppl"] - 2.3812) < 1e-6
    assert abs(parsed["mean_nll"] - 0.8676) < 1e-6
    assert parsed["n_tokens"] == 1199
    assert abs(parsed["top1"] - 0.742) < 1e-6

    rng = np.random.default_rng(42)
    n, v = 64, 256
    base = rng.normal(0.0, 2.0, size=(n, v)).astype(np.float32)
    same = base.copy()
    noisy = (base + rng.normal(0.0, 0.25, size=(n, v))).astype(np.float32)
    ids = rng.integers(0, v, size=n, dtype=np.int32)

    with tempfile.TemporaryDirectory(prefix="ppl_kl_test_") as td:
        p_ref = Path(td) / "ref.logits"
        p_same = Path(td) / "same.logits"
        p_noisy = Path(td) / "noisy.logits"
        p_ids = Path(td) / "prompt.i32"
        base.tofile(p_ref)
        same.tofile(p_same)
        noisy.tofile(p_noisy)
        ids.tofile(p_ids)

        r_same = compare_logits_files(p_ref, p_same, vocab=v, ids_path=p_ids, chunk=16)
        assert r_same["kl_mean"] < 1e-12
        assert r_same["top1_agreement"] == 1.0
        assert abs(r_same["ppl_ref"] - r_same["ppl_cand"]) < 1e-10

        r_noisy = compare_logits_files(p_ref, p_noisy, vocab=v, ids_path=p_ids, chunk=16)
        assert r_noisy["kl_mean"] > 0.0 and r_noisy["kl_p99"] >= r_noisy["kl_mean"]
        assert 0.0 <= r_noisy["top1_agreement"] <= 1.0
        print(format_compare_table([r_same, r_noisy]))

    print("run_ppl_kl.py self-test OK")


def main():
    ap = argparse.ArgumentParser(description="Offline PPL / KL-divergence comparison helper for ds41_generate")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_parse = sub.add_parser("parse-ppl", help="Parse ds41_generate --ppl stdout from file or stdin")
    p_parse.add_argument("log", nargs="?", default="-")

    p_cmp = sub.add_parser("compare", help="Compare one or more --dump-logits files against reference")
    p_cmp.add_argument("ref", help="Reference .logits file (f32 [n_tokens, vocab])")
    p_cmp.add_argument("cands", nargs="+", help="Candidate .logits file(s)")
    p_cmp.add_argument("--ids", default=None, help="Optional prompt.i32 file to compute exact PPL")
    p_cmp.add_argument("--vocab", type=int, default=DEFAULT_VOCAB)
    p_cmp.add_argument("--chunk", type=int, default=128)
    p_cmp.add_argument("--json-out", default=None)

    p_cmd = sub.add_parser("print-cmds", help="Print offline ds41_generate commands for next maintenance window")
    p_cmd.add_argument("--model", default="<MODEL.gguf>")
    p_cmd.add_argument("--ids", default="local/benchmarks/ppl_corpus/eval_mixed.i32")
    p_cmd.add_argument("--out-prefix", default="local/benchmarks/ppl_corpus/run")
    p_cmd.add_argument("--bin", default="./build-cuda/ds41_generate")

    sub.add_parser("self-test", help="Run offline unit tests on synthetic logits")

    args = ap.parse_args()
    if args.cmd == "self-test":
        self_test()
    elif args.cmd == "parse-ppl":
        text = sys.stdin.read() if args.log == "-" else Path(args.log).read_text(encoding="utf-8", errors="replace")
        print(json.dumps(parse_ppl_output(text), ensure_ascii=False, indent=2))
    elif args.cmd == "compare":
        rows = [
            compare_logits_files(args.ref, c, vocab=args.vocab, ids_path=args.ids, chunk=args.chunk)
            for c in args.cands
        ]
        print(format_compare_table(rows))
        if args.json_out:
            Path(args.json_out).write_text(json.dumps(rows, indent=2), encoding="utf-8")
            print(f"\nSaved JSON: {args.json_out}")
    elif args.cmd == "print-cmds":
        print(
            f"# Run ONLY when port 8150 server is stopped:\n"
            f"{args.bin} -m {args.model} --ids-file {args.ids} -n 1 --ppl \\\n"
            f"  --dump-logits {args.out_prefix}.logits --route-bias 0 --route-bias-file 0 --no-enc-skip \\\n"
            f"  | tee {args.out_prefix}.ppl.log\n\n"
            f"# Then compare two dumps:\n"
            f"python local/benchmarks/run_ppl_kl.py compare ref.logits cand.logits --ids {args.ids}"
        )


if __name__ == "__main__":
    main()
