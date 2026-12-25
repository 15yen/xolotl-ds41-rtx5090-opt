#!/usr/bin/env python3
"""Offline Perplexity (PPL) & KL-Divergence / Top-1 Agreement Comparison Tool for ds41_generate.

Works with raw outputs produced by:
  ds41_generate -m MODEL.gguf --ids-file prompt.i32 -n 1 --ppl --dump-logits out.logits \
      --route-bias 0 --route-bias-file 0 --no-enc-skip

Strict Validation (enabled by default):
  1. Both logits dumps must be non-empty and exact multiples of `vocab * 4` bytes (zero trailing bytes).
  2. `rows_ref == rows_cand` is required unless `--allow-row-truncation` is explicitly passed (with warning).
  3. `--tokens` (or `--ids`, or `--tokens-a` + `--tokens-b`) enforces exact token-file SHA-256 & elementwise
     equality, valid token range `[0, vocab)`, and `n_tokens == rows`.
  4. `vocab` consistency (`--vocab` vs optional `--vocab-b`) is enforced.
  5. Every element in both dumps is checked with `np.isfinite`; any `NaN` or `Inf` fails immediately
     with the exact first `(row, token_id)` coordinate.

NOTE: This script never starts or stops the serving process on port 8150.
"""
from __future__ import annotations

import argparse
import hashlib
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


def _load_and_validate_tokens(path: str | Path, vocab: int) -> tuple[np.ndarray, str]:
    tok_p = Path(path)
    if not tok_p.is_file():
        raise FileNotFoundError(f"Token file not found: {tok_p}")
    raw = tok_p.read_bytes()
    if len(raw) == 0 or len(raw) % 4 != 0:
        raise ValueError(
            f"Token file {tok_p} size {len(raw)} must be positive and divisible by 4 (int32)"
        )
    sha256 = hashlib.sha256(raw).hexdigest()
    ids = np.frombuffer(raw, dtype="<i4").copy()
    bad_range = np.flatnonzero((ids < 0) | (ids >= vocab))
    if bad_range.size > 0:
        idx = int(bad_range[0])
        raise ValueError(
            f"Token ID out of vocab range [0, {vocab}) in {tok_p} at index {idx}: token_id={int(ids[idx])}"
        )
    return ids, sha256


def _assert_chunk_finite(chunk: np.ndarray, row_offset: int, label: str, path: Path) -> None:
    if np.all(np.isfinite(chunk)):
        return
    bad_idx = int(np.flatnonzero(~np.isfinite(chunk))[0])
    local_r, col = divmod(bad_idx, chunk.shape[1])
    val = float(chunk[local_r, col])
    kind = "NaN" if np.isnan(val) else ("+Inf" if val > 0 else "-Inf")
    raise ValueError(
        f"Non-finite logit ({kind}) detected in {label} ({path}) at (row={row_offset + local_r}, token_id={col})"
    )


def compare_logits_files(
    ref_path: str | Path,
    cand_path: str | Path,
    vocab: int = DEFAULT_VOCAB,
    ids_path: str | Path | None = None,
    chunk: int = 128,
    *,
    tokens_a_path: str | Path | None = None,
    tokens_b_path: str | Path | None = None,
    vocab_b: int | None = None,
    allow_row_truncation: bool = False,
) -> dict:
    """Stream-compare two `ds41_generate --dump-logits` float32 files `[n_tokens, vocab]` with strict validation."""
    if vocab <= 0:
        raise ValueError(f"vocab must be > 0, got {vocab}")
    if vocab_b is not None and vocab_b != vocab:
        raise ValueError(f"Vocab size mismatch: ref vocab={vocab} vs cand vocab={vocab_b}")
    if chunk <= 0:
        raise ValueError(f"chunk must be > 0, got {chunk}")

    ref_p = Path(ref_path)
    cand_p = Path(cand_path)
    if not ref_p.is_file():
        raise FileNotFoundError(f"Reference logits file not found: {ref_p}")
    if not cand_p.is_file():
        raise FileNotFoundError(f"Candidate logits file not found: {cand_p}")

    elem_bytes = 4
    row_bytes = vocab * elem_bytes
    ref_size = ref_p.stat().st_size
    cand_size = cand_p.stat().st_size

    if ref_size == 0:
        raise ValueError(f"Empty logits dump: {ref_p}")
    if cand_size == 0:
        raise ValueError(f"Empty logits dump: {cand_p}")
    if ref_size % row_bytes != 0:
        raise ValueError(
            f"{ref_p} size {ref_size} is not divisible by vocab*4 ({row_bytes}); "
            f"trailing bytes={ref_size % row_bytes}"
        )
    if cand_size % row_bytes != 0:
        raise ValueError(
            f"{cand_p} size {cand_size} is not divisible by vocab*4 ({row_bytes}); "
            f"trailing bytes={cand_size % row_bytes}"
        )

    ref_rows = ref_size // row_bytes
    cand_rows = cand_size // row_bytes
    row_truncation_applied = False
    if ref_rows != cand_rows:
        if not allow_row_truncation:
            raise ValueError(
                f"Row count mismatch: ref ({ref_p.name}) has {ref_rows} rows vs "
                f"cand ({cand_p.name}) has {cand_rows} rows. "
                "Refusing silent truncation (pass --allow-row-truncation to compare common prefix with warning)."
            )
        n = min(ref_rows, cand_rows)
        row_truncation_applied = True
        print(
            f"[run_ppl_kl] WARNING: --allow-row-truncation enabled; truncating comparison from "
            f"(ref={ref_rows}, cand={cand_rows}) to {n} rows.",
            file=sys.stderr,
            flush=True,
        )
    else:
        n = ref_rows

    # Token file validation (supports --tokens/--ids or separate --tokens-a / --tokens-b)
    tok_a_p = tokens_a_path if tokens_a_path is not None else ids_path
    tok_b_p = tokens_b_path if tokens_b_path is not None else ids_path
    ids: np.ndarray | None = None
    tokens_sha256: str | None = None

    if tok_a_p is not None and tok_b_p is not None:
        ids_a, sha_a = _load_and_validate_tokens(tok_a_p, vocab)
        ids_b, sha_b = _load_and_validate_tokens(tok_b_p, vocab)
        if sha_a != sha_b or not np.array_equal(ids_a, ids_b):
            first_diff = None
            min_len = min(len(ids_a), len(ids_b))
            diffs = np.flatnonzero(ids_a[:min_len] != ids_b[:min_len])
            if diffs.size > 0:
                idx = int(diffs[0])
                first_diff = f"first diff at index {idx}: ref={int(ids_a[idx])} vs cand={int(ids_b[idx])}"
            else:
                first_diff = f"length diff: ref={len(ids_a)} vs cand={len(ids_b)}"
            raise ValueError(
                f"Token sequence mismatch between {tok_a_p} (sha256={sha_a[:16]}...) and "
                f"{tok_b_p} (sha256={sha_b[:16]}...): {first_diff}"
            )
        ids = ids_a
        tokens_sha256 = sha_a
    elif tok_a_p is not None:
        ids, tokens_sha256 = _load_and_validate_tokens(tok_a_p, vocab)
    elif tok_b_p is not None:
        ids, tokens_sha256 = _load_and_validate_tokens(tok_b_p, vocab)

    if ids is not None:
        n_tokens = len(ids)
        if not allow_row_truncation:
            if n_tokens != ref_rows:
                raise ValueError(
                    f"Token count mismatch: token file has {n_tokens} tokens, but logits dumps have {ref_rows} rows"
                )
        else:
            if n_tokens < n:
                raise ValueError(
                    f"Token count too short even with --allow-row-truncation: {n_tokens} tokens < {n} rows"
                )

    A = np.memmap(ref_p, dtype="<f4", mode="r", shape=(ref_rows, vocab))
    B = np.memmap(cand_p, dtype="<f4", mode="r", shape=(cand_rows, vocab))

    kls = []
    kls_rev = []
    top1_agree = 0
    nll_a = []
    nll_b = []

    for r0 in range(0, n, chunk):
        r1 = min(n, r0 + chunk)
        raw_a = np.asarray(A[r0:r1], dtype=np.float32)
        raw_b = np.asarray(B[r0:r1], dtype=np.float32)
        _assert_chunk_finite(raw_a, r0, "ref", ref_p)
        _assert_chunk_finite(raw_b, r0, "cand", cand_p)

        la = _log_softmax(raw_a.astype(np.float64))
        lb = _log_softmax(raw_b.astype(np.float64))
        pa = np.exp(la)
        pb = np.exp(lb)
        kls.append((pa * (la - lb)).sum(axis=1))
        kls_rev.append((pb * (lb - la)).sum(axis=1))
        top1_agree += int((la.argmax(axis=1) == lb.argmax(axis=1)).sum())
        if ids is not None:
            for t in range(r0, r1):
                if t + 1 < len(ids):
                    tid = int(ids[t + 1])
                    nll_a.append(-float(la[t - r0, tid]))
                    nll_b.append(-float(lb[t - r0, tid]))

    kl = np.concatenate(kls)
    kl_rev = np.concatenate(kls_rev)
    res = {
        "ref_file": str(ref_p),
        "cand_file": str(cand_p),
        "ref_rows": ref_rows,
        "cand_rows": cand_rows,
        "rows_compared": n,
        "row_truncation_applied": row_truncation_applied,
        "vocab": vocab,
        "all_finite": True,
        "kl_mean": float(kl.mean()),
        "kl_median": float(np.median(kl)),
        "kl_p95": float(np.quantile(kl, 0.95)),
        "kl_p99": float(np.quantile(kl, 0.99)),
        "kl_max": float(kl.max()),
        "kl_rev_mean": float(kl_rev.mean()),
        "top1_agreement": float(top1_agree / n),
    }
    if tokens_sha256 is not None:
        res["tokens_sha256"] = tokens_sha256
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
    base = rng.normal(0.0, 2.0, size=(n, v)).astype("<f4")
    same = base.copy()
    noisy = (base + rng.normal(0.0, 0.25, size=(n, v))).astype("<f4")
    ids = rng.integers(0, v, size=n, dtype="<i4")

    with tempfile.TemporaryDirectory(prefix="ppl_kl_test_") as td:
        p_ref = Path(td) / "ref.logits"
        p_same = Path(td) / "same.logits"
        p_noisy = Path(td) / "noisy.logits"
        p_short = Path(td) / "short.logits"
        p_partial = Path(td) / "partial.logits"
        p_nan = Path(td) / "nan.logits"
        p_inf = Path(td) / "inf.logits"
        p_ids = Path(td) / "prompt.i32"
        p_ids_copy = Path(td) / "prompt_copy.i32"
        p_ids_diff = Path(td) / "prompt_diff.i32"
        p_ids_short = Path(td) / "prompt_short.i32"

        base.tofile(p_ref)
        same.tofile(p_same)
        noisy.tofile(p_noisy)
        base[:-4].tofile(p_short)
        p_partial.write_bytes(p_ref.read_bytes() + b"\x00\x01\x02")
        ids.tofile(p_ids)
        ids.tofile(p_ids_copy)
        ids_diff = ids.copy()
        ids_diff[10] = (int(ids_diff[10]) + 1) % v
        ids_diff.tofile(p_ids_diff)
        ids[:-1].tofile(p_ids_short)

        # 1. Normal exact & noisy matches
        r_same = compare_logits_files(
            p_ref, p_same, vocab=v, tokens_a_path=p_ids, tokens_b_path=p_ids_copy, chunk=16
        )
        assert r_same["kl_mean"] < 1e-12
        assert r_same["top1_agreement"] == 1.0
        assert r_same["row_truncation_applied"] is False
        assert r_same["all_finite"] is True
        assert abs(r_same["ppl_ref"] - r_same["ppl_cand"]) < 1e-10

        r_noisy = compare_logits_files(p_ref, p_noisy, vocab=v, ids_path=p_ids, chunk=16)
        assert r_noisy["kl_mean"] > 0.0 and r_noisy["kl_p99"] >= r_noisy["kl_mean"]
        assert 0.0 <= r_noisy["top1_agreement"] <= 1.0
        print(format_compare_table([r_same, r_noisy]))

        # 2. Row count mismatch rejected by default; allowed ONLY with allow_row_truncation=True
        try:
            compare_logits_files(p_ref, p_short, vocab=v, chunk=16)
            raise AssertionError("Expected ValueError on row count mismatch")
        except ValueError as e:
            assert "row count mismatch" in str(e).lower(), str(e)

        r_trunc = compare_logits_files(
            p_ref, p_short, vocab=v, ids_path=p_ids, chunk=16, allow_row_truncation=True
        )
        assert r_trunc["rows_compared"] == n - 4 and r_trunc["row_truncation_applied"] is True

        # 3. Trailing partial bytes rejected immediately
        try:
            compare_logits_files(p_ref, p_partial, vocab=v, chunk=16)
            raise AssertionError("Expected ValueError on trailing partial bytes")
        except ValueError as e:
            assert "not divisible" in str(e).lower(), str(e)

        # 4a. Token sequence mismatch between tokens_a and tokens_b rejected
        try:
            compare_logits_files(p_ref, p_same, vocab=v, tokens_a_path=p_ids, tokens_b_path=p_ids_diff, chunk=16)
            raise AssertionError("Expected ValueError on token sequence mismatch")
        except ValueError as e:
            assert "token sequence mismatch" in str(e).lower(), str(e)

        # 4b. Token count != rows rejected
        try:
            compare_logits_files(p_ref, p_same, vocab=v, ids_path=p_ids_short, chunk=16)
            raise AssertionError("Expected ValueError on token count mismatch")
        except ValueError as e:
            assert "token count mismatch" in str(e).lower(), str(e)

        # 4c. Vocab mismatch rejected
        try:
            compare_logits_files(p_ref, p_same, vocab=v, vocab_b=v + 1, chunk=16)
            raise AssertionError("Expected ValueError on vocab mismatch")
        except ValueError as e:
            assert "vocab size mismatch" in str(e).lower(), str(e)

        # 5a. NaN contamination caught with exact (row, token_id)
        nan_arr = base.copy()
        nan_arr[19, 77] = np.float32(np.nan)
        nan_arr.tofile(p_nan)
        try:
            compare_logits_files(p_ref, p_nan, vocab=v, ids_path=p_ids, chunk=16)
            raise AssertionError("Expected ValueError on NaN contamination")
        except ValueError as e:
            assert "row=19" in str(e) and "token_id=77" in str(e) and "NaN" in str(e), str(e)

        # 5b. Inf contamination caught with exact (row, token_id)
        inf_arr = base.copy()
        inf_arr[33, 5] = np.float32(np.inf)
        inf_arr.tofile(p_inf)
        try:
            compare_logits_files(p_inf, p_same, vocab=v, ids_path=p_ids, chunk=16)
            raise AssertionError("Expected ValueError on Inf contamination")
        except ValueError as e:
            assert "row=33" in str(e) and "token_id=5" in str(e) and "Inf" in str(e), str(e)

    print("run_ppl_kl.py self-test OK (normal, row mismatch, partial bytes, token mismatch, vocab mismatch, NaN/Inf verified)")


def main() -> None:
    ap = argparse.ArgumentParser(description="Offline PPL / KL-divergence comparison helper for ds41_generate")
    ap.add_argument("--self-test", action="store_true", help="Run offline unit tests on synthetic logits")
    sub = ap.add_subparsers(dest="cmd", required=False)

    p_parse = sub.add_parser("parse-ppl", help="Parse ds41_generate --ppl stdout from file or stdin")
    p_parse.add_argument("log", nargs="?", default="-")

    p_cmp = sub.add_parser("compare", help="Compare one or more --dump-logits files against reference")
    p_cmp.add_argument("ref", help="Reference .logits file (f32 [n_tokens, vocab])")
    p_cmp.add_argument("cands", nargs="+", help="Candidate .logits file(s)")
    p_cmp.add_argument("--tokens", "--ids", dest="tokens", default=None, help="Shared prompt.i32 token file (enforces n_tokens == rows)")
    p_cmp.add_argument("--tokens-a", default=None, help="Reference prompt.i32 token file (verified byte-identical to --tokens-b)")
    p_cmp.add_argument("--tokens-b", default=None, help="Candidate prompt.i32 token file (verified byte-identical to --tokens-a)")
    p_cmp.add_argument("--vocab", type=int, default=DEFAULT_VOCAB)
    p_cmp.add_argument("--vocab-b", type=int, default=None, help="Optional candidate vocab size (must match --vocab)")
    p_cmp.add_argument("--chunk", type=int, default=128)
    p_cmp.add_argument(
        "--allow-row-truncation",
        action="store_true",
        help="Explicitly allow comparing min(ref_rows, cand_rows) with a stderr warning when row counts differ",
    )
    p_cmp.add_argument("--json-out", default=None)

    p_cmd = sub.add_parser("print-cmds", help="Print offline ds41_generate commands for next maintenance window")
    p_cmd.add_argument("--model", default="<MODEL.gguf>")
    p_cmd.add_argument("--ids", default="benchmarks/scripts/ppl_corpus/eval_mixed.i32")
    p_cmd.add_argument("--out-prefix", default="benchmarks/results/ppl_corpus_run")
    p_cmd.add_argument("--bin", default="./build-cuda/ds41_generate")

    sub.add_parser("self-test", help="Run offline unit tests on synthetic logits")

    args = ap.parse_args()
    if args.self_test or args.cmd == "self-test":
        self_test()
    elif args.cmd == "parse-ppl":
        text = sys.stdin.read() if args.log == "-" else Path(args.log).read_text(encoding="utf-8", errors="replace")
        print(json.dumps(parse_ppl_output(text), ensure_ascii=False, indent=2))
    elif args.cmd == "compare":
        try:
            rows = [
                compare_logits_files(
                    args.ref,
                    c,
                    vocab=args.vocab,
                    ids_path=args.tokens,
                    chunk=args.chunk,
                    tokens_a_path=args.tokens_a,
                    tokens_b_path=args.tokens_b,
                    vocab_b=args.vocab_b,
                    allow_row_truncation=args.allow_row_truncation,
                )
                for c in args.cands
            ]
        except (ValueError, FileNotFoundError, OSError) as e:
            print(f"ERROR: {e}", file=sys.stderr)
            sys.exit(1)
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
            f"python3 benchmarks/scripts/run_ppl_kl.py compare ref.logits cand.logits --tokens {args.ids}"
        )
    else:
        ap.print_help()
        sys.exit(2)


if __name__ == "__main__":
    main()
