#!/usr/bin/env python3
"""Full-Logits IEEE-754 Bit-Exact Regression Verification Tool for ds41_generate.

Compares two raw float32 logits dumps (`[n_tokens, vocab]`) produced by:
  ds41_generate -m MODEL.gguf --ids-file corpus.i32 -n 1 --ppl --dump-logits out.logits ...

Unlike greedy text SHA-256 checks (which only verify top-1 token identity on a single prompt),
this tool streams the entire `[n_tokens, vocab]` float32 tensor in constant-memory chunks and verifies:
  1. Exact file size equality, non-empty payload, and exact divisibility by `vocab * 4` (zero trailing bytes).
  2. When `--tokens <corpus.i32>` is provided: exact token count equality (`n_tokens == n_rows`).
  3. Zero `NaN` / `Inf` values across every element of both dumps.
  4. Full 256-bit SHA-256 raw byte equality (`bitwise_identical: bool`).
  5. Exact IEEE-754 uint32 ULP distance (`differing_elements_count`, `max_ulp_diff`, `max_abs_diff`,
     `argmax_exact_match_rate`).

Exit code:
  0 if verification passes (`all_finite` is True, and either `bitwise_identical` is True or `--no-require-bit-exact`).
  1 on any structural mismatch, NaN/Inf contamination, or any 1-bit difference when `--require-bit-exact` (default ON).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import tempfile
from pathlib import Path

import numpy as np

DEFAULT_VOCAB = 129280


def _ieee754_ordered_u64(u32: np.ndarray) -> np.ndarray:
    """Map finite IEEE-754 float32 bit patterns (uint32) to a monotonic uint64 order.

    In this representation, adjacent representable float32 values differ by exactly 1 ULP,
    including across zero (`-min_subnormal` -> `0` -> `+min_subnormal`).
    `-0.0` and `+0.0` map to the same ordinal (0 ULP), while raw uint32 inequality still
    detects sign-bit differences in `differing_elements_count` and `bitwise_identical`.
    """
    u64 = u32.astype(np.uint64)
    sign_mask = np.uint64(0x80000000)
    mag_mask = np.uint64(0x7FFFFFFF)
    return np.where((u64 & sign_mask) != 0, sign_mask - (u64 & mag_mask), u64 + sign_mask)


def _find_first_nonfinite(chunk_f32: np.ndarray, row_offset: int) -> dict | None:
    bad_mask = ~np.isfinite(chunk_f32)
    if not np.any(bad_mask):
        return None
    flat_idx = int(np.flatnonzero(bad_mask)[0])
    local_r, col = divmod(flat_idx, chunk_f32.shape[1])
    val = float(chunk_f32[local_r, col])
    kind = "nan" if np.isnan(val) else ("+inf" if val > 0 else "-inf")
    return {
        "row": row_offset + int(local_r),
        "token_id": int(col),
        "kind": kind,
    }


def verify_logits_bit_exact(
    ref_path: str | Path,
    cand_path: str | Path,
    *,
    vocab: int = DEFAULT_VOCAB,
    tokens_path: str | Path | None = None,
    chunk: int = 128,
    require_bit_exact: bool = True,
) -> dict:
    """Stream-verify two raw float32 `[n_tokens, vocab]` logits dumps for IEEE-754 bit-exactness."""
    if vocab <= 0:
        raise ValueError(f"vocab must be > 0, got {vocab}")
    if chunk <= 0:
        raise ValueError(f"chunk must be > 0, got {chunk}")

    ref_p = Path(ref_path)
    cand_p = Path(cand_path)
    if not ref_p.is_file():
        raise FileNotFoundError(f"Reference logits file not found: {ref_p}")
    if not cand_p.is_file():
        raise FileNotFoundError(f"Candidate logits file not found: {cand_p}")

    row_bytes = vocab * 4
    ref_size = ref_p.stat().st_size
    cand_size = cand_p.stat().st_size

    if ref_size == 0 or cand_size == 0:
        raise ValueError(f"Empty logits file: ref={ref_size} bytes, cand={cand_size} bytes")
    if ref_size % row_bytes != 0:
        raise ValueError(
            f"Reference file size {ref_size} is not divisible by vocab*4 ({row_bytes}); "
            f"trailing bytes={ref_size % row_bytes}"
        )
    if cand_size % row_bytes != 0:
        raise ValueError(
            f"Candidate file size {cand_size} is not divisible by vocab*4 ({row_bytes}); "
            f"trailing bytes={cand_size % row_bytes}"
        )
    if ref_size != cand_size:
        raise ValueError(
            f"File size mismatch: ref={ref_size} bytes ({ref_size // row_bytes} rows) vs "
            f"cand={cand_size} bytes ({cand_size // row_bytes} rows)"
        )

    n_rows = ref_size // row_bytes
    tokens_sha256: str | None = None
    n_tokens: int | None = None
    if tokens_path is not None:
        tok_p = Path(tokens_path)
        if not tok_p.is_file():
            raise FileNotFoundError(f"Tokens file not found: {tok_p}")
        tok_size = tok_p.stat().st_size
        if tok_size == 0 or tok_size % 4 != 0:
            raise ValueError(f"Tokens file {tok_p} size {tok_size} must be positive and divisible by 4 (int32)")
        n_tokens = tok_size // 4
        if n_tokens != n_rows:
            raise ValueError(
                f"Token count mismatch: tokens file has {n_tokens} tokens, but logits dumps have {n_rows} rows"
            )
        tokens_sha256 = hashlib.sha256(tok_p.read_bytes()).hexdigest()

    A = np.memmap(ref_p, dtype="<f4", mode="r", shape=(n_rows, vocab))
    B = np.memmap(cand_p, dtype="<f4", mode="r", shape=(n_rows, vocab))

    sha_a = hashlib.sha256()
    sha_b = hashlib.sha256()

    ref_nonfinite_count = 0
    cand_nonfinite_count = 0
    first_ref_nonfinite: dict | None = None
    first_cand_nonfinite: dict | None = None

    differing_elements_count = 0
    max_ulp_diff = 0
    max_abs_diff = 0.0
    argmax_matches = 0

    for r0 in range(0, n_rows, chunk):
        r1 = min(n_rows, r0 + chunk)
        ca = np.ascontiguousarray(A[r0:r1], dtype="<f4")
        cb = np.ascontiguousarray(B[r0:r1], dtype="<f4")

        sha_a.update(memoryview(ca))
        sha_b.update(memoryview(cb))

        fin_a = np.isfinite(ca)
        fin_b = np.isfinite(cb)
        if not np.all(fin_a):
            ref_nonfinite_count += int(np.count_nonzero(~fin_a))
            if first_ref_nonfinite is None:
                first_ref_nonfinite = _find_first_nonfinite(ca, r0)
        if not np.all(fin_b):
            cand_nonfinite_count += int(np.count_nonzero(~fin_b))
            if first_cand_nonfinite is None:
                first_cand_nonfinite = _find_first_nonfinite(cb, r0)

        ua = ca.view(np.uint32)
        ub = cb.view(np.uint32)
        diff_mask = ua != ub
        chunk_diff = int(np.count_nonzero(diff_mask))
        differing_elements_count += chunk_diff

        if chunk_diff > 0:
            both_fin = diff_mask & fin_a & fin_b
            if np.any(both_fin):
                fa = ca[both_fin].astype(np.float64)
                fb = cb[both_fin].astype(np.float64)
                chunk_abs = float(np.max(np.abs(fa - fb)))
                if chunk_abs > max_abs_diff:
                    max_abs_diff = chunk_abs

                oa = _ieee754_ordered_u64(ua[both_fin])
                ob = _ieee754_ordered_u64(ub[both_fin])
                chunk_ulp = int(np.max(np.abs(oa.astype(np.int64) - ob.astype(np.int64))))
                if chunk_ulp > max_ulp_diff:
                    max_ulp_diff = chunk_ulp

        if np.all(fin_a) and np.all(fin_b):
            argmax_matches += int(np.count_nonzero(ca.argmax(axis=1) == cb.argmax(axis=1)))
        else:
            # Per-row argmax match only on finite rows
            row_fin = fin_a.all(axis=1) & fin_b.all(axis=1)
            if np.any(row_fin):
                argmax_matches += int(
                    np.count_nonzero(ca[row_fin].argmax(axis=1) == cb[row_fin].argmax(axis=1))
                )

    ref_sha256 = sha_a.hexdigest()
    cand_sha256 = sha_b.hexdigest()
    all_finite = (ref_nonfinite_count == 0) and (cand_nonfinite_count == 0)
    bitwise_identical = (ref_sha256 == cand_sha256) and (differing_elements_count == 0)
    total_elements = n_rows * vocab
    passed = all_finite and (bitwise_identical if require_bit_exact else True)

    return {
        "ref_file": str(ref_p),
        "cand_file": str(cand_p),
        "vocab": vocab,
        "rows": n_rows,
        "total_elements": total_elements,
        "byte_size": ref_size,
        "tokens_file": str(tokens_path) if tokens_path is not None else None,
        "tokens_count": n_tokens,
        "tokens_sha256": tokens_sha256,
        "ref_sha256": ref_sha256,
        "cand_sha256": cand_sha256,
        "all_finite": all_finite,
        "ref_nonfinite_count": ref_nonfinite_count,
        "cand_nonfinite_count": cand_nonfinite_count,
        "first_ref_nonfinite": first_ref_nonfinite,
        "first_cand_nonfinite": first_cand_nonfinite,
        "bitwise_identical": bitwise_identical,
        "differing_elements_count": differing_elements_count,
        "max_ulp_diff": max_ulp_diff,
        "max_abs_diff": max_abs_diff,
        "argmax_exact_match_rate": float(argmax_matches / n_rows),
        "require_bit_exact": require_bit_exact,
        "passed": passed,
    }


def self_test() -> None:
    """Verify exact match, 1-ULP difference, NaN/Inf contamination, size mismatch, and token mismatch."""
    rng = np.random.default_rng(2026)
    n_rows, vocab = 48, 256
    base = rng.normal(0.0, 3.0, size=(n_rows, vocab)).astype("<f4")
    toks = rng.integers(0, vocab, size=n_rows, dtype="<i4")

    with tempfile.TemporaryDirectory(prefix="verify_bit_exact_test_") as td:
        p_ref = Path(td) / "ref.bin"
        p_exact = Path(td) / "exact.bin"
        p_ulp1 = Path(td) / "ulp1.bin"
        p_nan = Path(td) / "nan.bin"
        p_inf = Path(td) / "inf.bin"
        p_short = Path(td) / "short.bin"
        p_partial = Path(td) / "partial.bin"
        p_toks = Path(td) / "corpus.i32"
        p_toks_bad = Path(td) / "corpus_bad.i32"

        base.tofile(p_ref)
        base.tofile(p_exact)
        toks.tofile(p_toks)
        toks[:-1].tofile(p_toks_bad)

        # Case 1: Bit-exact match
        r_exact = verify_logits_bit_exact(p_ref, p_exact, vocab=vocab, tokens_path=p_toks, chunk=13)
        assert r_exact["passed"] is True, r_exact
        assert r_exact["bitwise_identical"] is True, r_exact
        assert r_exact["all_finite"] is True, r_exact
        assert r_exact["differing_elements_count"] == 0
        assert r_exact["max_ulp_diff"] == 0
        assert r_exact["max_abs_diff"] == 0.0
        assert r_exact["argmax_exact_match_rate"] == 1.0
        assert r_exact["ref_sha256"] == r_exact["cand_sha256"] and len(r_exact["ref_sha256"]) == 64

        # Case 2: Single 1-ULP difference
        ulp1 = base.copy()
        ulp1[17, 42] = np.nextafter(ulp1[17, 42], np.float32(np.inf))
        ulp1.tofile(p_ulp1)
        r_ulp = verify_logits_bit_exact(p_ref, p_ulp1, vocab=vocab, tokens_path=p_toks, chunk=13, require_bit_exact=True)
        assert r_ulp["passed"] is False, r_ulp
        assert r_ulp["bitwise_identical"] is False
        assert r_ulp["all_finite"] is True
        assert r_ulp["differing_elements_count"] == 1
        assert r_ulp["max_ulp_diff"] == 1, r_ulp
        assert r_ulp["max_abs_diff"] > 0.0

        # Non-strict mode still reports diff metrics accurately and passes finite check
        r_ulp_nostrict = verify_logits_bit_exact(
            p_ref, p_ulp1, vocab=vocab, tokens_path=p_toks, chunk=13, require_bit_exact=False
        )
        assert r_ulp_nostrict["passed"] is True and r_ulp_nostrict["max_ulp_diff"] == 1

        # Case 3a: NaN contamination
        nan_arr = base.copy()
        nan_arr[5, 99] = np.float32(np.nan)
        nan_arr.tofile(p_nan)
        r_nan = verify_logits_bit_exact(p_ref, p_nan, vocab=vocab, chunk=13, require_bit_exact=False)
        assert r_nan["all_finite"] is False and r_nan["passed"] is False, r_nan
        assert r_nan["cand_nonfinite_count"] == 1
        assert r_nan["first_cand_nonfinite"] == {"row": 5, "token_id": 99, "kind": "nan"}, r_nan

        # Case 3b: Inf contamination (even if identical in both files!)
        inf_arr = base.copy()
        inf_arr[11, 7] = np.float32(-np.inf)
        inf_arr.tofile(p_inf)
        r_inf = verify_logits_bit_exact(p_inf, p_inf, vocab=vocab, chunk=13, require_bit_exact=True)
        assert r_inf["all_finite"] is False and r_inf["passed"] is False, r_inf
        assert r_inf["first_ref_nonfinite"] == {"row": 11, "token_id": 7, "kind": "-inf"}, r_inf

        # Case 4a: Size mismatch (fewer rows)
        base[:-2].tofile(p_short)
        try:
            verify_logits_bit_exact(p_ref, p_short, vocab=vocab)
            raise AssertionError("Expected ValueError on row count / file size mismatch")
        except ValueError as e:
            assert "size mismatch" in str(e).lower()

        # Case 4b: Trailing partial bytes
        p_partial.write_bytes(p_ref.read_bytes() + b"\x00\x01\x02")
        try:
            verify_logits_bit_exact(p_ref, p_partial, vocab=vocab)
            raise AssertionError("Expected ValueError on trailing partial bytes")
        except ValueError as e:
            assert "not divisible" in str(e).lower()

        # Case 4c: Token count mismatch
        try:
            verify_logits_bit_exact(p_ref, p_exact, vocab=vocab, tokens_path=p_toks_bad)
            raise AssertionError("Expected ValueError on token count mismatch")
        except ValueError as e:
            assert "token count mismatch" in str(e).lower()

    print("verify_logits_bit_exact.py self-test OK (exact, 1-ULP, NaN, Inf, size, partial, tokens verified)")


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Full-logits IEEE-754 bit-exactness & ULP regression verifier for ds41_generate --dump-logits"
    )
    ap.add_argument("ref", nargs="?", help="Reference raw float32 logits file")
    ap.add_argument("cand", nargs="?", help="Candidate raw float32 logits file")
    ap.add_argument("--vocab", type=int, default=DEFAULT_VOCAB, help=f"Vocabulary size (default: {DEFAULT_VOCAB})")
    ap.add_argument("--tokens", "--ids", dest="tokens", default=None, help="Optional corpus.i32 token file")
    ap.add_argument("--chunk", type=int, default=128, help="Rows per streaming chunk (default: 128)")
    ap.add_argument(
        "--require-bit-exact",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Return exit code 1 if any single bit differs (default: ON)",
    )
    ap.add_argument("--json-out", default=None, help="Optional path to write JSON report")
    ap.add_argument("--self-test", action="store_true", help="Run offline unit tests")
    args = ap.parse_args()

    if args.self_test:
        self_test()
        return

    if not args.ref or not args.cand:
        ap.error("Both `ref` and `cand` logits paths are required (unless --self-test is specified)")

    try:
        report = verify_logits_bit_exact(
            args.ref,
            args.cand,
            vocab=args.vocab,
            tokens_path=args.tokens,
            chunk=args.chunk,
            require_bit_exact=args.require_bit_exact,
        )
    except (ValueError, FileNotFoundError, OSError) as e:
        print(f"ERROR: {e}", file=sys.stderr)
        sys.exit(1)

    out_text = json.dumps(report, ensure_ascii=False, indent=2)
    print(out_text)
    if args.json_out:
        out_p = Path(args.json_out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(out_text + "\n", encoding="utf-8")

    if not report["passed"]:
        sys.exit(1)


if __name__ == "__main__":
    main()
