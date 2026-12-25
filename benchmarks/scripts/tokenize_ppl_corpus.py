#!/usr/bin/env python3
"""Deterministically tokenize eval_mixed.txt into eval_mixed.i32 (DeepSeek-V3 BPE + BOS=0).

Uses Xolotl's official `tools/strata_tokenizer.py` (with `regex`) when available, and falls
back to a pure-stdlib DeepSeek-V3 byte-level BPE encoder (`StdlibDeepSeekBPE`) that matches
byte-for-byte with `strata_tokenizer.py`.

Examples:
  # Verify bundled eval_mixed.i32 matches eval_mixed.txt (requires DeepSeek-V3 tokenizer dir)
  python3 benchmarks/scripts/tokenize_ppl_corpus.py --tokenizer-dir /path/to/tokenizer --verify

  # Regenerate eval_mixed.i32
  python3 benchmarks/scripts/tokenize_ppl_corpus.py --tokenizer-dir /path/to/tokenizer --out /tmp/eval_mixed.i32
"""

from __future__ import annotations

import argparse
import hashlib
import heapq
import json
import re
import struct
import sys
import unicodedata
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
DEFAULT_INPUT = SCRIPT_DIR / "ppl_corpus" / "eval_mixed.txt"
DEFAULT_OUTPUT = SCRIPT_DIR / "ppl_corpus" / "eval_mixed.i32"

EXPECTED_TOKENS = 3476
EXPECTED_BYTES = EXPECTED_TOKENS * 4
EXPECTED_SHA256 = "bd87fa396ce8647f7e1a62248b0949c5a5ed7304950966408cf60aa6a36c24ff"

BOS_TOKEN_ID = 0


def _bytes_to_unicode() -> dict[int, str]:
    bs = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(ord("¡"), ord("¬") + 1))
        + list(range(ord("®"), ord("ÿ") + 1))
    )
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return dict(zip(bs, (chr(c) for c in cs)))


_BYTE_TO_UNICODE = _bytes_to_unicode()
_ASCII_PUNCT_SET = set("!\"#$%&'()*+,-./:;<=>?@[\\]^_`{|}~")


def _is_cjk_jp(ch: str) -> bool:
    cp = ord(ch)
    return (0x4E00 <= cp <= 0x9FA5) or (0x3040 <= cp <= 0x309F) or (0x30A0 <= cp <= 0x30FF)


def _cat(ch: str) -> str:
    return unicodedata.category(ch)


def _is_num(ch: str) -> bool:
    return _cat(ch).startswith("N")


def _is_letter(ch: str) -> bool:
    return _cat(ch).startswith("L")


def _is_mark(ch: str) -> bool:
    return _cat(ch).startswith("M")


def _is_punct_or_sym(ch: str) -> bool:
    c = _cat(ch)
    return c.startswith("P") or c.startswith("S")


def _deepseek3_split_stdlib(text: str) -> list[str]:
    """Pure-stdlib equivalent of DEEPSEEK3_PATTERNS sequential unicode_regex_split."""
    # Step 1: split \p{N}{1,3}
    s1: list[str] = []
    n = len(text)
    i = 0
    plain_start = 0
    while i < n:
        if _is_num(text[i]):
            if i > plain_start:
                s1.append(text[plain_start:i])
            j = i + 1
            while j < n and (j - i) < 3 and _is_num(text[j]):
                j += 1
            s1.append(text[i:j])
            i = j
            plain_start = i
        else:
            i += 1
    if plain_start < n:
        s1.append(text[plain_start:n])

    # Step 2: split [一-龥぀-ゟ゠-ヿ]+
    s2: list[str] = []
    for piece in s1:
        m = len(piece)
        i = 0
        ps = 0
        while i < m:
            if _is_cjk_jp(piece[i]):
                if i > ps:
                    s2.append(piece[ps:i])
                j = i + 1
                while j < m and _is_cjk_jp(piece[j]):
                    j += 1
                s2.append(piece[i:j])
                i = j
                ps = i
            else:
                i += 1
        if ps < m:
            s2.append(piece[ps:m])

    # Step 3: DeepSeek-V3 general word / punctuation / whitespace pattern
    out: list[str] = []
    for piece in s2:
        m = len(piece)
        i = 0
        unmatched_start = -1

        def flush_unmatched(end_pos: int) -> None:
            nonlocal unmatched_start
            if unmatched_start != -1:
                out.append(piece[unmatched_start:end_pos])
                unmatched_start = -1

        while i < m:
            ch = piece[i]
            # Branch 1: ASCII punct followed by [A-Za-z]+
            if ch in _ASCII_PUNCT_SET and i + 1 < m and piece[i + 1].isascii() and piece[i + 1].isalpha():
                flush_unmatched(i)
                j = i + 2
                while j < m and piece[j].isascii() and piece[j].isalpha():
                    j += 1
                out.append(piece[i:j])
                i = j
                continue

            # Branch 2: [^\r\n\p{L}\p{P}\p{S}]?[\p{L}\p{M}]+
            if _is_letter(ch) or _is_mark(ch):
                flush_unmatched(i)
                j = i + 1
                while j < m and (_is_letter(piece[j]) or _is_mark(piece[j])):
                    j += 1
                out.append(piece[i:j])
                i = j
                continue
            if (
                ch not in ("\r", "\n")
                and not _is_punct_or_sym(ch)
                and i + 1 < m
                and (_is_letter(piece[i + 1]) or _is_mark(piece[i + 1]))
            ):
                flush_unmatched(i)
                j = i + 2
                while j < m and (_is_letter(piece[j]) or _is_mark(piece[j])):
                    j += 1
                out.append(piece[i:j])
                i = j
                continue

            # Branch 3: " "?[\p{P}\p{S}]+[\r\n]*
            if _is_punct_or_sym(ch):
                flush_unmatched(i)
                j = i + 1
                while j < m and _is_punct_or_sym(piece[j]):
                    j += 1
                while j < m and piece[j] in ("\r", "\n"):
                    j += 1
                out.append(piece[i:j])
                i = j
                continue
            if ch == " " and i + 1 < m and _is_punct_or_sym(piece[i + 1]):
                flush_unmatched(i)
                j = i + 2
                while j < m and _is_punct_or_sym(piece[j]):
                    j += 1
                while j < m and piece[j] in ("\r", "\n"):
                    j += 1
                out.append(piece[i:j])
                i = j
                continue

            # Branch 4/5/6: whitespace (\s*[\r\n]+ | \s+(?!\S) | \s+)
            if ch.isspace():
                flush_unmatched(i)
                j = i
                last_nl = -1
                while j < m and piece[j].isspace():
                    if piece[j] in ("\r", "\n"):
                        last_nl = j
                    j += 1
                if last_nl != -1:
                    out.append(piece[i : last_nl + 1])
                    i = last_nl + 1
                elif j < m and j - i > 1:
                    out.append(piece[i : j - 1])
                    i = j - 1
                else:
                    out.append(piece[i:j])
                    i = j
                continue

            if unmatched_start == -1:
                unmatched_start = i
            i += 1
        flush_unmatched(m)
    return out


class StdlibDeepSeekBPE:
    """Pure-stdlib DeepSeek-V3 byte-level BPE encoder."""

    def __init__(self, tokens: list[str], merges: list[str], token_types: list[int] | None):
        self.tokens = tokens
        self.ids = {t: i for i, t in enumerate(tokens)}
        self.ranks: dict[tuple[str, str], int] = {}
        for idx, line in enumerate(merges):
            if not line or line.startswith("#version:"):
                continue
            a, b = line.split(" ")
            self.ranks[(a, b)] = idx
        self.special_tokens: dict[str, int] = {}
        if token_types:
            for i, ty in enumerate(token_types):
                if ty in (3, 4):
                    self.special_tokens[tokens[i]] = i
        always = [t for t, i in self.special_tokens.items() if token_types and token_types[i] == 4]
        self._always_re = (
            re.compile("|".join(re.escape(s) for s in sorted(always, key=len, reverse=True)))
            if always
            else None
        )
        self._piece_cache: dict[str, list[int]] = {}
        self.backend = "stdlib-deepseek3"

    def _bpe(self, word: str) -> list[str]:
        if len(word) <= 1:
            return [word] if word else []
        if len(word) > 64:
            return self._bpe_heap(word)
        ranks_get = self.ranks.get
        parts = list(word)
        while len(parts) > 1:
            best = None
            best_rank = None
            for i in range(len(parts) - 1):
                r = ranks_get((parts[i], parts[i + 1]))
                if r is not None and (best_rank is None or r < best_rank):
                    best = i
                    best_rank = r
            if best is None:
                break
            parts[best : best + 2] = [parts[best] + parts[best + 1]]
        return parts

    def _bpe_heap(self, word: str) -> list[str]:
        parts: list[str | None] = list(word)
        n = len(parts)
        nxt = list(range(1, n)) + [-1]
        prv = list(range(-1, n - 1))
        ranks = self.ranks
        heap: list[tuple[int, int, str, str]] = []
        for i in range(n - 1):
            r = ranks.get((parts[i], parts[i + 1]))  # type: ignore[arg-type]
            if r is not None:
                heap.append((r, i, parts[i], parts[i + 1]))  # type: ignore[arg-type]
        heapq.heapify(heap)
        while heap:
            _, i, left, right = heapq.heappop(heap)
            j = nxt[i]
            if parts[i] != left or j < 0 or parts[j] != right:
                continue
            parts[i] = left + right
            parts[j] = None
            k = nxt[j]
            nxt[i] = k
            if k >= 0:
                prv[k] = i
                r2 = ranks.get((parts[i], parts[k]))  # type: ignore[arg-type]
                if r2 is not None:
                    heapq.heappush(heap, (r2, i, parts[i], parts[k]))  # type: ignore[arg-type]
            p = prv[i]
            if p >= 0:
                r2 = ranks.get((parts[p], parts[i]))  # type: ignore[arg-type]
                if r2 is not None:
                    heapq.heappush(heap, (r2, p, parts[p], parts[i]))  # type: ignore[arg-type]
        return [s for s in parts if s is not None]

    def _encode_plain(self, text: str) -> list[int]:
        out: list[int] = []
        cache = self._piece_cache
        for piece in _deepseek3_split_stdlib(text):
            got = cache.get(piece)
            if got is None:
                mapped = "".join(_BYTE_TO_UNICODE[b] for b in piece.encode("utf-8"))
                got = [self.ids[tok] for tok in self._bpe(mapped)]
                if len(cache) < 200_000:
                    cache[piece] = got
            out.extend(got)
        return out

    def encode(self, text: str) -> list[int]:
        if self._always_re is None:
            return self._encode_plain(text)
        out: list[int] = []
        pos = 0
        for m in self._always_re.finditer(text):
            if m.start() > pos:
                out.extend(self._encode_plain(text[pos : m.start()]))
            out.append(self.special_tokens[m.group(0)])
            pos = m.end()
        if pos < len(text):
            out.extend(self._encode_plain(text[pos:]))
        return out


def load_bpe_tokenizer(tokenizer_dir: Path, xolotl_dir: Path | None = None):
    """Load DeepSeek-V3 BPE tokenizer using strata_tokenizer if available, else stdlib."""
    vocab_path = tokenizer_dir / "vocab.json"
    merges_path = tokenizer_dir / "merges.txt"
    types_path = tokenizer_dir / "token_type.json"
    if not vocab_path.exists() or not merges_path.exists():
        raise FileNotFoundError(f"Tokenizer files (vocab.json, merges.txt) missing in {tokenizer_dir}")

    vocab = json.loads(vocab_path.read_text(encoding="utf-8"))
    tokens = [""] * (max(vocab.values()) + 1)
    for t, i in vocab.items():
        tokens[i] = t
    merges = [m for m in merges_path.read_text(encoding="utf-8").split("\n") if m and not m.startswith("#version:")]
    types = json.loads(types_path.read_text(encoding="utf-8")) if types_path.exists() else None

    search_roots = []
    if xolotl_dir is not None:
        search_roots.append(xolotl_dir / "tools")
    # Also support being dropped inside <XOLOTL_DIR>/local/benchmarks/scripts/
    search_roots.append(SCRIPT_DIR.parent.parent.parent / "tools")
    for tools_dir in search_roots:
        if (tools_dir / "strata_tokenizer.py").is_file():
            sys.path.insert(0, str(tools_dir))
            try:
                import strata_tokenizer as ST  # type: ignore

                tok = ST.Tokenizer(tokens, merges, types, pre="deepseek3")
                tok.backend = "strata_tokenizer-deepseek3"
                return tok
            except ImportError:
                pass
    return StdlibDeepSeekBPE(tokens, merges, types)


def resolve_tokenizer_dir(explicit: Path | None, xolotl_dir: Path | None) -> Path:
    candidates: list[Path] = []
    if explicit is not None:
        candidates.append(explicit)
    if xolotl_dir is not None:
        candidates.append(xolotl_dir / "local" / "tokenizer")
    candidates.append(SCRIPT_DIR.parent.parent.parent / "local" / "tokenizer")
    for c in candidates:
        if (c / "vocab.json").is_file() and (c / "merges.txt").is_file():
            return c
    raise FileNotFoundError(
        "Could not locate DeepSeek-V3 tokenizer directory (vocab.json + merges.txt). "
        "Pass --tokenizer-dir <path> or --xolotl-dir <path>."
    )


def main() -> int:
    ap = argparse.ArgumentParser(description="Tokenize eval_mixed.txt into eval_mixed.i32 (DeepSeek-V3 BPE + BOS=0).")
    ap.add_argument("--input", type=Path, default=DEFAULT_INPUT, help=f"Input UTF-8 corpus (default: {DEFAULT_INPUT})")
    ap.add_argument("--out", type=Path, default=DEFAULT_OUTPUT, help=f"Output .i32 path (default: {DEFAULT_OUTPUT})")
    ap.add_argument("--tokenizer-dir", type=Path, default=None, help="Directory containing vocab.json, merges.txt, token_type.json")
    ap.add_argument("--xolotl-dir", type=Path, default=None, help="Optional Xolotl checkout root (uses <XOLOTL_DIR>/local/tokenizer and tools/strata_tokenizer.py)")
    ap.add_argument("--verify", action="store_true", help="Verify generated bytes against --out (or bundled eval_mixed.i32) and expected SHA-256 without overwriting")
    ap.add_argument("--no-expected-hash", action="store_true", help="When used with --verify for a custom corpus, only compare against --out file")
    args = ap.parse_args()

    tok_dir = resolve_tokenizer_dir(args.tokenizer_dir, args.xolotl_dir)
    tok = load_bpe_tokenizer(tok_dir, args.xolotl_dir)

    text = args.input.read_text(encoding="utf-8")
    ids = [BOS_TOKEN_ID] + list(tok.encode(text))
    raw = struct.pack(f"<{len(ids)}i", *ids)
    digest = hashlib.sha256(raw).hexdigest()

    print(f"backend : {getattr(tok, 'backend', 'unknown')}")
    print(f"input   : {args.input}")
    print(f"tokens  : {len(ids)} int32 ({len(raw)} bytes, BOS={BOS_TOKEN_ID})")
    print(f"sha256  : {digest}")

    if args.verify:
        ok = True
        if not args.no_expected_hash:
            if len(ids) != EXPECTED_TOKENS or digest != EXPECTED_SHA256:
                print(
                    f"FAIL: expected {EXPECTED_TOKENS} tokens / sha256 {EXPECTED_SHA256}, "
                    f"got {len(ids)} tokens / sha256 {digest}",
                    file=sys.stderr,
                )
                ok = False
        if args.out.is_file():
            ref = args.out.read_bytes()
            ref_digest = hashlib.sha256(ref).hexdigest()
            if ref != raw:
                print(
                    f"FAIL: {args.out} mismatch (ref {len(ref)} B / sha256 {ref_digest})",
                    file=sys.stderr,
                )
                ok = False
            else:
                print(f"OK: matches {args.out} byte-for-byte.")
        else:
            print(f"FAIL: reference file not found: {args.out}", file=sys.stderr)
            ok = False
        if not ok:
            return 1
        print("OK: eval_mixed.i32 verified (100% deterministic match).")
        return 0

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_bytes(raw)
    print(f"wrote   : {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
