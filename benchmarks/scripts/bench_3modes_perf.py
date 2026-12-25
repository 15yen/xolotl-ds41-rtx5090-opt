#!/usr/bin/env python3
"""100% Apples-to-Apples 3-Mode Routing Performance Benchmark for Xolotl / DeepSeek-V4.1.

Strictly compares all 3 routing modes under identical token counts and cache states:
  - default : model = <base>       , strata_tune = {"route_bias": 1.0, "route_bias_file": 0.6}
  - fast    : model = <base>-fast  , strata_tune = {"route_bias": 0.5, "route_bias_file": 0.3}
  - exact   : model = <base>-exact , strata_tune = {"route_bias": 0.0, "route_bias_file": 0.0}

Fairness & exact-condition guarantees:
  1. Loads `local/tokenizer` (DeepSeek-V3 BPE) at startup and asserts 0-token BPE length
     difference across all 3 modes for EVERY prompt across all 4 phases BEFORE sending any request.
  2. Uses verified fixed-token-length slot prefixes (`[BENCH_TAG: ... | MODE: D/F/E | CASE: ...]`)
     at byte 0 of fresh prompts to force `cache_n == 0` without introducing a 1-token prompt_n skew.
  3. Verifies server-reported `timings.prompt_n` equality across modes and `timings.cache_n == 0`
     on every fresh measurement, recording fairness checks directly in the JSON report.
  4. Runs a brief warmup followed by counterbalanced / rotated mode interleaving
     (e.g. Round 1: exact -> fast -> default; Round 2: default -> fast -> exact) to eliminate
     VRAM / RAM Arena cache-warming order bias.
  5. Collects BOTH client-measured SSE streaming TTFT (`ttft_ms`) + wall time (`wall_s`) AND
     engine-internal `timings` (`prompt_n`, `cache_n`, `prompt_ms`, `prompt_per_second`,
     `predicted_n`, `predicted_ms`, `predicted_per_second`, `draft_n`, `draft_n_accepted`).

Phases:
  1. Fresh Prefill / TTFT / Greedy Decode Scaling (`cache_n=0`, max_tokens=128, T=0, effort=none)
     at ~96, ~1,024, ~4,096, ~16,384, ~32,768 tokens across all 3 modes.
  2. Long-Context KV Cache Reuse Multi-Turn (~32,768 reused + ~1,024 new + 256 greedy decode)
     immediately chained on each mode's 32K session.
  3. Short Greedy Decode (T=0, seed=42, effort=none, 256 tok): 3 domains x 2 counterbalanced rounds x 3 modes.
  4. Production `<think>` Sampled Reasoning + Code Decode (T=1.0, top_p=0.95, seed=42, effort=high, 512 tok):
     3 prompts x 3 modes in rotated order.

Usage:
  Run live benchmark:
    python3 benchmarks/scripts/bench_3modes_perf.py --out benchmarks/results/perf_3modes_identical.json
  Print Markdown summary table from saved JSON:
    python3 benchmarks/scripts/bench_3modes_perf.py --summary benchmarks/results/perf_3modes_identical.json
  Offline self-test (CPU-only, no GPU / no port 8150):
    python3 benchmarks/scripts/bench_3modes_perf.py --self-test
"""
from __future__ import annotations

import argparse
import hashlib
import heapq
import json
import re
import statistics
import sys
import tempfile
import time
import unicodedata
import urllib.request
import uuid
from pathlib import Path

BENCH_DIR = Path(__file__).resolve().parent
REPO_ROOT = BENCH_DIR.parent.parent
DEFAULT_TOKENIZER_DIR = REPO_ROOT / "local" / "tokenizer"
DEFAULT_OUT_PATH = BENCH_DIR / "perf_3modes_identical.json"

sys.path.insert(0, str(BENCH_DIR))
from bench_decode_v3 import REASONING_DECODE_PROMPTS  # noqa: E402
from bench_suite import DECODE_PROMPTS  # noqa: E402

ROUTING_MODES: dict[str, tuple[str, dict[str, float], str]] = {
    "default": ("", {"route_bias": 1.0, "route_bias_file": 0.6}, "D"),
    "fast": ("-fast", {"route_bias": 0.5, "route_bias_file": 0.3}, "F"),
    "exact": ("-exact", {"route_bias": 0.0, "route_bias_file": 0.0}, "E"),
}

# Verified single-token alphabet (with leading space) in DeepSeek-V4.1 BPE
TAG_ALPHABET = "ABCDEFGHJKLMNPQRSTUVWXYZ"
CHAT_TEMPLATE_OVERHEAD = 4  # <｜begin▁of▁sentence｜>, <｜User｜>, <｜Assistant｜>, </think>


# ---------------------------------------------------------------------------
# DeepSeek-V3 Byte-Level BPE Tokenizer Loader
# Uses official `tools/strata_tokenizer.py` when `regex` is installed (.venv),
# with an exact pure-stdlib fallback when run under system python3.
# ---------------------------------------------------------------------------
def _bytes_to_unicode() -> dict[int, str]:
    bs = list(range(0x21, 0x7F)) + list(range(0xA1, 0xAD)) + list(range(0xAE, 0x100))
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
    # [!\"#$%&'()*+,\-./:;<=>?@\[\\\]^_`{|}~][A-Za-z]+
    # |[^\r\n\p{L}\p{P}\p{S}]?[\p{L}\p{M}]+
    # | ?[\p{P}\p{S}]+[\r\n]*
    # |\s*[\r\n]+
    # |\s+(?!\S)
    # |\s+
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
                    # \s+(?!\S): leave the final space before non-whitespace for the next token
                    out.append(piece[i : j - 1])
                    i = j - 1
                else:
                    out.append(piece[i:j])
                    i = j
                continue

            # Keep consecutive unmatched spans intact (e.g. 1..3-digit runs from Step 1)
            if unmatched_start == -1:
                unmatched_start = i
            i += 1
        flush_unmatched(m)
    return out


class StdlibDeepSeekBPE:
    """Pure-stdlib DeepSeek-V3 byte-level BPE encoder reading local/tokenizer/."""

    def __init__(self, tokens: list[str], merges: list[str], token_types: list[int] | None):
        self.tokens = tokens
        self.ids = {t: i for i, t in enumerate(tokens)}
        self.ranks: dict[tuple[str, str], int] = {}
        for idx, line in enumerate(merges):
            if not line:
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


def load_bpe_tokenizer(tokenizer_dir: Path):
    """Load DeepSeek-V3 BPE tokenizer from `local/tokenizer`."""
    vocab_path = tokenizer_dir / "vocab.json"
    merges_path = tokenizer_dir / "merges.txt"
    types_path = tokenizer_dir / "token_type.json"
    if not vocab_path.exists() or not merges_path.exists():
        raise FileNotFoundError(f"Tokenizer files missing in {tokenizer_dir}")

    vocab = json.loads(vocab_path.read_text(encoding="utf-8"))
    tokens = [""] * len(vocab)
    for t, i in vocab.items():
        tokens[i] = t
    merges = [m for m in merges_path.read_text(encoding="utf-8").split("\n") if m]
    types = json.loads(types_path.read_text(encoding="utf-8")) if types_path.exists() else None

    try:
        sys.path.insert(0, str(REPO_ROOT / "tools"))
        import strata_tokenizer as ST  # type: ignore

        tok = ST.Tokenizer(tokens, merges, types, pre="deepseek3")
        tok.backend = "strata_tokenizer-deepseek3"
        return tok
    except ImportError:
        return StdlibDeepSeekBPE(tokens, merges, types)


# ---------------------------------------------------------------------------
# Deterministic Fixed-Token-Count Slot Headers & Exact-Length Synthetic Context
# ---------------------------------------------------------------------------
def _encode_index_letters(idx: int, width: int) -> str:
    base = len(TAG_ALPHABET)
    chars = []
    v = idx
    for _ in range(width):
        chars.append(TAG_ALPHABET[v % base])
        v //= base
    return " ".join(reversed(chars))


def make_run_tag(run_id: str) -> str:
    """Convert arbitrary run_id into 4 space-separated verified single-token letters."""
    digest = hashlib.sha256(run_id.encode("utf-8")).digest()
    val = int.from_bytes(digest[:4], "big")
    return _encode_index_letters(val, 4)


def make_slot_header(run_tag: str, mode_letter: str, case_index: int) -> str:
    """Fixed BPE token-length cache-busting header (identical token count across D/F/E)."""
    case_tag = _encode_index_letters(case_index, 3)
    return f"[BENCH_TAG: {run_tag} | MODE: {mode_letter} | CASE: {case_tag}]"


def _make_record_line(i: int) -> str:
    h = (i * 2654435761) & 0xFFFFFFFF
    return (
        f"Entry {i:06d} [module=subsystem_{i % 37:02d}, shard={i % 13:02d}]: "
        f"checksum=0x{h:08x}, latency_us={(h % 950) + 50}, throughput_mbps={(h >> 8) % 12000 + 500}, "
        f"status=VERIFIED_SYNTHETIC_RECORD."
    )


def build_exact_length_body(
    tok,
    target_user_tokens: int,
    sample_header: str,
    instruction_suffix: str,
    block_offset: int,
) -> tuple[str, int]:
    """Construct deterministic synthetic log body so `len(tok.encode(header + '\\n' + body))`
    lands tightly on `target_user_tokens` (exact match across all 3 modes)."""
    prefix = f"{sample_header}\n"
    suffix = f"\n\n{instruction_suffix}"
    base_len = len(tok.encode(prefix + suffix))

    if target_user_tokens <= base_len:
        return instruction_suffix, base_len

    # Estimate lines needed from a 4-line probe
    sample_lines = "\n".join(_make_record_line(block_offset + k) for k in range(4))
    sample_tok = len(tok.encode(prefix + sample_lines + suffix)) - base_len
    tok_per_line = max(1.0, sample_tok / 4.0)

    lo = 0
    hi = max(1, int((target_user_tokens - base_len) / tok_per_line * 1.35) + 4)

    def render_n(n_lines: int) -> tuple[str, int]:
        if n_lines <= 0:
            body = instruction_suffix
        else:
            recs = "\n".join(_make_record_line(block_offset + k) for k in range(n_lines))
            body = f"{recs}\n\n{instruction_suffix}"
        return body, len(tok.encode(prefix + body))

    # Expand hi if needed
    while render_n(hi)[1] < target_user_tokens:
        hi = int(hi * 1.4) + 2

    # Binary search largest n_lines with token count <= target_user_tokens
    best_n = 0
    while lo <= hi:
        mid = (lo + hi) // 2
        _, cnt = render_n(mid)
        if cnt <= target_user_tokens:
            best_n = mid
            lo = mid + 1
        else:
            hi = mid - 1

    body, cur_len = render_n(best_n)
    rem = target_user_tokens - cur_len

    # Fine-pad with verified 1-token words so we hit exact target_user_tokens
    if rem >= 3:
        # "Pad:" takes 2 tokens, each " A" takes 1 token
        pad_prefix = "\nPad:"
        pad_base = len(tok.encode(prefix + body + pad_prefix)) - cur_len
        n_units = max(0, rem - pad_base)
        pad_str = pad_prefix + (" A" * n_units)
        cand_body = body + pad_str
        cand_len = len(tok.encode(prefix + cand_body))
        # Adjust by +-1..3 if boundary merged slightly differently
        while cand_len < target_user_tokens:
            n_units += 1
            cand_body = body + pad_prefix + (" A" * n_units)
            cand_len = len(tok.encode(prefix + cand_body))
        while cand_len > target_user_tokens and n_units > 0:
            n_units -= 1
            cand_body = body + pad_prefix + (" A" * n_units)
            cand_len = len(tok.encode(prefix + cand_body))
        body, cur_len = cand_body, cand_len

    return body, cur_len


def assert_identical_bpe_across_modes(
    tok,
    modes: list[str],
    run_tag: str,
    case_index: int,
    body_text: str,
    label: str,
) -> dict[str, tuple[str, int]]:
    """Build prompts for all modes and assert exact 0-token BPE equality."""
    built: dict[str, tuple[str, int]] = {}
    counts: dict[str, int] = {}
    for m in modes:
        mode_letter = ROUTING_MODES[m][2]
        hdr = make_slot_header(run_tag, mode_letter, case_index)
        full = f"{hdr}\n{body_text}"
        n_tok = len(tok.encode(full))
        built[m] = (full, n_tok)
        counts[m] = n_tok
    unique_counts = set(counts.values())
    if len(unique_counts) != 1:
        raise AssertionError(
            f"BPE token count mismatch for {label}: {counts} (must be 100% identical across modes)"
        )
    return built


def rotated_modes(modes: list[str], step: int) -> list[str]:
    """Counterbalanced mode ordering to remove cache-warming order bias."""
    if len(modes) != 3:
        return list(modes) if step % 2 == 0 else list(reversed(modes))
    # Default canonical 3-mode orders: start from exact->fast->default then rotate/reverse
    orders = [
        ["exact", "fast", "default"],
        ["fast", "default", "exact"],
        ["default", "exact", "fast"],
        ["exact", "fast", "default"],
        ["default", "fast", "exact"],
    ]
    base = orders[step % len(orders)]
    return [m for m in base if m in modes]


# ---------------------------------------------------------------------------
# SSE Streaming Client (identical reliable timings & TTFT extraction to bench_suite.py)
# ---------------------------------------------------------------------------
def post_chat_stream(base_url: str, payload: dict, timeout: int = 3600) -> dict:
    """Send streaming chat completion request to measure exact client TTFT + engine timings."""
    req_body = dict(payload)
    req_body["stream"] = True
    req_body["stream_options"] = {"include_usage": True}
    req = urllib.request.Request(
        base_url.rstrip("/") + "/v1/chat/completions",
        data=json.dumps(req_body).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    t0 = time.perf_counter()
    ttft = None
    content_parts: list[str] = []
    reasoning_parts: list[str] = []
    timings: dict = {}
    usage: dict = {}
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
            if obj.get("timings"):
                timings = obj["timings"]
            if obj.get("usage"):
                usage = obj["usage"]
            choices = obj.get("choices") or []
            if choices:
                c0 = choices[0]
                if c0.get("finish_reason"):
                    finish_reason = c0["finish_reason"]
                delta = c0.get("delta") or {}
                c_piece = delta.get("content") or ""
                r_piece = delta.get("reasoning_content") or ""
                if (c_piece or r_piece) and ttft is None:
                    ttft = time.perf_counter() - t0
                if c_piece:
                    content_parts.append(c_piece)
                if r_piece:
                    reasoning_parts.append(r_piece)

    wall = time.perf_counter() - t0
    if ttft is None:
        ttft = wall

    # Fallback to non-streaming if server didn't emit timings in SSE chunks
    if not timings:
        req_ns = urllib.request.Request(
            base_url.rstrip("/") + "/v1/chat/completions",
            data=json.dumps({**payload, "stream": False}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )
        t0 = time.perf_counter()
        with urllib.request.urlopen(req_ns, timeout=timeout) as resp:
            ns_obj = json.load(resp)
        wall = time.perf_counter() - t0
        timings = ns_obj.get("timings") or {}
        usage = ns_obj.get("usage") or {}
        c0 = (ns_obj.get("choices") or [{}])[0]
        finish_reason = c0.get("finish_reason")
        msg = c0.get("message") or {}
        content_text = msg.get("content") or ""
        reasoning_text = msg.get("reasoning_content") or ""
    else:
        content_text = "".join(content_parts)
        reasoning_text = "".join(reasoning_parts)

    full_text = content_text + reasoning_text
    return {
        "content_text": content_text,
        "reasoning_text": reasoning_text,
        "timings": timings,
        "usage": usage,
        "finish_reason": finish_reason,
        "wall_s": wall,
        "ttft_s": ttft,
        "text_len": len(full_text),
        "sha256": hashlib.sha256(full_text.encode("utf-8")).hexdigest()[:16],
        "nonempty": bool(full_text.strip()),
    }


def extract_metrics_row(res: dict) -> dict:
    tm = res.get("timings") or {}
    usage = res.get("usage") or {}
    prompt_n = tm.get("prompt_n")
    if prompt_n is None:
        prompt_n = usage.get("prompt_tokens", 0)
    cache_n = tm.get("cache_n", 0) or 0
    prompt_ms = float(tm.get("prompt_ms") or 0.0)
    prefill_tps = tm.get("prompt_per_second")
    if prefill_tps is None:
        prefill_tps = (1000.0 * prompt_n / prompt_ms) if (prompt_n and prompt_ms > 0) else 0.0

    pred_n = tm.get("predicted_n")
    if pred_n is None:
        pred_n = usage.get("completion_tokens", 0)
    pred_ms = float(tm.get("predicted_ms") or 0.0)
    decode_tps = tm.get("predicted_per_second")
    if decode_tps is None:
        decode_tps = (1000.0 * pred_n / pred_ms) if (pred_n and pred_ms > 0) else 0.0

    draft_n = int(tm.get("draft_n") or 0)
    draft_acc = int(tm.get("draft_n_accepted") or 0)
    ttft_s = float(res.get("ttft_s") or 0.0)
    wall_s = float(res.get("wall_s") or 0.0)

    return {
        "ttft_ms": round(ttft_s * 1000.0, 1),
        "ttft_s": round(ttft_s, 4),
        "wall_s": round(wall_s, 3),
        "prompt_n": int(prompt_n or 0),
        "cache_n": int(cache_n),
        "prompt_ms": round(prompt_ms, 1),
        "prefill_tok_s": round(float(prefill_tps or 0.0), 2),
        "predicted_n": int(pred_n or 0),
        "predicted_ms": round(pred_ms, 1),
        "decode_tok_s": round(float(decode_tps or 0.0), 2),
        "draft_n": draft_n,
        "draft_accepted": draft_acc,
        "draft_accept_pct": round(100.0 * draft_acc / draft_n, 1) if draft_n > 0 else 0.0,
        "finish_reason": res.get("finish_reason"),
        "sha256": res.get("sha256"),
        "nonempty": bool(res.get("nonempty")),
    }


# ---------------------------------------------------------------------------
# Prompt Plan Construction & Upfront BPE Equality Verification
# ---------------------------------------------------------------------------
def build_benchmark_plan(
    tok,
    modes: list[str],
    run_tag: str,
    scales: list[int],
    turn2_tokens: int,
    rounds: int,
) -> dict:
    """Build all prompts for Phases 1..4 and assert exact BPE token equality across all 3 modes."""
    # Verify single-token invariant on TAG_ALPHABET
    sample_hdrs = {m: len(tok.encode(make_slot_header(run_tag, ROUTING_MODES[m][2], 0))) for m in modes}
    if len(set(sample_hdrs.values())) != 1:
        raise AssertionError(f"Slot header token length mismatch across modes: {sample_hdrs}")

    case_counter = 1
    phase1_cases = []
    turn1_instruction = (
        "Instruction: Write a thorough, continuous technical audit report (at least 400 words) "
        "analyzing latency distribution, shard balance, and potential anomalies in the synthetic log table above. "
        "Begin immediately with detailed prose and do not stop early."
    )
    for s_idx, scale in enumerate(scales):
        target_user_tok = max(32, scale - CHAT_TEMPLATE_OVERHEAD)
        sample_hdr = make_slot_header(run_tag, ROUTING_MODES[modes[0]][2], case_counter)
        body, bpe_len = build_exact_length_body(
            tok,
            target_user_tok,
            sample_hdr,
            turn1_instruction,
            block_offset=100000 * (s_idx + 1),
        )
        prompts_by_mode = assert_identical_bpe_across_modes(
            tok, modes, run_tag, case_counter, body, f"phase1_scale_{scale}"
        )
        phase1_cases.append(
            {
                "case_index": case_counter,
                "target_scale": scale,
                "bpe_user_tokens": bpe_len,
                "mode_order": rotated_modes(modes, s_idx),
                "prompts": {m: prompts_by_mode[m][0] for m in modes},
            }
        )
        case_counter += 1

    # Phase 2 Turn 2 message (identical string across all 3 modes -> guaranteed identical turn_new_prompt_n!)
    turn2_instruction = (
        "Now write a complete, well-typed Python 3 script that parses both log tables above, "
        "aggregates p50/p95/p99 latency per subsystem and shard, detects outliers, and formats a summary table."
    )
    turn2_hdr = f"[TURN2_APPEND_TAG: {run_tag}]"
    turn2_target_user = max(64, turn2_tokens - 6)  # ~6 template/turn tokens on Turn 2
    turn2_body, turn2_bpe_len = build_exact_length_body(
        tok,
        turn2_target_user,
        turn2_hdr,
        turn2_instruction,
        block_offset=900000,
    )
    turn2_full = f"{turn2_hdr}\n{turn2_body}"
    assert len(tok.encode(turn2_full)) == turn2_bpe_len

    # Phase 3: Short Greedy Decode (3 prompts x rounds, counterbalanced reverse order across rounds)
    phase3_cases = []
    for rnd in range(1, rounds + 1):
        order = ["exact", "fast", "default"] if (rnd % 2 == 1) else ["default", "fast", "exact"]
        order = [m for m in order if m in modes]
        for pname, ptext in DECODE_PROMPTS:
            prompts_by_mode = assert_identical_bpe_across_modes(
                tok, modes, run_tag, case_counter, ptext, f"phase3_r{rnd}_{pname}"
            )
            phase3_cases.append(
                {
                    "case_index": case_counter,
                    "round": rnd,
                    "prompt_name": pname,
                    "bpe_user_tokens": next(iter(prompts_by_mode.values()))[1],
                    "mode_order": order,
                    "prompts": {m: prompts_by_mode[m][0] for m in modes},
                }
            )
            case_counter += 1

    # Phase 4: Production <think> Sampled Reasoning + Code Decode (3 prompts x 3 modes rotated)
    phase4_cases = []
    for p_idx, (pname, ptext) in enumerate(REASONING_DECODE_PROMPTS):
        prompts_by_mode = assert_identical_bpe_across_modes(
            tok, modes, run_tag, case_counter, ptext, f"phase4_{pname}"
        )
        phase4_cases.append(
            {
                "case_index": case_counter,
                "prompt_name": pname,
                "bpe_user_tokens": next(iter(prompts_by_mode.values()))[1],
                "mode_order": rotated_modes(modes, p_idx),
                "prompts": {m: prompts_by_mode[m][0] for m in modes},
            }
        )
        case_counter += 1

    return {
        "slot_header_tokens": next(iter(sample_hdrs.values())),
        "bpe_token_equality_verified": True,
        "phase1": phase1_cases,
        "phase2": {
            "base_scale": max(scales) if scales else 32768,
            "target_turn2_tokens": turn2_tokens,
            "bpe_user_tokens": turn2_bpe_len,
            "turn2_prompt": turn2_full,
        },
        "phase3": phase3_cases,
        "phase4": phase4_cases,
    }


# ---------------------------------------------------------------------------
# Fairness Verification & Markdown Summary Generation
# ---------------------------------------------------------------------------
def compute_fairness_audit(results: list[dict], modes: list[str]) -> dict:
    fresh_phases = {"phase1_prefill_scaling", "phase3_short_greedy", "phase4_sampled_think"}
    fresh_rows = [r for r in results if r.get("phase") in fresh_phases]
    cache_nonzero = [
        {
            "phase": r.get("phase"),
            "key": r.get("case_key"),
            "routing": r.get("routing"),
            "cache_n": r.get("cache_n"),
        }
        for r in fresh_rows
        if (r.get("cache_n") or 0) != 0
    ]

    grouped: dict[tuple[str, str], dict[str, int]] = {}
    for r in fresh_rows:
        k = (str(r.get("phase")), str(r.get("case_key")))
        grouped.setdefault(k, {})[str(r.get("routing"))] = int(r.get("prompt_n") or 0)

    prompt_n_mismatches = []
    for (ph, ck), mp in grouped.items():
        if len(set(mp.values())) > 1:
            prompt_n_mismatches.append({"phase": ph, "case_key": ck, "prompt_n_by_mode": mp})

    return {
        "fresh_requests_checked": len(fresh_rows),
        "all_fresh_cache_n_zero": len(cache_nonzero) == 0,
        "cache_n_nonzero_cases": cache_nonzero,
        "groups_checked": len(grouped),
        "server_prompt_n_exact_match": len(prompt_n_mismatches) == 0,
        "prompt_n_mismatches": prompt_n_mismatches,
        "modes": modes,
    }


def _fmt_ratio(val: float, base: float) -> str:
    if base <= 0 or val <= 0:
        return "-"
    return f"{val / base:.2f}x"


def format_summary_markdown(report: dict) -> str:
    results = report.get("results") or []
    modes = report.get("modes") or ["default", "fast", "exact"]
    audit = report.get("fairness_audit") or compute_fairness_audit(results, modes)

    lines: list[str] = []
    lines.append("# 3-Mode Routing Identical-Condition Performance Summary")
    lines.append(
        f"- **Model**: `{report.get('base_model', 'unknown')}` | "
        f"**Run ID**: `{report.get('run_id', '')}` | "
        f"**Tokenizer**: `{report.get('tokenizer_backend', '')}`"
    )
    lines.append(
        f"- **Fairness Audit**: BPE pre-flight exact match=`{report.get('bpe_token_equality_verified', False)}`, "
        f"Server `prompt_n` exact match=`{audit['server_prompt_n_exact_match']}` "
        f"({audit['groups_checked']} groups), "
        f"All fresh `cache_n == 0`=`{audit['all_fresh_cache_n_zero']}` "
        f"({audit['fresh_requests_checked']} fresh reqs)"
    )

    # Phase 1: Prefill / TTFT / Greedy Decode Scaling
    p1 = [r for r in results if r.get("phase") == "phase1_prefill_scaling"]
    if p1:
        scales = sorted({int(r["target_scale"]) for r in p1})
        by_sm = {(int(r["target_scale"]), r["routing"]): r for r in p1}
        lines.append("")
        lines.append("## Phase 1: Fresh Prefill / TTFT / Greedy Decode Scaling (`cache_n=0`, `max_tokens=128`, `T=0`)")
        hdr = "| Scale | `prompt_n` | " + " | ".join(
            f"{m} Prefill (t/s) / TTFT (ms) / Dec (t/s)" for m in modes
        ) + " |"
        sep = "|---:|---:|" + "|".join(["---"] * len(modes)) + "|"
        lines.append(hdr)
        lines.append(sep)
        for sc in scales:
            pns = sorted({by_sm[(sc, m)]["prompt_n"] for m in modes if (sc, m) in by_sm})
            pn_disp = str(pns[0]) if len(pns) == 1 else "/".join(map(str, pns))
            cells = []
            for m in modes:
                r = by_sm.get((sc, m))
                if not r:
                    cells.append("-")
                else:
                    cells.append(
                        f"{r['prefill_tok_s']:.1f} t/s / {r['ttft_ms']:.0f} ms / **{r['decode_tok_s']:.1f}** t/s"
                    )
            lines.append(f"| {sc:,} | {pn_disp} | " + " | ".join(cells) + " |")

    # Phase 2: Long-Context KV Cache Reuse Multi-Turn
    p2 = [r for r in results if r.get("phase") == "phase2_cached_multiturn"]
    if p2:
        by_m = {r["routing"]: r for r in p2}
        lines.append("")
        lines.append("## Phase 2: Long-Context 32K KV Cache Reuse + 1K Append + 256 Greedy Decode")
        lines.append("| Mode | Reused `cache_n` | New `prompt_n` | Turn Prefill (ms) | Turn Prefill (t/s) | TTFT (ms) | 33K Decode (t/s) | vs `exact` |")
        lines.append("|---|---:|---:|---:|---:|---:|---:|---:|")
        exact_dec = by_m.get("exact", {}).get("decode_tok_s", 0.0)
        for m in modes:
            r = by_m.get(m)
            if not r:
                continue
            lines.append(
                f"| `{m}` | {r['cache_n']:,} | {r['prompt_n']:,} | {r['prompt_ms']:.1f} | "
                f"{r['prefill_tok_s']:.1f} | {r['ttft_ms']:.1f} | **{r['decode_tok_s']:.2f}** | "
                f"{_fmt_ratio(r['decode_tok_s'], exact_dec)} |"
            )

    # Phase 3: Short Greedy Decode (2 Counterbalanced Rounds)
    p3 = [r for r in results if r.get("phase") == "phase3_short_greedy"]
    if p3:
        lines.append("")
        lines.append("## Phase 3: Short Greedy Decode (`T=0, seed=42, effort=none, 256 tok`, Counterbalanced Rounds)")
        lines.append("| Mode | Runs | Median Dec (t/s) | Aggregate Dec (t/s) | vs `exact` | Median TTFT (ms) | Total Tok |")
        lines.append("|---|---:|---:|---:|---:|---:|---:|")
        agg_by_mode: dict[str, float] = {}
        stats_rows = []
        for m in modes:
            mr = [r for r in p3 if r["routing"] == m]
            if not mr:
                continue
            med_dec = statistics.median(r["decode_tok_s"] for r in mr)
            tot_tok = sum(r["predicted_n"] for r in mr)
            tot_ms = sum(r["predicted_ms"] for r in mr)
            agg_dec = (1000.0 * tot_tok / tot_ms) if tot_ms > 0 else 0.0
            med_ttft = statistics.median(r["ttft_ms"] for r in mr)
            agg_by_mode[m] = agg_dec
            stats_rows.append((m, len(mr), med_dec, agg_dec, med_ttft, tot_tok))
        exact_agg = agg_by_mode.get("exact", 0.0)
        for m, cnt, med_dec, agg_dec, med_ttft, tot_tok in stats_rows:
            lines.append(
                f"| `{m}` | {cnt} | {med_dec:.2f} | **{agg_dec:.2f}** | "
                f"{_fmt_ratio(agg_dec, exact_agg)} | {med_ttft:.1f} | {tot_tok} |"
            )

    # Phase 4: Production <think> Sampled Reasoning + Code Decode
    p4 = [r for r in results if r.get("phase") == "phase4_sampled_think"]
    if p4:
        lines.append("")
        lines.append("## Phase 4: Production `<think>` Sampled Reasoning + Code (`T=1.0, top_p=0.95, effort=high, 512 tok`)")
        lines.append("| Mode | Runs | Median Dec (t/s) | Aggregate Dec (t/s) | vs `exact` | Median TTFT (ms) | Total Tok |")
        lines.append("|---|---:|---:|---:|---:|---:|---:|")
        agg_by_mode = {}
        stats_rows = []
        for m in modes:
            mr = [r for r in p4 if r["routing"] == m]
            if not mr:
                continue
            med_dec = statistics.median(r["decode_tok_s"] for r in mr)
            tot_tok = sum(r["predicted_n"] for r in mr)
            tot_ms = sum(r["predicted_ms"] for r in mr)
            agg_dec = (1000.0 * tot_tok / tot_ms) if tot_ms > 0 else 0.0
            med_ttft = statistics.median(r["ttft_ms"] for r in mr)
            agg_by_mode[m] = agg_dec
            stats_rows.append((m, len(mr), med_dec, agg_dec, med_ttft, tot_tok))
        exact_agg = agg_by_mode.get("exact", 0.0)
        for m, cnt, med_dec, agg_dec, med_ttft, tot_tok in stats_rows:
            lines.append(
                f"| `{m}` | {cnt} | {med_dec:.2f} | **{agg_dec:.2f}** | "
                f"{_fmt_ratio(agg_dec, exact_agg)} | {med_ttft:.1f} | {tot_tok} |"
            )

        # Per-prompt breakdown for Phase 4
        pnames = [p for p, _ in REASONING_DECODE_PROMPTS if any(r.get("prompt") == p for r in p4)]
        if pnames:
            by_pm = {(r["prompt"], r["routing"]): r for r in p4}
            lines.append("")
            lines.append("### Phase 4 Per-Prompt Breakdown")
            lines.append("| Prompt | `prompt_n` | " + " | ".join(f"{m} (Dec t/s / TTFT ms)" for m in modes) + " |")
            lines.append("|---|---:|" + "|".join(["---"] * len(modes)) + "|")
            for pn in pnames:
                pns = sorted({by_pm[(pn, m)]["prompt_n"] for m in modes if (pn, m) in by_pm})
                pn_disp = str(pns[0]) if len(pns) == 1 else "/".join(map(str, pns))
                cells = []
                for m in modes:
                    r = by_pm.get((pn, m))
                    cells.append(f"{r['decode_tok_s']:.2f} t/s / {r['ttft_ms']:.0f} ms ({r['predicted_n']}t)" if r else "-")
                lines.append(f"| `{pn}` | {pn_disp} | " + " | ".join(cells) + " |")

    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Offline CPU-Only Self-Test
# ---------------------------------------------------------------------------
def self_test(tokenizer_dir: Path) -> None:
    """Verify BPE tokenizer loading, 0-token exact prompt equality across all 3 modes & 4 phases,
    target context length calibration, and Markdown summary generation without touching GPU/8150."""
    tok = load_bpe_tokenizer(tokenizer_dir)
    modes = ["default", "fast", "exact"]
    scales = [96, 1024, 4096, 16384, 32768]
    run_tag = make_run_tag("selftest-run-2026")

    # Verify all letters in TAG_ALPHABET yield identical 1-token length with leading space
    alpha_lens = {ch: len(tok.encode(" " + ch)) for ch in TAG_ALPHABET}
    assert all(v == 1 for v in alpha_lens.values()), f"Non-1-token tag letters: {alpha_lens}"

    plan = build_benchmark_plan(tok, modes, run_tag, scales, turn2_tokens=1024, rounds=2)
    assert plan["bpe_token_equality_verified"] is True

    # Verify Phase 1 scale calibration accuracy and 0-token mode equality
    for c in plan["phase1"]:
        expected_user = c["target_scale"] - CHAT_TEMPLATE_OVERHEAD
        assert abs(c["bpe_user_tokens"] - expected_user) <= 4, (
            f"Scale {c['target_scale']}: got bpe_user_tokens={c['bpe_user_tokens']}, expected ~{expected_user}"
        )
        lens = [len(tok.encode(c["prompts"][m])) for m in modes]
        assert len(set(lens)) == 1, f"Phase 1 mismatch at scale {c['target_scale']}: {lens}"

    # Verify Phase 2 Turn 2 target length
    assert abs(plan["phase2"]["bpe_user_tokens"] - (1024 - 6)) <= 4, plan["phase2"]["bpe_user_tokens"]

    # Verify Phase 3 counterbalancing (Round 1 exact->fast->default, Round 2 default->fast->exact)
    r1_orders = {tuple(c["mode_order"]) for c in plan["phase3"] if c["round"] == 1}
    r2_orders = {tuple(c["mode_order"]) for c in plan["phase3"] if c["round"] == 2}
    assert r1_orders == {("exact", "fast", "default")}, r1_orders
    assert r2_orders == {("default", "fast", "exact")}, r2_orders
    for c in plan["phase3"] + plan["phase4"]:
        lens = [len(tok.encode(c["prompts"][m])) for m in modes]
        assert len(set(lens)) == 1, f"Mismatch on {c['prompt_name']}: {lens}"

    # Synthesize a mock report and verify fairness audit + Markdown summary
    mock_results = []
    for c in plan["phase1"]:
        for idx, m in enumerate(c["mode_order"]):
            pn = c["bpe_user_tokens"] + CHAT_TEMPLATE_OVERHEAD
            mock_results.append(
                {
                    "phase": "phase1_prefill_scaling",
                    "case_key": f"scale_{c['target_scale']}",
                    "target_scale": c["target_scale"],
                    "routing": m,
                    "prompt_n": pn,
                    "cache_n": 0,
                    "prompt_ms": round(pn / (1200.0 + idx * 50.0) * 1000.0, 1),
                    "prefill_tok_s": round(1200.0 + idx * 50.0, 2),
                    "ttft_ms": round(pn / (1200.0 + idx * 50.0) * 1000.0 + 25.0, 1),
                    "predicted_n": 128,
                    "predicted_ms": round(128.0 / (42.0 + (2 - idx) * 6.0) * 1000.0, 1),
                    "decode_tok_s": round(42.0 + (2 - idx) * 6.0, 2),
                }
            )
    for m, dec in [("default", 39.5), ("fast", 37.2), ("exact", 31.8)]:
        mock_results.append(
            {
                "phase": "phase2_cached_multiturn",
                "case_key": "cached_32768_plus_1024",
                "routing": m,
                "cache_n": 32896,
                "prompt_n": 1024,
                "prompt_ms": 980.0,
                "prefill_tok_s": 1044.9,
                "ttft_ms": 1012.3,
                "predicted_n": 256,
                "predicted_ms": round(256.0 / dec * 1000.0, 1),
                "decode_tok_s": dec,
            }
        )
    for c in plan["phase3"]:
        for m, dec in [("default", 62.0), ("fast", 58.0), ("exact", 46.0)]:
            mock_results.append(
                {
                    "phase": "phase3_short_greedy",
                    "case_key": f"r{c['round']}_{c['prompt_name']}",
                    "round": c["round"],
                    "prompt": c["prompt_name"],
                    "routing": m,
                    "prompt_n": c["bpe_user_tokens"] + CHAT_TEMPLATE_OVERHEAD,
                    "cache_n": 0,
                    "ttft_ms": 120.0,
                    "predicted_n": 256,
                    "predicted_ms": round(256.0 / dec * 1000.0, 1),
                    "decode_tok_s": dec,
                }
            )
    for c in plan["phase4"]:
        for m, dec in [("default", 51.0), ("fast", 48.0), ("exact", 38.0)]:
            mock_results.append(
                {
                    "phase": "phase4_sampled_think",
                    "case_key": c["prompt_name"],
                    "prompt": c["prompt_name"],
                    "routing": m,
                    "prompt_n": c["bpe_user_tokens"] + CHAT_TEMPLATE_OVERHEAD,
                    "cache_n": 0,
                    "ttft_ms": 140.0,
                    "predicted_n": 512,
                    "predicted_ms": round(512.0 / dec * 1000.0, 1),
                    "decode_tok_s": dec,
                }
            )

    audit = compute_fairness_audit(mock_results, modes)
    assert audit["all_fresh_cache_n_zero"] is True, audit
    assert audit["server_prompt_n_exact_match"] is True, audit

    mock_report = {
        "run_id": "selftest",
        "base_model": "mock-deepseek-v4.1",
        "tokenizer_backend": tok.backend,
        "modes": modes,
        "bpe_token_equality_verified": True,
        "fairness_audit": audit,
        "results": mock_results,
    }
    with tempfile.TemporaryDirectory(prefix="bench3m_") as td:
        p = Path(td) / "mock.json"
        p.write_text(json.dumps(mock_report, indent=2), encoding="utf-8")
        md = format_summary_markdown(json.loads(p.read_text(encoding="utf-8")))
        assert "Phase 1:" in md and "Phase 2:" in md and "Phase 3:" in md and "Phase 4:" in md

    print(
        f"bench_3modes_perf.py self-test OK | tokenizer={tok.backend} | "
        f"slot_hdr_toks={plan['slot_header_tokens']} | "
        f"phase1_bpe={[c['bpe_user_tokens'] for c in plan['phase1']]} | "
        f"turn2_bpe={plan['phase2']['bpe_user_tokens']}"
    )


# ---------------------------------------------------------------------------
# Main Runner
# ---------------------------------------------------------------------------
def main() -> None:
    ap = argparse.ArgumentParser(description="100% Apples-to-Apples 3-Mode Routing Performance Suite")
    ap.add_argument("--url", default="http://127.0.0.1:8150")
    ap.add_argument("--out", default=str(DEFAULT_OUT_PATH))
    ap.add_argument("--tokenizer", default=str(DEFAULT_TOKENIZER_DIR))
    ap.add_argument("--modes", default="default,fast,exact")
    ap.add_argument("--scales", default="96,1024,4096,16384,32768")
    ap.add_argument("--turn2-tokens", type=int, default=1024)
    ap.add_argument("--phase1-max-tokens", type=int, default=128)
    ap.add_argument("--phase2-max-tokens", type=int, default=256)
    ap.add_argument("--phase3-max-tokens", type=int, default=256)
    ap.add_argument("--phase4-max-tokens", type=int, default=512)
    ap.add_argument("--rounds", type=int, default=2)
    ap.add_argument("--only", default="", help="Comma-separated phases to run: 1,2,3,4")
    ap.add_argument("--no-warmup", action="store_true")
    ap.add_argument("--timeout", type=int, default=3600)
    ap.add_argument("--summary", metavar="JSON_PATH", help="Print Markdown comparison table from saved JSON")
    ap.add_argument("--self-test", action="store_true", help="Run CPU-only BPE & summary self-test")
    args = ap.parse_args()

    tok_dir = Path(args.tokenizer)
    if not tok_dir.is_absolute():
        tok_dir = REPO_ROOT / tok_dir

    if args.self_test:
        self_test(tok_dir)
        return

    if args.summary:
        data = json.loads(Path(args.summary).read_text(encoding="utf-8"))
        print(format_summary_markdown(data))
        return

    modes = [m.strip() for m in args.modes.split(",") if m.strip()]
    for m in modes:
        if m not in ROUTING_MODES:
            raise SystemExit(f"Unknown routing mode: {m!r} (valid: default, fast, exact)")
    scales = [int(x.strip()) for x in args.scales.split(",") if x.strip()]
    if args.only:
        phase_set = {x.strip() for x in args.only.split(",") if x.strip()}
    else:
        phase_set = {"1", "2", "3", "4"}

    # 1. Load local/tokenizer and verify 0-token BPE equality upfront
    tok = load_bpe_tokenizer(tok_dir)
    run_id = uuid.uuid4().hex[:10]
    run_tag = make_run_tag(run_id)
    plan = build_benchmark_plan(tok, modes, run_tag, scales, args.turn2_tokens, args.rounds)
    print(
        f"[bench_3modes_perf] tokenizer={tok.backend} BPE_EQUALITY_ASSERTED=True "
        f"run_id={run_id} run_tag='{run_tag}' modes={modes} phases={sorted(phase_set)}",
        flush=True,
    )

    # 2. Query /health for base model name
    with urllib.request.urlopen(args.url.rstrip("/") + "/health", timeout=15) as r:
        health = json.load(r)
    base_model = health["model"]
    for suf in ("-exact", "-fast"):
        if base_model.endswith(suf):
            base_model = base_model[: -len(suf)]

    def model_and_tune(rmode: str) -> tuple[str, dict[str, float]]:
        suffix, tune, _ = ROUTING_MODES[rmode]
        return base_model + suffix, dict(tune)

    report: dict = {
        "run_id": run_id,
        "run_tag": run_tag,
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "url": args.url,
        "base_model": base_model,
        "modes": modes,
        "tokenizer_dir": str(tok_dir),
        "tokenizer_backend": tok.backend,
        "bpe_token_equality_verified": True,
        "slot_header_tokens": plan["slot_header_tokens"],
        "config": {
            "scales": scales,
            "turn2_tokens": args.turn2_tokens,
            "phase1_max_tokens": args.phase1_max_tokens,
            "phase2_max_tokens": args.phase2_max_tokens,
            "phase3_max_tokens": args.phase3_max_tokens,
            "phase4_max_tokens": args.phase4_max_tokens,
            "rounds": args.rounds,
            "phases": sorted(phase_set),
        },
        "health": health,
        "results": [],
    }

    def save_checkpoint() -> None:
        report["fairness_audit"] = compute_fairness_audit(report["results"], modes)
        out_p = Path(args.out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    # Warmup (discarded from phase summaries)
    if not args.no_warmup:
        for idx, rmode in enumerate([m for m in ["exact", "fast", "default"] if m in modes]):
            mname, tune = model_and_tune(rmode)
            hdr = make_slot_header(run_tag, ROUTING_MODES[rmode][2], 9000 + idx)
            res = post_chat_stream(
                args.url,
                {
                    "model": mname,
                    "messages": [{"role": "user", "content": f"{hdr}\nReply with the word READY."}],
                    "max_tokens": 16,
                    "temperature": 0,
                    "seed": 42,
                    "reasoning_effort": "none",
                    "strata_tune": tune,
                },
                timeout=300,
            )
            row = {"phase": "warmup", "routing": rmode, "model": mname, **extract_metrics_row(res)}
            report["results"].append(row)
            print(json.dumps(row, ensure_ascii=False), flush=True)

    # Phase 1 (& chained Phase 2 on max scale so 32K KV cache is hot for each mode!)
    max_scale = max(scales) if scales else 32768
    if "1" in phase_set or "2" in phase_set:
        for c in plan["phase1"]:
            sc = c["target_scale"]
            run_p1 = "1" in phase_set or ("2" in phase_set and sc == max_scale)
            if not run_p1:
                continue
            for rmode in c["mode_order"]:
                mname, tune = model_and_tune(rmode)
                user1 = c["prompts"][rmode]
                payload1 = {
                    "model": mname,
                    "messages": [{"role": "user", "content": user1}],
                    "max_tokens": args.phase1_max_tokens,
                    "temperature": 0,
                    "seed": 42,
                    "reasoning_effort": "none",
                    "strata_tune": tune,
                }
                res1 = post_chat_stream(args.url, payload1, timeout=args.timeout)
                row1 = {
                    "phase": "phase1_prefill_scaling",
                    "case_key": f"scale_{sc}",
                    "target_scale": sc,
                    "routing": rmode,
                    "model": mname,
                    "mode_order": c["mode_order"],
                    "bpe_user_tokens": c["bpe_user_tokens"],
                    **extract_metrics_row(res1),
                }
                report["results"].append(row1)
                print(json.dumps(row1, ensure_ascii=False), flush=True)
                save_checkpoint()

                # Immediately run Phase 2 Turn 2 on the hot 32K KV cache before moving to next mode!
                if "2" in phase_set and sc == max_scale:
                    asst1 = res1["content_text"] if res1["content_text"].strip() else "OK"
                    msgs2 = [
                        {"role": "user", "content": user1},
                        {"role": "assistant", "content": asst1},
                        {"role": "user", "content": plan["phase2"]["turn2_prompt"]},
                    ]
                    payload2 = {
                        "model": mname,
                        "messages": msgs2,
                        "max_tokens": args.phase2_max_tokens,
                        "temperature": 0,
                        "seed": 42,
                        "reasoning_effort": "none",
                        "strata_tune": tune,
                    }
                    res2 = post_chat_stream(args.url, payload2, timeout=args.timeout)
                    row2 = {
                        "phase": "phase2_cached_multiturn",
                        "case_key": f"cached_{sc}_plus_{args.turn2_tokens}",
                        "base_scale": sc,
                        "target_turn2_tokens": args.turn2_tokens,
                        "routing": rmode,
                        "model": mname,
                        "bpe_turn2_user_tokens": plan["phase2"]["bpe_user_tokens"],
                        **extract_metrics_row(res2),
                    }
                    report["results"].append(row2)
                    print(json.dumps(row2, ensure_ascii=False), flush=True)
                    save_checkpoint()

    # Phase 3: Short Greedy Decode (3 domains x counterbalanced rounds x 3 modes)
    if "3" in phase_set:
        for c in plan["phase3"]:
            for rmode in c["mode_order"]:
                mname, tune = model_and_tune(rmode)
                payload = {
                    "model": mname,
                    "messages": [{"role": "user", "content": c["prompts"][rmode]}],
                    "max_tokens": args.phase3_max_tokens,
                    "temperature": 0,
                    "seed": 42,
                    "reasoning_effort": "none",
                    "strata_tune": tune,
                }
                res = post_chat_stream(args.url, payload, timeout=args.timeout)
                row = {
                    "phase": "phase3_short_greedy",
                    "case_key": f"r{c['round']}_{c['prompt_name']}",
                    "round": c["round"],
                    "prompt": c["prompt_name"],
                    "routing": rmode,
                    "model": mname,
                    "mode_order": c["mode_order"],
                    "bpe_user_tokens": c["bpe_user_tokens"],
                    **extract_metrics_row(res),
                }
                report["results"].append(row)
                print(json.dumps(row, ensure_ascii=False), flush=True)
                save_checkpoint()

    # Phase 4: Production <think> Sampled Reasoning + Code Decode (all 3 modes)
    if "4" in phase_set:
        for c in plan["phase4"]:
            for rmode in c["mode_order"]:
                mname, tune = model_and_tune(rmode)
                payload = {
                    "model": mname,
                    "messages": [{"role": "user", "content": c["prompts"][rmode]}],
                    "max_tokens": args.phase4_max_tokens,
                    "temperature": 1.0,
                    "top_p": 0.95,
                    "seed": 42,
                    "reasoning_effort": "high",
                    "strata_tune": tune,
                }
                res = post_chat_stream(args.url, payload, timeout=args.timeout)
                row = {
                    "phase": "phase4_sampled_think",
                    "case_key": c["prompt_name"],
                    "prompt": c["prompt_name"],
                    "routing": rmode,
                    "model": mname,
                    "mode_order": c["mode_order"],
                    "bpe_user_tokens": c["bpe_user_tokens"],
                    **extract_metrics_row(res),
                }
                report["results"].append(row)
                print(json.dumps(row, ensure_ascii=False), flush=True)
                save_checkpoint()

    save_checkpoint()
    print("\n" + format_summary_markdown(report))
    print(f"\nSaved: {args.out}")


if __name__ == "__main__":
    main()
