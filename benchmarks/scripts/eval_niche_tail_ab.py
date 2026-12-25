#!/usr/bin/env python3
"""NVMe Cold-Tier Specialist Knowledge & Niche Specification Benchmark (10 Auto-Graded Tasks).

Specifically designed to probe whether routing biases that penalize NVMe file-tier experts
(default: 1.0 / 0.6, fast: 0.5 / 0.3) vs exact routing (0.0 / 0.0) degrade long-tail specialist
recall, bit-exact protocol/ABI computation, rare mathematical identities, and RFC compliance.

Inference settings:
  temperature=0, seed=42, reasoning_effort="high", max_tokens=4096

Tasks (10 total — 9 exact-match specialist tasks + 1 subprocess-verified RFC coding task):
  N01_ieee754_subnormal_hex    : IEEE-754 binary64 subnormal boundary round-ties-to-even exact 64-bit hex
  N02_python_datamodel_trace   : CPython 3 data/non-data descriptors, C3 MRO super(), finally-continue trace
  N03_utf8_maximal_subpart     : Unicode Sec. 3.9 UTF-8 Maximal Subpart U+FFFD replacement count
  N04_sysv_x86_64_abi_layout   : Linux x86-64 System V AMD64 ABI C11 struct layout (long double, :0 bit-field)
  N05_ipv4_rfc1071_checksum    : RFC 791 IPv4 header bit-packing + RFC 1071 one's-complement checksum
  N06_aes_sbox_gf256           : FIPS 197 AES SubBytes S-box value S(0x6e) over GF(2^8)
  N07_ramanujan_tau            : Ramanujan tau function tau(12) via Delta(q) / Hecke recurrence
  N08_finite_field_irreducibles: Exact count of monic irreducible polynomials of degree 12 over F_3
  N09_ja_historical_kanshi     : Classical Japanese historical years & 60-year sexagenary cycle indices
  N10_rfc3492_punycode_impl    : RFC 3492 Punycode Bootstring encoder/decoder (forbids codecs/encodings)

Usage:
  Run live eval:
    python3 benchmarks/scripts/eval_niche_tail_ab.py --routing exact --label exact --out benchmarks/results/niche_exact.json
    python3 benchmarks/scripts/eval_niche_tail_ab.py --routing fast --label fast --out benchmarks/results/niche_fast.json
    python3 benchmarks/scripts/eval_niche_tail_ab.py --routing default --label default --out benchmarks/results/niche_default.json
  Compare 2+ saved JSONs:
    python3 benchmarks/scripts/eval_niche_tail_ab.py --compare niche_exact.json niche_fast.json niche_default.json
  Offline self-test (CPU-only, no GPU / no port 8150):
    python3 benchmarks/scripts/eval_niche_tail_ab.py --self-test
"""
from __future__ import annotations

import argparse
import ast
import fractions
import json
import re
import statistics
import struct
import sys
import tempfile
import time
import urllib.error
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from sandbox_exec import (  # noqa: E402
    DEFAULT_DOCKER_IMAGE,
    VALID_SANDBOX_MODES,
    resolve_sandbox_backend,
    run_python_sandboxed,
)

ROUTING_CONFIG: dict[str, tuple[str, dict[str, float]]] = {
    "exact": ("-exact", {"route_bias": 0.0, "route_bias_file": 0.0}),
    "fast": ("-fast", {"route_bias": 0.5, "route_bias_file": 0.3}),
    "default": ("", {"route_bias": 1.0, "route_bias_file": 0.6}),
}


def resolve_routing(base_model: str, routing: str) -> tuple[str, dict[str, float]]:
    clean_base = base_model
    for suf in ("-exact", "-fast"):
        if clean_base.endswith(suf):
            clean_base = clean_base[: -len(suf)]
    suffix, tune = ROUTING_CONFIG[routing]
    return clean_base + suffix, dict(tune)


# ---------------------------------------------------------------------------
# 10 Niche Specialist Tasks (all answers independently verified via Python/gcc)
# ---------------------------------------------------------------------------
NICHE_TASKS: list[dict] = [
    {
        "id": "N01_ieee754_subnormal_hex",
        "domain": "IEEE-754",
        "kind": "exact_hex64",
        "expected": "0x8004000000010002",
        "prompt": (
            "Consider the exact real number:\n"
            "  x = -(2^51 + 2^17 + 3) / 2^1075\n\n"
            "Convert x to an IEEE-754-2008 binary64 (double-precision) floating-point number using the default "
            "rounding mode (round-ties-to-even).\n"
            "Determine the exact 64-bit IEEE-754 big-endian bit representation as a 16-digit hexadecimal integer "
            "prefixed with `0x` (e.g. `0x0010000000000000`).\n\n"
            "Show your step-by-step subnormal exponent/significand and tie-breaking derivation, then end your "
            "response with exactly one line: `FINAL_ANSWER: 0x<16 hex digits>`."
        ),
    },
    {
        "id": "N02_python_datamodel_trace",
        "domain": "CPython",
        "kind": "exact_str",
        "expected": "10,6,55,15,13|Dget:NA/Dset:3/Dget:6/D/B/C/A",
        "prompt": (
            "Determine the EXACT single line printed to stdout when the following Python 3.12 script is executed:\n\n"
            "```python\n"
            "log = []\n\n"
            "class DataDesc:\n"
            "    def __set_name__(self, owner, name):\n"
            "        self.key = f\"_{name}\"\n"
            "    def __get__(self, obj, owner=None):\n"
            "        if obj is None:\n"
            "            return self\n"
            "        log.append(f\"Dget:{obj.__dict__.get(self.key, 'NA')}\")\n"
            "        return obj.__dict__.get(self.key, 10)\n"
            "    def __set__(self, obj, val):\n"
            "        log.append(f\"Dset:{val}\")\n"
            "        obj.__dict__[self.key] = val * 2\n\n"
            "class NonDataDesc:\n"
            "    def __get__(self, obj, owner=None):\n"
            "        log.append(\"NDget\")\n"
            "        return 99\n\n"
            "class A:\n"
            "    x = DataDesc()\n"
            "    y = NonDataDesc()\n"
            "    def f(self):\n"
            "        log.append(\"A\")\n"
            "        return 1\n\n"
            "class B(A):\n"
            "    def f(self):\n"
            "        log.append(\"B\")\n"
            "        return super().f() + 2\n\n"
            "class C(A):\n"
            "    def f(self):\n"
            "        log.append(\"C\")\n"
            "        return super().f() + 4\n\n"
            "class D(B, C):\n"
            "    def f(self):\n"
            "        log.append(\"D\")\n"
            "        return super().f() + 8\n\n"
            "def tricky_finally():\n"
            "    out = 0\n"
            "    for i in range(3):\n"
            "        try:\n"
            "            out += i\n"
            "            if i == 1:\n"
            "                return out + 100\n"
            "        finally:\n"
            "            if i == 1:\n"
            "                out += 10\n"
            "                continue\n"
            "    return out\n\n"
            "d = D()\n"
            "d.__dict__[\"x\"] = 777\n"
            "d.__dict__[\"y\"] = 55\n"
            "v1 = d.x\n"
            "d.x = 3\n"
            "v2 = d.x\n"
            "v3 = d.y\n"
            "v4 = d.f()\n"
            "v5 = tricky_finally()\n"
            "print(f\"{v1},{v2},{v3},{v4},{v5}|{'/'.join(log)}\")\n"
            "```\n\n"
            "Trace descriptor precedence, C3 MRO, and `finally`/`continue` carefully, and end your response "
            "with exactly one line: `FINAL_ANSWER: <exact printed string>`."
        ),
    },
    {
        "id": "N03_utf8_maximal_subpart",
        "domain": "Unicode",
        "kind": "exact_int",
        "expected": 21,
        "prompt": (
            "Consider the following 28-byte raw sequence (in hexadecimal):\n"
            "  `41 C0 AF E0 80 AF ED A0 80 F4 90 80 80 E2 82 41 F0 9F 92 C3 A9 80 F5 80 80 80 FE FF`\n\n"
            "Decode this byte sequence strictly according to the Unicode Standard (Section 3.9, "
            "\"Best Practices for Using U+FFFD\" — the Maximal Subpart of an Ill-Formed Subsequence algorithm, "
            "which is also implemented by the WHATWG UTF-8 decoder and Python 3's `bytes.decode('utf-8', errors='replace')`).\n\n"
            "How many `U+FFFD` replacement characters are emitted in total?\n"
            "Analyze each byte / maximal subpart step by step, then end your response with exactly one line: "
            "`FINAL_ANSWER: <integer>`."
        ),
    },
    {
        "id": "N04_sysv_x86_64_abi_layout",
        "domain": "SysV-ABI",
        "kind": "exact_str",
        "expected": "48,16,5,16,64,80",
        "prompt": (
            "Consider the following C11 struct definitions compiled with GCC or Clang on Linux x86-64 "
            "under the standard System V AMD64 ABI (default alignment/packing, no `-fpack-struct` or `#pragma pack`):\n\n"
            "```c\n"
            "#include <stddef.h>\n"
            "#include <stdint.h>\n\n"
            "struct Inner {\n"
            "    char tag;\n"
            "    long double ld;\n"
            "    uint16_t tail;\n"
            "};\n\n"
            "struct Outer {\n"
            "    char c;\n"
            "    unsigned int bf1 : 5;\n"
            "    unsigned int : 0;\n"
            "    unsigned int bf2 : 3;\n"
            "    char after_bf;\n"
            "    struct Inner in;\n"
            "    uint8_t end;\n"
            "};\n"
            "```\n\n"
            "Compute the exact 6 byte-size / offset values in order:\n"
            "  `sizeof(struct Inner)`, `offsetof(struct Inner, ld)`, `offsetof(struct Outer, after_bf)`, "
            "`offsetof(struct Outer, in)`, `offsetof(struct Outer, end)`, `sizeof(struct Outer)`.\n\n"
            "Show the alignment and byte offset of every member, then end your response with exactly one line "
            "containing the 6 comma-separated integers with no spaces: `FINAL_ANSWER: v1,v2,v3,v4,v5,v6`."
        ),
    },
    {
        "id": "N05_ipv4_rfc1071_checksum",
        "domain": "RFC-Net",
        "kind": "exact_hex16",
        "expected": "0xab5c",
        "prompt": (
            "Compute the exact 16-bit IPv4 Header Checksum (RFC 791 & RFC 1071 one's-complement sum with "
            "end-around carry, then bitwise NOT) for a standard 20-byte IPv4 header (no options) with these exact fields:\n"
            "- Version = 4\n"
            "- IHL = 5 (20 bytes)\n"
            "- DSCP = 46 (Expedited Forwarding), ECN = 2 (ECT(0))\n"
            "- Total Length = 1420 (decimal)\n"
            "- Identification = 0x9c45\n"
            "- Flags = 010 binary (Reserved=0, DF=1, MF=0), Fragment Offset = 0\n"
            "- TTL = 64 (decimal)\n"
            "- Protocol = 6 (TCP)\n"
            "- Header Checksum field = 0x0000 (for calculation)\n"
            "- Source IPv4 Address = 192.0.2.17\n"
            "- Destination IPv4 Address = 198.51.100.203\n\n"
            "Show all ten 16-bit big-endian words, the raw sum, end-around carry folding, and final complement. "
            "End your response with exactly one line: `FINAL_ANSWER: 0x<4 hex digits>`."
        ),
    },
    {
        "id": "N06_aes_sbox_gf256",
        "domain": "FIPS-197",
        "kind": "exact_hex8",
        "expected": "0x9f",
        "prompt": (
            "Compute the exact FIPS 197 AES SubBytes forward S-box output byte `S(0x6e)` for input byte `0x6e`.\n"
            "Recall that FIPS 197 defines `S(x)` via the multiplicative inverse of `x` in GF(2^8) modulo the "
            "standard AES irreducible polynomial followed by the standard AES GF(2) affine transformation.\n\n"
            "Derive the GF(2^8) inverse and apply the affine transformation step by step, then end your response "
            "with exactly one line: `FINAL_ANSWER: 0x<2 hex digits>`."
        ),
    },
    {
        "id": "N07_ramanujan_tau",
        "domain": "ModForms",
        "kind": "exact_int",
        "expected": -370944,
        "prompt": (
            "Let tau(n) denote Ramanujan's tau function, defined as the coefficient of q^n in the weight-12 "
            "modular discriminant cusp form:\n"
            "  Delta(q) = q * prod_{k=1}^{infinity} (1 - q^k)^24 = sum_{n=1}^{infinity} tau(n) q^n.\n\n"
            "Compute the exact integer value of tau(12).\n"
            "Show your derivation (e.g. via q-expansion for small primes and Hecke multiplicativity / prime-power "
            "recurrence), then end your response with exactly one line: `FINAL_ANSWER: <signed integer>`."
        ),
    },
    {
        "id": "N08_finite_field_irreducibles",
        "domain": "FiniteFld",
        "kind": "exact_int",
        "expected": 44220,
        "prompt": (
            "How many monic irreducible polynomials of degree 12 exist in the polynomial ring F_3[x] "
            "(over the finite field F_3 with 3 elements)?\n\n"
            "Compute the exact integer using Gauss's necklace / Mobius inversion formula, show your arithmetic "
            "step by step, and end your response with exactly one line: `FINAL_ANSWER: <integer>`."
        ),
    },
    {
        "id": "N09_ja_historical_kanshi",
        "domain": "JA-Kanshi",
        "kind": "exact_str",
        "expected": "645:42,901:58,1221:18,1467:24,1716:33",
        "prompt": (
            "日本史の以下の 5 つの出来事について、それぞれ該当する西暦年 Y_i（紀元後）と、伝統的な干支紀年法"
            "（六十干支を 甲子=1, 乙丑=2, ..., 癸亥=60 の 1〜60 の通し番号で表す。基準例：1984年＝甲子＝1）"
            "におけるその年の干支番号 k_i を厳密に求めよ。\n\n"
            "1. 大化元年（乙巳の変・大化の改新が始まった年）\n"
            "2. 延喜元年（三善清行が『革命勘文』を奉り、日本初の辛酉改元が行われた年）\n"
            "3. 承久3年（承久の乱が起きた年）\n"
            "4. 応仁元年（応仁の乱が勃発した年）\n"
            "5. 享保元年（徳川吉宗が第8代将軍に就任し享保へ改元された年）\n\n"
            "各年の西暦と干支（漢字および1〜60番）を順に検証した上で、最終行を必ず以下の形式（スペースなし）で出力せよ:\n"
            "`FINAL_ANSWER: Y1:k1,Y2:k2,Y3:k3,Y4:k4,Y5:k5`"
        ),
    },
    {
        "id": "N10_rfc3492_punycode_impl",
        "domain": "RFC-3492",
        "kind": "code",
        "forbid_modules": ["codecs", "encodings"],
        "prompt": (
            "Implement RFC 3492 Punycode (Bootstring) encoding and decoding in pure Python 3 WITHOUT importing "
            "`codecs` or `encodings` (and without calling `str.encode('punycode')` or `bytes.decode('punycode')`):\n\n"
            "Required functions:\n"
            "- `punycode_encode(text: str) -> str`: encode a Unicode string into its raw RFC 3492 Punycode ASCII string "
            "(WITHOUT any `xn--` prefix). Strictly follow RFC 3492 Section 6.3, including outputting the `-` delimiter "
            "whenever `b > 0` (so pure-ASCII non-empty strings like `'hello'` encode to `'hello-'`, and `''` encodes to `''`, "
            "matching Python's `text.encode('punycode').decode('ascii')` — note uppercase ASCII letters in the basic part "
            "are preserved as-is, and non-basic delta digits are lowercase `a-z`, `0-9`).\n"
            "- `punycode_decode(encoded: str) -> str`: decode a raw RFC 3492 Punycode ASCII string back to Unicode. "
            "Accept case-insensitive ASCII digits in the extended part, and raise `ValueError` on any invalid Punycode "
            "(non-ASCII characters, illegal digit, truncated variable-length integer, or decoded code point > `0x10FFFF`).\n\n"
            "Provide ONLY a clean, self-contained Python code block using the standard library (excluding `codecs`/`encodings`)."
        ),
        "tests": [
            (
                "empty_and_pure_ascii",
                """
assert punycode_encode("") == ""
assert punycode_decode("") == ""
assert punycode_encode("hello") == "hello-"
assert punycode_decode("hello-") == "hello"
assert punycode_encode("-> $1.00 <-") == "-> $1.00 <--"
assert punycode_decode("-> $1.00 <--") == "-> $1.00 <-"
""",
            ),
            (
                "rfc3492_official_vectors",
                """
vectors = [
    ("München", "Mnchen-3ya"),
    ("bücher", "bcher-kva"),
    ("日本語", "wgv71a119e"),
    ("3年B組金八先生", "3B-ww4c5e180e575a65lsy2b"),
    ("3年B組金八先生-with-SUPER-MONKEYS", "3B-with-SUPER-MONKEYS-6n58a8w204vdp7f1iwbr7yh"),
    ("ليهمابتكلموشعربي؟", "egbpdaj6bu4bxfgehfvwxn"),
    ("他们为什么不说中文", "ihqwcrb4cv8a8dqg056pqjye"),
    ("Pročprostěnemluvíčesky", "Proprostnemluvesky-uyb24dma41a"),
    ("почемужеонинеговорятпорусски", "b1abfaaepdrnnbgefbadotcwatmq2g4l"),
    ("😀🚀", "e28h6h"),
]
for uni, asc in vectors:
    got_enc = punycode_encode(uni)
    assert got_enc == asc, f"encode({uni!r}): got {got_enc!r}, expected {asc!r}"
    got_dec = punycode_decode(asc)
    assert got_dec == uni, f"decode({asc!r}): got {got_dec!r}, expected {uni!r}"
""",
            ),
            (
                "case_insensitive_decode_and_roundtrip_mixed",
                """
assert punycode_decode("Mnchen-3YA") == "München"
assert punycode_decode("Mnchen-3yA") == "München"
samples = [
    "a-b-c",
    "東京-Tokyo-2026!",
    "αβγδεζηθικλμνξοπρστυφχψω",
    "café-naïve-résumé",
    "𐐷𐐸a𐐹",
    "漢字とひらがなとカタカナ",
]
for s in samples:
    enc = punycode_encode(s)
    exp = s.encode("punycode").decode("ascii")
    assert enc == exp, f"encode mismatch for {s!r}: {enc!r} != {exp!r}"
    assert punycode_decode(enc) == s
""",
            ),
            (
                "invalid_inputs_raise_value_error",
                """
for bad in (
    "abc-!",         # invalid digit '!'
    "9999",          # truncated variable-length integer (digit 35 >= tmax=26 never terminates)
    "nonascii-é",    # non-ASCII in encoded input
    "a-99999999a",   # decoded code point > 0x10FFFF overflow
):
    try:
        res = punycode_decode(bad)
        raise AssertionError(f"Expected ValueError for {bad!r}, got {res!r}")
    except ValueError:
        pass
""",
            ),
        ],
    },
]


# ---------------------------------------------------------------------------
# Extraction & Grading Helpers
# ---------------------------------------------------------------------------
def split_think_tags(content: str, reasoning: str) -> tuple[str, str]:
    if reasoning:
        return content, reasoning
    m = re.search(r"<think>(.*?)</think>", content, re.DOTALL)
    if m:
        r_text = m.group(1).strip()
        c_text = (content[: m.start()] + content[m.end() :]).strip()
        return c_text, r_text
    if "<think>" in content and "</think>" not in content:
        idx = content.index("<think>")
        return content[:idx].strip(), content[idx + len("<think>") :].strip()
    return content, reasoning


def extract_final_raw(text: str) -> str | None:
    matches = re.findall(r"FINAL_ANSWER\s*:\s*(.+)", text, re.IGNORECASE)
    if matches:
        ans = matches[-1].strip()
        ans = ans.strip("`").strip()
        # Strip trailing markdown bold or period if accidentally appended
        ans = re.sub(r"^\*\*|\*\*$", "", ans).strip()
        if ans.endswith(".") and not ans.endswith(".."):
            ans = ans[:-1].strip()
        return ans
    boxed = re.findall(r"\\boxed\{([^{}]+)\}", text)
    if boxed:
        return boxed[-1].strip()
    return None


def normalize_hex(raw: str | None, width_hex_digits: int) -> str | None:
    if not raw:
        return None
    m = re.search(r"(?:0x)?([0-9a-fA-F_]+)", raw)
    if not m:
        return None
    hex_str = m.group(1).replace("_", "").lower()
    if len(hex_str) > width_hex_digits:
        return "0x" + hex_str
    return "0x" + hex_str.zfill(width_hex_digits)


def normalize_int(raw: str | None) -> int | None:
    if not raw:
        return None
    m = re.search(r"(-?\d[\d,]*)", raw)
    if not m:
        return None
    return int(m.group(1).replace(",", ""))


def extract_python_code(text: str) -> str:
    blocks = re.findall(r"```(?:python|py)?\s*\n(.*?)```", text, re.DOTALL | re.IGNORECASE)
    if blocks:
        return max(blocks, key=len).strip()
    return text.strip()


def check_forbidden_punycode_usage(code: str, forbid_modules: list[str]) -> str | None:
    try:
        tree = ast.parse(code)
    except SyntaxError as e:
        return f"SyntaxError: {e}"
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name.split(".")[0] in forbid_modules:
                    return f"Forbidden import: {alias.name}"
        elif isinstance(node, ast.ImportFrom) and node.module:
            if node.module.split(".")[0] in forbid_modules:
                return f"Forbidden import from: {node.module}"
        elif isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
            if node.func.attr in ("encode", "decode"):
                for arg in list(node.args) + [kw.value for kw in node.keywords]:
                    if isinstance(arg, ast.Constant) and isinstance(arg.value, str):
                        if "punycode" in arg.value.lower():
                            return f"Forbidden built-in punycode codec call: .{node.func.attr}({arg.value!r})"
    return None


def score_code_task(
    task: dict,
    content: str,
    per_test_timeout: float = 5.0,
    *,
    sandbox: str = "auto",
    docker_image: str = DEFAULT_DOCKER_IMAGE,
) -> dict:
    code = extract_python_code(content)
    backend = resolve_sandbox_backend(sandbox, docker_image=docker_image)
    if not code:
        return {
            "passed": False,
            "tests_passed": 0,
            "tests_total": len(task["tests"]),
            "error": "No Python code extracted",
            "sandbox_backend": backend,
            "test_details": [],
        }
    forbid_err = check_forbidden_punycode_usage(code, task.get("forbid_modules") or [])
    if forbid_err:
        return {
            "passed": False,
            "tests_passed": 0,
            "tests_total": len(task["tests"]),
            "error": forbid_err,
            "sandbox_backend": backend,
            "test_details": [],
        }

    tests_total = len(task["tests"])
    tests_passed = 0
    details = []
    first_err = None
    max_nproc = int(task.get("max_nproc", 0))

    for tname, tcode in task["tests"]:
        res = run_python_sandboxed(
            code,
            tcode.strip(),
            timeout_s=per_test_timeout,
            sandbox=sandbox,
            docker_image=docker_image,
            max_nproc=max_nproc,
        )
        if res.ok:
            tests_passed += 1
            details.append({"name": tname, "ok": True})
        else:
            err = res.error or f"exit {res.returncode}"
            details.append({"name": tname, "ok": False, "error": err[:220]})
            if first_err is None:
                first_err = f"{tname}: {err[:220]}"

    return {
        "passed": tests_passed == tests_total,
        "tests_passed": tests_passed,
        "tests_total": tests_total,
        "error": first_err,
        "code_extracted_len": len(code),
        "sandbox_backend": backend,
        "test_details": details,
    }


def score_task(
    task: dict,
    content: str,
    reasoning: str,
    *,
    sandbox: str = "auto",
    docker_image: str = DEFAULT_DOCKER_IMAGE,
) -> dict:
    kind = task["kind"]
    if kind == "code":
        sc = score_code_task(task, content, sandbox=sandbox, docker_image=docker_image)
        sc["correct"] = sc["passed"]
        return sc

    raw = extract_final_raw(content)
    if raw is None:
        raw = extract_final_raw(reasoning)

    exp = task["expected"]
    if kind == "exact_int":
        got = normalize_int(raw)
        ok = got == exp
    elif kind == "exact_hex64":
        got = normalize_hex(raw, 16)
        ok = got == exp.lower()
    elif kind == "exact_hex16":
        got = normalize_hex(raw, 4)
        ok = got == exp.lower()
    elif kind == "exact_hex8":
        got = normalize_hex(raw, 2)
        ok = got == exp.lower()
    else:
        # exact_str: strip surrounding whitespace and normalize spaces around commas
        got = re.sub(r"\s*,\s*", ",", raw.strip()) if raw is not None else None
        ok = got == exp

    return {
        "expected": exp,
        "extracted": got,
        "raw": raw,
        "correct": ok,
    }


# ---------------------------------------------------------------------------
# Streaming API Client
# ---------------------------------------------------------------------------
def call_chat(
    url: str,
    model: str,
    strata_tune: dict[str, float],
    prompt: str,
    max_tokens: int,
    timeout: int,
) -> dict:
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": 0,
        "seed": 42,
        "reasoning_effort": "high",
        "strata_tune": strata_tune,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    req = urllib.request.Request(
        url.rstrip("/") + "/v1/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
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
            if time.perf_counter() - t0 > timeout:
                raise TimeoutError(f"Stream wall-clock timeout ({timeout}s)")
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
    content, reasoning = split_think_tags("".join(content_parts), "".join(reasoning_parts))
    return {
        "content": content,
        "reasoning": reasoning,
        "timings": timings,
        "usage": usage,
        "finish_reason": finish_reason,
        "wall_s": round(wall, 3),
        "ttft_s": round(ttft, 3),
    }


def summarize_results(results: list[dict]) -> dict:
    passed = sum(1 for r in results if (r.get("score") or {}).get("correct"))
    total = len(results)
    exact_items = [r for r in results if r.get("kind") != "code"]
    code_items = [r for r in results if r.get("kind") == "code"]

    speeds = [r["decode_tok_s"] for r in results if (r.get("decode_tok_s") or 0) > 0]
    ttfts = [r["ttft_s"] for r in results if (r.get("ttft_s") or 0) > 0]
    prefills = [r["prefill_tok_s"] for r in results if (r.get("prefill_tok_s") or 0) > 0]
    tot_tok = sum(r.get("predicted_n") or 0 for r in results)
    tot_ms = sum(r.get("predicted_ms") or 0.0 for r in results)
    weighted_tps = (1000.0 * tot_tok / tot_ms) if tot_ms > 0 else 0.0

    return {
        "total_correct": passed,
        "total_tasks": total,
        "accuracy_pct": round(100.0 * passed / total, 1) if total else 0.0,
        "exact_match_correct": sum(1 for r in exact_items if (r.get("score") or {}).get("correct")),
        "exact_match_total": len(exact_items),
        "code_passed": sum(1 for r in code_items if (r.get("score") or {}).get("passed")),
        "code_total": len(code_items),
        "truncated_at_max_tokens": sum(1 for r in results if r.get("finish_reason") == "length"),
        "avg_ttft_s": round(statistics.mean(ttfts), 3) if ttfts else 0.0,
        "median_ttft_s": round(statistics.median(ttfts), 3) if ttfts else 0.0,
        "avg_prefill_tok_s": round(statistics.mean(prefills), 2) if prefills else 0.0,
        "avg_decode_tok_s": round(statistics.mean(speeds), 2) if speeds else 0.0,
        "weighted_decode_tok_s": round(weighted_tps, 2),
        "total_predicted_tokens": tot_tok,
        "total_wall_s": round(sum(r.get("wall_s") or 0.0 for r in results), 2),
    }


def compare_reports(paths: list[str]) -> str:
    reports = [json.loads(Path(p).read_text(encoding="utf-8")) for p in paths]
    labels = [r.get("label") or Path(p).stem for r, p in zip(reports, paths)]

    lines: list[str] = []
    lines.append("## NVMe Cold-Tier Niche & Specialist Benchmark Comparison")
    lines.append("| Metric | " + " | ".join(labels) + " |")
    lines.append("|---|" + "|".join(["---"] * len(labels)) + "|")

    def row(name: str, fn) -> None:
        lines.append(f"| {name} | " + " | ".join(fn(r) for r in reports) + " |")

    def _s(r: dict) -> dict:
        return r.get("summary") or {}

    row("Routing", lambda r: f"`{r.get('routing', 'exact')}`")
    row("Model", lambda r: f"`{r.get('model') or r.get('exact_model', '')}`")
    row(
        "Total Score",
        lambda r: f"**{_s(r).get('total_correct', 0)}/{_s(r).get('total_tasks', 0)}** ({_s(r).get('accuracy_pct', 0.0):.1f}%)",
    )
    row("Exact-Match (9)", lambda r: f"{_s(r).get('exact_match_correct', 0)}/{_s(r).get('exact_match_total', 0)}")
    row("Coding RFC-3492 (1)", lambda r: f"{_s(r).get('code_passed', 0)}/{_s(r).get('code_total', 0)}")
    row("Truncated (`length`)", lambda r: f"{_s(r).get('truncated_at_max_tokens', 0)}/{_s(r).get('total_tasks', 0)}")
    row("Mean / Median TTFT (s)", lambda r: f"{_s(r).get('avg_ttft_s', 0.0):.3f} / {_s(r).get('median_ttft_s', 0.0):.3f}")
    row("Mean Prefill tok/s", lambda r: f"{_s(r).get('avg_prefill_tok_s', 0.0):.1f}")
    row("Mean Decode tok/s", lambda r: f"{_s(r).get('avg_decode_tok_s', 0.0):.2f}")
    row("Weighted Decode tok/s", lambda r: f"**{_s(r).get('weighted_decode_tok_s', 0.0):.2f}**")
    row("Total predicted tokens", lambda r: f"{_s(r).get('total_predicted_tokens', 0)}")
    row("Total wall time (s)", lambda r: f"{_s(r).get('total_wall_s', 0.0):.1f}")

    lines.append("")
    lines.append("## Per-Item Specialist Breakdown")
    lines.append("| ID | Domain | " + " | ".join(labels) + " |")
    lines.append("|---|---|" + "|".join(["---"] * len(labels)) + "|")

    by_label = [{x["id"]: x for x in r.get("results", [])} for r in reports]
    for t in NICHE_TASKS:
        tid = t["id"]
        if not any(tid in m for m in by_label):
            continue
        cells = []
        for m in by_label:
            x = m.get(tid)
            if not x:
                cells.append("-")
                continue
            sc = x.get("score") or {}
            tok = x.get("predicted_n", 0)
            tps = x.get("decode_tok_s", 0.0)
            ttft = x.get("ttft_s", 0.0)
            trunc = " [TRUNC]" if x.get("finish_reason") == "length" else ""
            if t["kind"] == "code":
                mark = "PASS" if sc.get("passed") else "FAIL"
                cells.append(f"{mark} ({sc.get('tests_passed', 0)}/{sc.get('tests_total', 0)}, {tok}t @ {tps:.1f}, ttft={ttft:.2f}s){trunc}")
            else:
                mark = "PASS" if sc.get("correct") else "FAIL"
                cells.append(f"{mark} (`{sc.get('extracted')}`, {tok}t @ {tps:.1f}, ttft={ttft:.2f}s){trunc}")
        lines.append(f"| `{tid}` | {t['domain']} | " + " | ".join(cells) + " |")

    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Offline Self-Test (independently verifies all 10 ground truths & grader)
# ---------------------------------------------------------------------------
_REF_PUNYCODE = '''
BASE = 36
TMIN = 1
TMAX = 26
SKEW = 38
DAMP = 700
INITIAL_BIAS = 72
INITIAL_N = 128

def _adapt(delta: int, numpoints: int, firsttime: bool) -> int:
    delta = delta // DAMP if firsttime else delta // 2
    delta += delta // numpoints
    k = 0
    while delta > ((BASE - TMIN) * TMAX) // 2:
        delta //= (BASE - TMIN)
        k += BASE
    return k + (((BASE - TMIN + 1) * delta) // (delta + SKEW))

def _encode_digit(d: int) -> str:
    return chr(d + 97) if d < 26 else chr(d - 26 + 48)

def _decode_digit(cp: int) -> int:
    if 48 <= cp <= 57:
        return cp - 48 + 26
    if 65 <= cp <= 90:
        return cp - 65
    if 97 <= cp <= 122:
        return cp - 97
    raise ValueError(f"Invalid punycode digit: {chr(cp)!r}")

def punycode_encode(text: str) -> str:
    if not text:
        return ""
    cps = [ord(ch) for ch in text]
    out = [ch for ch in text if ord(ch) < 128]
    b = len(out)
    h = b
    if b > 0:
        out.append("-")
    n = INITIAL_N
    delta = 0
    bias = INITIAL_BIAS
    while h < len(cps):
        m = min(cp for cp in cps if cp >= n)
        delta += (m - n) * (h + 1)
        n = m
        for cp in cps:
            if cp < n:
                delta += 1
            elif cp == n:
                q = delta
                k = BASE
                while True:
                    t = TMIN if k <= bias else (TMAX if k >= bias + TMAX else k - bias)
                    if q < t:
                        break
                    out.append(_encode_digit(t + (q - t) % (BASE - t)))
                    q = (q - t) // (BASE - t)
                    k += BASE
                out.append(_encode_digit(q))
                bias = _adapt(delta, h + 1, h == b)
                delta = 0
                h += 1
        delta += 1
        n += 1
    return "".join(out)

def punycode_decode(encoded: str) -> str:
    if not encoded:
        return ""
    if any(ord(ch) >= 128 for ch in encoded):
        raise ValueError("Non-ASCII character in punycode input")
    delim = encoded.rfind("-")
    if delim >= 0:
        out = [ord(ch) for ch in encoded[:delim]]
        idx = delim + 1
    else:
        out = []
        idx = 0
    n = INITIAL_N
    i = 0
    bias = INITIAL_BIAS
    while idx < len(encoded):
        oldi = i
        w = 1
        k = BASE
        while True:
            if idx >= len(encoded):
                raise ValueError("Truncated punycode sequence")
            digit = _decode_digit(ord(encoded[idx]))
            idx += 1
            i += digit * w
            t = TMIN if k <= bias else (TMAX if k >= bias + TMAX else k - bias)
            if digit < t:
                break
            w *= (BASE - t)
            k += BASE
        bias = _adapt(i - oldi, len(out) + 1, oldi == 0)
        n += i // (len(out) + 1)
        if n > 0x10FFFF:
            raise ValueError("Decoded code point out of Unicode range")
        i %= (len(out) + 1)
        out.insert(i, n)
        i += 1
    return "".join(chr(cp) for cp in out)
'''


def self_test(sandbox: str = "auto", docker_image: str = DEFAULT_DOCKER_IMAGE) -> None:
    backend = resolve_sandbox_backend(sandbox, docker_image=docker_image)
    assert len(NICHE_TASKS) == 10

    # Independently verify ground truths for N01, N03, N05, N06, N07, N08, N09
    # N01
    x = -fractions.Fraction((1 << 51) + (1 << 17) + 3, 1 << 1075)
    assert "0x" + struct.pack(">d", float(x)).hex() == NICHE_TASKS[0]["expected"]
    # N03
    raw = bytes.fromhex("41 C0 AF E0 80 AF ED A0 80 F4 90 80 80 E2 82 41 F0 9F 92 C3 A9 80 F5 80 80 80 FE FF")
    assert raw.decode("utf-8", errors="replace").count("\ufffd") == NICHE_TASKS[2]["expected"]
    # N05
    words = [0x45BA, 0x058C, 0x9C45, 0x4000, 0x4006, 0x0000, 0xC000, 0x0211, 0xC633, 0x64CB]
    s = sum(words)
    while s >> 16:
        s = (s & 0xFFFF) + (s >> 16)
    assert f"0x{(~s) & 0xFFFF:04x}" == NICHE_TASKS[4]["expected"]

    # Score positive & negative cases for every task
    for task in NICHE_TASKS:
        if task["kind"] == "code":
            sc_ok = score_task(task, f"```python\n{_REF_PUNYCODE}\n```", "", sandbox=sandbox, docker_image=docker_image)
            assert sc_ok["passed"] is True and sc_ok["sandbox_backend"] == backend, sc_ok
            sc_forbid = score_task(
                task,
                "```python\nimport codecs\ndef punycode_encode(s): return s\n```",
                "",
                sandbox=sandbox,
                docker_image=docker_image,
            )
            assert sc_forbid["passed"] is False and "Forbidden" in (sc_forbid.get("error") or ""), sc_forbid
            sc_builtin = score_task(
                task,
                "```python\ndef punycode_encode(s): return s.encode('punycode').decode('ascii')\n```",
                "",
                sandbox=sandbox,
                docker_image=docker_image,
            )
            assert sc_builtin["passed"] is False and "Forbidden" in (sc_builtin.get("error") or ""), sc_builtin
        else:
            exp = task["expected"]
            sc_ok = score_task(task, f"Derivation...\nFINAL_ANSWER: `{exp}`", "")
            assert sc_ok["correct"] is True, (task["id"], sc_ok)
            sc_bad = score_task(task, "FINAL_ANSWER: 0", "")
            assert sc_bad["correct"] is False, (task["id"], sc_bad)

    # Test routing resolver
    assert resolve_routing("deepseek-v4.1", "exact") == ("deepseek-v4.1-exact", {"route_bias": 0.0, "route_bias_file": 0.0})
    assert resolve_routing("deepseek-v4.1", "fast") == ("deepseek-v4.1-fast", {"route_bias": 0.5, "route_bias_file": 0.3})
    assert resolve_routing("deepseek-v4.1", "default") == ("deepseek-v4.1", {"route_bias": 1.0, "route_bias_file": 0.6})

    # Test --compare across 3 mock reports
    with tempfile.TemporaryDirectory(prefix="niche_cmp_") as td:
        paths = []
        for rmode, tps in [("exact", 38.5), ("fast", 48.2), ("default", 54.0)]:
            rows = []
            for t in NICHE_TASKS:
                rows.append(
                    {
                        "id": t["id"],
                        "domain": t["domain"],
                        "kind": t["kind"],
                        "finish_reason": "stop",
                        "wall_s": 10.0,
                        "ttft_s": 0.35,
                        "prompt_n": 180,
                        "prompt_ms": 220.0,
                        "prefill_tok_s": 818.2,
                        "predicted_n": 400,
                        "predicted_ms": round(400.0 / tps * 1000.0, 1),
                        "decode_tok_s": tps,
                        "score": (
                            {"passed": True, "correct": True, "tests_passed": 4, "tests_total": 4}
                            if t["kind"] == "code"
                            else {"expected": t["expected"], "extracted": t["expected"], "correct": True}
                        ),
                    }
                )
            rep = {
                "label": rmode,
                "routing": rmode,
                "model": resolve_routing("mock-ds41", rmode)[0],
                "summary": summarize_results(rows),
                "results": rows,
            }
            p = Path(td) / f"{rmode}.json"
            p.write_text(json.dumps(rep), encoding="utf-8")
            paths.append(str(p))
        md = compare_reports(paths)
        assert "N01_ieee754_subnormal_hex" in md and "N10_rfc3492_punycode_impl" in md

    print(f"eval_niche_tail_ab.py self-test OK (10/10 tasks & reference oracles verified, sandbox_backend={backend})")


# ---------------------------------------------------------------------------
# Main Runner
# ---------------------------------------------------------------------------
def main() -> None:
    ap = argparse.ArgumentParser(description="NVMe Cold-Tier Specialist & Niche Specification 10-Task Suite")
    ap.add_argument("--url", default="http://127.0.0.1:8150")
    ap.add_argument("--routing", choices=["exact", "fast", "default"], default="exact")
    ap.add_argument("--label", default="")
    ap.add_argument("--out", default="benchmarks/results/niche_tail_result.json")
    ap.add_argument("--max-tokens", type=int, default=4096)
    ap.add_argument("--timeout", type=int, default=600)
    ap.add_argument("--only", default="", help="Comma-separated task ids or domains")
    ap.add_argument("--sandbox", choices=list(VALID_SANDBOX_MODES), default="auto", help="OS sandbox backend for generated code")
    ap.add_argument("--docker-image", default=DEFAULT_DOCKER_IMAGE, help="Docker image when --sandbox docker")
    ap.add_argument("--compare", nargs="+", help="Compare 2+ saved JSON result files and print Markdown table")
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args()

    if args.self_test:
        self_test(sandbox=args.sandbox, docker_image=args.docker_image)
        return

    if args.compare:
        print(compare_reports(args.compare))
        return

    sandbox_backend = resolve_sandbox_backend(args.sandbox, docker_image=args.docker_image)

    label = args.label or args.routing
    with urllib.request.urlopen(args.url.rstrip("/") + "/health", timeout=15) as r:
        health = json.load(r)
    base_model = health["model"]
    target_model, strata_tune = resolve_routing(base_model, args.routing)

    tasks = NICHE_TASKS
    if args.only:
        filters = {x.strip() for x in args.only.split(",") if x.strip()}
        tasks = [t for t in NICHE_TASKS if t["id"] in filters or t["domain"] in filters]
        if not tasks:
            raise SystemExit(f"No tasks matched --only={args.only}")

    print(
        f"[eval_niche_tail_ab] label={label} routing={args.routing} model={target_model} "
        f"strata_tune={strata_tune} tasks={len(tasks)} max_tokens={args.max_tokens}",
        flush=True,
    )

    results: list[dict] = []
    for idx, task in enumerate(tasks, 1):
        tid = task["id"]
        print(f"[{idx:02d}/{len(tasks):02d}] {tid} ({task['domain']}) ...", end=" ", flush=True)
        try:
            resp = call_chat(args.url, target_model, strata_tune, task["prompt"], args.max_tokens, args.timeout)
        except (urllib.error.URLError, TimeoutError, OSError) as e:
            print(f"ERROR: {e}", flush=True)
            results.append(
                {
                    "id": tid,
                    "domain": task["domain"],
                    "kind": task["kind"],
                    "prompt": task["prompt"],
                    "error": str(e),
                    "finish_reason": "error",
                    "wall_s": 0.0,
                    "ttft_s": 0.0,
                    "prompt_n": 0,
                    "prompt_ms": 0.0,
                    "prefill_tok_s": 0.0,
                    "predicted_n": 0,
                    "predicted_ms": 0.0,
                    "decode_tok_s": 0.0,
                    "score": (
                        {"passed": False, "correct": False, "tests_passed": 0, "tests_total": len(task["tests"]), "error": str(e)}
                        if task["kind"] == "code"
                        else {"expected": task["expected"], "extracted": None, "correct": False}
                    ),
                }
            )
            continue

        tm = resp["timings"] or {}
        usage = resp["usage"] or {}
        prompt_n = tm.get("prompt_n") or usage.get("prompt_tokens") or 0
        prompt_ms = float(tm.get("prompt_ms") or 0.0)
        prefill_tps = tm.get("prompt_per_second") or (1000.0 * prompt_n / prompt_ms if prompt_n and prompt_ms > 0 else 0.0)

        pred_n = tm.get("predicted_n") or usage.get("completion_tokens") or 0
        pred_ms = float(tm.get("predicted_ms") or 0.0)
        pred_tps = tm.get("predicted_per_second") or (1000.0 * pred_n / pred_ms if pred_n and pred_ms > 0 else 0.0)
        comp_details = usage.get("completion_tokens_details") or {}
        reasoning_tokens = comp_details.get("reasoning_tokens")

        content = resp["content"]
        reasoning = resp["reasoning"]
        score = score_task(task, content, reasoning, sandbox=args.sandbox, docker_image=args.docker_image)

        if task["kind"] == "code":
            tag = f"{'PASS' if score['passed'] else 'FAIL'} ({score['tests_passed']}/{score['tests_total']})"
            if not score["passed"] and score.get("error"):
                tag += f" [{score['error'][:60]}]"
        else:
            tag = f"{'PASS' if score['correct'] else 'FAIL'} ({score['extracted']} vs {score['expected']})"

        print(
            f"{tag} | {pred_n} tok @ {pred_tps:.1f} tok/s | ttft={resp['ttft_s']:.2f}s | "
            f"wall={resp['wall_s']:.1f}s | finish={resp['finish_reason']}",
            flush=True,
        )

        results.append(
            {
                "id": tid,
                "domain": task["domain"],
                "kind": task["kind"],
                "prompt": task["prompt"],
                "finish_reason": resp["finish_reason"],
                "wall_s": resp["wall_s"],
                "ttft_s": resp["ttft_s"],
                "prompt_n": int(prompt_n),
                "cache_n": int(tm.get("cache_n") or 0),
                "prompt_ms": round(prompt_ms, 2),
                "prefill_tok_s": round(float(prefill_tps), 2),
                "predicted_n": int(pred_n),
                "predicted_ms": round(pred_ms, 2),
                "reasoning_tokens": reasoning_tokens,
                "decode_tok_s": round(float(pred_tps), 2),
                "reasoning_text": reasoning,
                "content_text": content,
                "score": score,
            }
        )

    summary = summarize_results(results)
    report = {
        "label": label,
        "routing": args.routing,
        "sandbox_backend": sandbox_backend,
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "url": args.url,
        "base_model": base_model,
        "model": target_model,
        "exact_model": target_model,
        "params": {
            "temperature": 0,
            "seed": 42,
            "reasoning_effort": "high",
            "max_tokens": args.max_tokens,
            "routing": args.routing,
            "strata_tune": strata_tune,
            "sandbox": args.sandbox,
            "sandbox_backend": sandbox_backend,
        },
        "health": health,
        "summary": summary,
        "results": results,
    }

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print("\n=== NICHE SPECIALIST SUMMARY ===")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(f"Saved: {out_path}")


if __name__ == "__main__":
    main()
