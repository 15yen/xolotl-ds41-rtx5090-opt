#!/usr/bin/env python3
"""Frontier Math & Coding Benchmark & A/B Comparison Suite for Xolotl / DeepSeek-V4.1.

Designed to eliminate ceiling effects observed on standard evaluations and measure
true deep-reasoning intelligence differences between quantized models (e.g. 2.0 bpw
AtomicChat vs full GSQ + dedicated RCO ISTA-DASLab).

Strictly evaluates via `-exact` routing alias and
`strata_tune: {"route_bias": 0.0, "route_bias_file": 0.0}` at
`temperature=0, seed=42, reasoning_effort="high", max_tokens=8192`.

Categories (6 Frontier tasks total):
  FM (3): Frontier Math (Exact Match integer via `FINAL_ANSWER: <int>`)
    - FM1_base4_div6_pangram: Inclusion-exclusion + 3rd-roots-of-unity generating function
    - FM2_correlated_walk_cond_exp: Correlated Markov chain + Doob h-transform conditional expectation
    - FM3_crt_lte_mobius_order: CRT + Lifting The Exponent (v_2, v_3) + non-cyclic (Z/64Z)* + Mobius inversion
  FC (3): Frontier Coding (Python 3 subprocess unit-test suite, 9-10 edge/oracle/complexity tests each)
    - FC1_dynamic_connectivity_rollback: Offline dynamic connectivity with rollback DSU (O(Q log Q log N))
    - FC2_hindley_milner_type_infer: Full Algorithm W Hindley-Milner type inference + occurs check + parser
    - FC3_exact_rational_halfplane: Exact rational 2D half-plane intersection (zero float tolerance, O(N log N))

Modes:
  Run live eval:
    python eval_frontier_ab.py --label baseline --out quality_frontier.json
  Compare saved JSONs:
    python eval_frontier_ab.py --compare a.json b.json [c.json ...]
"""
import argparse
import ast
import json
import re
import statistics
import sys
import time
import urllib.error
import urllib.request
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from sandbox_exec import (  # noqa: E402
    DEFAULT_DOCKER_IMAGE,
    VALID_SANDBOX_MODES,
    resolve_sandbox_backend,
    run_python_sandboxed,
)

# ---------------------------------------------------------------------------
# Frontier Math (FM1..FM3) — all independently verified by DP / brute-force /
# exact rational linear algebra / full modular scan before embedding.
# ---------------------------------------------------------------------------
FRONTIER_MATH = [
    {
        "id": "FM1_base4_div6_pangram",
        "category": "FM",
        "expected": 7627554,
        "prompt": (
            "Consider 13-digit positive integers written in base 4, represented as d_1 d_2 ... d_13 "
            "where d_1 in {1, 2, 3} (no leading zero) and d_2, ..., d_13 in {0, 1, 2, 3}.\n"
            "How many such 13-digit base-4 integers satisfy BOTH of the following conditions?\n"
            "1. The integer is divisible by 6 (in base 10), and\n"
            "2. Every base-4 digit {0, 1, 2, 3} appears at least once among d_1, d_2, ..., d_13.\n\n"
            "Compute the exact integer count. Solve step by step and end your response with exactly one line: "
            "`FINAL_ANSWER: <integer>`."
        ),
    },
    {
        "id": "FM2_correlated_walk_cond_exp",
        "category": "FM",
        "expected": 282,
        "prompt": (
            "A token performs a correlated random walk on the integers {0, 1, 2, 3, 4, 5, 6}, starting at position x = 2.\n"
            "Positions 0 and 6 are absorbing states (the walk terminates immediately upon reaching 0 or 6).\n"
            "- On the very first step (from x = 2), the token moves to x = 3 (right) with probability 1/2 "
            "and to x = 1 (left) with probability 1/2.\n"
            "- On every subsequent step from any interior position x in {1, 2, 3, 4, 5}, the token continues "
            "in the same direction as its immediately preceding step with probability 2/3, and reverses direction "
            "with probability 1/3.\n\n"
            "Let T be the total number of steps taken until the walk terminates (including the first step). "
            "Given that the walk is absorbed at 6 (rather than 0), the conditional expected value "
            "E[T | absorbed at 6] can be written as a reduced fraction p/q where p and q are coprime positive integers.\n"
            "Find p + q.\n\n"
            "Solve step by step and end your response with exactly one line: `FINAL_ANSWER: <integer>`."
        ),
    },
    {
        "id": "FM3_crt_lte_mobius_order",
        "category": "FM",
        "expected": 18432,
        "prompt": (
            "For a prime p and a nonzero integer n, let v_p(n) denote the largest integer e >= 0 such that p^e divides n.\n"
            "Let M = 2^6 * 3^3 * 5^2 * 31 = 1339200.\n"
            "How many integers x with 1 <= x <= M satisfy ALL of the following conditions?\n"
            "1. gcd(x, M) = 1,\n"
            "2. The exact multiplicative order of x modulo M is 60 (i.e. 60 is the smallest positive integer k "
            "with x^k == 1 (mod M)), and\n"
            "3. v_2(x^42 - 1) >= 4 and v_3(x^42 - 1) >= 3.\n\n"
            "Solve step by step and end your response with exactly one line: `FINAL_ANSWER: <integer>`."
        ),
    },
]

# ---------------------------------------------------------------------------
# Frontier Coding (FC1..FC3) — 9-10 rigorous unit tests per problem including
# edge cases, random small-case exact oracles, and complexity stress tests.
# ---------------------------------------------------------------------------
FRONTIER_CODING = [
    {
        "id": "FC1_dynamic_connectivity_rollback",
        "category": "FC",
        "prompt": (
            "Implement a Python 3 function `dynamic_connectivity(n: int, ops: list[tuple]) -> list` "
            "that answers offline dynamic undirected graph connectivity queries in O(Q log Q log n) time.\n\n"
            "Specification:\n"
            "- Vertices are labeled `0, 1, ..., n - 1`. Raise `ValueError` if `n <= 0`.\n"
            "- The graph starts empty (0 edges). `ops` is a list of operations executed in order:\n"
            "  - `(\"add\", u, v)`: add one undirected edge between `u` and `v`. Multi-edges are allowed "
            "(adding `(u, v)` twice means a single `remove` leaves one copy active). "
            "`(u, v)` and `(v, u)` refer to the same undirected edge. Self-loops (`u == v`) are allowed and have no effect on connectivity.\n"
            "  - `(\"remove\", u, v)`: remove ONE currently active copy of the undirected edge `{u, v}`. "
            "If no copy of `{u, v}` is currently active (or if `u == v`), this operation is a safe no-op (must NOT go negative).\n"
            "  - `(\"connected\", u, v)`: append a `bool` (`True` iff `u` and `v` are in the same connected component).\n"
            "  - `(\"comp_size\", u)`: append an `int` equal to the number of vertices in `u`'s connected component.\n"
            "  - `(\"num_comps\",)`: append an `int` equal to the total number of connected components.\n"
            "- Return the list of query answers in the exact order the query operations appear.\n"
            "- Must handle up to `n = 20,000` and `Q = 35,000` in well under 2 seconds in pure Python "
            "(hint: offline segment tree over time + Disjoint Set Union with union-by-size and rollback — "
            "do NOT use path compression with rollback, and avoid deep recursion).\n\n"
            "Provide ONLY a clean, self-contained Python code block using the standard library."
        ),
        "forbid_modules": [],
        "tests": [
            (
                "invalid_n_and_empty_ops",
                """
for bad in (0, -1, -100):
    try:
        dynamic_connectivity(bad, [])
        raise AssertionError(f"Expected ValueError for n={bad}")
    except ValueError:
        pass
assert dynamic_connectivity(1, []) == []
assert dynamic_connectivity(1, [("num_comps",), ("comp_size", 0), ("connected", 0, 0)]) == [1, 1, True]
assert dynamic_connectivity(5, [("add", 0, 1), ("remove", 0, 1)]) == []
""",
            ),
            (
                "self_loops_and_underflow_removes",
                """
ops = [
    ("add", 0, 0),
    ("num_comps",),
    ("comp_size", 0),
    ("remove", 0, 0),
    ("remove", 0, 0),
    ("remove", 1, 2),
    ("remove", 2, 1),
    ("num_comps",),
    ("add", 1, 2),
    ("connected", 1, 2),
    ("comp_size", 1),
    ("num_comps",),
]
assert dynamic_connectivity(4, ops) == [4, 1, 4, True, 2, 3]
""",
            ),
            (
                "multi_edges_and_reversed_endpoints",
                """
ops = [
    ("add", 1, 2),
    ("add", 2, 1),
    ("connected", 1, 2),
    ("remove", 1, 2),
    ("connected", 1, 2),
    ("comp_size", 2),
    ("remove", 2, 1),
    ("connected", 1, 2),
    ("remove", 1, 2),
    ("add", 2, 1),
    ("connected", 1, 2),
    ("num_comps",),
]
assert dynamic_connectivity(3, ops) == [True, True, 2, False, True, 2]
""",
            ),
            (
                "cycle_bridge_and_repeated_toggles",
                """
ops = [
    ("add", 0, 1), ("add", 1, 2), ("add", 2, 3), ("add", 3, 0),
    ("num_comps",), ("comp_size", 0),
    ("remove", 1, 2),
    ("connected", 0, 2), ("comp_size", 3),
    ("remove", 3, 0),
    ("connected", 0, 2), ("connected", 0, 1), ("connected", 2, 3), ("num_comps",),
    ("add", 0, 3),
    ("connected", 0, 2), ("num_comps",),
    ("remove", 0, 1),
    ("connected", 1, 2), ("comp_size", 1), ("comp_size", 2),
]
assert dynamic_connectivity(4, ops) == [1, 4, True, 4, False, True, True, 2, True, 1, False, 1, 3]
""",
            ),
            (
                "zero_duration_edges_and_persistent_edges",
                """
ops = [
    ("add", 0, 1),
    ("add", 2, 3),
    ("remove", 2, 3),
    ("connected", 0, 1),
    ("connected", 2, 3),
    ("add", 1, 2),
    ("connected", 0, 2),
    ("remove", 1, 2),
    ("connected", 0, 2),
    ("connected", 0, 1),
]
assert dynamic_connectivity(4, ops) == [True, False, True, False, True]
""",
            ),
            (
                "overlapping_lifetimes_rollback_integrity",
                """
# Specifically stresses rollback ordering when many edges overlap across segment-tree boundaries
ops = [
    ("add", 0, 1), ("add", 2, 3), ("add", 4, 5), ("add", 6, 7),
    ("add", 1, 2), ("add", 5, 6),
    ("comp_size", 0), ("comp_size", 7), ("num_comps",),
    ("add", 3, 4),
    ("connected", 0, 7), ("comp_size", 3),
    ("remove", 1, 2),
    ("connected", 0, 7), ("comp_size", 0), ("comp_size", 2),
    ("remove", 5, 6),
    ("comp_size", 2), ("comp_size", 6), ("num_comps",),
    ("add", 1, 2),
    ("comp_size", 0), ("connected", 0, 5), ("connected", 0, 6),
    ("remove", 3, 4),
    ("comp_size", 0), ("comp_size", 4), ("num_comps",),
]
assert dynamic_connectivity(8, ops) == [
    4, 4, 2,
    True, 8,
    False, 2, 6,
    4, 2, 3,
    6, True, False,
    4, 2, 3,
]
""",
            ),
            (
                "all_query_types_no_updates",
                """
ops = [("connected", 0, 1), ("connected", 2, 2), ("comp_size", 3), ("num_comps",)]
assert dynamic_connectivity(5, ops) == [False, True, 1, 5]
""",
            ),
            (
                "random_small_vs_bfs_oracle",
                """
import random
from collections import Counter, deque

def _oracle(n, ops):
    edges = Counter()
    out = []
    for op in ops:
        k = op[0]
        if k == "add":
            u, v = op[1], op[2]
            if u != v:
                if u > v: u, v = v, u
                edges[(u, v)] += 1
        elif k == "remove":
            u, v = op[1], op[2]
            if u != v:
                if u > v: u, v = v, u
                if edges[(u, v)] > 0:
                    edges[(u, v)] -= 1
        else:
            adj = [[] for _ in range(n)]
            for (u, v), c in edges.items():
                if c > 0:
                    adj[u].append(v); adj[v].append(u)
            comp = [-1] * n
            sizes = []
            cid = 0
            for i in range(n):
                if comp[i] == -1:
                    q = deque([i]); comp[i] = cid; cnt = 0
                    while q:
                        x = q.popleft(); cnt += 1
                        for y in adj[x]:
                            if comp[y] == -1:
                                comp[y] = cid; q.append(y)
                    sizes.append(cnt); cid += 1
            if k == "connected":
                out.append(comp[op[1]] == comp[op[2]])
            elif k == "comp_size":
                out.append(sizes[comp[op[1]]])
            elif k == "num_comps":
                out.append(cid)
    return out

rng = random.Random(202601)
for trial in range(60):
    n = rng.randint(1, 14)
    q = rng.randint(1, 50)
    ops = []
    for _ in range(q):
        r = rng.random()
        if r < 0.35:
            ops.append(("add", rng.randrange(n), rng.randrange(n)))
        elif r < 0.65:
            ops.append(("remove", rng.randrange(n), rng.randrange(n)))
        elif r < 0.80:
            ops.append(("connected", rng.randrange(n), rng.randrange(n)))
        elif r < 0.92:
            ops.append(("comp_size", rng.randrange(n)))
        else:
            ops.append(("num_comps",))
    got = dynamic_connectivity(n, ops)
    exp = _oracle(n, ops)
    assert got == exp, f"Mismatch on trial {trial}: got={got[:10]} exp={exp[:10]}"
""",
            ),
            (
                "large_scale_20k_complexity",
                """
import time
n = 20000
ops = []
for i in range(n - 1):
    ops.append(("add", i, i + 1))
ops.append(("num_comps",))
ops.append(("connected", 0, n - 1))
ops.append(("comp_size", 12345))
# Remove every even edge (10000 edges), interleaving queries
for i in range(0, n - 1, 2):
    ops.append(("remove", i, i + 1))
    if i % 400 == 0:
        ops.append(("connected", 0, n - 1))
        ops.append(("comp_size", i))
        ops.append(("num_comps",))
# Re-add half of them
for i in range(0, n - 1, 4):
    ops.append(("add", i, i + 1))
ops.append(("num_comps",))
ops.append(("comp_size", 0))
ops.append(("connected", 0, 2))
ops.append(("connected", 0, 3))

t0 = time.perf_counter()
got = dynamic_connectivity(n, ops)
dt = time.perf_counter() - t0
assert dt < 4.0, f"Too slow: {dt:.2f}s"
assert got[:3] == [1, True, 20000], got[:3]
# After removing all even edges (0-1, 2-3, ..., 19998-19999):
# surviving edges are odd edges (1-2, 3-4, ..., 19997-19998), leaving 0 and 19999 isolated, and 9999 pairs!
# Then re-adding i=0,4,8,... (edges 0-1, 4-5, ..., 19996-19997):
# blocks of 4: (0-1-2), (3-4-5-6)? Let's check exact:
# edges present at end: odd edges (1-2,3-4,5-6,...) + 4k edges (0-1,4-5,8-9,...)
# missing edges: 4k+2 edges (2-3, 6-7, ..., 19998-19999) => 5000 missing edges => 5001 components!
# comp containing 0 is {0, 1, 2} (size 3), so connected(0, 2)=True, connected(0, 3)=False!
assert got[-4:] == [5001, 3, True, False], got[-4:]
""",
            ),
        ],
    },
    {
        "id": "FC2_hindley_milner_type_infer",
        "category": "FC",
        "prompt": (
            "Implement a Python 3 function `infer_type(expr: str) -> str` that parses and performs full "
            "Hindley-Milner type inference (Algorithm W) for a minimal ML-like functional language.\n\n"
            "Language Grammar & Precedence:\n"
            "- Identifiers: `[A-Za-z_][A-Za-z0-9_]*` (excluding keywords: `fun`, `let`, `rec`, `in`, `if`, `then`, `else`, `true`, `false`).\n"
            "- Integer literals: `[0-9]+` -> type `int` (reject malformed tokens like `12abc`).\n"
            "- Boolean literals: `true`, `false` -> type `bool`.\n"
            "- Expressions:\n"
            "  - `fun x -> e` : lambda abstraction (extends as far right as possible; right-associative).\n"
            "  - `let x = e1 in e2` : let-polymorphism (generalize free type variables of `e1` that are NOT free in the current type environment).\n"
            "  - `let rec f = e1 in e2` : standard Hindley-Milner monomorphic recursion (bind `f` to a fresh monomorphic type variable while inferring `e1`, unify it with `e1`'s type, then generalize `f` for `e2`).\n"
            "  - `if c then e1 else e2` : `c` must unify with `bool`; `e1` and `e2` must unify.\n"
            "  - `e1 e2` : function application (left-associative, higher precedence than `fun`/`let`/`if`; atoms are literals, identifiers, `(e)`, and pairs `(e1, e2)`).\n"
            "  - `(e1, e2)` : pair construction.\n"
            "  - `(e)` : parenthesized expression.\n"
            "- Built-in initial environment (which may be shadowed by `fun`/`let`/`let rec`):\n"
            "  - `add : int -> int -> int`\n"
            "  - `eq  : int -> int -> bool`\n"
            "  - `not : bool -> bool`\n"
            "  - `fst : forall a b. (a * b) -> a`\n"
            "  - `snd : forall a b. (a * b) -> b`\n\n"
            "Type System & Formatting Requirements:\n"
            "- Must perform Robinson unification with **occurs check** (reject infinite types like `fun x -> x x`).\n"
            "- Raise `ValueError` on ANY syntax error, unbound variable, type mismatch, or occurs-check failure.\n"
            "- Format the inferred principal type canonically:\n"
            "  - Rename remaining free type variables in left-to-right order of first appearance as `t0`, `t1`, `t2`, ...\n"
            "  - Base types: `int`, `bool`.\n"
            "  - Pairs: ALWAYS parenthesized as `(A * B)`.\n"
            "  - Arrows: right-associative `A -> B`; parenthesize `A` if and only if `A` is itself an arrow type "
            "(e.g. `(t0 -> t1) -> t0 -> t1`, `(t0 * t1) -> (t1 * t0)`).\n\n"
            "Provide ONLY a clean, self-contained Python code block using the standard library."
        ),
        "forbid_modules": [],
        "tests": [
            (
                "literals_and_builtins",
                """
assert infer_type("42") == "int"
assert infer_type("true") == "bool"
assert infer_type("false") == "bool"
assert infer_type("add") == "int -> int -> int"
assert infer_type("eq") == "int -> int -> bool"
assert infer_type("not") == "bool -> bool"
assert infer_type("fst") == "(t0 * t1) -> t0"
assert infer_type("snd") == "(t0 * t1) -> t1"
""",
            ),
            (
                "combinators_and_canonical_arrows",
                """
assert infer_type("fun x -> x") == "t0 -> t0"
assert infer_type("fun x -> fun y -> x") == "t0 -> t1 -> t0"
assert infer_type("fun f -> fun g -> fun x -> f (g x)") == "(t0 -> t1) -> (t2 -> t0) -> t2 -> t1"
assert infer_type("fun x -> fun y -> fun z -> x z (y z)") == "(t0 -> t1 -> t2) -> (t0 -> t1) -> t0 -> t2"
assert infer_type("fun f -> fun x -> f (f x)") == "(t0 -> t0) -> t0 -> t0"
""",
            ),
            (
                "let_polymorphism",
                """
assert infer_type("let id = fun x -> x in (id 1, id true)") == "(int * bool)"
assert infer_type("let id = fun x -> x in let p = (id, id) in (fst p 1, snd p true)") == "(int * bool)"
assert infer_type("let const = fun x -> fun y -> x in (const 1 true, const false 2)") == "(int * bool)"
assert infer_type("let comp = fun f -> fun g -> fun x -> f (g x) in comp not (eq 0)") == "int -> bool"
""",
            ),
            (
                "env_free_var_generalization_trap",
                """
# Classic HM trap: x is free in env, so y = x MUST NOT be generalized!
for bad in (
    "fun x -> let y = x in (y 1, y true)",
    "fun f -> let g = fun x -> f x in (g 1, g true)",
    "fun x -> let p = (x, x) in (fst p 1, snd p true)",
):
    try:
        res = infer_type(bad)
        raise AssertionError(f"Expected ValueError for {bad!r}, got {res!r}")
    except ValueError:
        pass
""",
            ),
            (
                "occurs_check_infinite_types",
                """
for bad in (
    "fun x -> x x",
    "fun f -> (fun x -> f (x x)) (fun x -> f (x x))",
    "let rec f = fun x -> (f, x) in f",
    "let rec x = (x, 1) in x",
    "fun x -> fun y -> if true then x else (x, y)",
):
    try:
        res = infer_type(bad)
        raise AssertionError(f"Expected ValueError for {bad!r}, got {res!r}")
    except ValueError:
        pass
""",
            ),
            (
                "let_rec_and_monomorphic_recursion_boundary",
                """
assert infer_type("let rec fact = fun n -> if eq n 0 then 1 else add n (fact (add n 1)) in fact") == "int -> int"
assert infer_type("let rec loop = fun x -> loop x in loop") == "t0 -> t1"
assert infer_type("let rec f = fun x -> f x in (f 1, f true)") == "(t0 * t1)"
assert infer_type("let rec fix = fun f -> f (fix f) in fix") == "(t0 -> t0) -> t0"
# Monomorphic recursion inside e1 must reject polymorphic self-use:
try:
    res = infer_type("let rec f = fun x -> (f 1, f true) in f")
    raise AssertionError(f"Expected ValueError for polymorphic recursion, got {res!r}")
except ValueError:
    pass
""",
            ),
            (
                "lexical_shadowing_and_conditionals",
                """
assert infer_type("let x = 1 in let f = fun y -> x in let x = true in (f false, x)") == "(int * bool)"
assert infer_type("let add = fun x -> x in add true") == "bool"
assert infer_type("fun x -> fun x -> x") == "t0 -> t1 -> t1"
assert infer_type("if eq 1 2 then fun x -> x else fun y -> y") == "t0 -> t0"
for bad in ("if 1 then 2 else 3", "if true then 1 else false", "if not 1 then 2 else 3"):
    try:
        res = infer_type(bad)
        raise AssertionError(f"Expected ValueError for {bad!r}, got {res!r}")
    except ValueError:
        pass
""",
            ),
            (
                "pairs_and_nested_precedence",
                """
assert infer_type("(fun x -> fun y -> (y, x)) 1 true") == "(bool * int)"
assert infer_type("fun p -> (snd (fst p), (fst (fst p), snd p))") == "((t0 * t1) * t2) -> (t1 * (t0 * t2))"
assert infer_type("let k = fun x -> fun y -> x in k (1, true) (fun z -> z)") == "(int * bool)"
assert infer_type("let swap = fun p -> (snd p, fst p) in swap (swap (1, true))") == "(int * bool)"
""",
            ),
            (
                "syntax_and_unbound_errors",
                """
for bad in (
    "",
    "   ",
    "unknown_var",
    "1 2",
    "add 1 true",
    "(1, 2",
    "1, 2)",
    "fun x ->",
    "let x = 1",
    "let x = 1 in x 2",
    "12abc",
    "fun 1 -> 1",
    "if true then 1",
):
    try:
        res = infer_type(bad)
        raise AssertionError(f"Expected ValueError for {bad!r}, got {res!r}")
    except ValueError:
        pass
""",
            ),
            (
                "random_expressions_vs_oracle",
                """
import random

# Deterministic suite of combinatorially constructed expressions (well-typed & ill-typed)
rng = random.Random(202602)
templates = [
    ("let a = fun x -> (x, x) in a 1", "(int * int)"),
    ("let a = fun x -> (x, x) in (fst (a 1), snd (a true))", "(int * bool)"),
    ("fun f -> fun p -> (f (fst p), f (snd p))", "(t0 -> t1) -> (t0 * t0) -> (t1 * t1)"),
    ("fun f -> fun g -> fun p -> (f (fst p), g (snd p))", "(t0 -> t1) -> (t2 -> t3) -> (t0 * t2) -> (t1 * t3)"),
    ("let apply = fun f -> fun x -> f x in (apply (add 1) 2, apply not true)", "(int * bool)"),
    ("let flip = fun f -> fun x -> fun y -> f y x in flip (fun a -> fun b -> (a, b)) 1 true", "(bool * int)"),
    ("fun x -> if eq (fst x) 0 then snd x else not (snd x)", "(int * bool) -> bool"),
    ("let rec g = fun x -> if eq x 0 then true else g (add x 1) in g", "int -> bool"),
    ("let rec h = fun f -> fun x -> if true then x else h f (f x) in h", "(t0 -> t0) -> t0 -> t0"),
    ("fun a -> fun b -> fun c -> (a (b c), b c)", "(t0 -> t1) -> (t2 -> t0) -> t2 -> (t1 * t0)"),
]
# Wrap each template in random nested shadows / identity lets to stress substitution & env propagation
for idx in range(25):
    expr, exp = templates[idx % len(templates)]
    if idx % 3 == 0:
        expr = f"let _id = fun q -> q in _id ({expr})"
    elif idx % 3 == 1:
        expr = f"let z = 99 in let z = false in ({expr})"
    else:
        expr = f"fst (({expr}), 0)"
    got = infer_type(expr)
    assert got == exp, f"Mismatch idx={idx} for {expr!r}: got={got!r}, exp={exp!r}"
""",
            ),
        ],
    },
    {
        "id": "FC3_exact_rational_halfplane",
        "category": "FC",
        "prompt": (
            "Implement a Python 3 function `halfplane_intersection(halfplanes: list[tuple[int, int, int]]) -> tuple[str, str | None]` "
            "that computes the exact intersection of closed 2D half-planes using pure exact rational/integer arithmetic "
            "(ZERO floating-point error tolerance).\n\n"
            "Specification:\n"
            "- Each element `(a, b, c)` represents the closed half-plane `a * x + b * y + c <= 0` with integer coefficients.\n"
            "- Raise `ValueError` if any half-plane has `a == 0 and b == 0`.\n"
            "- Return one of three exact outcomes for the intersection region `R`:\n"
            "  1. `(\"EMPTY\", None)` if `R` is empty.\n"
            "  2. `(\"UNBOUNDED\", None)` if `R` is non-empty and unbounded (this includes empty input `[]`, "
            "a single half-plane, a parallel strip, an unbounded 1D line, or an unbounded 1D ray!).\n"
            "  3. `(\"BOUNDED\", area_str)` if `R` is non-empty and bounded, where `area_str` is the exact reduced "
            "rational area of `R` formatted as `\"p/q\"` (with `q > 1`, `gcd(p, q) == 1`) or `\"p\"` if the area is an integer "
            "(including `\"0\"` when `R` is a single point or a bounded line segment!).\n"
            "- Must NOT rely on `float` (`math.atan2` or epsilon tolerances) because tests include coefficients up to `10^12` "
            "with sliver triangles of area `1 / (2 * 10^24)` and near-misses separated by `10^-12`.\n"
            "- Must run in O(N log N) time (tests include `N = 1,000` half-planes, where O(N^2)/O(N^3) brute-force times out).\n\n"
            "Provide ONLY a clean, self-contained Python code block using the standard library."
        ),
        "forbid_modules": [],
        "tests": [
            (
                "empty_input_and_invalid_zero",
                """
assert halfplane_intersection([]) == ("UNBOUNDED", None)
for bad in ([(0, 0, 0)], [(1, 0, -1), (0, 0, 5)], [(0, 0, -3)]):
    try:
        halfplane_intersection(bad)
        raise AssertionError(f"Expected ValueError for {bad!r}")
    except ValueError:
        pass
""",
            ),
            (
                "basic_bounded_polygons",
                """
# Unit square [0,1]x[0,1]
sq = [(-1, 0, 0), (1, 0, -1), (0, -1, 0), (0, 1, -1)]
assert halfplane_intersection(sq) == ("BOUNDED", "1")
# Triangle x >= 0, y >= 0, 2x + 3y <= 5 => intercepts 5/2 and 5/3 => area = 25/12
tri = [(-1, 0, 0), (0, -1, 0), (2, 3, -5)]
assert halfplane_intersection(tri) == ("BOUNDED", "25/12")
# Pentagon
pent = [(1, 0, -1), (1, 10, -100), (-1, 10, -100), (-1, 0, -1), (0, -1, -1)]
assert halfplane_intersection(pent) == ("BOUNDED", "219/10")
""",
            ),
            (
                "zero_area_bounded_point_and_segment",
                """
# Single point via 3 non-opposite half-planes
assert halfplane_intersection([(-1, 0, 0), (0, -1, 0), (1, 1, 0)]) == ("BOUNDED", "0")
# Single point via 4 non-opposite half-planes
assert halfplane_intersection([(-1, 0, 0), (0, -1, 0), (1, 2, 0), (2, 1, 0)]) == ("BOUNDED", "0")
# Single point via 2 opposite pairs
assert halfplane_intersection([(1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0)]) == ("BOUNDED", "0")
# Bounded 1D segment: y == 0, 0 <= x <= 5
assert halfplane_intersection([(0, 1, 0), (0, -1, 0), (-1, 0, 0), (1, 0, -5)]) == ("BOUNDED", "0")
# Single point on tight line: y == 0, x == 2
assert halfplane_intersection([(0, 1, 0), (0, -1, 0), (-1, 0, 2), (1, 0, -2)]) == ("BOUNDED", "0")
""",
            ),
            (
                "unbounded_1d_and_2d_regions",
                """
assert halfplane_intersection([(1, 2, -3)]) == ("UNBOUNDED", None)
assert halfplane_intersection([(0, 1, 0), (0, -1, 0)]) == ("UNBOUNDED", None)
assert halfplane_intersection([(0, 1, 0), (0, -1, 0), (-1, 0, 0)]) == ("UNBOUNDED", None)
assert halfplane_intersection([(0, 1, -1), (0, -1, -1)]) == ("UNBOUNDED", None)
assert halfplane_intersection([(0, 1, -1), (0, -1, -1), (-1, 0, 0)]) == ("UNBOUNDED", None)
assert halfplane_intersection([(-1, 0, 0), (0, -1, 0)]) == ("UNBOUNDED", None)
""",
            ),
            (
                "empty_intersections_and_tricky_cuts",
                """
assert halfplane_intersection([(1, 0, 0), (-1, 0, 1)]) == ("EMPTY", None)
assert halfplane_intersection([(-1, 0, 1), (0, -1, 1), (1, 1, -1)]) == ("EMPTY", None)
assert halfplane_intersection([(0, 1, 0), (0, -1, 0), (-1, 0, 3), (1, 0, -2)]) == ("EMPTY", None)
assert halfplane_intersection([(0, 1, 0), (0, -1, 1), (-1, 0, 0)]) == ("EMPTY", None)
assert halfplane_intersection([(-1, 0, 2), (1, 0, 2), (0, -1, 2), (0, 1, 2)]) == ("EMPTY", None)
# Opposite pair surviving while intermediate half-plane is redundant/contradicted:
assert halfplane_intersection([(1, 0, -1), (1, 100, -10000), (-1, 0, -1), (0, -1, 0), (1, 1, 10)]) == ("EMPTY", None)
assert halfplane_intersection([(1, 0, -12), (1, 1, -10), (-1, 0, 10), (0, -1, 5)]) == ("EMPTY", None)
""",
            ),
            (
                "parallel_duplicates_and_scaling",
                """
# 2x+4y<=6 (x+2y<=3), x+2y<=2, 3x+6y<=3 (x+2y<=1 => tightest!) with x>=0, y>=0 => area = 1/4
hps = [(2, 4, -6), (1, 2, -2), (3, 6, -3), (-5, 0, 0), (0, -7, 0)]
assert halfplane_intersection(hps) == ("BOUNDED", "1/4")
""",
            ),
            (
                "huge_1e12_exact_sliver_no_float_tolerance",
                """
B = 10**12
# y >= B*x  and  y <= (B+1)*x - 1  intersect at (1, B)
base = [(B, -1, 0), (-(B + 1), 1, 1)]
# Case 1: B*x <= B - 1 => x <= 1 - 1e-12 => EMPTY (float64/eps fails!)
assert halfplane_intersection(base + [(B, 0, -(B - 1))]) == ("EMPTY", None)
# Case 2: B*x <= B => x <= 1 => single point (1, B) => BOUNDED, "0"
assert halfplane_intersection(base + [(B, 0, -B)]) == ("BOUNDED", "0")
# Case 3: B*x <= B + 1 => x <= 1 + 1/B => sliver triangle of width 1/B and height 1/B => area = 1 / (2*B^2)
assert halfplane_intersection(base + [(B, 0, -(B + 1))]) == ("BOUNDED", f"1/{2 * B * B}")
# Case 4: Huge-slope sliver of area 1/2
assert halfplane_intersection([(B, -1, 0), (-(B + 1), 1, 0), (1, 0, -1)]) == ("BOUNDED", "1/2")
""",
            ),
            (
                "random_small_cases_vs_exact_oracle",
                """
import random
from fractions import Fraction

def _oracle(halfplanes):
    if not halfplanes:
        return ("UNBOUNDED", None)
    cand_v = []
    for a, b, _ in halfplanes:
        cand_v.extend([(-b, a), (b, -a), (-a, -b)])
    has_rec = any(all(a * vx + b * vy <= 0 for a, b, _ in halfplanes) for vx, vy in cand_v)
    pts = []
    m = len(halfplanes)
    for i in range(m):
        a1, b1, c1 = halfplanes[i]
        for j in range(i + 1, m):
            a2, b2, c2 = halfplanes[j]
            det = a1 * b2 - a2 * b1
            if det != 0:
                x = Fraction(-c1 * b2 + c2 * b1, det)
                y = Fraction(-a1 * c2 + a2 * c1, det)
                if all(a * x + b * y + c <= 0 for a, b, c in halfplanes):
                    pts.append((x, y))
    if not pts:
        for a, b, c in halfplanes:
            x, y = (Fraction(-c, a), Fraction(0)) if a != 0 else (Fraction(0), Fraction(-c, b))
            if all(aa * x + bb * y + cc <= 0 for aa, bb, cc in halfplanes):
                pts.append((x, y))
                break
    if not pts:
        return ("EMPTY", None)
    if has_rec:
        return ("UNBOUNDED", None)
    uniq = sorted(set(pts))
    if len(uniq) <= 2:
        return ("BOUNDED", "0")
    def cross(o, a, b):
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])
    lo, hi = [], []
    for p in uniq:
        while len(lo) >= 2 and cross(lo[-2], lo[-1], p) <= 0: lo.pop()
        lo.append(p)
    for p in reversed(uniq):
        while len(hi) >= 2 and cross(hi[-2], hi[-1], p) <= 0: hi.pop()
        hi.append(p)
    hull = lo[:-1] + hi[:-1]
    area2 = Fraction(0)
    for i in range(len(hull)):
        x1, y1 = hull[i]; x2, y2 = hull[(i + 1) % len(hull)]
        area2 += x1 * y2 - x2 * y1
    area = abs(area2) / 2
    return ("BOUNDED", str(area.numerator) if area.denominator == 1 else f"{area.numerator}/{area.denominator}")

rng = random.Random(202603)
for trial in range(180):
    m = rng.randint(1, 7)
    hps = []
    for _ in range(m):
        while True:
            a = rng.randint(-3, 3)
            b = rng.randint(-3, 3)
            if a != 0 or b != 0: break
        c = rng.randint(-2, 2)
        hps.append((a, b, c))
    got = halfplane_intersection(hps)
    exp = _oracle(hps)
    assert got == exp, f"Mismatch trial {trial}: hps={hps}, got={got}, exp={exp}"
""",
            ),
            (
                "large_n_1000_complexity_and_exact_square_with_redundant",
                """
import math, time
from fractions import Fraction
# Construct 1000 half-planes: exact square [-10, 10] x [-10, 10] (area 400)
# plus 996 outer tangent half-planes at radius 20 (all strictly redundant for the square!)
hps = [(1, 0, -10), (-1, 0, -10), (0, 1, -10), (0, -1, -10)]
for k in range(996):
    ang = 2 * math.pi * k / 996
    a = round(100000 * math.cos(ang))
    b = round(100000 * math.sin(ang))
    if a == 0 and b == 0:
        continue
    # Guarantee a*x + b*y <= 20*(|a|+|b|) so entire square [-10,10]^2 is strictly inside
    c = -20 * (abs(a) + abs(b))
    hps.append((a, b, c))

t0 = time.perf_counter()
got = halfplane_intersection(hps)
dt = time.perf_counter() - t0
assert dt < 4.0, f"Too slow on N=1000: {dt:.2f}s"
assert got == ("BOUNDED", "400"), got

# Also 1000 active half-planes forming a convex 1000-gon (no redundant cuts)
hps2 = []
for k in range(1000):
    ang = 2 * math.pi * k / 1000
    a = round(100000 * math.cos(ang))
    b = round(100000 * math.sin(ang))
    if a == 0 and b == 0:
        continue
    hps2.append((a, b, -100000 * 10))
t1 = time.perf_counter()
got2 = halfplane_intersection(hps2)
dt2 = time.perf_counter() - t1
assert dt2 < 4.0, f"Too slow on active 1000-gon: {dt2:.2f}s"
assert got2[0] == "BOUNDED" and got2[1] is not None
val = Fraction(got2[1])
# Area of circle of radius 10 is 100*pi ~ 314.159265
assert 314.0 < float(val) < 314.5, float(val)
""",
            ),
        ],
    },
]

ALL_TASKS = FRONTIER_MATH + FRONTIER_CODING

# ---------------------------------------------------------------------------
# Scoring, parsing & repetition-loop analysis helpers
# ---------------------------------------------------------------------------
_UNIT_RE = re.compile(r"[A-Za-z0-9_]+|[\u3040-\u309F]+|[\u30A0-\u30FF]+|[\u4E00-\u9FFF]|[^\s]")


def split_think_tags(content: str, reasoning: str) -> tuple[str, str]:
    """Ensure <think>...</think> embedded in content is moved to reasoning if reasoning is empty."""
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


def extract_final_int(text: str) -> int | None:
    matches = re.findall(r"FINAL_ANSWER\s*:\s*`?\s*(-?\d[\d,]*)\s*`?", text, re.IGNORECASE)
    if matches:
        return int(matches[-1].replace(",", ""))
    boxed = re.findall(r"\\boxed\{\s*(-?\d[\d,]*)\s*\}", text)
    if boxed:
        return int(boxed[-1].replace(",", ""))
    return None


def extract_python_code(text: str) -> str:
    blocks = re.findall(r"```(?:python|py)?\s*\n(.*?)```", text, re.DOTALL | re.IGNORECASE)
    if blocks:
        return max(blocks, key=len).strip()
    return text.strip()


def check_forbidden_imports(code: str, forbid_modules: list[str]) -> str | None:
    if not forbid_modules:
        return None
    try:
        tree = ast.parse(code)
    except SyntaxError as e:
        return f"SyntaxError: {e}"
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                root = alias.name.split(".")[0]
                if root in forbid_modules:
                    return f"Forbidden import: {alias.name}"
        elif isinstance(node, ast.ImportFrom) and node.module:
            root = node.module.split(".")[0]
            if root in forbid_modules:
                return f"Forbidden import from: {node.module}"
    return None


def _ngram_rep_rate(seq: list[str], n: int) -> float:
    if len(seq) < n:
        return 0.0
    total = len(seq) - n + 1
    grams = Counter(tuple(seq[i : i + n]) for i in range(total))
    dup = sum(c - 1 for c in grams.values() if c > 1)
    return round(dup / total, 4)


def _max_tail_repeat_runs(text: str) -> int:
    """Detect consecutive repeated blocks near the end of text (classic runaway loop)."""
    tail = text[-2000:]
    if len(tail) < 60:
        return 1
    best_runs = 1
    for period in range(12, min(250, len(tail) // 3) + 1):
        chunk = tail[-period:]
        if not chunk.strip():
            continue
        runs = 1
        pos = len(tail) - 2 * period
        while pos >= 0 and tail[pos : pos + period] == chunk:
            runs += 1
            pos -= period
        if runs > best_runs:
            best_runs = runs
    return best_runs


def analyze_repetition(reasoning: str, content: str, finish_reason: str | None) -> dict:
    def _stats(txt: str) -> dict:
        non_ws = re.sub(r"\s+", "", txt)
        units = _UNIT_RE.findall(txt)
        return {
            "char_len": len(txt),
            "unit_8gram_rep": _ngram_rep_rate(units, 8),
            "char_16gram_rep": _ngram_rep_rate(list(non_ws), 16),
            "tail_repeat_runs": _max_tail_repeat_runs(txt),
        }

    r_st = _stats(reasoning)
    c_st = _stats(content)
    # Flag true repetition loop (avoiding false positives on normal algebraic/code boilerplate):
    # High global 8-gram/16-char duplication OR >=4 consecutive identical tail blocks.
    r_loop = (
        (r_st["char_len"] >= 200 and (r_st["unit_8gram_rep"] >= 0.25 or r_st["char_16gram_rep"] >= 0.28))
        or r_st["tail_repeat_runs"] >= 4
    )
    c_loop = (
        (c_st["char_len"] >= 200 and (c_st["unit_8gram_rep"] >= 0.25 or c_st["char_16gram_rep"] >= 0.28))
        or c_st["tail_repeat_runs"] >= 4
    )
    truncated = finish_reason == "length"
    return {
        "reasoning": r_st,
        "content": c_st,
        "reasoning_loop": r_loop,
        "content_loop": c_loop,
        "loop_detected": r_loop or c_loop,
        "truncated_at_max_tokens": truncated,
    }


def score_coding(
    item: dict,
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
            "tests_total": len(item["tests"]),
            "error": "No Python code extracted",
            "code_extracted_len": 0,
            "sandbox_backend": backend,
            "test_details": [],
        }
    forbid_err = check_forbidden_imports(code, item.get("forbid_modules") or [])
    if forbid_err:
        return {
            "passed": False,
            "tests_passed": 0,
            "tests_total": len(item["tests"]),
            "error": forbid_err,
            "code_extracted_len": len(code),
            "sandbox_backend": backend,
            "test_details": [],
        }

    tests_total = len(item["tests"])
    tests_passed = 0
    details = []
    first_err = None
    max_nproc = int(item.get("max_nproc", 0))

    for tname, tcode in item["tests"]:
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


# ---------------------------------------------------------------------------
# Routing mode configuration (default: exact for 100% backward compatibility)
# ---------------------------------------------------------------------------
ROUTING_CONFIG = {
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


def _infer_routing(report: dict) -> str:
    if report.get("routing"):
        return str(report["routing"])
    tune = (report.get("params") or {}).get("strata_tune") or {}
    rb = tune.get("route_bias")
    if rb == 0.0:
        return "exact"
    if rb == 0.5:
        return "fast"
    if rb == 1.0:
        return "default"
    model = report.get("model") or report.get("exact_model") or ""
    if model.endswith("-exact"):
        return "exact"
    if model.endswith("-fast"):
        return "fast"
    return "default"


# ---------------------------------------------------------------------------
# API client (streaming SSE with configurable routing & strata_tune)
# ---------------------------------------------------------------------------
def call_chat(
    url: str,
    model: str,
    prompt: str,
    max_tokens: int,
    timeout: int,
    strata_tune: dict[str, float] | None = None,
) -> dict:
    tune = dict(strata_tune) if strata_tune is not None else {"route_bias": 0.0, "route_bias_file": 0.0}
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": 0,
        "seed": 42,
        "reasoning_effort": "high",
        "strata_tune": tune,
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
    content_parts = []
    reasoning_parts = []
    timings = {}
    usage = {}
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
    fm_items = [r for r in results if r["category"] == "FM"]
    fc_items = [r for r in results if r["category"] == "FC"]

    speeds = [r["decode_tok_s"] for r in results if (r.get("decode_tok_s") or 0) > 0]
    ttfts = [r["ttft_s"] for r in results if (r.get("ttft_s") or 0) > 0]
    prefills = [r["prefill_tok_s"] for r in results if (r.get("prefill_tok_s") or 0) > 0]
    tot_tok = sum(r.get("predicted_n") or 0 for r in results)
    tot_ms = sum((r.get("predicted_ms") or 0.0) for r in results)
    tot_prompt_ms = sum((r.get("prompt_ms") or 0.0) for r in results)
    weighted_tps = (1000.0 * tot_tok / tot_ms) if tot_ms > 0 else 0.0

    est_think_list = [r.get("est_reasoning_tokens") or 0 for r in results]
    rep_loops = sum(1 for r in results if (r.get("repetition") or {}).get("loop_detected"))
    truncated = sum(1 for r in results if r.get("finish_reason") == "length")

    fm_ok = sum(1 for r in fm_items if r["score"].get("correct"))
    fc_ok = sum(1 for r in fc_items if r["score"].get("passed"))

    return {
        "FM_correct": fm_ok,
        "FM_total": len(fm_items),
        "FC_passed": fc_ok,
        "FC_total": len(fc_items),
        "FC_tests_passed": sum(r["score"].get("tests_passed", 0) for r in fc_items),
        "FC_tests_total": sum(r["score"].get("tests_total", 0) for r in fc_items),
        "total_passed": fm_ok + fc_ok,
        "total_tasks": len(results),
        "repetition_loops": rep_loops,
        "truncated_at_max_tokens": truncated,
        "avg_ttft_s": round(statistics.mean(ttfts), 3) if ttfts else 0.0,
        "median_ttft_s": round(statistics.median(ttfts), 3) if ttfts else 0.0,
        "avg_prefill_tok_s": round(statistics.mean(prefills), 2) if prefills else 0.0,
        "total_prompt_ms": round(tot_prompt_ms, 1),
        "avg_decode_tok_s": round(statistics.mean(speeds), 2) if speeds else 0.0,
        "weighted_decode_tok_s": round(weighted_tps, 2),
        "total_predicted_tokens": tot_tok,
        "total_est_reasoning_tokens": sum(est_think_list),
        "total_wall_s": round(sum(r.get("wall_s") or 0.0 for r in results), 2),
    }


def _ttft_stats_for_report(r: dict) -> tuple[float | None, float | None]:
    s = r.get("summary") or {}
    if s.get("avg_ttft_s") is not None and s.get("median_ttft_s") is not None:
        return float(s["avg_ttft_s"]), float(s["median_ttft_s"])
    vals = [x["ttft_s"] for x in (r.get("results") or []) if (x.get("ttft_s") or 0) > 0]
    if not vals:
        return None, None
    return round(statistics.mean(vals), 3), round(statistics.median(vals), 3)


def _prefill_tps_for_report(r: dict) -> float | None:
    s = r.get("summary") or {}
    if s.get("avg_prefill_tok_s"):
        return float(s["avg_prefill_tok_s"])
    vals = [x["prefill_tok_s"] for x in (r.get("results") or []) if (x.get("prefill_tok_s") or 0) > 0]
    return round(statistics.mean(vals), 1) if vals else None


def compare_reports(paths: list[str]) -> str:
    reports = [json.loads(Path(p).read_text(encoding="utf-8")) for p in paths]
    labels = [r.get("label") or Path(p).stem for r, p in zip(reports, paths)]

    lines = []
    lines.append("## Frontier Benchmark Summary Comparison")
    lines.append("| Metric | " + " | ".join(labels) + " |")
    lines.append("|---|" + "|".join(["---"] * len(labels)) + "|")

    def row(name, fn):
        lines.append(f"| {name} | " + " | ".join(fn(r) for r in reports) + " |")

    def _s(r: dict) -> dict:
        return r.get("summary") or {}

    def _fmt_ttft(r: dict) -> str:
        avg_t, med_t = _ttft_stats_for_report(r)
        return f"{avg_t:.3f} / {med_t:.3f}" if avg_t is not None and med_t is not None else "-"

    def _fmt_pf(r: dict) -> str:
        pf = _prefill_tps_for_report(r)
        return f"{pf:.1f}" if pf is not None else "-"

    row("Routing", lambda r: f"`{_infer_routing(r)}`")
    row("Model", lambda r: f"`{r.get('model') or r.get('exact_model', '')}`")
    row("Frontier Math (FM)", lambda r: f"**{_s(r).get('FM_correct', 0)}/{_s(r).get('FM_total', 0)}**")
    row("Frontier Coding (FC)", lambda r: f"**{_s(r).get('FC_passed', 0)}/{_s(r).get('FC_total', 0)}**")
    row("FC Unit Tests", lambda r: f"{_s(r).get('FC_tests_passed', 0)}/{_s(r).get('FC_tests_total', 0)}")
    row("Total Passed", lambda r: f"**{_s(r).get('total_passed', 0)}/{_s(r).get('total_tasks', 0)}**")
    row("Repetition Loops", lambda r: f"{_s(r).get('repetition_loops', 0)}/{_s(r).get('total_tasks', 0)}")
    row("Truncated (`length`)", lambda r: f"{_s(r).get('truncated_at_max_tokens', 0)}/{_s(r).get('total_tasks', 0)}")
    row("Mean / Median TTFT (s)", _fmt_ttft)
    row("Mean Prefill tok/s", _fmt_pf)
    row("Mean Decode tok/s", lambda r: f"{_s(r).get('avg_decode_tok_s', 0.0):.2f}")
    row("Weighted Decode tok/s", lambda r: f"{_s(r).get('weighted_decode_tok_s', 0.0):.2f}")
    row("Total predicted tokens", lambda r: f"{_s(r).get('total_predicted_tokens', 0)}")
    row("Est. reasoning tokens", lambda r: f"{_s(r).get('total_est_reasoning_tokens', 0)}")
    row("Total wall time (s)", lambda r: f"{_s(r).get('total_wall_s', 0.0):.1f}")

    lines.append("")
    lines.append("## Per-Item Frontier Breakdown")
    lines.append("| ID | Cat | " + " | ".join(labels) + " |")
    lines.append("|---|---|" + "|".join(["---"] * len(labels)) + "|")

    by_label = [{x["id"]: x for x in (r.get("results") or [])} for r in reports]
    all_ids = [t["id"] for t in ALL_TASKS if any(t["id"] in m for m in by_label)]

    for tid in all_ids:
        cat = next(m[tid]["category"] for m in by_label if tid in m)
        cells = []
        for m in by_label:
            x = m.get(tid)
            if not x:
                cells.append("-")
                continue
            sc = x.get("score") or {}
            tok = x.get("predicted_n", 0) or 0
            rtok = x.get("reasoning_tokens")
            think_disp = f"{rtok}" if rtok is not None else f"~{x.get('est_reasoning_tokens', 0)}"
            tps = x.get("decode_tok_s", 0.0) or 0.0
            ttft = x.get("ttft_s")
            ttft_s = f", ttft={ttft:.2f}s" if isinstance(ttft, (int, float)) and ttft > 0 else ""
            rep = x.get("repetition") or {}
            loop_tag = " [LOOP]" if rep.get("loop_detected") else ""
            trunc_tag = " [TRUNC]" if x.get("finish_reason") == "length" else ""
            if cat == "FM":
                mark = "PASS" if sc.get("correct") else "FAIL"
                cells.append(
                    f"{mark} (`{sc.get('extracted')}` vs `{sc.get('expected')}`, think={think_disp}/{tok}t @ {tps:.1f}{ttft_s}){loop_tag}{trunc_tag}"
                )
            else:
                mark = "PASS" if sc.get("passed") else "FAIL"
                cells.append(
                    f"{mark} ({sc.get('tests_passed', 0)}/{sc.get('tests_total', 0)}, think={think_disp}/{tok}t @ {tps:.1f}{ttft_s}){loop_tag}{trunc_tag}"
                )
        lines.append(f"| `{tid}` | {cat} | " + " | ".join(cells) + " |")

    return "\n".join(lines)


def self_test(sandbox: str = "auto", docker_image: str = DEFAULT_DOCKER_IMAGE) -> None:
    backend = resolve_sandbox_backend(sandbox, docker_image=docker_image)
    assert extract_final_int("Step by step...\nFINAL_ANSWER: 7,627,554") == 7627554
    assert extract_final_int("Result is \\boxed{18432}.") == 18432
    ok_rep = analyze_repetition(
        "By CRT we decompose M = 64 * 27 * 25 * 31 into coprime prime powers. "
        "Next apply Lifting The Exponent for p=2 and p=3 on x^42 - 1 to characterize residues. "
        "Finally sum over divisors of 60 weighted by the Mobius function to count exact order 60 elements.",
        "FINAL_ANSWER: 18432",
        "stop",
    )
    assert ok_rep["loop_detected"] is False, ok_rep
    bad_rep = analyze_repetition("Wait let me recheck this calculation again. " * 25, "", "length")
    assert bad_rep["loop_detected"] is True, bad_rep
    assert resolve_routing("ds41", "exact") == ("ds41-exact", {"route_bias": 0.0, "route_bias_file": 0.0})
    assert resolve_routing("ds41", "fast") == ("ds41-fast", {"route_bias": 0.5, "route_bias_file": 0.3})
    assert resolve_routing("ds41", "default") == ("ds41", {"route_bias": 1.0, "route_bias_file": 0.6})

    # Verify sandboxed coding evaluation (pass + failure)
    mock_task = {
        "id": "FC_sandbox_smoke",
        "forbid_modules": [],
        "tests": [("add", "assert add2(2, 3) == 5")],
    }
    sc_ok = score_coding(mock_task, "```python\ndef add2(a, b):\n    return a + b\n```", sandbox=sandbox, docker_image=docker_image)
    assert sc_ok["passed"] is True and sc_ok["sandbox_backend"] == backend, sc_ok
    sc_bad = score_coding(mock_task, "```python\ndef add2(a, b):\n    return a - b\n```", sandbox=sandbox, docker_image=docker_image)
    assert sc_bad["passed"] is False and sc_bad["sandbox_backend"] == backend, sc_bad
    print(f"eval_frontier_ab.py self-test OK (sandbox_backend={backend})")


def main():
    ap = argparse.ArgumentParser(description="Frontier Math & Coding A/B Evaluation Suite")
    ap.add_argument("--url", default="http://127.0.0.1:8150")
    ap.add_argument("--routing", choices=["exact", "fast", "default"], default="exact")
    ap.add_argument("--label", default="baseline")
    ap.add_argument("--out", default="benchmarks/results/quality_frontier.json")
    ap.add_argument("--max-tokens", type=int, default=8192)
    ap.add_argument("--timeout", type=int, default=600)
    ap.add_argument("--only", default="", help="Comma-separated category (FM,FC) or task id filter")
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

    with urllib.request.urlopen(args.url.rstrip("/") + "/health", timeout=15) as r:
        health = json.load(r)
    base_model = health["model"]
    target_model, strata_tune = resolve_routing(base_model, args.routing)

    tasks = ALL_TASKS
    if args.only:
        filters = {x.strip() for x in args.only.split(",") if x.strip()}
        tasks = [t for t in ALL_TASKS if t["id"] in filters or t["category"] in filters]
        if not tasks:
            raise SystemExit(f"No tasks matched --only={args.only}")

    print(
        f"[eval_frontier_ab] label={args.label} routing={args.routing} url={args.url} model={target_model} "
        f"tasks={len(tasks)} max_tokens={args.max_tokens} timeout={args.timeout}s strata_tune={strata_tune}",
        flush=True,
    )

    results = []
    for idx, task in enumerate(tasks, 1):
        tid = task["id"]
        cat = task["category"]
        print(f"[{idx:02d}/{len(tasks):02d}] {tid} ...", end=" ", flush=True)
        try:
            resp = call_chat(args.url, target_model, task["prompt"], args.max_tokens, args.timeout, strata_tune=strata_tune)
        except (urllib.error.URLError, TimeoutError, OSError) as e:
            print(f"ERROR: {e}", flush=True)
            results.append(
                {
                    "id": tid,
                    "category": cat,
                    "prompt": task["prompt"],
                    "error": str(e),
                    "finish_reason": "error",
                    "ttft_s": 0.0,
                    "prompt_n": 0,
                    "prompt_ms": 0.0,
                    "prefill_tok_s": 0.0,
                    "decode_tok_s": 0.0,
                    "predicted_n": 0,
                    "predicted_ms": 0.0,
                    "reasoning_tokens": None,
                    "est_reasoning_tokens": 0,
                    "wall_s": 0.0,
                    "repetition": analyze_repetition("", "", "error"),
                    "score": (
                        {"expected": task.get("expected"), "extracted": None, "correct": False}
                        if cat == "FM"
                        else {
                            "passed": False,
                            "tests_passed": 0,
                            "tests_total": len(task["tests"]),
                            "error": str(e),
                            "test_details": [],
                        }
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
        pred_tps = tm.get("predicted_per_second") or (1000.0 * pred_n / pred_ms if pred_ms > 0 else 0.0)
        comp_details = usage.get("completion_tokens_details") or {}
        reasoning_tokens = comp_details.get("reasoning_tokens")

        content = resp["content"]
        reasoning = resp["reasoning"]
        tot_chars = len(reasoning) + len(content)
        est_reasoning_tokens = (
            int(reasoning_tokens)
            if reasoning_tokens is not None
            else (round(pred_n * len(reasoning) / tot_chars) if tot_chars > 0 else 0)
        )
        rep = analyze_repetition(reasoning, content, resp["finish_reason"])

        if cat == "FM":
            extracted = extract_final_int(content)
            if extracted is None:
                extracted = extract_final_int(reasoning)
            score = {
                "expected": task["expected"],
                "extracted": extracted,
                "correct": extracted == task["expected"],
            }
            tag = f"{'PASS' if score['correct'] else 'FAIL'} ({extracted} vs {task['expected']})"
        else:
            score = score_coding(task, content, sandbox=args.sandbox, docker_image=args.docker_image)
            tag = f"{'PASS' if score['passed'] else 'FAIL'} ({score['tests_passed']}/{score['tests_total']})"
            if not score["passed"] and score.get("error"):
                tag += f" [{score['error'][:60]}]"

        loop_str = " LOOP!" if rep["loop_detected"] else ""
        print(
            f"{tag} | think~{est_reasoning_tokens}/{pred_n} tok @ {pred_tps:.1f} tok/s | "
            f"ttft={resp['ttft_s']:.2f}s | {resp['wall_s']:.1f}s | finish={resp['finish_reason']}{loop_str}",
            flush=True,
        )

        results.append(
            {
                "id": tid,
                "category": cat,
                "prompt": task["prompt"],
                "finish_reason": resp["finish_reason"],
                "wall_s": resp["wall_s"],
                "ttft_s": resp["ttft_s"],
                "prompt_n": int(prompt_n),
                "cache_n": int(tm.get("cache_n", 0) or 0),
                "prompt_ms": round(prompt_ms, 2),
                "prefill_tok_s": round(float(prefill_tps), 2),
                "predicted_n": int(pred_n),
                "predicted_ms": round(pred_ms, 2),
                "reasoning_tokens": reasoning_tokens,
                "est_reasoning_tokens": est_reasoning_tokens,
                "decode_tok_s": round(float(pred_tps), 2),
                "repetition": rep,
                "reasoning_text": reasoning,
                "content_text": content,
                "score": score,
            }
        )

    summary = summarize_results(results)
    report = {
        "label": args.label,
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
    out_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\n=== FRONTIER SUMMARY ===")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(f"Saved: {out_path}")


if __name__ == "__main__":
    main()
