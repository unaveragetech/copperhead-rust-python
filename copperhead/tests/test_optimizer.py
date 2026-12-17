"""Forward optimizer tests: proof-guarded transforms, levels, algorithm
substitution, differential verification, and standalone Rust export.

Every optimized function is checked against CPython on edge cases; the
load-bearing checks (overflow, floor division for unproven signs,
recursion depth) must *remain* where the proof does not discharge them.
"""
import copy
import json
import math
import os
import random

import pytest

import copperhead as cp
from copperhead.jit import rust_available
from copperhead.optimizer import (
    OptimizerSettings, differential_check, optimize_source,
    readonly_containers,
)

pytestmark = pytest.mark.skipif(not rust_available(),
                                reason="rustc not installed")

MAX_I64 = 2 ** 63 - 1


def dot(a, b):
    s = 0.0
    for i in range(len(a)):
        s += a[i] * b[i]
    return s


def collatz(n):
    steps = 0
    while n > 1:
        if n % 2 == 0:
            n = n // 2
        else:
            n = 3 * n + 1
        steps += 1
    return steps


def sieve(n):
    flags = [1] * (n + 1)
    count = 0
    for i in range(2, n + 1):
        if flags[i]:
            count += 1
            j = i * i
            while j <= n:
                flags[j] = 0
                j += i
    return count


def monte_carlo(samples):
    state = 123456789
    inside = 0
    for i in range(samples):
        state = (1103515245 * state + 12345) % 2147483648
        x = state / 2147483648.0
        state = (1103515245 * state + 12345) % 2147483648
        y = state / 2147483648.0
        if x * x + y * y <= 1.0:
            inside += 1
    return 4.0 * inside / samples


def fib(n):
    if n < 2:
        return n
    return fib(n - 1) + fib(n - 2)


def calculate(n):
    total = 0
    for i in range(n):
        total += i
    return total


def check(jf, cases):
    for args in cases:
        expected_args = copy.deepcopy(args)
        got_args = copy.deepcopy(args)
        try:
            expected = ("ok", jf.py_func(*expected_args))
        except Exception as e:  # noqa: BLE001
            expected = ("err", type(e).__name__)
        try:
            got = ("ok", jf(*got_args))
        except Exception as e:  # noqa: BLE001
            got = ("err", type(e).__name__)
        assert expected[0] == got[0], (args, expected, got)
        if expected[0] == "ok":
            if isinstance(expected[1], float):
                assert repr(expected[1]) == repr(got[1]), (args, expected, got)
            else:
                assert expected[1] == got[1], (args, expected, got)
        else:
            assert expected[1] == got[1], (args, expected, got)
        assert expected_args == got_args, (args, expected_args, got_args)


# ---------------------------------------------------------------------------
# Levels and defaults
# ---------------------------------------------------------------------------

def test_default_and_level0_unchanged():
    plain = cp.jit(dot)
    level0 = cp.jit(dot, optimize=0)
    assert plain.rust_source([1.0], [2.0]) == level0.rust_source([1.0], [2.0])
    assert "cp_dot_1" in plain.rust_source([1.0], [2.0])


def test_optimize_option_validation():
    with pytest.raises(ValueError):
        cp.jit(dot, optimize="turbo")
    with pytest.raises(ValueError):
        cp.jit(dot, optimize=9)


def test_levels_reduce_source():
    counts = []
    for level in (1, 2, 3, 4):
        src = cp.jit(dot, optimize=level).rust_source([1.0], [2.0])
        counts.append(src.count("\n"))
    assert counts[0] < 100           # dead prelude gone at level 1
    assert counts[-1] <= counts[0]   # higher levels never bloat
    src4 = cp.jit(dot, optimize=4).rust_source([1.0], [2.0])
    assert "fn dot(a: &[f64], b: &[f64])" in src4
    assert "zip" in src4
    assert "mod_i" not in src4


def test_forward_is_level4_and_verified():
    jf = cp.jit(dot, optimize="forward")
    a, b = [1.0, 2.0, 3.0], [4.0, 5.0, 6.0]
    assert jf(a, b) == 32.0
    assert a == [1.0, 2.0, 3.0] and b == [4.0, 5.0, 6.0]
    assert jf.native_calls == 1
    assert "differential check vs plain build: passed" in jf.explain(a, b)
    assert readonly_containers(jf.rust_source(a, b)) == (0, 1)


# ---------------------------------------------------------------------------
# Proof-guarded check elision: fired where proven, kept where not
# ---------------------------------------------------------------------------

def test_collatz_sign_proven_but_overflow_kept():
    jf = cp.jit(collatz, optimize="forward")
    check(jf, [(1,), (2,), (27,), (97,), (871,), (0,), (-5,)])
    src = jf.rust_source(27)
    assert ">> 1" in src and "& 1i64" in src      # n > 1 proven
    assert "checked_mul" in src                    # 3*n+1 may overflow
    assert "mod_i" not in src and "fdiv_i" not in src


def test_floor_div_kept_for_unproven_sign():
    def halve(a):
        return a // 2 + a % 2

    jf = cp.jit(halve, optimize="forward")
    check(jf, [(7,), (-7,), (0,), (-1,), (MAX_I64,), (-MAX_I64,)])
    src = jf.rust_source(7)
    assert "fdiv_i" in src and "mod_i" in src  # -7 // 2 == -4, not -3


def test_overflow_kept_and_bigint_fallback():
    def triple(x):
        return 3 * x + 1

    jf = cp.jit(triple, optimize="forward")
    check(jf, [(0,), (10,), (MAX_I64,), (-MAX_I64,)])
    assert "checked_mul" in jf.rust_source(1)


def test_sieve_bounds_elided():
    jf = cp.jit(sieve, optimize="forward")
    check(jf, [(0,), (1,), (2,), (10,), (100,), (1000,)])
    src = jf.rust_source(100)
    assert "ix(" not in src
    assert "while j <= n" in src


def test_monte_carlo_state_range_proven():
    jf = cp.jit(monte_carlo, optimize="forward")
    check(jf, [(1,), (100,), (10000,)])
    src = jf.rust_source(100)
    assert "& 2147483647i64" in src       # mod 2**31 of non-negative
    assert "checked_mul" not in src       # state range proves no overflow
    with pytest.raises(ZeroDivisionError):
        jf(0)


def test_fib_recursion_depth_kept():
    jf = cp.jit(fib, optimize="forward")
    check(jf, [(0,), (1,), (10,), (25,)])
    src = jf.rust_source(10)
    assert "depth" in src                 # recursion guard is load-bearing
    assert "(n - 1i64)" in src            # n >= 2 after base case


def test_mutating_argument_not_readonly():
    def bump(a):
        a.append(99)
        a[0] += 1
        return len(a)

    jf = cp.jit(bump, optimize="forward")
    a = [1, 2]
    assert jf(a) == 3
    assert a == [2, 2, 99]
    assert readonly_containers(jf.rust_source([1])) == ()


# ---------------------------------------------------------------------------
# Algorithm substitution
# ---------------------------------------------------------------------------

def test_arithmetic_series():
    jf = cp.jit(calculate, optimize="forward")
    check(jf, [(0,), (1,), (10,), (1000,), (-5,)])
    assert jf(10 ** 9) == 10 ** 9 * (10 ** 9 - 1) // 2
    src = jf.rust_source(10)
    assert "closed form" in src and "i128" in src
    assert "for " not in src.split("fn calculate")[1].split("fn cp_entry")[0]


def test_series_overflow_falls_back_to_cpython():
    def weighted(n):
        total = 0
        for i in range(n):
            total += 1000000 * i
        return total

    jf = cp.jit(weighted, optimize="forward")
    # Result overflows i64; CPython recomputes the exact big int.
    n = 10000000
    assert jf(n) == 1000000 * n * (n - 1) // 2
    assert jf(100) == weighted(100)


def test_sum_of_squares_and_geometric():
    def squares(n):
        total = 0
        for i in range(n):
            total += i * i
        return total

    def power2(n):
        x = 1
        for i in range(n):
            x *= 2
        return x

    jf = cp.jit(squares, optimize="forward")
    check(jf, [(0,), (1,), (10,), (1000,), (-3,)])
    assert "closed form" in jf.rust_source(10)
    jf2 = cp.jit(power2, optimize="forward")
    check(jf2, [(0,), (1,), (10,), (62,), (100,), (-1,)])
    assert "checked_pow" in jf2.rust_source(10)


def test_iterator_substitutions():
    def count_big(a):
        count = 0
        for x in a:
            if x > 10:
                count += 1
        return count

    def smallest(a):
        m = a[0]
        for x in a:
            if x < m:
                m = x
        return m

    def find(a, t):
        for i in range(len(a)):
            if a[i] == t:
                return i
        return -1

    jf = cp.jit(count_big, optimize="forward")
    check(jf, [([1, 20, 30],), ([5],), ([100, 200],)])
    assert ".filter(" in jf.rust_source([1])
    jf = cp.jit(smallest, optimize="forward")
    check(jf, [([3, 1, 2],), ([5],), ([-1, -9, 0],)])
    assert ".min()" in jf.rust_source([1])
    jf = cp.jit(find, optimize="forward")
    check(jf, [([1, 2, 3], 2), ([1, 2, 3], 9), ([5], 5)])
    assert ".position(" in jf.rust_source([1], 1)


def test_fill_and_copy_substitutions():
    def zero(a):
        for i in range(len(a)):
            a[i] = 0
        return a

    def duplicate(a):
        b: list[int] = []
        for x in a:
            b.append(x)
        return b

    jf = cp.jit(zero, optimize="forward")
    check(jf, [([1, 2, 3],), ([5],)])
    assert ".fill(" in jf.rust_source([1])
    jf = cp.jit(duplicate, optimize="forward")
    check(jf, [([1, 2],), ([7],)])
    assert "extend_from_slice" in jf.rust_source([1])


def test_substitution_skipped_inside_try():
    def guarded(n):
        total = 0
        try:
            for i in range(n):
                total += 1000000 * i
        except OverflowError:
            return -1
        return total

    jf = cp.jit(guarded, optimize="forward")
    check(jf, [(10,), (100,)])
    # Inside try, the OverflowError is observable: no closed form.
    assert "closed form" not in jf.rust_source(10)


# ---------------------------------------------------------------------------
# CSE / DCE / level-5 permissions
# ---------------------------------------------------------------------------

def test_cse_hoisting():
    def weighted(a):
        s = 0
        for x in a:
            s += len(a) + len(a) + x
        return s

    jf = cp.jit(weighted, optimize="forward")
    check(jf, [([1, 2, 3],), ([5],), ([1, 2, 3, 4, 5],)])
    assert "shared_" in jf.rust_source([1])


def test_level5_requires_permission():
    def total(a):
        s = 0.0
        for x in a:
            s += x
        return s

    strict = cp.jit(total, optimize=5)
    assert "partial" not in strict.rust_source([1.0])
    check(strict, [([1.0, 2.0, 3.0],), ([0.1] * 100,)])

    relaxed = cp.jit(total, optimize=5, allow_float_reassoc=True)
    assert "partial" in relaxed.rust_source([1.0])
    values = [0.1] * 1000
    assert math.isclose(relaxed(values), total(values), rel_tol=1e-12)


def test_approx_math_requires_permission():
    def inv_sqrt(x):
        return 1.0 / math.sqrt(x)

    strict = cp.jit(inv_sqrt, optimize=5)
    assert "recip" not in strict.rust_source(2.0)
    check(strict, [(2.0,), (9.0,)])
    relaxed = cp.jit(inv_sqrt, optimize=5, allow_approx_math=True)
    assert "recip" in relaxed.rust_source(2.0)
    assert math.isclose(relaxed(2.0), inv_sqrt(2.0), rel_tol=1e-6)


# ---------------------------------------------------------------------------
# Differential fuzz on optimized output
# ---------------------------------------------------------------------------

def test_differential_fuzz():
    rng = random.Random(20261216)

    def poly(a, b):
        s = 0
        for i in range(len(a)):
            s += a[i] * b - i
        return s

    def clamp_div(x, lo, hi):
        if x < lo:
            return lo
        if x > hi:
            return hi
        return x // 3 + x % 3

    for fn, make_case in [
        (dot, lambda: ([rng.uniform(-10, 10) for _ in range(rng.randrange(1, 8))],
                       [rng.uniform(-10, 10) for _ in range(rng.randrange(1, 8))])),
        (collatz, lambda: (rng.randrange(1, 5000),)),
        (poly, lambda: ([rng.randrange(-50, 50) for _ in range(rng.randrange(1, 8))],
                        rng.randrange(-10, 10))),
        (clamp_div, lambda: (rng.randrange(-100, 100), -5, 10)),  # -5: cached int, identity-safe param return
        (calculate, lambda: (rng.randrange(-5, 500),)),
        (sieve, lambda: (rng.randrange(0, 300),)),
    ]:
        jf = cp.jit(fn, optimize="forward")
        cases = [make_case() for _ in range(40)]
        mismatches = differential_check(fn, jf, cases)
        assert mismatches == [], (fn.__name__, mismatches[:3])
        assert jf.native_calls > 0


def test_optimizer_source_api_and_measure():
    src = cp.jit(calculate).rust_source(10)
    result = optimize_source(src, OptimizerSettings(level=4))
    assert result.changed
    assert result.after.lines < result.before.lines
    assert any(r.name == "algorithm_substitution" for r in result.transforms)
    # Measured-runtime objective term is accepted and used.
    measured = optimize_source(
        src, OptimizerSettings(level=4),
        measure=lambda s: s.count("for "))
    assert measured.changed


def test_cache_key_includes_optimizer_settings():
    from copperhead.jit import build_library
    src = cp.jit(calculate, optimize="forward").rust_source(10)
    a = build_library(src, key_extra="optimizer:test:a")
    b = build_library(src, key_extra="optimizer:test:b")
    assert a != b
    assert os.path.exists(a) and os.path.exists(b)


# ---------------------------------------------------------------------------
# Standalone export
# ---------------------------------------------------------------------------

def test_export_project(tmp_path):
    sim = tmp_path / "simulation.py"
    sim.write_text(
        "import copperhead as cp\n\n\n"
        "@cp.jit\n"
        "def calculate(n: int) -> int:\n"
        "    total = 0\n"
        "    for i in range(n):\n"
        "        total += i\n"
        "    return total\n\n\n"
        "@cp.jit\n"
        "def dot(a: list[float], b: list[float]) -> float:\n"
        "    s = 0.0\n"
        "    for i in range(len(a)):\n"
        "        s += a[i] * b[i]\n"
        "    return s\n")
    out = tmp_path / "optimized"
    from copperhead.cli import main
    rc = main(["optimize", str(sim), "--level", "5", "--export-rust",
               "--out", str(out)])
    assert rc == 0
    for name in ("simulation.rs", "Cargo.toml", "optimization-report.json",
                 "benchmark-results.json", "equivalence-tests.rs",
                 "README.md"):
        assert (out / name).exists(), name
    rust = (out / "simulation.rs").read_text()
    assert "pub fn calculate" in rust
    assert "closed form" in rust
    assert "cp_entry" not in rust
    report = json.loads((out / "optimization-report.json").read_text())
    assert report["level"] == 5
    # Cargo when present, direct rustc equivalence run otherwise --
    # never a KeyError on a rustc-only install.
    verified = report["verified"]
    if "cargo_test_returncode" in verified:
        assert verified["cargo_test_returncode"] == 0
    else:
        assert verified["rustc_test_returncode"] == 0
    bench = json.loads((out / "benchmark-results.json").read_text())
    assert bench["results"]
    tests = (out / "equivalence-tests.rs").read_text()
    assert "equivalence_calculate" in tests


# ---------------------------------------------------------------------------
# Control-flow liveness regressions (1.2.0 dead-store bug)
# ---------------------------------------------------------------------------

def test_dead_store_across_branch_not_eliminated():
    # The release-blocking 1.2.0 bug: DCE removed x = 10 because the
    # next textual occurrence was the conditional x = 20, so
    # branch(False) silently returned 0.  First call is True on
    # purpose: sample-only verification passed this.
    def branch(b):
        x = 10
        if b:
            x = 20
        return x

    for level in (1, 2, 3, 4, 5):
        jf = cp.jit(branch, optimize=level)
        assert jf(True) == 20
        assert jf(False) == 10
        assert jf.native_calls == 2


def test_dead_store_nested_loop_and_if_else():
    def nested(n, b):
        x = 7
        for i in range(n):
            for j in range(n):
                if b:
                    x = i + j
        return x

    def if_else(b):
        x = 1
        if b:
            x = 2
        else:
            x = 3
        return x

    def loop_carried(n):
        # x read at the top of the next iteration: the store at the
        # bottom is live via the back-edge.
        x = 0
        total = 0
        for i in range(n):
            total += x
            x = i + 1
        return total

    def loop_reset(n):
        # Redundant-looking reset inside the loop is a real reset on
        # every iteration after the first.
        x = 0
        total = 0
        for i in range(n):
            x = 0
            x = x + i
            total += x
        return total

    check(cp.jit(nested, optimize="forward"),
          [(3, True), (3, False), (0, True), (0, False), (1, False)])
    check(cp.jit(if_else, optimize="forward"), [(True,), (False,)])
    check(cp.jit(loop_carried, optimize="forward"),
          [(0,), (1,), (5,), (10,)])
    check(cp.jit(loop_reset, optimize="forward"), [(0,), (1,), (5,)])


def test_dead_store_try_except_paths():
    def guarded(n):
        x = 10
        try:
            x = 100 // n
        except ZeroDivisionError:
            pass
        return x

    def guarded2(n):
        x = 10
        y = 0
        try:
            y = 100 // n
            x = 20
        except ZeroDivisionError:
            y = -1
        return x + y

    check(cp.jit(guarded, optimize="forward"), [(2,), (0,), (-3,)])
    check(cp.jit(guarded2, optimize="forward"), [(2,), (0,)])


def test_probe_inputs_flip_branches():
    from copperhead.optimizer import probe_inputs
    probes = probe_inputs((True, 100, [1, 2, 3, 4]))
    assert (False, 100, [1, 2, 3, 4]) in probes
    assert any(p[1] == 0 for p in probes)
    assert any(p[2] == [1] for p in probes)
    # Sign-preserving shrink: a negative countdown is never sent
    # positive, and vice versa.
    assert all(p[0] <= 0 for p in probe_inputs((-50,)))
    assert len(probes) <= 16


def test_branchy_differential_fuzz():
    # Random branchy functions: conditional stores, loop-carried
    # values, early returns -- the shape textual transforms get wrong.
    rng = random.Random(20261217)

    def make_fn(seed):
        r = random.Random(seed)
        a, b, c, d = (r.randrange(-20, 20) for _ in range(4))

        def fn(n, flag):
            x = a
            total = 0
            for i in range(n):
                if flag:
                    x = i + b
                if i % 3 == 0:
                    total += x
                else:
                    x = c
                if i == d:
                    total += 1
            if flag:
                total += x
            return total

        return fn

    for seed in range(12):
        fn = make_fn(seed)
        jf = cp.jit(fn, optimize="forward")
        cases = [(rng.randrange(0, 12), rng.random() < 0.5)
                 for _ in range(30)]
        # Ensure both branch outcomes run, True first.
        cases = [(5, True), (5, False)] + cases
        mismatches = differential_check(fn, jf, cases)
        assert mismatches == [], (seed, mismatches[:3])


def test_sieve_optimized_build_actually_accepted():
    # 1.2.0 bounds_elision emitted `unsafe { *v.get_unchecked_mut(i) } = x`,
    # which does not compile (unsafe block is not a place expression);
    # the candidate silently fell back to plain.  Assert acceptance,
    # not just correct results.
    jf = cp.jit(sieve, optimize="forward")
    assert jf(100) == 25
    assert jf(1000) == 168
    assert "differential check vs plain build: passed" in jf.explain(100)


def test_ocean_minimal_regressions():
    # The two independent Ocean miscompilations: CSE hoisting a cast of
    # a nested loop variable, and dead-initialiser removal deleting a
    # per-iteration reset.
    def cse_bug(n):
        total = 0.0
        for i in range(n):
            for k in range(12):
                a = k * 0.52
                total += a + k * 0.8
        return total

    def reset_bug(n):
        total = 0.0
        for i in range(n):
            hgt = 0.0
            for k in range(12):
                hgt += 1.0
            total += hgt
        return total

    for fn in (cse_bug, reset_bug):
        jf = cp.jit(fn, optimize="forward")
        check(jf, [(0,), (1,), (3,), (7,)])
        assert "differential check vs plain build: passed" in jf.explain(3), \
            jf.explain(3)


def test_per_transform_rollback_isolates_bad_transform(monkeypatch):
    # Inject a broken transform; the candidate must fail verification,
    # roll back only that transform, and keep the rest -- not discard
    # the whole optimization or, worse, accept the wrong result.
    import copperhead.optimizer as opt

    original = opt._TRANSFORMS["const_propagation"]

    def broken(src):
        new, count, note = original(src)
        if "20i64" in new:
            return new.replace("20i64", "21i64"), count + 1, note
        return new, count, note

    monkeypatch.setitem(opt._TRANSFORMS, "const_propagation", broken)

    def branch(b):
        x = 10
        if b:
            x = 20
        return x

    jf = cp.jit(branch, optimize="forward")
    assert jf(True) == 20
    assert jf(False) == 10
    report = jf._optimizer_report
    assert report.verified is True
    assert "const_propagation" in report.dropped
    assert "rolled back" in jf.explain(True)


def test_char_scalarize_forward():
    # One-char string var must scalarise to a codepoint: correct
    # results incl. ord(), range compares, unicode char.
    def checksum(n):
        s = "aB3 éZ"
        total = 0
        for i in range(n):
            c = s[i % len(s)]
            if c == "a" or c == "é":
                total += 10
            elif c >= "0" and c <= "9":
                total += ord(c) - 48
            else:
                total += ord(c) % 7
        return total

    jf = cp.jit(checksum, optimize="forward")
    assert jf(1000) == checksum(1000)
    assert "char_scalarize" in jf.explain(1000)


def test_char_scalarize_declines_other_uses():
    # c also used as a string (concatenation): must not scalarise,
    # result still exact.
    def build(n):
        s = "ab"
        out = ""
        for i in range(n):
            c = s[i % len(s)]
            if c == "a":
                out += c
        return out

    jf = cp.jit(build, optimize="forward")
    assert jf(10) == build(10)
