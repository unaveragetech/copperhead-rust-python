"""Differential fuzz tests: @cp.jit vs CPython on generated inputs/functions.

Deterministic (fixed seeds). For cases that should compile, we also assert the
native path actually ran, so a silent fallback cannot mask a wrong result.
"""
import importlib.util
import math
import random
import warnings

import pytest

import copperhead as cp
from copperhead.jit import rust_available

pytestmark = pytest.mark.skipif(not rust_available(), reason="rustc not installed")

INTS = [0, 1, -1, 2, -2, 7, -7, 100, -100, 2**31, -(2**31), 2**53 + 1,
        2**62, -(2**62), 2**63 - 1, -(2**63)]
FLOATS = [0.0, -0.0, 1.5, -1.5, 0.1, -0.1, 1e10, -1e10, 1e-10,
          float("inf"), float("-inf"), float("nan"), 2.5, -2.5]


def same(a, b):
    if isinstance(a, float) and isinstance(b, float):
        return (math.isnan(a) and math.isnan(b)) or (
            a == b and math.copysign(1, a) == math.copysign(1, b))
    return type(a) is type(b) and a == b


def outcome(f, *args):
    try:
        return ("ok", f(*args))
    except Exception as e:  # noqa: BLE001
        return ("err", type(e))


def check(jf, cases, expect_native=True):
    for args in cases:
        before = jf.native_calls
        e = outcome(jf.py_func, *args)
        g = outcome(jf, *args)
        assert e[0] == g[0], (args, e, g)
        if e[0] == "ok":
            assert same(e[1], g[1]), (args, e, g)
            if expect_native:
                assert jf.native_calls > before, (args, "fell back to Python")
        else:
            assert e[1] is g[1], (args, e, g)


@cp.jit
def int_arith(a, b):
    return (a + b) * 3 - a // (b % 7 + 8) + a % (b % 5 + 6)


@cp.jit
def int_div(a, b):
    return a / b


@cp.jit
def int_floordivmod(a, b):
    return a // b * 1000003 + a % b


@cp.jit
def float_ops(a, b):
    return a // b + a % b * 2.0 - a / b


@cp.jit
def mixed(a, b):
    return a * b + a - b / 3.0


@cp.jit
def overflow_fn(a, b):
    return a * b + a


@cp.jit
def list_ops(xs):
    total = 0
    for i in range(len(xs)):
        total += xs[i] * (i + 1)
    return total + xs[-1]


@cp.jit
def loop_fn(n):
    total = 0
    i = 0
    while i < n:
        if i % 3 == 0:
            total += i
        elif i % 3 == 1:
            total -= 1
        else:
            total += 2
        i += 1
    return total


def test_int_arith_fuzz():
    rng = random.Random(42)
    cases = [(rng.choice(INTS), rng.choice(INTS)) for _ in range(60)]
    cases += [(rng.randint(-10**6, 10**6), rng.randint(-10**6, 10**6))
              for _ in range(60)]
    check(int_arith, cases, expect_native=False)  # overflow legitimately falls back


def test_int_div_correctly_rounded():
    rng = random.Random(1)
    cases = []
    for _ in range(200):
        a = rng.randint(-(2**63), 2**63 - 1)
        b = rng.randint(-(2**62), 2**62) or 3
        cases.append((a, b))
    cases += [(0, -5), (0, 5), (2**63 - 1, 1), (-(2**63), -1), (1, 3), (-1, 3)]
    check(int_div, cases)


def test_int_floordivmod_edges():
    cases = [(a, b) for a in INTS for b in (1, -1, 2, -2, 7, -7)]
    check(int_floordivmod, cases, expect_native=False)


def test_zero_division():
    check(int_div, [(1, 0), (0, 0), (-5, 0)], expect_native=False)
    check(float_ops, [(1.0, 0.0), (1.0, -0.0)], expect_native=False)
    check(int_floordivmod, [(1, 0)], expect_native=False)


def test_float_ops_fuzz():
    rng = random.Random(7)
    cases = [(rng.choice(FLOATS), rng.choice([f for f in FLOATS if f != 0.0]))
             for _ in range(80)]
    cases += [(rng.uniform(-100, 100), rng.uniform(-10, 10) or 1.0)
              for _ in range(80)]
    check(float_ops, cases, expect_native=False)


def test_mixed_int_float():
    rng = random.Random(9)
    cases = [(rng.choice(INTS), rng.choice(FLOATS)) for _ in range(60)]
    check(mixed, cases, expect_native=False)


def test_overflow_falls_back_exactly():
    cases = [(2**62, 4), (2**63 - 1, 2), (-(2**63), -1), (10**9, 10**9), (3, 4)]
    check(overflow_fn, cases, expect_native=False)


def test_list_ops_fuzz():
    rng = random.Random(11)
    cases = [([rng.randint(-50, 50) for _ in range(rng.randint(1, 12))],)
             for _ in range(40)]
    check(list_ops, cases)
    check(list_ops, [([],)], expect_native=False)  # IndexError via Python


def test_loop_fn():
    check(loop_fn, [(n,) for n in (0, 1, 2, 3, 10, 100, 999)])


def test_aliasing_chained_assign_falls_back():
    @cp.jit
    def alias():
        a = b = [1, 2]
        a[0] = 99
        return b[0]

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        assert alias() == 99
    assert alias.native_calls == 0


def test_bool_list_not_compiled_as_ints():
    @cp.jit
    def first(xs):
        return xs[0]

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r = first([True, False])
    assert r is True


# ---- generated expression functions -----------------------------------------

def _gen_expr(rng, depth):
    if depth == 0 or rng.random() < 0.3:
        return rng.choice(["a", "b", "c", str(rng.randint(-9, 9))])
    op = rng.choice(["+", "-", "*", "//", "%"])
    left = _gen_expr(rng, depth - 1)
    if op in ("//", "%"):
        right = f"({_gen_expr(rng, depth - 1)} % 5 + 6)"
    elif op == "*":
        right = f"({_gen_expr(rng, depth - 1)} % 9)"
    else:
        right = _gen_expr(rng, depth - 1)
    return f"({left} {op} {right})"


def test_generated_expressions(tmp_path):
    rng = random.Random(2026)
    src = ["import copperhead as cp\n"]
    for i in range(10):
        expr = _gen_expr(rng, 3)
        src.append(f"@cp.jit\ndef gen{i}(a, b, c):\n    return {expr}\n")
    mod_file = tmp_path / "gen_fns.py"
    mod_file.write_text("\n".join(src))
    spec = importlib.util.spec_from_file_location("gen_fns", mod_file)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    for i in range(10):
        jf = getattr(mod, f"gen{i}")
        cases = [(rng.randint(-100, 100), rng.randint(-100, 100),
                  rng.randint(-100, 100)) for _ in range(30)]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            check(jf, cases, expect_native=False)
        assert jf.native_calls > 0, f"gen{i} never ran natively"
