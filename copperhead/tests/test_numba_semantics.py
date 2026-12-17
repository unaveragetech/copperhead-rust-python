"""Numba semantic compatibility layer (1.3.2).

Review reproducers: integer overflow, list/ndarray mutation
(double-apply on fallback), container identity, frozen globals --
in explicit numba mode and auto tournament mode.  CPython semantics
must win every time; declining Numba is always acceptable, silently
wrong is not.
"""
import pytest

import copperhead as cp
from copperhead.numba_backend import numba_available

needs_numba = pytest.mark.skipif(not numba_available(),
                                 reason="numba not installed")
ENGINES = ["numba", "auto"]


def square(n):
    return n * n


def increment(values):
    values[0] += 1
    return values[0]


def identity(values):
    return values


@needs_numba
@pytest.mark.parametrize("engine", ENGINES)
def test_int_overflow_never_wraps(engine):
    f = cp.jit(square, engine=engine, warn=False)
    assert f(2) == 4
    assert f(2 ** 32) == 18446744073709551616
    assert f(3) == 9  # small inputs still work after a guarded decline


@needs_numba
@pytest.mark.parametrize("engine", ENGINES)
def test_list_mutation_copied_back_once(engine):
    f = cp.jit(increment, engine=engine, warn=False)
    a = [1]
    assert f(a) == 2
    assert a == [2]
    assert f(a) == 3
    assert a == [3]


@needs_numba
@pytest.mark.parametrize("engine", ENGINES)
def test_ndarray_mutation_not_double_applied(engine):
    np = pytest.importorskip("numpy")
    f = cp.jit(increment, engine=engine, warn=False)
    b = np.array([1])
    assert f(b) == 2
    assert b.tolist() == [2]


@needs_numba
@pytest.mark.parametrize("engine", ENGINES)
def test_returned_container_identity(engine):
    f = cp.jit(identity, engine=engine, warn=False)
    c = [1, 2]
    assert f(c) is c


@needs_numba
@pytest.mark.parametrize("engine", ENGINES)
def test_global_change_invalidates(engine):
    ns = {}
    exec("G = 10\ndef use_g(x):\n    return x + G\n", ns)
    f = cp.jit(ns["use_g"], engine=engine, warn=False)
    assert f(2) == 12
    ns["G"] = 100
    assert f(2) == 102


@needs_numba
@pytest.mark.parametrize("engine", ENGINES)
def test_bounds_check_fallback_genuine_exception(engine):
    def oob(values):
        return values[5]
    f = cp.jit(oob, engine=engine, warn=False)
    with pytest.raises(IndexError):
        f([1, 2])


@needs_numba
def test_aliasing_declines_numba():
    def add_first(a, b):
        a[0] += b[0]
        return a[0]
    f = cp.jit(add_first, engine="numba", warn=False)
    a = [1]
    assert f(a, a) == 2
    assert a == [2]  # applied exactly once via fallback


@needs_numba
def test_impure_function_declines_numba():
    calls = []

    def impure(n):
        calls.append(n)
        return n + 1
    f = cp.jit(impure, engine="numba", warn=False)
    assert f(1) == 2
    assert calls == [1]  # no speculative/verification replays
    assert f.numba_calls == 0


@needs_numba
def test_closure_declines_numba():
    k = 5

    def add_k(n):
        return n + k
    f = cp.jit(add_k, engine="numba", warn=False)
    assert f(1) == 6
    assert f.numba_calls == 0


@needs_numba
def test_series_accumulation_guard():
    def series(n):
        total = 0
        for i in range(n):
            total += i
        return total
    f = cp.jit(series, engine="numba", warn=False)
    assert f(1000) == 499500
    assert f(200000) == 19999900000


@needs_numba
def test_tournament_only_successful_candidates():
    from copperhead.autotuner import tournament
    winner, table = tournament(
        {"bad": lambda a: (False, "declined"),
         "good": lambda a: 42}, [1], reps=2)
    assert winner == "good"
    assert table["bad"] is None
