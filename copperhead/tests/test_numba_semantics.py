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


# -- 1.3.3: while-loop growth guards, strings, dicts -------------------

def collatz(n):
    steps = 0
    while n != 1:
        n = n // 2 if n % 2 == 0 else 3 * n + 1
        steps += 1
    return steps


@needs_numba
@pytest.mark.parametrize("engine", ENGINES)
def test_collatz_while_growth_numba(engine):
    f = cp.jit(collatz, engine=engine, warn=False)
    assert f(27) == 111
    assert f(97) == 118
    if engine == "numba":
        assert f.numba_calls == 2


@needs_numba
def test_collatz_guard_trip_falls_back_exact():
    f = cp.jit(collatz, engine="numba", warn=False)
    assert f(27) == 111
    # Initial value above the guard threshold: Numba declines this
    # call before any wrap; CPython result is exact, and small
    # inputs still use Numba afterwards.
    assert f(2 ** 61 + 1) == collatz(2 ** 61 + 1)
    assert f.numba_calls == 1
    assert f(97) == 118
    assert f.numba_calls == 2


@needs_numba
def test_while_growth_mid_loop_guard():
    def grow(x):
        while x < 10 ** 18:
            x = x * 3 + 1
        return x
    f = cp.jit(grow, engine="numba", warn=False)
    assert f(1) == grow(1)
    assert f.numba_calls == 1

    def square_while(x):
        while x < 10 ** 12:
            x = x * x
        return x
    g = cp.jit(square_while, engine="numba", warn=False)
    # Guard trips before the squaring that would wrap int64;
    # fallback returns the exact Python integer.
    assert g(2) == 18446744073709551616


@needs_numba
def test_counter_while_trip_count_proof():
    def wseries(n):
        total = 0
        i = 0
        while i < n:
            total += i
            i += 1
        return total
    f = cp.jit(wseries, engine="numba", warn=False)
    assert f(1000) == 499500
    assert f.numba_calls == 1

    def wbig(n):
        total = 0
        i = 0
        while i < n:
            total += i * 1000000000
            i += 1
        return total
    g = cp.jit(wbig, engine="numba", warn=False)
    assert g(10) == wbig(10)
    # Trip-count proof shows the accumulator would overflow:
    # decline, exact CPython result, no wrap.
    assert g(3000000) == wbig(3000000)
    assert g.numba_calls == 1


@needs_numba
@pytest.mark.parametrize("engine", ENGINES)
def test_string_checksum_numba(engine):
    def checksum(s):
        total = 0
        for i in range(len(s)):
            total += ord(s[i])
        return total
    f = cp.jit(checksum, engine=engine, warn=False)
    assert f("hello") == 532
    assert f("héllo→") == checksum("héllo→")
    if engine == "numba":
        assert f.numba_calls == 2


@needs_numba
def test_string_iteration_and_return():
    def count_a(s):
        n = 0
        for ch in s:
            if ch == "a":
                n += 1
        return n
    f = cp.jit(count_a, engine="numba", warn=False)
    assert f("banana") == 3
    assert f.numba_calls == 1

    def shout(s):
        return s + "!"
    g = cp.jit(shout, engine="numba", warn=False)
    assert g("hi") == "hi!"
    assert g.numba_calls == 1


@needs_numba
@pytest.mark.parametrize("engine", ENGINES)
def test_dict_lookup_and_mutation_transactional(engine):
    def bump(d, k):
        d[k] = d.get(k, 0) + 1
        return d[k]
    f = cp.jit(bump, engine=engine, warn=False)
    d = {"z": 1, "a": 2}
    assert f(d, "a") == 3
    assert d == {"z": 1, "a": 3}
    assert list(d) == ["z", "a"]          # key order preserved
    assert f(d, "m") == 1
    assert d == {"z": 1, "a": 3, "m": 1}
    assert list(d) == ["z", "a", "m"]
    if engine == "numba":
        assert f.numba_calls == 2


@needs_numba
def test_dict_iteration_items_and_delete():
    def dsum(d):
        total = 0
        for k in d:
            total += d[k]
        return total
    f = cp.jit(dsum, engine="numba", warn=False)
    assert f({"a": 3, "b": 4}) == 7
    assert f.numba_calls == 1

    def ditems(d):
        total = 0
        for k, v in d.items():
            total += v
        return total
    g = cp.jit(ditems, engine="numba", warn=False)
    assert g({"a": 3, "b": 4}) == 7
    assert g.numba_calls == 1

    def delkey(d, k):
        del d[k]
        return len(d)
    h = cp.jit(delkey, engine="numba", warn=False)
    d = {"a": 1, "b": 2}
    assert h(d, "a") == 1
    assert d == {"b": 2}
    assert h.numba_calls == 1


@needs_numba
def test_dict_identity_and_declines():
    f = cp.jit(identity, engine="numba", warn=False)
    d = {"a": 1}
    assert f(d) is d
    assert f.numba_calls == 1

    def lookup(d):
        return d["a"]
    g = cp.jit(lookup, engine="numba", warn=False)
    # Mixed value types and empty dicts decline precisely; results
    # stay exact via fallback.
    assert g({"a": 1, "b": "x"}) == 1
    assert g.numba_calls == 0

    def dlen(d):
        return len(d)
    h = cp.jit(dlen, engine="numba", warn=False)
    assert h({}) == 0
    assert h.numba_calls == 0


@needs_numba
def test_reassigned_param_return_is_value_not_identity():
    def grow(x):
        x = x * 3 + 1
        return x
    f = cp.jit(grow, engine="numba", warn=False)
    assert f(1) == 4
    assert f.numba_calls == 1


@needs_numba
def test_counter_while_with_escape_condition():
    def mandel(width):
        total = 0
        for py in range(width):
            for px in range(width):
                cr = px / width * 3.0 - 2.1
                ci = py / width * 2.4 - 1.2
                zr = 0.0
                zi = 0.0
                it = 0
                while zr * zr + zi * zi <= 4.0 and it < 200:
                    tmp = zr * zr - zi * zi + cr
                    zi = 2.0 * zr * zi + ci
                    zr = tmp
                    it += 1
                total += it
        return total
    f = cp.jit(mandel, engine="numba", warn=False)
    assert f(50) == mandel(50)
    assert f.numba_calls == 1


@needs_numba
def test_local_dict_counter_and_local_string():
    def dict_counter(n):
        counts: dict[int, int] = {}
        for i in range(n):
            key = (i * 37) % 997
            if key in counts:
                counts[key] += 1
            else:
                counts[key] = 1
        total = 0
        for key in counts:
            total += key * counts[key]
        return total
    f = cp.jit(dict_counter, engine="numba", warn=False)
    assert f(5000) == dict_counter(5000)
    assert f.numba_calls == 1

    def string_checksum(n):
        s = "the quick brown fox 0123456789; "
        total = 0
        for i in range(n):
            c = s[i % len(s)]
            if c == "a" or c == "e":
                total += 10
            elif c >= "0" and c <= "9":
                total += ord(c) - 48
            else:
                total += ord(c) % 7
        return total
    g = cp.jit(string_checksum, engine="numba", warn=False)
    assert g(10000) == string_checksum(10000)
    assert g.numba_calls == 1
