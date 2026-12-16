"""Coverage additions: enumerate, zip, min/max(list), round, divmod unpack."""
import math
import warnings

import pytest

import copperhead as cp
from copperhead.jit import rust_available

pytestmark = pytest.mark.skipif(not rust_available(), reason="rustc not installed")


def check(jf, cases):
    for args in cases:
        before = jf.native_calls
        try:
            expected = ("ok", jf.py_func(*args))
        except Exception as e:  # noqa: BLE001
            expected = ("err", type(e))
        try:
            got = ("ok", jf(*args))
        except Exception as e:  # noqa: BLE001
            got = ("err", type(e))
        assert expected[0] == got[0], (args, expected, got)
        if expected[0] == "ok":
            a, b = expected[1], got[1]
            assert (math.isnan(a) and math.isnan(b)) or (
                type(a) is type(b) and a == b), (args, a, b)
            assert jf.native_calls > before, (args, "fell back to Python")
        else:
            assert expected[1] is got[1], (args, expected, got)


@cp.jit
def weighted(xs):
    total = 0
    for i, x in enumerate(xs):
        total += i * x
    return total


@cp.jit
def weighted_start(xs):
    total = 0
    for i, x in enumerate(xs, 10):
        total += i * x
    return total


@cp.jit
def dot(xs, ys):
    total = 0.0
    for x, y in zip(xs, ys):
        total += x * y
    return total


@cp.jit
def zip_mixed(xs, ys):
    total = 0.0
    for x, y in zip(xs, ys):
        total += x + y
    return total


@cp.jit
def smallest(xs):
    return min(xs)


@cp.jit
def largest_f(xs):
    return max(xs)


@cp.jit
def rounded(x):
    return round(x)


@cp.jit
def dm(a, b):
    q, r = divmod(a, b)
    return q * 1000 + r


@cp.jit
def dm_f(a, b):
    q, r = divmod(a, b)
    return q + r


def test_enumerate():
    check(weighted, [([5, 6, 7],), ([1],), ([-3, 0, 9, 9],)])


def test_enumerate_start():
    check(weighted_start, [([5, 6, 7],), ([2],)])


def test_zip():
    check(dot, [([1.0, 2.0], [3.0, 4.0]), ([1.0], [3.0, 4.0, 5.0]),
                ([1.0, 2.0, 3.0], [4.0])])


def test_zip_mixed_types():
    check(zip_mixed, [([1, 2], [0.5, 0.25])])


def test_min_max_list():
    check(smallest, [([3, 1, 2],), ([-5],), ([7, 7, 7],)])
    check(largest_f, [([1.5, -2.5, 0.5],), ([float("nan"), 1.0],),
                      ([1.0, float("nan")],)])


def test_min_empty_raises_value_error():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with pytest.raises(ValueError):
            smallest([])


def test_round_half_even():
    check(rounded, [(0.5,), (1.5,), (2.5,), (3.5,), (-0.5,), (-1.5,),
                    (2.4,), (2.6,), (1e15 + 0.5,)])


def test_divmod_unpack():
    check(dm, [(17, 5), (-17, 5), (17, -5), (-17, -5), (0, 3)])
    check(dm_f, [(17.5, 5.0), (-17.5, 5.0), (7.0, -2.0)])
