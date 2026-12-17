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
            assert (isinstance(a, float) and math.isnan(a) and math.isnan(b)) or (
                type(a) is type(b) and a == b
                and (not isinstance(a, tuple)
                     or [type(x) for x in a] == [type(x) for x in b])), (args, a, b)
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
    # max() of floats returns the stored element object itself;
    # identity cannot be reconstructed by value, so this falls
    # back to Python with identity preserved.
    xs = [1.5, -2.5, 0.5]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        assert largest_f(xs) is xs[0]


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


# ── Tuples, slicing, membership ─────────────────────────────────────────────

@cp.jit
def pair(a, b):
    return a + b, a - b


@cp.jit
def triple(x):
    return x, x * 2.0, x > 0


@cp.jit
def unpack_pair(a, b):
    q, r = pair(a, b)
    return q * 1000 + r


@cp.jit
def unpack_literal(x):
    a, b = x, x + 1
    return a * 10 + b


@cp.jit
def tuple_arg(t):
    return t[0] * 100 + t[1]


@cp.jit
def tuple_mixed_arg(t):
    return t[0] + t[1]


@cp.jit
def tuple_runtime_index(t, i):
    return t[i]


@cp.jit
def tuple_var(x):
    t = (x, x + 1, x + 2)
    return t[-1] - t[0] + len(t)


@cp.jit
def tuple_unpack_var(x):
    t = (x, x * 3)
    a, b = t
    return b - a


@cp.jit
def tuple_eq(x):
    return (x, 2) == (1, 2)


@cp.jit
def tuple_for(t):
    total = 0
    for v in t:
        total += v
    return total


@cp.jit
def unpack_mismatch(x):
    a, b, c = pair(x, 1)
    return a + b + c


def test_tuple_return():
    check(pair, [(7, 2), (0, 0), (-5, 9)])
    check(triple, [(3,), (-2,), (0,)])


def test_tuple_unpack():
    check(unpack_pair, [(7, 2), (10, 4)])
    check(unpack_literal, [(5,), (-1,)])
    check(tuple_unpack_var, [(4,), (-3,)])


def test_tuple_argument_and_index():
    check(tuple_arg, [((5, 6),), ((-1, 2),)])
    check(tuple_mixed_arg, [((2, 0.5),), ((-1, 1.25),)])
    check(tuple_runtime_index, [((10, 20, 30), 0), ((10, 20, 30), 2),
                                ((10, 20, 30), -1), ((10, 20, 30), 3),
                                ((10, 20, 30), -4)])
    check(tuple_var, [(10,), (-4,)])
    check(tuple_eq, [(1,), (2,)])
    check(tuple_for, [((1, 2, 3),), ((7,),)])


def test_tuple_unpack_mismatch_value_error():
    with pytest.raises(ValueError):
        unpack_mismatch(5)


@cp.jit
def slice_sum(xs, a, b):
    ys = xs[a:b]
    return sum(ys) * 100 + len(ys)


@cp.jit
def slice_step(xs, a, b, c):
    ys = xs[a:b:c]
    return sum(ys) * 100 + len(ys)


@cp.jit
def slice_rev(xs):
    ys = xs[::-1]
    return ys[0] * 1000 + ys[-1] * 10 + len(ys)


@cp.jit
def slice_open(xs):
    return sum(xs[2:]) + sum(xs[:2]) * 1000 + sum(xs[:]) * 1000000


@cp.jit
def slice_of_slice(xs):
    return sum(xs[1:6][::2])


@cp.jit
def slice_min_max(xs):
    return min(xs[1:]) * 100 + max(xs[:-1])


@cp.jit
def slice_for(xs):
    total = 0
    for v in xs[::2]:
        total += v
    return total


@cp.jit
def slice_float(xs):
    ys = xs[::-2]
    return ys[0] + len(ys)


XS = [10, 20, 30, 40, 50, 60]


def test_slicing_bounds():
    check(slice_sum, [(XS, 1, 3), (XS, 0, 6), (XS, -3, -1), (XS, 4, 2),
                      (XS, -100, 100), (XS, 100, 200), (XS, 2, 2),
                      (XS, -1, -4), ([7], 0, 1), ([7], 5, 9)])


def test_slicing_steps():
    check(slice_step, [(XS, 0, 6, 2), (XS, 5, 0, -1), (XS, 5, 0, -2),
                       (XS, 0, 6, -1), (XS, -1, -7, -3), (XS, 100, -100, -2),
                       (XS, 0, 6, 0)])
    check(slice_rev, [(XS,), ([1],), ([1, 2],)])
    check(slice_open, [(XS,), ([5, 6],)])
    check(slice_of_slice, [(XS,), ([1, 2, 3],)])
    check(slice_min_max, [(XS,), ([9, 1, 8],)])
    check(slice_for, [(XS,), ([3],)])
    check(slice_float, [([1.5, 2.5, 3.5, 4.5],), ([0.5],)])


@cp.jit
def contains_i(x, xs):
    return x in xs


@cp.jit
def contains_not_i(x, xs):
    return x not in xs


@cp.jit
def contains_f(x, xs):
    return x in xs


@cp.jit
def contains_mixed(x, xs):
    return x in xs


@cp.jit
def contains_slice(x, xs):
    return x in xs[1:-1]


def test_membership_int():
    check(contains_i, [(3, [1, 2, 3]), (9, [1, 2, 3]), (1, [1]),
                       (-5, [-5, 0, 5])])
    check(contains_not_i, [(3, [1, 2, 3]), (9, [1, 2, 3])])
    check(contains_slice, [(20, XS), (10, XS), (60, XS), (30, XS)])


def test_membership_float_and_mixed():
    check(contains_f, [(2.5, [1.5, 2.5]), (9.5, [1.5, 2.5]),
                       (float("inf"), [1.0, float("inf")]),
                       (0.0, [-0.0, 1.0])])
    # int needle in float list and float needle in int list: exact equality
    check(contains_mixed, [(1, [1.0, 2.0]), (3, [1.0, 2.0]),
                           (2.0, [1, 2, 3]), (2.5, [1, 2, 3]),
                           (2 ** 60 + 1, [float(2 ** 60)]),
                           (2 ** 60, [float(2 ** 60)])])


def test_membership_nan_reruns_python():
    # Identity-or-equality: same NaN object in list -> True (CPython),
    # distinct NaN -> False. Native code must not guess; it re-runs.
    nan = float("nan")
    assert contains_f(nan, [1.0, nan]) is True
    assert contains_f(float("nan"), [1.0, float("nan")]) is False
