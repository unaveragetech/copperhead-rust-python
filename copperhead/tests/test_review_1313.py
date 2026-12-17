"""1.3.13: object provenance IR -- small-int cache bound,
equal-valued assignment, identity builtins, shared local scalar,
list concat/repetition element identity, per-call revalidation
of warmed auto choices, ndarray root buffer identity /
writeability / hidden contents, warning class identity, and
NaN payload strictness."""
import struct
import warnings

import pytest

import copperhead as cp
from copperhead.autotuner import (
    _copy_args, _outcome_match, _state_match, tournament,
)
from copperhead.numba_backend import _values_match

np = pytest.importorskip("numpy")
pytest.importorskip("numba")

ENGINES = ["rust", "numba", "auto"]


def _burn():
    s = 0.0
    for i in range(100000):
        s += i * 0.5
    return s


def _elem(a):
    s = 0.0
    for i in range(100000):
        s += i * 0.5
    return a[0]


def _assign_only(a, b):
    s = 0.0
    for i in range(100000):
        s += i * 0.5
    a[0] = b
    return 1


def _assign_dict(a, b):
    s = 0.0
    for i in range(100000):
        s += i * 0.5
    a["x"] = b
    return 1


def _append(a, b):
    s = 0.0
    for i in range(100000):
        s += i * 0.5
    a.append(b)
    return len(a)


def _int_id(a):
    s = 0.0
    for i in range(100000):
        s += i * 0.5
    return int(a)


def _float_id(a):
    s = 0.0
    for i in range(100000):
        s += i * 0.5
    return float(a)


def _abs_id(a):
    s = 0.0
    for i in range(100000):
        s += i * 0.5
    return abs(a)


def _min_id(a, b):
    s = 0.0
    for i in range(100000):
        s += i * 0.5
    return min(a, b)


def _max_id(a, b):
    s = 0.0
    for i in range(100000):
        s += i * 0.5
    return max(a, b)


def _get_default(a, b):
    s = 0.0
    for i in range(100000):
        s += i * 0.5
    return a.get("y", b)


def _shared_local(a):
    s = 0.0
    for i in range(100000):
        s += i * 0.5
    x = a + 1.0
    y = x
    return (x, y)


def _concat(a, b):
    s = 0.0
    for i in range(100000):
        s += i * 0.5
    return a + b


def _repeat(a):
    s = 0.0
    for i in range(100000):
        s += i * 0.5
    return a * 3


def _run(engine, fn, warm, edge):
    g = cp.jit(engine=engine)(fn)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        g(*warm())
        args = edge()
        return g, g(*args), args


@pytest.mark.parametrize("engine", ENGINES)
def test_small_int_cache_bound(engine):
    # CPython caches -5..256, not -256: -6 is a fresh object.
    _g, r, args = _run(engine, _elem,
                       lambda: ([1],), lambda: ([int("-6")],))
    assert r is args[0][0]


@pytest.mark.parametrize("engine", ENGINES)
def test_equal_valued_assignment_provenance(engine):
    # Warmed unequal, then a[0] == b but a[0] is not b: copy-back
    # must not reuse the equal object already stored.
    _g, _r, args = _run(engine, _assign_only,
                        lambda: ([0.0], 2.5),
                        lambda: ([1.5], float("1.5")))
    assert args[0][0] is args[1]
    _g, _r, args = _run(engine, _assign_dict,
                        lambda: ({"x": 0.0}, 2.5),
                        lambda: ({"x": 1.5}, float("1.5")))
    assert args[0]["x"] is args[1]
    _g, _r, args = _run(engine, _append,
                        lambda: ([0.0], 2.5),
                        lambda: ([1.5], float("1.5")))
    assert args[0][-1] is args[1]


@pytest.mark.parametrize("engine", ENGINES)
def test_identity_builtins(engine):
    _g, r, args = _run(engine, _int_id,
                       lambda: (1,), lambda: (int("100001"),))
    assert r is args[0]
    _g, r, args = _run(engine, _float_id,
                       lambda: (1.5,), lambda: (float("1.5"),))
    assert r is args[0]
    # abs(int) is the int itself when non-negative.
    _g, r, args = _run(engine, _abs_id,
                       lambda: (-100001,), lambda: (int("100001"),))
    assert r is args[0]
    _g, r, args = _run(engine, _min_id,
                       lambda: (1, 2),
                       lambda: (int("100001"), int("100002")))
    assert r is args[0]
    _g, r, args = _run(engine, _max_id,
                       lambda: (1, 2),
                       lambda: (int("100001"), int("100002")))
    assert r is args[1]
    _g, r, args = _run(engine, _get_default,
                       lambda: ({"x": 1}, 2),
                       lambda: ({"x": 1}, float("2.5")))
    assert r is args[1]


@pytest.mark.parametrize("engine", ENGINES)
def test_shared_local_scalar_and_concat_repeat(engine):
    _g, r, _args = _run(engine, _shared_local,
                        lambda: (0.5,), lambda: (1.5,))
    assert r[0] is r[1]
    _g, r, args = _run(engine, _concat,
                       lambda: ([1], [2]),
                       lambda: ([int("-6")], [int("-7")]))
    assert r[0] is args[0][0] and r[1] is args[1][0]
    _g, r, args = _run(engine, _repeat,
                       lambda: ([1],), lambda: ([int("-6")],))
    assert all(x is args[0][0] for x in r)


def test_warmed_auto_revalidates_per_call():
    # Choice warmed native on identity-safe values; the edge
    # call of the same specialisation must revalidate.
    g = cp.jit(engine="auto")(_elem)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        assert g([1]) == 1
        a = [int("-6")]
        assert g(a) is a[0]
        assert g([2]) == 2


# -- ndarray root buffer identity / writeability / hidden data --

def test_ndarray_root_hidden_contents_match():
    base = np.arange(10.0)
    view = base[::2]
    other_base = np.arange(10.0)
    other_base[1] = 99.0        # hidden from the view
    other_view = other_base[::2]
    assert not _state_match(view, other_view)
    assert _state_match(view, base[::2])


def test_ndarray_root_writeability_and_chain_copy():
    base = np.arange(10.0)
    mid = base[::2]
    view = mid[1:]
    base.flags.writeable = False
    # view/mid inherit readonly from the root.
    (copied,) = _copy_args([view], set())
    assert copied.base is not None
    # NumPy flattens .base to the ultimate root.
    assert copied.base.shape == base.shape
    assert copied.base.strides == base.strides
    # Root readonly, view still writeable -- exactly as original.
    assert copied.flags.writeable == view.flags.writeable
    assert not copied.base.flags.writeable
    root = copied
    while root.base is not None:
        root = root.base
    assert not root.flags.writeable
    assert root.shape == base.shape
    # Hidden contents preserved.
    assert _state_match(view, copied)


def test_ndarray_root_identity_in_outcome():
    base = np.arange(10.0)
    view = base[::2]
    detached_base = np.arange(10.0)
    detached_view = detached_base[::2]
    # Reference returns a view of its argument; candidate returns
    # an equal view over a detached root: reject.
    assert not _outcome_match(view, [base], detached_view, [base])
    assert _outcome_match(view, [base], base[::2], [base])


# -- warning class identity + NaN payload --

def test_warning_class_identity():
    class MyWarning(UserWarning):
        pass

    class OtherWarning(UserWarning):
        pass

    MyWarning.__name__ = OtherWarning.__name__ = "SameName"

    def ref(a):
        warnings.warn("boom", MyWarning)
        return a[0]

    def cand(a):
        warnings.warn("boom", OtherWarning)
        return a[0]

    winner, table = tournament(
        {"python": ref, "rust": cand}, [1], reps=3)
    assert winner == "python"
    assert table["rust"] is None


def _nan(payload):
    return struct.unpack(">d", struct.pack(">Q", payload))[0]


def test_nan_payload_strict():
    a = _nan(0x7FF8000000000001)
    b = _nan(0x7FF8000000000002)
    assert not _values_match(a, b)
    assert _values_match(a, _nan(0x7FF8000000000001))
    assert not _state_match([a], [b])
    assert not _values_match(np.array([a]), np.array([b]))
    assert _values_match(np.array([a]),
                         np.array([_nan(0x7FF8000000000001)]))
    assert not _values_match(np.float64(a), np.float64(b))
    assert not _values_match(complex(a, 1.0), complex(b, 1.0))
