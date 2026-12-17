"""1.3.12: identity provenance, verifier graph, ndarray metadata,
deepcopy buffer graph, comparator consolidation, tournament
fail-closed/warnings, scoped demotion."""
import warnings

import pytest

import copperhead as cp
from copperhead.autotuner import (
    _copy_args, _outcome_match, _state_match, args_eligible,
    tournament,
)
from copperhead.numba_backend import _values_match

np = pytest.importorskip("numpy")
pytest.importorskip("numba")


def _heavy(body):
    return body


# -- identity provenance: explicit engines + admitted auto --------

def _pair(a):
    s = 0.0
    for i in range(100000):
        s += i * 0.5
    return (a, a)


def _elem(a):
    s = 0.0
    for i in range(100000):
        s += i * 0.5
    return a[0]


def _shared_local(a):
    s = 0.0
    for i in range(100000):
        s += i * 0.5
    x = [1.5, 2.5]
    return (x, x)


def _min2(a, b):
    s = 0.0
    for i in range(100000):
        s += i * 0.5
    return min(a, b)


def _unpack(a):
    s = 0.0
    for i in range(100000):
        s += i * 0.5
    x, y = a
    return x


def _direct(a):
    s = 0.0
    for i in range(100000):
        s += i * 0.5
    return a


@pytest.mark.parametrize("engine", ["rust", "numba", "auto"])
def test_nested_mutable_pair_identity(engine):
    f = cp.jit(engine=engine)(_pair)
    a = [1.5, 2.5]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r = f(a)
    assert r[0] is a and r[1] is a


@pytest.mark.parametrize("engine", ["rust", "numba", "auto"])
@pytest.mark.parametrize("value", [10 ** 30, 1.5, "hello world"])
def test_scalar_element_identity(engine, value):
    f = cp.jit(engine=engine)(_elem)
    a = [value, value]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        assert f(a) is a[0]


@pytest.mark.parametrize("engine", ["rust", "numba", "auto"])
def test_shared_local_and_min_and_unpack(engine):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r = cp.jit(engine=engine)(_shared_local)([1.0])
        assert r[0] is r[1]
        a, b = 1.5, 2.5
        assert cp.jit(engine=engine)(_min2)(a, b) is a
        x = 3.5
        assert cp.jit(engine=engine)(_unpack)([x, 4.5]) is x


@pytest.mark.parametrize("engine", ["rust", "numba", "auto"])
def test_direct_param_identity_reconstructed(engine):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        a = [1.5]
        assert cp.jit(engine=engine)(_direct)(a) is a
        x = 1.5
        assert cp.jit(engine=engine)(_direct)(x) is x


# -- graph verifier nested scalar identity -------------------------

def test_graph_nested_scalar_identity():
    x = float("1.5")
    assert _outcome_match(x, [[x]], x, [[x]])
    assert not _outcome_match(x, [[x]], float("1.5"), [[x]])
    y = float("2.5")
    assert _state_match([y, y], [y, y])
    assert not _state_match([y, y], [float("2.5"), float("2.5")])
    assert not _state_match([float("2.5"), float("2.5")], [y, y])
    big = 10 ** 30
    assert not _state_match([big, big], [int(str(big)), int(str(big))])


# -- ndarray metadata + deepcopy buffer graph ----------------------

def test_ndarray_metadata_state_match():
    base = np.arange(10.0)
    view = base[::2]
    assert not _state_match(view, view.copy())
    ro = np.arange(3.0)
    ro.flags.writeable = False
    assert not _state_match(ro, ro.copy())
    assert _state_match(view, base[::2])
    # value-only mode ignores layout
    assert _state_match(view, view.copy(), ndarray_metadata=False)


def test_deepcopy_preserves_buffer_graph():
    base = np.arange(10.0)
    view = base[::2]
    copied_base, copied_view = _copy_args([base, view], set())
    assert np.shares_memory(copied_base, copied_view)
    assert copied_view.base is copied_base
    assert copied_view.strides == view.strides
    copied_view[0] = 99.0
    assert copied_base[0] == 99.0
    assert base[0] == 0.0
    ro = np.arange(3.0)
    ro.flags.writeable = False
    (copied_ro,) = _copy_args([ro], set())
    assert not copied_ro.flags.writeable


def test_unpreservable_buffer_rejected():
    arr = np.frombuffer(b"\x00" * 16, dtype=np.float64)
    assert not args_eligible([arr])


# -- comparator consolidation --------------------------------------

def test_signed_zero_and_nan_sign_everywhere():
    assert not _values_match(-0.0, 0.0)
    assert not _values_match(-float("nan"), float("nan"))
    assert _values_match(float("nan"), float("nan"))
    assert not _state_match(np.array([-0.0]), np.array([0.0]))
    assert not _state_match(np.array([-float("nan")]),
                            np.array([float("nan")]))
    assert not _values_match([1.5, -0.0], [1.5, 0.0])


# -- tournament fail-closed / warnings -----------------------------

def test_reference_raises_during_timing_fails_closed():
    calls = {"n": 0}

    def ref(a):
        calls["n"] += 1
        if calls["n"] > 1:
            raise RuntimeError("unstable reference")
        return a[0] + 1

    winner, table = tournament(
        {"python": ref, "rust": lambda a: a[0] + 1}, [1], reps=3)
    assert winner == "python"
    assert table == {"python": None, "rust": None}


def test_warnings_mismatch_disqualifies():
    def ref(a):
        warnings.warn("overflow", RuntimeWarning)
        return a[0]

    winner, table = tournament(
        {"python": ref, "rust": lambda a: a[0]}, [1], reps=3)
    assert winner == "python"
    assert table["rust"] is None

    def cand(a):
        warnings.warn("overflow", RuntimeWarning)
        return a[0]

    winner, table = tournament(
        {"python": ref, "rust": cand}, [1], reps=3)
    assert table["rust"] is not None


# -- demotion scoped per specialization ----------------------------

def test_demotion_scoped_per_specialization():
    def f(a):
        s = 0
        for i in range(100000):
            s += i
        return a[0] + s

    g = cp.jit(engine="auto")(f)
    scope_int = g._demotion_scope([[1, 2]], None)
    scope_float = g._demotion_scope([[1.5, 2.5]], None)
    assert scope_int != scope_float
    for _ in range(3):
        g._record_backend_decline("numba", scope_int)
    assert g._is_demoted("numba", scope_int)
    assert not g._is_demoted("numba", scope_float)
