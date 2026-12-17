"""1.3.8 independent-review regressions (1.3.7 verification).

A. Float interval stale after array writes (abstract memory).
B. Warning-filter matching too broad ('warn' always observable).
C. Trust boundary: attribute inspection before eligibility, fake
   NumPy scalar/ndarray spoofing, structured dtype.hasobject,
   metaclass __eq__/__hash__ hooks.
D. Zero-dim ndarray len() crash (rank-aware decline).
E. Adaptive compilation admission + validated descriptor reuse.
"""
import time
import warnings

import pytest

import copperhead as cp
from copperhead.numba_backend import numba_available

needs_numba = pytest.mark.skipif(not numba_available(),
                                 reason="numba not installed")
ENGINES = ["numba", "auto"]


def write_then_square(a):
    a[0] = 1e308
    return a[0] * a[0]


def write_alias_square(a):
    b = a
    b[0] = 1e308
    return a[0] * a[0]


def write_loop_square(a):
    for i in range(len(a)):
        a[i] = a[i] * 1e200
    return a[0] * a[0]


def square_first(a):
    return a[0] * a[0]


def const42(x):
    return 42


def length(xs):
    return len(xs)


def read0(a):
    return a[()]


def tiny(x):
    return x + 1


def series(n):
    total = 0
    for i in range(n):
        total += i
    return total


# -- A: abstract memory ---------------------------------------------------

@needs_numba
@pytest.mark.parametrize("engine", ENGINES)
@pytest.mark.parametrize("fn", [write_then_square, write_alias_square])
def test_float_interval_after_array_write(engine, fn):
    np = pytest.importorskip("numpy")
    # auto: large-enough descriptor via repeated calls past admission
    f = cp.jit(fn, engine=engine, warn=False)
    a = np.array([2.0])
    with np.errstate(over="warn"):
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            for _ in range(10):
                assert f(a) == float("inf")
    assert any("overflow" in str(x.message) for x in w)
    assert a[0] == 1e308


@needs_numba
def test_float_interval_loop_write_and_partial_mutation():
    np = pytest.importorskip("numpy")
    f = cp.jit(write_loop_square, engine="numba", warn=False)
    a = np.array([1e200])
    with np.errstate(over="warn"):
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            assert f(a) == float("inf")
    assert w
    # Partial mutation before a warning-as-error stays visible,
    # exactly as CPython: the write happened, then the raise.
    g = cp.jit(write_then_square, engine="numba", warn=False)
    b = np.array([0.0])
    with np.errstate(over="warn"):
        with warnings.catch_warnings():
            warnings.simplefilter("error", RuntimeWarning)
            with pytest.raises(RuntimeWarning):
                g(b)
    assert b[0] == 1e308


@needs_numba
def test_safe_write_still_native():
    np = pytest.importorskip("numpy")

    def write_small(a):
        a[0] = 3.0
        return a[0] * a[0]

    f = cp.jit(write_small, engine="numba", warn=False)
    a = np.array([0.0])
    assert f(a) == 9.0 and a[0] == 3.0
    assert f.numba_calls == 1


# -- B: warning filters -----------------------------------------------------

@needs_numba
def test_unrelated_warning_filter_does_not_hide_overflow():
    np = pytest.importorskip("numpy")
    f = cp.jit(square_first, engine="numba", warn=False)
    assert f(np.array([2.0])) == 4.0
    with np.errstate(over="warn"):
        with warnings.catch_warnings(record=True) as w:
            warnings.filterwarnings("always")
            warnings.filterwarnings(
                "ignore", message="unrelated.*",
                category=RuntimeWarning)
            assert f(np.array([1e308])) == float("inf")
    assert any("overflow" in str(x.message) for x in w)


# -- C: trust boundary ------------------------------------------------------

def _evil_classes(calls):
    class FakeArr:
        __module__ = "numpy"

        @property
        def dtype(self):
            calls.append("dtype")
            raise RuntimeError("boom")

        @property
        def shape(self):
            calls.append("shape")
            raise RuntimeError("boom")

    FakeArr.__name__ = "ndarray"

    class FakeScalar:
        __module__ = "numpy"

        @property
        def dtype(self):
            calls.append("scalar-dtype")
            raise RuntimeError("boom")

        def item(self):
            calls.append("item")
            raise RuntimeError("boom")

    FakeScalar.__name__ = "float64"

    class Meta(type):
        def __eq__(cls, other):
            calls.append("meta-eq")
            return True

        def __hash__(cls):
            calls.append("meta-hash")
            return 1

    class Evil(metaclass=Meta):
        def __deepcopy__(self, memo):
            calls.append("deepcopy")
            return Evil()

    return FakeArr, FakeScalar, Evil


@pytest.mark.parametrize("engine", ["rust", "numba", "auto"])
def test_fake_numpy_and_metaclass_hooks_never_run(engine):
    calls = []
    FakeArr, FakeScalar, Evil = _evil_classes(calls)
    for obj in (FakeArr(), FakeScalar(), Evil()):
        f = cp.jit(const42, engine=engine, warn=False)
        for _ in range(10):     # past adaptive admission for auto
            assert f(obj) == 42
    assert calls == []
    g = cp.jit(length, engine=engine, warn=False)
    for _ in range(10):
        assert g([1, Evil()]) == 2
        assert g({"k": Evil()}) == 1
    assert calls == []


def test_structured_hasobject_rejected():
    np = pytest.importorskip("numpy")
    calls = []
    _f, _s, Evil = _evil_classes(calls)
    dt = np.dtype([("x", object), ("y", "f8")])
    assert dt.hasobject and dt.kind != "O"
    a = np.empty(2, dtype=dt)
    a[0] = (Evil(), 1.0)
    a[1] = (Evil(), 2.0)
    from copperhead.autotuner import args_eligible
    assert not args_eligible((a,))
    obj_scalar = np.object_(Evil())
    calls.clear()   # np.object_() construction itself may hash
    assert not args_eligible((obj_scalar,))
    for engine in ("rust", "numba", "auto"):
        f = cp.jit(const42, engine=engine, warn=False)
        for _ in range(10):
            assert f(a) == 42
    assert calls == []


def test_trusted_classifier_identity():
    np = pytest.importorskip("numpy")
    from copperhead.trust import classify, is_ndarray, is_numpy_scalar
    assert is_ndarray(np.array([1.0]))
    assert is_numpy_scalar(np.float64(1.0))
    assert classify(np.array(1.0))[3] == 0          # rank in descriptor
    dt = np.dtype([("x", object)])
    assert classify(np.empty(1, dtype=dt))[7] is True


# -- D: zero-dim --------------------------------------------------------------

@pytest.mark.parametrize("engine", ["rust", "numba", "auto"])
def test_zero_dim_no_crash(engine):
    np = pytest.importorskip("numpy")
    f = cp.jit(read0, engine=engine, warn=False)
    for _ in range(10):
        assert f(np.array(3.0)) == 3.0
    g = cp.jit(length, engine=engine, warn=False)
    for _ in range(10):
        with pytest.raises(TypeError):
            g(np.array(3.0))


# -- E: adaptive admission + descriptors --------------------------------------

def test_adaptive_admission_small_auto():
    f = cp.jit(tiny, engine="auto", warn=False)
    t0 = time.perf_counter()
    assert f(1) == 2
    # One tiny call must not compile two engines / tournament.
    assert time.perf_counter() - t0 < 0.5
    assert f.python_calls == 1 and f.native_calls == 0
    assert not f._engine_choice
    # Complexity-aware admission (1.3.9): n + 1 is trivial work;
    # it never compiles, however often it repeats.
    for i in range(12):
        assert f(i) == i + 1
    assert not f._engine_choice


@needs_numba
def test_adaptive_admission_large_immediate():
    f = cp.jit(series, engine="auto", warn=False)
    assert f(100000) == 4999950000
    assert f._engine_choice     # admitted on first (large) call


def test_validated_descriptor_reuse():
    f = cp.jit(length, engine="rust", warn=False)
    assert f([1, 2, 3]) == 3
    assert f._descriptor_cache
    # Same descriptor shape, different element types: revalidates,
    # never reuses the wrong classification.
    assert f([1.0, 2.0]) == 2
    assert f([1, True]) == 2
    g = cp.jit(const42, engine="rust", warn=False)
    assert g((2 ** 70,)) == 42
    assert g((1,)) == 42
