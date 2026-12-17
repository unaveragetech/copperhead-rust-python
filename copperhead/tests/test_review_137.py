"""1.3.7 independent-review regressions.

A. Mixed-dtype min/max selection return type (selection, not
   promotion; tie returns the first operand).
B. Multidimensional self-overlapping arrays (as_strided strides
   (8, 8), shape 2x2) silently wrong under native mutation.
C. Float warnings: errstate 'warn' overflow/underflow/invalid
   RuntimeWarning (and warning-as-error) swallowed by Numba.
D. Auto tournament deep-copied unsupported objects, executing
   their __deepcopy__.
E. Tournament measured partial dispatch, best-of; now full
   production dispatch, interleaved median, margin/startup policy.
"""
import warnings

import pytest

import copperhead as cp
from copperhead.numba_backend import numba_available

needs_numba = pytest.mark.skipif(not numba_available(),
                                 reason="numba not installed")
ENGINES = ["numba", "auto"]


def sel_min(a, b):
    return min(a[0], b[0])


def sel_max(a, b):
    return max(a, b)


def strided_mutate(a):
    a[0, 1] += 10
    return a[1, 0]


def strided_read(a):
    return a[0, 1] + a[1, 0]


def square_first(a):
    return a[0] * a[0]


def divide_first(a):
    return a[0] / a[1]


def dot(a, b):
    s = 0.0
    for i in range(len(a)):
        s += a[i] * b[i]
    return s


def const42(x):
    return 42


def length(xs):
    return len(xs)


def series(n):
    total = 0
    for i in range(n):
        total += i
    return total


# -- A: mixed-dtype selection -------------------------------------------

@needs_numba
@pytest.mark.parametrize("engine", ENGINES)
def test_mixed_dtype_min_selection_type(engine):
    np = pytest.importorskip("numpy")
    f = cp.jit(sel_min, engine=engine, warn=False)
    # Establish with the promoted-type winner first: the old guard
    # verified this call, then returned int64 for every later call.
    cases = [(5, 3), (3, 5), (5, 5)]
    for x, y in cases:
        a = np.array([x], dtype=np.int8)
        b = np.array([y], dtype=np.int64)
        expected = min(a[0], b[0])
        got = f(a, b)
        assert got == expected
        assert type(got) is type(expected), (x, y, type(got))


@needs_numba
@pytest.mark.parametrize("engine", ENGINES)
def test_mixed_dtype_max_scalar_tie_first(engine):
    np = pytest.importorskip("numpy")
    f = cp.jit(sel_max, engine=engine, warn=False)
    for x, y in [(np.int8(3), np.int64(5)), (np.int8(5), np.int64(3)),
                 (np.int8(5), np.int64(5))]:
        expected = max(x, y)
        got = f(x, y)
        assert type(got) is type(expected)


# -- B: self-overlapping layout ------------------------------------------

@needs_numba
@pytest.mark.parametrize("engine", ENGINES)
def test_multidim_self_overlapping_mutation(engine):
    np = pytest.importorskip("numpy")
    f = cp.jit(strided_mutate, engine=engine, warn=False)
    base = np.array([1, 2, 3], dtype=np.int64)
    a = np.lib.stride_tricks.as_strided(base, shape=(2, 2),
                                        strides=(8, 8))
    assert f(a) == 12
    assert base.tolist() == [1, 12, 3]


@needs_numba
@pytest.mark.parametrize("engine", ENGINES)
def test_disjoint_strided_mutation_still_correct(engine):
    np = pytest.importorskip("numpy")
    f = cp.jit(strided_mutate, engine=engine, warn=False)
    a = np.arange(12, dtype=np.int64).reshape(3, 4)[:, ::2]
    expected = a.copy()
    expected[0, 1] += 10
    assert f(a) == expected[1, 0]
    assert a.tolist() == expected.tolist()


def test_layout_proof():
    np = pytest.importorskip("numpy")
    from copperhead.numba_backend import _layout_provably_disjoint
    base = np.array([1, 2, 3], dtype=np.int64)
    overlap = np.lib.stride_tricks.as_strided(base, shape=(2, 2),
                                              strides=(8, 8))
    assert not _layout_provably_disjoint(overlap)
    assert _layout_provably_disjoint(np.zeros((3, 4)))
    assert _layout_provably_disjoint(np.zeros((3, 4)).T)
    assert _layout_provably_disjoint(np.arange(20)[::2])
    assert not _layout_provably_disjoint(
        np.lib.stride_tricks.as_strided(base, shape=(3,),
                                        strides=(0,)))


# -- C: float warnings -----------------------------------------------------

@needs_numba
@pytest.mark.parametrize("engine", ENGINES)
def test_float_overflow_warning_preserved(engine):
    np = pytest.importorskip("numpy")
    f = cp.jit(square_first, engine=engine, warn=False)
    assert f(np.array([2.0])) == 4.0     # safe call first
    with np.errstate(over="warn"):
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            assert f(np.array([1e308])) == float("inf")
    assert any(issubclass(x.category, RuntimeWarning)
               and "overflow" in str(x.message) for x in w)
    # Safe again afterwards, no spurious warning.
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        assert f(np.array([3.0])) == 9.0
    assert not w


@needs_numba
@pytest.mark.parametrize("engine", ENGINES)
def test_float_warning_as_error(engine):
    np = pytest.importorskip("numpy")
    f = cp.jit(square_first, engine=engine, warn=False)
    f(np.array([2.0]))
    with np.errstate(over="warn"):
        with warnings.catch_warnings():
            warnings.simplefilter("error", RuntimeWarning)
            with pytest.raises(RuntimeWarning):
                f(np.array([1e308]))


@needs_numba
@pytest.mark.parametrize("engine", ENGINES)
def test_float_divide_invalid_underflow_warnings(engine):
    np = pytest.importorskip("numpy")
    g = cp.jit(divide_first, engine=engine, warn=False)
    with np.errstate(divide="warn"):
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            assert g(np.array([1.0, 0.0])) == float("inf")
    assert any("divide by zero" in str(x.message) for x in w)
    h = cp.jit(square_first, engine=engine, warn=False)
    with np.errstate(under="warn"):
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            assert h(np.array([1e-200])) == 0.0
    assert any("underflow" in str(x.message) for x in w)


@needs_numba
def test_safe_float_kernel_still_native():
    np = pytest.importorskip("numpy")
    f = cp.jit(dot, engine="numba", warn=False)
    assert f(np.array([1.0, 2.0]), np.array([3.0, 4.0])) == 11.0
    assert f.numba_calls == 1


# -- D: no deepcopy of unsupported objects --------------------------------

def test_auto_unsupported_object_no_deepcopy():
    calls = []

    class Evil:
        def __deepcopy__(self, memo):
            calls.append("deepcopy")
            return Evil()

        def __copy__(self):
            calls.append("copy")
            return Evil()

    f = cp.jit(const42, engine="auto", warn=False)
    assert f(Evil()) == 42
    assert calls == []
    g = cp.jit(length, engine="auto", warn=False)
    assert g([Evil(), Evil()]) == 2
    assert calls == []
    h = cp.jit(length, engine="auto", warn=False)
    assert h({"k": Evil()}) == 1
    assert calls == []


def test_args_eligibility():
    from copperhead.autotuner import args_eligible
    assert args_eligible((1, 2.0, "x", [1, 2], {"a": 1.0}, (1, "y")))
    assert not args_eligible((object(),))
    assert not args_eligible(([object()],))
    assert not args_eligible(({"k": object()},))
    deep = cur = []
    for _ in range(20):
        nxt = []
        cur.append(nxt)
        cur = nxt
    assert not args_eligible((deep,))


# -- E: tournament policy ---------------------------------------------------

def test_tournament_interleaved_median():
    from copperhead.autotuner import tournament
    order = []

    def make(name):
        def cand(a):
            order.append(name)
            return a[0]
        return cand

    winner, table = tournament(
        {"rust": make("rust"), "python": make("python")},
        (1,), reps=4)
    assert winner in table and table[winner] is not None
    # First run is the reference capture (post-execution state
    # verification, 1.3.10); timing reps then interleave rather
    # than running in blocks.
    assert order[0] == "python"
    assert order[1:5] in (["rust", "python", "rust", "python"],
                          ["python", "rust", "python", "rust"],
                          ["rust", "python", "python", "rust"],
                          ["python", "rust", "rust", "python"])


@needs_numba
def test_auto_large_workload_picks_native():
    f = cp.jit(series, engine="auto", warn=False)
    assert f(100000) == 4999950000
    notes = " ".join(f._engine_notes.values())
    assert "median of 7 interleaved" in notes
