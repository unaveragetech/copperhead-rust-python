"""1.3.9 independent-review regressions (1.3.8 verification).

A. CRITICAL transitive aliases: ``c = a; d = c; d[0] = b`` lost
   the mutation (direct-only alias map -> parameter looked
   read-only -> copy-back skipped).
B. Narrowing float cast assignment: float64 -> float32 store
   overflow warning suppressed by silent native conversion.
C. Class ``__name__`` metaclass ``__getattribute__`` hooks in
   the trust classifier.
D. ctypes list-layout offset portability.
E. Complexity-aware admission: trivial ``n + 1`` must not
   compile; int magnitude counts only as a loop bound.
"""
import time
import warnings

import pytest

import copperhead as cp
from copperhead.numba_backend import numba_available

needs_numba = pytest.mark.skipif(not numba_available(),
                                 reason="numba not installed")
ENGINES = ["numba", "auto"]


def transitive_store(a, b):
    c = a
    d = c
    d[0] = b
    return a[0]


def transitive_store_only(a):
    c = a
    d = c
    d[0] = 9.0
    return 1.0


def transitive_list(a):
    c = a
    d = c
    e = d
    e[0] = 9
    return 1


def transitive_return(a):
    c = a
    d = c
    d[0] = 5.0
    return d


def sometimes_alias(a, flag):
    if flag:
        c = a
    else:
        c = [0.0]
    d = c
    d[0] = 7.0
    return a[0]


def store_value(a, x):
    a[0] = x
    return a[0]


def store_two(a, x):
    a[0] = x
    a[1] = 5.0
    return a[1]


def const42(x):
    return 42


def length(xs):
    return len(xs)


def tiny(n):
    return n + 1


def series(n):
    total = 0
    for i in range(n):
        total += i
    return total


# -- A: transitive aliases --------------------------------------------------

@needs_numba
@pytest.mark.parametrize("engine", ENGINES)
def test_transitive_alias_mutation_copyback(engine):
    np = pytest.importorskip("numpy")
    f = cp.jit(transitive_store, engine=engine, warn=False)
    for _ in range(12):
        a = np.array([1.0])
        assert f(a, 7.0) == 7.0
        assert a[0] == 7.0          # was [1.] -- mutation lost
    g = cp.jit(transitive_store_only, engine=engine, warn=False)
    for _ in range(12):
        a = np.array([1.0])
        assert g(a) == 1.0
        assert a[0] == 9.0


@needs_numba
def test_transitive_alias_list_and_identity():
    f = cp.jit(transitive_list, engine="numba", warn=False)
    a = [1]
    assert f(a) == 1 and a == [9]
    assert f.numba_calls == 1
    np = pytest.importorskip("numpy")
    g = cp.jit(transitive_return, engine="numba", warn=False)
    a = np.array([1.0])
    out = g(a)
    assert out is a and a[0] == 5.0


@needs_numba
def test_sometimes_alias_mutation():
    np = pytest.importorskip("numpy")
    f = cp.jit(sometimes_alias, engine="numba", warn=False)
    a = np.array([1.0])
    assert f(a, True) == 7.0 and a[0] == 7.0
    a = np.array([1.0])
    assert f(a, False) == 1.0 and a[0] == 1.0


def test_alias_analysis_transitive_order_independent():
    import ast
    from copperhead.trust import alias_analysis, alias_sets
    tree = ast.parse(
        "def f(a, b):\n    d = c\n    c = a\n    e = d\n").body[0]
    aliases, ever = alias_analysis(tree, ["a", "b"])
    assert aliases == {"c": 0, "d": 0, "e": 0}
    assert ever["e"] == {0}
    tree = ast.parse(
        "def f(a, b):\n    c = a\n    c = b\n    d = c\n").body[0]
    aliases, ever = alias_analysis(tree, ["a", "b"])
    assert aliases == {} and ever["d"] == {0, 1}
    sets = alias_sets(tree, ["a", "b"])
    assert "d" in sets["a"] and "d" in sets["b"]


def test_readonly_params_transitive():
    import ast
    from copperhead.jit import _readonly_params
    tree = ast.parse(
        "def f(a, b):\n    c = a\n    d = c\n    d[0] = b\n"
        "    return b\n").body[0]
    assert _readonly_params(tree, ["a", "b"]) == (1,)


# -- B: narrowing conversion effects -----------------------------------------

@needs_numba
@pytest.mark.parametrize("dtype", ["float32", "float16"])
def test_narrowing_store_overflow_warning(dtype):
    np = pytest.importorskip("numpy")
    f = cp.jit(store_value, engine="numba", warn=False)
    a = np.array([0], dtype=dtype)
    assert f(a, 1.0) == 1.0
    if dtype == "float32":
        assert f.numba_calls == 1   # safe store still native
    with np.errstate(over="warn"):
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            assert f(a, 1e300) == float("inf")
    assert any("overflow" in str(x.message) for x in w)
    assert a[0] == float("inf")


@needs_numba
def test_narrowing_store_partial_mutation():
    np = pytest.importorskip("numpy")
    f = cp.jit(store_two, engine="numba", warn=False)
    a = np.array([0, 0], dtype=np.float32)
    assert f(a, 1.0) == 5.0
    with np.errstate(over="warn"):
        with warnings.catch_warnings():
            warnings.simplefilter("error", RuntimeWarning)
            with pytest.raises(RuntimeWarning):
                f(a, 1e300)
    # Exactly as CPython: the cast raised before either store.
    assert list(a) == [1.0, 5.0]


@needs_numba
def test_narrowing_store_through_transitive_alias():
    np = pytest.importorskip("numpy")

    def via_alias(a, x):
        c = a
        d = c
        d[0] = x
        return a[0]

    f = cp.jit(via_alias, engine="numba", warn=False)
    a = np.array([0], dtype=np.float32)
    assert f(a, 1.0) == 1.0
    with np.errstate(over="warn"):
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            f(a, 1e300)
    assert any("overflow" in str(x.message) for x in w)
    assert a[0] == float("inf")


# -- C: metaclass __getattribute__ hooks -------------------------------------

def _evil(calls):
    class Meta(type):
        def __getattribute__(cls, name):
            if name in ("__name__", "__module__", "__qualname__",
                        "__repr__"):
                calls.append(name)
            return super().__getattribute__(name)

        def __eq__(cls, other):
            calls.append("eq")
            return True

        def __hash__(cls):
            calls.append("hash")
            return 1

    class Evil(metaclass=Meta):
        pass

    return Evil


@pytest.mark.parametrize("engine", ["rust", "numba", "auto"])
def test_metaclass_name_hooks_never_run(engine):
    calls = []
    Evil = _evil(calls)
    f = cp.jit(const42, engine=engine, warn=False)
    for _ in range(12):
        assert f(Evil()) == 42
    g = cp.jit(length, engine=engine, warn=False)
    for _ in range(12):
        assert g([Evil(), 1]) == 2
        assert g({"k": Evil()}) == 1
        assert g({Evil(): 1}) == 1
    assert calls == []


def test_classifier_identity_tags_no_name_access():
    calls = []
    Evil = _evil(calls)
    from copperhead.trust import classify, type_tag
    assert classify(Evil()) == ("unsupported",)
    assert classify([Evil()])[1] == "unsupported"
    assert classify([1])[1] == "int"
    assert type_tag(Evil) == "unsupported"
    assert type_tag(int) == "int"
    assert calls == []


# -- D: ctypes layout gate -----------------------------------------------------

def test_pointer_scan_layout_gate():
    import sys
    from copperhead import trust
    # Validated interpreters only; anything else must take the
    # safe id() scan (element_type_ids still correct either way).
    assert trust.element_type_ids([1, 2.0, "x"]) == \
        {id(int), id(float), id(str)}
    assert trust.homogeneous_exact([1, 2, 3], int)
    assert not trust.homogeneous_exact([1, 2.0], int)
    if sys.implementation.name != "cpython" or \
            not (3, 9) <= sys.version_info[:2] <= (3, 13):
        assert trust._type_pointer_array([1]) is None


# -- E: complexity-aware admission --------------------------------------------

def test_trivial_never_compiles():
    f = cp.jit(tiny, engine="auto", warn=False)
    t0 = time.perf_counter()
    assert f(10 ** 18) == 10 ** 18 + 1
    assert time.perf_counter() - t0 < 0.5
    for i in range(50):
        assert f(i) == i + 1
    assert not f._engine_choice
    assert f.native_calls == 0
    assert "trivial" in " ".join(f._engine_notes.values())


@needs_numba
def test_loop_bound_magnitude_admits():
    f = cp.jit(series, engine="auto", warn=False)
    assert f(100000) == 4999950000
    assert f._engine_choice
    # Small loop-bound magnitude: same function, trivial work.
    g = cp.jit(series, engine="auto", warn=False)
    for _ in range(20):
        assert g(10) == 45
    assert not g._engine_choice
