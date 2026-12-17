"""1.3.11 review regressions: JIT estimator / demotion / keys.

A. Rust fallback demotion connected: auto choice ``rust`` whose
   production spec is missing, guard-falls-back, errors, or hits
   a container mismatch records a Rust decline and evicts the
   cached choice instead of caching ``rust`` forever; an
   ``_auto_choice`` exception fails closed to CPython (never
   defaults to Rust) and records the decline.
B. Physical container specialization keys: ``list[int]`` and an
   int64 ndarray share the Copperhead type ``list[int]`` but must
   not share a cached auto choice; the key carries the exact
   container kind, ndarray dtype/shape/layout/writeable,
   ``array.array`` typecode and exact scalar kind, plus the
   size bucket.
C. Estimator abstract interpretation: reassigned/computed bounds
   (``m = n * 2``, ``m = len(a)``, ``n //= 2``, ``m = n +
   len(a)``), ``len`` (shape[0]) vs ``size`` for ndarrays in
   iteration and bulk calls, and measured runtime admission for
   unknown bounds (never trivial-rejected forever).
D. Tournament overhead: the Rust candidate takes no container
   snapshot per rep (the copy was discarded; reps run on fresh
   deep copies and copy-back is still applied for post-state
   verification).
"""
import array
import inspect

import pytest

import copperhead as cp
from copperhead.jit import JitFunction, _FALLBACK


def heavy(n):
    s = 0
    for i in range(100000):
        s += i
    return s + n


def heavy_pair(a, b):
    s = 0
    for i in range(100000):
        s += i
    return s + a[0] + b[0]


def heavy_gen(n):
    for i in range(100000):
        yield i + n


def series(n):
    s = 0
    for i in range(n):
        s += i
    return s


def tiny(n):
    return n + 1


class _FakeSpec:
    """Production spec stand-in: no compile, scripted outcome."""

    def __init__(self, outcome, container_params=()):
        self._outcome = outcome
        self.container_params = list(container_params)
        self.readonly_containers = ()

    def call(self, args):
        if isinstance(self._outcome, Exception):
            raise self._outcome
        return self._outcome


def _preset_rust(f, args):
    """Cache an auto ``rust`` choice for these args, as a won
    tournament would, and return its key."""
    at = f._types_of(args)
    key = f._auto_key(args, at)
    f._engine_choice[key] = "rust"
    f._auto_fast[f._auto_fast_key(args)] = "rust"
    return key


# -- A: production decline + eviction ----------------------------------

def test_rust_missing_spec_declines_and_evicts():
    f = cp.jit(heavy, engine="auto", warn=False)
    key = _preset_rust(f, (1,))
    f._get_spec = lambda at, sample=None: None
    assert f(1) == 4999950001
    assert sum(v for (name, _s), v in f._backend_declines.items() if name == "rust") == 1
    assert key not in f._engine_choice
    assert "rust" not in f._auto_fast.values()
    assert "declined in production" in f._engine_notes[key]


def test_rust_missing_spec_demotes_after_three():
    f = cp.jit(heavy, engine="auto", warn=False)
    f._get_spec = lambda at, sample=None: None
    for _ in range(3):
        # Each re-selection that again lands on Rust and again
        # cannot run in production counts toward demotion.
        _preset_rust(f, (1,))
        assert f(1) == 4999950001
    assert any(name == "rust" for name, _scope in f._demoted_backends)
    assert "rust" not in f._engine_choice.values()


@pytest.mark.parametrize("outcome", [
    _FALLBACK,                       # guard fallback
    (0, {}, 1),                      # native error code
    OverflowError("boom"),           # spec.call raises
])
def test_rust_fallback_and_error_decline_and_evict(outcome):
    f = cp.jit(heavy, engine="auto", warn=False)
    key = _preset_rust(f, (1,))
    spec = _FakeSpec(outcome)
    f._get_spec = lambda at, sample=None: spec
    assert f(1) == 4999950001        # genuine Python result
    assert sum(v for (name, _s), v in f._backend_declines.items() if name == "rust") == 1
    assert key not in f._engine_choice


def test_rust_container_mismatch_declines_and_evicts():
    f = cp.jit(heavy_pair, engine="auto", warn=False)
    xs = [1]
    key = _preset_rust(f, (xs, xs))
    spec = _FakeSpec((0, {}, 0), container_params=(0, 1))
    f._get_spec = lambda at, sample=None: spec
    # Same container twice: copy-back cannot honour aliasing.
    assert f(xs, xs) == 4999950002
    assert sum(v for (name, _s), v in f._backend_declines.items() if name == "rust") == 1
    assert key not in f._engine_choice
    assert "container mismatch" in f._engine_notes[key]


def test_rust_ndarray_container_mismatch_declines():
    np = pytest.importorskip("numpy")
    f = cp.jit(heavy_pair, engine="auto", warn=False)
    a = np.array([1], dtype=np.int64)
    b = np.array([2], dtype=np.int64)
    key = _preset_rust(f, (a, b))
    spec = _FakeSpec((0, {}, 0), container_params=(0, 1))
    f._get_spec = lambda at, sample=None: spec
    assert f(a, b) == 4999950003
    assert sum(v for (name, _s), v in f._backend_declines.items() if name == "rust") == 1
    assert key not in f._engine_choice


def test_rust_production_success_keeps_choice():
    f = cp.jit(heavy, engine="auto", warn=False)
    key = _preset_rust(f, (1,))
    f._get_spec = lambda at, sample=None: _FakeSpec((42, {}, 0))
    assert f(1) == 42
    assert not any(name == "rust" for name, _s in f._backend_declines)
    assert f._engine_choice[key] == "rust"


def test_numba_decline_then_rust_missing_evicts_both():
    f = cp.jit(heavy, engine="auto", warn=False)
    at = f._types_of((1,))
    key = f._auto_key((1,), at)
    f._engine_choice[key] = "numba"
    f._numba_call = lambda args: (False, "numba declined")
    f._get_spec = lambda at_, sample=None: None
    assert f(1) == 4999950001
    assert sum(v for (name, _s), v in f._backend_declines.items() if name == "numba") == 1
    assert sum(v for (name, _s), v in f._backend_declines.items() if name == "rust") == 1
    # The tentative Rust choice must not be cached forever.
    assert key not in f._engine_choice


def test_auto_choice_exception_fails_closed_python():
    f = cp.jit(series, engine="auto", warn=False)

    def boom():
        raise RuntimeError("selection exploded")

    f._get_numba_engine = boom
    assert f._auto_choice((100000,)) == "python"
    assert sum(v for (name, _s), v in f._backend_declines.items() if name == "rust") == 1
    assert set(f._engine_choice.values()) == {"python"}
    assert "fail closed" in " ".join(f._engine_notes.values())


def test_generator_missing_spec_declines():
    f = cp.jit(heavy_gen, engine="auto", warn=False)
    key = _preset_rust(f, (0,))
    f._get_spec = lambda at, sample=None: None
    it = f(0)
    assert sum(v for (name, _s), v in f._backend_declines.items() if name == "rust") == 1
    assert key not in f._engine_choice
    assert next(it) == 0


@pytest.mark.parametrize("outcome,first", [
    (_FALLBACK, 0),
    (([0], None, {}, 1), 0),         # partial yield, then error
])
def test_generator_fallback_and_error_decline(outcome, first):
    f = cp.jit(heavy_gen, engine="auto", warn=False)
    key = _preset_rust(f, (0,))
    f._get_spec = lambda at, sample=None: _FakeSpec(outcome)
    it = f(0)
    assert next(it) == first
    assert sum(v for (name, _s), v in f._backend_declines.items() if name == "rust") == 1
    assert key not in f._engine_choice


def test_rust_engine_mode_does_not_record_auto_declines():
    # Demotion is an auto-engine concept; plain engine="rust"
    # fallback behaviour is unchanged.
    f = cp.jit(heavy, engine="rust", warn=False)
    f._get_spec = lambda at, sample=None: None
    assert f(1) == 4999950001
    assert not f._backend_declines


# -- B: physical specialization keys -----------------------------------

def test_list_and_ndarray_do_not_share_auto_key():
    np = pytest.importorskip("numpy")
    f = cp.jit(series, engine="auto", warn=False)
    lst = [1] * 1000
    arr = np.arange(1000, dtype=np.int64)
    # Same Copperhead type, same size bucket...
    assert f._types_of((lst,)) == f._types_of((arr,)) == \
        ("list[int]",)
    assert f._size_bucket((lst,)) == f._size_bucket((arr,))
    # ...but different physical descriptors, hence different keys.
    assert f._auto_key((lst,), ("list[int]",)) != \
        f._auto_key((arr,), ("list[int]",))
    assert f._auto_fast_key((lst,)) != f._auto_fast_key((arr,))


def test_ndarray_physical_key_dimensions():
    np = pytest.importorskip("numpy")
    f = cp.jit(series, engine="auto", warn=False)
    at = ("list[int]",)
    base = np.arange(1000, dtype=np.int64)
    readonly = base.copy()
    readonly.setflags(write=False)
    assert f._auto_key((base,), at) != f._auto_key((readonly,), at)
    # Shape: same size, different shape.
    flat = np.zeros(1000, dtype=np.int64)
    grid = np.zeros((10, 100), dtype=np.int64)
    assert f._auto_key((flat,), at) != f._auto_key((grid,), at)
    # Layout: C vs F order, same shape/dtype.
    c_order = np.zeros((10, 100), dtype=np.int64, order="C")
    f_order = np.zeros((10, 100), dtype=np.int64, order="F")
    assert f._auto_key((c_order,), at) != \
        f._auto_key((f_order,), at)
    # Dtype.
    f64 = np.zeros(1000, dtype=np.float64)
    assert f._auto_key((base,), at) != f._auto_key((f64,), at)


def test_array_typecode_and_scalar_exact_type_in_key():
    f = cp.jit(series, engine="auto", warn=False)
    at = ("list[int]",)
    assert f._auto_key((array.array("q", [1] * 10),), at) != \
        f._auto_key((array.array("i", [1] * 10),), at)
    assert f._auto_key((array.array("q", [1] * 10),), at) != \
        f._auto_key(([1] * 10,), at)
    # Exact scalar kind: bool is not int, float is not int.
    assert f._auto_key((1,), ("int",)) != \
        f._auto_key((True,), ("int",))
    assert f._auto_key((1,), ("int",)) != \
        f._auto_key((1.0,), ("int",))


# -- C: estimator abstract interpretation ------------------------------

def m_double(n):
    m = n * 2
    s = 0
    for i in range(m):
        s += i
    return s


def m_len(a):
    m = len(a)
    s = 0
    for i in range(m):
        s += a[i]
    return s


def m_mix(n, a):
    m = n + len(a)
    s = 0
    for i in range(m):
        s += i
    return s


def n_halve(n):
    n //= 2
    s = 0
    for i in range(n):
        s += i
    return s


def chain_bound(n):
    m = n
    m = m * 3
    m = m + 10
    s = 0
    for i in range(m):
        s += i
    return s


def branch_bound(n, flag):
    if flag:
        m = n * 2
    else:
        m = n
    s = 0
    for i in range(m):
        s += i
    return s


def direct_expr_bound(n, a):
    s = 0
    for i in range(n // 2 + len(a)):
        s += i
    return s


def test_estimator_computed_bounds():
    f = cp.jit(m_double, engine="auto", warn=False)
    assert f._work_estimate((100000,)) > 8192
    assert f._work_estimate((10,)) < 256
    # Computed bound still classes the size bucket by n.
    assert f._size_bucket((100000,)) > f._size_bucket((10,))

    g = cp.jit(m_len, engine="auto", warn=False)
    assert g._work_estimate(([1] * 100000,)) > 8192
    assert g._work_estimate(([1] * 10,)) < 256

    h = cp.jit(m_mix, engine="auto", warn=False)
    assert h._work_estimate((50000, [1] * 50000)) > 8192
    assert h._work_estimate((5, [1] * 5)) < 256

    k = cp.jit(n_halve, engine="auto", warn=False)
    assert k._work_estimate((100000,)) > 8192   # 50000 trips
    assert k._work_estimate((100,)) < 256       # 50 trips

    c = cp.jit(chain_bound, engine="auto", warn=False)
    assert c._work_estimate((100000,)) > 8192
    assert c._work_estimate((10,)) < 256

    b = cp.jit(branch_bound, engine="auto", warn=False)
    assert b._work_estimate((100000, True)) > 8192
    assert b._work_estimate((100000, False)) > 8192
    assert b._work_estimate((10, True)) < 256

    d = cp.jit(direct_expr_bound, engine="auto", warn=False)
    assert d._work_estimate((100000, [1] * 10)) > 8192
    assert d._work_estimate((10, [1] * 5)) < 256


def alias_iter(a):
    xs = a
    s = 0
    for x in xs:
        s += x
    return s


def bulk_sum(a):
    return sum(a)


def bulk_min(a):
    return min(a)


def size_bound(a):
    m = a.size
    s = 0
    for i in range(m):
        s += i
    return s


def shape_bound(a):
    m = a.shape[1]
    s = 0
    for i in range(m):
        s += i
    return s


def local_bulk(a):
    xs = list(a)
    return sum(xs)


def test_estimator_len_vs_size_ndarray():
    np = pytest.importorskip("numpy")
    grid = np.zeros((10, 100000), dtype=np.int64)
    flat = np.zeros(100000, dtype=np.int64)

    # len(a) / iteration over an ndarray is shape[0], not size.
    f = cp.jit(m_len, engine="auto", warn=False)
    assert f._work_estimate((grid,)) < 256
    assert f._work_estimate((flat,)) > 8192
    g = cp.jit(alias_iter, engine="auto", warn=False)
    assert g._work_estimate((grid,)) < 256
    assert g._work_estimate(([1] * 100000,)) > 8192

    # Bulk sum touches every element (size); min iterates axis 0.
    s = cp.jit(bulk_sum, engine="auto", warn=False)
    assert s._work_estimate((grid,)) > 8192
    m = cp.jit(bulk_min, engine="auto", warn=False)
    assert m._work_estimate((grid,)) < 256
    assert m._work_estimate((flat,)) > 8192

    # .size and .shape[d] are their own specs.
    z = cp.jit(size_bound, engine="auto", warn=False)
    assert z._work_estimate((grid,)) > 8192
    sh = cp.jit(shape_bound, engine="auto", warn=False)
    assert sh._work_estimate((grid,)) > 8192

    # Bulk over a local container alias.
    lb = cp.jit(local_bulk, engine="auto", warn=False)
    assert lb._work_estimate(([1] * 100000,)) > 8192
    assert lb._work_estimate(([1] * 10,)) < 256


def while_loop(n):
    s = 0
    i = 0
    while i < n:
        s += i
        i += 1
    return s


def unknown_bound(a):
    m = a[0]
    s = 0
    for i in range(m):
        s += i
    return s


def _counting_choice(f):
    calls = []

    def choice(args, at=None):
        calls.append(args)
        return "python"

    f._auto_choice = choice
    return calls


def test_unknown_bounds_measured_admission_not_trivial():
    for fn, args, expected in ((while_loop, (3,), 3),
                               (unknown_bound, ([3],), 3)):
        f = cp.jit(fn, engine="auto", warn=False)
        _work, unknown, known = f._work_estimate_info(args)
        assert unknown and known < 8192
        calls = _counting_choice(f)
        for _ in range(8):
            assert f(*args) == expected
        # Measured admission: no tournament during the first
        # 8 calls, but not trivial-rejected forever either.
        assert not calls
        assert f(*args) == expected
        assert len(calls) == 1


def test_known_trivial_still_never_admits():
    f = cp.jit(tiny, engine="auto", warn=False)
    calls = _counting_choice(f)
    for i in range(20):
        assert f(i) == i + 1
    assert not calls
    assert "trivial" in " ".join(f._engine_notes.values())


def known_outer_unknown_inner(n):
    s = 0
    for i in range(20000):
        j = 0
        while j < n:
            j += 1
        s += j
    return s


def test_known_large_admits_immediately_despite_unknown_inner():
    f = cp.jit(known_outer_unknown_inner, engine="auto",
               warn=False)
    _work, unknown, known = f._work_estimate_info((0,))
    assert unknown and known >= 8192
    calls = _counting_choice(f)
    assert f(0) == 0
    assert len(calls) == 1     # admitted on the first call


# -- D: tournament snapshot overhead -----------------------------------

def test_rust_candidate_takes_no_discarded_snapshot():
    src = inspect.getsource(JitFunction._auto_choice)
    start = src.index("def rust_candidate")
    end = src.index('candidates["rust"]', start)
    segment = src[start:end]
    # The per-rep container snapshot copy is gone; copy-back
    # application (post-state verification) remains.
    assert "snapshot =" not in segment
    assert "list(c)" not in segment and "dict(c)" not in segment
    assert "c[:] = data" in segment
