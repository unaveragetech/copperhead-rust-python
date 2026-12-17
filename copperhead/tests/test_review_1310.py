"""1.3.10 independent-review regressions (1.3.9 verification).

A. CRITICAL parameter rebinding: ``a = b; a[0] = 7`` lost the
   mutation in numba and auto -- the binding ``a`` was treated as
   permanently denoting argument root ``a``, so copy-back never
   wrote the caller's ``b``.  Alias analysis is now may-alias
   over parameter roots (rebound parameter = own root + source
   root), rebound mutable parameters decline Numba per call, and
   verification/tournament compare post-copy-back state.
B. Work estimator: range start/stop/step (negative bound = zero
   work, stepped range divides), nested loops multiply.
C. Backend demotion after repeated declines.
D. Alias-graph differential fuzzing: generated alias/rebind/
   branch/tuple/view programs compared against CPython on
   result, post-state, identity, exception type and warnings.
"""
import copy
import importlib.util
import itertools
import warnings

import pytest

import copperhead as cp
from copperhead.numba_backend import numba_available

needs_numba = pytest.mark.skipif(not numba_available(),
                                 reason="numba not installed")


def rebind_store(a, b):
    s = 0
    for i in range(100000):
        s += i
    a = b
    a[0] = 7
    return s + a[0]


def rebind_store_small(a, b):
    a = b
    a[0] = 7
    return a[0]


def rebind_return(a, b):
    a = b
    a[0] = 7
    return a


def rebind_branch(a, b, flag):
    if flag:
        a = b
    a[0] = 7
    return a[0]


def swap_store(a, b):
    a, b = b, a
    a[0] = 7
    b[0] = 8
    return a[0] + b[0]


def scalar_rebind_beside_mutation(a, n):
    n = n + 1
    a[0] = n
    return a[0]


@needs_numba
@pytest.mark.parametrize("engine", ["numba", "auto", "rust"])
def test_parameter_rebinding_mutation_not_lost(engine):
    f = cp.jit(rebind_store, engine=engine, warn=False)
    for _ in range(3):
        x, y = [1], [2]
        assert f(x, y) == 4999950007
        assert x == [1]
        assert y == [7]


@needs_numba
@pytest.mark.parametrize("engine", ["numba", "auto"])
def test_rebind_variants(engine):
    f = cp.jit(rebind_store_small, engine=engine, warn=False)
    x, y = [1], [2]
    assert f(x, y) == 7 and x == [1] and y == [7]
    g = cp.jit(rebind_return, engine=engine, warn=False)
    x, y = [1], [2]
    r = g(x, y)
    assert r == [7] and r is y and x == [1]
    h = cp.jit(rebind_branch, engine=engine, warn=False)
    for flag, exp in ((False, ([7], [2])), (True, ([1], [7]))):
        x, y = [1], [2]
        assert h(x, y, flag) == 7
        assert (x, y) == exp
    k = cp.jit(swap_store, engine=engine, warn=False)
    x, y = [1], [2]
    assert k(x, y) == 15 and x == [8] and y == [7]


@needs_numba
def test_rebind_dict_and_ndarray():
    np = pytest.importorskip("numpy")
    f = cp.jit(rebind_store_small, engine="numba", warn=False)
    x, y = {0: 1}, {0: 2}
    assert f(x, y) == 7 and x == {0: 1} and y == {0: 7}
    x, y = np.array([1]), np.array([2])
    assert f(x, y) == 7 and x.tolist() == [1] and y.tolist() == [7]
    # Read-only source: genuine ValueError, originals untouched.
    y = np.array([2])
    y.setflags(write=False)
    with pytest.raises(ValueError):
        f(np.array([1]), y)
    assert y.tolist() == [2]


@needs_numba
def test_scalar_rebind_stays_eligible():
    f = cp.jit(scalar_rebind_beside_mutation, engine="numba",
               warn=False)
    x = [0]
    assert f(x, 41) == 42 and x == [42]


def test_tournament_disqualifies_lost_mutation():
    from copperhead.autotuner import tournament

    def py(a):
        a[1][0] = 7
        return a[0][0]

    def bad(a):
        return a[0][0]  # right value, lost mutation

    def good(a):
        a[1][0] = 7
        return a[0][0]

    winner, table = tournament(
        {"bad": bad, "good": good, "python": py}, [[1], [2]],
        reps=3)
    assert table["bad"] is None
    assert winner in ("good", "python")


def _range_loop(n):
    s = 0
    for i in range(n):
        s += i
    return s


def _stepped(n):
    s = 0
    for i in range(0, n, 1000):
        s += i
    return s


def _down(n):
    s = 0
    for i in range(n, 0, -1):
        s += i
    return s


def _nested(n):
    s = 0
    for i in range(n):
        for j in range(n):
            s += i * j
    return s


def _start_stop(a, b):
    s = 0
    for i in range(a, b):
        s += i
    return s


def test_work_estimator_range_bounds():
    f = cp.jit(_range_loop, engine="auto", warn=False)
    assert f._work_estimate((-100000,)) < 256   # zero trips
    assert f._work_estimate((100000,)) > 8192
    g = cp.jit(_stepped, engine="auto", warn=False)
    assert g._work_estimate((100000,)) < 256    # 100 trips
    h = cp.jit(_down, engine="auto", warn=False)
    assert h._work_estimate((100000,)) > 8192
    k = cp.jit(_start_stop, engine="auto", warn=False)
    assert k._work_estimate((50000, 50100)) < 256
    assert k._work_estimate((50100, 50000)) < 256


def test_work_estimator_nested_multiplies():
    f = cp.jit(_nested, engine="auto", warn=False)
    w100 = f._work_estimate((100,))
    w1000 = f._work_estimate((1000,))
    assert w100 > 8192            # 100*100 body work, admitted
    assert w1000 > 50 * w100      # quadratic, not linear


def test_backend_demotion_after_repeated_declines():
    f = cp.jit(_range_loop, engine="auto", warn=False)
    for _ in range(3):
        f._record_backend_decline("numba")
    assert any(name == "numba" for name, _scope in f._demoted_backends)
    assert f(10) == 45


# ------------------------------------------------------------------
# Alias-graph differential fuzzing
# ------------------------------------------------------------------

_PRELUDES = [
    "",
    "c = a\n",
    "c = a\nd = c\n",
    "c = b\n",
    "a = b\n",
    "b = a\n",
    "a, b = b, a\n",
    "c = a\na = b\n",
    "if flag:\n    a = b\n",
    "if flag:\n    c = a\nelse:\n    c = b\n",
    "c = [0]\n",
    "c = a\nc = [0]\n",
    "c = [0]\nc = a\n",
]
_MUTATIONS = [
    "a[0] = 7\n",
    "b[0] = 7\n",
    "c[0] = 7\n",
    "a[0] += 7\n",
    "a[0] = 7\nb[0] = 8\n",
    "del a[0]\n",
]
_RETURNS = [
    "return a[0] + b[0]\n",
    "return a\n",
    "return b\n",
    "return (a[0], b[0])\n",
]


def _generated_module(tmp_path):
    lines = []
    names = []
    combos = list(itertools.product(_PRELUDES, _MUTATIONS,
                                    _RETURNS))
    for idx, (pre, mut, ret) in enumerate(combos):
        if "c[0]" in mut and "c =" not in pre:
            continue
        name = f"case_{idx}"
        names.append(name)
        body = ""
        for chunk in (pre, mut, ret):
            for line in chunk.splitlines():
                body += "    " + line + "\n"
        lines.append(f"def {name}(a, b, flag):\n{body}\n")
    path = tmp_path / "alias_cases.py"
    path.write_text("\n".join(lines))
    spec = importlib.util.spec_from_file_location("alias_cases",
                                                  path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod, names


def _outcome(fn, args):
    args = copy.deepcopy(args)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        try:
            result = fn(*args)
            exc = None
        except Exception as e:  # noqa: BLE001 - compared by type
            result, exc = None, type(e).__name__
    identity = None
    if exc is None:
        identity = [result is a for a in args[:2]]
        if isinstance(result, tuple):
            identity = [any(elt is a for a in args[:2])
                        for elt in result]
    return (exc, result, args, identity,
            [str(w.category.__name__) for w in caught])


@needs_numba
@pytest.mark.parametrize("engine", ["numba", "auto"])
def test_alias_graph_differential_fuzz(tmp_path, engine):
    mod, names = _generated_module(tmp_path)
    checked = 0
    for name in names:
        fn = getattr(mod, name)
        jf = cp.jit(fn, engine=engine, warn=False)
        for flag in (False, True):
            for _ in range(2):
                args = ([1, 10], [2, 20], flag)
                exp = _outcome(fn, args)
                got = _outcome(jf, args)
                assert got[0] == exp[0], (name, flag, exp, got)
                assert got[2] == exp[2], (name, flag, exp, got)
                assert got[3] == exp[3], (name, flag, exp, got)
                if exp[0] is None and not any(exp[3]):
                    assert got[1] == exp[1], (name, flag, exp, got)
                    assert type(got[1]) is type(exp[1])
                assert got[4] == exp[4], (name, flag, exp, got)
                checked += 1
    assert checked > 500


def _view_store(a, b):
    a[0] = 7
    return b[0]


@needs_numba
@pytest.mark.parametrize("engine", ["numba", "auto"])
def test_overlapping_views_still_exact(engine):
    np = pytest.importorskip("numpy")
    f = cp.jit(_view_store, engine=engine, warn=False)
    base = np.array([1])
    assert f(base, base.view()) == 7
    assert base.tolist() == [7]
