"""Optional Numba engine: engine='numba' / 'auto', strict verification."""
import pytest

import copperhead as cp
from copperhead.numba_backend import numba_available

needs_numba = pytest.mark.skipif(not numba_available(),
                                 reason="numba not installed")


def series(n):
    total = 0
    for i in range(n):
        total += i
    return total


def dot(a, b):
    s = 0.0
    for i in range(len(a)):
        s += a[i] * b[i]
    return s


def branch(b):
    x = 10
    if b:
        x = 20
    return x


@needs_numba
def test_numba_engine_basic():
    f = cp.jit(series, engine="numba")
    assert f(1000) == 499500
    assert f.numba_calls == 1


@needs_numba
def test_numba_engine_list_args():
    f = cp.jit(dot, engine="numba")
    assert f([1.0, 2.0], [3.0, 4.0]) == 11.0


@needs_numba
def test_numba_engine_branch_both_paths():
    f = cp.jit(branch, engine="numba")
    assert f(True) == 20
    assert f(False) == 10


@needs_numba
def test_auto_engine_picks_verified_engine():
    f = cp.jit(series, engine="auto", optimize="forward")
    assert f(100000) == 4999950000
    assert f._engine_choice  # a choice was measured and recorded
    assert "auto:" in f.explain(100000)


def test_engine_validation():
    with pytest.raises(ValueError):
        cp.jit(series, engine="cuda")


def test_numba_absence_degrades(monkeypatch):
    import copperhead.numba_backend as nb
    monkeypatch.setattr(nb, "_NUMBA", None)
    monkeypatch.setattr(nb, "_NUMBA_TRIED", True)
    f = cp.jit(series, engine="numba", warn=False)
    assert f(100) == 4950  # plain Python fallback, correct result
    assert f.numba_calls == 0


def test_unified_ir_and_selector():
    import ast, inspect, textwrap
    from copperhead.unified_ir import from_ast
    from copperhead.backend_selector import eligible_backends
    tree = ast.parse(textwrap.dedent(inspect.getsource(dot))).body[0]
    ir = from_ast(tree, "dot")
    assert ir.params == ["a", "b"] and len(ir.loops) == 1
    assert eligible_backends("auto", 4, numba_ok=True) == \
        ["forward", "numba", "hybrid", "python"]
    assert eligible_backends("rust") == ["rust"]


@needs_numba
def test_reports_and_bridge():
    f = cp.jit(dot, backend="hybrid", autotune=True)
    # Complexity-aware admission: a 2-element dot is trivial and
    # never compiles; use work that can pay back, repeated past
    # admission, then the tournament runs.
    xs = [1.0] * 2000
    ys = [2.0] * 2000
    for _ in range(12):
        assert f(xs, ys) == 4000.0
    rep = f.optimization_report([1.0], [2.0])
    assert rep["engine"] == "auto"
    assert rep["ir"]["numba"]["available"] is True
    assert rep["ir"]["numba"]["return_type"] == "float64"
    assert f.backend_comparison()["timings_s"]
    assert "fn " in f.export_rust([1.0], [2.0])


@needs_numba
def test_auto_tournament_includes_cpython():
    # Conversion/guard overhead makes native slower than CPython
    # for a tiny dot product; CPython must be able to win, and the
    # choice is cached per size bucket.
    f = cp.jit(dot, engine="auto", warn=False)
    xs = [1.0] * 2000
    ys = [2.0] * 2000
    for _ in range(12):     # past complexity-aware admission
        assert f(xs, ys) == 4000.0
    table = f.backend_comparison()["timings_s"]
    assert "python" in table
    assert f.python_calls >= 1
    # A much larger input gets its own tournament/choice entry.
    n = 200000
    a = [0.5] * n
    b = [1.5] * n
    assert f(a, b) == 0.75 * n
    assert len(f._engine_choice) >= 2
