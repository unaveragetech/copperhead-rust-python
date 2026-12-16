"""Remaining probe limits from 1.2.3, addressed:

1. runtime-computed magic constants (globals, locals, safe calls,
   two-variable linear forms);
2. branches on derived state deep in a container;
3. int magic constants beyond the old 2,000,000 cap;
4. no-source functions (bytecode diagnostics, plain Python);
5. unannotated eager compile still raises, with a concrete example.
"""
import ast

import pytest

import copperhead as cp
from copperhead.jit import rust_available
from copperhead.optimizer import (bytecode_constants,
                                  extract_bytecode_constants,
                                  extract_magic_constants, probe_inputs)

pytestmark = pytest.mark.skipif(not rust_available(),
                                reason="rustc not installed")

BASE = 12344
LIMIT = BASE + 1
ALLOWED = (111, 222)


def threshold():
    return 4242


def impure_threshold():
    print("side effect")
    return 9999


def _tree(src):
    return ast.parse(src).body[0]


# -- 1. runtime-computed constants ---------------------------------------

def test_folded_globals_locals_and_calls():
    tree = _tree(
        "def f(x):\n"
        "    limit = BASE + 1\n"
        "    if x == limit: return 1\n"
        "    if x == LIMIT: return 2\n"
        "    if x == threshold(): return 3\n"
        "    if x in ALLOWED: return 4\n"
        "    if x == impure_threshold(): return 5\n"
        "    return 0\n")
    env = {"BASE": BASE, "LIMIT": LIMIT, "ALLOWED": ALLOWED,
           "threshold": threshold,
           "impure_threshold": impure_threshold}
    found = extract_magic_constants(tree, ["x"], globals=env)
    assert found[0] == [12345, 4242, 111, 222]
    probes = probe_inputs((1,), tree=tree, params=["x"], globals=env)
    assert (12345,) in probes and (4242,) in probes
    assert (111,) in probes and (222,) in probes
    assert (9999,) not in probes  # impure call never evaluated


def test_two_variable_linear_boundary():
    tree = _tree(
        "def f(x, y):\n"
        "    if x + y == 100: return 1\n"
        "    if 2 * x - y == 10: return 2\n"
        "    return 0\n")
    probes = probe_inputs((1, 2), tree=tree, params=["x", "y"])
    assert (98, 2) in probes       # 98 + 2 == 100
    assert (6, 2) in probes        # 2*6 - 2 == 10
    found = extract_magic_constants(tree, ["x", "y"])
    assert any(isinstance(v, tuple) and v[0] == "multi"
               for v in found[0])


def test_derived_local_and_augassign():
    tree = _tree(
        "def f(x):\n"
        "    y = x + 1\n"
        "    if y == 12345: return 1\n"
        "    return 0\n")
    assert extract_magic_constants(tree, ["x"])[0] == [12344]
    tree = _tree(
        "def f(x):\n"
        "    x += 1\n"
        "    if x == 12345: return 1\n"
        "    return 0\n")
    probes = probe_inputs((1,), tree=tree, params=["x"])
    assert (12344,) in probes


def runtime_fn(x):
    y = 1
    if x == LIMIT:
        y = 2
    return y


def test_runtime_constant_branch_correct():
    jf = cp.jit(runtime_fn, optimize="forward", strict=True)
    assert jf(1) == 1
    assert jf(12345) == 2
    assert jf(12344) == 1
    assert "passed" in jf.explain(1)


def two_var_fn(x, y):
    z = 1
    if x + y == 100:
        z = 2
    return z


def test_two_var_branch_broken_transform_rolled_back(monkeypatch):
    import copperhead.optimizer as opt
    original = opt._TRANSFORMS["const_propagation"]

    def broken(src):
        new, count, note = original(src)
        if "2i64" in new:
            return new.replace("2i64", "3i64"), count + 1, note
        return new, count, note

    monkeypatch.setitem(opt._TRANSFORMS, "const_propagation", broken)
    jf = cp.jit(two_var_fn, optimize="forward", strict=True)
    assert jf(1, 2) == 1
    assert "const_propagation" in jf._optimizer_report.dropped
    assert jf(98, 2) == 2


# -- 2. deep container branches -------------------------------------------

def test_deep_container_probes():
    tree = _tree(
        "def f(xs, d):\n"
        "    if xs[0][1] == 777: return 1\n"
        "    if d['k'] == 888: return 2\n"
        "    y = xs[1][0] + 1\n"
        "    if y == 555: return 3\n"
        "    return 0\n")
    found = extract_magic_constants(tree, ["xs", "d"])
    assert ((0, 1), 777) in found[0]
    assert ((1, 0), 554) in found[0]
    assert ("k", 888) in found[1]
    sample = ([[0, 0], [0, 0]], {"k": 0})
    probes = probe_inputs(sample, tree=tree, params=["xs", "d"])
    assert ([[0, 777], [0, 0]], {"k": 0}) in probes
    assert ([[0, 0], [554, 0]], {"k": 0}) in probes
    assert ([[0, 0], [0, 0]], {"k": 888}) in probes
    # Sample itself never mutated by probe synthesis.
    assert sample == ([[0, 0], [0, 0]], {"k": 0})


def dict_fn(d):
    y = 1
    if d["k"] == 888:
        y = 2
    return y


def test_dict_branch_correct_and_verified():
    jf = cp.jit(dict_fn, optimize="forward", strict=True)
    assert jf({"k": 0}) == 1
    assert jf({"k": 888}) == 2
    assert "passed" in jf.explain({"k": 0})


# -- 3. large int constants ------------------------------------------------

def test_large_int_magic_constant():
    tree = _tree(
        "def f(x):\n"
        "    if x == 1000000000: return 1\n"
        "    return 0\n")
    assert extract_magic_constants(tree, ["x"])[0] == [1000000000]
    probes = probe_inputs((1,), tree=tree, params=["x"])
    assert (1000000000,) in probes
    assert (999999999,) in probes
    assert (1000000001,) in probes


def big_fn(x):
    y = 1
    if x == 1000000000:
        y = 2
    return y


def test_large_int_branch_correct():
    jf = cp.jit(big_fn, optimize="forward", strict=True)
    assert jf(1) == 1
    assert jf(1000000000) == 2


# -- 4. no-source functions -------------------------------------------------

def test_no_source_bytecode_diagnostics():
    namespace = {}
    exec("def f(x):\n"
         "    if x == 12345:\n"
         "        return 2\n"
         "    return 1\n", namespace)
    fn = namespace["f"]
    assert extract_bytecode_constants(fn.__code__, ["x"]) == {0: [12345]}
    assert 12345 in bytecode_constants(fn.__code__)
    jf = cp.jit(fn, optimize="forward")
    with pytest.warns(cp.CopperheadWarning):
        assert jf(1) == 1
    assert jf(12345) == 2
    assert jf.native_calls == 0
    explanation = jf.explain(1)
    assert "runs in Python" in explanation
    assert "source AST" in explanation
    assert "12345" in explanation
    assert "never silently compiled from bytecode" in explanation
    assert ".py file" in explanation


# -- 5. unannotated eager ----------------------------------------------------

def test_unannotated_eager_error_has_concrete_example():
    def f(a, b: int):
        return b

    with pytest.raises(cp.Unsupported) as excinfo:
        cp.jit(f, optimize="forward", strict=True, eager=True)
    message = str(excinfo.value)
    assert "parameter(s) a" in message
    assert "a: int" in message
    assert "sample_args=(1, 3)" in message
    assert "never" in message and "unverified" in message
