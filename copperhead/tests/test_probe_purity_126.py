"""1.2.6 regressions: mutable math constants, cache-key repr,
float summation, builtin namespace, Python 3.13 bytecode shapes."""
import ast
import math
import types

from copperhead.optimizer import (
    _eval_safe_call, _interpret_function, extract_magic_constants)


def _tree(src):
    return ast.parse(src).body[0]


def _extract(threshold):
    tree = _tree("def f(x):\n    if x == threshold():\n        return 1\n"
                 "    return 0\n")
    return extract_magic_constants(tree, ["x"],
                                   globals={"threshold": threshold})


def test_mutable_math_pi_never_executed():
    calls = []

    class CustomValue:
        def __add__(self, other):
            calls.append(other)
            return 4242

    def threshold():
        return math.pi + 1

    original = math.pi
    try:
        math.pi = CustomValue()
        result = _extract(threshold)
    finally:
        math.pi = original
    assert calls == []
    assert result == {}


def test_genuine_math_pi_still_folds():
    def threshold():
        return math.pi

    result = _extract(threshold)
    assert result[0][0] == math.pi


def test_cache_key_never_reprs_unvalidated_args():
    calls = []

    class Evil(int):
        def __repr__(self):
            calls.append("repr")
            return "4242"

    def threshold(v):
        return v + 1

    result = _eval_safe_call(threshold, (Evil(4241),), {}, {})
    assert calls == []
    assert result.__class__.__name__ == "object"  # _MISSING sentinel


def test_float_summation_matches_cpython():
    def threshold():
        return sum((1e16, 1.0, -1e16))

    # Host CPython sum: 1.0 on 3.12+ (Neumaier), 0.0 on 3.11 (naive).
    assert _extract(threshold) == {0: [sum((1e16, 1.0, -1e16))]}


def test_builtin_namespace_replacement_dict():
    calls = []

    def fake_abs(v):
        calls.append(v)
        return 4242

    code = compile("def threshold():\n    return abs(1)\n", "<t>", "exec")
    namespace = {"__builtins__": {"abs": fake_abs}}
    exec(code, namespace)
    assert _extract(namespace["threshold"]) == {}
    assert calls == []


def test_builtin_namespace_replacement_module():
    fake_module = types.ModuleType("builtins")
    fake_module.abs = lambda v: 4242
    code = compile("def threshold():\n    return abs(1)\n", "<t>", "exec")
    namespace = {"__builtins__": fake_module}
    exec(code, namespace)
    assert _extract(namespace["threshold"]) == {}


def test_genuine_builtin_via_namespace_still_folds():
    code = compile("def threshold():\n    return abs(-4242)\n", "<t>", "exec")
    namespace = {"__builtins__": {"abs": abs}}
    exec(code, namespace)
    assert _extract(namespace["threshold"]) == {0: [4242]}


class _Ins:
    def __init__(self, opname, arg=None, argval=None, argrepr=""):
        self.opname = opname
        self.arg = arg
        self.argval = argval
        self.argrepr = argrepr


def _run_313(fn, instructions, args=(), kwargs=None):
    return _interpret_function(fn, list(args), dict(kwargs or {}),
                               [512], 0, _instructions=instructions,
                               _py_version=(3, 13, 5))


def test_313_load_fast_load_fast_positional():
    def add(a, b):
        return a + b

    ins = [
        _Ins("RESUME", 0),
        _Ins("LOAD_FAST_LOAD_FAST", 0, ("a", "b")),
        _Ins("BINARY_OP", 0, None, "+"),
        _Ins("RETURN_VALUE"),
    ]
    assert _run_313(add, ins, (4000, 242)) == 4242


def test_313_call_null_after_callable_kwargs():
    def helper(a, b=2):
        return a + b

    def threshold():
        return helper(4240, b=2)

    # 3.13 shape: LOAD_GLOBAL (callable, NULL), args, kwnames, CALL_KW
    ins = [
        _Ins("RESUME", 0),
        _Ins("LOAD_GLOBAL", 1, "helper"),
        _Ins("LOAD_CONST", None, 4240),
        _Ins("LOAD_CONST", None, 2),
        _Ins("LOAD_CONST", None, ("b",)),
        _Ins("CALL_KW", 2),
        _Ins("RETURN_VALUE"),
    ]
    threshold.__globals__["helper"] = helper
    try:
        assert _run_313(threshold, ins) == 4242
    finally:
        del threshold.__globals__["helper"]


def test_313_nested_helper_call():
    def inner(v):
        return v * 2

    def threshold():
        return inner(2121)

    ins = [
        _Ins("RESUME", 0),
        _Ins("LOAD_GLOBAL", 1, "inner"),
        _Ins("LOAD_CONST", None, 2121),
        _Ins("CALL", 1),
        _Ins("RETURN_VALUE"),
    ]
    threshold.__globals__["inner"] = inner
    try:
        assert _run_313(threshold, ins) == 4242
    finally:
        del threshold.__globals__["inner"]


def test_313_store_fast_combos():
    def f(a, b):
        return a + b

    ins = [
        _Ins("RESUME", 0),
        _Ins("LOAD_FAST_LOAD_FAST", 0, ("a", "b")),
        _Ins("STORE_FAST_LOAD_FAST", 0, ("c", "a")),
        _Ins("BINARY_OP", 0, None, "+"),
        _Ins("RETURN_VALUE"),
    ]
    # stack: a b -> store b into c, load a -> a a -> 2a
    assert _run_313(f, ins, (2121, 9)) == 4242
