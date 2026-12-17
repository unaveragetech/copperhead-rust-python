"""1.2.7 regressions: identity-based trust boundary.

Validation itself must never execute user code: tuple membership
(``type(v) in (...)``) runs a metaclass ``__eq__``, ``isinstance``
consults a spoofed ``__class__`` property, and ``math.isfinite`` is a
mutable module attribute.  Positional-only argument binding must
also match CPython (``co_argcount`` already includes posonly)."""
import ast
import math

from copperhead.optimizer import (
    _bounded_const, _is_finite, _safe_key, _stack_value, _type_is,
    _values_equal, extract_magic_constants, probe_inputs)


def _tree(src):
    return ast.parse(src).body[0]


def _extract_call(call_src, threshold):
    tree = _tree(f"def f(x):\n    if x == {call_src}:\n        return 1\n"
                 "    return 0\n")
    return extract_magic_constants(tree, ["x"],
                                   globals={"threshold": threshold})


def test_metaclass_eq_never_executed():
    calls = []

    class Meta(type):
        def __eq__(self, other):
            calls.append("eq")
            return False

        __hash__ = type.__hash__

    class Value(metaclass=Meta):
        pass

    # As a helper and as a plain global constant: rejected both
    # times, with zero equality-hook invocations.
    assert _extract_call("threshold()", Value()) == {}
    tree = _tree("def f(x):\n    if x == LIMIT:\n        return 1\n"
                 "    return 0\n")
    assert extract_magic_constants(
        tree, ["x"], globals={"LIMIT": Value()}) == {}
    assert calls == []
    # The boundary helpers themselves are identity-only.
    assert _type_is(Value(), list, tuple) is False
    assert _safe_key(Value()) is None
    assert _stack_value(Value()) is not Value
    assert calls == []


def test_custom_class_property_never_executed():
    calls = []

    class Sneaky:
        @property
        def __class__(self):
            calls.append("class")
            return int

    tree = _tree("def f(x):\n    if x == LIMIT:\n        return 1\n"
                 "    return 0\n")
    assert extract_magic_constants(
        tree, ["x"], globals={"LIMIT": Sneaky()}) == {}
    assert _extract_call("threshold()", Sneaky()) == {}
    assert calls == []


def test_mutable_math_isfinite_never_invoked():
    calls = []

    def threshold():
        return 4242.0

    original = math.isfinite
    try:
        math.isfinite = lambda v: calls.append(v) or True
        result = _extract_call("threshold()", threshold)
        # Direct boundary checks are equally unaffected.
        assert _is_finite(1.5) is True
        assert _is_finite(float("inf")) is False
        assert _bounded_const(2.5) == 2.5
    finally:
        math.isfinite = original
    assert result == {0: [4242.0]}
    assert calls == []


def test_mutable_math_floor_nextafter_never_invoked():
    calls = []

    def threshold():
        return 4242.5

    originals = (math.floor, math.nextafter)
    try:
        math.floor = lambda v: calls.append(v) or 0
        math.nextafter = lambda a, b: calls.append(a) or a
        probes = probe_inputs(
            (1,), _tree("def f(x):\n    if x == threshold():\n"
                        "        return 1\n    return 0\n"),
            ["x"], globals={"threshold": threshold})
    finally:
        math.floor, math.nextafter = originals
    assert calls == []
    assert any(p[0] in (4242, 4243) for p in probes)


def test_positional_only_binding_matches_cpython():
    def threshold(a=4242, /, b=0):
        return a + b

    assert _extract_call("threshold(b=2)", threshold) == {0: [4244]}
    # CPython raises TypeError here; the interpreter must decline
    # rather than extract a boundary from an impossible call.
    assert _extract_call("threshold(a=1234)", threshold) == {}
    assert _extract_call("threshold(1, 2)", threshold) == {0: [3]}


def test_positional_only_name_captured_by_kwargs():
    def threshold(a=4242, /, **kw):
        return a + kw["a"]

    # a stays at its default; the keyword lands in **kw.
    assert _extract_call("threshold(a=1234)", threshold) == {0: [5476]}


def test_keyword_only_names_not_shifted_by_posonly():
    def threshold(a=1, /, b=2, *, c=3):
        return a + b + c

    assert _extract_call("threshold(c=10)", threshold) == {0: [13]}
    assert _extract_call("threshold()", threshold) == {0: [6]}


def test_values_equal_never_runs_user_eq_or_class():
    calls = []

    class Evil:
        @property
        def __class__(self):
            calls.append("class")
            return list

        def __eq__(self, other):
            calls.append("eq")
            return True

    assert _values_equal(Evil(), Evil()) is False
    assert _values_equal([1, Evil()], [1, Evil()]) is False
    assert _values_equal([1, 2], [1, 2]) is True
    assert _values_equal({"a": 1}, {"a": 1}) is True
    assert calls == []


def test_probe_dedup_never_eqs_sample_objects():
    calls = []

    class Evil:
        def __eq__(self, other):
            calls.append("eq")
            return True

        __hash__ = object.__hash__

    probes = probe_inputs((True, Evil()))
    assert probes  # bool flip still synthesized
    assert calls == []


def test_classify_never_hashes_metaclass():
    from copperhead.jit import _classify
    calls = []

    class Meta(type):
        def __hash__(cls):
            calls.append("hash")
            return 1

        def __eq__(cls, other):
            calls.append("eq")
            return False

    class Value(metaclass=Meta):
        pass

    assert _classify([Value()]) is None
    assert _classify({1: Value()}) is None
    assert _classify([1, 2]) == "list[int]"
    assert calls == []
