"""Magic-boundary purity: probe extraction must never execute user
code.  Constant calls are resolved by bounded interpretation --
identity-checked builtins, exact bounded scalars, straight-line
bytecode only -- and anything unsupported declines the boundary.

Regression suite for the shadowed-builtin bug: ``_pure_callable``
allowlisted ``LOAD_GLOBAL abs`` by *name*, so a user function named
``abs`` was executed during speculative probe extraction.
"""
import ast
import math

from copperhead.optimizer import _eval_safe_call, _MISSING, \
    extract_magic_constants


def _tree(src):
    return ast.parse(src).body[0]


def _found(env, src="def f(x):\n    if x == threshold(): return 1\n"
                    "    return 0\n"):
    return extract_magic_constants(_tree(src), ["x"], globals=env)


# -- the original reproducer -------------------------------------------

def test_shadowed_builtin_never_executed():
    calls = []

    def abs(x):  # shadows the builtin in threshold's globals
        calls.append(x)
        return 4242

    def threshold():
        return abs(1)

    result = _found({"threshold": threshold})
    assert calls == []
    assert result == {}


def test_shadowed_builtin_direct_call_in_main_function():
    calls = []

    def abs(x):
        calls.append(x)
        return 4242

    tree = _tree("def f(x):\n    if x == abs(1): return 1\n"
                 "    return 0\n")
    result = extract_magic_constants(tree, ["x"], globals={"abs": abs})
    assert calls == []
    assert result == {}


def test_custom_builtin_namespace_declined():
    calls = []

    def fake_abs(x):
        calls.append(x)
        return 4242

    namespace = {"__builtins__": {"abs": fake_abs}}
    exec("def threshold():\n    return abs(1)\n", namespace)
    result = _found({"threshold": namespace["threshold"]})
    assert calls == []
    assert result == {}


# -- coverage preserved --------------------------------------------------

def test_literal_returning_helper():
    def threshold():
        return 4242

    assert _found({"threshold": threshold}) == {0: [4242]}


def test_genuine_builtin_calls():
    def threshold():
        return abs(-4242) + len([1, 2]) - 2

    assert _found({"threshold": threshold}) == {0: [4242]}


def test_genuine_builtin_direct():
    tree = _tree("def f(x):\n    if x == abs(-4242): return 1\n"
                 "    return 0\n")
    assert extract_magic_constants(tree, ["x"], globals={}) == {0: [4242]}


def test_scalar_closure_value():
    base = 4240

    def threshold():
        return base + 2

    assert _found({"threshold": threshold}) == {0: [4242]}


def test_scalar_global_value():
    namespace = {"BASE": 4240}
    exec("def threshold():\n    return BASE + 2\n", namespace)
    assert _found({"threshold": namespace["threshold"]}) == {0: [4242]}


def test_positional_arguments():
    def threshold(a, b):
        return a + b

    tree = _tree("def f(x):\n    if x == threshold(4000, 242):"
                 " return 1\n    return 0\n")
    assert extract_magic_constants(
        tree, ["x"], globals={"threshold": threshold}) == {0: [4242]}


def test_safe_defaults_and_kwargs():
    def threshold(a=4000, *, b=242):
        return a + b

    assert _found({"threshold": threshold}) == {0: [4242]}
    tree = _tree("def f(x):\n    if x == threshold(4000, b=242):"
                 " return 1\n    return 0\n")
    assert extract_magic_constants(
        tree, ["x"], globals={"threshold": threshold}) == {0: [4242]}


def test_local_assignments():
    def threshold():
        x = 4000
        x += 242
        y = x - 2
        return y + 2

    assert _found({"threshold": threshold}) == {0: [4242]}


def test_nested_helper_interpreted():
    def inner():
        return 4240

    def threshold():
        return inner() + 2

    assert _found({"threshold": threshold}) == {0: [4242]}


def test_real_math_constant():
    def threshold():
        return math.pi

    tree = _tree("def f(x):\n    if x == threshold(): return 1\n"
                 "    return 0\n")
    assert extract_magic_constants(
        tree, ["x"], globals={"threshold": threshold}) == {0: [math.pi]}
    tree = _tree("def f(x):\n    if x == math.pi: return 1\n"
                 "    return 0\n")
    assert extract_magic_constants(
        tree, ["x"], globals={"math": math}) == {0: [math.pi]}


def test_container_return_for_in():
    def allowed():
        return (111, 222)

    tree = _tree("def f(x):\n    if x in allowed(): return 1\n"
                 "    return 0\n")
    assert extract_magic_constants(
        tree, ["x"], globals={"allowed": allowed}) == {0: [111, 222]}


# -- impure / unsafe shapes decline without running ----------------------

def test_impure_default_callable():
    calls = []

    def impure():
        calls.append("executed")
        return 4242

    def threshold(callback=impure):
        return callback()

    assert _found({"threshold": threshold}) == {}
    assert calls == []


def test_overloaded_callable_equality():
    calls = []

    class CustomCallable:
        def __eq__(self, other):
            calls.append("eq")
            return True

        def __call__(self):
            calls.append("call")
            return 4242

    assert _found({"threshold": CustomCallable()}) == {}
    assert _eval_safe_call(CustomCallable(), (), {}, {}) is _MISSING
    assert calls == []


def test_custom_int_operators():
    calls = []

    class CustomInt(int):
        def __add__(self, other):
            calls.append("add")
            return 4242

    def threshold(x=CustomInt(4241)):
        return x + 1

    assert _found({"threshold": threshold}) == {}
    assert calls == []


def test_unsafe_scalar_subclasses():
    class MyInt(int):
        pass

    class MyStr(str):
        pass

    namespace = {"BIG": MyInt(4242), "NAME": MyStr("x")}
    exec("def threshold():\n    return BIG\n", namespace)
    assert _found({"threshold": namespace["threshold"]}) == {}
    tree = _tree("def f(x):\n    if x == BIG: return 1\n    return 0\n")
    assert extract_magic_constants(tree, ["x"], globals=namespace) == {}


def test_fake_math_module():
    calls = []

    class FakeMath:
        __name__ = "math"

        @property
        def pi(self):
            calls.append("pi")
            return 4242

    fake = FakeMath()
    tree = _tree("def f(x):\n    if x == math.pi: return 1\n"
                 "    return 0\n")
    assert extract_magic_constants(tree, ["x"],
                                   globals={"math": fake}) == {}
    namespace = {"math": fake}
    exec("def threshold():\n    return math.pi\n", namespace)
    assert _found({"threshold": namespace["threshold"]}) == {}
    assert calls == []


def test_unsupported_control_flow_declines():
    def threshold():
        x = 0
        if x:
            return 1
        return 4242

    assert _found({"threshold": threshold}) == {}

    def loopy():
        total = 0
        for i in range(3):
            total += i
        return total

    assert _found({"threshold": loopy}) == {}


def test_custom_conversion_and_repr():
    calls = []

    class Custom:
        def __int__(self):
            calls.append("int")
            return 4242

        def __repr__(self):
            calls.append("repr")
            return "4242"

    namespace = {"CUSTOM": Custom()}
    exec("def threshold():\n    return int(CUSTOM)\n", namespace)
    assert _found({"threshold": namespace["threshold"]}) == {}
    assert _found({"threshold": Custom()}) == {}
    assert calls == []


def test_impure_helper_side_effect_never_runs():
    calls = []

    def threshold():
        calls.append(1)
        return 4242

    assert _found({"threshold": threshold}) == {}
    assert calls == []


def test_recursion_declines_within_budget():
    def threshold():
        return threshold()

    assert _found({"threshold": threshold}) == {}


def test_wrong_arity_declines():
    def threshold(a, b):
        return a + b

    assert _found({"threshold": threshold}) == {}


def test_export_load_does_not_run_module_code(tmp_path):
    from copperhead.optimizer import _load_export_functions
    sim = tmp_path / "simulation.py"
    sim.write_text(
        "import math\n"
        "LIMIT = 4242\n"
        "BOOM = open('side-effect.txt', 'w')\n"
        "\n"
        "def calculate(n: int = open('side-effect2.txt', 'w')) -> int:\n"
        "    return n + LIMIT\n")
    functions, warnings = _load_export_functions(str(sim))
    assert [f["name"] for f in functions] == ["calculate"]
    assert functions[0]["annotated"] is True
    assert any("non-literal" in w for w in warnings)
    assert not (tmp_path / "side-effect.txt").exists()
    assert not (tmp_path / "side-effect2.txt").exists()
