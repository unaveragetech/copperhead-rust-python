"""1.3.11 alias/verifier regressions.

Stale scalar alias: ``c = a; c += 1; d = c; return d`` returned
the stale argument in numba.  Alias elimination popped the
rebound ``c`` only *after* elimination, so ``d`` survived as an
unambiguous alias of ``a`` and identity-return mapping handed
back ``a``; the verifier then substituted ``py_args[returns_param]``
for CPython's actual result, masking the bug.  Loop-target
rebinding (``for c in range(3)``) had the same shape.

Invalidation now propagates transitively through alias chains
(augassign/for/delete/tuple targets, branches, rebound
parameters), ever-aliases stay conservative for mutation, and
verification compares CPython's actual result value/type and
its identity relation to the arguments.
"""
import ast

import pytest

import copperhead as cp
from copperhead.numba_backend import numba_available
from copperhead.trust import alias_analysis

needs_numba = pytest.mark.skipif(not numba_available(),
                                 reason="numba not installed")


def stale_augassign(a):
    c = a
    c += 1
    d = c
    return d


def stale_loop_target(a):
    c = a
    for c in range(3):
        pass
    d = c
    return d


def branch_augassign(a, flag):
    c = a
    if flag:
        c += 1
    d = c
    return d


def rebound_param(a):
    a += 1
    c = a
    return c


def scalar_identity(a):
    c = a
    d = c
    return d


def equal_value_not_identity(a):
    c = a
    c += 0
    d = c
    return d


def list_identity(a):
    c = a
    d = c
    d[0] = 9
    return d


def dict_identity(a):
    c = a
    d = c
    d[0] = 9
    return d


def array_identity(a):
    c = a
    d = c
    d[0] = 9.0
    return d


def conditional_identity(a, flag):
    if flag:
        return a


def both_paths_identity(a, flag):
    if flag:
        return a
    else:
        c = a
        return c


def _aliases(src, params):
    tree = ast.parse(src).body[0]
    return alias_analysis(tree, params)


@pytest.mark.parametrize("src", [
    # augassign rebind, then a downstream chain
    "def f(a):\n    c = a\n    c += 1\n    d = c\n    e = d\n",
    # loop target rebind
    "def f(a):\n    c = a\n    for c in range(3):\n        pass\n"
    "    d = c\n",
    # branch-only rebind still invalidates downstream
    "def f(a, flag):\n    c = a\n    if flag:\n        c += 1\n"
    "    d = c\n",
    "def f(a, flag):\n    c = a\n    if flag:\n        c = 1\n"
    "    d = c\n",
    # tuple-unpack rebind, literal and non-literal sources
    "def f(a, b):\n    c = a\n    c, d = b, 1\n    e = c\n",
    "def f(a, b):\n    c = a\n    c, d = b\n    e = c\n",
    "def f(a):\n    c = a\n    c, *d = [1, 2]\n    e = c\n",
    # delete and walrus rebinds
    "def f(a):\n    c = a\n    del c\n    d = c\n",
    "def f(a):\n    c = a\n    (c := 1)\n    d = c\n",
    # rebound parameter is not a pure alias source
    "def f(a):\n    a += 1\n    c = a\n",
    "def f(a):\n    a = 1\n    c = a\n",
    "def f(a):\n    for a in range(3):\n        pass\n    c = a\n",
    # ambiguous source drops downstream names too
    "def f(a, b):\n    c = a\n    c = b\n    d = c\n",
])
def test_alias_invalidation_propagates(src):
    params = [x.arg for x in ast.parse(src).body[0].args.args]
    aliases, ever = _aliases(src, params)
    assert aliases == {}
    # Ever-aliases stay conservative: mutation through any of
    # these names may still reach the parameter.
    assert ever
    assert all(0 in idxs for idxs in ever.values())


def test_unambiguous_alias_chain_preserved():
    aliases, ever = _aliases(
        "def f(a, b):\n    d = c\n    c = a\n    e = d\n",
        ["a", "b"])
    assert aliases == {"c": 0, "d": 0, "e": 0}
    assert ever["e"] == {0}
    # Subscript mutation/delete does not rebind the name.
    aliases, _ = _aliases(
        "def f(a):\n    c = a\n    d = c\n    del d[0]\n", ["a"])
    assert aliases == {"c": 0, "d": 0}


@needs_numba
@pytest.mark.parametrize("fn,expected", [
    (stale_augassign, 10001),
    (stale_loop_target, 2),
    (rebound_param, 10001),
])
def test_stale_scalar_alias_returns_value(fn, expected):
    f = cp.jit(fn, engine="numba", warn=False)
    assert f(10000) == expected
    assert f(10000) == expected
    assert f.numba_calls == 2


@needs_numba
def test_branch_rebind_returns_value():
    f = cp.jit(branch_augassign, engine="numba", warn=False)
    assert f(10000, True) == 10001
    # The non-rebinding path returns the argument itself; scalar
    # identity cannot be restored by value mapping, so
    # verification (probes cover the other branch) declines and
    # the result stays exact, identity included, via fallback.
    g = cp.jit(branch_augassign, engine="numba", warn=False)
    a = int("10000")
    assert g(a, False) is a


@needs_numba
def test_scalar_identity_still_works():
    f = cp.jit(scalar_identity, engine="numba", warn=False)
    a = int("10000")
    assert f(a) is a
    assert f.numba_calls == 1
    # Equal value, different object: identity must not be forced.
    g = cp.jit(equal_value_not_identity, engine="numba", warn=False)
    result = g(a)
    assert result == a and result is not a
    assert g.numba_calls == 1


@needs_numba
@pytest.mark.parametrize("fn,arg", [
    (list_identity, [1]),
    (dict_identity, {0: 1}),
])
def test_container_identity_still_works(fn, arg):
    f = cp.jit(fn, engine="numba", warn=False)
    out = f(arg)
    assert out is arg
    assert arg == ({0: 9} if type(arg) is dict else [9])
    assert f.numba_calls == 1


@needs_numba
def test_ndarray_identity_still_works():
    np = pytest.importorskip("numpy")
    f = cp.jit(array_identity, engine="numba", warn=False)
    a = np.array([1.0])
    out = f(a)
    assert out is a
    assert a.tolist() == [9.0]
    assert f.numba_calls == 1


@needs_numba
def test_conditional_identity_fallthrough_is_none():
    f = cp.jit(conditional_identity, engine="numba", warn=False)
    a = int("10000")
    assert f(a, True) is a
    assert f(a, False) is None
    # Both paths returning the parameter stays identity-mapped.
    g = cp.jit(both_paths_identity, engine="numba", warn=False)
    assert g(a, True) is a
    assert g(a, False) is a
    assert g.numba_calls == 2
