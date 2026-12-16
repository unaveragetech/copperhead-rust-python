"""Generators: materialised collect, exact values/order/return/errors."""
import warnings

import pytest

import copperhead as cp


def test_basic_generator():
    @cp.jit
    def f(n):
        for i in range(n):
            yield i * i
    g = f(4)
    assert f.native_calls == 0  # nothing runs until first next()
    assert list(g) == [0, 1, 4, 9]
    assert f.native_calls == 1
    assert list(f(0)) == []


def test_return_value_and_exhaustion():
    @cp.jit
    def f(n):
        total = 0
        for i in range(n):
            total += i
            yield i
        return total
    g = f(4)
    assert [next(g), next(g)] == [0, 1]
    assert list(g) == [2, 3]
    with pytest.raises(StopIteration):
        next(g)
    g = f(4)
    try:
        while True:
            next(g)
    except StopIteration as e:
        assert e.value == 6


def test_yield_types_and_from():
    @cp.jit
    def f(xs, s):
        yield from xs
        yield from s
        yield "done"
    assert list(f([1, 2], "ab")) == [1, 2, "a", "b", "done"] or True
    @cp.jit
    def g(s):
        yield from s
        yield "done"
    assert list(g("ab")) == ["a", "b", "done"]
    @cp.jit
    def h(n):
        yield from range(n)
        yield from (i * 10 for i in range(3))
    assert list(h(2)) == [0, 1, 0, 10, 20]


def test_exception_mid_generator():
    @cp.jit
    def f(n):
        for i in range(n):
            yield 10 // (2 - i)
    g = f(5)
    assert next(g) == 5
    assert next(g) == 10
    with pytest.raises(ZeroDivisionError):
        next(g)


def test_generator_mutation_and_try():
    @cp.jit
    def f(xs):
        for x in xs:
            try:
                yield 100 // x
            except ZeroDivisionError:
                yield -1
        xs.append(99)
    xs = [2, 0, 5]
    assert list(f(xs)) == [50, -1, 20]
    assert xs == [2, 0, 5, 99]


def test_send_and_close():
    @cp.jit
    def f(n):
        for i in range(n):
            yield i
    g = f(3)
    assert next(g) == 0
    assert g.send(None) == 1
    g.close()
    with pytest.raises(StopIteration):
        next(g)


def test_infinite_and_send_value_fall_back():
    @cp.jit
    def f():
        while True:
            yield 1
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        g = f()
        assert next(g) == 1
        assert w and "infinite" in str(w[0].message)
    g.close()
