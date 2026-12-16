"""try/except/else/finally/raise."""
import pytest

import copperhead as cp


def native(f, *args):
    before = f.native_calls
    r = f(*args)
    assert f.native_calls == before + 1, f"did not run natively: {f.explain(*args)}"
    return r


def test_try_zero_div():
    @cp.jit
    def f(x):
        try:
            return 10 // x
        except ZeroDivisionError:
            return -1
    assert native(f, 2) == 5
    assert native(f, 0) == -1


def test_try_index_key_value():
    @cp.jit
    def f(xs, d, k):
        total = 0
        try:
            total += xs[10]
        except IndexError:
            total += 1
        try:
            total += d[k]
        except KeyError:
            total += 2
        try:
            total += int("x")
        except (ValueError, TypeError):
            total += 4
        return total
    assert native(f, [1], {1: 5}, 9) == 1 + 2 + 4


def test_try_else_finally():
    @cp.jit
    def f(x):
        out = 0
        try:
            out = 10 // x
        except ZeroDivisionError:
            out = -1
        else:
            out += 100
        finally:
            out += 1000
        return out
    assert native(f, 2) == 1105
    assert native(f, 0) == 999


def test_try_in_loop_break_continue():
    @cp.jit
    def f(n):
        total = 0
        for i in range(n):
            try:
                if i == 3:
                    break
                total += 10 // (i - 1)
            except ZeroDivisionError:
                continue
        return total
    assert native(f, 10) == 0


def test_raise_and_catch_message():
    @cp.jit
    def f(x):
        try:
            if x < 0:
                raise ValueError("negative!")
            return x
        except ValueError as e:
            return len(str(e))
    assert native(f, 3) == 3
    assert native(f, -1) == 9


def test_reraise_uncaught():
    @cp.jit
    def f(x):
        try:
            return 1 // x
        except ZeroDivisionError:
            raise
    assert f(1) == 1
    with pytest.raises(ZeroDivisionError):
        f(0)


def test_nested_try():
    @cp.jit
    def f(x):
        try:
            try:
                return 1 // x
            except ZeroDivisionError:
                raise ValueError("inner")
        except ValueError:
            return 42
    assert native(f, 0) == 42
    assert native(f, 1) == 1


def test_finally_on_return():
    @cp.jit
    def f(xs):
        try:
            return len(xs)
        finally:
            xs.append(99)
    xs = [1, 2]
    assert native(f, xs) == 2
    assert xs == [1, 2, 99]


def test_except_generic_and_overflow():
    @cp.jit
    def f(x):
        try:
            return x * x
        except OverflowError:
            return -1
    assert native(f, 10) == 100
    assert native(f, 10 ** 10) == -1


def test_assert_caught():
    @cp.jit
    def f(x):
        try:
            assert x > 0, "must be positive"
            return x
        except AssertionError as e:
            return len(str(e))
    assert native(f, 5) == 5
    assert native(f, -1) == len("must be positive")
