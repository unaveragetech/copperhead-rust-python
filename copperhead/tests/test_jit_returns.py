"""Returning str / list[int] / list[float] from compiled functions."""
import copperhead as cp
import pytest

pytestmark = pytest.mark.skipif(not cp.rust_available(), reason="no rustc")


def native(f, *args):
    before = f.native_calls
    r = f(*args)
    assert f.native_calls == before + 1, f"did not run natively: {f.explain(*args)}"
    return r


@cp.jit
def greet(name):
    return "hello " + name + "!"


@cp.jit
def shout(s):
    out = ""
    for c in s:
        out += c
        out += c
    return out


@cp.jit
def empty_str(n):
    if n > 0:
        return "x" * n
    return ""


@cp.jit
def first_char(s):
    return s[0]


@cp.jit
def squares(n):
    out: list[int] = []
    for i in range(n):
        out.append(i * i)
    return out


@cp.jit
def halves(xs):
    out: list[float] = []
    for x in xs:
        out.append(x / 2.0)
    return out


@cp.jit
def tail(xs):
    return xs[1:]


@cp.jit
def doubled(xs):
    return xs + xs


@cp.jit
def repeated(xs, n):
    return xs * n


@cp.jit
def identity_list(xs):
    return xs


@cp.jit
def literal(n):
    if n > 0:
        return [1, 2, 3]
    return [0] * 2


def test_return_str():
    assert native(greet, "world") == "hello world!"
    assert native(greet, "") == "hello !"
    assert native(shout, "ab") == "aabb"
    assert native(empty_str, 3) == "xxx"
    assert native(empty_str, 0) == ""


def test_return_str_unicode_and_surrogates():
    assert native(greet, "héllo 🌍") == "hello héllo 🌍!"
    assert native(shout, "é🌍") == "éé🌍🌍"
    lone = "a\ud800b"
    assert native(greet, lone) == "hello " + lone + "!"
    assert native(first_char, "🌍x") == "🌍"


def test_return_list():
    assert native(squares, 5) == [0, 1, 4, 9, 16]
    assert native(squares, 0) == []
    assert native(halves, [1.0, 2.0]) == [0.5, 1.0]
    assert native(tail, [1, 2, 3]) == [2, 3]
    assert native(doubled, [1, 2]) == [1, 2, 1, 2]
    assert native(repeated, [7], 3) == [7, 7, 7]
    assert native(repeated, [7], 0) == []
    assert native(literal, 1) == [1, 2, 3]
    assert native(literal, 0) == [0, 0]


def test_returned_list_is_independent_copy():
    src = [1, 2, 3]
    out = native(identity_list, src)
    assert out == src and out is not src
    out.append(99)
    assert src == [1, 2, 3]
    again = native(identity_list, src)
    assert again == [1, 2, 3]


def test_large_and_repeated_calls():
    big = native(squares, 100000)
    assert len(big) == 100000 and big[-1] == 99999 * 99999
    for _ in range(200):
        assert native(greet, "x" * 500) == "hello " + "x" * 500 + "!"
        assert native(squares, 50)[-1] == 2401


def test_callee_returning_list_and_str():
    @cp.jit
    def make(n):
        out: list[int] = []
        for i in range(n):
            out.append(i)
        return out

    @cp.jit
    def total(n):
        xs = make(n)
        return sum(xs)

    @cp.jit
    def wrap(s):
        return greet(s) + "?"

    assert native(total, 10) == 45
    assert native(wrap, "hi") == "hello hi!?"


def test_recursive_str_return():
    @cp.jit
    def stars(n) -> str:
        if n <= 0:
            return ""
        return "*" + stars(n - 1)

    assert native(stars, 5) == "*****"
