"""Mutating arguments, dict return, local dicts, list/dict methods."""
import warnings

import pytest

import copperhead as cp


def native(f, *args):
    before = f.native_calls
    r = f(*args)
    assert f.native_calls == before + 1, f"did not run natively: {f.explain(*args)}"
    return r


def test_mutate_list_arg():
    @cp.jit
    def f(xs):
        xs.append(4)
        xs[0] = 99
        xs.extend([5, 6])
        xs.insert(1, 7)
        return len(xs)
    xs = [1, 2, 3]
    assert native(f, xs) == 7
    assert xs == [99, 7, 2, 3, 4, 5, 6]


def test_mutate_list_methods():
    @cp.jit
    def f(xs):
        xs.sort(reverse=True)
        a = xs.pop()
        xs.remove(3)
        xs.reverse()
        xs.append(5)
        del xs[0]
        return a + xs[0] + len(xs)
    xs = [3, 1, 2]
    assert native(f, xs) == 1 + 5 + 1
    assert xs == [5]


def test_slice_assignment():
    @cp.jit
    def f(xs):
        xs[1:3] = [9, 8, 7]
        xs[::2] = [0, 0, 0]
        return len(xs)
    xs = [1, 2, 3, 4]
    assert native(f, xs) == 5
    assert xs == [0, 9, 0, 7, 0]


def test_mutate_dict_arg():
    @cp.jit
    def f(d):
        d[3] = 30
        d[1] = 11
        x = d.pop(2)
        y = d.setdefault(4, 40)
        del d[3]
        return x + y + len(d)
    d = {1: 1, 2: 2}
    assert native(f, d) == 2 + 40 + 2
    assert d == {1: 11, 4: 40}
    assert list(d) == [1, 4]


def test_return_dict():
    @cp.jit
    def f(n):
        d: dict[int, int] = {}
        for i in range(n):
            d[i] = i * i
        return d
    assert native(f, 4) == {0: 0, 1: 1, 2: 4, 3: 9}


def test_return_dict_str_keys():
    @cp.jit
    def f(s):
        return {"len": len(s), "first": ord(s[0])}
    assert native(f, "abc") == {"len": 3, "first": 97}


def test_local_dict_ops():
    @cp.jit
    def f(n):
        d = {1: 10, 2: 20}
        d.update({3: 30})
        total = 0
        for k, v in d.items():
            total += k * v
        return total + d.get(9, 5)
    assert native(f, 0) == 1 * 10 + 2 * 20 + 3 * 30 + 5


def test_mutation_exception_restores_then_python():
    @cp.jit
    def f(xs):
        xs.append(99)
        return xs[100]
    xs = [1, 2]
    with pytest.raises(IndexError):
        f(xs)
    # Python re-run applied the append exactly once.
    assert xs == [1, 2, 99]


def test_same_container_twice_runs_python():
    @cp.jit
    def f(a, b):
        a.append(1)
        return len(b)
    xs = [1]
    assert f(xs, xs) == 2
    assert xs == [1, 1]


def test_list_index_count_copy():
    @cp.jit
    def f(xs):
        ys = xs.copy()
        ys.append(2)
        return xs.index(2) + xs.count(2) + len(ys)
    assert native(f, [2, 2, 3]) == 0 + 2 + 4


def test_augassign_list_dict():
    @cp.jit
    def f(xs, d):
        xs += [4, 5]
        xs *= 2
        d |= {9: 9}
        return len(xs) + len(d)
    xs, d = [1], {1: 1}
    assert native(f, xs, d) == 6 + 2
    assert xs == [1, 4, 5, 1, 4, 5]
    assert d == {1: 1, 9: 9}


def test_comprehensions():
    @cp.jit
    def f(xs):
        ys = [x * x for x in xs if x > 1]
        return sum(ys) + len(ys)
    assert native(f, [1, 2, 3]) == 13 + 2


def test_dict_comprehension():
    @cp.jit
    def f(n):
        d = {i: i + 1 for i in range(n)}
        return d[2] + len(d)
    assert native(f, 4) == 3 + 4
