"""Strings and dicts: exact CPython semantics, native path asserted."""
import math

import pytest

import copperhead as cp


def check(jf, py, *args):
    before = jf.native_calls
    got = jf(*args)
    want = py(*args)
    assert got == want and type(got) is type(want), (got, want)
    assert jf.native_calls == before + 1, "did not run natively"
    return got


# ---------------------------------------------------------------- strings
@cp.jit
def count_vowels(s):
    n = 0
    for c in s:
        if c == "a" or c == "e" or c == "i" or c == "o" or c == "u":
            n += 1
    return n


def _count_vowels(s):
    n = 0
    for c in s:
        if c == "a" or c == "e" or c == "i" or c == "o" or c == "u":
            n += 1
    return n


def test_str_iterate_compare():
    for s in ["banana", "", "xyz", "aeiou", "héllo wörld", "日本語abc", "a\U0001f600e"]:
        check(count_vowels, _count_vowels, s)


@cp.jit
def str_ops(s, t):
    n = len(s) * 100 + len(t)
    if s < t:
        n += 1
    if s == t:
        n += 2
    if s >= t:
        n += 4
    if "ell" in s:
        n += 8
    if "" in s:
        n += 16
    if s:
        n += ord(s[0]) + ord(s[-1])
    return n


def _str_ops(s, t):
    n = len(s) * 100 + len(t)
    if s < t:
        n += 1
    if s == t:
        n += 2
    if s >= t:
        n += 4
    if "ell" in s:
        n += 8
    if "" in s:
        n += 16
    if s:
        n += ord(s[0]) + ord(s[-1])
    return n


def test_str_ops():
    for a, b in [("hello", "hellp"), ("", ""), ("abc", "abc"), ("é", "z"),
                 ("\U0001f600", "\uffff"), ("hello", "hello!"), ("", "x")]:
        check(str_ops, _str_ops, a, b)


@cp.jit
def slice_sum(s):
    total = 0
    for c in s[1:-1:2]:
        total += ord(c)
    total += len(s[::-1]) + len(s[10:20]) + len(s[-100:100])
    if s[0:2] == "ab":
        total += 1000
    return total


def _slice_sum(s):
    total = 0
    for c in s[1:-1:2]:
        total += ord(c)
    total += len(s[::-1]) + len(s[10:20]) + len(s[-100:100])
    if s[0:2] == "ab":
        total += 1000
    return total


def test_str_slicing():
    for s in ["abcdef", "", "a", "ab", "héllo", "0123456789"]:
        check(slice_sum, _slice_sum, s)


@cp.jit
def str_build(s):
    t = s + "!" + s[0:1]
    u = t * 2
    return len(u) + u.count("a") + u.find("!") + (1 if u.startswith(s) else 0) \
        + (2 if u.endswith("!a") else 0)


def _str_build(s):
    t = s + "!" + s[0:1]
    u = t * 2
    return len(u) + u.count("a") + u.find("!") + (1 if u.startswith(s) else 0) \
        + (2 if u.endswith("!a") else 0)


def test_str_concat_repeat_methods():
    for s in ["banana", "a", "xyz"]:
        check(str_build, _str_build, s)


@cp.jit
def char_ops(s):
    lo = min(s)
    hi = max(s)
    return ord(hi) - ord(lo) + ord(chr(65)) + (1 if chr(97) == "a" else 0)


def _char_ops(s):
    lo = min(s)
    hi = max(s)
    return ord(hi) - ord(lo) + ord(chr(65)) + (1 if chr(97) == "a" else 0)


def test_char_minmax_ord_chr():
    for s in ["banana", "z", "aZ9"]:
        check(char_ops, _char_ops, s)


@cp.jit
def idx(s, i):
    return ord(s[i])


def test_str_index_error_reruns():
    check(idx, lambda s, i: ord(s[i]), "abc", -1)
    with pytest.raises(IndexError):
        idx("abc", 5)
    with pytest.raises(IndexError):
        idx("", 0)


@cp.jit
def enum_str(s):
    total = 0
    for i, c in enumerate(s):
        total += i * ord(c)
    return total


def test_enumerate_str():
    check(enum_str, lambda s: sum(i * ord(c) for i, c in enumerate(s)), "abcd")


def test_str_return_native():
    @cp.jit
    def ident(s):
        return s
    assert ident("hi") == "hi"
    assert ident.native_calls == 1


# ------------------------------------------------------------------ dicts
@cp.jit
def ilookup(d, k):
    return d[k] * 2 + len(d)


def test_dict_int_lookup():
    d = {3: 10, 4: 20, -1: 7}
    check(ilookup, lambda d, k: d[k] * 2 + len(d), d, 4)
    check(ilookup, lambda d, k: d[k] * 2 + len(d), d, -1)
    with pytest.raises(KeyError):
        ilookup(d, 99)


@cp.jit
def slookup(d, k):
    return d.get(k, -1) + len(d) + (100 if k in d else 0) + (10 if "zz" in d else 0)


def _slookup(d, k):
    return d.get(k, -1) + len(d) + (100 if k in d else 0) + (10 if "zz" in d else 0)


def test_dict_str_get_contains():
    d = {"a": 5, "b": 2, "héllo": 9}
    for k in ["a", "b", "héllo", "missing", ""]:
        check(slookup, _slookup, d, k)


@cp.jit
def dict_sum(d):
    total = 0
    for k, v in d.items():
        total += k * v
    for k in d:
        total += k
    for v in d.values():
        total += v
    return total


def _dict_sum(d):
    total = 0
    for k, v in d.items():
        total += k * v
    for k in d:
        total += k
    for v in d.values():
        total += v
    return total


def test_dict_iteration_order():
    check(dict_sum, _dict_sum, {5: 1, 1: 2, 9: 3})


@cp.jit
def dict_str_keys(d):
    total = 0
    for k in d.keys():
        total += len(k)
    for k, v in d.items():
        total += len(k) * v
    return total


def _dict_str_keys(d):
    total = 0
    for k in d.keys():
        total += len(k)
    for k, v in d.items():
        total += len(k) * v
    return total


def test_dict_str_key_iteration():
    check(dict_str_keys, _dict_str_keys, {"ab": 2, "c": 3, "héllo": 1})


@cp.jit
def fvals(d, k):
    return d.get(k, 0.5) + d[1]


def test_dict_float_values_nan():
    d = {1: float("nan"), 2: 1.5}
    before = fvals.native_calls
    assert math.isnan(fvals(d, 2))
    assert fvals.native_calls == before + 1
    check(fvals, lambda d, k: d.get(k, 0.5) + d[1], {1: 2.0, 2: 1.5}, 9)


@cp.jit
def key_kinds(d):
    n = 0
    if 1.0 in d:
        n += 1
    if True in d:
        n += 2
    if 1.5 in d:
        n += 4
    return n + d[1.0] + d[True]


def test_dict_int_key_float_bool_needle():
    check(key_kinds, lambda d: (1 if 1.0 in d else 0) + (2 if True in d else 0)
          + (4 if 1.5 in d else 0) + d[1.0] + d[True], {1: 10, 2: 20})


def test_dict_empty_and_mutation_fall_back():
    @cp.jit
    def getlen(d):
        return len(d)
    assert getlen({}) == 0
    assert getlen.native_calls == 0  # empty dict: types unknowable

    @cp.jit
    def mutate(d):
        d[1] = 5
        return len(d)
    d = {1: 1}
    with pytest.warns(cp.CopperheadWarning):
        assert mutate(d) == 1
    assert d == {1: 5}
    assert mutate.native_calls == 0


@cp.jit
def helper_str(s):
    return len(s) * 3


@cp.jit
def helper_dict(d):
    return d.get("x", 0)


@cp.jit
def uses_helpers(s, d):
    return helper_str(s + "!") + helper_dict(d)


def test_callee_str_dict_args():
    check(uses_helpers, lambda s, d: len(s + "!") * 3 + d.get("x", 0),
          "abcd", {"x": 7})


@cp.jit
def chain_cmp(s):
    return 1 if "a" < s < "c" else 0


@cp.jit
def aug_str(s):
    s += "!"
    s *= 2
    return len(s)


def test_chain_and_augassign():
    check(chain_cmp, lambda s: 1 if "a" < s < "c" else 0, "b")
    check(chain_cmp, lambda s: 1 if "a" < s < "c" else 0, "z")
    check(aug_str, lambda s: len((s + "!") * 2), "ab")


# ── Large dicts: hash-index path (>64 entries) ──────────────────────────────
@cp.jit
def big_total(d, ks):
    s = 0
    for k in ks:
        s += d[k]
    return s


@cp.jit
def big_probe(d, k):
    return d.get(k, -1)


@cp.jit
def big_has(d, k):
    return k in d


@cp.jit
def big_has_f(d, k):
    return k in d


@cp.jit
def big_str_total(d, n):
    s = 0
    for i in range(n):
        s += d.get("key9999", 0)
        s += d.get("missing", 1)
    return s


def test_large_dict_hash_path():
    d = {i * 7 % 100003: i for i in range(10000)}
    ks = [k for k in ((i * 13) % 100003 for i in range(20000)) if k in d]
    assert big_total(d, ks) == sum(d[k] for k in ks)
    assert big_probe(d, 7) == d[7]
    assert big_probe(d, 999999) == -1
    assert big_has(d, 7) is True
    assert big_has(d, 999999) is False
    # float/bool needles still hit int keys exactly on the hash path
    assert big_has_f(d, 7.0) is True
    assert big_has_f(d, 7.5) is False
    assert big_has_f(d, float("nan")) is False
    # threshold boundary: 64 (linear) and 65 (hash) agree
    for n in (64, 65, 66):
        dd = {i: i * 2 for i in range(n)}
        assert big_total(dd, list(range(n))) == sum(dd.values())
        assert big_probe(dd, n + 5) == -1


def test_large_str_dict_hash_path():
    d = {f"key{i}": i for i in range(10000)}
    assert big_str_total(d, 100) == 100 * (9999 + 1)
    dd = {f"k{i}": i for i in range(65)}
    assert big_str_total({**dd, "key9999": 5}, 3) == 3 * (5 + 1)
