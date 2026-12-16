"""All str methods, Unicode-exact, vs CPython."""
import warnings

import pytest

import copperhead as cp


def native(f, *args):
    before = f.native_calls
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        got = f(*args)
    assert f.native_calls == before + 1, f"did not run natively: {f.explain(*args)}"
    return got


def test_case_methods_unicode():
    @cp.jit
    def f(s):
        return (s.upper(), s.lower(), s.title(), s.capitalize(),
                s.swapcase(), s.casefold())
    for s in ["straße", "ΣΣΣ", "ΟΣΑ", "hello world", "ǳenana", "ﬁle",
              "İSTANBUL", "ǅabc def", "they're bill's", ""]:
        assert native(f, s) == (s.upper(), s.lower(), s.title(),
                                s.capitalize(), s.swapcase(), s.casefold())


def test_split_family():
    @cp.jit
    def f(s):
        return (s.split(), s.split(","), s.split(",", 1), s.rsplit(",", 1),
                s.split(None, 1), s.rsplit(None, 1), s.splitlines(),
                s.splitlines(True))
    for s in ["a,b,c", "  a  b\tc ", "a\nb\r\nc\rd", "", "x", ",,",
              "a\x0bb\x85c\u2028d"]:
        assert native(f, s) == (s.split(), s.split(","), s.split(",", 1),
                                s.rsplit(",", 1), s.split(None, 1),
                                s.rsplit(None, 1), s.splitlines(),
                                s.splitlines(True))


def test_join_strip_replace():
    @cp.jit
    def f(s, parts):
        return (",".join(parts), "-".join(s), s.strip(), s.strip("ab "),
                s.lstrip(), s.rstrip("c"), s.replace("a", "XY"),
                s.replace("a", "XY", 1), s.replace("", "-"))
    for s, parts in [("aabca", ["x", "y"]), ("  hi  ", [""]), ("", ["a"])]:
        assert native(f, s, parts) == (
            ",".join(parts), "-".join(s), s.strip(), s.strip("ab "),
            s.lstrip(), s.rstrip("c"), s.replace("a", "XY"),
            s.replace("a", "XY", 1), s.replace("", "-"))


def test_search_methods():
    @cp.jit
    def f(s):
        return (s.find("b"), s.rfind("b"), s.find("b", 2), s.find("z"),
                s.count("a"), s.count(""), s.startswith("ab"),
                s.startswith(("x", "ab")), s.endswith("c"),
                s.endswith(("x", "c"), 0, 3), s.index("b"), s.rindex("b"))
    for s in ["abcab", "b", "ab"]:
        assert native(f, s) == (
            s.find("b"), s.rfind("b"), s.find("b", 2), s.find("z"),
            s.count("a"), s.count(""), s.startswith("ab"),
            s.startswith(("x", "ab")), s.endswith("c"),
            s.endswith(("x", "c"), 0, 3), s.index("b"), s.rindex("b"))


def test_partition_removeprefix():
    @cp.jit
    def f(s):
        a, b, c = s.partition(",")
        d, e, g = s.rpartition(",")
        return (a, b, c, d, e, g, s.removeprefix("ab"), s.removesuffix("yz"))
    for s in ["ab,x,yz", "nope", "abyz"]:
        a, b, c = s.partition(",")
        d, e, g = s.rpartition(",")
        assert native(f, s) == (a, b, c, d, e, g,
                                s.removeprefix("ab"), s.removesuffix("yz"))


def test_pad_and_expandtabs():
    @cp.jit
    def f(s):
        return (s.center(9), s.center(10, "*"), s.ljust(8, "."),
                s.rjust(8), s.zfill(8), s.expandtabs(4), s.expandtabs())
    for s in ["hi", "-42", "+7", "a\tb\tc", "longer-than-width"]:
        assert native(f, s) == (s.center(9), s.center(10, "*"),
                                s.ljust(8, "."), s.rjust(8), s.zfill(8),
                                s.expandtabs(4), s.expandtabs())


def test_predicates():
    @cp.jit
    def f(s):
        return (s.isalpha(), s.isdigit(), s.isdecimal(), s.isnumeric(),
                s.isalnum(), s.isspace(), s.islower(), s.isupper(),
                s.istitle(), s.isidentifier(), s.isprintable(), s.isascii())
    for s in ["abc", "²", "½", "٣", "a1", " ", "ABC", "Title Case",
              "_x1", "a b", "héllo", "", "ǅabc", "\x00"]:
        assert native(f, s) == (
            s.isalpha(), s.isdigit(), s.isdecimal(), s.isnumeric(),
            s.isalnum(), s.isspace(), s.islower(), s.isupper(),
            s.istitle(), s.isidentifier(), s.isprintable(), s.isascii())


def test_format_and_fstring():
    @cp.jit
    def f(x, y, s):
        return ("{}-{:.2f}-{!r}".format(x, y, s),
                "{0:>6}|{1:^7}|{name}".format(x, s, name="bob"),
                f"{x:05d} {y:+.3e} {s!r:>10} {x:#x} {y:%}",
                format(y, ",.2f"), format(x, "_d"))
    for args in [(42, 3.14159, "hi"), (-7, 1234567.891, "a'b")]:
        x, y, s = args
        assert native(f, *args) == (
            "{}-{:.2f}-{!r}".format(x, y, s),
            "{0:>6}|{1:^7}|{name}".format(x, s, name="bob"),
            f"{x:05d} {y:+.3e} {s!r:>10} {x:#x} {y:%}",
            format(y, ",.2f"), format(x, "_d"))


def test_format_map_and_translate():
    @cp.jit
    def f(d, s):
        t = str.maketrans("abc", "xyz")
        return ("{a}-{b:03d}".format_map(d), s.translate(t),
                s.translate({97: None, 98: "BB"}))
    assert native(f, {"a": 1, "b": 2}, "abcab") == (
        "{a}-{b:03d}".format_map({"a": 1, "b": 2}),
        "abcab".translate(str.maketrans("abc", "xyz")),
        "abcab".translate({97: None, 98: "BB"}))


def test_encode_decode():
    @cp.jit
    def f(s):
        b = s.encode()
        return (b.decode(), s.encode("ascii", "replace"),
                s.encode("latin-1", "ignore"), len(b), b.hex())
    for s in ["héllo", "abc", "ß"]:
        b = s.encode()
        assert native(f, s) == (b.decode(), s.encode("ascii", "replace"),
                                s.encode("latin-1", "ignore"), len(b), b.hex())


def test_repr_str_builtins():
    @cp.jit
    def f(s, xs, d):
        return (repr(s), ascii(s), str(42), str(1.5), repr(xs), repr(d),
                str(True), repr(1e16), repr(0.1))
    for s in ["hi", "a'b", 'a"b', "héllo", "a\nb"]:
        assert native(f, s, [1, 2], {"a": 1}) == (
            repr(s), ascii(s), "42", "1.5", "[1, 2]", "{'a': 1}",
            "True", repr(1e16), repr(0.1))


def test_sorted_reversed_list():
    @cp.jit
    def f(xs, s):
        return (sorted(xs), sorted(xs, reverse=True), list(reversed(xs)),
                list(s), sorted(s))
    assert native(f, [3, 1, 2], "cba") == (
        [1, 2, 3], [3, 2, 1], [2, 1, 3], ["c", "b", "a"], ["a", "b", "c"])


def test_int_float_parse():
    @cp.jit
    def f(s):
        return (int(s), int("0x1f", 0), int("ff", 16), float("1_000.5"),
                float("inf"), int("  +42 "))
    assert native(f, "123") == (123, 31, 255, 1000.5, float("inf"), 42)


def test_chained_and_split_join_roundtrip():
    @cp.jit
    def f(s):
        words = s.strip().lower().split()
        total = 0
        for w in words:
            total += len(w)
        return ("-".join(words), total, words[0].upper())
    assert native(f, "  Hello Brave World ") == ("hello-brave-world", 15, "HELLO")
