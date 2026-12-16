"""Annotations-only eager verification + magic-constant probing.

Two limits closed here:
1. fn.compile()/eager=True with annotations but no sample_args used
   to accept the optimized candidate on proof guards alone.  Sample
   arguments are now synthesized from annotations/defaults and the
   full branch-aware differential verification runs.
2. probe_inputs could not reach magic-constant branches
   (``if x == 12345``).  Comparison constants are extracted from the
   AST and probes aim at them exactly, with neighbours.
"""
import ast

import pytest

import copperhead as cp
from copperhead.jit import _ann_to_type, _classify, _sample_for_type, \
    rust_available
from copperhead.optimizer import extract_magic_constants, probe_inputs

pytestmark = pytest.mark.skipif(not rust_available(),
                                reason="rustc not installed")


# -- synthesized samples -------------------------------------------------

@pytest.mark.parametrize("ann,expected_type", [
    (int, "int"), (float, "float"), (bool, "bool"), (str, "str"),
    (bytes, "bytes"), (list[int], "list[int]"),
    (list[float], "list[float]"), (list[str], "list[str]"),
    (dict[int, int], "dict[int,int]"), (dict[str, float], "dict[str,float]"),
    (tuple[int, float, bool], "tuple[int,float,bool]"),
    ("list[int]", "list[int]"), ("dict[str,int]", "dict[str,int]"),
    ("tuple[int,str]", "tuple[int,str]"),
])
def test_annotation_types_and_samples(ann, expected_type):
    t = _ann_to_type(ann)
    assert t == expected_type
    sample = _sample_for_type(t)
    assert sample is not None
    assert _classify(sample) == t


def test_synthesize_from_annotations_and_defaults():
    def f(a: int, b: float, c: bool, s: str, xs: list[int],
          d: dict[str, int], t: tuple[int, float], n=7, flag=False):
        return a

    jf = cp.jit(f)
    sample = jf._synthesize_sample_args()
    assert [type(v) for v in sample] == [
        int, float, bool, str, list, dict, tuple, int, bool]
    assert sample[7] == 7 and sample[8] is False  # defaults used
    assert jf._types_of(sample) is not None


def test_synthesize_default_type_mismatch_prefers_annotation():
    def f(n: int = "not an int"):
        return n

    jf = cp.jit(f)
    assert jf._synthesize_sample_args() == (3,)


def test_synthesize_missing_annotation_is_loud():
    def f(a, b: int):
        return b

    jf = cp.jit(f, optimize="forward", strict=True)
    with pytest.raises(cp.Unsupported, match="parameter\\(s\\) a"):
        jf.compile()
    with pytest.raises(cp.Unsupported, match="sample_args"):
        cp.jit(f, optimize="forward", strict=True, eager=True)


def branch_annotated(b: bool):
    x = 10
    if b:
        x = 20
    return x


def test_annotations_only_eager_verified():
    jf = cp.jit(branch_annotated, optimize="forward", strict=True,
                eager=True)
    assert len(jf._specs) == 1
    assert jf.native_calls == 0
    assert "differential check vs plain build: passed" in jf.explain(True)
    assert jf(True) == 20
    assert jf(False) == 10


def test_annotations_only_compile_method_verified():
    jf = cp.jit(branch_annotated, optimize="forward", strict=True)
    assert jf.compile() is jf
    assert "differential check vs plain build: passed" in jf.explain(True)
    assert jf(False) == 10


def test_annotations_only_eager_catches_broken_transform(monkeypatch):
    # The 1.2.0-class bug, injected: annotations-only eager compile
    # must catch it via synthesized-sample verification and roll the
    # transform back before any call.
    import copperhead.optimizer as opt

    original = opt._TRANSFORMS["const_propagation"]

    def broken(src):
        new, count, note = original(src)
        if "20i64" in new:
            return new.replace("20i64", "21i64"), count + 1, note
        return new, count, note

    monkeypatch.setitem(opt._TRANSFORMS, "const_propagation", broken)
    jf = cp.jit(branch_annotated, optimize="forward", strict=True,
                eager=True)
    assert jf.native_calls == 0
    assert "const_propagation" in jf._optimizer_report.dropped
    assert jf(True) == 20
    assert jf(False) == 10


def test_defaults_only_compile_verified():
    def f(n=5, flag=True):
        x = n
        if flag:
            x = n * 2
        return x

    jf = cp.jit(f, optimize="forward", strict=True)
    jf.compile()
    assert "differential check vs plain build: passed" in jf.explain(5, True)
    assert jf(5, True) == 10
    assert jf(5, False) == 5


# -- magic-constant probing ----------------------------------------------

def _tree(src):
    return ast.parse(src).body[0]


def test_magic_constants_extracted():
    tree = _tree(
        "def f(x, s, xs):\n"
        "    if x == 12345: return 1\n"
        "    if x + 1 < 100: return 2\n"
        "    if s == 'open-sesame': return 3\n"
        "    if xs[0] == 777: return 4\n"
        "    if x in (5, 6): return 5\n"
        "    return 0\n")
    found = extract_magic_constants(tree, ["x", "s", "xs"])
    assert found[0] == [12345, 99, 5, 6]
    assert found[1] == ["open-sesame"]
    assert found[2] == [(0, 777)]


def test_magic_probes_hit_exact_and_neighbours():
    tree = _tree(
        "def f(x, s, xs):\n"
        "    if x == 12345: return 1\n"
        "    if s == 'open-sesame': return 3\n"
        "    if xs[0] == 777: return 4\n"
        "    return 0\n")
    probes = probe_inputs((1, "hi", [1, 2]), tree=tree,
                          params=["x", "s", "xs"])
    assert (12345, "hi", [1, 2]) in probes
    assert (12344, "hi", [1, 2]) in probes
    assert (12346, "hi", [1, 2]) in probes
    assert (1, "open-sesame", [1, 2]) in probes
    assert (1, "hi", [777, 2]) in probes
    # Magic probes come first.
    assert probes[0][0] == 12345


def test_magic_probes_match_and_float_boundary():
    tree = _tree(
        "def f(x, y):\n"
        "    match x:\n"
        "        case 42: return 1\n"
        "        case 7 | 8: return 2\n"
        "        case _: pass\n"
        "    if y >= 2.5: return 3\n"
        "    return 0\n")
    probes = probe_inputs((1, 0.5), tree=tree, params=["x", "y"])
    assert (42, 0.5) in probes
    assert (7, 0.5) in probes and (8, 0.5) in probes
    assert any(p[1] == 2.5 for p in probes)


def test_magic_probe_caps():
    # 40 magic constants: magic probes capped at 16, total at 32.
    body = "\n".join(f"    if x == {1000 + i}: return {i}"
                     for i in range(40))
    tree = _tree(f"def f(x):\n{body}\n    return -1\n")
    probes = probe_inputs((1,), tree=tree, params=["x"])
    assert len(probes) <= 32
    magic = [p for p in probes if p[0] >= 999]
    assert len(magic) <= 16
    # Huge constants are probed exactly (full i64 range); the
    # verification timeout guards against loop-trip explosion.
    tree = _tree("def f(x):\n    if x == 999999999: return 1\n"
                 "    return 0\n")
    probes = probe_inputs((1,), tree=tree, params=["x"])
    assert (999999999,) in probes


def magic_fn(x):
    y = 1
    if x == 12345:
        y = 2
    return y


def test_magic_branch_correct_first_call():
    jf = cp.jit(magic_fn, optimize="forward", strict=True)
    assert jf(1) == 1
    assert jf(12345) == 2
    assert jf(12344) == 1


def test_magic_branch_broken_transform_rolled_back(monkeypatch):
    # Wrong only on the magic path: sample-only verification (x=1)
    # would accept it; magic probing must catch and roll it back.
    import copperhead.optimizer as opt

    original = opt._TRANSFORMS["const_propagation"]

    def broken(src):
        new, count, note = original(src)
        if "2i64" in new:
            return new.replace("2i64", "3i64"), count + 1, note
        return new, count, note

    monkeypatch.setitem(opt._TRANSFORMS, "const_propagation", broken)
    jf = cp.jit(magic_fn, optimize="forward", strict=True)
    assert jf(1) == 1
    assert "const_propagation" in jf._optimizer_report.dropped
    assert jf(12345) == 2
