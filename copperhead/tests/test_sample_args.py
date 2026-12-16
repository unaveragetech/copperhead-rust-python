"""Sample-argument eager compilation tests.

Eager compilation with sample_args must run the same branch-aware
differential verification as the first-call path, so an alternate-path
optimizer bug cannot slip through just because compilation happened at
decoration time.  The branch case below is the 1.2.0 dead-store bug:
sampled with True, it must still answer correctly for False.
"""
import random

import pytest

import copperhead as cp
from copperhead.jit import rust_available

pytestmark = pytest.mark.skipif(not rust_available(),
                                reason="rustc not installed")


def branch(b):
    x = 10
    if b:
        x = 20
    return x


@pytest.mark.parametrize("level", [1, 2, 3, 4, 5, "forward"])
def test_sample_args_eager_branch_all_levels(level):
    jf = cp.jit(branch, optimize=level, strict=True, sample_args=(True,))
    # Compiled at decoration time, before any call.
    assert len(jf._specs) == 1
    assert jf.native_calls == 0
    assert jf(True) == 20
    assert jf(False) == 10  # the path the sample did not take
    assert "differential check vs plain build: passed" in jf.explain(True)


def test_sample_args_plain_jit_eager():
    def add(a, b):
        return a + b * 2

    jf = cp.jit(add, strict=True, sample_args=(3, 4))
    assert len(jf._specs) == 1
    assert jf(3, 4) == 11
    assert jf.native_calls == 1


def test_compile_method_with_sample_args():
    jf = cp.jit(branch, optimize="forward", strict=True)
    assert len(jf._specs) == 0
    assert jf.compile((True,)) is jf
    assert len(jf._specs) == 1
    assert jf(False) == 10
    assert jf(True) == 20


def test_compile_method_reuses_decorator_sample_args():
    jf = cp.jit(branch, optimize="forward", strict=True,
                sample_args=(False,))
    assert jf.compile() is jf
    assert jf(True) == 20
    assert jf(False) == 10


def test_compile_method_annotations_without_sample():
    def add(a: int, b: int):
        return a + b

    jf = cp.jit(add, strict=True)
    assert jf.compile() is jf
    assert jf(2, 3) == 5


def test_compile_method_no_sample_no_annotations_raises():
    jf = cp.jit(branch, strict=True)
    with pytest.raises(cp.Unsupported):
        jf.compile()


def test_sample_args_wrong_arity_raises():
    with pytest.raises(TypeError):
        cp.jit(branch, sample_args=(True, False))
    with pytest.raises(TypeError):
        cp.jit(branch, sample_args=())
    jf = cp.jit(branch)
    with pytest.raises(TypeError):
        jf.compile((True, True))


def test_sample_args_not_a_tuple_raises():
    with pytest.raises(TypeError):
        cp.jit(branch, sample_args=True)
    with pytest.raises(TypeError):
        cp.jit(branch, sample_args=[True])


def test_sample_args_unsupported_type_raises():
    with pytest.raises(cp.Unsupported):
        cp.jit(branch, sample_args=(object(),))


def test_cp_compile_sample_args():
    jf = cp.compile(optimize="forward", strict=True,
                    sample_args=(True,))(branch)
    assert len(jf._specs) == 1
    assert jf(False) == 10
    assert jf(True) == 20


def test_sample_args_verification_failure_rolls_back(monkeypatch):
    # Broken transform injected: eager verification at decoration time
    # must catch it, roll back only that transform, and name it in
    # explain() -- before any call is made.
    import copperhead.optimizer as opt

    original = opt._TRANSFORMS["const_propagation"]

    def broken(src):
        new, count, note = original(src)
        if "20i64" in new:
            return new.replace("20i64", "21i64"), count + 1, note
        return new, count, note

    monkeypatch.setitem(opt._TRANSFORMS, "const_propagation", broken)
    jf = cp.jit(branch, optimize="forward", strict=True,
                sample_args=(True,))
    assert jf.native_calls == 0
    report = jf._optimizer_report
    assert report.verified is True
    assert "const_propagation" in report.dropped
    assert "rolled back" in jf.explain(True)
    assert jf(True) == 20
    assert jf(False) == 10


def test_sample_containers_not_mutated_by_eager_compile():
    def bump(xs):
        xs[0] += 1
        return xs[0]

    sample = [41]
    jf = cp.jit(bump, optimize="forward", strict=True,
                sample_args=(sample,))
    assert sample == [41]
    data = [1]
    assert jf(data) == 2
    assert data == [2]


def test_sample_args_branchy_differential_fuzz():
    def classify(n, flag):
        total = 0
        for i in range(n):
            if flag and i % 3 == 0:
                total += i * 2
            elif i % 2 == 0:
                total -= i
            else:
                total += 1
        if total > 100:
            total = 100
        return total

    jf = cp.jit(classify, optimize="forward", strict=True,
                sample_args=(10, True))
    rng = random.Random(20261216)
    for _ in range(60):
        n = rng.randint(0, 40)
        flag = rng.random() < 0.5
        assert jf(n, flag) == classify(n, flag)
