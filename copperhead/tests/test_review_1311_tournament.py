"""1.3.11 tournament review fixes.

- Fail closed when the reference (python) candidate raises or
  reports failure: no native winner, natives not even run, table
  all None.
- Explicit CandidateOutcome protocol: a plain (False, x) return is
  a legitimate result, not a failure heuristic.
- Signed zero is strict (-0.0 != 0.0) for float and NumPy float
  scalars/arrays, nested and in dict keys; NaN matches NaN.
- Nested identity-graph comparison: shared subobjects / argument
  identity / dict order / cycles must match graph isomorphism.
- readonly_indices: shared arguments are not deep-copied per rep
  (default still copies everything); benchmark() stays compatible.
"""
import math

import pytest

from copperhead.autotuner import (CandidateOutcome, _outcome_match,
                                  _state_match, benchmark,
                                  safe_deepcopy_args, tournament)

np = pytest.importorskip("numpy")


# -- fail closed on reference failure --------------------------------

def test_reference_exception_no_native_winner_or_run():
    calls = []

    def py(a):
        raise ValueError("boom")

    def native(a):
        calls.append("native")
        return 42

    winner, table = tournament(
        {"native": native, "python": py}, [1], reps=3)
    assert winner == "python"
    assert table == {"native": None, "python": None}
    assert calls == []  # natives are not even run unverified


def test_reference_wrapper_failure_fails_closed():
    calls = []
    winner, table = tournament(
        {"native": lambda a: calls.append(1) or 42,
         "python": lambda a: CandidateOutcome.failure("declined")},
        [1], reps=3)
    assert winner == "python"
    assert table == {"native": None, "python": None}
    assert calls == []


def test_no_reference_all_fail_falls_back_to_first():
    def boom(a):
        raise RuntimeError("nope")

    winner, table = tournament(
        {"a": boom, "b": boom}, [1], reps=2)
    assert winner == "a"
    assert table == {"a": None, "b": None}


def test_all_fail_with_reference_falls_back_to_reference():
    # Reference capture succeeds, then every rep fails: the
    # fallback winner is the reference, not the first-listed
    # native.
    state = {"n": 0}

    def py(a):
        state["n"] += 1
        if state["n"] == 1:
            return 42
        raise RuntimeError("flaky")

    def native(a):
        raise RuntimeError("nope")

    winner, table = tournament(
        {"native": native, "python": py}, [1], reps=2)
    assert winner == "python"
    assert table == {"native": None, "python": None}


# -- explicit CandidateOutcome, no (False, x) heuristic ---------------

def test_plain_false_tuple_is_legitimate_result():
    def py(a):
        return (False, a[0])

    def native(a):
        return (False, a[0])

    winner, table = tournament(
        {"native": native, "python": py}, [7], reps=3)
    assert table["native"] is not None
    assert table["python"] is not None
    assert winner in ("native", "python")


def test_plain_false_tuple_wrong_value_still_disqualifies():
    winner, table = tournament(
        {"native": lambda a: (False, 999),
         "python": lambda a: (False, 7)},
        [7], reps=2)
    assert winner == "python"
    assert table["native"] is None


def test_wrapper_failure_disqualifies_however_fast():
    winner, table = tournament(
        {"native": lambda a: CandidateOutcome.failure("declined"),
         "python": lambda a: 42},
        [1], reps=2)
    assert winner == "python"
    assert table["native"] is None
    assert table["python"] is not None


def test_wrapper_success_unwraps_false_tuple():
    winner, table = tournament(
        {"native": lambda a: CandidateOutcome.success((False, 7)),
         "python": lambda a: (False, 7)},
        [1], reps=2)
    assert table["native"] is not None


def test_wrapper_success_can_wrap_outcome_value():
    # A genuine CandidateOutcome result must be wrapped to be a
    # value; unwrapped it is protocol.  Both sides agree here.
    inner = CandidateOutcome(True, 5)
    winner, table = tournament(
        {"native": lambda a: CandidateOutcome.success(inner),
         "python": lambda a: CandidateOutcome.success(inner)},
        [1], reps=2)
    assert table["native"] is not None


def test_benchmark_plain_false_tuple_is_success():
    assert benchmark(lambda a: (False, "x"), [1], reps=2) is not None


def test_benchmark_wrapper_failure_and_success():
    assert benchmark(
        lambda a: CandidateOutcome.failure("no"), [1],
        reps=2) is None
    assert benchmark(
        lambda a: CandidateOutcome.success((False, "x")), [1],
        reps=2) is not None
    assert benchmark(lambda a: 1 / 0, [1], reps=2) is None


# -- signed zero strict, NaN matches ----------------------------------

def test_signed_zero_float_state_match():
    assert not _state_match(-0.0, 0.0)
    assert not _state_match(0.0, -0.0)
    assert _state_match(-0.0, -0.0)
    assert _state_match(0.0, 0.0)
    assert _state_match(float("nan"), float("nan"))
    assert not _state_match(-float("nan"), float("nan"))  # NaN sign strict (1.3.12)
    assert not _state_match(float("nan"), 0.0)
    assert not _state_match([-0.0], [0.0])
    assert _state_match([float("nan")], [float("nan")])
    assert not _state_match({"x": -0.0}, {"x": 0.0})
    assert not _state_match({-0.0: 1}, {0.0: 1})
    assert _state_match({float("nan"): 1}, {float("nan"): 1})
    assert _state_match(complex(-0.0, 0.0), complex(-0.0, 0.0))
    assert not _state_match(complex(-0.0, 0.0), complex(0.0, 0.0))


def test_signed_zero_numpy_scalar_and_array():
    assert not _state_match(np.float64(-0.0), np.float64(0.0))
    assert _state_match(np.float64(-0.0), np.float64(-0.0))
    assert not _state_match(np.float32(-0.0), np.float32(0.0))
    assert _state_match(np.float64("nan"), np.float64("nan"))
    assert not _state_match(np.array([-0.0, 1.0]),
                            np.array([0.0, 1.0]))
    assert _state_match(np.array([-0.0, np.nan]),
                        np.array([-0.0, np.nan]))
    assert not _state_match(np.array([complex(-0.0, 0.0)]),
                            np.array([complex(0.0, 0.0)]))
    # Exact types still required across the scalar boundary.
    assert not _state_match(np.float64(0.0), 0.0)
    assert not _state_match(2, 2.0)
    assert not _state_match(True, 1)


def test_signed_zero_tournament_disqualifies():
    winner, table = tournament(
        {"native": lambda a: 0.0, "python": lambda a: -0.0},
        [1], reps=2)
    assert winner == "python"
    assert table["native"] is None

    winner, table = tournament(
        {"native": lambda a: -0.0, "python": lambda a: -0.0},
        [1], reps=2)
    assert table["native"] is not None


def test_signed_zero_mutation_disqualifies():
    def py(a):
        a[0][0] = -0.0
        return 1

    def bad(a):
        a[0][0] = 0.0
        return 1

    winner, table = tournament(
        {"bad": bad, "python": py}, [[1.0]], reps=2)
    assert winner == "python"
    assert table["bad"] is None


def test_nan_result_matches_in_tournament():
    winner, table = tournament(
        {"native": lambda a: float("nan"),
         "python": lambda a: float("nan")},
        [1], reps=2)
    assert table["native"] is not None


# -- nested identity graph ---------------------------------------------

def test_shared_subobject_must_stay_shared():
    def py(a):
        return [a[0], a[0]]

    def bad(a):
        return [[1], [1]]  # equal values, sharing lost

    def good(a):
        return [a[0], a[0]]

    winner, table = tournament(
        {"bad": bad, "good": good, "python": py}, [[1]], reps=2)
    assert table["bad"] is None
    assert table["good"] is not None


def test_distinct_subobjects_must_stay_distinct():
    def py(a):
        return [[1], [1]]

    def bad(a):
        shared = [1]
        return [shared, shared]  # sharing invented

    winner, table = tournament(
        {"bad": bad, "python": py}, [0], reps=2)
    assert winner == "python"
    assert table["bad"] is None


def test_nested_argument_identity():
    def py(a):
        return {"wrapped": [a[1]]}

    def bad(a):
        return {"wrapped": [[2]]}  # copy, not the argument

    def good(a):
        return {"wrapped": [a[1]]}

    winner, table = tournament(
        {"bad": bad, "good": good, "python": py},
        [[1], [2]], reps=2)
    assert table["bad"] is None
    assert table["good"] is not None


def test_dict_order_and_key_types():
    assert not _state_match({"a": 1, "b": 2}, {"b": 2, "a": 1})
    assert _state_match({"a": 1, "b": 2}, {"a": 1, "b": 2})
    assert not _state_match({1: "x"}, {True: "x"})
    assert not _state_match({1: "x"}, {1.0: "x"})

    def py(a):
        return {"a": 1, "b": 2}

    def bad(a):
        return {"b": 2, "a": 1}

    winner, table = tournament(
        {"bad": bad, "python": py}, [0], reps=2)
    assert winner == "python"
    assert table["bad"] is None


def test_tuple_dict_key_identity():
    # A tuple key that *is* an argument must be the corresponding
    # argument on the candidate side, not an equal fresh tuple.
    def py(a):
        return {a[0]: 1}

    def bad(a):
        return {tuple([1, 2]): 1}  # fresh tuple, not the argument

    def good(a):
        return {a[0]: 1}

    winner, table = tournament(
        {"bad": bad, "good": good, "python": py},
        [tuple([1, 2])], reps=2)
    assert table["bad"] is None
    assert table["good"] is not None


def test_cycles_match_and_mismatch():
    def py(a):
        a[0].append(a[0])
        return a[0]

    def good(a):
        a[0].append(a[0])
        return a[0]

    def bad(a):
        a[0].append([1])  # acyclic lookalike
        return a[0]

    winner, table = tournament(
        {"bad": bad, "good": good, "python": py}, [[1]], reps=2)
    assert table["bad"] is None
    assert table["good"] is not None


def test_cycle_shape_isomorphism_direct():
    # Self-loop vs two-node cycle: values look alike, graph differs.
    exp = [1]
    exp.append(exp)
    act_a = [1]
    act_b = [1, act_a]
    act_a.append(act_b)
    assert not _outcome_match(exp, [], act_a, [])
    # Same self-loop shape matches; result-is-arg aliasing too.
    exp2 = [1]
    exp2.append(exp2)
    act2 = [1]
    act2.append(act2)
    assert _outcome_match(exp2, [exp2], act2, [act2])
    assert not _outcome_match(exp2, [exp2], act2, [[1, act2]])


def test_identical_shared_container_nested_identity():
    # The result is literally the same (shared readonly) container
    # on both sides, but the argument must still be its nested
    # subobject, not an equal copy.
    sub = [1]
    shared = {"k": sub}
    assert _outcome_match(shared, [sub], shared, [sub])
    assert not _outcome_match(shared, [sub], shared, [[1]])
    big_shared = [[1]] + list(range(200))
    assert _outcome_match(big_shared, [big_shared[0]],
                          big_shared, [big_shared[0]])
    assert not _outcome_match(big_shared, [big_shared[0]],
                              big_shared, [[1]])


def test_deep_nesting_beyond_old_depth_cap():
    def nest(depth, leaf):
        out = leaf
        for _ in range(depth):
            out = [out]
        return out

    assert _state_match(nest(50, -0.0), nest(50, -0.0))
    assert not _state_match(nest(50, -0.0), nest(50, 0.0))


def test_ndarray_view_sharing_preserved():
    def py(a):
        return a[0][::2]

    def bad(a):
        return a[0][::2].copy()  # same values, buffer detached

    def good(a):
        return a[0][::2]

    winner, table = tournament(
        {"bad": bad, "good": good, "python": py},
        [np.arange(6.0)], reps=2)
    assert table["bad"] is None
    assert table["good"] is not None


def test_result_is_argument_identity():
    def py(a):
        return a[0]

    def bad(a):
        return list(a[0])

    winner, table = tournament(
        {"bad": bad, "python": py}, [[1, 2]], reps=2)
    assert winner == "python"
    assert table["bad"] is None


# -- readonly_indices sharing ------------------------------------------

def test_readonly_shared_in_tournament_mutable_copied():
    big = list(range(1000))
    seen_big, seen_mut = [], []

    def record(name):
        def cand(a):
            seen_big.append(a[0])
            seen_mut.append(a[1])
            a[1][0] = 99
            return a[0][0] + a[1][0]
        return cand

    mutable = [1]
    winner, table = tournament(
        {"native": record("native"), "python": record("python")},
        [big, mutable], reps=3, readonly_indices=(0,))
    assert table["native"] is not None
    assert table["python"] is not None
    # Every capture/rep saw the original readonly object itself...
    assert seen_big and all(x is big for x in seen_big)
    # ...while the mutable argument was a fresh copy each time
    # and the caller's objects were never mutated.
    assert all(x is not mutable for x in seen_mut)
    assert len({id(x) for x in seen_mut}) == len(seen_mut)
    assert mutable == [1]
    assert big == list(range(1000))


def test_default_copies_everything():
    big = [1, 2, 3]
    seen = []

    def cand(a):
        seen.append(a[0])
        return a[0][0]

    tournament({"native": cand, "python": cand}, [big], reps=2)
    assert seen and all(x is not big for x in seen)


def test_readonly_benchmark_shares_and_compat():
    big = list(range(1000))
    seen_big, seen_mut = [], []

    def fn(a):
        seen_big.append(a[0])
        seen_mut.append(a[1])
        a[1].append(1)
        return (False, "legit")

    mutable = []
    # Positional reps still works; readonly is keyword-only here.
    assert benchmark(fn, [big, mutable], 3,
                     readonly_indices=[0]) is not None
    assert all(x is big for x in seen_big)
    assert all(x is not mutable for x in seen_mut)
    assert mutable == []
    # Negative index names the same slot.
    seen_last = []
    assert benchmark(lambda a: seen_last.append(a[1]),
                     [mutable, big], reps=1,
                     readonly_indices=(-1,)) is not None
    assert seen_last[0] is big


def test_readonly_invalid_index_rejected_before_running():
    calls = []
    cand = lambda a: calls.append(1) or 1  # noqa: E731
    for bad in [(2,), (-3,), (True,), ("0",), 0]:
        with pytest.raises(ValueError):
            tournament({"python": cand}, [1, 2], reps=1,
                       readonly_indices=bad)
        with pytest.raises(ValueError):
            benchmark(cand, [1, 2], reps=1, readonly_indices=bad)
        with pytest.raises(ValueError):
            safe_deepcopy_args([1, 2], readonly_indices=bad)
    assert calls == []


def test_readonly_aliased_with_mutable_falls_back_to_copy():
    # Same object at a mutable and a readonly index: sharing it
    # would let a candidate mutate the caller's object through
    # the mutable index, so it is copied (aliasing preserved).
    shared = [1]
    seen = []

    def cand(a):
        seen.append((a[0], a[1]))
        a[0][0] = 99
        return a[1][0]

    winner, table = tournament(
        {"native": cand, "python": cand}, [shared, shared],
        reps=2, readonly_indices=(1,))
    assert table["native"] is not None
    assert all(x is y and x is not shared for x, y in seen)
    assert shared == [1]


def test_readonly_nested_alias_preserved_in_copy():
    # A copied argument containing the readonly argument keeps
    # referencing the shared original, matching the real call's
    # identity shape.
    big = [1, 2]
    holder = [big]
    copied = safe_deepcopy_args([holder, big], readonly_indices=(1,))
    assert copied[1] is big
    assert copied[0] is not holder
    assert copied[0][0] is big
    # Without readonly, both are copies and still aliased.
    copied = safe_deepcopy_args([holder, big])
    assert copied[0][0] is copied[1]
    assert copied[1] is not big


def test_readonly_ndarray_shared_not_copied():
    arr = np.arange(1000.0)
    seen = []

    def cand(a):
        seen.append(a[0])
        return float(a[0][0])

    winner, table = tournament(
        {"native": cand, "python": cand}, [arr], reps=2,
        readonly_indices=(0,))
    assert table["native"] is not None
    assert seen and all(x is arr for x in seen)


def test_safe_deepcopy_args_still_rejects_ineligible():
    class Bad:
        def __deepcopy__(self, memo):
            raise AssertionError("must not run")

    with pytest.raises(ValueError):
        safe_deepcopy_args([Bad()])
    with pytest.raises(ValueError):
        tournament({"python": lambda a: 1}, [Bad()], reps=1)
    with pytest.raises(ValueError):
        benchmark(lambda a: 1, [Bad()], reps=1)
