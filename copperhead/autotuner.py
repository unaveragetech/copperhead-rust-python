"""Autotuner: measured tournament between verified engine candidates.

Candidates are callables that have *already* passed semantic
verification against CPython (the caller guarantees this; the tuner
never trades correctness for speed).  Timing is interleaved
(round-robin, rotating order) with median-of-reps, so drift or a
single slow rep cannot crown the wrong engine, and candidates are
the full production dispatch path, so conversion/guard/copy-back
overhead is measured, not hidden.

Argument eligibility is checked *before* any copying: deep-copying
an unsupported object would execute its ``__deepcopy__`` -- user
code the real call may never run.  Only exact builtin scalars,
exact list/tuple/dict containers of them (bounded nesting), and
exact NumPy arrays/scalars are tournament-eligible; anything else
runs the original function exactly once.
"""
import copy
import statistics

from .trust import (classify as _trust_classify,
                    element_types_subset,
                    eligible_descriptor, is_exact)
import time
import warnings

_EXACT_SCALARS = (int, float, bool, str, bytes, type(None))


def args_eligible(args, _depth=0, _budget=None):
    """True if args may be copied/tournamented without user code.

    Bounded: nesting depth and total container count are capped;
    large flat containers are checked at C speed via element type
    *ids* (hashing/comparing type objects would run metaclass
    hooks) so a 200k-element list stays cheap.  Classification is
    the shared trusted classifier: exact type identity before any
    attribute access, structured dtypes with object fields
    (``dtype.hasobject``) rejected like plain object dtype.
    """
    if _budget is None:
        _budget = [1000]
    if _depth > 6:
        return False
    container_types = _EXACT_SCALARS + (list, tuple, dict)
    for a in args:
        t = type(a)
        if is_exact(t, _EXACT_SCALARS):
            continue
        if t is list or t is tuple:
            if _budget[0] <= 0:
                return False
            _budget[0] -= 1
            if not a:
                continue
            if element_types_subset(a, _EXACT_SCALARS):
                continue
            if element_types_subset(a, container_types):
                if not args_eligible(
                        [x for x in a
                         if is_exact(type(x), (list, tuple, dict))],
                        _depth + 1, _budget):
                    return False
                continue
            return False
        if t is dict:
            if _budget[0] <= 0:
                return False
            _budget[0] -= 1
            if not a:
                continue
            if not element_types_subset(a, _EXACT_SCALARS):
                return False
            if element_types_subset(a.values(), _EXACT_SCALARS):
                continue
            if element_types_subset(a.values(), container_types):
                if not args_eligible(
                        [x for x in a.values()
                         if is_exact(type(x), (list, tuple, dict))],
                        _depth + 1, _budget):
                    return False
                continue
            return False
        # Exact ndarray / NumPy scalar via the trusted classifier;
        # object-bearing dtypes (incl. structured hasobject) are
        # ineligible because deepcopy would execute element code.
        if eligible_descriptor(_trust_classify(a)):
            continue
        return False
    return True


def safe_deepcopy_args(args):
    """Deep-copy eligible args; raise ValueError if ineligible.

    Eligibility is proven first, so the copy can never execute
    user ``__deepcopy__``/``__reduce__`` code.
    """
    if not args_eligible(args):
        raise ValueError("arguments are not tournament-eligible")
    return copy.deepcopy(list(args))


def benchmark(fn, args, reps=5):
    """Median-of-reps seconds for fn(*copied args); None on failure.

    Warnings are suppressed while timing: candidates run repeatedly
    on copies, and a warning the real call should emit once (e.g.
    NumPy overflow) must not be duplicated by the tournament.
    """
    times = []
    for _ in range(reps):
        a = safe_deepcopy_args(args)
        t0 = time.perf_counter()
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                result = fn(a)
        except Exception:
            return None
        # A candidate reporting failure (ok, reason) is not timed as a
        # success: only genuinely successful candidates can win.
        if isinstance(result, tuple) and result and result[0] is False:
            return None
        times.append(time.perf_counter() - t0)
    return statistics.median(times) if times else None


def _state_match(expected, actual, _depth=0):
    """Exact post-execution state comparison (types included).

    ``2`` never matches ``2.0`` or ``True``; dict key order
    matters; ndarray dtype/shape/values must match (NaN counts
    as matching NaN in the same position).  Only eligible
    argument shapes reach here, so no user code runs.
    """
    if _depth > 8:
        return expected is actual
    te, ta = type(expected), type(actual)
    if te is not ta:
        # NumPy scalars/arrays: exact type identity still required
        # unless both are ndarrays of the same dtype.
        try:
            import numpy as _np
        except Exception:
            return False
        if isinstance(expected, _np.ndarray) and \
                isinstance(actual, _np.ndarray):
            if expected.dtype != actual.dtype or \
                    expected.shape != actual.shape:
                return False
            if expected.dtype.kind == "f":
                return bool(((_np.isnan(expected) &
                              _np.isnan(actual)) |
                             (expected == actual)).all())
            return bool((expected == actual).all())
        return False
    if te is float:
        return expected == actual or \
            (expected != expected and actual != actual)
    if te is list or te is tuple:
        return len(expected) == len(actual) and all(
            _state_match(e, a, _depth + 1)
            for e, a in zip(expected, actual))
    if te is dict:
        if len(expected) != len(actual):
            return False
        return all(
            type(ek) is type(ak) and ek == ak and
            _state_match(ev, av, _depth + 1)
            for (ek, ev), (ak, av) in zip(expected.items(),
                                          actual.items()))
    if te in _EXACT_SCALARS:
        return expected == actual
    try:
        import numpy as _np
    except Exception:
        return False
    if isinstance(expected, _np.ndarray):
        if expected.dtype != actual.dtype or \
                expected.shape != actual.shape:
            return False
        if expected.dtype.kind == "f":
            return bool(((_np.isnan(expected) &
                          _np.isnan(actual)) |
                         (expected == actual)).all())
        return bool((expected == actual).all())
    if isinstance(expected, _np.generic):
        return expected.dtype == actual.dtype and \
            bool(expected == actual) or (
                expected.dtype == actual.dtype and
                expected.dtype.kind == "f" and
                bool(_np.isnan(expected)) and
                bool(_np.isnan(actual)))
    return expected is actual


def _outcome_match(exp_result, exp_args, act_result, act_args):
    """Result + post-execution container state + identity shape.

    Identity: if the reference result *is* one of its arguments,
    the candidate result must be the corresponding argument;
    argument aliasing (same object twice) must be preserved.
    """
    exp_pairs = {(i, j) for i in range(len(exp_args))
                 for j in range(len(exp_args))
                 if exp_args[i] is exp_args[j]}
    act_pairs = {(i, j) for i in range(len(act_args))
                 for j in range(len(act_args))
                 if act_args[i] is act_args[j]}
    if exp_pairs != act_pairs:
        return False
    exp_alias = [exp_result is e for e in exp_args]
    act_alias = [act_result is a for a in act_args]
    if exp_alias != act_alias:
        return False
    if not any(exp_alias) and not _state_match(exp_result,
                                               act_result):
        return False
    return all(_state_match(e, a)
               for e, a in zip(exp_args, act_args))


def tournament(candidates, args, reps=7, reference="python"):
    """candidates: {name: fn(list_of_args)}.  Returns (winner, table).

    Interleaved timing: each round runs every candidate once, in
    rotating order, on a fresh copy; the table holds medians.
    Winner is the fastest median; ties/None resolve to the first
    candidate listed (callers list the safe default first).  The
    caller applies the native-vs-Python margin/startup policy.

    Post-execution verification: when a reference candidate is
    present, its result and mutated-argument state are captured
    first, and every candidate repetition must reproduce both
    exactly (types, dict order, identity shape).  A candidate
    whose return value matches but whose container mutation is
    lost or double-applied is disqualified, however fast -- the
    rebound-parameter bug (``a = b; a[0] = 7``) won a tournament
    on return value alone while the caller's ``b`` never changed.
    """
    names = list(candidates)
    times = {name: [] for name in names}
    failed = set()
    expected = None
    if reference in candidates:
        ref_args = safe_deepcopy_args(args)
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                ref_result = candidates[reference](ref_args)
            if not (isinstance(ref_result, tuple) and ref_result
                    and ref_result[0] is False):
                expected = (ref_result, ref_args)
        except Exception:
            expected = None
    for rep in range(reps):
        order = names[rep % len(names):] + names[:rep % len(names)] \
            if names else []
        for name in order:
            if name in failed:
                continue
            a = safe_deepcopy_args(args)
            t0 = time.perf_counter()
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    result = candidates[name](a)
            except Exception:
                failed.add(name)
                continue
            elapsed = time.perf_counter() - t0
            if isinstance(result, tuple) and result and \
                    result[0] is False:
                failed.add(name)
                continue
            if expected is not None and name != reference and \
                    not _outcome_match(expected[0], expected[1],
                                       result, a):
                failed.add(name)
                continue
            times[name].append(elapsed)
    table = {name: (statistics.median(times[name])
                    if times[name] and name not in failed else None)
             for name in names}
    winner, best = None, None
    for name in names:
        t = table[name]
        if t is not None and (best is None or t < best):
            winner, best = name, t
    if winner is None and names:
        winner = names[0]
    return winner, table
