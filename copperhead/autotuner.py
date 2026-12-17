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


def tournament(candidates, args, reps=7):
    """candidates: {name: fn(list_of_args)}.  Returns (winner, table).

    Interleaved timing: each round runs every candidate once, in
    rotating order, on a fresh copy; the table holds medians.
    Winner is the fastest median; ties/None resolve to the first
    candidate listed (callers list the safe default first).  The
    caller applies the native-vs-Python margin/startup policy.
    """
    names = list(candidates)
    times = {name: [] for name in names}
    failed = set()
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
            if isinstance(result, tuple) and result and \
                    result[0] is False:
                failed.add(name)
                continue
            times[name].append(time.perf_counter() - t0)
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
