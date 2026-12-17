"""Autotuner: measured tournament between verified engine candidates.

Candidates are callables that have *already* passed semantic
verification against CPython (the caller guarantees this; the tuner
never trades correctness for speed).  Timing uses deep-copied
arguments, best-of-N, and reports every candidate so the choice is
auditable via backend_comparison().
"""
import copy
import time
import warnings


def benchmark(fn, args, reps=5):
    """Best-of-reps seconds for fn(*deepcopy(args)); None on failure.

    Warnings are suppressed while timing: candidates run repeatedly
    on copies, and a warning the real call should emit once (e.g.
    NumPy overflow) must not be duplicated by the tournament.
    """
    best = None
    for _ in range(reps):
        a = copy.deepcopy(list(args))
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
        dt = time.perf_counter() - t0
        best = dt if best is None else min(best, dt)
    return best


def tournament(candidates, args, reps=5):
    """candidates: {name: fn(list_of_args)}.  Returns (winner, table).

    table: {name: seconds or None}.  Winner is the fastest measured
    candidate; ties/None resolve to the first candidate listed
    (callers list the safe default first).
    """
    table = {}
    for name, fn in candidates.items():
        table[name] = benchmark(fn, args, reps=reps)
    winner, best = None, None
    for name in candidates:
        t = table[name]
        if t is not None and (best is None or t < best):
            winner, best = name, t
    if winner is None:
        winner = next(iter(candidates))
    return winner, table
