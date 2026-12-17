"""Repeatable benchmark regression harness.

Workloads: showcase (8) + extended/handwritten (10) + optimizer dot +
Numba twin-singularities. Engines: cpython, plain Rust, forward
optimizer, Numba (skipped when unavailable). Every engine result is
verified against CPython before timing counts.

Timing: interleaved rounds (engine order rotates each round to cancel
drift), median of N. CPython uses fewer reps at full size.

Baseline: benchmarks/regression-baseline.json (committed). Compare with
--check: a workload/engine is a regression when it is >25% slower than
baseline AND >0.5ms slower absolute (VM variance guard); improvement
is symmetric. Ratios vs same-run CPython are recorded too, so a slow
VM day does not masquerade as a code regression.

Usage:
  python benchmarks/regression.py                 # run + print table
  python benchmarks/regression.py --write-baseline
  python benchmarks/regression.py --check         # exit 1 on regression
  python benchmarks/regression.py --quick         # fewer reps
"""
import argparse
import json
import math
import os
import platform
import statistics
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import copperhead as cp  # noqa: E402
from extended_workloads import EXTENDED_CASES  # noqa: E402
from showcase import CASES as SHOWCASE_CASES  # noqa: E402
from optimizer_showcase import dot as _dot_fn  # noqa: E402
from numba_benchmark import twin_singularities  # noqa: E402

BASELINE = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                        "regression-baseline.json")
REGRESSION_RATIO = 1.25
REGRESSION_ABS_MS = 0.5


def workloads():
    out = []
    for name, fn, args in SHOWCASE_CASES:
        key = name.split(" ")[0].lower().replace("-", "_")
        out.append((f"showcase/{key}", fn, args))
    for key, _cat, _label, fn, args, _hw, _kind in EXTENDED_CASES:
        out.append((f"extended/{key}", fn, args))
    a = [i / 97.0 for i in range(200000)]
    b = [i / 89.0 for i in range(200000)]
    out.append(("optimizer/dot", _dot_fn, (a, b)))
    out.append(("numba/twin_singularities", twin_singularities, (200,)))
    return out


def close(a, b):
    if isinstance(a, float) or isinstance(b, float):
        return math.isclose(float(a), float(b), rel_tol=1e-9, abs_tol=1e-9)
    if isinstance(a, tuple):
        return len(a) == len(b) and all(close(x, y) for x, y in zip(a, b))
    return a == b


def engines_for(fn):
    engs = {"plain": cp.jit(fn), "forward": cp.jit(fn, optimize="forward")}
    try:
        engs["numba"] = cp.jit(fn, engine="numba", warn=False)
    except Exception:
        pass
    return engs


def run(quick=False):
    reps = 3 if quick else 5
    rows = {}
    for key, fn, args in workloads():
        expected = fn(*args)
        engs = engines_for(fn)
        # warmup + correctness (compile excluded from timing)
        ok = {}
        for name, eng in engs.items():
            try:
                ok[name] = close(eng(*args), expected)
                # A declined engine falls back to CPython: correct but
                # not a native timing.  Record declined, do not time.
                native = eng.numba_calls if name == "numba" \
                    else eng.native_calls
                if ok[name] and not native:
                    ok[name] = False
                    print(f"{key} {name}: declined (fallback), not timed")
            except Exception as exc:  # engine declines: record, don't time
                ok[name] = False
                print(f"{key} {name}: declined/error {exc!r}")
        times = {name: [] for name in engs if ok[name]}
        times["cpython"] = []
        order = list(times)
        for r in range(reps):
            rot = order[r % len(order):] + order[:r % len(order)]
            for name in rot:
                if name == "cpython" and r >= 3:
                    continue
                f = fn if name == "cpython" else engs[name]
                t0 = time.perf_counter()
                f(*args)
                times[name].append((time.perf_counter() - t0) * 1000)
        row = {}
        for name, ts in times.items():
            if ts:
                row[name] = {"median_ms": round(statistics.median(ts), 4),
                             "min_ms": round(min(ts), 4), "reps": len(ts),
                             "correct": True}
        for name in engs:
            if not ok[name]:
                row[name] = {"correct": False}
        if "cpython" in row and "median_ms" in row["cpython"]:
            for name in row:
                if name != "cpython" and "median_ms" in row[name]:
                    row[name]["speedup_vs_cpython"] = round(
                        row["cpython"]["median_ms"] / row[name]["median_ms"], 2)
        rows[key] = row
        cells = "  ".join(
            f"{n}={row[n]['median_ms']:.2f}ms" if "median_ms" in row.get(n, {})
            else f"{n}=--" for n in ("cpython", "plain", "forward", "numba"))
        print(f"{key:36s} {cells}")
    return {
        "meta": {"python": platform.python_version(),
                 "platform": platform.platform(),
                 "copperhead": cp.__version__,
                 "date": time.strftime("%Y-%m-%d"),
                 "reps": reps},
        "workloads": rows,
    }


def compare(current, baseline):
    regressions, improvements = [], []
    for key, row in current["workloads"].items():
        base = baseline["workloads"].get(key, {})
        for eng, cell in row.items():
            if eng == "cpython" or "median_ms" not in cell:
                continue
            b = base.get(eng, {})
            if "median_ms" not in b:
                continue
            ratio = cell["median_ms"] / b["median_ms"]
            delta = cell["median_ms"] - b["median_ms"]
            entry = (key, eng, b["median_ms"], cell["median_ms"], ratio)
            if ratio > REGRESSION_RATIO and delta > REGRESSION_ABS_MS:
                regressions.append(entry)
            elif ratio < 1 / REGRESSION_RATIO and -delta > REGRESSION_ABS_MS:
                improvements.append(entry)
    return regressions, improvements


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--write-baseline", action="store_true")
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--out")
    args = ap.parse_args()
    result = run(quick=args.quick)
    if args.out:
        with open(args.out, "w") as f:
            json.dump(result, f, indent=1)
    if args.write_baseline:
        with open(BASELINE, "w") as f:
            json.dump(result, f, indent=1)
        print(f"baseline written: {BASELINE}")
        return 0
    if os.path.exists(BASELINE):
        with open(BASELINE) as f:
            baseline = json.load(f)
        regs, imps = compare(result, baseline)
        for key, eng, b, c, r in imps:
            print(f"IMPROVED  {key} {eng}: {b:.2f} -> {c:.2f} ms ({r:.2f}x)")
        for key, eng, b, c, r in regs:
            print(f"REGRESSED {key} {eng}: {b:.2f} -> {c:.2f} ms ({r:.2f}x)")
        if not regs and not imps:
            print("no regressions or improvements beyond threshold")
        if args.check and regs:
            return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
