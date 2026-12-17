"""Numba comparison: CPython vs Numba njit vs Copperhead plain vs
forward optimizer vs engine="auto" (measured choice).

Run: python benchmarks/numba_benchmark.py   (requires numba)
Outputs benchmarks/numba-results.json.  Median of 5, compile excluded
(warm first call), results verified equal within float tolerance.
Numba fastmath is OFF (strict), matching Copperhead defaults.
"""
import copy, json, os, platform, statistics, sys, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import copperhead as cp
from benchmarks.showcase import CASES
from benchmarks.optimizer_showcase import EXTRA


def median_time(fn, args, reps=5):
    ts, result = [], None
    for _ in range(reps):
        a = copy.deepcopy(list(args))
        t0 = time.perf_counter(); result = fn(*a)
        ts.append(time.perf_counter() - t0)
    return statistics.median(ts), result


def close(a, b):
    if isinstance(a, float) and isinstance(b, float):
        return abs(a - b) < 1e-9 * max(1.0, abs(a))
    if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
        return len(a) == len(b) and all(close(x, y) for x, y in zip(a, b))
    return a == b


def twin_singularities(w):
    # Twin-Singularities-like render: two gravitational wells, escape-time shading
    total = 0.0
    for y in range(w):
        for x in range(w):
            px = (x / w) * 4.0 - 2.0
            py = (y / w) * 4.0 - 2.0
            vx = 0.0
            vy = 0.0
            steps = 0
            for step in range(60):
                dx1 = px - 0.8
                dy1 = py
                dx2 = px + 0.8
                dy2 = py
                r1 = dx1 * dx1 + dy1 * dy1 + 0.05
                r2 = dx2 * dx2 + dy2 * dy2 + 0.05
                vx -= 0.01 * (dx1 / (r1 * r1) + dx2 / (r2 * r2))
                vy -= 0.01 * (dy1 / (r1 * r1) + dy2 / (r2 * r2))
                px += vx
                py += vy
                steps += 1
                if px * px + py * py > 16.0:
                    break
            total += steps
    return total


def string_checksum(s):
    total = 0
    for i in range(len(s)):
        total += ord(s[i])
    return total


def dict_lookup_total(d, keys, rounds):
    total = 0
    for r in range(rounds):
        total += d.get(keys[r % 100], 0)
    return total


def main():
    try:
        import numba
    except ImportError:
        print("numba not installed; skipping"); return
    rows = []
    extra = [("Twin singularities 200x200", twin_singularities, (200,)),
             ("String checksum 200k", string_checksum,
              ("copperhead-" * 20000,)),
             ("Dict lookup 200k", dict_lookup_total,
              ({f"k{i}": i for i in range(100)},
               [f"k{i}" for i in range(100)], 200000))]
    for name, fn, args in CASES + EXTRA + extra:
        engines = {}
        engines["numba"] = cp.jit(fn, engine="numba", warn=False)
        engines["plain"] = cp.jit(fn)
        engines["forward"] = cp.jit(fn, optimize="forward")
        engines["auto"] = cp.jit(fn, engine="auto", optimize="forward")
        row = {"case": name}
        results = {}
        for label, f in engines.items():
            try:
                f(*copy.deepcopy(list(args)))  # warm/compile/verify
                if label == "numba" and getattr(f, "numba_calls", 0) == 0:
                    row[label + "_ms"] = None
                    row[label + "_error"] = "declined (see explain)"
                    continue
                reps = 5
                secs, res = median_time(f, args, reps=reps)
                row[label + "_ms"] = secs * 1000
                results[label] = res
            except Exception as e:
                row[label + "_ms"] = None
                row[label + "_error"] = f"{type(e).__name__}: {e}"
        base = results.get("plain")
        row["equal"] = all(close(base, r) for r in results.values())
        row["auto_choice"] = {str(k): v for k, v in engines["auto"]._engine_notes.items()}
        rows.append(row)
        cells = " ".join(
            f"{k}={row[k+'_ms']:.2f}ms" if row.get(k + "_ms") else f"{k}=--"
            for k in engines)
        print(f"{name:34s} {cells} equal={row['equal']}")
    out = {"copperhead": cp.__version__, "numba": numba.__version__,
           "python": platform.python_version(),
           "platform": platform.system() + " " + platform.machine(),
           "cores": os.cpu_count(), "rows": rows}
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    with open(os.path.join(root, "benchmarks/numba-results.json"), "w") as fh:
        json.dump(out, fh, indent=1, default=str)
    print("wrote benchmarks/numba-results.json")


if __name__ == "__main__":
    main()
