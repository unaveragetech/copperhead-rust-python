"""Forward-optimizer showcase: plain @cp.jit vs optimize="forward" (level 4).

Run: python benchmarks/optimizer_showcase.py
Outputs benchmarks/optimizer-results.json + docs/assets/optimizer.png.
Median of 5, results verified equal, compile excluded (warm first call).
"""
import json, math, os, platform, statistics, sys, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import copperhead as cp
from benchmarks.showcase import CASES

def series(n):
    total = 0
    for i in range(n):
        total += i
    return total

def dot(a, b):
    s = 0.0
    for i in range(len(a)):
        s += a[i] * b[i]
    return s

EXTRA = [("Arithmetic series n=10M", series, (10_000_000,)),
         ("Dot product 200k", dot, ([0.5] * 200_000, [1.5] * 200_000))]

def median_time(fn, args, reps=5):
    ts, result = [], None
    for _ in range(reps):
        t0 = time.perf_counter(); result = fn(*args); ts.append(time.perf_counter() - t0)
    return statistics.median(ts), result

def main():
    rows = []
    for name, fn, args in CASES + EXTRA:
        plain = cp.jit(fn); fwd = cp.jit(fn, optimize="forward")
        plain(*args); fwd(*args)  # warm/compile + verify path
        p_s, p_r = median_time(plain, args)
        f_s, f_r = median_time(fwd, args)
        equal = p_r == f_r or (isinstance(p_r, tuple) and all(
            abs(a-b) < 1e-9*max(1.0, abs(a)) if isinstance(a, float) else a == b
            for a, b in zip(p_r, f_r)))
        explain = ""
        try: explain = fwd.explain(*args)
        except Exception as e: explain = f"explain unavailable: {e}"
        rows.append({"case": name, "plain_ms": p_s*1000, "forward_ms": f_s*1000,
                     "forward_speedup": p_s/f_s, "equal": bool(equal),
                     "explain_tail": explain.strip().splitlines()[-3:]})
        print(f"{name:34s} plain {p_s*1000:9.2f}ms forward {f_s*1000:9.2f}ms {p_s/f_s:7.2f}x equal={equal}")
    out = {"copperhead": cp.__version__, "python": platform.python_version(),
           "platform": platform.system() + " " + platform.machine(),
           "cores": os.cpu_count(), "rows": rows}
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    with open(os.path.join(root, "benchmarks/optimizer-results.json"), "w") as fh:
        json.dump(out, fh, indent=1)
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    names = [r["case"] for r in rows][::-1]
    vals = [r["forward_speedup"] for r in rows][::-1]
    fig, ax = plt.subplots(figsize=(9, 5.2))
    fig.patch.set_facecolor("#14100d"); ax.set_facecolor("#14100d")
    ax.barh(names, vals, color="#e8833a")
    ax.set_xscale("log")
    ax.axvline(1.0, color="#2ec4a6", linewidth=1.5)
    for i, v in enumerate(vals): ax.text(v, i, f" {v:.2f}x", va="center", color="#f2e8dc")
    ax.set_xlabel("forward optimizer speed-up vs plain @cp.jit, log scale (median of 5)", color="#f2e8dc")
    ax.set_title(f"Copperhead {cp.__version__} forward optimizer (level 4)", color="#f2e8dc")
    ax.tick_params(colors="#f2e8dc")
    for s in ax.spines.values(): s.set_color("#8a7a63")
    fig.tight_layout()
    fig.savefig(os.path.join(root, "docs/assets/optimizer.png"), dpi=150, facecolor=fig.get_facecolor())
    print("wrote benchmarks/optimizer-results.json + docs/assets/optimizer.png")

if __name__ == "__main__":
    main()
