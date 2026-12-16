"""Copperhead showcase: heavy math, every feature, measured honestly.

Run:  python benchmarks/showcase.py [--charts] [--json results.json]

Every case runs in pure Python and under @cp.jit, results are verified
equal, timing is best-of-N with compile time reported separately.
"""
import json
import math
import os
import platform
import sys
import threading
import time
import warnings

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import copperhead as cp

# ---------------------------------------------------------------- heavy math

def nbody(steps):
    # 5-body gravitational simulation, flattened state in locals
    x = [0.0, 4.84, -2.35, -1.16, 2.44]
    y = [0.0, -1.16, 4.12, -2.42, -1.66]
    vx = [0.0, 0.02, -0.01, 0.03, -0.02]
    vy = [0.0, 0.01, 0.02, -0.01, 0.01]
    m = [39.48, 0.06, 0.03, 0.02, 0.01]
    dt = 0.01
    energy = 0.0
    for step in range(steps):
        for i in range(5):
            for j in range(5):
                if i != j:
                    dx = x[j] - x[i]
                    dy = y[j] - y[i]
                    d2 = dx * dx + dy * dy + 0.001
                    inv = 1.0 / (d2 * math.sqrt(d2))
                    vx[i] += dt * dx * m[j] * inv
                    vy[i] += dt * dy * m[j] * inv
        for i in range(5):
            x[i] += dt * vx[i]
            y[i] += dt * vy[i]
            energy += 0.5 * m[i] * (vx[i] * vx[i] + vy[i] * vy[i])
    return energy

def raytrace(width):
    # ray-sphere intersections over a grid, shading by normal + falloff
    hits = 0
    brightness = 0.0
    for py in range(width):
        for px in range(width):
            dx = (px / width - 0.5) * 2.0
            dy = (py / width - 0.5) * 2.0
            dz = 1.0
            inv = 1.0 / math.sqrt(dx * dx + dy * dy + dz * dz)
            dx *= inv
            dy *= inv
            dz *= inv
            # sphere centre (0.2,-0.1,3), r=1.1 : solve quadratic
            ox = -0.2
            oy = 0.1
            oz = -3.0
            b = 2.0 * (ox * dx + oy * dy + oz * dz)
            c = ox * ox + oy * oy + oz * oz - 1.21
            disc = b * b - 4.0 * c
            if disc >= 0.0:
                t = (-b - math.sqrt(disc)) / 2.0
                if t > 0.0:
                    hits += 1
                    nx = (ox + t * dx) / 1.1
                    ny = (oy + t * dy) / 1.1
                    nz = (oz + t * dz) / 1.1
                    shade = max(0.0, nx * 0.4 + ny * 0.7 - nz * 0.6)
                    brightness += shade * shade / (1.0 + 0.05 * t)
    return hits, brightness

def matmul(n):
    a = [0.0] * (n * n)
    b = [0.0] * (n * n)
    for i in range(n):
        for j in range(n):
            a[i * n + j] = ((i * 31 + j * 17) % 97) / 97.0
            b[i * n + j] = ((i * 13 + j * 41) % 89) / 89.0
    total = 0.0
    for i in range(n):
        for k in range(n):
            aik = a[i * n + k]
            for j in range(n):
                total += aik * b[k * n + j]
    return total

def monte_carlo_pi(samples):
    state = 123456789
    inside = 0
    for i in range(samples):
        state = (1103515245 * state + 12345) % 2147483648
        x = state / 2147483648.0
        state = (1103515245 * state + 12345) % 2147483648
        y = state / 2147483648.0
        if x * x + y * y <= 1.0:
            inside += 1
    return 4.0 * inside / samples

def mandelbrot(width):
    total = 0
    for py in range(width):
        for px in range(width):
            cr = px / width * 3.0 - 2.1
            ci = py / width * 2.4 - 1.2
            zr = 0.0
            zi = 0.0
            it = 0
            while zr * zr + zi * zi <= 4.0 and it < 200:
                tmp = zr * zr - zi * zi + cr
                zi = 2.0 * zr * zi + ci
                zr = tmp
                it += 1
            total += it
    return total

def collatz(limit):
    best = 0
    for start in range(1, limit):
        n = start
        steps = 0
        while n != 1:
            n = n // 2 if n % 2 == 0 else 3 * n + 1
            steps += 1
        best = max(best, steps)
    return best

def sieve(n):
    flags = [1] * n
    count = 0
    for i in range(2, n):
        if flags[i] == 1:
            count += 1
            j = i * i
            while j < n:
                flags[j] = 0
                j += i
    return count

def fib(n):
    if n < 2:
        return n
    return fib(n - 1) + fib(n - 2)

CASES = [
    ("N-body gravity (20k steps)", nbody, (20000,)),
    ("Raytrace grid 400x400", raytrace, (400,)),
    ("Matrix multiply 90x90x90", matmul, (90,)),
    ("Monte Carlo pi (2M samples)", monte_carlo_pi, (2000000,)),
    ("Mandelbrot 400x400", mandelbrot, (400,)),
    ("Collatz up to 300,000", collatz, (300000,)),
    ("Sieve n=5,000,000", sieve, (5000000,)),
    ("fib(30) recursion", fib, (30,)),
]

def bench(fn, args, reps=3):
    best = None
    result = None
    for _ in range(reps):
        t0 = time.perf_counter()
        result = fn(*args)
        dt = time.perf_counter() - t0
        best = dt if best is None or dt < best else best
    return best, result

def run_cases():
    rows = []
    for name, fn, args in CASES:
        jitted = cp.jit(fn)
        t0 = time.perf_counter()
        first = jitted(*args)          # includes compile on cache miss
        compile_s = time.perf_counter() - t0
        py_s, py_r = bench(fn, args)
        jit_s, jit_r = bench(jitted, args)
        equal = (py_r == jit_r == first) or (
            isinstance(py_r, tuple) and len(py_r) == len(jit_r)
            and all(abs(a - b) < 1e-9 * max(1.0, abs(a)) if isinstance(a, float)
                    else a == b for a, b in zip(py_r, jit_r)))
        rows.append({"case": name, "python_s": py_s, "jit_s": jit_s,
                     "first_call_s": compile_s, "speedup": py_s / jit_s,
                     "equal": bool(equal), "result": str(py_r)[:60]})
        print(f"{name:34s} python {py_s*1000:9.1f}ms  jit {jit_s*1000:8.1f}ms"
              f"  {py_s/jit_s:6.1f}x  equal={equal}")
    return rows

# ------------------------------------------------------------ feature tour

def feature_tour():
    out = {}
    @cp.jit
    def scalars(a, b):
        q, r = divmod(a, b)
        return q * 100 + r + round(2.5) + abs(-3)
    out["scalars+divmod+round"] = scalars(97, 10)

    @cp.jit
    def lists(xs):
        ys = xs[1:][::-1]
        ys.append(99)
        return ys + [0, 0]
    out["lists slice/append/return"] = lists([1, 2, 3, 4])

    @cp.jit
    def tuples(xs):
        lo, hi = min(xs), max(xs)
        pair = (lo, hi)
        return pair[1] - pair[0], lo + hi
    out["tuples return/index/unpack"] = tuples([5, 2, 9, 1])

    @cp.jit
    def membership(xs, needle):
        return needle in xs and needle + 1 not in xs
    out["membership"] = membership([10, 20, 30], 20)

    @cp.jit
    def strings(s):
        return s[1:4] + "-" + s[-2:]
    out["strings slice/concat/return"] = strings("copperhead")

    @cp.jit
    def string_ops(s):
        return len(s) * 100 + s.find("head") + s.count("p") + (1 if s.startswith("cop") else 0)
    out["strings len/find/count/startswith"] = string_ops("copperhead")

    prices = {f"item{i}": i * 3 for i in range(500)}
    @cp.jit
    def dicts(d, key):
        total = d.get(key, -1)
        for k, v in d.items():
            if k == key:
                total += v
        return total + (1000 if key in d else 0) + len(d)
    out["dicts get/items/in/len (500 entries, hash path)"] = dicts(prices, "item42")

    @cp.jit
    def loops(xs, ys):
        total = 0
        for i, x in enumerate(xs):
            total += i * x
        for x, y in zip(xs, ys):
            total += x - y
        return total
    out["enumerate/zip"] = loops([1, 2, 3], [4, 5, 6])

    @cp.jit
    def mathy(x):
        return math.sqrt(x) + math.sin(x) + math.exp(-x) + math.floor(x * 1.5)
    out["math.*"] = round(mathy(2.0), 6)

    @cp.jit
    def fact(n):
        return 1 if n <= 1 else n * fact(n - 1)
    out["recursion"] = fact(20)

    # fallback: print is not compilable -> plain Python + one warning
    @cp.jit
    def fallback_demo(x):
        print("  (fallback demo ran as plain Python)")
        return x + 1
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        out["fallback result"] = fallback_demo(41)
        out["fallback warning"] = str(caught[0].message)[:110] if caught else "NONE"

    @cp.jit(strict=True)
    def strict_demo(x):
        print(x)
        return x
    try:
        strict_demo(1)
        out["strict mode"] = "did not raise (unexpected)"
    except Exception as e:
        out["strict mode"] = f"raised {type(e).__name__}: {str(e)[:80]}"

    for k, v in out.items():
        print(f"  {k}: {v}")
    return {k: str(v) for k, v in out.items()}

def thread_scaling():
    jitted = cp.jit(mandelbrot)
    jitted(50)  # compile first
    rows = []
    for threads in (1, 2, 4):
        def work():
            for _ in range(4 // threads if threads <= 4 else 1):
                jitted(300)
        # fixed total work: 4 units split across threads
        units = [300] * 4
        chunks = [units[i::threads] for i in range(threads)]
        def run_chunk(chunk):
            for w in chunk:
                jitted(w)
        dt = None
        for _ in range(3):
            t0 = time.perf_counter()
            ts = [threading.Thread(target=run_chunk, args=(c,)) for c in chunks]
            for t in ts:
                t.start()
            for t in ts:
                t.join()
            elapsed = time.perf_counter() - t0
            dt = elapsed if dt is None or elapsed < dt else dt
        rows.append({"threads": threads, "seconds": dt})
        print(f"  threads={threads}: {dt*1000:.0f}ms for 4x Mandelbrot 300x300")
    base = rows[0]["seconds"]
    for r in rows:
        r["speedup"] = base / r["seconds"]
    return rows

# ------------------------------------------------------------------- charts

def make_charts(rows, threads, outdir):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    os.makedirs(outdir, exist_ok=True)
    plt.rcParams.update({"figure.facecolor": "#14100d", "axes.facecolor": "#14100d",
                         "text.color": "#f2e8dc", "axes.labelcolor": "#f2e8dc",
                         "xtick.color": "#cbbfa9", "ytick.color": "#cbbfa9",
                         "axes.edgecolor": "#5a4a38", "font.size": 11})
    copper, teal = "#e8833a", "#2ec4a6"
    names = [r["case"] for r in rows][::-1]

    fig, ax = plt.subplots(figsize=(10, 5.2))
    ax.barh(names, [r["speedup"] for r in rows][::-1], color=copper)
    for i, r in enumerate(rows[::-1]):
        ax.text(r["speedup"] * 1.04, i, f"{r['speedup']:.1f}x", va="center", color="#f2e8dc")
    ax.set_xscale("log")
    ax.set_xlabel("speed-up vs CPython (log scale)")
    ax.set_title("Copperhead speed-up by workload")
    fig.tight_layout(); fig.savefig(f"{outdir}/speedup.png", dpi=160); plt.close(fig)

    fig, ax = plt.subplots(figsize=(10, 5.6))
    y = range(len(rows))
    ax.barh([i + 0.2 for i in y], [r["python_s"] * 1000 for r in rows], height=0.4,
            color="#8a7a63", label="CPython")
    ax.barh([i - 0.2 for i in y], [r["jit_s"] * 1000 for r in rows], height=0.4,
            color=teal, label="@cp.jit")
    ax.set_yticks(list(y)); ax.set_yticklabels([r["case"] for r in rows])
    ax.set_xscale("log"); ax.set_xlabel("milliseconds, best of 3 (log scale)")
    ax.set_title("CPython vs Copperhead, same code, verified equal results")
    ax.legend(frameon=False)
    fig.tight_layout(); fig.savefig(f"{outdir}/python-vs-jit.png", dpi=160); plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 4.6))
    ax.plot([r["threads"] for r in threads], [r["speedup"] for r in threads],
            marker="o", color=copper, linewidth=2.5)
    ax.plot([1, 4], [1, 4], "--", color="#8a7a63", label="ideal")
    ax.set_xlabel("threads"); ax.set_ylabel("speed-up vs 1 thread")
    ax.set_title("GIL released: fixed work, more threads")
    ax.legend(frameon=False)
    fig.tight_layout(); fig.savefig(f"{outdir}/thread-scaling.png", dpi=160); plt.close(fig)

    fig, ax = plt.subplots(figsize=(10, 4.8))
    x = range(len(rows))
    ax.bar([i - 0.2 for i in x], [r["first_call_s"] * 1000 for r in rows], width=0.4,
           color="#8a7a63", label="first call (compile + run, cache may be warm)")
    ax.bar([i + 0.2 for i in x], [r["jit_s"] * 1000 for r in rows], width=0.4,
           color=teal, label="every later call")
    ax.set_xticks(list(x))
    ax.set_xticklabels([r["case"].split(" (")[0] for r in rows], rotation=25, ha="right")
    ax.set_yscale("log"); ax.set_ylabel("milliseconds (log scale)")
    ax.set_title("Pay compile once, run native forever (cached on disk)")
    ax.legend(frameon=False)
    fig.tight_layout(); fig.savefig(f"{outdir}/compile-vs-call.png", dpi=160); plt.close(fig)
    print("charts written to", outdir)

def main():
    print(f"Python {platform.python_version()} | {platform.system()} {platform.machine()}"
          f" | cores={os.cpu_count()} | rust_available={cp.rust_available()}")
    print("\n== heavy math ==")
    rows = run_cases()
    print("\n== feature tour ==")
    features = feature_tour()
    print("\n== thread scaling ==")
    threads = thread_scaling()
    if "--charts" in sys.argv:
        make_charts(rows, threads, os.path.join(
            os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "docs", "assets"))
    if "--json" in sys.argv:
        path = sys.argv[sys.argv.index("--json") + 1]
        with open(path, "w") as f:
            json.dump({"python": platform.python_version(),
                       "platform": f"{platform.system()} {platform.machine()}",
                       "cores": os.cpu_count(), "cases": rows,
                       "features": features, "threads": threads}, f, indent=1)
        print("results ->", path)
    assert all(r["equal"] for r in rows), "result mismatch!"
    print("\nall results verified equal")

if __name__ == "__main__":
    main()
