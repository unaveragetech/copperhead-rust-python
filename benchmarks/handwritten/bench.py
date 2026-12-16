"""CPython vs Copperhead-generated Rust vs hand-written Rust.

Run:  python benchmarks/handwritten/bench.py [--no-chart]

The hand-written side is handwritten.rs: the same algorithms and
arguments as benchmarks/showcase.py plus benchmarks/extended_workloads.py
(branchy, string, dict, nested loops, recursion, sorting/searching,
matrix, parsing, optimizer/list, optimizer/algorithm), written
idiomatically (unsigned types, iterators, slices, struct state, bool
flags, wrapping LCG) with no Python-semantics helpers. Copperhead is
measured plain and at forward-optimizer levels 1, 4 and 5 (level 5
strict, no permission flags). Hand-written Rust is compiled with
exactly Copperhead's rustc flags, twice:

* as a binary  -> pure in-process Rust timing, no FFI at all;
* as a cdylib  -> the same functions behind a ctypes boundary, which
  decomposes the gap into FFI cost (pure vs ctypes) and
  codegen/semantics cost (ctypes vs Copperhead).

Results are verified equal across every column (integers exact,
floats to 1e-12 relative; the actual differences are reported).
Headline times are median-of-9 native / median-of-3 CPython,
interleaved round-by-round so machine drift hits every column alike
(best-of is also recorded in results.json). Compile time is
excluded everywhere (Copperhead is warmed up first and its native
call counter is checked, so a silent Python fallback cannot fake a
number). Writes results.json, RESULTS.md and
docs/assets/handwritten.png next to this script / in the repo.
"""
import ctypes
import json
import os
import platform
import statistics
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, REPO)
sys.path.insert(0, os.path.join(REPO, "benchmarks"))

import copperhead as cp  # noqa: E402
import showcase  # noqa: E402  (the exact Python functions being compared)
from extended_workloads import EXTENDED_CASES  # noqa: E402

# Copperhead's flags, copied from copperhead/jit.py build_library().
RUSTC_FLAGS = ["-C", "opt-level=3", "-C", "panic=abort", "-C", "debuginfo=0",
               "-C", "codegen-units=1", "-C", "strip=symbols",
               "--edition", "2021"]

# (key, category, label, function, args, hw symbol, result kind)
CASES = [
    ("fib", "recursion", "fib(30) recursion", showcase.fib, (30,),
     "hw_fib", "int"),
    ("collatz", "branchy", "Collatz up to 300,000", showcase.collatz,
     (300000,), "hw_collatz", "int"),
    ("sieve", "nested loops", "Sieve n=5,000,000", showcase.sieve,
     (5000000,), "hw_sieve", "int"),
    ("mandelbrot", "nested loops", "Mandelbrot 400x400",
     showcase.mandelbrot, (400,), "hw_mandelbrot", "int"),
    ("matmul", "matrix", "Matrix multiply 90x90x90", showcase.matmul,
     (90,), "hw_matmul", "float"),
    ("monte_carlo_pi", "branchy", "Monte Carlo pi (2M samples)",
     showcase.monte_carlo_pi, (2000000,), "hw_monte_carlo_pi", "float"),
    ("nbody", "nested loops", "N-body gravity (20k steps)",
     showcase.nbody, (20000,), "hw_nbody", "float"),
] + EXTENDED_CASES

FORWARD_LEVELS = [1, 4, 5]
NATIVE_REPS = 9
PYTHON_REPS = 3


def find_rustc():
    import shutil
    return (os.environ.get("RUSTC") or shutil.which("rustc")
            or os.path.expanduser("~/.cargo/bin/rustc"))


def build_handwritten():
    rustc = find_rustc()
    build = os.path.join(HERE, "build")
    os.makedirs(build, exist_ok=True)
    src = os.path.join(HERE, "handwritten.rs")
    ext = ".dylib" if sys.platform == "darwin" else ".so"
    binary = os.path.join(build, "handwritten")
    lib_path = os.path.join(build, "libhandwritten" + ext)
    for crate_type, out in (("bin", binary), ("cdylib", lib_path)):
        subprocess.run([rustc, "--crate-type", crate_type, *RUSTC_FLAGS,
                        "-o", out, src], check=True)
    version = subprocess.run([rustc, "--version"], capture_output=True,
                             text=True).stdout.strip()
    return binary, lib_path, version


def load_hw(lib_path):
    lib = ctypes.CDLL(lib_path)
    fns = {}
    for key, _cat, _label, _fn, _args, symbol, kind in CASES:
        f = getattr(lib, symbol)
        f.argtypes = [ctypes.c_int64]
        f.restype = ctypes.c_double if kind == "float" else ctypes.c_int64
        fns[key] = f
    lib.hw_noop.argtypes = [ctypes.c_int64]
    lib.hw_noop.restype = ctypes.c_int64
    return lib, fns


def timed(fn, args):
    t0 = time.perf_counter()
    result = fn(*args)
    return time.perf_counter() - t0, result


def close(a, b, kind):
    if kind == "int":
        return int(a) == int(b), 0.0 if int(a) == int(b) else float("inf")
    rel = abs(a - b) / max(1.0, abs(a))
    return rel < 1e-12, rel


def call_overhead(jitted_noop, hw_lib):
    """Per-call floor: trivial function through each boundary."""
    n = 200_000

    def python_noop(x):
        return x + 1

    out = {}
    for name, fn in (("python", python_noop),
                     ("copperhead", jitted_noop),
                     ("hw_ctypes", hw_lib.hw_noop)):
        best = None
        for _ in range(3):
            t0 = time.perf_counter()
            for i in range(n):
                fn(i)
            dt = (time.perf_counter() - t0) / n
            best = dt if best is None or dt < best else best
        out[name + "_ns"] = best * 1e9
    return out


def helper_census(rust_src):
    """Which Python-semantics helpers the generated body actually calls."""
    body = rust_src.split("cp_entry")[0]
    # The shared prelude defines every helper; count only in the
    # per-function section (from the first generated `fn cp_<name>`,
    # skipping the prelude's cp_free_* definitions).
    import re
    m = re.search(r"^fn cp_(?!free_)", body, re.M)
    section = body[m.start():] if m else body
    names = ["checked_add", "checked_sub", "checked_mul", "mod_i",
             "fdiv_i", "div_i", "div_f", "ix(", "get_unchecked",
             "pow_i", "pow_f"]
    import re as _re
    out = {}
    for name in names:
        n = len(_re.findall(r"\b" + _re.escape(name), section))
        if n:
            out[name.rstrip("(")] = n
    return out


def run():
    binary, lib_path, rustc_version = build_handwritten()
    hw_lib, hw_fns = load_hw(lib_path)

    jitted = {}
    for key, _cat, _label, fn, args, _sym, _kind in CASES:
        jitted[key] = {}
        for col, kwargs in [("copperhead", {})] + [
                (f"forward{level}", {"optimize": level})
                for level in FORWARD_LEVELS]:
            j = cp.jit(fn, **kwargs)
            j(*args)  # compile / warm cache; excluded from timing
            assert j.native_calls >= 1, \
                f"{key}/{col}: Copperhead fell back to Python"
            jitted[key][col] = j
        print(f"{key:24s} warmed plain + forward {FORWARD_LEVELS}")

    # CPython, median of 3, interleaved across cases so a noise burst
    # on this shared vCPU cannot inflate one case's every rep.
    py_times = {key: [] for key, *_ in CASES}
    py_results = {}
    for _rep in range(PYTHON_REPS):
        for key, _cat, _label, fn, args, _sym, _kind in CASES:
            dt, r = timed(fn, args)
            py_times[key].append(dt)
            py_results[key] = r
    for key, *_ in CASES:
        print(f"{key:24s} cpython    median {statistics.median(py_times[key])*1000:9.2f} ms")

    # Native columns interleaved round by round, order rotated so no
    # column always runs first (or last) on a drifting shared vCPU.
    cols = (["copperhead"]
            + [f"forward{level}" for level in FORWARD_LEVELS]
            + ["hw_ctypes", "hw_pure"])
    times = {c: {key: [] for key, *_ in CASES} for c in cols}
    results = {c: {} for c in cols}
    for rep in range(NATIVE_REPS):
        order = cols[rep % len(cols):] + cols[:rep % len(cols)]
        for col in order:
            for key, _cat, _label, _fn, args, _sym, kind in CASES:
                if col in jitted[key]:
                    dt, r = timed(jitted[key][col], args)
                elif col == "hw_ctypes":
                    dt, r = timed(hw_fns[key], args)
                else:
                    out = subprocess.run([binary, "1", key],
                                         capture_output=True, text=True,
                                         check=True).stdout.strip()
                    rec = json.loads(out)
                    dt = rec["median_ns"] / 1e9
                    r = float(rec["result"]) if kind == "float" \
                        else int(rec["result"])
                times[col][key].append(dt)
                results[col][key] = r
        print(f"  native round {rep + 1}/{NATIVE_REPS} done")

    def noop(x):
        return x + 1

    jitted_noop = cp.jit(noop)
    jitted_noop(1)
    overhead = call_overhead(jitted_noop, hw_lib)
    print("call overhead ns:", {k: round(v) for k, v in overhead.items()})

    rows = []
    for key, category, label, fn, args, _sym, kind in CASES:
        row = {"key": key, "category": category, "case": label, "kind": kind,
               "result": repr(py_results[key])}
        ok_all, worst_rel = True, 0.0
        for col in cols:
            ok, rel = close(py_results[key], results[col][key], kind)
            ok_all = ok_all and ok
            worst_rel = max(worst_rel, rel)
        row["equal"] = bool(ok_all)
        row["max_rel_diff"] = worst_rel
        row["python_ms"] = statistics.median(py_times[key]) * 1000
        row["python_best_ms"] = min(py_times[key]) * 1000
        for col in cols:
            row[col + "_ms"] = statistics.median(times[col][key]) * 1000
            row[col + "_best_ms"] = min(times[col][key]) * 1000
        # Headline ratio uses the ctypes column: same boundary, same
        # process, interleaved rounds. The pure column differs only by
        # FFI cost (sub-microsecond here) plus binary-vs-cdylib code
        # layout, which occasionally makes "pure" the slower of the two.
        row["pct_of_handwritten_speed"] = \
            100.0 * row["hw_ctypes_ms"] / row["copperhead_ms"]
        row["copperhead_vs_hw_pure"] = row["copperhead_ms"] / row["hw_pure_ms"]
        row["copperhead_vs_hw_ctypes"] = \
            row["copperhead_ms"] / row["hw_ctypes_ms"]
        row["forward4_pct_of_handwritten_speed"] = \
            100.0 * row["hw_ctypes_ms"] / row["forward4_ms"]
        row["forward4_speedup_vs_plain"] = \
            row["copperhead_ms"] / row["forward4_ms"]
        for level in FORWARD_LEVELS:
            row[f"forward{level}_speedup_vs_plain"] = \
                row["copperhead_ms"] / row[f"forward{level}_ms"]
        row["speedup_vs_python"] = row["python_ms"] / row["copperhead_ms"]
        row["forward4_speedup_vs_python"] = \
            row["python_ms"] / row["forward4_ms"]
        row["generated_helpers"] = helper_census(
            jitted[key]["copperhead"].rust_source(*args))
        row["forward4_helpers"] = helper_census(
            jitted[key]["forward4"].rust_source(*args))
        rows.append(row)
        print(f"{key:24s} py {row['python_ms']:9.2f}  plain "
              f"{row['copperhead_ms']:8.3f}  fwd4 {row['forward4_ms']:8.3f}"
              f"  hw-ctypes {row['hw_ctypes_ms']:8.3f} ms"
              f"  plain {row['pct_of_handwritten_speed']:.0f}% / "
              f"fwd4 {row['forward4_pct_of_handwritten_speed']:.0f}%"
              f" of handwritten  equal={row['equal']}")

    assert all(r["equal"] for r in rows), "result mismatch across columns"
    cpu_model = platform.processor() or ""
    try:
        with open("/proc/cpuinfo") as fh:
            for line in fh:
                if line.startswith("model name"):
                    cpu_model = line.split(":", 1)[1].strip()
                    break
    except OSError:
        pass
    meta = {
        "date": time.strftime("%Y-%m-%d"),
        "cpu": cpu_model,
        "forward_levels": FORWARD_LEVELS,
        "headline_statistic": "median",
        "python": platform.python_version(),
        "platform": f"{platform.system()} {platform.machine()}",
        "cores": os.cpu_count(),
        "rustc": rustc_version,
        "rustc_flags": " ".join(RUSTC_FLAGS),
        "native_reps": NATIVE_REPS,
        "python_reps": PYTHON_REPS,
        "call_overhead_ns": overhead,
        "cases": rows,
    }
    with open(os.path.join(HERE, "results.json"), "w") as f:
        json.dump(meta, f, indent=1)
    write_results_md(meta)
    if "--no-chart" not in sys.argv:
        make_chart(meta)
    print("results.json + RESULTS.md written; all results verified equal")
    return meta


# ---------------------------------------------------------------- chart

def make_chart(meta):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rows = meta["cases"]
    plt.rcParams.update({
        "figure.facecolor": "#14100d", "axes.facecolor": "#14100d",
        "text.color": "#f2e8dc", "axes.labelcolor": "#f2e8dc",
        "xtick.color": "#cbbfa9", "ytick.color": "#cbbfa9",
        "axes.edgecolor": "#5a4a38", "font.size": 11})
    copper, teal, grey, sand = "#e8833a", "#2ec4a6", "#8a7a63", "#d9b380"
    labels = [r["case"] for r in rows]

    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(14, 9.5),
                                  gridspec_kw={"width_ratios": [1.55, 1]})
    y = range(len(rows))
    for off, col, colour, name in (
            (0.30, "python_ms", grey, "CPython"),
            (0.10, "copperhead_ms", copper, "Copperhead plain"),
            (-0.10, "forward4_ms", "#b565d8", "Copperhead forward L4"),
            (-0.30, "hw_ctypes_ms", sand, "hand-written via ctypes")):
        ax.barh([i + off for i in y], [r[col] for r in rows], height=0.18,
                color=colour, label=name)
    ax.set_yticks(list(y))
    ax.set_yticklabels(labels)
    ax.invert_yaxis()
    ax.set_xscale("log")
    ax.set_xlabel(f"milliseconds, median of {meta['native_reps']} native / "
                  f"{meta['python_reps']} CPython (log scale)")
    ax.set_title("Same algorithm, plain vs forward vs hand-written")
    ax.legend(frameon=False, fontsize=9, loc="lower right")

    pct = [r["pct_of_handwritten_speed"] for r in rows]
    pct4 = [r["forward4_pct_of_handwritten_speed"] for r in rows]
    ax2.barh([i + 0.18 for i in y], pct, height=0.34, color=copper,
             label="plain")
    ax2.barh([i - 0.18 for i in y], pct4, height=0.34, color="#b565d8",
             label="forward L4")
    ax2.legend(frameon=False, fontsize=9, loc="lower right")
    ax2.axvline(100, color=teal, linestyle="--", linewidth=1.5)
    ax2.text(98, len(rows) - 0.35, "hand-written = 100%", color=teal,
             fontsize=9, ha="right")
    for i, p in enumerate(pct4):
        ax2.text(p + 1.5, i - 0.18, f"{p:.0f}%", va="center",
                 color="#f2e8dc", fontsize=8)
    ax2.set_yticks(list(y))
    ax2.set_yticklabels([])
    ax2.invert_yaxis()
    ax2.set_xlim(0, max(115, max(pct + pct4) * 1.18))
    ax2.set_xlabel("Copperhead % of hand-written speed")
    ax2.set_title("How close does generated code get?")
    fig.tight_layout()
    out = os.path.join(REPO, "docs", "assets", "handwritten.png")
    fig.savefig(out, dpi=160)
    plt.close(fig)
    print("chart ->", out)


# ------------------------------------------------------------- RESULTS.md

def _fmt(ms):
    return f"{ms:,.3f}" if ms < 10 else f"{ms:,.2f}" if ms < 100 \
        else f"{ms:,.1f}"


def write_results_md(meta):
    rows = meta["cases"]
    by = {r["key"]: r for r in rows}
    oh = meta["call_overhead_ns"]
    pcts = sorted(r["pct_of_handwritten_speed"] for r in rows)
    median_pct = statistics.median(pcts)
    pcts4 = sorted(r["forward4_pct_of_handwritten_speed"] for r in rows)
    median_pct4 = statistics.median(pcts4)
    categories = ", ".join(sorted({r["category"] for r in rows}))
    table = "\n".join(
        f"| {r['case']} | {r['category']} | {_fmt(r['python_ms'])} | "
        f"{_fmt(r['copperhead_ms'])} | {_fmt(r['forward1_ms'])} | "
        f"{_fmt(r['forward4_ms'])} | {_fmt(r['forward5_ms'])} | "
        f"{_fmt(r['hw_ctypes_ms'])} | {_fmt(r['hw_pure_ms'])} | "
        f"{r['pct_of_handwritten_speed']:.0f}% | "
        f"**{r['forward4_pct_of_handwritten_speed']:.0f}%** | "
        f"{r['forward4_speedup_vs_plain']:.2f}× | "
        f"{r['forward4_speedup_vs_python']:.1f}× |"
        for r in rows)
    helpers = "\n".join(
        f"| {r['case']} | " + (", ".join(
            f"`{k}` ×{v}" for k, v in r["generated_helpers"].items())
            or "—") + " |"
        for r in rows)
    md = f"""# Hand-written Rust benchmark

**Question:** how close is Copperhead-generated Rust — plain, and
after the forward optimizer — to Rust a person would write by hand,
across more than the original showcase shapes?

**Answer (measured {meta['date']}): plain Copperhead median
{median_pct:.0f}% of hand-written speed across {len(rows)} cases
({categories}); forward level 4 median {median_pct4:.0f}%.**
Plain ranges {min(pcts):.0f}% ({min(rows, key=lambda r: r['pct_of_handwritten_speed'])['case']})
to {max(pcts):.0f}% ({max(rows, key=lambda r: r['pct_of_handwritten_speed'])['case']});
forward L4 ranges {min(pcts4):.0f}% to {max(pcts4):.0f}% (above 100%
means the optimizer changed the algorithm or removed work the
hand-written baseline still does — see series/dot notes below).
The gap is the price of exact CPython semantics — overflow checks,
floor-division helpers, index validation — plus a fixed
~{oh['copperhead_ns']:.0f} ns ctypes/dispatch cost per call. It is not
interpreter overhead; there is no interpreter left.

![CPython vs Copperhead vs hand-written Rust](../../docs/assets/handwritten.png)

## Method

- Same algorithms and arguments as [`../showcase.py`](../showcase.py)
  (original seven) plus
  [`../extended_workloads.py`](../extended_workloads.py) (branchy,
  string, dict, nested loops, recursion, sorting/searching, matrix,
  parsing, optimizer/list, optimizer/algorithm); the Python column
  runs those exact functions. Every case takes one scalar size
  argument, so no column pays different marshalling.
- Copperhead columns: plain, forward levels 1, 4 and 5 (level 5
  strict — no float-reassociation/approx-math permissions). Native
  call counters are asserted for every Copperhead column.
- Hand-written side: [`handwritten.rs`](handwritten.rs), written
  idiomatically — unsigned types where values can't be negative,
  iterators/slices instead of index arithmetic, a `Body` struct for
  n-body, `bool` sieve flags, wrapping-arithmetic LCG with a mask
  instead of a modulo. No Python-semantics helpers.
- **Algorithm held constant.** No memoised Collatz, bitset sieve,
  blocked/SIMD matmul or fast inverse square root — those would
  measure algorithmic cleverness, not codegen. A hand-written
  production version could go further still; this is the honest
  like-for-like baseline.
- Identical rustc flags both sides (`{meta['rustc_flags']}`), no
  `target-cpu=native` on either side. {meta['rustc']},
  Python {meta['python']}, {meta['platform']}, {meta['cores']} cores,
  CPU: {meta.get('cpu') or 'unknown'}.
- Hand-written code is measured two ways: **pure** (binary, in-process
  timing, no FFI) and **via ctypes** (cdylib, same boundary Copperhead
  crosses). Pure-vs-ctypes isolates the FFI cost; ctypes-vs-Copperhead
  isolates codegen/semantics cost.
- **Median** of {meta['native_reps']} for every native column,
  interleaved round-by-round with rotating order so machine drift
  hits all columns alike; median of {meta['python_reps']} for
  CPython. Best-of values are in `results.json`. Compile
  time excluded everywhere; Copperhead's native-call counter is
  asserted so a silent Python fallback can't fake a number.
- **Results verified equal** across every column: integers exact,
  floats within 1e-12 relative (worst observed
  {max(r['max_rel_diff'] for r in rows):.1e}, from matmul's iterator
  `sum()` grouping partial sums differently — same terms, different
  rounding order).

Reproduce: `python benchmarks/handwritten/bench.py`
(writes `results.json`, this file, and the chart).

## Results (milliseconds, median-of-N)

| workload | category | CPython | plain | forward L1 | forward L4 | forward L5 | hand-written via ctypes | hand-written pure | plain % of hand-written | forward L4 % of hand-written | forward L4 vs plain | forward L4 vs CPython |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
{table}

"% of hand-written speed" is `hand-written via ctypes time /
Copperhead time`: 100% means generated code is exactly as fast
as hand-written code crossing the same boundary. The pure column is
the same code with no FFI at all; it differs from the ctypes column
by less than run-to-run noise at these scales (and is occasionally
the slower of the two — binary-vs-cdylib code layout and a fresh
process per measurement), which is itself the finding: **at
millisecond scale the FFI boundary is not the gap; the generated
code is.**

## Where the gap comes from

### 1. The fixed cost: ctypes + dispatch (~{oh['copperhead_ns']:.0f} ns/call)

A trivial `x + 1` through each boundary, best of 3 × 200k calls:
CPython function call ~{oh['python_ns']:.0f} ns, hand-written via
ctypes ~{oh['hw_ctypes_ns']:.0f} ns, Copperhead ~{oh['copperhead_ns']:.0f} ns
(type specialisation lookup + argument marshalling + error-code
check on top of raw ctypes; profiling attributes it to the Python
wrapper itself — type classification, specialisation lookup,
argument flattening, buffer bookkeeping — not to ctypes or Rust).
Against millisecond-scale workloads this is small —
{oh['copperhead_ns'] / 1e6:.3f} ms against e.g.
{_fmt(by['matmul']['copperhead_ms'])} ms for matmul
({100 * oh['copperhead_ns'] / 1e6 / by['matmul']['copperhead_ms']:.1f}%),
less for everything else here — but it is a hard floor for tiny
functions: a jitted function doing only a few microseconds of work
can be *slower* than plain Python, and the pure-Rust column never
pays it at all. This wrapper cost, not codegen, is the first thing
to optimise for small-function workloads. Marshalling also scales with container arguments
(lists/dicts are copied across; every case here passes one scalar
size and builds containers internally, so that cost is *not* in
this table).

### 2. Exact-semantics helpers in the hot loop

What the generated body actually calls, per case (counted in
`f.rust_source()`):

| workload | semantics helpers in plain generated body |
|---|---|
{helpers}

Extended-case notes:

- **String checksum / parse ints** are the weakest shapes: CPython
  strings cross as `Vec<u32>` code points and per-character indexing,
  `ord`, and comparisons keep semantics helpers in the loop, while
  hand-written Rust scans bytes. Forward levels do not close this.
- **Dict counter above 100%** is real but specific: Copperhead's
  typed dict hash index beats std `HashMap`'s SipHash for small int
  keys; a hand-written version with a faster hasher would differ.
- **Series sum:** forward L4 substitutes the O(1) closed form
  ({by['series_sum']['forward4_speedup_vs_plain']:.0f}× vs plain).
  Hand-written `(1..=n).sum()` is also closed-formed by LLVM, so its
  ~microsecond time is mostly call overhead — the 8%-style ratio
  there measures dispatch, not loop code.
- **Forward regressions are shown, not hidden:** insertion sort and
  Mandelbrot measure slower at L4 than plain in this run; where
  rustc already optimizes the plain form, extra transforms can hurt
  code layout. Levels 1/5 columns let readers see that directly.

Per original case:

- **fib ({by['fib']['pct_of_handwritten_speed']:.0f}%)** — structural: ~2.7M recursive calls, each returning
  `Result<i64, i32>` with a recursion-depth guard and a
  `checked_add` whose error must propagate with `?`. Hand-written
  fib is a bare `u64` add. Nothing here is wasted work exactly —
  overflow must be caught so the call can re-run in Python and
  return the true big int — but per-call it is pure tax, and fib is
  nothing but calls.
- **Collatz ({by['collatz']['pct_of_handwritten_speed']:.0f}%)** —
  `n // 2` and `n % 2` become `fdiv_i`/`mod_i` helpers implementing
  CPython floor semantics (Rust `/` truncates toward zero; wrong for
  negatives), plus `checked_mul`/`checked_add` on `3n + 1`.
  Hand-written uses `u64`, where truncation *is* floor division and
  overflow wraps silently in release mode. The translator cannot
  prove `n` stays non-negative, so it pays for the general case
  every iteration.
- **Monte Carlo ({by['monte_carlo_pi']['pct_of_handwritten_speed']:.0f}%)** —
  Same story in the LCG: `checked_mul`, `checked_add`, then `mod_i`
  for `% 2147483648`, where hand-written masks with `& 0x7fff_ffff`
  on a wrapping `u32`. `div_f` also checks the float divisor for
  zero (CPython raises; Rust would produce `inf`).
- **Sieve ({by['sieve']['pct_of_handwritten_speed']:.0f}%)** — two
  costs: Python's `[1] * n` is a `list[int]`, so generated flags are
  `i64` — 40 MB touched where hand-written `bool` flags are 5 MB,
  8× the memory traffic on a memory-bound loop — and every index
  goes through `ix()` (negative-index adjustment + range check)
  before the `get_unchecked` access. The bounds check itself is
  paid once per access, not twice, but `ix()` is still a call the
  hand-written iterator version doesn't make.
- **Mandelbrot ({by['mandelbrot']['pct_of_handwritten_speed']:.0f}%)** —
  mostly float arithmetic both sides, so this is close to the
  codegen ceiling: remaining gap is `checked_add` on the iteration
  counter and total, correctly-rounded `div_i` per pixel (the
  Python recomputes `ci` inside the inner loop, so the generated
  code does too; hand-written hoists it per row), and range-loop
  machinery vs iterators. rustc erases most of the mechanical
  verbosity.
- **Matmul ({by['matmul']['pct_of_handwritten_speed']:.0f}%)** —
  generated code recomputes `i * n + j` with checked arithmetic and
  validates each index with `ix()`; hand-written walks
  `chunks_exact` rows and slices, so bounds are proven once per row
  and the inner loop is a clean iterator `sum()` with no per-element
  index validation. The `% 97` / `% 89` initialisation also
  goes through `mod_i`.
- **N-body ({by['nbody']['pct_of_handwritten_speed']:.0f}%)** —
  Python's parallel lists (`x[i]`, `y[i]`, `vx[i]`…) stay parallel
  `Vec<f64>`s with an `ix()` validation per access; hand-written
  uses a `[Body; 5]` array of structs, where constant-size indexing
  needs no checks and state sits in registers/cache lines together.
  The `sqrt`/division core is identical machine code either way.

### 3. What is *not* in the gap

- **No interpreter, no boxing, no GC** — generated code is plain
  `i64`/`f64`/`Vec` Rust at the same `-O3`. The redundant casts and
  double parentheses in the generated source are erased by rustc.
- **Overflow checks are branches, not traps** — `checked_add` is an
  add plus a predictable not-taken branch; the cost is that it
  blocks some vectorisation and keeps `Result` plumbing alive, not
  the check itself.
- **Bounds checks are single** — `ix()` validates, then
  `get_unchecked` accesses; there is no second check to remove.

## Honest bottom line

Plain generated code lands at {min(pcts):.0f}–{max(pcts):.0f}% of
hand-written speed (median {median_pct:.0f}%); forward L4 lands at
{min(pcts4):.0f}–{max(pcts4):.0f}% (median {median_pct4:.0f}%) on
identical algorithms, while staying bit-exact with CPython semantics —
including the cases hand-written Rust gets "wrong" for Python
(negative floor division, big-int overflow, `IndexError`). Closing
the rest would mean proving properties the translator currently
can't (non-negativity for floor-div elision, index ranges for
`ix()` elision, no-overflow for unchecked arithmetic) — an
optimiser's job, and each proof has to be exactly right or the
never-silently-wrong guarantee breaks. If you need the last
{max(0, 100 - median_pct4):.0f}%, write the Rust by hand; if you need your
Python to run {min(r['forward4_speedup_vs_python'] for r in rows):.0f}–{max(r['forward4_speedup_vs_python'] for r in rows):.0f}×
faster without leaving Python, that's the trade on offer.
"""
    with open(os.path.join(HERE, "RESULTS.md"), "w") as f:
        f.write(md)


if __name__ == "__main__":
    run()
