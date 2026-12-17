<div align="center">

# 🐍 Copperhead

### Write Python. Run Rust.

**One decorator compiles your Python function to native Rust — exact CPython semantics, or it falls back loudly. Never silently wrong.**

[![PyPI](https://img.shields.io/pypi/v/copperhead-rust-python?color=orange&logo=pypi&logoColor=white)](https://pypi.org/project/copperhead-rust-python/)
[![Python](https://img.shields.io/badge/python-3.9%2B-blue?logo=python&logoColor=white)](https://python.org)
[![Rust](https://img.shields.io/badge/compiled%20with-rustc-dea584?logo=rust&logoColor=white)](https://rustup.rs)
[![Tests](https://img.shields.io/badge/tests-300%20passing-brightgreen)](https://github.com/unaveragetech/copperhead-rust-python/tree/main/copperhead/tests)
[![License](https://img.shields.io/badge/license-SDUC%201.1-green)](https://github.com/unaveragetech/copperhead-rust-python/blob/main/LICENSE)

</div>

```python
import copperhead as cp

@cp.jit                      # that's the whole API
def collatz_total(limit):
    best = 0
    for start in range(1, limit):
        n, steps = start, 0
        while n != 1:
            n = n // 2 if n % 2 == 0 else 3 * n + 1
            steps += 1
        best = max(best, steps)
    return best

collatz_total(300_000)       # 1st call: compiles (~1 s, cached on disk). Every later call: native.
```

## 📈 Growth

![Copperhead](docs/copperhead-hero.webp)

![Growth animation](docs/growth-animation.gif)

![Copperhead growth chart](docs/growth-chart.png)

### Two days, twenty-three releases, and a goal I'm still not sure of

I'm Jesse. I build things, mostly by arguing with them until they work. Copperhead started as a simple enough idea — take a Python function, compile it to Rust, go fast — and for the first day that's honestly all it was. It worked, too. N-body 62×, Monte Carlo 60×, the kind of numbers that make you grin at your screen at 1am.

Then I did something either very smart or very stupid: I handed the whole thing to an accredited external expert and asked them to break it.

![The loop](docs/loop-illustration.webp)

Not review it. Break it. Every release, I'd ship the full bundle — wheel, tests, benchmarks, a manifest with hashes so nothing could be quietly swapped — and back would come a breakdown. Not opinions. Counts. "538 of 538 passed. Also, here's a function where your compiler returns the wrong object." Minimal reproducers, root causes, the works. And every round, the expert reran every previous round's tests unchanged, so I couldn't fix one thing by quietly breaking another. The regression pile grew from 72 checks to 816, and by the end all of them passed, every time.

What was the goal? Honestly, I'm still not sure. Faster Python? Sure, and we got that — string checksum ended up around 70–87× CPython and roughly 10× Numba, which still surprises me. But somewhere around release fifteen the goal quietly changed. It stopped being "compile Python to Rust" and became "never, ever return a wrong answer." Exact semantics or a loud decline. Mutations that survive the trip. Warnings that fire exactly once. Objects that are the *same object* when Python says they should be, down to the sign of a zero and the payload of a NaN. Nobody sane optimizes for that. We did it anyway, because the expert kept finding the places where we hadn't, and each time the fix wasn't a patch — it was new infrastructure. A unified numeric type system. A trust boundary that never executes your code to decide if it's safe. Alias analysis. An outcome verifier. A tournament where Python, Rust, and Numba compete per function and the fastest *correct* one wins — including, sometimes, plain Python, which beat us honestly on dot products and still does.

Twenty-three releases in two days. The test suite went from 212 to 540, and every one of those tests exists because something, somewhere, was wrong first. That's the chart above. It looks like growth. It felt like being chased.

Would I do it again? The loop — build, ship, get broken by someone smarter than my test suite, fix the class not the instance — is the most efficient correctness engine I've ever run. A full cycle took twenty to forty minutes. But it has diminishing returns, and we found them: the last findings were about object identity in corners most programs will never visit. At some point you have to decide the snake is long enough.

Copperhead is, for now, done at 1.3.13. What's left is written down plainly in the docs — no dtype-aware lowering yet, tournament startup that takes seconds on big workloads, a hybrid mode that isn't yet what the name promises. If I come back to it, that's where it starts. And maybe, eventually, a fork of llama.cpp baked in and optimized the same way: handed to an expert, broken properly, fixed honestly.

I never did figure out the goal. But the thing works, it never lies about what it can't do, and the chart is real. That'll do.

— Jesse, with thanks to the accredited external expert who broke it eleven times

📄 **White paper:** [Copperhead: A Quest Without a Goal](docs/WHITEPAPER.md) — the full story of the research loop, all twenty-four releases, two robots, and one ouroboros.

## ⚡ Benchmarks

Measured 2026-12-16, Python 3.12.3, Linux x86_64, best of 3, compile excluded, results verified equal (`python benchmarks/jit_bench.py`):

| case | CPython | `@cp.jit` | speed-up | |
|---|---:|---:|---:|---|
| fib(30) | 181 ms | 8.4 ms | **22×** | `██████████████████████` |
| Collatz up to 300,000 | 3,790 ms | 120.7 ms | **31×** | `███████████████████████████████` |
| Mandelbrot 300×300 | 509 ms | 11.9 ms | **43×** | `███████████████████████████████████████████` |
| Sieve of Eratosthenes, n = 5M | 775 ms | 87.7 ms | **9×** | `█████████` |

Speed-ups depend on the workload; code dominated by calls into other libraries will not speed up.

**[📊 Full showcase](SHOWCASE.md)** — N-body at 60×, Monte Carlo π at 62×, forward optimizer up to 700× on algorithmic shapes, raytracing, thread scaling, and a tour of every feature, all measured with results verified equal. Also measured there: against **hand-written Rust** on identical algorithms, generated code runs at a median **60% of hand-written speed plain, 62% with the forward optimizer** (17 workloads) — the itemised price of exact CPython semantics ([full analysis](benchmarks/handwritten/RESULTS.md)). Below: a real-time Mandelbrot animation computed frame by frame by one Python function — **CPython 1.0 fps, Copperhead 38.3 fps**:

![Real-time race: CPython vs Copperhead](https://raw.githubusercontent.com/unaveragetech/copperhead-rust-python/main/docs/assets/realtime-race.gif)

**[▶ Watch the animation live](https://unaveragetech.github.io/copperhead-rust-python/realtime.html)** · **[▶ Comparison gallery](https://unaveragetech.github.io/copperhead-rust-python/gallery.html)** · **[▶ Side-by-side execution viewer](https://unaveragetech.github.io/copperhead-rust-python/viewer.html)** — watch both execute, read the generated Rust.

## 🚀 Quick start

```bash
pip install copperhead-rust-python     # imported as `copperhead`
# or straight from GitHub:
pip install git+https://github.com/unaveragetech/copperhead-rust-python.git
```

📦 **Everything in one zip:** [**copperhead-1.3.13-bundle.zip**](https://github.com/unaveragetech/copperhead-rust-python/releases/download/v1.3.13/copperhead-1.3.13-bundle.zip) (922 KiB) — the exact PyPI sdist + wheel (sha256-verified, listed in its `MANIFEST.txt`), README/SHOWCASE, the [hand-written Rust benchmark](benchmarks/handwritten/RESULTS.md) with source and chart, the [forward optimizer docs](docs/OPTIMIZER.md), runnable examples, and the license. The Rust toolchain is not in the zip (hundreds of MB, platform-specific — install `rustc` via [rustup.rs](https://rustup.rs) instead; details in the bundle's `README-BUNDLE.md`). Regenerate it with `python benchmarks/make_bundle.py`.

Copperhead needs `rustc` ([rustup.rs](https://rustup.rs)) to compile. Check with:

```bash
python -c "import copperhead as cp; print(cp.rust_available())"   # -> True
```

Without `rustc` everything still works — decorated functions simply run as plain Python. Requires Python 3.9+; the full test suite passes on CPython 3.11, 3.12 and 3.13, and CI runs 3.10–3.13 on every push. Compiled libraries are cached in `~/.cache/copperhead` (Windows: `%LOCALAPPDATA%\copperhead`; override with `COPPERHEAD_CACHE`, wipe with `cp.clear_cache()`).

## 🔧 How it works

```mermaid
flowchart LR
    A["@cp.jit function"] --> B["First call:<br/>specialise on argument types"]
    B --> C["Translate Python AST<br/>to Rust source"]
    C --> D["rustc compiles<br/>a native library"]
    D --> E["Cached on disk,<br/>called via ctypes"]
    E --> F["GIL released:<br/>threads scale across cores"]
    C -. "can't reproduce exactly" .-> G["Fall back to plain Python<br/>+ one CopperheadWarning"]
```

- **No annotations needed.** The function is specialised on the runtime types of its arguments (`int`, `float`, `bool`, `str`, `dict[int|str, int|float]`, `list[int]`, `list[float]`, `array.array`, 1-D numpy arrays).
- **Python semantics, exactly.** Floor division/modulo, negative indexing, `**`, chained comparisons and `int` overflow behave like CPython (integers are overflow-checked; if a value outgrows 64 bits the call is transparently re-run in Python and returns the big int).
- **Never silently wrong.** Anything the translator cannot reproduce exactly (try/except, classes, `print`, `isinstance`, returning a dict, ...) makes the function run as plain Python and emits **one** `CopperheadWarning` that says why. `@cp.jit(strict=True)` turns that into an error instead. Errors at run time in native code (zero division, bad index, overflow) re-run the call in Python so you get the real exception.
- **Real parallelism.** Native calls release the GIL, so threads running compiled functions scale across cores.
- **Zero setup beyond Rust.** Only `rustc` — no cargo project, no crates, no PyO3. The compiled library is loaded with `ctypes`.

## 🎛️ Decorators

| decorator | meaning |
|---|---|
| `@cp.jit` / `@cp.compile` | compile on first call (both spellings, with or without `()`) |
| `@cp.jit(strict=True)` | raise `cp.Unsupported` instead of falling back to Python |
| `@cp.jit(eager=True)` | compile at import time; sample arguments are synthesized from annotations/defaults (`x: int`, `xs: list[int]`, ...) so differential verification still runs; a parameter that can be neither annotated nor defaulted raises loudly |
| `@cp.jit(sample_args=(1, 2.0))` | compile at import time from example arguments; with `optimize=`, the candidate must pass branch-aware differential verification before it is accepted |
| `f.compile((1, 2.0))` | same eager compile, triggered explicitly after decoration |
| `@cp.no_gil` | same, and documents that the function is meant to be run from threads |

Introspection: `f.explain(*args)` (why is it / isn't it compiled), `f.rust_source(*args)` (the generated Rust), `f.py_func` (the original), `f.native_calls` / `f.python_calls`. Set `COPPERHEAD_DISABLE=1` to run everything as plain Python.

## ✅ Supported subset

| Compiles natively | Falls back to Python (with one warning) |
|---|---|
| `int` / `float` / `bool` scalars | classes |
| `list[int]`, `list[float]`, `list[str]`, `array.array`, 1-D numpy arrays | `print`, I/O |
| `if` / `while` / `for … in range()` / `for x in list`, `break` / `continue`, generators (`yield`/`yield from`, materialised on first `next()`; infinite and `x = yield` fall back) | `isinstance`, `with` |
| `enumerate(xs[, start])`, `zip(xs, ys)`, list/dict comprehensions | aliasing assignment `a = b` for lists/dicts (use `.copy()`) |
| local lists (`[0] * n`, `append`, indexing), tuple swaps | anything not reproducible exactly |
| tuples of scalars: return, index, unpack, arguments | nested tuples / tuples of lists |
| list slicing `xs[a:b:c]` + slice assignment + `del xs[i]` / `del xs[a:b]` | |
| membership `x in xs` / `x not in xs` (exact int/float equality) | |
| returning `str`, `list[int]`, `list[float]` (incl. slices, concat, repetition) | |
| `str`: full method set — case (`upper`/`lower`/`title`/`capitalize`/`swapcase`/`casefold`, exact Unicode incl. ß→SS and final sigma), `split`/`rsplit`/`splitlines`, `join`, `strip` family, `replace`, search with bounds + tuple args, `partition`, `removeprefix`/`suffix`, padding, `expandtabs`, all `is*` predicates, `format`/`format_map`/f-strings (full format-spec), `encode`/`decode` (utf-8/ascii/latin-1), `translate`/`maketrans`, `repr`/`ascii`/`str` — tables generated from CPython's own unicodedata | `encode`/`decode` other codecs; dynamic `format` templates |
| `dict[int, int|float]` / `dict[str, int|float]`: arguments, locals, literals, returning dicts, `d[k]`, `d.get(k, default)`, `k in d`, `len`, iteration in insertion order, mutation (`d[k]=v`, `del`, `pop`, `setdefault`, `update`, `clear`, `copy`) | empty dicts without annotation (types unknowable), float/bool keys or values |
| mutating list/dict arguments (`append`/`extend`/`insert`/`remove`/`pop`/`sort`/`reverse`/`clear`, item/slice assignment, `+=`, `*=`, `|=`): changes visible to the caller, identity preserved | same container passed twice, or array/numpy mutation (runs in Python, exact) |
| `len`, `abs`, `min`, `max` (incl. `min/max(list)`), `sum()` of int lists | |
| `round(x)` (half-to-even), `q, r = divmod(a, b)` | `round(x, ndigits)` |
| `int()`, `float()`, `bool()`, `math.*` (sqrt, sin, cos, exp, log, floor, ceil, …) | |
| calls to other functions in the same module, recursion included | |
| `try`/`except`/`else`/`finally`, `raise` (with message), bare re-raise, `assert` — handlers run natively; uncaught errors re-run in Python for the genuine exception | user-defined exception classes |

Functions must not do I/O; list/dict argument mutation is supported via copy-back (identity preserved, snapshot/restore if the native call errors and Python re-runs). Dict lookup is a
linear scan for small dicts; above 64 entries the compiled function builds
an open-addressing hash index once at entry (O(n) build, O(1) average
lookup), so hot-loop lookups into large tables stay fast — measured on a
10,000-entry str dict, 20,000 lookups: 430ms → 13ms. Iteration order is
insertion order either way. Strings cross the
boundary as code points, so indexing/length/order match CPython for all of
Unicode. Compiled libraries are cached by content hash (source + rustc
version + flags) in `~/.cache/copperhead`, stripped (~0.3MB each),
pruned LRU-style under a size cap (`COPPERHEAD_CACHE_MAX_MB`, default
512), and concurrent compiles of the same function are serialised.

## 🖥️ CLI

```bash
copperhead --version
copperhead doctor       # rustc availability + cache state
copperhead cache info   # compile-cache size
copperhead cache clear
```

## 🧪 Testing

```bash
python -m pytest copperhead/tests
python benchmarks/jit_bench.py      # speed, with result-equality checks
```

Includes differential tests that run each function in Python and in Rust and compare results *and* exceptions, fuzz tests against CPython (generated expressions, overflow, negative div/mod, zero division, empty lists), and cache behaviour tests.

## 🗺️ More

- 📋 [Roadmap](ROADMAP.md) — what's next
- 📝 [Changelog](CHANGELOG.md)
- 📦 [PyPI: copperhead-rust-python](https://pypi.org/project/copperhead-rust-python/)
- 🐛 [Issues](https://github.com/unaveragetech/copperhead-rust-python/issues)

## 📄 License

SDUC 1.1 — see [LICENSE](LICENSE).

## Numba engine + multi-backend tournament (1.3.0)

Copperhead coordinates multiple native engines; it does not use Numba
as a pre-optimizer for Rust codegen (Numba's typed IR is LLVM-oriented
and adds nothing the Rust translator's own type specialisation does
not already derive).  Where Numba genuinely helps:

- **Second engine:** `@cp.jit(engine="numba")` runs Numba `njit`
  (optional dependency: `pip install copperhead-rust-python[accelerated]`),
  differentially verified against CPython on the sample plus
  branch-aware probe variants before first use per specialisation.
  `fastmath` stays off unless you grant the level-5 float permissions.
  `parallel=True`/`simd=True` enables `njit(parallel=True)` for
  `numba.prange` loops.
- **Tournament:** `@cp.jit(engine="auto", optimize="forward")` (or
  `backend="hybrid"`, `autotune=True`) measures the verified Rust and
  Numba candidates on your actual first-call arguments and keeps the
  faster per specialisation.  Default remains Rust: auto compiles
  both engines, a cost not everyone wants on every function.
- **Analysis bridge:** `fn.optimization_report(*args)` returns the
  unified IR (loops/calls/globals/hints) enriched with Numba typed-IR
  facts (CFG blocks via Numba's bytecode interpreter, typed signature)
  intercepted before LLVM lowering.  `fn.backend_comparison()` shows
  tournament timings; `fn.export_rust(*args)` is the readable export.
- **Semantic compatibility layer (1.3.2):** CPython remains the
  authority.  Integer overflow is guarded by interval analysis on
  the actual arguments (unsafe calls fall back, never wrap);
  container mutation is transactional (Numba runs on copies,
  copy-back exactly once after verified success); returning a
  parameter preserves object identity; scalar globals are guarded
  and recompiled when they change; bounds checking is on.  Functions
  whose semantics Numba cannot preserve (impure calls, closures,
  aliasing) decline the Numba candidate conservatively.
- **While-loop growth + strings/dicts (1.3.3):** Collatz-style
  integer growth runs in Numba behind iteration-top overflow
  guards (threshold chosen so one iteration provably stays in
  int64; a tripped guard falls back transactionally, never wraps);
  counter while loops are proved by trip count.  `str` arguments
  and homogeneous `dict` arguments (typed-Dict copies,
  transactional copy-back preserving identity and key order) are
  eligible; mixed-type/empty dicts decline precisely.
- Graceful absence: without Numba installed, `engine="numba"` warns
  once and runs Python; `engine="auto"` uses Rust.  Never an import
  error, never silently wrong.

Measured comparison (median of 5, compile excluded, fastmath off,
results verified equal, shared VM so variance is large;
`benchmarks/numba_benchmark.py`, `benchmarks/numba-results.json`):
Numba wins raytrace/Mandelbrot/Collatz, forward Rust wins Monte
Carlo/dot/series, plain Rust wins sieve/matmul, fib recursion is
Rust-only (Numba declines untyped recursion).  The tournament picks
per-function instead of betting on one engine.

