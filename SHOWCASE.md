<div align="center">

# 🐍 Copperhead Showcase

### Write Python. Run Rust. Here's the proof.

**One decorator. Native speed. Exact CPython semantics — or a loud fallback. Never silently wrong.**

</div>

Every number on this page was measured in one run of
[`benchmarks/showcase.py`](benchmarks/showcase.py) on 2026-12-16 with Copperhead 1.2.7:
Python 3.12.3, Linux x86_64, 4 cores, rustc 1.100.1. Each case ran in pure
Python and under `@cp.jit`, **results verified equal**, best of 3, compile
time excluded from the speed-up (and reported separately below).
Reproduce it yourself:

```bash
pip install copperhead-rust-python matplotlib
python benchmarks/showcase.py --charts
```

📦 Or grab everything at once: [**copperhead-1.3.13-bundle.zip**](https://github.com/unaveragetech/copperhead-rust-python/releases/download/v1.3.13/copperhead-1.3.13-bundle.zip) (922 KiB) — exact PyPI sdist + wheel with sha256 manifest, this showcase, the hand-written Rust benchmark (source, results, chart), forward optimizer docs, and runnable examples. `rustc` itself is not bundled; install it via [rustup.rs](https://rustup.rs).

## ⚡ Headline results

| workload | CPython | `@cp.jit` | speed-up |
|---|---:|---:|---:|
| N-body gravity, 20,000 steps | 223 ms | 3.7 ms | **60.4×** |
| Monte Carlo π, 2M samples | 1,300 ms | 21.0 ms | **62.0×** |
| Matrix multiply 90×90×90 | 87 ms | 1.3 ms | **68.3×** |
| Collatz up to 300,000 | 3,719 ms | 101.1 ms | **36.8×** |
| Mandelbrot 400×400 | 1,566 ms | 48.6 ms | **32.2×** |
| fib(30), plain recursion | 179 ms | 8.5 ms | **21.0×** |
| Sieve of Eratosthenes, n = 5M | 904 ms | 87.1 ms | **10.4×** |
| Raytrace grid 400×400 | 114 ms | 14.8 ms | **7.7×** |

![The race: Collatz, Python vs Copperhead](docs/assets/race.gif)

![Speed-up by workload, animated](docs/assets/speedup-animated.gif)

**[▶ Side-by-side execution viewer](https://unaveragetech.github.io/copperhead-rust-python/viewer.html)**
— pick a workload, press run, watch both panels execute in true proportion
with live counters, then read the Python next to the actual generated Rust.
Works as a local file too: [`docs/viewer.html`](docs/viewer.html). Regenerate
everything with `python benchmarks/animated.py`.

## 🎬 Real-time animation: 1 fps vs 38 fps

Benchmarks are numbers. This is a movie. One Python function draws a
morphing Mandelbrot zoom through Seahorse Valley — orbit-trap glow, a
travelling wave field, smooth escape-time banding — up to **220 iterations
for every one of 176×132 pixels, recomputed from scratch every frame**.
The zoom breathes, the centre drifts, the colours cycle. Nothing is
pre-rendered in the measurement: every frame is the function running.

![Real-time race: CPython vs Copperhead](docs/assets/realtime-race.gif)

| | CPython | `@cp.jit` |
|---|---:|---:|
| ms per frame | 982 ms | 26.1 ms |
| frames per second | **1.0 fps** | **38.3 fps** |
| frames measured | 48 | 120 |

**37.6× faster** — the difference between a slideshow and an animation.
Sampled frames from both sides were verified **exactly equal**, pixel for
pixel: same function, same output, one decorator.

**[▶ Watch it live](https://unaveragetech.github.io/copperhead-rust-python/realtime.html)**
— play/pause, true-proportion or synced playback, live frame counters, and
the full source underneath. Works as a local file too:
[`docs/realtime.html`](docs/realtime.html).

```python
import math
import copperhead as cp

def render_frame(w, h, t):
    out = [0.0] * (w * h)
    zoom = 0.38 + 0.20 * math.sin(t * 0.30)
    cx = -0.745 + 0.05 * math.sin(t * 0.17)
    cy = 0.113 + 0.035 * math.cos(t * 0.13)
    for py in range(h):
        ci = cy + (py / h - 0.5) * 2.0 * zoom
        for px in range(w):
            cr = cx + (px / w - 0.5) * 2.0 * zoom * w / h
            zr = zi = 0.0
            it = 0
            trap = 1e9
            while zr * zr + zi * zi <= 16.0 and it < 220:
                tmp = zr * zr - zi * zi + cr
                zi = 2.0 * zr * zi + ci
                zr = tmp
                it += 1
                trap = min(trap, zr * zr + zi * zi)
            # ... smooth escape banding + orbit-trap glow + wave field
            out[py * w + px] = shade
    return out

jitted = cp.jit(render_frame)   # 1.0 fps -> 38.3 fps
```

Full function, measurement, GIF and viewer generation:
[`benchmarks/realtime_showcase.py`](benchmarks/realtime_showcase.py).

![CPython vs Copperhead](docs/assets/python-vs-jit.png)

That's not a micro-benchmark trick. The N-body case is a real 5-body
gravitational simulation — pairwise forces, `sqrt` per interaction, 20,000
integration steps. The raytracer solves a quadratic per pixel and shades by
surface normal. The Monte Carlo case runs a 2-million-iteration LCG. Same
source code both ways; the only difference is one decorator:

```python
import copperhead as cp

@cp.jit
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

monte_carlo_pi(2_000_000)   # 3.140472 — identical result, 60× faster
```

## 🧵 Real parallelism: the GIL is released

Native calls release the GIL, so threads running compiled functions scale
across cores. Fixed work — 4× Mandelbrot 300×300 — split across threads,
best of 3:

| threads | time | speed-up |
|---:|---:|---:|
| 1 | 116 ms | 1.0× |
| 2 | 67 ms | 1.7× |
| 4 | 69 ms | 1.7× |

![Thread scaling](docs/assets/thread-scaling.png)

Honest note: this machine has 4 shared vCPUs, and scaling flattened after
2 threads in this run. The mechanism is real (pure-Python threads would not
speed up at all); how far it scales is your hardware's business.

## 🔨 Compile once, run native forever

The first call specialises on your argument types, translates the AST to
Rust, and compiles it with `rustc`. The library is cached on disk
(`~/.cache/copperhead`, LRU-pruned), so later processes skip straight to
native code.

![Compile vs call](docs/assets/compile-vs-call.png)

## 🎛️ Feature tour

Everything below is runnable code from
[`benchmarks/showcase.py`](benchmarks/showcase.py) — the feature tour prints
each result, and every one of these ran natively in the measured run.

### Scalars, divmod, round, abs

```python
@cp.jit
def scalars(a, b):
    q, r = divmod(a, b)
    return q * 100 + r + round(2.5) + abs(-3)
scalars(97, 10)        # 912 — round() is half-to-even, exactly like CPython
```

### Lists: slicing, append, concatenation, return

```python
@cp.jit
def lists(xs):
    ys = xs[1:][::-1]          # exact CPython slice clamping, negative step
    ys.append(99)
    return ys + [0, 0]         # lists come back across the boundary
lists([1, 2, 3, 4])    # [4, 3, 2, 99, 0, 0]
```

### Tuples: return, index, unpack

```python
@cp.jit
def tuples(xs):
    lo, hi = min(xs), max(xs)
    pair = (lo, hi)
    return pair[1] - pair[0], lo + hi
tuples([5, 2, 9, 1])   # (8, 10)
```

### Membership

```python
@cp.jit
def membership(xs, needle):
    return needle in xs and needle + 1 not in xs
membership([10, 20, 30], 20)   # True
```

### Strings: Unicode-exact, slice, concat, return

Strings cross the boundary as code points, so `len`, indexing, slicing and
ordering match CPython for all of Unicode — lone surrogates included.

```python
@cp.jit
def strings(s):
    return s[1:4] + "-" + s[-2:]
strings("copperhead")          # 'opp-ad'

@cp.jit
def string_ops(s):
    return len(s) * 100 + s.find("head") + s.count("p") + (1 if s.startswith("cop") else 0)
string_ops("copperhead")       # 1009
```

Also supported: iteration, all comparisons, substring membership,
repetition, `endswith`/`index`, `ord`/`chr`, `min`/`max`, `enumerate`/`zip`
over strings, passing strings to compiled callees.

### Dicts: typed lookup tables, hash path for large dicts

`dict[int, int|float]` and `dict[str, int|float]`, insertion order
preserved. Above 64 entries an open-addressing hash index is built at entry;
below that, linear scan. Missing keys re-run in Python so you get the
genuine `KeyError`.

```python
prices = {f"item{i}": i * 3 for i in range(500)}

@cp.jit
def dicts(d, key):
    total = d.get(key, -1)
    for k, v in d.items():
        if k == key:
            total += v
    return total + (1000 if key in d else 0) + len(d)
dicts(prices, "item42")        # 1752
```

### enumerate, zip, math.\*, recursion

```python
@cp.jit
def loops(xs, ys):
    total = 0
    for i, x in enumerate(xs):
        total += i * x
    for x, y in zip(xs, ys):
        total += x - y
    return total
loops([1, 2, 3], [4, 5, 6])   # -1

@cp.jit
def mathy(x):
    return math.sqrt(x) + math.sin(x) + math.exp(-x) + math.floor(x * 1.5)
mathy(2.0)                     # 5.458846...

@cp.jit
def fact(n):
    return 1 if n <= 1 else n * fact(n - 1)
fact(20)                       # 2432902008176640000
```

### Fallback: never silently wrong

Anything the translator cannot reproduce exactly — `print`, classes,
try/except, returning a dict — runs as plain Python and emits **one**
`CopperheadWarning` saying why. Measured in the showcase run:

```
fallback result: 42
fallback warning: copperhead: 'fallback_demo' runs as plain Python:
  expression statements (calls with side effects, print, ...) are not supported
```

Want a hard error instead? `@cp.jit(strict=True)` raises `Unsupported`.
Runtime errors in native code (zero division, bad index, 64-bit overflow,
missing dict key) re-run the call in Python, so you always get the real
CPython exception — and the real big-int result when a value outgrows
64 bits.

### CLI

```bash
$ copperhead doctor
copperhead-rust-python 1.0.0
rustc: available
cache: ~/.cache/copperhead (475 files, 536.1 MB)

$ copperhead cache info
$ copperhead cache clear
```

## 🔍 Code comparison: what the translator actually emits

No hand-written Rust below — every line is captured from
`f.rust_source(*args)`, the same source `rustc` compiles. A compiled
function is ~298 lines of Rust: a shared 262-line prelude of
checked-arithmetic helpers plus a ~35-line body per function. You never
write or maintain it; it's cached on disk by content hash.

### Collatz: 10 lines of Python → 35-line Rust body (37.8×)

| Python | Generated Rust | What happened |
|---|---|---|
| `def collatz(limit):` | `fn cp_collatz_1(mut limit: i64, __d: u32) -> R<i64>` | **Type specialisation**: first call saw an `int`, so this specialisation is `i64` in, `i64` out. `R<T> = Result<T, i32>` carries error codes back. `__d` is a recursion-depth guard. |
| `best = 0` | `let mut best: i64 = 0; … best = (0i64);` | Every local is declared up front with its inferred type, then assigned. Verbose, mechanical, zero guesswork. |
| `for start in range(1, limit):` | `let mut __i1: i64 = 1; let __e2 = limit; let __s3 = 1; loop { if __dn4 \|\| !(__i1 < __e2) { break; } … }` | `range` becomes an explicit counter loop handling negative steps and step-0 (`Err(2)` → re-run in Python for the real `ValueError`). |
| `n = n // 2 if n % 2 == 0 else 3 * n + 1` | `n = if mod_i(n, 2)? == 0 { fdiv_i(n, 2)? } else { ck(ck(3i64.checked_mul(n))?.checked_add(1))? };` | **Exact semantics**: `//` and `%` are helpers implementing CPython floor division/modulo (Rust's `/` truncates toward zero — wrong for negatives). `checked_mul`/`checked_add` mean overflow returns an error code and the call **re-runs in Python**, returning the true big int. |
| `best = max(best, steps)` | `best = { let __m5 = best; let __m6 = steps; if __m6 > __m5 { __m6 } else { __m5 } };` | `max` inlined as a comparison — no call overhead, NaN fold order preserved for floats. |
| `return best` | `return Ok(best);` + `pub extern "C" fn cp_entry(a0: i64, err: *mut i32) -> i64` | **ctypes boundary**: one C-ABI entry point; errors write a code through `err` instead of unwinding across FFI. The call releases the GIL, so threads scale. |

### Monte Carlo π: where the 60.5× comes from

```python
state = (1103515245 * state + 12345) % 2147483648
x = state / 2147483648.0
```

```rust
state = mod_i(ck(ck((1103515245i64).checked_mul(state))?.checked_add((12345i64)))?, (2147483648i64))?;
x = div_f(((state as f64)) as f64, ((2147483648.0f64)) as f64)?;
```

Same operations, no interpreter: `checked_mul` compiles to a multiply plus a
branch rustc usually proves away, `mod_i` is CPython-sign modulo, `div_f`
checks for zero division (CPython raises; Rust floats would give `inf`).
The redundant `as f64` casts are the translator being mechanical rather
than clever — rustc erases them. 2M iterations of this loop: 1,274 ms in
CPython, 21 ms native, bit-identical result `3.140472`.

### Sieve: bounds handling without paying for it twice

```python
if flags[i] == 1:
    ...
    flags[j] = 0
```

```rust
if ((unsafe { *flags.get_unchecked(ix(i, flags.len())?) } == (1i64))) {
    ...
    let __i5 = ix(j, flags.len())?;
    *unsafe { flags.get_unchecked_mut(__i5) } = (0i64);
```

`ix()` does the CPython index check once — negative-index adjustment plus
range validation, error code on failure so Python re-runs and raises the
real `IndexError`. Only after `ix()` proves the index valid does the code
use `get_unchecked`, so there's no second bounds check in the hot loop.
That elision is worth ~10% on the sieve and is provably safe: the unchecked
access can only receive an index `ix()` already validated.

### Honest notes on the generated code

- **Size**: ~298 lines per specialisation, but 262 are the shared prelude
  (floor-div/mod, correctly-rounded int division, string/dict helpers).
  The per-function body is 16–88 lines for the showcase cases.
- **Readability**: it's machine code in Rust clothing — `__i1`, `ck(...)`,
  double parentheses. Fine to inspect via `rust_source()`, not meant to be
  edited. If you want hand-written Rust, write hand-written Rust.
- **Safety**: the only `unsafe` is bounds-elided indexing after validation
  and the FFI entry point. Everything else is checked arithmetic returning
  error codes; a wrong answer is treated as a bug, not a trade-off.

## 🚀 Forward optimizer (1.2.7): plain vs `optimize="forward"`

Opt-in level-4 forward optimization, strict semantics, differential
verification with per-transform rollback. Measured 2026-12-16,
Copperhead 1.2.7, Python 3.12.3, Linux x86_64, rustc 1.100.1,
median of 5, results verified equal
(`python benchmarks/optimizer_showcase.py`):

| workload | plain `@cp.jit` | forward L4 | forward vs plain |
|---|---:|---:|---:|
| N-body gravity (20k steps) | 3.81 ms | 3.97 ms | **0.96×** |
| Raytrace grid 400x400 | 15.39 ms | 20.03 ms | **0.77×** |
| Matrix multiply 90x90x90 | 1.28 ms | 1.25 ms | **1.02×** |
| Monte Carlo pi (2M samples) | 21.94 ms | 7.53 ms | **2.91×** |
| Mandelbrot 400x400 | 80.44 ms | 51.82 ms | **1.55×** |
| Collatz up to 300,000 | 100.39 ms | 119.38 ms | **0.84×** |
| Sieve n=5,000,000 | 91.54 ms | 91.68 ms | **1.00×** |
| fib(30) recursion | 8.63 ms | 8.64 ms | **1.00×** |
| Arithmetic series n=10M | 5.47 ms | 0.01 ms | **700.49×** |
| Dot product 200k | 128.76 ms | 42.99 ms | **3.00×** |

![Forward optimizer speed-up by workload](docs/assets/optimizer.png)

Biggest wins are algorithmic: arithmetic series collapses O(n) to
O(1) (**700×**), dot product **3.00×**, Monte Carlo **2.91×**,
Mandelbrot **1.55×**. Honest regressions are shown, not hidden:
raytrace 0.77×, Collatz 0.84×, N-body 0.96× at level 4 — where
rustc already optimizes the plain form well, extra transforms can
hurt code layout. Sieve and fib are unchanged (1.00×). Full
optimizer design, levels 0–5 and standalone Rust export:
[`docs/OPTIMIZER.md`](docs/OPTIMIZER.md).

## 🦀 vs hand-written Rust: median 60% plain, 62% forward, exact semantics included

Faster than CPython is the easy claim. The harder question: how close
is the generated Rust — plain, and after the forward optimizer — to
Rust a person would write? The benchmark now covers **17 workloads**:
the original seven showcase cases plus branchy, string, dict, nested
loops, recursion, sorting/searching, matrix, parsing,
optimizer/list and optimizer/algorithm shapes
([`benchmarks/extended_workloads.py`](benchmarks/extended_workloads.py)).
Hand-written Rust holds the algorithm constant, compiles with exactly
Copperhead's rustc flags, and every column is **verified equal**
(integers exact, floats to 1e-12 relative). Measured 2026-12-16,
**median-of-9 native / median-of-3 CPython**, interleaved, Python
3.12.3, rustc 1.100.1, Linux x86_64, AMD EPYC 9D25:

| workload | category | CPython | plain | forward L4 | hand-written (ctypes) | plain % | forward % |
|---|---|---:|---:|---:|---:|---:|---:|
| Monte Carlo π, 2M | branchy | 1,130 ms | 19.6 ms | 6.04 ms | 6.05 ms | 31% | **100%** |
| Branch classifier, 2M | branchy | 703 ms | 33.2 ms | 33.0 ms | 32.4 ms | 97% | **98%** |
| String checksum, 2M chars | string | 457 ms | 66.5 ms | 66.9 ms | 6.43 ms | 10% | **10%** |
| Dict counter, 500k | dict | 89.8 ms | 4.06 ms | 3.89 ms | 8.09 ms | 199% | **208%** |
| Tree recursion, depth 22 | recursion | 1,310 ms | 57.2 ms | 57.3 ms | 35.6 ms | 62% | **62%** |
| Insertion sort + search | sorting/searching | 355 ms | 2.41 ms | 3.72 ms | 3.50 ms | 145% | **94%** |
| Matrix row/col stats | matrix | 19.3 ms | 0.37 ms | 0.31 ms | 0.38 ms | 103% | **123%** |
| Parse ints | parsing | 376 ms | 64.1 ms | 63.2 ms | 2.87 ms | 4% | **5%** |
| Series sum to 10M | optimizer/algorithm | 478 ms | 5.38 ms | 0.018 ms | 0.002 ms | 0% | **9%** |

![CPython vs Copperhead plain/forward vs hand-written Rust](docs/assets/handwritten.png)

**Median across all 17: plain 60%, forward L4 62% of hand-written
speed.** Forward levels 1/4/5 are all in the full table; the big
forward wins are Monte Carlo (3.24× vs plain, floor-div/mod native
forms) and series sum (294×, O(1) substitution — hand-written
`(1..=n).sum()` is also closed-formed by LLVM, so that ratio is
mostly call overhead). Honest weak spots, not hidden:

- **String/parsing shapes (4–10%)**: CPython strings cross as
  `Vec<u32>` code points; per-character indexing/`ord`/comparisons
  keep semantics helpers in the loop while hand-written Rust scans
  bytes. Forward levels do not close this.
- **Forward regressions exist**: insertion sort (0.65× vs plain) and
  Mandelbrot (0.93×) measured slower at L4 — extra transforms can
  hurt code layout where rustc already optimizes the plain form.
- **Dict counter above 100%** is specific: Copperhead's typed dict
  hash index beats std `HashMap` SipHash for small int keys.
- **Exact-semantics tax** on the original cases: floor-div/mod
  helpers, `checked_*` overflow returning error codes (so big-int
  overflow re-runs in Python), `ix()` index validation, `i64` sieve
  flags vs `bool`, plus a fixed ~5.9 µs Python-wrapper call cost
  (raw ctypes ~0.4 µs) that floors tiny functions.
- **Not the gap:** the FFI boundary — hand-written pure vs via
  ctypes differs by less than run-to-run noise at these scales.

Full 17-case table (plain + forward L1/L4/L5 + hand-written
ctypes/pure), method, per-case analysis and reproduction:
[`benchmarks/handwritten/RESULTS.md`](benchmarks/handwritten/RESULTS.md)
(`python benchmarks/handwritten/bench.py`).

## 🔒 Semantics guarantees

- **Exact CPython semantics** for everything that compiles: floor
  division/modulo with negatives, negative indexing, `**`, chained
  comparisons, half-to-even `round()`, correctly-rounded int/int division,
  slice clamping, NaN membership identity, float/bool needles hitting int
  dict keys.
- **Overflow-checked integers.** Outgrow 64 bits and the call transparently
  re-runs in Python and returns the big int.
- **Differential-tested.** The test suite includes fuzz tests comparing
  compiled vs CPython results and exceptions, asserting the native path
  actually ran so fallback can't mask a wrong answer. 81 tests, all passing
  at 1.0.0.
- **No annotations needed.** Specialisation is on runtime argument types:
  `int`, `float`, `bool`, `str`, `list[int]`, `list[float]`, tuples of
  scalars, `dict[int|str, int|float]`, `array.array`, 1-D numpy arrays.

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

Only `rustc` is required — no cargo project, no crates, no PyO3. Without
`rustc`, decorated functions simply run as plain Python.

## 🚀 Install

```bash
pip install copperhead-rust-python     # imported as `copperhead`
python -c "import copperhead as cp; print(cp.rust_available())"   # -> True
```

Requires Python 3.9+ and `rustc` from [rustup.rs](https://rustup.rs) for
native compilation.

## ⚠️ Honest limitations

- **First call pays compile time** (~0.2–2 s depending on cache warmth and
  function size). Cached afterwards, across processes.
- **The supported subset is numeric/string/dict-shaped.** Classes,
  try/except, generators, most string methods (`split`, `join`, `upper`),
  returning a dict, and mutating arguments fall back to plain Python —
  loudly, never silently.
- **Code dominated by calls into other libraries won't speed up.** The win
  is in loops and arithmetic you wrote yourself.
- **Speed-ups are workload-dependent.** 8× on the raytracer, 62× on N-body,
  measured above. Your mileage is measurable with the same script.
- **Dict lookup** is linear below 64 entries and hash-indexed above; the
  index is rebuilt per call, so it wins when lookups are many.
- License is SDUC-1.1 (see [LICENSE](LICENSE)) — not an SPDX identifier.

---

*Measured, not marketed: every number here reproduces with
`python benchmarks/showcase.py --charts`.*

<!-- GALLERY:START -->
## Comparison gallery — five animations, one function each

**[▶ Open the gallery](https://unaveragetech.github.io/copperhead-rust-python/gallery.html)**
— every animation below races CPython against the same function under `@cp.jit`,
with a live code-execution trace showing where each side is in the program.
Sampled frames verified exactly equal; fps measured over
20 CPython / 90 Copperhead frames each
(Python 3.12.3).

| Animation | CPython | Copperhead | Speed-up |
|---|---|---|---|
| [Galaxy — 1,100-body gravity](https://unaveragetech.github.io/copperhead-rust-python/compare-galaxy.html) | 286 ms (3.5 fps) | 14.5 ms (69 fps) | **20×** |
| [Raytracer — spheres, shadows, reflections](https://unaveragetech.github.io/copperhead-rust-python/compare-raytrace.html) | 127 ms (7.9 fps) | 8.0 ms (124 fps) | **16×** |
| [Caustics — iterated domain folding](https://unaveragetech.github.io/copperhead-rust-python/compare-plasma.html) | 169 ms (5.9 fps) | 19.5 ms (51 fps) | **9×** |
| [Reaction–diffusion — Gray–Scott](https://unaveragetech.github.io/copperhead-rust-python/compare-grayscott.html) | 219 ms (4.6 fps) | 7.4 ms (136 fps) | **30×** |
| [Mandelbrot zoom](https://unaveragetech.github.io/copperhead-rust-python/realtime.html) | 982 ms (1.0 fps) | 26.1 ms (38 fps) | **37.6×** |

### Galaxy — 1,100-body gravity

Every star pulls on every other star: 1.21M pairwise gravity interactions per frame, plus decaying light trails. [▶ Watch with code trace](https://unaveragetech.github.io/copperhead-rust-python/compare-galaxy.html)

![Galaxy — 1,100-body gravity race](docs/assets/galaxy-race.gif)

### Raytracer — spheres, shadows, reflections

224×168 rays per frame, 5 spheres, shadow ray per hit, up to 3 reflection bounces, orbiting camera and light. [▶ Watch with code trace](https://unaveragetech.github.io/copperhead-rust-python/compare-raytrace.html)

![Raytracer — spheres, shadows, reflections race](docs/assets/raytrace-race.gif)

### Caustics — iterated domain folding

208×156 pixels, each folded through a kaleidoscope caustics iteration 9 times, plus travelling wave interference. [▶ Watch with code trace](https://unaveragetech.github.io/copperhead-rust-python/compare-plasma.html)

![Caustics — iterated domain folding race](docs/assets/plasma-race.gif)

### Reaction–diffusion — Gray–Scott

144×108 chemical grid, 14 solver steps per frame: two diffusing species reacting into living coral patterns. [▶ Watch with code trace](https://unaveragetech.github.io/copperhead-rust-python/compare-grayscott.html)

![Reaction–diffusion — Gray–Scott race](docs/assets/grayscott-race.gif)

Regenerate everything with `python benchmarks/gallery_showcase.py`.
<!-- GALLERY:END -->

<!-- GALLERY50:START -->
### 50 more comparisons

Plus the original five above, the [gallery](https://unaveragetech.github.io/copperhead-rust-python/gallery.html) now holds **55 animations** — fractals, physics, cellular automata, geometry, fields, raymarching and math curves. Every one is a single Python function run unchanged in CPython and under `@cp.jit`, sampled frames verified exactly equal, with strong visible motion (zooms, travelling waves, orbits, growth). Measured on Python 3.12.3.

| Animation | Category | CPython fps | Copperhead fps | Speed-up |
|---|---|---|---|---|
| [Ocean — Gerstner wave shading](https://unaveragetech.github.io/copperhead-rust-python/compare.html?name=ocean) | Fields | 0.9 | 66 | **77×** |
| [Bifurcation — logistic map sweep](https://unaveragetech.github.io/copperhead-rust-python/compare.html?name=bifurcation) | Math | 1.5 | 97 | **64×** |
| [Truchet tiles — flowing maze](https://unaveragetech.github.io/copperhead-rust-python/compare.html?name=truchet) | Fields | 1.2 | 73 | **63×** |
| [Collatz field — hailstone terrain](https://unaveragetech.github.io/copperhead-rust-python/compare.html?name=collatz-field) | Math | 1.1 | 54 | **49×** |
| [Hex tiling — pulsing honeycomb](https://unaveragetech.github.io/copperhead-rust-python/compare.html?name=hex-pulse) | Fields | 1.1 | 53 | **47×** |
| [Wave equation — rippling pond](https://unaveragetech.github.io/copperhead-rust-python/compare.html?name=wave-eq) | Cellular | 0.4 | 17 | **37×** |
| [Complex phase portrait — spinning zeros](https://unaveragetech.github.io/copperhead-rust-python/compare.html?name=phase-portrait) | Fields | 0.7 | 25 | **37×** |
| [Moiré — rotating grid interference](https://unaveragetech.github.io/copperhead-rust-python/compare.html?name=moire) | Fields | 1.7 | 60 | **36×** |
| [Heat diffusion — pulsing sources](https://unaveragetech.github.io/copperhead-rust-python/compare.html?name=heat) | Cellular | 0.3 | 8 | **30×** |
| [Plasma — travelling wave soup](https://unaveragetech.github.io/copperhead-rust-python/compare.html?name=plasma-waves) | Fields | 0.4 | 11 | **27×** |
| [Tunnel flythrough — infinite corridor](https://unaveragetech.github.io/copperhead-rust-python/compare.html?name=tunnel) | Fields | 3.1 | 76 | **25×** |
| [Julia set — orbiting constant](https://unaveragetech.github.io/copperhead-rust-python/compare.html?name=julia-orbit) | Fractals | 0.3 | 6 | **21×** |
| [Prime spiral — rotating number field](https://unaveragetech.github.io/copperhead-rust-python/compare.html?name=prime-spiral) | Fields | 0.6 | 13 | **21×** |
| [Burning Ship — zoom dive](https://unaveragetech.github.io/copperhead-rust-python/compare.html?name=burning-ship) | Fractals | 0.1 | 3 | **21×** |
| [Game of Life — glider soup](https://unaveragetech.github.io/copperhead-rust-python/compare.html?name=life) | Cellular | 0.3 | 6 | **19×** |
| [Metaballs — merging liquid blobs](https://unaveragetech.github.io/copperhead-rust-python/compare.html?name=metaballs) | Geometry | 1.3 | 24 | **19×** |
| [Celtic fractal — knot zoom](https://unaveragetech.github.io/copperhead-rust-python/compare.html?name=celtic) | Fractals | 0.9 | 16 | **18×** |
| [Brian's Brain — firing neurons](https://unaveragetech.github.io/copperhead-rust-python/compare.html?name=brians-brain) | Cellular | 0.4 | 7 | **17×** |
| [Raymarched fractal fold — infinite boxes](https://unaveragetech.github.io/copperhead-rust-python/compare.html?name=sdf-fold) | Render | 2.0 | 34 | **17×** |
| [Voronoi — morphing cells](https://unaveragetech.github.io/copperhead-rust-python/compare.html?name=voronoi) | Geometry | 0.6 | 9 | **17×** |
| [Multibrot — power morphing](https://unaveragetech.github.io/copperhead-rust-python/compare.html?name=multibrot) | Fractals | 0.2 | 3 | **16×** |
| [Newton fractal — rotating roots](https://unaveragetech.github.io/copperhead-rust-python/compare.html?name=newton) | Fractals | 1.7 | 26 | **15×** |
| [Forest fire — burning fronts](https://unaveragetech.github.io/copperhead-rust-python/compare.html?name=forest-fire) | Cellular | 0.6 | 8 | **14×** |
| [Cloth — wind-blown fabric shading](https://unaveragetech.github.io/copperhead-rust-python/compare.html?name=cloth) | Cellular | 0.7 | 9 | **14×** |
| [Sandpile — avalanching grains](https://unaveragetech.github.io/copperhead-rust-python/compare.html?name=sandpile) | Cellular | 0.5 | 7 | **14×** |
| [Tricorn — rotating conjugate fractal](https://unaveragetech.github.io/copperhead-rust-python/compare.html?name=tricorn) | Fractals | 0.7 | 9 | **13×** |
| [Raymarched torus knot — tumbling](https://unaveragetech.github.io/copperhead-rust-python/compare.html?name=sdf-torus) | Render | 4.5 | 57 | **13×** |
| [Aurora — flowing curtains](https://unaveragetech.github.io/copperhead-rust-python/compare.html?name=aurora) | Geometry | 0.4 | 5 | **12×** |
| [Fireflies — pulsing swarm glow](https://unaveragetech.github.io/copperhead-rust-python/compare.html?name=fireflies) | Geometry | 0.3 | 3 | **10×** |
| [Cyclic cellular automaton — spirals](https://unaveragetech.github.io/copperhead-rust-python/compare.html?name=cyclic-ca) | Cellular | 1.0 | 9 | **9×** |
| [Raymarched terrain — flying over peaks](https://unaveragetech.github.io/copperhead-rust-python/compare.html?name=sdf-terrain) | Render | 3.6 | 28 | **8×** |
| [Lissajous field — weaving curves](https://unaveragetech.github.io/copperhead-rust-python/compare.html?name=lissajous) | Fields | 1.3 | 10 | **8×** |
| [Phoenix fractal — sweeping wings](https://unaveragetech.github.io/copperhead-rust-python/compare.html?name=phoenix) | Fractals | 6.6 | 49 | **7×** |
| [Gravity lensing — bending rings](https://unaveragetech.github.io/copperhead-rust-python/compare.html?name=gravity-lens) | Geometry | 1.2 | 9 | **7×** |
| [Boids — flocking swarm](https://unaveragetech.github.io/copperhead-rust-python/compare.html?name=boids) | Physics | 12.1 | 77 | **6×** |
| [Double-pendulum swarm trails](https://unaveragetech.github.io/copperhead-rust-python/compare.html?name=pendulum-swarm) | Physics | 12.1 | 76 | **6×** |
| [Diffraction — expanding rings](https://unaveragetech.github.io/copperhead-rust-python/compare.html?name=diffraction) | Geometry | 1.1 | 7 | **6×** |
| [Slime mold — chemotaxis agents](https://unaveragetech.github.io/copperhead-rust-python/compare.html?name=slime) | Physics | 2.1 | 13 | **6×** |
| [Interference — moving wave sources](https://unaveragetech.github.io/copperhead-rust-python/compare.html?name=interference) | Geometry | 1.0 | 5 | **6×** |
| [Lorenz attractor — butterfly trails](https://unaveragetech.github.io/copperhead-rust-python/compare.html?name=lorenz) | Physics | 5.4 | 29 | **5×** |
| [Rössler attractor — spiral bands](https://unaveragetech.github.io/copperhead-rust-python/compare.html?name=rossler) | Physics | 4.7 | 24 | **5×** |
| [Kaleidoscope — rotating mirrors](https://unaveragetech.github.io/copperhead-rust-python/compare.html?name=kaleidoscope) | Geometry | 1.0 | 5 | **5×** |
| [Domain-warped fBm — flowing marble](https://unaveragetech.github.io/copperhead-rust-python/compare.html?name=fbm-warp) | Fields | 0.5 | 2 | **5×** |
| [Orbital mechanics — slingshot moons](https://unaveragetech.github.io/copperhead-rust-python/compare.html?name=orbital) | Physics | 4.1 | 17 | **4×** |
| [Mandelbulb slice — breathing power](https://unaveragetech.github.io/copperhead-rust-python/compare.html?name=mandelbulb-slice) | Fractals | 0.3 | 1 | **4×** |
| [Raymarched gyroid — morphing lattice](https://unaveragetech.github.io/copperhead-rust-python/compare.html?name=sdf-gyroid) | Render | 5.6 | 22 | **4×** |
| [Fourier epicycles — drawing with circles](https://unaveragetech.github.io/copperhead-rust-python/compare.html?name=epicycles) | Math | 27.4 | 84 | **3×** |
| [Phyllotaxis — sunflower growth](https://unaveragetech.github.io/copperhead-rust-python/compare.html?name=phyllotaxis) | Physics | 5.3 | 13 | **3×** |
| [Curl-noise flow — streaming streaks](https://unaveragetech.github.io/copperhead-rust-python/compare.html?name=curl-flow) | Fields | 0.4 | 1 | **2×** |
| [Starfield warp — flying through stars](https://unaveragetech.github.io/copperhead-rust-python/compare.html?name=starfield) | Physics | 9.0 | 20 | **2×** |
<!-- GALLERY50:END -->
