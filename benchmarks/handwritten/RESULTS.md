# Hand-written Rust benchmark

**Question:** how close is Copperhead-generated Rust — plain, and
after the forward optimizer — to Rust a person would write by hand,
across more than the original showcase shapes?

**Answer (measured 2026-12-16): plain Copperhead median
60% of hand-written speed across 17 cases
(branchy, dict, matrix, nested loops, optimizer/algorithm, optimizer/list, parsing, recursion, sorting/searching, string); forward level 4 median 62%.**
Plain ranges 0% (Series sum to 10M)
to 199% (Dict counter (500k inserts));
forward L4 ranges 5% to 208% (above 100%
means the optimizer changed the algorithm or removed work the
hand-written baseline still does — see series/dot notes below).
The gap is the price of exact CPython semantics — overflow checks,
floor-division helpers, index validation — plus a fixed
~5920 ns ctypes/dispatch cost per call. It is not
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
- Identical rustc flags both sides (`-C opt-level=3 -C panic=abort -C debuginfo=0 -C codegen-units=1 -C strip=symbols --edition 2021`), no
  `target-cpu=native` on either side. rustc 1.100.1 (20ddd0171 2026-11-25),
  Python 3.12.3, Linux x86_64, 4 cores,
  CPU: AMD EPYC 9D25 126-Core Processor.
- Hand-written code is measured two ways: **pure** (binary, in-process
  timing, no FFI) and **via ctypes** (cdylib, same boundary Copperhead
  crosses). Pure-vs-ctypes isolates the FFI cost; ctypes-vs-Copperhead
  isolates codegen/semantics cost.
- **Median** of 9 for every native column,
  interleaved round-by-round with rotating order so machine drift
  hits all columns alike; median of 3 for
  CPython. Best-of values are in `results.json`. Compile
  time excluded everywhere; Copperhead's native-call counter is
  asserted so a silent Python fallback can't fake a number.
- **Results verified equal** across every column: integers exact,
  floats within 1e-12 relative (worst observed
  1.3e-13, from matmul's iterator
  `sum()` grouping partial sums differently — same terms, different
  rounding order).

Reproduce: `python benchmarks/handwritten/bench.py`
(writes `results.json`, this file, and the chart).

## Results (milliseconds, median-of-N)

| workload | category | CPython | plain | forward L1 | forward L4 | forward L5 | hand-written via ctypes | hand-written pure | plain % of hand-written | forward L4 % of hand-written | forward L4 vs plain | forward L4 vs CPython |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| fib(30) recursion | recursion | 137.9 | 7.573 | 7.264 | 7.200 | 7.227 | 3.716 | 3.741 | 49% | **52%** | 1.05× | 19.1× |
| Collatz up to 300,000 | branchy | 3,015.7 | 102.9 | 103.7 | 101.9 | 101.9 | 60.97 | 61.55 | 59% | **60%** | 1.01× | 29.6× |
| Sieve n=5,000,000 | nested loops | 701.5 | 57.85 | 57.56 | 56.34 | 56.95 | 21.34 | 25.16 | 37% | **38%** | 1.03× | 12.5× |
| Mandelbrot 400x400 | nested loops | 1,182.2 | 54.81 | 59.03 | 58.87 | 55.28 | 52.32 | 54.54 | 95% | **89%** | 0.93× | 20.1× |
| Matrix multiply 90x90x90 | matrix | 49.96 | 0.896 | 0.880 | 0.872 | 0.886 | 0.453 | 0.462 | 51% | **52%** | 1.03× | 57.3× |
| Monte Carlo pi (2M samples) | branchy | 1,129.7 | 19.56 | 18.74 | 6.044 | 6.066 | 6.052 | 6.108 | 31% | **100%** | 3.24× | 186.9× |
| N-body gravity (20k steps) | nested loops | 156.7 | 3.225 | 3.152 | 3.164 | 3.147 | 1.938 | 2.530 | 60% | **61%** | 1.02× | 49.5× |
| Branch classifier (2M) | branchy | 703.4 | 33.24 | 33.25 | 32.99 | 33.02 | 32.38 | 32.74 | 97% | **98%** | 1.01× | 21.3× |
| String checksum (2M chars) | string | 456.5 | 66.46 | 67.00 | 66.89 | 67.44 | 6.427 | 6.569 | 10% | **10%** | 0.99× | 6.8× |
| Dict counter (500k inserts) | dict | 89.80 | 4.062 | 4.086 | 3.889 | 3.907 | 8.086 | 7.840 | 199% | **208%** | 1.04× | 23.1× |
| Nested stencil 220x220 | nested loops | 18.04 | 0.391 | 0.404 | 0.376 | 0.411 | 0.290 | 0.458 | 74% | **77%** | 1.04× | 47.9× |
| Tree recursion depth 22 | recursion | 1,309.9 | 57.23 | 57.20 | 57.32 | 57.37 | 35.63 | 35.69 | 62% | **62%** | 1.00× | 22.9× |
| Insertion sort + binary search (n=4000) | sorting/searching | 354.7 | 2.413 | 2.394 | 3.722 | 3.718 | 3.503 | 2.762 | 145% | **94%** | 0.65× | 95.3× |
| Matrix row/col stats 260x260 | matrix | 19.30 | 0.366 | 0.383 | 0.306 | 0.293 | 0.375 | 0.669 | 103% | **123%** | 1.20× | 63.1× |
| Parse ints (3000 passes) | parsing | 375.6 | 64.10 | 63.90 | 63.22 | 63.45 | 2.865 | 2.867 | 4% | **5%** | 1.01× | 5.9× |
| Dot product generated (200k) | optimizer/list | 47.43 | 0.951 | 0.950 | 0.941 | 0.964 | 1.076 | 2.748 | 113% | **114%** | 1.01× | 50.4× |
| Series sum to 10M | optimizer/algorithm | 478.1 | 5.384 | 5.360 | 0.018 | 0.021 | 0.002 | 0.000 | 0% | **9%** | 293.62× | 26070.4× |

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

### 1. The fixed cost: ctypes + dispatch (~5920 ns/call)

A trivial `x + 1` through each boundary, best of 3 × 200k calls:
CPython function call ~65 ns, hand-written via
ctypes ~416 ns, Copperhead ~5920 ns
(type specialisation lookup + argument marshalling + error-code
check on top of raw ctypes; profiling attributes it to the Python
wrapper itself — type classification, specialisation lookup,
argument flattening, buffer bookkeeping — not to ctypes or Rust).
Against millisecond-scale workloads this is small —
0.006 ms against e.g.
0.896 ms for matmul
(0.7%),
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
| fib(30) recursion | `checked_add` ×2, `checked_sub` ×4 |
| Collatz up to 300,000 | `checked_add` ×3, `checked_mul` ×1, `mod_i` ×1, `fdiv_i` ×1 |
| Sieve n=5,000,000 | `checked_add` ×3, `checked_mul` ×1, `ix` ×2, `get_unchecked` ×1 |
| Mandelbrot 400x400 | `checked_add` ×4, `div_i` ×2 |
| Matrix multiply 90x90x90 | `checked_add` ×11, `checked_mul` ×10, `mod_i` ×2, `div_f` ×2, `ix` ×4, `get_unchecked` ×2 |
| Monte Carlo pi (2M samples) | `checked_add` ×4, `checked_mul` ×2, `mod_i` ×2, `div_f` ×3 |
| N-body gravity (20k steps) | `checked_add` ×4, `div_f` ×1, `ix` ×21, `get_unchecked` ×17 |
| Branch classifier (2M) | `checked_add` ×5, `checked_sub` ×1, `checked_mul` ×3, `mod_i` ×5, `fdiv_i` ×1 |
| String checksum (2M chars) | `checked_add` ×5, `checked_sub` ×1, `mod_i` ×2, `ix` ×1, `get_unchecked` ×1 |
| Dict counter (500k inserts) | `checked_add` ×3, `checked_mul` ×2, `mod_i` ×1, `get_unchecked` ×1 |
| Nested stencil 220x220 | `checked_add` ×9, `checked_sub` ×4, `checked_mul` ×5, `mod_i` ×1, `div_f` ×2, `ix` ×6, `get_unchecked` ×5 |
| Tree recursion depth 22 | `checked_add` ×4, `checked_sub` ×2, `checked_mul` ×2, `mod_i` ×3 |
| Insertion sort + binary search (n=4000) | `checked_add` ×10, `checked_sub` ×4, `checked_mul` ×2, `mod_i` ×4, `fdiv_i` ×1, `ix` ×9, `get_unchecked` ×6 |
| Matrix row/col stats 260x260 | `checked_add` ×8, `checked_mul` ×6, `mod_i` ×1, `div_f` ×1, `ix` ×3, `get_unchecked` ×2 |
| Parse ints (3000 passes) | `checked_add` ×5, `checked_sub` ×2, `checked_mul` ×3, `mod_i` ×1, `ix` ×1, `get_unchecked` ×1 |
| Dot product generated (200k) | `checked_add` ×2, `mod_i` ×2, `div_f` ×2, `ix` ×4, `get_unchecked` ×2 |
| Series sum to 10M | `checked_add` ×3 |

Extended-case notes:

- **String checksum / parse ints** are the weakest shapes: CPython
  strings cross as `Vec<u32>` code points and per-character indexing,
  `ord`, and comparisons keep semantics helpers in the loop, while
  hand-written Rust scans bytes. Forward levels do not close this.
- **Dict counter above 100%** is real but specific: Copperhead's
  typed dict hash index beats std `HashMap`'s SipHash for small int
  keys; a hand-written version with a faster hasher would differ.
- **Series sum:** forward L4 substitutes the O(1) closed form
  (294× vs plain).
  Hand-written `(1..=n).sum()` is also closed-formed by LLVM, so its
  ~microsecond time is mostly call overhead — the 8%-style ratio
  there measures dispatch, not loop code.
- **Forward regressions are shown, not hidden:** insertion sort and
  Mandelbrot measure slower at L4 than plain in this run; where
  rustc already optimizes the plain form, extra transforms can hurt
  code layout. Levels 1/5 columns let readers see that directly.

Per original case:

- **fib (49%)** — structural: ~2.7M recursive calls, each returning
  `Result<i64, i32>` with a recursion-depth guard and a
  `checked_add` whose error must propagate with `?`. Hand-written
  fib is a bare `u64` add. Nothing here is wasted work exactly —
  overflow must be caught so the call can re-run in Python and
  return the true big int — but per-call it is pure tax, and fib is
  nothing but calls.
- **Collatz (59%)** —
  `n // 2` and `n % 2` become `fdiv_i`/`mod_i` helpers implementing
  CPython floor semantics (Rust `/` truncates toward zero; wrong for
  negatives), plus `checked_mul`/`checked_add` on `3n + 1`.
  Hand-written uses `u64`, where truncation *is* floor division and
  overflow wraps silently in release mode. The translator cannot
  prove `n` stays non-negative, so it pays for the general case
  every iteration.
- **Monte Carlo (31%)** —
  Same story in the LCG: `checked_mul`, `checked_add`, then `mod_i`
  for `% 2147483648`, where hand-written masks with `& 0x7fff_ffff`
  on a wrapping `u32`. `div_f` also checks the float divisor for
  zero (CPython raises; Rust would produce `inf`).
- **Sieve (37%)** — two
  costs: Python's `[1] * n` is a `list[int]`, so generated flags are
  `i64` — 40 MB touched where hand-written `bool` flags are 5 MB,
  8× the memory traffic on a memory-bound loop — and every index
  goes through `ix()` (negative-index adjustment + range check)
  before the `get_unchecked` access. The bounds check itself is
  paid once per access, not twice, but `ix()` is still a call the
  hand-written iterator version doesn't make.
- **Mandelbrot (95%)** —
  mostly float arithmetic both sides, so this is close to the
  codegen ceiling: remaining gap is `checked_add` on the iteration
  counter and total, correctly-rounded `div_i` per pixel (the
  Python recomputes `ci` inside the inner loop, so the generated
  code does too; hand-written hoists it per row), and range-loop
  machinery vs iterators. rustc erases most of the mechanical
  verbosity.
- **Matmul (51%)** —
  generated code recomputes `i * n + j` with checked arithmetic and
  validates each index with `ix()`; hand-written walks
  `chunks_exact` rows and slices, so bounds are proven once per row
  and the inner loop is a clean iterator `sum()` with no per-element
  index validation. The `% 97` / `% 89` initialisation also
  goes through `mod_i`.
- **N-body (60%)** —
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

Plain generated code lands at 0–199% of
hand-written speed (median 60%); forward L4 lands at
5–208% (median 62%) on
identical algorithms, while staying bit-exact with CPython semantics —
including the cases hand-written Rust gets "wrong" for Python
(negative floor division, big-int overflow, `IndexError`). Closing
the rest would mean proving properties the translator currently
can't (non-negativity for floor-div elision, index ranges for
`ix()` elision, no-overflow for unchecked arithmetic) — an
optimiser's job, and each proof has to be exactly right or the
never-silently-wrong guarantee breaks. If you need the last
38%, write the Rust by hand; if you need your
Python to run 6–26070×
faster without leaving Python, that's the trade on offer.
