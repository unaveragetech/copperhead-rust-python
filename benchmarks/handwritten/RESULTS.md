# Hand-written Rust benchmark

**Question:** Copperhead is 10–60× faster than CPython on the showcase
cases — but how close is the generated Rust to Rust a person would
write by hand?

**Answer (measured 2026-12-16): median 51% of
hand-written speed across the seven cases, from
32% (Monte Carlo pi (2M samples))
to 79% (Mandelbrot 400x400).**
The gap is the price of exact CPython semantics — overflow checks,
floor-division helpers, index validation — plus a fixed
~6092 ns ctypes/dispatch cost per call. It is not
interpreter overhead; there is no interpreter left.

![CPython vs Copperhead vs hand-written Rust](../../docs/assets/handwritten.png)

## Method

- Same algorithms and arguments as [`../showcase.py`](../showcase.py);
  the Python column runs those exact functions.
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
  Python 3.12.3, Linux x86_64, 4 cores.
- Hand-written code is measured two ways: **pure** (binary, in-process
  timing, no FFI) and **via ctypes** (cdylib, same boundary Copperhead
  crosses). Pure-vs-ctypes isolates the FFI cost; ctypes-vs-Copperhead
  isolates codegen/semantics cost.
- Best of 15 for every native column, interleaved
  round-by-round with rotating order so machine drift hits all
  columns alike; best of 3 for CPython. Compile
  time excluded everywhere; Copperhead's native-call counter is
  asserted so a silent Python fallback can't fake a number.
- **Results verified equal** across all four columns: integers exact,
  floats within 1e-12 relative (worst observed
  1.3e-13, from matmul's iterator
  `sum()` grouping partial sums differently — same terms, different
  rounding order).

Reproduce: `python benchmarks/handwritten/bench.py`
(writes `results.json`, this file, and the chart).

## Results (milliseconds, best-of)

| workload | CPython | Copperhead-generated | hand-written via ctypes | hand-written pure | Copperhead % of hand-written speed | Copperhead vs CPython |
|---|---:|---:|---:|---:|---:|---:|
| fib(30) recursion | 142.3 | 7.243 | 3.644 | 3.793 | **50%** | 19.6× |
| Collatz up to 300,000 | 3,061.4 | 99.19 | 60.92 | 60.95 | **61%** | 30.9× |
| Sieve n=5,000,000 | 766.7 | 52.62 | 22.19 | 23.65 | **42%** | 14.6× |
| Mandelbrot 400x400 | 1,171.3 | 46.79 | 37.00 | 37.12 | **79%** | 25.0× |
| Matrix multiply 90x90x90 | 53.66 | 0.868 | 0.447 | 0.439 | **51%** | 61.8× |
| Monte Carlo pi (2M samples) | 1,117.4 | 18.92 | 5.995 | 6.045 | **32%** | 59.0× |
| N-body gravity (20k steps) | 158.2 | 3.142 | 1.915 | 2.376 | **61%** | 50.4× |

"% of hand-written speed" is `hand-written via ctypes time /
Copperhead time`: 100% would mean generated code is exactly as fast
as hand-written code crossing the same boundary. The pure column is
the same code with no FFI at all; it differs from the ctypes column
by less than run-to-run noise at these scales (and is occasionally
the slower of the two — binary-vs-cdylib code layout and a fresh
process per measurement), which is itself the finding: **at
millisecond scale the FFI boundary is not the gap; the generated
code is.**

## Where the gap comes from

### 1. The fixed cost: ctypes + dispatch (~6092 ns/call)

A trivial `x + 1` through each boundary, best of 3 × 200k calls:
CPython function call ~73 ns, hand-written via
ctypes ~396 ns, Copperhead ~6092 ns
(type specialisation lookup + argument marshalling + error-code
check on top of raw ctypes; profiling attributes it to the Python
wrapper itself — type classification, specialisation lookup,
argument flattening, buffer bookkeeping — not to ctypes or Rust).
Against millisecond-scale workloads this is small —
0.006 ms against e.g.
0.868 ms for matmul
(0.7%),
less for everything else here — but it is a hard floor for tiny
functions: a jitted function doing only a few microseconds of work
can be *slower* than plain Python, and the pure-Rust column never
pays it at all. This wrapper cost, not codegen, is the first thing
to optimise for small-function workloads. Marshalling also scales with container arguments
(lists/dicts are copied across; none of these seven cases pass any,
so that cost is *not* in this table).

### 2. Exact-semantics helpers in the hot loop

What the generated body actually calls, per case (counted in
`f.rust_source()`):

| workload | semantics helpers in generated body |
|---|---|
| fib(30) recursion | `checked_add` ×1, `checked_sub` ×2 |
| Collatz up to 300,000 | `checked_add` ×3, `checked_mul` ×1, `mod_i` ×1, `fdiv_i` ×1 |
| Sieve n=5,000,000 | `checked_add` ×3, `checked_mul` ×1, `ix` ×2, `get_unchecked` ×1 |
| Mandelbrot 400x400 | `checked_add` ×4, `div_i` ×2 |
| Matrix multiply 90x90x90 | `checked_add` ×11, `checked_mul` ×10, `mod_i` ×2, `div_f` ×2, `ix` ×4, `get_unchecked` ×2 |
| Monte Carlo pi (2M samples) | `checked_add` ×4, `checked_mul` ×2, `mod_i` ×2, `div_f` ×3 |
| N-body gravity (20k steps) | `checked_add` ×4, `div_f` ×1, `ix` ×21, `get_unchecked` ×17 |

Per case:

- **fib (50%)** — structural: ~2.7M recursive calls, each returning
  `Result<i64, i32>` with a recursion-depth guard and a
  `checked_add` whose error must propagate with `?`. Hand-written
  fib is a bare `u64` add. Nothing here is wasted work exactly —
  overflow must be caught so the call can re-run in Python and
  return the true big int — but per-call it is pure tax, and fib is
  nothing but calls.
- **Collatz (61%)** —
  `n // 2` and `n % 2` become `fdiv_i`/`mod_i` helpers implementing
  CPython floor semantics (Rust `/` truncates toward zero; wrong for
  negatives), plus `checked_mul`/`checked_add` on `3n + 1`.
  Hand-written uses `u64`, where truncation *is* floor division and
  overflow wraps silently in release mode. The translator cannot
  prove `n` stays non-negative, so it pays for the general case
  every iteration.
- **Monte Carlo (32%)** —
  the worst ratio. Same story in the LCG: `checked_mul`, `checked_add`, then `mod_i`
  for `% 2147483648`, where hand-written masks with `& 0x7fff_ffff`
  on a wrapping `u32`. `div_f` also checks the float divisor for
  zero (CPython raises; Rust would produce `inf`).
- **Sieve (42%)** — two
  costs: Python's `[1] * n` is a `list[int]`, so generated flags are
  `i64` — 40 MB touched where hand-written `bool` flags are 5 MB,
  8× the memory traffic on a memory-bound loop — and every index
  goes through `ix()` (negative-index adjustment + range check)
  before the `get_unchecked` access. The bounds check itself is
  paid once per access, not twice, but `ix()` is still a call the
  hand-written iterator version doesn't make.
- **Mandelbrot (79%)** —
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
- **N-body (61%)** —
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

Generated code lands at 32–79% of
hand-written speed (median 51%) on identical
algorithms, while staying bit-exact with CPython semantics —
including the cases hand-written Rust gets "wrong" for Python
(negative floor division, big-int overflow, `IndexError`). Closing
the rest would mean proving properties the translator currently
can't (non-negativity for floor-div elision, index ranges for
`ix()` elision, no-overflow for unchecked arithmetic) — an
optimiser's job, and each proof has to be exactly right or the
never-silently-wrong guarantee breaks. If you need the last
49%, write the Rust by hand; if you need your
Python to run 15–62×
faster without leaving Python, that's the trade on offer.
