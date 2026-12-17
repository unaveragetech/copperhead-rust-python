# Forward optimizer

Copperhead's JIT code generator is deliberately conservative. It emits a
large shared prelude of Python-semantics helpers and, at every operation,
the check that makes that operation exact for *all* inputs: checked integer
arithmetic (so overflow can hand the call back to CPython for a big-int
result), floor-division helpers (so `-7 // 2 == -4`, not `-3`), bounds
validation (so a bad index becomes `IndexError`), and range-loop
scaffolding (so step-0 and overflow-done behaviour match `range`).

Most of those checks are load-bearing in general. The forward optimizer
removes or rewrites them only where it can *prove*, for the specific
function being compiled, that the check can never fire or that a native
Rust form is equivalent. The result is meant to read like hand-written
Rust: iterators instead of index scaffolding, slices instead of copied
vectors, closed forms instead of accumulation loops, and meaningful names
instead of generated temporaries.

The optimizer is opt-in. The default code path is unchanged.

```python
import copperhead as cp

@cp.jit(optimize="forward")   # level 4, strict semantics
def dot(a, b):
    s = 0.0
    for i in range(len(a)):
        s += a[i] * b[i]
    return s
```

`optimize=True` also means level 4. `optimize=None`, `False`, or `0`
disables the optimizer. Integer levels `1`–`5` select the levels below;
anything else raises `ValueError`. The same options are accepted by
`cp.compile(...)`.

## How it works

```text
Python function
      |
      v
JIT code generator --------> plain generated Rust (exact for all inputs)
      |                              |
      |                              v
      |                     abstract interpretation
      |                     - interval analysis with widening
      |                     - enclosing if/while/for guard facts
      |                     - early-return/break/continue guards
      |                     - allocation-length relations
      |                     - engine invariants (mk_vec cap)
      |                              |
      |                              v
      |                     beam search over proof-guarded
      |                     transformations (canonical order,
      |                     subsets explored, polish to fixpoint,
      |                     readable renaming last)
      |                              |
      |                              v
      |                     optimized Rust candidate
      |                              |
      +---- plain build <---- differential verification
             (fallback)       on the first call's arguments:
                              exact value (floats by repr),
                              error code, yielded values,
                              container copybacks
                                      |
                          match ------+------ mismatch / build failure
                            |                       |
                            v                       v
                     optimized build          plain build
                     (cached under a key      (optimizer result
                      including optimizer      discarded)
                      version + settings)
```

Key design points:

- **Proof first, search second.** A transformation fires only when its
  proof obligation is discharged by the analysis. The beam search chooses
  *which proven transformations to combine*; it never trades correctness
  for score.
- **Engine-aware.** The analysis knows which checks are load-bearing for
  exact CPython semantics and which engine invariants it may lean on. For
  example, `mk_vec` refuses allocations above `2**28` elements and the
  call re-runs in Python, so after a successful allocation the size
  variable is bounded — but that bound is *not* applied at the allocation
  site itself, where it would be circular.
- **Objective.** The static cost model combines lines, helper
  definitions, checked operations, helper calls, bytes, remaining
  range-loop scaffolds, remaining loops, and entry copies/clones, with
  credits for `#[inline(always)]`, hoisted shared expressions, and
  level-5 partial sums. Callers of `optimize_source(...)` may also supply
  a `measure=` callable; its measured runtime is added to the objective.
  The JIT path uses the static model only, because compiling and timing
  every candidate on the first call would cost more than it saves.
- **Verification and fallback.** On the first call, the optimized build
  is differentially checked against the plain build on that call's
  arguments (deep-copied for each) **plus branch-aware probe variants**
  derived from them: comparison boundaries extracted from the AST
  and hit exactly with +/-1 / nextafter neighbours. Boundaries may
  be literals, folded globals/closure values, simple local
  definitions, arithmetic over those, constant calls resolved by
  **bounded interpretation** (allowlisted builtins resolved by
  object identity -- a user function merely *named* `abs` is not
  trusted -- and plain user helpers interpreted straight-line over
  exact bounded scalars, never invoked; control flow, attribute or
  method access, subclasses, and anything unsupported decline the
  boundary, which is then simply skipped). Classification of every
  external object is by identity only (`type(v) is X`): tuple
  membership would run a metaclass `__eq__`, `isinstance` would
  consult a spoofed `__class__`, and mutable `math.*` attributes
  (`isfinite`, `floor`, `nextafter`, `pi`, ...) are never called or
  trusted unvalidated -- rejecting a value never executes it,
  linear forms in one or more parameters (`x + 1 == 12345`,
  `x + y == LIMIT` solved against the sample), `in` collections,
  match patterns, and element paths deep in containers
  (`xs[i][j] == c`, `d["k"] == c`). Int boundaries span the full
  i64 range. Plus every bool flipped, ints shrunk toward zero with
  their sign kept, truncated containers (see `optimizer.probe_inputs`).
  Sample-only checking missed alternate paths -- 1.2.0 shipped a
  dead-store bug that passed `branch(True)` and silently broke
  `branch(False)`; the probes exist so that class of bug is caught
  before the candidate is accepted. Comparison is exact: value
  including float representation, error code, generator yields, and
  container copybacks. Read-only containers must additionally show an
  unchanged copyback in the plain build. A probe that does not
  terminate within the timeout counts as a verification failure.
- **Per-transform rollback.** If the full candidate fails to compile or
  verify, transforms are re-accepted greedily in level order, each kept
  only if the cumulative candidate still compiles and verifies. One bad
  transform therefore does not discard the rest; the dropped transforms
  are named in `explain(...)`. Only if nothing survives is the plain
  build used. Eager compilation gets the same full differential check:
  with explicit sample arguments, or with samples synthesized from
  annotations/defaults (below).
- **Cache key.** Optimized builds are cached under a key that includes
  the optimizer version and a fingerprint of the settings (level,
  permission flags, beam width, enabled set, objective weights), so
  changing optimizer options never reuses a stale library. The plain
  path's cache key is unchanged.
- **Readable output.** `rust_source(...)` returns the optimized Rust with
  a header naming the optimizer version, settings fingerprint, and the
  transformations applied. `explain(...)` appends the optimizer summary
  and differential-check result when available.

First-call differential verification is a safety net, not a proof for all
inputs. The primary safety mechanism is that every strict transformation
is proof-guarded; the check exists to catch optimizer bugs, and the test
suite adds fixed-seed differential fuzzing against CPython (see
*Measured results* and `copperhead/tests/test_optimizer.py`).

### Eager compilation with sample arguments

Verification normally runs on the first call, using that call's
arguments as the sample. To compile (and verify) at import/decoration
time instead, pass example arguments:

```python
import copperhead as cp

@cp.jit(optimize="forward", strict=True, sample_args=(True,))
def branch(b):
    x = 10
    if b:
        x = 20
    return x

branch(False)   # 10 -- the probe flipped the sample bool and checked
                # this path before the candidate was accepted
```

`sample_args` implies eager compilation and runs exactly the
first-call check: the sample plus `optimizer.probe_inputs` variants,
compared against the plain build, with per-transform rollback on
failure (`explain(...)` names any rolled-back transform). It also
works without the optimizer, for plain eager JIT compilation. The
same compile can be triggered after decoration:

```python
branch.compile((True,))   # returns the JitFunction
```

`sample_args` must be a tuple with one value per parameter, each of a
specialisable type; a wrong shape or arity raises `TypeError` and an
unsupported type raises `cp.Unsupported`, at decoration time. Sample
containers are deep-copied, so eager compilation never mutates them.
`fn.compile()` with no arguments reuses the decorator's
`sample_args=` if given, else synthesizes sample arguments from
parameter annotations/defaults (`int`/`float`/`bool`/`str`/`bytes`,
`list[int|float|str]`, `dict[int|str, int|float]`, tuples of scalars)
and runs the same verification against them.
`@cp.jit(eager=True)` does the same at decoration time. A parameter
that can be neither annotated nor defaulted into a sample raises
`cp.Unsupported` naming it, with a concrete annotation/sample_args
example -- eager compilation is never silently unverified. Functions
with no retrievable source (REPL/`-c`/`exec`) run as plain Python;
`explain()` says why, reports any bytecode comparison constants it
found, and states that Copperhead never silently compiles from
bytecode (the translator needs source AST).

## Levels

| Level | Meaning |
|---|---|
| 0 | Plain generated Rust, unchanged. |
| 1 | Cleanup/readability: dead prelude, constant propagation, DCE, depth-parameter elision, inline hints, readable names. |
| 2 | Level-1 style cleanup plus proven loop idioms, floor-div/mod native forms, and float-division native forms. |
| 3 | Plus iterator zip, bounds elision, overflow elision, type narrowing, read-only slices, and CSE/hoisting. |
| 4 | All strict transformations, including algorithm substitution. This is `optimize="forward"`. |
| 5 | Level 4 plus float reassociation and approximate math, **only** when the matching permission flag is set. |

Strict semantics are the default at every level. Level 5 without
permissions is still exact. The two permissions are explicit and
independent:

```python
@cp.jit(optimize=5, allow_float_reassoc=True)
def total(a): ...

@cp.jit(optimize=5, allow_approx_math=True)
def inv_sqrt(x): ...
```

Permissioned level-5 builds are exempt from exact first-call differential
verification, because their results may legitimately differ from CPython
in the last bits (reassociation) or beyond (approximate math). Do not
enable them where bit-exact results matter.

## Transform catalog

Every transformation below fires only under its stated proof obligation.
Where the proof fails, the conservative generated form stays.

### `dead_prelude`
Removes prelude helpers unreachable from the compiled functions.
*Safety:* reachability closure from `cp_entry` and `cp_free_*` exports; an
item is kept if any kept item names it. Impl blocks and macro invocations
are kept when their target type is reachable, unknown top-level
constructs are kept, and standalone comments are dropped only when the
item they document was removed. A `cp_free_<kind>` export is removed only
when the entry point never hands out a buffer of that kind.

### `loop_idiom`
Range-loop scaffolding becomes `for var in start..end`; list-index
iteration becomes `for &x in vec.iter()`; `loop { if !(cond) { break; }
... }` becomes `while cond`.
*Safety:* only for literal step `1` (or `-1` with a literal end), where
the scaffolding's step-0 error and overflow-done flag are provably
unreachable. Other steps keep the scaffolding. The loop variable is still
assigned each iteration when it is used after the loop or mutated in the
body. List iteration requires a `Copy` element type and an unmutated vec.

### `iterator_zip`
An index loop over `range(len(a))` reading `a[i]`, `b[i]`, ... becomes
`a.iter().zip(b.iter())`.
*Safety:* the loop variable is used only in those reads, the lists are
unmutated in the body, and element types are `Copy`. A length guard
(`if b.len() < a.len() { return Err(4); }`) reproduces the `IndexError`
a shorter secondary list would raise. Skipped inside `try`/`except`,
where error timing is observable.

### `bounds_elision`
`ix(expr, vec.len())?` becomes `expr as usize` where
`0 <= expr < len(vec)` is proven.
*Safety:* proofs come from range-loop bounds directly against `len(vec)`,
allocation-length relations (for example `len(flags) == n + 1` with
`j <= n`), resolved temporary bounds, literal allocation lengths, and
`i * n + j` into an `n * n` allocation with `i, j < n`. Otherwise `ix`
stays: it is what turns a bad index into a Python `IndexError`.

### `floor_div_mod_native`
`mod_i`/`fdiv_i` become `%`, `/`, `&`, or `>>` where signs are proven.
*Safety:* floor and truncating division agree when dividend and divisor
have the same sign (or the dividend is zero); a proven non-zero divisor
discharges the `ZeroDivisionError` check. A positive power-of-two divisor
with a non-negative dividend becomes mask/shift (strength reduction); the
negative-divisor/non-positive-dividend case is handled symmetrically.
Unproven signs keep the helper: `-7 // 2 == -4`.

### `overflow_elision`
`ck(x.checked_op(y))?` becomes the plain operator where overflow is
proven impossible. Constant folding and arithmetic identities are
included.
*Safety:* interval analysis (for example an LCG state in `[0, 2**31)`, so
`1103515245 * state + 12345 < i64::MAX`), guard facts (for example
`n >= 2` after the fib base case, so `n - 1` and `n - 2` are plain), the
`mk_vec` `2**28` allocation cap, a product-cap proof (`x * n` with
`0 <= x < n` after an `n * n` allocation succeeded), and the counter rule
(a non-negative constant-initialised counter whose only mutation is `+1`
inside exactly one non-negative range loop cannot reach `i64::MAX`).
Unproven checks stay: they are what hands big-int results back to
CPython. In Collatz, `3 * n + 1` keeps its checked form.

### `float_div_native`
`div_f(x, nonzero_const)` becomes `x / const`; a power-of-two divisor
becomes multiplication by the exact reciprocal.
*Safety:* `div_f` only adds a zero-divisor check, which a non-zero
constant discharges. Scaling by a power of two is exact, so the
multiplication is bit-identical. Non-constant or zero divisors keep the
helper, preserving `ZeroDivisionError`.

### `const_propagation`
Literal folding, redundant cast/parenthesis removal, `len()` spelling
simplification, dead initialisers, and unreachable trailing `Err(1)`
removal.
*Safety:* each rewrite is a syntactic identity in Rust. Dead-initialiser
removal requires the same literal to be re-assigned before any read, and
never removes a reset inside a loop the declaration sits outside (a
later statement in the loop may modify the variable before the next
iteration reaches the reset). Call-argument parentheses are never
stripped.

### `depth_param_elision`
Removes the generated `__d` recursion-depth parameter and its guard when
the call graph is acyclic.
*Safety:* depth is then bounded by the number of compiled functions
(required to be below 1500), so the `Err(5)` guard can never fire.
Recursive functions keep the parameter (renamed `depth`): it reproduces
`RecursionError`.

### `inline_helpers`
Adds `#[inline(always)]` to small non-recursive helpers.
*Safety:* an inlining hint only; no semantic change. The root function
called once from `cp_entry` is not marked.

### `type_narrowing`
An index loop variable narrows `i64 -> usize`; a `Vec<i64>` holding only
proven `0`/`1` writes with truthiness reads narrows to `Vec<bool>`.
*Safety:* the `usize` case requires the variable to only index the vec
whose length bounds the loop and to be unused after it. The `bool` case
requires every write to be a `0`/`1` literal and every read a truthiness
test, so the narrower element type is unobservable except in memory
bandwidth. Bool narrowing is strict and fires rarely.

### `dce`
Dead declaration and dead store elimination.
*Safety:* control-flow-aware liveness. A store is removed only when it
is overwritten on **every** execution path before any read -- the
reassigning statement must be reachable from the store with no branch,
loop, or block boundary in between -- or when it is never read again on
any path, loop back-edges included (so stores inside loops are kept
unless a straight-line reassignment kills them). Textual "next
occurrence is an assignment" is not sufficient: in
`x = 10; if b { x = 20; } return x;` the conditional assignment does
not kill `x = 10`. Only pure right-hand sides qualify; calls, `?`,
indexing, division, and parameter stores are never removed. A store
whose next assignment reads the old value (`state = f(state)`) is live
and is kept.

### `cse_hoisting`
Common-subexpression elimination and loop-invariant hoisting for pure
integer/length/cast expressions (`vec.len()`, integer multiply/add,
index arithmetic `i * n + j`, `x as f64` casts), named `shared_N` after
renaming.
*Safety:* candidates are pure and side-effect free. An invariant is
hoisted only when its variables are not assigned, compound-assigned,
shadowed by a `let`/`for` binding, captured by `&mut`, or mutated in
the loop, and it does not depend on the loop variable. Float arithmetic
is never commoned across occurrences, to avoid reassociation.

### `readonly_slice`
A read-only list parameter `&mut Vec<T>` becomes `&[T]`.
*Safety:* the parameter is never mutated, never passed by `&mut` or by
value, every use is slice-compatible, and there is no `.clone()` use
whose meaning would change. The entry point then skips the input
`.to_vec()` copy and the copyback clone, and the JIT is told which
containers are read-only so it does not apply the empty copyback.
Mutating list arguments keep `&mut Vec<T>` and their copyback.

### `algorithm_substitution`
Closed forms and iterator algorithms replace accumulation loops. Skipped
inside `try`/`except`, where error timing is observable. Each
substitution leaves an explanatory comment in the Rust.

- **Arithmetic series.** `total += a*i + b` over `start..end` (including
  the plain `i`, `a*i`, `i*a`, `i + b`, and constant forms, with bounded
  coefficients) becomes the O(1) closed form computed in `i128` with
  checked operations, converted back with `i64::try_from`. Overflow
  returns `Err(1)`, so the JIT re-runs the call in CPython for the exact
  big-int result. The loop variable is preserved after the loop when it
  is used (`end - 1` for a non-empty range).
- **Sum of squares.** `total += i*i` becomes
  `F(end - 1) - F(start - 1)` with `F(m) = m(m+1)(2m+1)/6`, in checked
  `i128`, with the same `Err(1)` fallback.
- **Geometric power.** An accumulator multiplied by a constant
  (absolute value above 1) each iteration becomes a checked `i128`
  power, handling zero accumulator/count; large counts return `Err(1)`
  for CPython recomputation. The loop variable is preserved when needed.
- **Iterator count.** A counting loop with a pure predicate becomes
  `.iter().filter(...).count()`, with the checked addition into the
  accumulator retained.
- **Iterator min/max.** An integer min/max loop becomes `.iter().min()`
  or `.max()`, combined with the initial accumulator.
- **Copy loop.** `for &x in src.iter() { dst.push(x); }` becomes
  `dst.extend_from_slice(&src)`.
- **Slice fill.** An index loop assigning a constant/pure value over a
  whole vec becomes `vec.fill(value)`.
- **Linear search.** An index search returning the index becomes
  `.iter().position(...)`.

*Safety:* the closed forms are exact integer identities; all intermediate
arithmetic is checked `i128`, and any overflow — including a final result
outside `i64` — returns `Err(1)` instead of wrapping, so CPython
recomputes the exact result under the JIT. Iterator forms preserve order
and element values; count/min/max/search predicates must be pure.

One honest caveat: the `Err(1)` fallback re-runs the original Python
function. If that function is itself an astronomically large loop whose
result overflows `i64` (for example summing `range(2**40)`), the fallback
will run that loop in Python. That is inherent to the existing
error-code/fallback design, and the substitution does not change the
result — only how long the overflow case takes.

### `float_reassoc` (level 5, permission required)
A float sum or dot-product reduction becomes four partial sums over
`chunks_exact(4)` plus a remainder loop.
*Safety:* none claimed for exactness — reassociation changes rounding.
It fires only at level 5 with `allow_float_reassoc=True`. The dot-product
form requires the existing shorter-list length guard.

### `approx_math` (level 5, permission required)
`1.0 / sqrt(x)` becomes an `f32` reciprocal square root cast back to
`f64`; `pow_f(x, 0.5)` becomes `sqrt(x)`.
*Safety:* none claimed for exactness — results change beyond the last
ulp. It fires only at level 5 with `allow_approx_math=True`.

### `readable_names`
`cp_<name>_<n>` becomes `<name>`; generated temporaries become meaningful
names (`a_item`, `end`, `index`, `series_start`, `shared_1`, `depth`,
`yielded`, ...).
*Safety:* renaming only, collision-checked per scope and Rust-keyword
aware. It runs last, because earlier analysis identifies user functions
by the generated `cp_` prefix. Prelude helper internals are left alone.

## What the output looks like

Dot product, level 4 (26 lines total, down from 807):

```rust
fn dot(a: &[f64], b: &[f64]) -> R<f64> {
    let mut s: f64 = 0.0;
    if b.len() < a.len() { return Err(4); }
    for (&a_item, &b_item) in a.iter().zip(b.iter()) {
        s = (s + (a_item * b_item));
    }
    return Ok(s);
}
```

Arithmetic series, level 4 — the O(n) loop is gone:

```rust
pub fn calculate(mut n: i64) -> R<i64> {
    let mut total: i64 = 0;
    // Algorithm substitution: O(n) accumulation loop -> O(1) closed form
    // in i128; overflow returns Err(1) so CPython recomputes the exact result.
    let series_start: i64 = 0;
    let series_end: i64 = n;
    total = {
        let count: i128 = (series_end as i128 - series_start as i128).max(0);
        let sum_of_indices: i128 =
            count.checked_mul(series_start as i128 + series_end as i128 - 1)
                 .ok_or(1)? / 2;
        let series_sum: i128 = 1i128.checked_mul(sum_of_indices)
            .and_then(|v| v.checked_add(0i128.checked_mul(count)?))
            .ok_or(1)?;
        i64::try_from(total as i128 + series_sum).map_err(|_| 1)?
    };
    return Ok(total);
}
```

Collatz keeps exactly the checks that are load-bearing: `while n > 1`,
`(n & 1) == 0`, and `n >> 1` are proven native forms, while `3 * n + 1`
stays checked so overflow still falls back to CPython.

## Exporting standalone Rust

```sh
copperhead optimize simulation.py --level 5 --export-rust
```

This writes a standalone Cargo project (default directory `optimized/`,
override with `--out DIR`):

```text
optimized/
  simulation.rs            optimized, formatted Rust (pub functions)
  Cargo.toml               [lib] + [[test]] equivalence-tests
  optimization-report.json per-function before/after stats, transforms
                           with justifications, warnings, verification
  benchmark-results.json   Python vs plain JIT vs optimized JIT timings
  equivalence-tests.rs     expected values computed by CPython
  README.md                how to build, test, and call the export
```

Details:

- Functions decorated with `@cp.jit` / `@cp.compile` are exported; if
  none are decorated, all top-level functions are. Only `math` imports,
  literal module-level constants, and function definitions (defaults
  and annotations stripped) are extracted — non-literal assignments
  and other module-level code are skipped with a warning, so merely
  loading the file does not run application logic. The exported
  functions themselves are then called for equivalence/benchmarks,
  which is the explicit purpose of the command.
- Parameter types come from annotations (`int`, `float`, `bool`, `str`,
  `list[int]`, `list[float]`, `list[str]`, and several `dict[...]` forms).
  Unannotated parameters default to `int`; the report records whether a
  function was fully annotated.
- Shared helpers are merged and deduplicated across functions, entry/free
  exports are dropped, functions are made `pub`, and the result is
  formatted with `rustfmt --edition 2021` when available.
- Equivalence tests compare exact values (floats by bit pattern), assert
  `is_err()` for CPython-error cases, and check mutated `&mut Vec`
  parameters after the call. Unsupported parameter/return shapes may fall
  back to an `is_ok()` assertion or be skipped; dict/tuple equivalence
  generation is limited.
- Verification runs `cargo test` in the export directory unless
  `--no-verify` is given; the return code and output tails are recorded
  in `optimization-report.json`, and the CLI exits non-zero if the tests
  fail. `--no-benchmark` skips timing. Without `--export-rust`, the same
  pipeline runs into a temporary directory and prints the report JSON.
- Level-5 permission flags (`--allow-float-reassoc`,
  `--allow-approx-math`) work as in the JIT. Without them, level 5 export
  is strict.
- Standalone callers handle `Result<T, i32>` themselves: the error code
  mirrors the CPython exception the original would raise (1 overflow,
  2 `ValueError`, 3 `ZeroDivisionError`, 4 `IndexError`,
  5 `RecursionError`, 6 `KeyError`, 10 fallback). Under the JIT those
  codes re-run the call in CPython; standalone, they are errors to
  handle. Strings cross as `Vec<u32>` code points, matching CPython
  string indexing exactly.

## Measured results

Showcase functions, plain JIT vs level 4 (`optimize="forward"`), best of
3 trials per case, compile time excluded, results verified equal before
timing. Inputs: dot over two 100,000-element lists; Collatz from
987,654,321; sieve to 100,000; Monte Carlo with 200,000 samples; fib(25);
series sum to 10,000,000.

| Case | Lines | Helpers | Checked ops | Helper calls | Plain | Optimized | Speedup |
|---|---:|---:|---:|---:|---:|---:|---:|
| dot | 807 -> 26 | 70 -> 2 | 4 -> 0 | 13 -> 0 | 36.81 ms | 9.69 ms | 3.80x |
| collatz | 802 -> 26 | 70 -> 3 | 6 -> 3 | 16 -> 3 | 6.3 us | 6.3 us | 1.00x |
| sieve | 817 -> 38 | 70 -> 4 | 9 -> 1 | 18 -> 1 | 355.2 us | 349.5 us | 1.02x |
| monte_carlo | 815 -> 32 | 70 -> 3 | 9 -> 0 | 21 -> 2 | 2176.6 us | 613.4 us | 3.55x |
| fib | 804 -> 21 | 70 -> 3 | 9 -> 1 | 17 -> 1 | 918.9 us | 960.0 us | 0.96x |
| calculate | 805 -> 27 | 70 -> 2 | 5 -> 4 | 12 -> 0 | 7313.9 us | 10.0 us | 728.8x |

Reading the table honestly: the large wins come from removing per-call
copies and per-iteration checks/helpers (dot, Monte Carlo) and from
algorithm substitution (calculate, where the optimized time is mostly
call overhead). Where rustc already optimizes the plain form well and the
remaining checks are load-bearing (Collatz, sieve, fib), runtime is
unchanged within noise — fib measured 0.96x, i.e. no improvement. The
source reduction is consistent everywhere: roughly 800 lines and 70
helpers down to a few dozen lines and a handful of helpers.

Extended benchmark (2026-12-16): 17 workloads — original showcase
seven plus branchy, string, dict, nested loops, recursion,
sorting/searching, matrix, parsing, optimizer/list and
optimizer/algorithm — plain vs forward L1/L4/L5 vs hand-written Rust,
median-of-9 native / median-of-3 CPython, interleaved, every column
verified equal (Python 3.12.3, rustc 1.100.1, Linux x86_64, AMD
EPYC 9D25). Plain median 60% of hand-written speed, forward L4
median 62%. Forward L4 vs plain highlights: Monte Carlo 3.24x
(31% -> 100% of hand-written), series sum 294x (O(1) substitution),
matrix stats 1.20x, dict counter 1.04x; honest regressions:
insertion sort 0.65x, Mandelbrot 0.93x. String checksum (10% of
hand-written) and parse-ints (5%) remain the weakest shapes —
code-point string representation vs byte scanning. Full table:
`benchmarks/handwritten/RESULTS.md`
(`python benchmarks/handwritten/bench.py`).

Correctness evidence in the test suite
(`copperhead/tests/test_optimizer.py`, 24 tests):

- default and level-0 output unchanged; invalid `optimize` values raise;
- each level reduces source; level-4 dot is the slice/zip form with
  read-only containers verified;
- unproven floor-div/mod and overflow checks are retained, including
  negative operands and `i64` extremes, with big-int fallback intact;
- series/sum-of-squares/geometric substitutions, iterator
  count/min/search, fill/copy, and substitution skipped inside `try`;
- level 5 without permission does not reassociate or approximate; with
  permission it does, with results approximately equal;
- fixed-seed differential fuzzing against CPython, 40 cases each for dot
  (including mismatched list lengths), Collatz, a polynomial over a list,
  clamp/div/mod, the series sum, and sieve;
- cache keys differ with optimizer settings;
- export produces all six files, the closed form is present with no
  `cp_entry`, and `cargo test` passes on the exported project.

## Limitations

- Differential verification checks the sample plus synthesized branch
  probes, including folded runtime constants, multi-variable linear
  boundaries, deep container paths, and full-i64-range int
  boundaries. What remains unreachable: constants behind impure or
  unresolvable calls (never evaluated), branches on state derived
  through unsupported operations, and container paths absent from
  the sample. It is a bug net over proof-guarded transformations,
  not a proof of equivalence for all inputs.
- Eager compilation needs either `sample_args=` or parameters that can
  be annotated/defaulted into samples; otherwise it raises
  `cp.Unsupported` naming the parameters (with a concrete example)
  instead of compiling unverified — by design. Functions with no
  source (REPL/`-c`/`exec`) run as plain Python; `explain()` reports
  the reason and any bytecode comparison constants, and Copperhead
  never silently compiles from bytecode.
- The analysis is deliberately conservative: pattern-bound variables,
  closure parameters, match bindings, and uncaptured assignment targets
  are treated as unknown unless bounded by a guard or allocation
  relation. When in doubt, the check stays.
- Algorithm substitution covers the patterns listed above; other loops
  keep their (possibly idiom-rewritten) form.
- Series/geometric overflow falls back to re-running the Python function,
  which can be expensive when the Python loop itself is huge.
- Level-5 permissioned transforms change float results and skip exact
  verification. They are off unless explicitly requested.
- Export supports standalone functions with annotated or defaulted
  parameter types; dict/tuple equivalence-test generation is limited, and
  module-level application code is not exported.
- Optimizing takes time on first compile (beam search over the generated
  source). The result is cached; steady-state calls do not re-run it.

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

