# Changelog

## 1.2.0 — 2026-12-16

### Added
- Forward optimizer (`copperhead/optimizer.py`, docs in
  `docs/OPTIMIZER.md`): opt-in via `@cp.jit(optimize="forward")` or
  `optimize=1..5`; the default code path is unchanged. A beam search over
  proof-guarded transformations evolves the generated Rust towards
  hand-written form: dead-prelude elimination, loop idioms and iterator
  zip, bounds/overflow elision and floor-div/mod native forms where
  interval/guard/allocation analysis proves the check cannot fire,
  strength reduction, type narrowing, read-only slices (no input copy or
  copyback clone), CSE/hoisting, DCE, constant propagation, inline hints,
  recursion-depth elision for acyclic call graphs, and readable names.
  Levels 0-4 preserve exact CPython semantics; level 5 adds float
  reassociation and approximate math only with the explicit
  `allow_float_reassoc` / `allow_approx_math` permissions. The winning
  candidate is differentially verified against the plain build on the
  first call and discarded on any mismatch or build failure; the compile
  cache key includes the optimizer version and settings fingerprint.
- Algorithm substitutions at level 4+: arithmetic series and sum of
  squares to O(1) closed forms in checked `i128` with `i64::try_from`
  and CPython fallback (`Err(1)`) on overflow, geometric power, iterator
  count/min/max/position, slice fill, and `extend_from_slice` copy.
  Substitutions are skipped inside `try`/`except`.
- Export CLI: `copperhead optimize simulation.py --level 5
  --export-rust` writes a standalone Cargo project (`simulation.rs`,
  `Cargo.toml`, `optimization-report.json`, `benchmark-results.json`,
  `equivalence-tests.rs`, `README.md`), formatted with rustfmt when
  available and verified with `cargo test` unless `--no-verify` is
  given. Without `--export-rust` it prints the optimization report JSON.

- Hand-written Rust benchmark (`benchmarks/handwritten/`): idiomatic
  hand-written Rust for the seven showcase workloads, compiled with the
  same rustc flags and called through the same ctypes boundary. Copperhead
  runs at a median 51% of hand-written speed (32-79% across cases); the
  gap analysis is in `benchmarks/handwritten/RESULTS.md`.
- Release bundle zip (`benchmarks/make_bundle.py`): one deterministic
  zip with the exact PyPI sdist + wheel (sha256-verified against PyPI),
  docs, the hand-written benchmark, optimizer docs, runnable examples and
  a manifest. The Rust toolchain is not bundled (hundreds of MB,
  platform-specific); install `rustc` via rustup.

## 1.1.0 — 2026-12-16

### Added
- Mutating list/dict arguments: append/extend/insert/remove/pop/sort/
  reverse/clear, item and slice assignment, `del`, `+=`, `*=`, `|=`;
  changes are copied back preserving object identity, with
  snapshot/restore before any Python re-run on native error. The same
  container passed twice, and array/numpy mutation, run in Python.
- Returning dicts, local dicts and dict literals, dict
  pop/setdefault/update/clear/copy, list/dict comprehensions.
- `try`/`except`/`else`/`finally` with native handlers (error codes map
  to exception types incl. hierarchy matching), `raise` with message,
  bare re-raise, `assert` with message, `str(e)` in handlers.
  Uncaught errors re-run in Python for the genuine exception/message.
- `str(x)`, `int(str[, base])`, `float(str)` with CPython parsing rules.
- Complete `str` method set with exact Unicode semantics (case mapping
  incl. multi-char and final sigma, split/join/strip/replace/search,
  partition, padding, predicates, format/format_map/f-strings with the
  full format-spec language, encode/decode utf-8/ascii/latin-1,
  translate/maketrans, repr/ascii). Tables generated from CPython's
  unicodedata at codegen time, cached, embedded only when needed.
- Tuples may contain str/list/dict/bytes values; tuple returns encode
  buffer elements. `sorted`/`list`/`dict()` builtins; `list(reversed())`
  (bare `reversed()` falls back: it is an iterator in Python).
- Generators: `yield`/`yield from` (list/str/range/dict/genexp), return
  value via `StopIteration.value`, partial yields before an exception
  then the genuine Python exception. Materialised on first `next()` —
  values/order/errors exact, side-effect timing documented; infinite
  generators and `x = yield` (send semantics) fall back loudly.

## 1.0.0 — 2026-12-16

### Removed (breaking)
- Legacy v0.1.0 modules retired: `transpiler`, `parser`, `compiler`,
  `registry`, `llm`, `interpreter`, `debugger`, examples, and the old
  console-script commands built on them. The `copperhead` CLI is now
  minimal (`--version`, `doctor`, `cache info|clear`). Legacy names in
  `copperhead/__init__` (`Vec`, `HashMap`, `Option`, `Result`, `mut`,
  `ref`, `math`, import hook) are gone; annotation aliases (`cp.i64`
  etc.), `jit`, `compile` and `no_gil` remain. Everything removed is
  preserved in git history.

### Fixed
- int/int division is now correctly rounded, matching CPython exactly
  (previously 1 ulp off for large ints).
- Chained assignment of a list (`a = b = [...]`) falls back to Python
  instead of breaking aliasing semantics.
- Bool/mixed lists are no longer compiled as `list[int]` (element type
  changed `True` to `1`).

### Added
- Strings: `str` arguments compile natively (code-point representation,
  exact Unicode semantics) — `len`, indexing, iteration, comparison,
  slicing, membership, concatenation, repetition, `startswith`/`endswith`/
  `find`/`count`/`index`, `ord`/`chr`, `min`/`max`.
- Dicts: `dict[int, int|float]` and `dict[str, int|float]` arguments —
  `d[k]` (missing key re-runs for the genuine `KeyError`), `d.get(k,
  default)`, `k in d`, `len`, and iteration over keys/`keys()`/`values()`/
  `items()` in insertion order. Lookup is a linear scan up to 64 entries,
  then an entry-built hash index (O(1) average). Mutating a dict
  argument and empty dicts fall back.
- Tuples of scalars as values: multi-value returns, constant and runtime
  indexing, unpacking call results and tuple variables, tuple arguments.
  Unpack length mismatches re-run in Python for the genuine `ValueError`.
- List slicing `xs[a:b:c]` with exact CPython clamping (negative bounds
  and steps, omitted bounds); slices work in assignments, `len`/`sum`/
  `min`/`max`, for loops, `enumerate`/`zip`, and membership.
- Membership `x in xs` / `x not in xs` for int/float lists with exact
  cross-type equality; a NaN needle re-runs in Python so identity-or-
  equality semantics stay exact.
- `enumerate(xs[, start])` and `zip(xs, ys)` in for loops.
- `min(xs)` / `max(xs)` over a list.
- `round(x)` with Python half-to-even semantics.
- `q, r = divmod(a, b)` for int and float.
- Differential fuzz tests against CPython.

- Returning `str`, `list[int]` and `list[float]` from compiled functions
  (slices, concatenation and repetition included), via a copy-out buffer
  protocol with explicit free — no leaks. List concatenation/repetition
  (`xs + ys`, `xs * n`) also compile generally.

### Performance
- Compile cache: libraries stripped (4.45MB → 0.31MB each, same speed),
  LRU pruning under `COPPERHEAD_CACHE_MAX_MB` (default 512MB; the cache
  previously grew unbounded), concurrent compiles of the same function
  serialised with a lock, retained `.rs` files dropped, and the
  `rustc -vV` version probe disk-cached (~30ms saved per process).
  First-call compile is rustc-bound (~0.25s warm for a representative
  function; codegen itself is <1ms).
- Redundant bounds checks elided after index validation
  (sieve benchmark ~99ms → ~90ms on the development machine).
- Generated code built with `codegen-units=1`.

## 0.2.0

- `@cp.jit`: decorate a Python function, get a native Rust
  implementation compiled with `rustc` and called via `ctypes`.
- Exact CPython semantics with loud fallback for anything unsupported.
- Published to PyPI as `copperhead-rust-python` via trusted publishing.
