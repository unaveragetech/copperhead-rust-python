# Changelog

## Unreleased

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
  `find`/`count`/`index`, `ord`/`chr`, `min`/`max`. Returning a string
  still falls back.
- Dicts: `dict[int, int|float]` and `dict[str, int|float]` arguments —
  `d[k]` (missing key re-runs for the genuine `KeyError`), `d.get(k,
  default)`, `k in d`, `len`, and iteration over keys/`keys()`/`values()`/
  `items()` in insertion order. Lookup is a linear scan. Mutating a dict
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

### Performance
- Redundant bounds checks elided after index validation
  (sieve benchmark ~99ms → ~90ms on the development machine).
- Generated code built with `codegen-units=1`.

## 0.2.0

- `@cp.jit`: decorate a Python function, get a native Rust
  implementation compiled with `rustc` and called via `ctypes`.
- Exact CPython semantics with loud fallback for anything unsupported.
- Published to PyPI as `copperhead-rust-python` via trusted publishing.
