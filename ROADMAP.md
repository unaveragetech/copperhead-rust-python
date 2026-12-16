# Copperhead Roadmap

**Write Python. Run Rust.** `@cp.jit` compiles a Python function to native
Rust on first call; everything else about your program stays Python.

## Current status (v0.2.0, plus unreleased work)

The product is the JIT in `copperhead/jit.py`:

- On first call a function is specialised on the runtime types of its
  arguments (`int`, `float`, `bool`, `str`, `list[int]`, `list[float]`,
  `dict[int|str, int|float]`, tuples of scalars, `array.array`, 1-D numpy
  arrays), translated to Rust with exact CPython semantics, built with
  `rustc` (no Cargo project, no crates, no PyO3), cached on disk by content
  hash, and called through `ctypes` — which releases the GIL, so compiled
  functions run truly in parallel on threads.
- **Never silently wrong.** Anything the translator cannot reproduce
  exactly falls back to plain Python with one warning naming the reason
  (`strict=True` makes it an error). Runtime failures in native code
  (overflow, zero division, bad index, missing key, domain errors) re-run
  the call in Python so the genuine result or exception is produced.
- Supported: arithmetic with Python floor-div/mod and overflow checking,
  correctly-rounded int/int division, loops (`range`, lists, strings,
  dicts, `enumerate`, `zip`), recursion, calls between compiled functions,
  list literals/repetition/concat/`append`/slicing/membership, strings
  (code-point exact), dict lookup (hash index above 64 entries), tuples
  as values, returning `str`/`list`/tuple, `abs`, `min`, `max`, `sum`
  (int lists), `len`, `int`, `float`, `bool`, `round` (half-to-even),
  `divmod` unpacking, and a `math.*` subset.
- Not supported (falls back, loudly): sets, classes, try/except,
  `round(x, ndigits)`, float `sum` (CPython uses compensated summation),
  mutating arguments, I/O, most string methods (`split`/`join`/`upper`).
- Requires `rustc` on the machine (from [rustup.rs](https://rustup.rs));
  without it, functions run as plain Python.
- Published on PyPI as `copperhead-rust-python`; releases go through
  GitHub Actions trusted publishing (no API tokens).
- The legacy v0.1.0 PyO3-era modules were retired in the unreleased
  changes (preserved in git history); the `copperhead` CLI is now
  `--version` / `doctor` / `cache info|clear`.

## Next

### Correctness
- [x] Differential fuzz tests vs CPython (generated expressions, edge
      cases: overflow, negative div/mod, zero division, empty lists)
- [ ] Fuzz float `math.*` domain edges against CPython
- [ ] Property tests for list mutation patterns

### Coverage
- [x] `enumerate`, `zip`, `min`/`max` over a list, `round()`,
      `divmod` unpacking
- [x] Tuple values, list slicing, `x in xs` membership
- [x] Strings (code-point representation) and dicts
- [x] Returning `str` / `list[int]` / `list[float]`
- [ ] More string methods (`split`, `join`, `upper`/`lower`, `strip`)
- [ ] Sets

### Speed
- [x] Bounds-check elision after index validation; `codegen-units=1`
- [x] Compile cache: stripped libs, LRU pruning, concurrent-compile lock
- [x] Hash index for large dict lookups
- [ ] Cache sharing / pre-warming for known specialisations

### Packaging
- [x] Roadmap and changelog describe the current design
- [x] Legacy modules retired
- [ ] Wheels are not planned while compilation happens on the user's
      machine with their `rustc`; revisit if a bundled compiler story
      becomes viable
