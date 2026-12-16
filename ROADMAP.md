# Copperhead Roadmap

**Write Python. Run Rust.** `@cp.jit` compiles a Python function to native
Rust on first call; everything else about your program stays Python.

## Current status (v0.2.0, plus unreleased work)

The product is the JIT in `copperhead/jit.py`:

- On first call a function is specialised on the runtime types of its
  arguments (`int`, `float`, `bool`, `list[int]`, `list[float]`,
  `array.array`, 1-D numpy arrays), translated to Rust with exact CPython
  semantics, built with `rustc` (no Cargo project, no crates, no PyO3),
  cached on disk by content hash, and called through `ctypes` — which
  releases the GIL, so compiled functions run truly in parallel on threads.
- **Never silently wrong.** Anything the translator cannot reproduce
  exactly falls back to plain Python with one warning naming the reason
  (`strict=True` makes it an error). Runtime failures in native code
  (overflow, zero division, bad index, domain errors) re-run the call in
  Python so the genuine result or exception is produced.
- Supported: arithmetic with Python floor-div/mod and overflow checking,
  correctly-rounded int/int division, loops (`range`, lists, `enumerate`,
  `zip`), recursion (including mutual, with return annotations), calls
  between compiled functions, list literals/repetition/`append`/indexing,
  `abs`, `min`, `max`, `sum` (int lists), `len`, `int`, `float`, `bool`,
  `round` (half-to-even), `divmod` unpacking, and a `math.*` subset.
- Not supported (falls back, loudly): strings, dicts, sets, classes,
  try/except, slicing, `round(x, ndigits)`, float `sum` (CPython uses
  compensated summation), mutating arguments, I/O.
- Requires `rustc` on the machine (from [rustup.rs](https://rustup.rs));
  without it, functions run as plain Python.
- Published on PyPI as `copperhead-rust-python`; releases go through
  GitHub Actions trusted publishing (no API tokens).

The older modules (`transpiler`, `parser`, `compiler`, `registry`, `llm`,
`interpreter`, `debugger`, `cli`) are the legacy v0.1.0 PyO3/Cargo
pipeline. They still back the `copperhead` console script and most of the
test suite, so they ship, but they are not where new work goes. Their
future (keep as a separate tool, or retire) is an open decision.

## Next

### Correctness
- [x] Differential fuzz tests vs CPython (generated expressions, edge
      cases: overflow, negative div/mod, zero division, empty lists)
- [ ] Fuzz float `math.*` domain edges against CPython
- [ ] Property tests for list mutation patterns

### Coverage
- [x] `enumerate`, `zip`, `min`/`max` over a list, `round()`,
      `divmod` unpacking
- [ ] Tuple values (fixed-size, homogeneous) as locals/returns
- [ ] Slicing of lists (`xs[a:b]`) with exact CPython clamping
- [ ] `x in xs` membership
- [ ] String support is a research question, not a promise: exact
      CPython string semantics in generated Rust is a large surface

### Speed
- [x] Bounds-check elision after index validation; `codegen-units=1`
- [ ] Compile-time: measure and trim first-call latency
- [ ] Cache sharing / pre-warming for known specialisations

### Packaging
- [x] Roadmap and changelog describe the current design
- [ ] Decide the legacy modules' fate (separate tool vs retire)
- [ ] Wheels are not planned while compilation happens on the user's
      machine with their `rustc`; revisit if a bundled compiler story
      becomes viable
