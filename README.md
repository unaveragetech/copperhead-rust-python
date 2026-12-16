<div align="center">

# 🐍 Copperhead

### Write Python. Run Rust.

**One decorator compiles your Python function to native Rust — exact CPython semantics, or it falls back loudly. Never silently wrong.**

[![PyPI](https://img.shields.io/pypi/v/copperhead-rust-python?color=orange&logo=pypi&logoColor=white)](https://pypi.org/project/copperhead-rust-python/)
[![Python](https://img.shields.io/badge/python-3.9%2B-blue?logo=python&logoColor=white)](https://python.org)
[![Rust](https://img.shields.io/badge/compiled%20with-rustc-dea584?logo=rust&logoColor=white)](https://rustup.rs)
[![Tests](https://img.shields.io/badge/tests-429%20passing-brightgreen)](https://github.com/unaveragetech/copperhead-rust-python/tree/main/copperhead/tests)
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

## ⚡ Benchmarks

Measured 2026-12-16, Python 3.12.3, Linux x86_64, best of 3, compile excluded, results verified equal (`python benchmarks/jit_bench.py`):

| case | CPython | `@cp.jit` | speed-up | |
|---|---:|---:|---:|---|
| fib(30) | 181 ms | 8.4 ms | **22×** | `██████████████████████` |
| Collatz up to 300,000 | 3,790 ms | 120.7 ms | **31×** | `███████████████████████████████` |
| Mandelbrot 300×300 | 509 ms | 11.9 ms | **43×** | `███████████████████████████████████████████` |
| Sieve of Eratosthenes, n = 5M | 775 ms | 87.7 ms | **9×** | `█████████` |

Speed-ups depend on the workload; code dominated by calls into other libraries will not speed up.

## 🚀 Quick start

```bash
pip install copperhead-rust-python     # imported as `copperhead`
# or straight from GitHub:
pip install git+https://github.com/unaveragetech/copperhead-rust-python.git
```

Copperhead needs `rustc` ([rustup.rs](https://rustup.rs)) to compile. Check with:

```bash
python -c "import copperhead as cp; print(cp.rust_available())"   # -> True
```

Without `rustc` everything still works — decorated functions simply run as plain Python. Requires Python 3.9+. Compiled libraries are cached in `~/.cache/copperhead` (Windows: `%LOCALAPPDATA%\copperhead`; override with `COPPERHEAD_CACHE`, wipe with `cp.clear_cache()`).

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
| `@cp.jit(eager=True)` | compile at import time when every parameter is annotated (`x: int`, `y: float`, ...) |
| `@cp.no_gil` | same, and documents that the function is meant to be run from threads |

Introspection: `f.explain(*args)` (why is it / isn't it compiled), `f.rust_source(*args)` (the generated Rust), `f.py_func` (the original), `f.native_calls` / `f.python_calls`. Set `COPPERHEAD_DISABLE=1` to run everything as plain Python.

## ✅ Supported subset

| Compiles natively | Falls back to Python (with one warning) |
|---|---|
| `int` / `float` / `bool` scalars | classes, `try`/`except` |
| `list[int]`, `list[float]`, `array.array`, 1-D numpy arrays (read-only) | `try`/`except`, `print`, I/O |
| `if` / `while` / `for … in range()` / `for x in list`, `break` / `continue` | `isinstance`, generators, `with` |
| `enumerate(xs[, start])`, `zip(xs, ys)` | mutating arguments |
| local lists (`[0] * n`, `append`, indexing), tuple swaps | anything not reproducible exactly |
| tuples of scalars: return, index, unpack, arguments | nested tuples / tuples of lists |
| list slicing `xs[a:b:c]` (negative bounds/steps, exact clamping) | slice assignment |
| membership `x in xs` / `x not in xs` (exact int/float equality) | returning `dict` |
| returning `str`, `list[int]`, `list[float]` (incl. slices, concat, repetition) | |
| `str` arguments: `len`, indexing, iteration, comparison, slicing, `in`, `+`, `*`, `startswith`/`endswith`/`find`/`count`/`index`, `ord`/`chr`, `min`/`max` — exact Unicode (code points) | most other `str` methods (`split`, `join`, `upper`, …) |
| `dict[int, int|float]` / `dict[str, int|float]` arguments: `d[k]`, `d.get(k, default)`, `k in d`, `len`, iteration over keys/`keys()`/`values()`/`items()` in insertion order | mutating a dict argument, empty dicts (types unknowable), float/bool keys or values |
| `len`, `abs`, `min`, `max` (incl. `min/max(list)`), `sum()` of int lists | |
| `round(x)` (half-to-even), `q, r = divmod(a, b)` | `round(x, ndigits)` |
| `int()`, `float()`, `bool()`, `math.*` (sqrt, sin, cos, exp, log, floor, ceil, …) | |
| calls to other functions in the same module, recursion included | |
| `raise` / `assert` (re-run in Python for the real exception) | |

Functions must be pure (no I/O, no mutation of arguments). Dict lookup is a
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

<details>
<summary><b>Also in this repository: the experimental PyO3 pipeline + CLI</b></summary>

A second, **experimental** pipeline (`copperhead build`) transpiles annotated functions to a PyO3 extension module via Cargo (`.pyd` on Windows, `.so` elsewhere) so they can be shipped as a package. It builds and imports real extensions (single files and directory bundles) and runs in *strict* mode: if a construct would lose its Python semantics (`try`, `with`, `isinstance`, `yield`, ...) the build fails with an explanation instead of generating placeholder code.

The `copperhead` console script also carries the legacy v0.1.0 tooling: AI code generation, interactive interpreter, module registry, and debugger. Run `copperhead --help` for the command list. The JIT above is the current product; keep-vs-retire for the legacy modules is an open decision in the [roadmap](ROADMAP.md).

</details>

## 🧪 Testing

```bash
python -m pytest copperhead/tests   # 455 tests
python benchmarks/jit_bench.py      # speed, with result-equality checks
```

Includes differential tests that run each function in Python and in Rust and compare results *and* exceptions, fuzz tests against CPython (generated expressions, overflow, negative div/mod, zero division, empty lists), and end-to-end build/import tests.

## 🗺️ More

- 📋 [Roadmap](ROADMAP.md) — what's next
- 📝 [Changelog](CHANGELOG.md)
- 📦 [PyPI: copperhead-rust-python](https://pypi.org/project/copperhead-rust-python/)
- 🐛 [Issues](https://github.com/unaveragetech/copperhead-rust-python/issues)

## 📄 License

SDUC 1.1 — see [LICENSE](LICENSE).
