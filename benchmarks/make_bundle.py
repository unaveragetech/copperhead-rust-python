"""Build the Copperhead release bundle zip.

Run:  python benchmarks/make_bundle.py [--version 1.3.4] [--output PATH]

The bundle is a single self-contained zip for people who want everything
in one download instead of hunting across PyPI, GitHub and the docs:

    copperhead-<version>-bundle/
      README-BUNDLE.md          install instructions (start here)
      MANIFEST.txt              versions + sha256 of every bundled file
      dist/                     the exact sdist + wheel published on PyPI
      README.md  SHOWCASE.md  CHANGELOG.md  LICENSE
      docs/OPTIMIZER.md         forward-optimizer documentation
      docs/assets/handwritten.png
      benchmarks/handwritten/   bench.py, handwritten.rs, RESULTS.md,
                                results.json
      benchmarks/showcase.py    (imported by the handwritten bench)
      benchmarks/regression.py  benchmark regression harness + baseline
      benchmarks/optimizer_showcase.py, numba_benchmark.py
                                (imported by the regression harness)
      benchmarks/jit_bench.py
      examples/                 small runnable programs

The sdist and wheel are downloaded from PyPI and verified against the
sha256 digests PyPI publishes for them, so the bundle can never silently
contain a locally rebuilt (and therefore different) artifact. If the
download or the hash check fails, the script stops and writes nothing.

The Rust toolchain is deliberately NOT bundled: a rustc + std install is
hundreds of megabytes and specific to one OS/architecture, which would
dwarf this bundle and go stale immediately. The bundle README points at
https://rustup.rs instead. Copperhead also works without rustc --
decorated functions then simply run as plain Python.

The zip is deterministic (sorted entries, fixed timestamps), so rebuilding
from the same tree and the same PyPI files produces a byte-identical zip.
"""

import argparse
import hashlib
import json
import os
import sys
import urllib.request
import zipfile

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
PACKAGE = "copperhead-rust-python"
PYPI_JSON = "https://pypi.org/pypi/{package}/{version}/json"
RELEASE_URL = ("https://github.com/unaveragetech/copperhead-rust-python"
               "/releases/tag/v{version}")

# Repo files copied into the bundle, paths preserved so relative links
# between them (e.g. RESULTS.md -> ../../docs/assets/handwritten.png)
# keep working after unzipping.
REPO_FILES = [
    "README.md",
    "SHOWCASE.md",
    "CHANGELOG.md",
    "LICENSE",
    "docs/OPTIMIZER.md",
    "docs/JIT.md",
    "docs/assets/handwritten.png",
    "benchmarks/handwritten/bench.py",
    "benchmarks/handwritten/handwritten.rs",
    "benchmarks/handwritten/RESULTS.md",
    "benchmarks/handwritten/results.json",
    "benchmarks/showcase.py",
    "benchmarks/optimizer_showcase.py",
    "benchmarks/numba_benchmark.py",
    "benchmarks/regression.py",
    "benchmarks/regression-baseline.json",
    "benchmarks/extended_workloads.py",
    "benchmarks/jit_bench.py",
    "benchmarks/make_bundle.py",
]

EXAMPLES = {
    "examples/01_collatz.py": '''\
"""Collatz: one decorator, native speed, exact Python semantics.

Run:  python examples/01_collatz.py
The first call compiles the function to Rust with rustc (about a second,
cached on disk afterwards). Without rustc it still runs, as plain Python.
"""
import time

import copperhead as cp


@cp.jit
def collatz_total(limit):
    best = 0
    for start in range(1, limit):
        n, steps = start, 0
        while n != 1:
            n = n // 2 if n % 2 == 0 else 3 * n + 1
            steps += 1
        best = max(best, steps)
    return best


if __name__ == "__main__":
    print("rustc available:", cp.rust_available())
    t0 = time.perf_counter()
    answer = collatz_total(300_000)
    first = time.perf_counter() - t0
    t0 = time.perf_counter()
    assert collatz_total(300_000) == answer
    second = time.perf_counter() - t0
    print(f"longest Collatz chain under 300,000: {answer} steps")
    print(f"first call (compile + run): {first * 1000:.0f} ms")
    print(f"second call (native, cached): {second * 1000:.1f} ms")
''',
    "examples/02_mandelbrot.py": '''\
"""Mandelbrot escape counts, plus a look at the generated Rust.

Run:  python examples/02_mandelbrot.py
"""
import copperhead as cp


@cp.jit
def mandelbrot(size):
    total = 0
    for y in range(size):
        for x in range(size):
            cr = -2.0 + 3.0 * x / size
            ci = -1.5 + 3.0 * y / size
            zr = 0.0
            zi = 0.0
            n = 0
            while n < 100 and zr * zr + zi * zi <= 4.0:
                zr, zi = zr * zr - zi * zi + cr, 2.0 * zr * zi + ci
                n += 1
            total += n
    return total


if __name__ == "__main__":
    print("total escape iterations, 400x400 grid:", mandelbrot(400))
    print("native calls:", mandelbrot.native_calls,
          "| python fallbacks:", mandelbrot.python_calls)
    source = mandelbrot.rust_source(400)
    print(f"generated Rust: {len(source.splitlines())} lines "
          "(mandelbrot.rust_source(400) returns it all)")
''',
    "examples/03_optimizer_preview.py": '''\
"""Forward optimizer example.

The forward optimizer ships in the package from 1.2.0 (docs in
docs/OPTIMIZER.md). This example still runs either way: with 1.2.0+ it
uses optimize="forward"; with an older build it says so and runs the
plain JIT.

Run:  python examples/03_optimizer_preview.py
"""
import copperhead as cp


def dot(a, b):
    s = 0.0
    for i in range(len(a)):
        s += a[i] * b[i]
    return s


if __name__ == "__main__":
    xs = [float(i) for i in range(1000)]
    ys = [float(i) * 0.5 for i in range(1000)]
    try:
        fast_dot = cp.jit(optimize="forward")(dot)
    except TypeError:
        print("this build has no optimizer (pre-1.2.0) -- plain JIT:")
        fast_dot = cp.jit(dot)
    print("dot:", fast_dot(xs, ys), "| expected:", dot(xs, ys))
''',
}


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def fetch_pypi_files(version):
    """Download the exact sdist + wheel for `version` from PyPI.

    Returns {filename: bytes}. Raises SystemExit on any mismatch between
    the downloaded bytes and the sha256 digests PyPI publishes.
    """
    url = PYPI_JSON.format(package=PACKAGE, version=version)
    print(f"fetching {url}")
    with urllib.request.urlopen(url, timeout=60) as resp:
        meta = json.load(resp)
    files = {}
    for entry in meta["urls"]:
        name = entry["filename"]
        if not (name.endswith(".whl") or name.endswith(".tar.gz")):
            continue
        print(f"downloading {name} ({entry['size']} bytes)")
        with urllib.request.urlopen(entry["url"], timeout=120) as resp:
            data = resp.read()
        digest = sha256(data)
        if digest != entry["digests"]["sha256"]:
            raise SystemExit(
                f"sha256 mismatch for {name}: got {digest}, "
                f"PyPI publishes {entry['digests']['sha256']} -- aborting")
        if len(data) != entry["size"]:
            raise SystemExit(f"size mismatch for {name} -- aborting")
        print(f"  sha256 verified: {digest}")
        files[name] = data
    if len(files) != 2:
        raise SystemExit(f"expected exactly sdist + wheel on PyPI, "
                         f"found {sorted(files)} -- aborting")
    return files


def bundle_readme(version, pypi_files):
    wheel = next(n for n in pypi_files if n.endswith(".whl"))
    sdist = next(n for n in pypi_files if n.endswith(".tar.gz"))
    return f"""# Copperhead {version} -- release bundle

Write Python. Run Rust. One decorator (`@cp.jit`) compiles your Python
function to native Rust on first call -- exact CPython semantics, or it
falls back loudly. Never silently wrong.

This zip is everything for the {version} release in one download.
Release page: {RELEASE_URL.format(version=version)}
PyPI: https://pypi.org/project/{PACKAGE}/{version}/

## Install

You need Python 3.9 or newer. Then either install the bundled wheel
(no network needed):

```bash
pip install dist/{wheel}
```

or the bundled source distribution:

```bash
pip install dist/{sdist}
```

or straight from PyPI, which serves the identical files:

```bash
pip install {PACKAGE}=={version}
```

`dist/` holds the exact sdist and wheel published on PyPI for
{version} -- byte for byte, verified against PyPI's published sha256
digests when this bundle was built. `MANIFEST.txt` lists the sha256 of
every file in the bundle; check the wheel yourself with
`sha256sum dist/{wheel}` (macOS: `shasum -a 256 ...`).

## You also need rustc (not bundled, on purpose)

Copperhead compiles generated Rust with `rustc` on first call, so a Rust
toolchain must be installed. Get it from **https://rustup.rs** -- one
command, any platform:

```bash
curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh
```

The toolchain is deliberately not inside this zip. A rustc + standard
library install is hundreds of megabytes and specific to one operating
system and architecture; bundling it would make this download orders of
magnitude larger, wrong for most machines, and stale within weeks.
rustup installs the right one for your machine and keeps it current.

Without `rustc`, everything still works -- decorated functions simply
run as plain Python. Check your setup with:

```bash
python -c "import copperhead as cp; print(cp.rust_available())"  # -> True
```

## What's in here

| Path | What it is |
|---|---|
| `README-BUNDLE.md` | this file |
| `MANIFEST.txt` | versions and sha256 hashes of every bundled file |
| `dist/` | exact PyPI sdist + wheel for {version} |
| `README.md` | project overview, supported subset, benchmarks |
| `SHOWCASE.md` | measured results and the animation gallery |
| `CHANGELOG.md` | release history |
| `LICENSE` | SDUC 1.1 license |
| `docs/OPTIMIZER.md` | forward optimizer: levels, transforms, measured results |
| `docs/JIT.md` | how the JIT works |
| `benchmarks/handwritten/` | Copperhead vs hand-written Rust: `bench.py`, `handwritten.rs`, `RESULTS.md`, `results.json` (17 cases, plain + forward L1/L4/L5; median plain 60%, forward L4 62% of hand-written speed) |
| `docs/assets/handwritten.png` | the hand-written benchmark chart |
| `benchmarks/showcase.py`, `benchmarks/extended_workloads.py`, `benchmarks/jit_bench.py` | the other benchmark suites |
| `benchmarks/regression.py` + `regression-baseline.json` | benchmark regression harness (`--check` gate); imports `optimizer_showcase.py` and `numba_benchmark.py`, both included |
| `benchmarks/make_bundle.py` | the script that built this zip |
| `examples/` | small runnable programs -- start with `01_collatz.py` |

Two honest notes:

- `README.md`, `SHOWCASE.md`, `CHANGELOG.md` and `docs/OPTIMIZER.md`
  are taken from the main branch, which may be ahead of the {version}
  wheel. The forward optimizer documented in `docs/OPTIMIZER.md`
  ships in the bundled wheel (it has since 1.2.0); try it with
  `examples/03_optimizer_preview.py`. The hand-written benchmark also
  runs against the {version} wheel.
- `SHOWCASE.md` references animation files under `docs/assets/` that
  are not in this zip (they would add tens of megabytes). Only the
  hand-written benchmark chart is included. View the rest online:
  https://github.com/unaveragetech/copperhead-rust-python/blob/main/SHOWCASE.md

## Try it

```bash
python examples/01_collatz.py
python examples/02_mandelbrot.py
python benchmarks/handwritten/bench.py   # needs rustc; a few minutes
```

## Rebuild this bundle

```bash
python benchmarks/make_bundle.py --version {version}
```

That re-downloads the PyPI files, re-verifies their hashes, and writes
a byte-identical zip from the same source tree.
"""


def build(version, output):
    pypi_files = fetch_pypi_files(version)
    root = f"copperhead-{version}-bundle"
    entries = {}  # arcname -> bytes

    for name, data in sorted(pypi_files.items()):
        entries[f"dist/{name}"] = data
    for rel in REPO_FILES:
        path = os.path.join(REPO, rel)
        if not os.path.isfile(path):
            raise SystemExit(f"missing repo file: {rel} -- aborting")
        with open(path, "rb") as fh:
            entries[rel] = fh.read()
    for rel, text in EXAMPLES.items():
        entries[rel] = text.encode("utf-8")
    entries["README-BUNDLE.md"] = bundle_readme(
        version, pypi_files).encode("utf-8")

    lines = [
        f"Copperhead {version} release bundle -- manifest",
        f"package: {PACKAGE} {version}",
        f"pypi: https://pypi.org/project/{PACKAGE}/{version}/",
        f"release: {RELEASE_URL.format(version=version)}",
        "python: >=3.9",
        "rustc: required for native compilation, not bundled -- "
        "install via https://rustup.rs",
        "",
        "sha256  size  path  (MANIFEST.txt itself is not listed: a file",
        "cannot contain its own hash. The zip's hash is published with",
        "the release asset.)",
        "",
    ]
    for rel in sorted(entries):
        data = entries[rel]
        lines.append(f"{sha256(data)}  {len(data):>9}  {rel}")
    entries["MANIFEST.txt"] = ("\n".join(lines) + "\n").encode("utf-8")

    with zipfile.ZipFile(output, "w", zipfile.ZIP_DEFLATED,
                         compresslevel=9) as zf:
        for rel in sorted(entries):
            info = zipfile.ZipInfo(f"{root}/{rel}",
                                   date_time=(2026, 12, 16, 0, 0, 0))
            info.compress_type = zipfile.ZIP_DEFLATED
            info.external_attr = 0o644 << 16
            zf.writestr(info, entries[rel])

    with open(output, "rb") as fh:
        blob = fh.read()
    print(f"\nwrote {output}")
    print(f"  {len(entries)} files, {len(blob)} bytes "
          f"({len(blob) / 1024:.0f} KiB)")
    print(f"  sha256 {sha256(blob)}")
    for rel in sorted(entries):
        print(f"  {len(entries[rel]):>9}  {root}/{rel}")
    return output


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--version", default="1.3.4",
                        help="released version to bundle (default 1.2.5)")
    parser.add_argument("--output", default=None,
                        help="zip path (default: "
                             "copperhead-<version>-bundle.zip in cwd)")
    args = parser.parse_args(argv)
    output = args.output or f"copperhead-{args.version}-bundle.zip"
    build(args.version, output)
    return 0


if __name__ == "__main__":
    sys.exit(main())
