"""
Copperhead: Write Python. Run Rust.

Add ``@cp.jit`` to a function and it is compiled to native Rust on first
call (specialised on argument types, built with rustc, cached on disk,
called through ctypes with the GIL released). Anything that cannot be
translated with exact CPython semantics falls back to plain Python with
one warning. See ``copperhead.jit``.
"""

from typing import Callable

__version__ = "1.3.10"

# Annotation aliases (usable in signatures, e.g. ``x: cp.i64``).
f32 = float
f64 = float
i8 = int
i16 = int
i32 = int
i64 = int
u8 = int
u16 = int
u32 = int
u64 = int
usize = int
isize = int

from .jit import (  # noqa: E402
    jit, JitFunction, CopperheadWarning, Unsupported, BuildError,
    rust_available, clear_cache, cache_dir,
)

__all__ = [
    "jit", "compile", "no_gil", "JitFunction", "CopperheadWarning",
    "Unsupported", "BuildError", "rust_available", "clear_cache",
    "cache_dir", "__version__",
    "f32", "f64", "i8", "i16", "i32", "i64", "u8", "u16", "u32", "u64",
    "usize", "isize",
]


def compile(func=None, *, target: str = "rust", strict: bool = False, warn: bool = True,
            eager: bool = False, optimize=None, allow_float_reassoc: bool = False,
            allow_approx_math: bool = False, sample_args=None,
            engine: str = "rust", parallel: bool = False, backend=None,
            autotune: bool = False, verify: bool = True, simd: bool = False,
            numba_options=None):
    """Compile a function to native Rust: @cp.compile, @cp.compile(),
    @cp.compile("rust") and @cp.compile(strict=True) all work. The first
    call compiles (cached on disk); unsupported code falls back to Python
    with a single warning. ``sample_args=(...)`` compiles eagerly at
    decoration time with branch-aware differential verification when
    optimize= is set. See :func:`copperhead.jit`."""
    if isinstance(func, str):
        target, func = func, None
    if target != "rust":
        raise ValueError(f"unsupported target {target!r} (only 'rust')")

    def decorator(f: Callable) -> Callable:
        if isinstance(f, JitFunction):
            return f
        jf = JitFunction(f, strict=strict, warn=warn, eager=eager,
                         optimize=optimize,
                         allow_float_reassoc=allow_float_reassoc,
                         allow_approx_math=allow_approx_math,
                         sample_args=sample_args, engine=engine,
                         parallel=parallel, backend=backend,
                         autotune=autotune, verify=verify, simd=simd,
                         numba_options=numba_options)
        jf._copperhead_target = target
        return jf

    return decorator(func) if callable(func) else decorator


def no_gil(func: Callable) -> Callable:
    """Compile ``func`` and mark it GIL-free. Compiled functions are called
    through ctypes, which releases the GIL for the whole native call."""
    if isinstance(func, JitFunction):
        func._no_gil = func._copperhead_no_gil = True
        return func
    return JitFunction(func, no_gil=True)
