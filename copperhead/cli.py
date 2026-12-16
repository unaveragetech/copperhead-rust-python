"""Minimal Copperhead CLI: version, environment check, cache management."""

import argparse
import os
import sys

from . import __version__
from .jit import cache_dir, clear_cache, rust_available


def _cache_stats():
    d = cache_dir()
    n = 0
    total = 0
    if os.path.isdir(d):
        for name in os.listdir(d):
            path = os.path.join(d, name)
            if os.path.isfile(path):
                n += 1
                total += os.path.getsize(path)
    return d, n, total


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="copperhead",
                                description="Copperhead: Write Python. Run Rust.")
    p.add_argument("--version", action="version",
                   version=f"copperhead-rust-python {__version__}")
    sub = p.add_subparsers(dest="cmd")
    sub.add_parser("doctor", help="check rustc availability and cache state")
    cache = sub.add_parser("cache", help="inspect or clear the compile cache")
    cache.add_argument("action", choices=["info", "clear"])
    args = p.parse_args(argv)

    if args.cmd == "doctor":
        ok = rust_available()
        print(f"copperhead-rust-python {__version__}")
        print(f"rustc: {'available' if ok else 'NOT FOUND (install from https://rustup.rs)'}")
        d, n, total = _cache_stats()
        print(f"cache: {d} ({n} files, {total / 1e6:.1f} MB)")
        return 0 if ok else 1
    if args.cmd == "cache":
        if args.action == "info":
            d, n, total = _cache_stats()
            print(f"{d}: {n} files, {total / 1e6:.1f} MB")
        else:
            clear_cache()
            print("cache cleared")
        return 0
    p.print_help()
    return 0


if __name__ == "__main__":
    sys.exit(main())
