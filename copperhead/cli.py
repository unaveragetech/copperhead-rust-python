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
    opt = sub.add_parser(
        "optimize",
        help="forward-optimize a Python file; optionally export "
             "standalone Rust")
    opt.add_argument("file", help="Python file with @cp.jit functions")
    opt.add_argument("--level", type=int, default=5, choices=range(0, 6),
                     help="optimization level 0-5 (default 5; strict "
                          "semantics unless permission flags are given)")
    opt.add_argument("--export-rust", action="store_true",
                     help="write a standalone Rust project to optimized/ "
                          "(or --out DIR)")
    opt.add_argument("--out", default="optimized",
                     help="export directory (default: optimized)")
    opt.add_argument("--allow-float-reassoc", action="store_true",
                     help="level 5 permission: float reassociation")
    opt.add_argument("--allow-approx-math", action="store_true",
                     help="level 5 permission: approximate math")
    opt.add_argument("--no-verify", action="store_true",
                     help="skip cargo test on the exported project")
    opt.add_argument("--no-benchmark", action="store_true",
                     help="skip benchmark timing")
    cache = sub.add_parser("cache", help="inspect or clear the compile cache")
    cache.add_argument("action", choices=["info", "clear"])
    args = p.parse_args(argv)

    if args.cmd == "optimize":
        import json

        from .optimizer import export_project
        if not args.export_rust:
            # Report-only mode still uses the export pipeline (into a
            # temp dir) so the numbers match what export would produce.
            import tempfile
            with tempfile.TemporaryDirectory() as tmp:
                report = export_project(
                    args.file, tmp, level=args.level,
                    allow_float_reassoc=args.allow_float_reassoc,
                    allow_approx_math=args.allow_approx_math,
                    verify=False, benchmark=not args.no_benchmark)
            print(json.dumps(report, indent=2))
            return 0
        report = export_project(
            args.file, args.out, level=args.level,
            allow_float_reassoc=args.allow_float_reassoc,
            allow_approx_math=args.allow_approx_math,
            verify=not args.no_verify,
            benchmark=not args.no_benchmark)
        for fn in report["functions"]:
            print(f"{fn['name']}: {fn['before']['lines']} -> "
                  f"{fn['after']['lines']} lines, transforms: "
                  + ", ".join(f"{t['name']}x{t['count']}"
                              for t in fn["transforms"]))
        for warning in report["warnings"]:
            print(f"warning: {warning}")
        print(f"exported standalone Rust project to {args.out}/")
        verified = report.get("verified") or {}
        for key, label in (("cargo_test_returncode", "cargo test"),
                           ("rustc_test_returncode",
                            "equivalence tests (rustc, no cargo)")):
            if key in verified:
                rc = verified[key]
                print(f"{label}: {'passed' if rc == 0 else 'FAILED'}")
                return 0 if rc == 0 else 1
        return 0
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
