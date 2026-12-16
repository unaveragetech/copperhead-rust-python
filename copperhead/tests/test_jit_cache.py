"""Compile cache: keying, pruning, concurrent compiles."""
import importlib
import os
import subprocess
import sys
import textwrap

import copperhead as cp
import pytest

J = importlib.import_module("copperhead.jit")
pytestmark = pytest.mark.skipif(not cp.rust_available(), reason="no rustc")


def test_prune_bounds_cache(tmp_path, monkeypatch):
    monkeypatch.setenv("COPPERHEAD_CACHE_MAX_MB", "0.001")  # ~1KB cap
    keep = tmp_path / "cp_keep.so"
    keep.write_bytes(b"x" * 500)
    for i in range(5):
        p = tmp_path / f"cp_old{i}.so"
        p.write_bytes(b"x" * 500)
        os.utime(p, (1000 + i, 1000 + i))
    J._prune_cache(str(tmp_path), keep=str(keep))
    remaining = sorted(os.listdir(tmp_path))
    assert "cp_keep.so" in remaining
    assert len(remaining) <= 3  # cap enforced, newest survive


def test_concurrent_compile_same_function(tmp_path):
    script = textwrap.dedent("""
        import copperhead as cp
        @cp.jit
        def f(n):
            s = 0
            for i in range(n):
                s += i * i
            return s
        print(f(100), f.native_calls)
    """)
    (tmp_path / "prog.py").write_text(script)
    env = dict(os.environ, COPPERHEAD_CACHE=str(tmp_path / "cache"),
               PYTHONPATH=os.path.dirname(os.path.dirname(
                   os.path.abspath(cp.__file__))))
    procs = [subprocess.Popen([sys.executable, str(tmp_path / "prog.py")],
                              stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                              text=True, env=env) for _ in range(4)]
    for p in procs:
        out, err = p.communicate(timeout=180)
        assert p.returncode == 0, err
        assert out.strip() == "328350 1"
    libs = [f for f in os.listdir(tmp_path / "cache") if f.endswith((".so", ".dll", ".dylib"))]
    assert len(libs) == 1  # one shared library, no duplicates/corruption
