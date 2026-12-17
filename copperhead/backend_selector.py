"""Backend selection policy for the multi-engine tournament.

Paths: 'rust' (plain generated Rust), 'forward' (forward-optimized
Rust), 'numba' (Numba LLVM), 'hybrid' (Numba typed-IR hints feeding
the forward optimizer -- currently the forward path enriched with
bridge facts; a distinct codegen is future work, stated plainly),
'python' (fallback).  Selection is measured (autotuner) among
*verified* candidates only; this module owns the policy of which
candidates are eligible given user options.
"""

BACKENDS = ("rust", "forward", "numba", "hybrid", "python")


def eligible_backends(engine="auto", optimize_level=0, numba_ok=False,
                      rust_ok=True):
    """Ordered candidate list, safe default first."""
    if engine in ("rust", "forward", "numba", "hybrid", "python"):
        return [engine]
    # auto: tournament among everything available + verified upstream
    out = []
    if rust_ok:
        out.append("forward" if optimize_level else "rust")
    if numba_ok:
        out.append("numba")
    if rust_ok and numba_ok and optimize_level:
        out.append("hybrid")
    return out or ["python"]
