"""Numba analysis bridge: typed IR facts without LLVM lowering.

Two layers, both optional and failure-tolerant:
1. Untyped func_ir + CFG blocks via Numba's bytecode interpreter
   (``FunctionIdentity``/``ByteCode``/``Interpreter``) -- no execution
   of the user function, no LLVM.
2. Typed signature (arg/return types) from a compiled njit
   dispatcher overload, when sample arguments are supplied.

Facts feed ``unified_ir.FunctionIR.numba`` hints.  They are advisory:
Copperhead's proof guards and differential verification decide
correctness, never Numba's say-so.
"""
from .numba_backend import _load_numba, _to_numba_arg


def analyze(func, sample_args=None):
    """Return a dict of Numba IR facts, or {'available': False, ...}."""
    numba = _load_numba()
    if numba is None:
        return {"available": False, "reason": "numba not installed"}
    facts = {"available": True, "version": getattr(numba, "__version__", "?")}
    # Layer 1: untyped IR / CFG, intercepted before any lowering.
    try:
        from numba.core.bytecode import ByteCode, FunctionIdentity
        from numba.core.interpreter import Interpreter
        ident = FunctionIdentity.from_function(func)
        ir = Interpreter(ident).interpret(ByteCode(ident))
        facts["blocks"] = len(ir.blocks)
        facts["arg_names"] = list(ir.arg_names)
        facts["instructions"] = sum(len(b.body) for b in ir.blocks.values())
    except Exception as e:
        facts["ir_error"] = f"{type(e).__name__}: {e}"
    # Layer 2: typed signature from a real njit compile on samples.
    if sample_args is not None:
        try:
            converted = []
            for a in sample_args:
                c, ok = _to_numba_arg(a)
                if not ok:
                    raise TypeError(f"unsupported sample type {type(a).__name__}")
                converted.append(c)
            dispatcher = numba.njit(cache=False)(func)
            dispatcher(*converted)
            sig = dispatcher.signatures[-1]
            overload = dispatcher.overloads[sig]
            osig = overload.signature
            facts["arg_types"] = [str(t) for t in osig.args]
            facts["return_type"] = str(osig.return_type)
            facts["signature"] = str(osig)
        except Exception as e:
            facts["typed_error"] = f"{type(e).__name__}: {e}"
    return facts
