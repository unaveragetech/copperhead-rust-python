"""Unified IR: one analysis view shared by every Copperhead engine.

Extracted from the Python AST (always available) and enriched with
Numba typed-IR facts when Numba is installed (see numba_bridge).
The semantic optimizer and backend selector consume hints from here;
Copperhead remains the correctness authority -- hints never override
proof guards or differential verification.
"""
import ast
from dataclasses import dataclass, field


# ---------------------------------------------------------------------------
# Unified numeric type system
# ---------------------------------------------------------------------------
# Three numeric semantic systems meet in Copperhead, and confusing them
# is silently wrong in both directions:
#
# * Python integers are arbitrary precision; Python floats are float64.
# * Native Rust integers are fixed width with checked arithmetic and a
#   CPython fallback on overflow -- never a wrap.
# * NumPy scalars are fixed width with dtype-specific wrap-around
#   arithmetic and NumPy promotion rules: ``int8(127) + int8(1)`` is
#   ``int8(-128)``, and a plain array read returns ``numpy.int64``,
#   not ``int``.  Numba promotes narrow NumPy integers to int64, so
#   the Numba engine may only run NumPy-typed arithmetic when the
#   dtype semantics are proven equivalent (see numba_backend's dtype
#   guard), and results are reconstructed to the exact NumPy scalar
#   type CPython would return.
#
# ``NumericType`` tracks origin, kind, bit width, signedness and the
# overflow policy through expressions; ``promote`` implements the
# subset of NumPy (NEP 50) promotion the engines rely on: Python
# scalars are weak (they adopt a NumPy operand's dtype), two NumPy
# operands promote by kind/width, and anything outside the modelled
# subset returns None (unprovable -- decline, never guess).

_ORIGINS = ("python", "rust", "numpy")
_OVERFLOW = ("arbitrary", "checked_fallback", "numpy_wrap", "ieee")
# Operand conversion policy, tracked separately from the result type:
# a weak Python integer adopts a NumPy operand's dtype under NEP 50,
# but only after a range check -- ``int8(-127) + 128`` raises
# OverflowError even though the mathematical result (1) fits int8,
# because 128 itself is not representable in int8.  Comparisons and
# explicit casts follow different rules (``int8(127) < 128`` is True;
# ``np.int8(128)`` raises on NumPy >= 2), so the policy is a property
# of the operand, not of the promoted result.
_CONVERSION = ("weak_range_checked", "strong_dtype", "checked_native")


@dataclass(frozen=True)
class NumericType:
    origin: str              # 'python' | 'rust' | 'numpy'
    kind: str                # 'integer' | 'float' | 'bool'
    bits: object = None      # int width, or None = arbitrary precision
    signed: object = None    # bool for integers, else None
    overflow: str = "arbitrary"
    conversion: str = "strong_dtype"

    def __post_init__(self):
        if self.origin not in _ORIGINS:
            raise ValueError(f"unknown numeric origin {self.origin!r}")
        if self.kind not in ("integer", "float", "bool"):
            raise ValueError(f"unknown numeric kind {self.kind!r}")
        if self.overflow not in _OVERFLOW:
            raise ValueError(f"unknown overflow policy {self.overflow!r}")
        if self.conversion not in _CONVERSION:
            raise ValueError(
                f"unknown conversion policy {self.conversion!r}")

    # -- constructors ---------------------------------------------------
    @classmethod
    def python_int(cls):
        return cls("python", "integer", None, True, "arbitrary",
                   "weak_range_checked")

    @classmethod
    def python_float(cls):
        return cls("python", "float", 64, None, "ieee",
                   "weak_range_checked")

    @classmethod
    def python_bool(cls):
        return cls("python", "bool", None, None, "arbitrary",
                   "weak_range_checked")

    @classmethod
    def rust_int(cls, bits=64, signed=True):
        return cls("rust", "integer", bits, signed, "checked_fallback",
                   "checked_native")

    @classmethod
    def rust_float(cls, bits=64):
        return cls("rust", "float", bits, None, "ieee",
                   "checked_native")

    @classmethod
    def numpy(cls, kind, bits, signed=None):
        if kind == "integer":
            return cls("numpy", kind, bits, bool(signed), "numpy_wrap",
                       "strong_dtype")
        if kind == "float":
            return cls("numpy", kind, bits, None, "ieee",
                       "strong_dtype")
        return cls("numpy", "bool", 8, None, "numpy_wrap",
                   "strong_dtype")

    @classmethod
    def from_numpy_dtype(cls, dtype):
        """NumericType for a NumPy dtype (object or name), else None.

        Duck-typed so unified_ir never imports NumPy: a dtype object
        exposes ``kind``/``itemsize``; a name like ``'int8'`` /
        ``'float32'`` / ``'bool'`` is parsed directly.
        """
        kind = getattr(dtype, "kind", None)
        itemsize = getattr(dtype, "itemsize", None)
        if kind is None and isinstance(dtype, str):
            name = dtype
            for prefix, k, signed in (("uint", "integer", False),
                                      ("int", "integer", True),
                                      ("float", "float", None)):
                if name.startswith(prefix) and \
                        name[len(prefix):].isdigit():
                    return cls.numpy(k, int(name[len(prefix):]), signed)
            if name in ("bool", "bool_"):
                return cls.numpy("bool", 8)
            return None
        if kind in ("i", "u"):
            return cls.numpy("integer", itemsize * 8, kind == "i")
        if kind == "f":
            return cls.numpy("float", itemsize * 8)
        if kind == "b":
            return cls.numpy("bool", 8)
        return None

    @classmethod
    def from_python_value(cls, value):
        t = type(value)
        if t is bool:
            return cls.python_bool()
        if t is int:
            return cls.python_int()
        if t is float:
            return cls.python_float()
        return None

    # -- properties -----------------------------------------------------
    @property
    def is_numpy(self):
        return self.origin == "numpy"

    @property
    def is_narrow_int(self):
        """Fixed-width integer narrower than the native 64-bit word."""
        return self.kind == "integer" and self.bits is not None \
            and self.bits < 64

    @property
    def dtype_name(self):
        """NumPy dtype name for numpy-origin types, else None."""
        if self.origin != "numpy":
            return None
        if self.kind == "bool":
            return "bool"
        if self.kind == "float":
            return f"float{self.bits}"
        return f"{'int' if self.signed else 'uint'}{self.bits}"

    def weak_range_check_against(self, result):
        """Range a weak operand must fit before arithmetic, or None.

        A weak Python integer combined with a NumPy integer is
        converted to the promoted dtype first, and NumPy raises
        OverflowError when the operand itself is out of that dtype's
        range -- regardless of whether the result would fit.  Weak
        floats (promote to float64 / adopt float dtype) and strong
        NumPy operands (already in dtype) need no such check.
        """
        if self.conversion != "weak_range_checked" \
                or self.kind != "integer" or result is None \
                or not result.is_numpy or result.kind != "integer":
            return None
        return result.int_range()

    def int_range(self):
        """(lo, hi) representable range for fixed-width ints, else None."""
        if self.kind != "integer" or self.bits is None:
            return None
        if self.signed:
            return (-(1 << (self.bits - 1)), (1 << (self.bits - 1)) - 1)
        return (0, (1 << self.bits) - 1)

    def __str__(self):
        if self.origin == "numpy":
            return f"numpy.{self.dtype_name}"
        if self.kind == "integer" and self.bits is None:
            return "python int (arbitrary precision)"
        return f"{self.origin} {self.kind}{self.bits or ''}"

    # -- promotion ------------------------------------------------------
    def promote(self, other):
        """Result type of a binary operation, or None if unmodelled.

        Models NEP 50 for the cases the engines meet: Python scalars
        are weak and adopt a NumPy operand's dtype (``int8 + 1`` is
        ``int8``, wrapping); int/float mixes promote to float64
        (float32 stays float32 against a weak Python scalar); two
        NumPy integers promote to the wider, signed if either is
        signed and wider than the unsigned operand.  Rust operands
        only promote with Rust/Python under checked arithmetic.
        """
        if other is None:
            return None
        a, b = self, other
        if a.kind == "bool" and b.kind == "bool":
            return a if a.is_numpy else b
        if a.kind == "bool" or b.kind == "bool":
            bo, other_t = (a, b) if a.kind == "bool" else (b, a)
            if other_t.is_numpy:
                return other_t
            if bo.is_numpy:
                # np.bool_ + python int -> int64 (bool is not weak).
                return NumericType.numpy(
                    "float", 64) if other_t.kind == "float" else \
                    NumericType.numpy("integer", 64, True)
            # Python bool behaves as a weak python int.
            return NumericType.python_float() \
                if other_t.kind == "float" else \
                NumericType.python_int() if other_t.origin == "python" \
                else other_t
        # Weak Python scalar against a NumPy operand: NumPy dtype wins,
        # except Python float against a NumPy integer -> float64, and
        # Python int against a NumPy float keeps the float dtype.
        if a.origin == "python" and b.is_numpy:
            return _weak_promote(a, b)
        if b.origin == "python" and a.is_numpy:
            return _weak_promote(b, a)
        if a.is_numpy and b.is_numpy:
            return _numpy_promote(a, b)
        if a.origin == "python" and b.origin == "python":
            if "float" in (a.kind, b.kind):
                return NumericType.python_float()
            return NumericType.python_int()
        if "numpy" in (a.origin, b.origin):
            return None     # rust x numpy: no shared lowering modelled
        # rust x rust / rust x python: checked native arithmetic.
        if "float" in (a.kind, b.kind):
            return NumericType.rust_float(64)
        bits = max(a.bits or 64, b.bits or 64)
        signed = bool(a.signed) and bool(b.signed)
        return NumericType.rust_int(bits, signed)


def _weak_promote(py, np_t):
    """Python weak scalar `py` combined with NumPy type `np_t` (NEP 50)."""
    if np_t.kind == "float":
        # float32 + python int/float stays float32; float64 stays.
        return np_t
    # NumPy integer: python float promotes to float64, python int is
    # weak and adopts the dtype (wrap semantics included).
    if py.kind == "float":
        return NumericType.numpy("float", 64)
    return np_t


def _numpy_promote(a, b):
    if a.kind == "float" or b.kind == "float":
        if a.kind == "float" and b.kind == "float":
            return NumericType.numpy("float", max(a.bits, b.bits))
        flt, integer = (a, b) if a.kind == "float" else (b, a)
        # float32 + int64 -> float64; float32 + narrow int -> float32
        # only when the integer fits exactly in float32's mantissa
        # promotion rules; model the common, provable cases only.
        if flt.bits >= 64 or integer.bits >= 32:
            return NumericType.numpy("float", 64)
        if integer.bits <= 16:
            return flt
        return None
    # Integer x integer.
    if a.signed == b.signed:
        return NumericType.numpy("integer", max(a.bits, b.bits), a.signed)
    signed, unsigned = (a, b) if a.signed else (b, a)
    if signed.bits > unsigned.bits:
        return signed
    if unsigned.bits >= 64:
        # int64 x uint64 -> float64 in NumPy promotion.
        return NumericType.numpy("float", 64)
    return NumericType.numpy("integer", unsigned.bits * 2, True)


@dataclass
class LoopInfo:
    kind: str            # 'for' | 'while'
    target: str = ""
    iterable: str = ""
    nested_depth: int = 0
    has_prange: bool = False


@dataclass
class FunctionIR:
    name: str
    params: list = field(default_factory=list)
    loops: list = field(default_factory=list)
    calls: list = field(default_factory=list)
    globals_used: list = field(default_factory=list)
    returns: int = 0
    branches: int = 0
    numba: dict = field(default_factory=dict)   # typed-IR facts, if any
    # Parameter name -> NumericType (element type for containers),
    # filled in when argument values/dtypes are known; the dtype
    # guard in numba_backend is the authority, this is the shared view.
    numeric_types: dict = field(default_factory=dict)

    @property
    def hints(self):
        """Optimizer/selector hints derived from the IR."""
        h = []
        if any(l.has_prange for l in self.loops):
            h.append("prange: parallel loop present, numba parallel=True")
        if len(self.loops) >= 2:
            h.append("nested loops: vectorisation / loop-idiom candidate")
        if self.loops and not self.calls:
            h.append("pure loop kernel: algorithm substitution candidate")
        if self.branches:
            h.append("branchy: branch-aware probe verification required")
        if self.globals_used:
            h.append("globals used: guard values, never replay impure calls")
        if self.numba.get("return_type"):
            h.append(f"numba typed return: {self.numba['return_type']}")
        for name, nt in sorted(self.numeric_types.items()):
            if nt is not None and nt.is_numpy and \
                    (nt.is_narrow_int or nt.kind == "float"
                     and nt.bits < 64):
                h.append(f"{name}: {nt} wrap/precision semantics; "
                         "dtype guard must prove equivalence")
        return h

    def summary(self):
        return {
            "name": self.name, "params": self.params,
            "loops": [vars(l) for l in self.loops],
            "calls": self.calls, "globals_used": self.globals_used,
            "returns": self.returns, "branches": self.branches,
            "numba": self.numba, "hints": self.hints,
            "numeric_types": {k: str(v) for k, v in
                              self.numeric_types.items() if v},
        }


def from_ast(tree, name=""):
    """Build FunctionIR from a FunctionDef AST node."""
    ir = FunctionIR(name=name or getattr(tree, "name", ""))
    if tree is None:
        return ir
    ir.params = [a.arg for a in tree.args.posonlyargs + tree.args.args]
    param_set = set(ir.params)
    assigned = set()

    def visit(node, depth):
        for child in ast.iter_child_nodes(node):
            if isinstance(child, (ast.For, ast.While)):
                info = LoopInfo(
                    kind="for" if isinstance(child, ast.For) else "while",
                    nested_depth=depth)
                if isinstance(child, ast.For):
                    info.target = ast.unparse(child.target) \
                        if hasattr(ast, "unparse") else ""
                    info.iterable = ast.unparse(child.iter) \
                        if hasattr(ast, "unparse") else ""
                    info.has_prange = "prange" in info.iterable
                ir.loops.append(info)
                visit(child, depth + 1)
                continue
            if isinstance(child, ast.Call):
                f = child.func
                ir.calls.append(
                    f.id if isinstance(f, ast.Name)
                    else f.attr if isinstance(f, ast.Attribute) else "?")
            elif isinstance(child, ast.Return):
                ir.returns += 1
            elif isinstance(child, ast.If):
                ir.branches += 1
            elif isinstance(child, ast.Name) and isinstance(child.ctx, ast.Store):
                assigned.add(child.id)
            elif isinstance(child, ast.Name) and isinstance(child.ctx, ast.Load):
                if child.id not in param_set and child.id not in assigned \
                        and child.id not in ir.globals_used:
                    ir.globals_used.append(child.id)
            visit(child, depth)

    visit(tree, 0)
    return ir
