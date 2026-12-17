"""Optional Numba engine for Copperhead, with a semantic compatibility layer.

Numba is a second native engine coordinated by Copperhead, not an
authority on semantics: CPython is.  Numba's fixed-width integers,
frozen globals, converted containers and unchecked indexing all
differ from CPython, so a Numba candidate is only used when
Copperhead can preserve the function's semantics:

* **Eligibility (conservative).**  The function AST is screened for
  purity (no unknown calls, attribute access, imports, generators,
  exception handling, closure variables, or container-identity
  returns we cannot map back).  Anything unprovable declines the
  Numba candidate; Rust (the default) or CPython runs instead.
* **Integer overflow guards.**  Interval analysis over the actual
  argument values bounds every intermediate integer result.  If any
  bound could exceed the safe int64 range, that call declines Numba
  and falls back -- e.g. ``square(2**32)`` never wraps to 0.
  While loops whose growth cannot be bounded statically (Collatz
  ``3n+1``) run a guard-transformed copy: loop-carried integers are
  checked at the top of every iteration against a threshold chosen
  so one iteration's arithmetic provably stays in int64; tripping
  the guard raises before any wrap and the call falls back
  transactionally.  Counter while loops are proved by trip count.
* **Strings and dicts.**  ``str`` arguments pass through (immutable;
  indexing/len/ord/comparison/concat subset).  Homogeneous
  ``dict`` arguments (exact int/float/str keys and values) convert
  to ``numba.typed.Dict`` copies with transactional copy-back that
  preserves caller identity and key order.
* **Transactional mutation.**  Numba always runs on copies.  The
  first call per specialisation is differentially verified against
  CPython (return value *and* mutated containers, on copies, plus
  branch-aware probes; comparison is strict about types, so ``2``
  never passes for ``2.0``).  Mutations are copied back to the
  caller's containers only after a verified successful run, exactly
  once, preserving dict insertion order; a decline or fallback
  never double-applies them.  Returning a parameter returns the
  caller's original object (identity kept).  Ndarray arguments that
  may share memory (overlapping views), self-overlapping strided
  arrays, and mutations of read-only arrays decline -- copies
  cannot reproduce aliased writes, and the fallback raises the
  genuine ``ValueError`` for read-only mutation.  A per-call kind
  guard proves container stores, variables and returns keep one
  exact type kind, since Numba would otherwise unify/truncate.
* **Globals invalidation.**  Scalar globals the function reads are
  part of the specialisation key; when one changes, a fresh Numba
  dispatcher is compiled and re-verified instead of serving the
  frozen value.
* **Bounds checking** is enabled in njit; out-of-range indexing
  raises and falls back to CPython for the genuine exception.
* **Complete specialisation keys**: argument kind, dtype, ndim,
  memory layout, shape class, and the globals snapshot.
* **NumPy dtype semantics.**  Numba promotes narrow NumPy integers
  to int64 (``int8(127) + int8(1)`` would give 128, not the wrapped
  ``int8(-128)``) and returns plain Python scalars where CPython
  returns NumPy scalars.  A dtype guard built on the unified
  ``NumericType`` system (origin/kind/bits/signedness/overflow
  policy, NEP 50 promotion) tracks NumPy-typed values through
  expressions: narrow-integer and float32 arithmetic runs only
  when interval analysis proves the result stays in dtype range
  (wrap-equivalent), int64/float64 arithmetic is exact, and every
  other NumPy-typed operation declines.  Results CPython would
  type as NumPy scalars are reconstructed to the exact dtype, and
  differential verification compares NumPy scalar types exactly.
  The Rust engine never sees ndarrays or NumPy scalars (its
  classifier declines them to CPython), so this class is Numba-only.

``fastmath`` stays off unless the caller explicitly granted float
reassociation / approximate math.  Numba remains optional: absence
degrades gracefully to Rust/CPython.
"""

import ast
import copy
import inspect
import textwrap

from .trust import (alias_analysis as _alias_analysis,
                    alias_sets as _alias_sets,
                    classify as _trust_classify, dtype_hasobject,
                    element_types_subset, homogeneous_exact,
                    identity_risk_for_args as _identity_risk,
                    is_exact, object_provenance as _return_provenance,
                    type_tag as _type_tag,
                    is_ndarray as _trust_is_ndarray,
                    is_numpy_scalar as _trust_is_numpy_scalar,
                    is_typed_dict as _trust_is_typed_dict,
                    is_typed_list as _trust_is_typed_list)
from .unified_ir import NumericType

_NUMBA = None
_NUMBA_TRIED = False

_SAFE_INT = 1 << 62          # intermediate ints must stay within +-this
_I64_MIN, _I64_MAX = -(1 << 63), (1 << 63) - 1

_ALLOWED_CALLS = {"len", "range", "min", "max", "abs", "int", "float",
                  "bool", "enumerate", "zip", "ord"}
# Pure container/string methods Numba supports with CPython semantics
# on the converted copies (dict.get/keys/values/items, str prefix
# tests).  Mutating methods stay declined.
_ALLOWED_METHODS = {"get", "keys", "values", "items",
                    "startswith", "endswith"}
_ALLOWED_ATTRS = {("math", None), ("numpy", None), ("np", None),
                  ("numba", "prange")}
_MUTATING_ATTRS = {"append", "extend", "insert", "remove", "pop",
                   "clear", "sort", "reverse", "update", "add",
                   "discard", "fill"}


def numba_available():
    """True if numba (and numpy) import successfully."""
    return _load_numba() is not None


def _load_numba():
    global _NUMBA, _NUMBA_TRIED
    if not _NUMBA_TRIED:
        _NUMBA_TRIED = True
        try:
            import numba
            import numpy  # noqa: F401  (numba requires it)
            _NUMBA = numba
        except Exception:
            _NUMBA = None
    return _NUMBA


# ---------------------------------------------------------------------------
# Argument conversion / result mapping
# ---------------------------------------------------------------------------

def _is_ndarray(a):
    """Exact numpy.ndarray by type identity (see copperhead.trust).

    Module/name matching and hasattr() inspection execute user code
    on fake classes; a spoofed ``numpy.ndarray`` is unsupported."""
    return _trust_is_ndarray(a)


def _is_numpy_scalar(a):
    """Exact NumPy scalar type (np.int8, np.float32, np.bool_, ...)."""
    return _trust_is_numpy_scalar(a)


def _numpy_scalar_type(a):
    """NumericType of a NumPy scalar argument, else None."""
    if _is_numpy_scalar(a) and not dtype_hasobject(a.dtype):
        return NumericType.from_numpy_dtype(a.dtype)
    return None


def _is_typed_dict(a):
    return _trust_is_typed_dict(a)


def _is_typed_list(a):
    return _trust_is_typed_list(a)


def _safe_len(a):
    """len() for trusted containers; None for zero-dim ndarrays
    (len() raises TypeError there -- rank must be checked first)."""
    if _is_ndarray(a):
        return a.shape[0] if a.ndim else None
    if is_exact(type(a), (list, tuple, dict, str)):
        return len(a)
    return None


def _scalar_kind(v):
    """Exact homogeneous scalar kind for dict/list conversion."""
    t = type(v)
    if t is int:
        return "int" if _I64_MIN <= v <= _I64_MAX else None
    if t is float:
        return "float" if v == v and abs(v) != float("inf") else None
    if t is str:
        return "str"
    return None


def _numba_type(kind):
    from numba import types
    return {"int": types.int64, "float": types.float64,
            "str": types.unicode_type}[kind]


def _homogeneous_kind(values):
    """Exact scalar kind if every value shares it, else None.

    Fast path for large containers: ``map(type, ...)`` runs at C
    speed, unlike a per-element Python predicate -- this runs on
    every call, so a 200k-element list must not cost milliseconds
    of guard overhead.
    """
    t = type(values[0])
    if not homogeneous_exact(values, t):
        return None
    if t is int:
        return "int" if _I64_MIN <= min(values) and \
            max(values) <= _I64_MAX else None
    if t is float:
        # Finiteness is checked vectorised at conversion time
        # (np.isfinite), not with a per-element Python scan here.
        return "float"
    if t is str:
        return "str"
    return None


def _dict_kinds(a):
    """(key_kind, value_kind) for a homogeneous dict, else None."""
    if not a:
        return None
    kk = _homogeneous_kind(list(a))
    vk = _homogeneous_kind(list(a.values()))
    if kk is None or vk is None:
        return None
    if "float" in (kk, vk):
        # Non-finite dict keys/values decline (typed-Dict semantics
        # for NaN keys are not CPython's); check vectorised.
        import numpy as np
        for kind, vals in ((kk, list(a)), (vk, list(a.values()))):
            if kind == "float" and \
                    not np.isfinite(np.array(vals)).all():
                return None
    return kk, vk


def _to_numba_arg(a, homog_id=None):
    """Copy-convert an argument for Numba.  Returns (converted, ok).

    Containers are always copies, so a Numba run can never mutate the
    caller's objects directly; copy-back happens transactionally.
    """
    t = type(a)
    if t is bool or t is float or t is str:
        return a, True
    if t is int:
        if not (_I64_MIN <= a <= _I64_MAX):
            return None, False
        return a, True
    if t is list:
        if not a:
            return None, False
        # Exact homogeneity at C speed, then bulk conversion via
        # array.array + np.frombuffer: np.array(list) and a
        # min/max range scan each cost milliseconds at 200k
        # elements and made Numba dot slower than CPython.
        # array('q', ...) itself range-checks int64.
        t0 = type(a[0])
        if t0 is str:
            if homog_id != id(str) and \
                    not homogeneous_exact(a, str):
                return None, False
            from numba import typed
            out = typed.List.empty_list(_numba_type("str"))
            for x in a:
                out.append(x)
            return out, True
        if t0 is int:
            code, kind = "q", "int"
        elif t0 is float:
            code, kind = "d", "float"
        else:
            return None, False
        if homog_id != id(t0) and not homogeneous_exact(a, t0):
            return None, False
        import array as _array
        import numpy as np
        try:
            buf = _array.array(code, a)
        except (TypeError, ValueError, OverflowError):
            return None, False
        arr = np.frombuffer(buf, dtype=np.int64 if kind == "int"
                            else np.float64)
        if kind == "float" and not np.isfinite(arr).all():
            return None, False
        return arr, True
    if t is dict:
        kinds = _dict_kinds(a)
        if kinds is None:
            return None, False
        from numba import typed
        out = typed.Dict.empty(_numba_type(kinds[0]),
                               _numba_type(kinds[1]))
        for k, v in a.items():
            out[k] = v
        return out, True
    if _is_ndarray(a):
        return a.copy(), True
    if _is_numpy_scalar(a):
        # Passed as its exact Python value; the dtype guard tracks
        # the NumPy origin and reconstructs the return type.
        if _numpy_scalar_type(a) is None:
            return None, False
        return a.item(), True
    return None, False


def _values_match(expected, got):
    """Strict differential comparison: types *and* values.

    Delegates to the canonical comparator in
    ``copperhead.autotuner`` so every engine verifies with the
    same semantics: exact types (``2`` != ``2.0`` != ``True``),
    NumPy dtype-exact scalars, signed zero *and* NaN sign strict
    (``-0.0`` != ``0.0``, ``-nan`` != ``nan``), dict key order,
    and nested identity graph.  The old local comparator treated
    ``-0.0 == 0.0`` and any NaN as matching, so a Numba candidate
    could flip a sign bit and still verify.  Ndarray layout
    metadata is not compared here: the converted copy
    legitimately differs in strides/writeability from the
    original (tournament state comparison stays metadata-strict).
    Typed Dict/List results are normalised to plain containers
    first, preserving insertion order.
    """
    from .autotuner import _state_match
    if _is_typed_dict(expected) or _is_typed_dict(got):
        try:
            expected, got = dict(expected), dict(got)
        except Exception:
            return False
    if _is_typed_list(expected) or _is_typed_list(got):
        try:
            expected, got = list(expected), list(got)
        except Exception:
            return False
    return _state_match(expected, got, ndarray_metadata=False)


def _plain_result(r):
    """Numba result -> plain Python (ndarray becomes list, as before)."""
    if _is_typed_dict(r):
        return {k: _plain_result(v) for k, v in r.items()}
    if _is_typed_list(r):
        return [_plain_result(x) for x in r]
    if _is_ndarray(r):
        return r.tolist()
    if _is_numpy_scalar(r):
        try:
            return r.item()
        except Exception:
            return r
    if type(r) is tuple:
        return tuple(_plain_result(x) for x in r)
    return r


def _apply_return_spec(result, spec):
    """Reconstruct exact NumPy scalar types in a Numba result.

    ``spec`` comes from the dtype guard: ``('numpy', dtype_name)`` for
    a scalar CPython would type as a NumPy scalar, nested
    ``('tuple'|'list', [specs])``, ``('list_elem', dtype_name)`` /
    ``('dict_value', dtype_name)`` for containers of NumPy scalars,
    or None for a plain Python result.
    """
    if spec is None:
        return _plain_result(result)
    kind = spec[0]
    if kind == "numpy":
        import numpy as np
        return np.dtype(spec[1]).type(_plain_result(result))
    if kind in ("tuple", "list"):
        items = list(result)
        out = [_apply_return_spec(v, s)
               for v, s in zip(items, spec[1])]
        return tuple(out) if kind == "tuple" else out
    if kind == "list_elem":
        import numpy as np
        scalar = np.dtype(spec[1]).type
        return [scalar(_plain_result(v)) for v in result]
    if kind == "dict_value":
        import numpy as np
        scalar = np.dtype(spec[1]).type
        return {k: scalar(_plain_result(v))
                for k, v in dict(result).items()}
    return _plain_result(result)


# ---------------------------------------------------------------------------
# AST eligibility / purity screen
# ---------------------------------------------------------------------------

class _Analysis:
    def __init__(self):
        self.reason = None            # eligibility decline reason
        self.globals_used = []        # scalar global names read
        self.returns_param = None     # param index returned directly
        self.mutates_params = set()   # param indices subscript-stored
        self.augassign_params = set()  # param indices `x op= ...`
        # Param index -> assigned value nodes (None = for-target /
        # delete, source unknown).  A rebound parameter binding is
        # not its argument root: ``a = b; a[0] = 7`` mutates the
        # caller's ``b``, and every root-keyed guard (copy-back,
        # kind/dtype, interval, float memory) would otherwise
        # reason about ``a``'s argument.  May-alias analysis now
        # covers copy-back, but the type guards still key on the
        # root, so a rebound *mutable* parameter declines per
        # call (scalar rebinding stays eligible).
        self.rebound_params = {}
        self.has_container_mutation = False


def _alias_map(tree, params):
    """Local name -> param index, transitive (``c = a; d = c``).

    Delegates to the shared analysis in copperhead.trust so
    copy-back, read-only, kind/dtype guards and abstract memory
    all resolve alias chains identically.  The old direct-only
    map (``b = param`` only) made a parameter mutated through a
    second hop look read-only: copy-back was skipped and the
    mutation was silently lost.
    """
    return _alias_analysis(tree, params)[0]


def _ever_alias_map(tree, params):
    """Local name -> param indices ever assigned from, transitive."""
    return _alias_analysis(tree, params)[1]


def _always_returns(stmts):
    """True if a statement block provably returns on every path.

    Conservative: a ``Return``, an if/else whose branches both
    return, or a ``while True`` whose body returns with no break
    targeting it.  Anything else (fallthrough to implicit
    ``None``, a for loop that may run zero times, match/try/with)
    is not proven.  Identity-return mapping needs this: checking
    only explicit ``Return`` nodes classified
    ``if flag: return a`` as always returning ``a``, so the
    fallthrough path handed back the argument instead of None.
    """
    for stmt in stmts:
        if isinstance(stmt, (ast.Break, ast.Continue)):
            return False
        if isinstance(stmt, ast.Return):
            return True
        if isinstance(stmt, ast.If) and stmt.orelse and \
                _always_returns(stmt.body) and \
                _always_returns(stmt.orelse):
            return True
        if isinstance(stmt, ast.While) and \
                isinstance(stmt.test, ast.Constant) and \
                stmt.test.value is True and \
                _always_returns(stmt.body) and \
                not _has_own_break(stmt.body):
            return True
    return False


def _has_own_break(stmts):
    """True if a break targets the loop owning ``stmts`` (breaks
    inside nested loops target those loops, not this one)."""
    stack = list(stmts)
    while stack:
        node = stack.pop()
        if isinstance(node, ast.Break):
            return True
        if isinstance(node, (ast.For, ast.AsyncFor, ast.While)):
            # Breaks in the nested loop body target that loop;
            # breaks in its else clause target this one.
            stack.extend(node.orelse)
            continue
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef,
                             ast.ClassDef, ast.Lambda)):
            continue
        stack.extend(ast.iter_child_nodes(node))
    return False


def _analyze(func, tree, params):
    an = _Analysis()
    if tree is None:
        an.reason = "numba engine declined: source unavailable for semantic screen"
        return an
    if getattr(func, "__closure__", None):
        an.reason = "numba engine declined: closure variables cannot be guarded"
        return an
    globs = getattr(func, "__globals__", {}) or {}
    # Annotations are not executed by Numba's typing of the body
    # values we screen; names inside them (dict[int, int]) are not
    # runtime globals to guard.
    annotation_ids = set()
    for node in ast.walk(tree):
        ann = getattr(node, "annotation", None)
        if ann is not None:
            annotation_ids.update(id(n) for n in ast.walk(ann))
    if tree.returns is not None:
        annotation_ids.update(id(n) for n in ast.walk(tree.returns))
    assigned = set(params)
    body_assigned = set()
    aliases = _alias_map(tree, params)
    ever_aliases = _ever_alias_map(tree, params)

    def param_index(name):
        if name in params:
            return params.index(name)
        return aliases.get(name)

    def mark_mutated(name):
        an.has_container_mutation = True
        idx = param_index(name)
        if idx is not None:
            an.mutates_params.add(idx)
        for idx in ever_aliases.get(name, ()):
            an.mutates_params.add(idx)

    # Parameter rebinding sites (augassign excluded: ``arr += x``
    # mutates the root in place, it does not rebind it).
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign):
            for t in node.targets:
                if isinstance(t, (ast.Tuple, ast.List)) and \
                        isinstance(node.value, (ast.Tuple, ast.List)) \
                        and len(t.elts) == len(node.value.elts) and \
                        len(node.targets) == 1:
                    for te, ve in zip(t.elts, node.value.elts):
                        if isinstance(te, ast.Name) and \
                                te.id in params:
                            an.rebound_params.setdefault(
                                params.index(te.id), []).append(ve)
                elif isinstance(t, ast.Name) and t.id in params:
                    an.rebound_params.setdefault(
                        params.index(t.id), []).append(node.value)
                elif isinstance(t, (ast.Tuple, ast.List)):
                    for te in ast.walk(t):
                        if isinstance(te, ast.Name) and \
                                te.id in params:
                            an.rebound_params.setdefault(
                                params.index(te.id), []).append(None)
        elif isinstance(node, ast.AnnAssign) and \
                node.value is not None and \
                isinstance(node.target, ast.Name) and \
                node.target.id in params:
            an.rebound_params.setdefault(
                params.index(node.target.id), []).append(node.value)
        elif isinstance(node, (ast.For, ast.comprehension)):
            for n in ast.walk(node.target):
                if isinstance(n, ast.Name) and n.id in params:
                    an.rebound_params.setdefault(
                        params.index(n.id), []).append(None)
        elif isinstance(node, ast.Delete):
            for t in node.targets:
                if isinstance(t, ast.Name) and t.id in params:
                    an.rebound_params.setdefault(
                        params.index(t.id), []).append(None)
    for node in ast.walk(tree):
        if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store):
            assigned.add(node.id)
            body_assigned.add(node.id)
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) \
                and node is not tree:
            an.reason = "numba engine declined: nested functions"
            return an
    for node in ast.walk(tree):
        if isinstance(node, (ast.Global, ast.Nonlocal, ast.Import,
                             ast.ImportFrom, ast.Yield, ast.YieldFrom,
                             ast.Await, ast.Try, ast.With, ast.Raise,
                             ast.ClassDef, ast.Lambda,
                             ast.Set, ast.Starred)):
            an.reason = (f"numba engine declined: {type(node).__name__} "
                         "semantics cannot be preserved")
            return an
        if isinstance(node, ast.Dict):
            # Local dict literal: Numba typed-Dict semantics match
            # CPython for exact scalar keys/values; ** unpacking and
            # non-scalar entries decline.
            for k, v in zip(node.keys, node.values):
                if k is None or not (
                        isinstance(k, ast.Constant)
                        and _scalar_kind(k.value) is not None):
                    an.reason = ("numba engine declined: dict literal "
                                 "keys must be exact scalars")
                    return an
                if isinstance(v, ast.Constant) and \
                        _scalar_kind(v.value) is None and \
                        type(v.value) is not bool:
                    an.reason = ("numba engine declined: dict literal "
                                 "values must be exact scalars")
                    return an
        if isinstance(node, ast.Delete):
            # del container[key] on a copy is transactional; deleting
            # names/attributes is not.
            if not all(isinstance(t, ast.Subscript)
                       for t in node.targets):
                an.reason = ("numba engine declined: Delete semantics "
                             "cannot be preserved")
                return an
            an.has_container_mutation = True
            for t in node.targets:
                base = t
                while isinstance(base, ast.Subscript):
                    base = base.value
                if isinstance(base, ast.Name) and \
                        (param_index(base.id) is not None
                         or base.id in ever_aliases):
                    if base is not t.value:
                        an.reason = ("numba engine declined: nested "
                                     "parameter mutation cannot be "
                                     "copied back")
                        return an
                    mark_mutated(base.id)
        if isinstance(node, ast.Attribute):
            base = node.value.id if isinstance(node.value, ast.Name) else None
            ok = any(base == mod and (attr is None or node.attr == attr)
                     for mod, attr in _ALLOWED_ATTRS)
            if node.attr in ("shape", "size", "ndim") or \
                    node.attr in _ALLOWED_METHODS:
                ok = True
            if not ok or node.attr in _MUTATING_ATTRS:
                an.reason = (f"numba engine declined: attribute access "
                             f".{node.attr} cannot be proven pure")
                return an
        if isinstance(node, ast.Call):
            f = node.func
            if isinstance(f, ast.Name):
                if f.id not in _ALLOWED_CALLS:
                    an.reason = (f"numba engine declined: call to {f.id}() "
                                 "cannot be proven pure")
                    return an
            elif isinstance(f, ast.Attribute):
                base = f.value.id if isinstance(f.value, ast.Name) else None
                if f.attr in ("copyto", "putmask", "place"):
                    an.reason = (f"numba engine declined: {f.attr}() "
                                 "mutates through a call")
                    return an
                if base not in ("math", "numpy", "np", "numba") and \
                        f.attr not in _ALLOWED_METHODS:
                    an.reason = "numba engine declined: method call cannot be proven pure"
                    return an
            else:
                an.reason = "numba engine declined: indirect call cannot be proven pure"
                return an
        if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load) \
                and id(node) not in annotation_ids:
            name = node.id
            if name in assigned or name in _ALLOWED_CALLS or \
                    name in ("True", "False", "None"):
                continue
            if name not in globs:
                an.reason = f"numba engine declined: unresolved name {name}"
                return an
            val = globs[name]
            import types as _types
            if type(val) is _types.ModuleType:
                continue
            if is_exact(type(val), (int, float, bool)):
                if name not in an.globals_used:
                    an.globals_used.append(name)
                continue
            an.reason = (f"numba engine declined: global {name} is not a "
                         "guardable scalar")
            return an
        if isinstance(node, (ast.Subscript,)) and \
                isinstance(node.ctx, ast.Store):
            an.has_container_mutation = True
            base = node
            while isinstance(base, ast.Subscript):
                base = base.value
            if not isinstance(base, ast.Name):
                an.reason = ("numba engine declined: mutation of a "
                             "non-local container")
                return an
            if param_index(base.id) is not None or \
                    base.id in ever_aliases:
                if base is not node.value:
                    an.reason = ("numba engine declined: nested parameter "
                                 "mutation cannot be copied back")
                    return an
                mark_mutated(base.id)
            # Local containers created inside the function may be
            # mutated freely: no caller state is involved.
        if isinstance(node, ast.AugAssign) and \
                isinstance(node.target, ast.Attribute):
            an.reason = "numba engine declined: attribute mutation"
            return an
        if isinstance(node, ast.AugAssign) and \
                isinstance(node.target, ast.Name):
            idx = param_index(node.target.id)
            if idx is not None or node.target.id in ever_aliases:
                # `arr += x` mutates an ndarray in place; `lst += x`
                # extends a list.  Recorded here, judged per call
                # once argument types are known.
                if idx is not None:
                    an.augassign_params.add(idx)
                for ever_idx in ever_aliases.get(node.target.id, ()):
                    an.augassign_params.add(ever_idx)
                mark_mutated(node.target.id)
        if isinstance(node, ast.Return) and node.value is not None:
            v = node.value
            if isinstance(v, ast.Name) and \
                    ((v.id in params and v.id not in body_assigned)
                     or v.id in aliases):
                # Identity return only when the parameter is never
                # rebound; `x = x * 3; return x` returns a value.
                # Returning an unambiguous alias (``c = a; d = c;
                # return d``) is identity return of the parameter.
                idx = param_index(v.id)
                if an.returns_param is not None and an.returns_param != idx:
                    an.reason = ("numba engine declined: returns different "
                                 "parameters on different paths")
                    return an
                an.returns_param = idx
            elif isinstance(v, (ast.Tuple, ast.List)):
                for elt in ast.walk(v):
                    if isinstance(elt, ast.Name) and \
                            (elt.id in params or elt.id in ever_aliases):
                        an.reason = ("numba engine declined: container "
                                     "identity inside a returned tuple/list")
                        return an
    # Identity mapping is only sound when *every* path returns the
    # same parameter; mixed returns decline, and so does a
    # fallthrough path (implicit None is a value return the
    # explicit-Return scan cannot see).
    if an.returns_param is not None:
        def return_identity_idx(v):
            # Same test that set returns_param, per return: a
            # rebound parameter name is a value, not identity,
            # even though param_index() still resolves it to its
            # own root (``if flag: a = 1; return a`` beside
            # ``c = a; return c``).
            if not isinstance(v, ast.Name):
                return None
            if v.id in aliases:
                return aliases[v.id]
            if v.id in params and v.id not in body_assigned:
                return params.index(v.id)
            return None

        for node in ast.walk(tree):
            if isinstance(node, ast.Return):
                if return_identity_idx(node.value) != an.returns_param:
                    an.reason = ("numba engine declined: mixed "
                                 "identity/value returns")
                    return an
        if not _always_returns(tree.body):
            an.reason = ("numba engine declined: mixed "
                         "identity/value returns (fallthrough "
                         "returns None)")
            return an
    # Aliasing: same container object passed for two params is checked
    # per call (identity), not here.
    return an


# ---------------------------------------------------------------------------
# Type-kind guard (element / variable / return type preservation)
# ---------------------------------------------------------------------------
# Numba unifies types: a variable assigned int on one path and float
# on another becomes float64 everywhere, a float stored into an
# int64-converted list truncates to int, and a conditional int/float
# return comes back float on both paths.  CPython keeps the exact
# type per execution.  Verification on one call cannot see a type
# change on a later call with the same specialisation, so this guard
# proves per call that every variable, container store and return
# keeps one exact kind (bool/int/float/str/None/container).  Anything
# unprovable declines the Numba candidate; Rust/CPython runs instead.

_KIND_UNKNOWN = "unknown"


def _arg_container(a):
    """Container descriptor for an argument, or None for scalars."""
    t = type(a)
    if t is list:
        return ("list", _homogeneous_kind(a) if a else None)
    if t is dict:
        kinds = _dict_kinds(a)
        return ("dict", kinds[0], kinds[1]) if kinds else ("dict", None, None)
    if t is tuple:
        return ("tuple", _homogeneous_kind(a) if a else None)
    if _is_ndarray(a):
        kind = {"i": "int", "u": "int", "f": "float", "b": "bool",
                "U": "str", "S": "str"}.get(a.dtype.kind, _KIND_UNKNOWN)
        return ("ndarray", kind, a.dtype.name)
    return None


def _kind_guard(tree, params, args, globals_snapshot):
    """Decline reason if type preservation cannot be proven, else None."""
    aliases = _alias_map(tree, params)
    scalar = {}       # name -> set of kinds
    containers = {}   # name -> container descriptor

    def add_kind(name, kind):
        if kind is not None:
            scalar.setdefault(name, set()).add(kind)

    for name, a in zip(params, args):
        if type(a) is str:
            add_kind(name, "str")
            containers[name] = ("str", "str")
            continue
        cont = _arg_container(a)
        if cont is not None:
            containers[name] = cont
            add_kind(name, "container")
        else:
            nt = _numpy_scalar_type(a)
            add_kind(name, _scalar_kind(a) or
                     ("bool" if type(a) is bool else
                      nt.kind.replace("integer", "int") if nt else
                      _KIND_UNKNOWN))
    for name, val in globals_snapshot.items():
        add_kind(name, "bool" if type(val) is bool else
                 "int" if type(val) is int else "float")

    def join(kinds):
        kinds = {k for k in kinds if k is not None}
        if not kinds:
            return _KIND_UNKNOWN
        if len(kinds) == 1:
            return kinds.pop()
        if kinds <= {"int", "bool"}:
            return "int"
        return _KIND_UNKNOWN

    def binop_kind(op, a, b):
        if isinstance(op, ast.Div):
            return "float" if a in ("int", "float", "bool") and \
                b in ("int", "float", "bool") else _KIND_UNKNOWN
        if isinstance(op, ast.Add) and a == "str" and b == "str":
            return "str"
        if isinstance(op, ast.Mod) and a == "str":
            return "str"
        if isinstance(op, ast.Mult) and {a, b} == {"str", "int"}:
            return "str"
        if a in ("int", "float", "bool") and b in ("int", "float", "bool"):
            if isinstance(op, (ast.BitOr, ast.BitAnd, ast.BitXor,
                               ast.LShift, ast.RShift)):
                return "int"
            return "float" if "float" in (a, b) else "int"
        return _KIND_UNKNOWN

    def expr_kind(node):
        if isinstance(node, ast.Constant):
            v = node.value
            if type(v) is bool:
                return "bool"
            if type(v) is int:
                return "int"
            if type(v) is float:
                return "float"
            if type(v) is str:
                return "str"
            if v is None:
                return "none"
            return _KIND_UNKNOWN
        if isinstance(node, ast.Name):
            kinds = scalar.get(node.id)
            if not kinds or len(kinds) != 1:
                return _KIND_UNKNOWN
            return next(iter(kinds))
        if isinstance(node, ast.BinOp):
            return binop_kind(node.op, expr_kind(node.left),
                              expr_kind(node.right))
        if isinstance(node, ast.UnaryOp):
            if isinstance(node.op, ast.Not):
                return "bool"
            k = expr_kind(node.operand)
            if isinstance(node.op, ast.Invert):
                return "int"
            return "int" if k == "bool" else k
        if isinstance(node, ast.BoolOp):
            return join([expr_kind(v) for v in node.values])
        if isinstance(node, ast.Compare):
            return "bool"
        if isinstance(node, ast.IfExp):
            return join([expr_kind(node.body), expr_kind(node.orelse)])
        if isinstance(node, ast.Subscript):
            base = node.value
            if isinstance(base, ast.Name):
                cont = containers.get(base.id)
                if cont is not None:
                    if cont[0] in ("list", "tuple", "ndarray", "str"):
                        return cont[1] or _KIND_UNKNOWN
                    if cont[0] == "dict":
                        return cont[2] or _KIND_UNKNOWN
            if isinstance(base, (ast.List, ast.Tuple)) and base.elts:
                return join([expr_kind(e) for e in base.elts])
            if isinstance(base, ast.Dict) and base.values:
                return join([expr_kind(v) for v in base.values])
            return _KIND_UNKNOWN
        if isinstance(node, ast.Call):
            f = node.func
            name = f.id if isinstance(f, ast.Name) else \
                getattr(f, "attr", None)
            base = f.value.id if isinstance(f, ast.Attribute) and \
                isinstance(f.value, ast.Name) else None
            if name in ("len", "ord"):
                return "int"
            if name == "int":
                return "int"
            if name == "float":
                return "float"
            if name == "bool":
                return "bool"
            if name == "abs" and node.args:
                k = expr_kind(node.args[0])
                return "int" if k == "bool" else k
            if name in ("min", "max") and node.args:
                return join([expr_kind(a) for a in node.args])
            if name == "get" and base in containers and \
                    containers[base][0] == "dict":
                kinds = [containers[base][2] or _KIND_UNKNOWN]
                if len(node.args) >= 2:
                    kinds.append(expr_kind(node.args[1]))
                else:
                    kinds.append("none")
                return join(kinds)
            if name in ("startswith", "endswith"):
                return "bool"
            if base == "math":
                return "int" if name in ("floor", "ceil", "trunc",
                                         "gcd") else "float"
            return _KIND_UNKNOWN
        if isinstance(node, (ast.List, ast.Tuple, ast.Dict, ast.Set)):
            return "container"
        if isinstance(node, ast.JoinedStr):
            return "str"
        return _KIND_UNKNOWN

    def container_of(node):
        """Descriptor for an expression creating/holding a container."""
        if isinstance(node, ast.Name):
            return containers.get(node.id)
        if isinstance(node, (ast.List, ast.Tuple)):
            kinds = {expr_kind(e) for e in node.elts}
            elem = kinds.pop() if len(kinds) == 1 else None
            return ("list" if isinstance(node, ast.List) else "tuple",
                    elem)
        if isinstance(node, ast.Dict):
            kk = {expr_kind(k) for k in node.keys if k is not None}
            vk = {expr_kind(v) for v in node.values}
            return ("dict",
                    kk.pop() if len(kk) == 1 else None,
                    vk.pop() if len(vk) == 1 else None)
        if isinstance(node, ast.Call):
            f = node.func
            base = f.value.id if isinstance(f, ast.Attribute) and \
                isinstance(f.value, ast.Name) else None
            if base in ("np", "numpy"):
                return ("ndarray", "cast")
        return None

    def note_assignment(target, value_node, aug_op=None):
        if isinstance(target, ast.Name):
            if aug_op is not None:
                cur = scalar.get(target.id, set())
                cur_kind = next(iter(cur)) if len(cur) == 1 \
                    else _KIND_UNKNOWN
                result = binop_kind(aug_op, cur_kind,
                                    expr_kind(value_node))
                # Container augassign keeps the container kind.
                if target.id not in containers:
                    add_kind(target.id, result)
                return
            cont = container_of(value_node)
            if cont is not None:
                if target.id in containers and \
                        containers[target.id] != cont:
                    containers[target.id] = ("unknown", None)
                else:
                    containers[target.id] = cont
                add_kind(target.id, "container")
            else:
                add_kind(target.id, expr_kind(value_node))
        elif isinstance(target, (ast.Tuple, ast.List)):
            if isinstance(value_node, (ast.Tuple, ast.List)) and \
                    len(target.elts) == len(value_node.elts):
                for t, v in zip(target.elts, value_node.elts):
                    note_assignment(t, v)
            else:
                for t in target.elts:
                    if isinstance(t, ast.Name):
                        add_kind(t.id, _KIND_UNKNOWN)

    # Flow-insensitive kind collection, iterated to a fixed point so
    # locals defined from other locals resolve.
    for _ in range(6):
        before = {k: set(v) for k, v in scalar.items()}
        for node in ast.walk(tree):
            if isinstance(node, ast.Assign):
                for t in node.targets:
                    note_assignment(t, node.value)
            elif isinstance(node, ast.AnnAssign) and node.value is not None:
                # Annotated empty dict: dict[int, int] = {}
                ann = node.annotation
                if isinstance(node.value, ast.Dict) and \
                        not node.value.keys and \
                        isinstance(ann, ast.Subscript) and \
                        isinstance(ann.slice, ast.Tuple) and \
                        len(ann.slice.elts) == 2 and \
                        isinstance(node.target, ast.Name):
                    names = [e.id if isinstance(e, ast.Name) else None
                             for e in ann.slice.elts]
                    if all(n in ("int", "float", "str") for n in names):
                        containers[node.target.id] = \
                            ("dict", names[0], names[1])
                        add_kind(node.target.id, "container")
                        continue
                note_assignment(node.target, node.value)
            elif isinstance(node, ast.AugAssign) and \
                    isinstance(node.target, ast.Name):
                note_assignment(node.target, node.value, aug_op=node.op)
            elif isinstance(node, ast.For):
                iter_kind = _KIND_UNKNOWN
                it = node.iter
                if isinstance(it, ast.Call) and \
                        isinstance(it.func, ast.Name) and \
                        it.func.id in ("range", "prange"):
                    iter_kind = "int"
                elif isinstance(it, ast.Name) and it.id in containers:
                    cont = containers[it.id]
                    iter_kind = cont[1] if cont[0] == "dict" else \
                        cont[1] if len(cont) > 1 else _KIND_UNKNOWN
                elif isinstance(it, ast.Call) and \
                        isinstance(it.func, ast.Attribute) and \
                        isinstance(it.func.value, ast.Name) and \
                        it.func.value.id in containers:
                    cont = containers[it.func.value.id]
                    if cont[0] == "dict":
                        iter_kind = {"keys": cont[1], "values": cont[2],
                                     "items": "container"}.get(
                                         it.func.attr, _KIND_UNKNOWN)
                if isinstance(node.target, ast.Name):
                    if iter_kind == "container":
                        add_kind(node.target.id, "container")
                    else:
                        add_kind(node.target.id, iter_kind or _KIND_UNKNOWN)
                elif isinstance(node.target, (ast.Tuple, ast.List)):
                    elts = node.target.elts
                    if isinstance(it, ast.Call) and \
                            isinstance(it.func, ast.Name) and \
                            it.func.id == "enumerate" and len(elts) == 2:
                        if isinstance(elts[0], ast.Name):
                            add_kind(elts[0].id, "int")
                        inner = it.args[0] if it.args else None
                        kind = _KIND_UNKNOWN
                        if isinstance(inner, ast.Name) and \
                                inner.id in containers:
                            cont = containers[inner.id]
                            kind = cont[1] if cont[0] != "dict" else cont[1]
                        if isinstance(elts[1], ast.Name):
                            add_kind(elts[1].id, kind or _KIND_UNKNOWN)
                    elif isinstance(it, ast.Call) and \
                            isinstance(it.func, ast.Attribute) and \
                            it.func.attr == "items" and \
                            isinstance(it.func.value, ast.Name) and \
                            it.func.value.id in containers and \
                            containers[it.func.value.id][0] == "dict" and \
                            len(elts) == 2:
                        cont = containers[it.func.value.id]
                        if isinstance(elts[0], ast.Name):
                            add_kind(elts[0].id, cont[1] or _KIND_UNKNOWN)
                        if isinstance(elts[1], ast.Name):
                            add_kind(elts[1].id, cont[2] or _KIND_UNKNOWN)
                    else:
                        for elt in elts:
                            if isinstance(elt, ast.Name):
                                add_kind(elt.id, _KIND_UNKNOWN)
        if {k: set(v) for k, v in scalar.items()} == before:
            break

    # A variable holding two exact kinds across paths is unified by
    # Numba to one of them; CPython keeps both.  Decline.
    for name, kinds in scalar.items():
        exact = kinds - {_KIND_UNKNOWN}
        if len(exact) > 1:
            return (f"numba engine declined: variable {name} changes "
                    f"type ({'/'.join(sorted(exact))}); Numba would "
                    "unify it")

    # Returns must keep one exact kind on every path.
    return_kinds = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Return) and node.value is not None:
            if isinstance(node.value, ast.Name) and \
                    node.value.id in containers and \
                    containers[node.value.id][0] != "str":
                return_kinds.add("container")
            else:
                return_kinds.add(expr_kind(node.value))
    exact_returns = return_kinds - {_KIND_UNKNOWN}
    if len(exact_returns) > 1 or \
            (_KIND_UNKNOWN in return_kinds and exact_returns):
        return ("numba engine declined: return type changes across "
                "paths; Numba would unify it")

    # Container stores must preserve element/key/value kinds exactly.
    def store_reason(base_name, key_node, value_node, aug_op):
        cont = containers.get(base_name)
        if cont is None:
            return (f"numba engine declined: store into {base_name} "
                    "whose element type cannot be proven")
        if cont[0] == "ndarray":
            return None  # NumPy casting is identical in both engines
        if cont[0] in ("tuple", "str"):
            return (f"numba engine declined: store into immutable "
                    f"{cont[0]} {base_name}")
        if cont[0] == "list":
            if expr_kind(key_node) not in ("int", "bool"):
                return ("numba engine declined: list index type "
                        "cannot be proven int")
            elem = cont[1]
            value_kind = expr_kind(value_node)
            if aug_op is not None:
                value_kind = binop_kind(aug_op, elem, value_kind)
            if elem is None or value_kind != elem:
                return ("numba engine declined: list element type "
                        f"change ({elem} <- {value_kind}) cannot be "
                        "preserved by Numba")
            return None
        if cont[0] == "dict":
            if expr_kind(key_node) != cont[1]:
                return ("numba engine declined: dict key type "
                        f"change ({cont[1]} <- {expr_kind(key_node)}) "
                        "cannot be preserved by Numba")
            value_kind = expr_kind(value_node)
            if aug_op is not None:
                value_kind = binop_kind(aug_op, cont[2], value_kind)
            if cont[2] is None or value_kind != cont[2]:
                return ("numba engine declined: dict value type "
                        f"change ({cont[2]} <- {value_kind}) cannot "
                        "be preserved by Numba")
            return None
        return (f"numba engine declined: store into {base_name} "
                "whose element type cannot be proven")

    for node in ast.walk(tree):
        if isinstance(node, ast.Assign):
            for t in node.targets:
                if isinstance(t, ast.Subscript) and \
                        isinstance(t.value, ast.Name):
                    reason = store_reason(t.value.id, t.slice,
                                          node.value, None)
                    if reason:
                        return reason
        elif isinstance(node, ast.AnnAssign) and node.value is not None:
            if isinstance(node.target, ast.Subscript) and \
                    isinstance(node.target.value, ast.Name):
                reason = store_reason(node.target.value.id,
                                      node.target.slice, node.value, None)
                if reason:
                    return reason
        elif isinstance(node, ast.AugAssign):
            if isinstance(node.target, ast.Subscript) and \
                    isinstance(node.target.value, ast.Name):
                reason = store_reason(node.target.value.id,
                                      node.target.slice, node.value,
                                      node.op)
                if reason:
                    return reason
            elif isinstance(node.target, ast.Name):
                idx = aliases.get(node.target.id,
                                  params.index(node.target.id)
                                  if node.target.id in params else None)
                if idx is not None and is_exact(type(args[idx]), (list, dict)):
                    return ("numba engine declined: in-place "
                            f"{_type_tag(type(args[idx]))} augassign "
                            "cannot be copied back transactionally")
        elif isinstance(node, ast.Delete):
            for t in node.targets:
                if isinstance(t, ast.Subscript) and \
                        isinstance(t.value, ast.Name):
                    cont = containers.get(t.value.id)
                    if cont is None or cont[0] in ("tuple", "str"):
                        return ("numba engine declined: delete from "
                                "immutable/unproven container")
                    if cont[0] == "dict" and \
                            expr_kind(t.slice) != cont[1]:
                        return ("numba engine declined: dict delete "
                                "key type cannot be proven")
                    if cont[0] == "list" and \
                            expr_kind(t.slice) not in ("int", "bool"):
                        return ("numba engine declined: list delete "
                                "index type cannot be proven int")
    return None


# ---------------------------------------------------------------------------
# NumPy dtype guard (unified NumericType tracking)
# ---------------------------------------------------------------------------
# Numba promotes narrow NumPy integers to int64 and computes float32
# in float64, so dtype-specific wrap/precision semantics diverge from
# CPython: int8(127)+int8(1) is int8(-128) in CPython, 128 in Numba;
# uint8(0)-1 is uint8(255), not -1; float32 arithmetic rounds at
# 24-bit mantissa, not 53.  This guard tracks a NumericType (origin /
# kind / bits / signedness / overflow policy) for every value through
# the function, using NEP 50 promotion, and:
#
# * allows int64/float64 NumPy arithmetic (exact in both engines,
#   with the interval guard bounding integer overflow);
# * allows narrow-integer +,-,* (and unary minus/abs) only when
#   interval analysis proves every intermediate stays inside the
#   dtype range, making Numba's promotion wrap-equivalent -- a later
#   call whose values could wrap declines that call;
# * declines float32/float16 arithmetic, mixed narrow promotions,
#   bitwise/shift/floor-div/mod/power on narrow or unsigned types,
#   unsigned-vs-signed comparisons, out-of-range stores into narrow
#   arrays (CPython raises OverflowError, Numba wraps), NumPy-typed
#   values stored into Python containers, and any return whose
#   exact type (NumPy scalar vs Python scalar) is path-dependent;
# * otherwise reconstructs the exact NumPy scalar return type.
#
# Anything unprovable declines the Numba candidate; Rust/CPython
# runs instead with exact semantics.  (The Rust engine declines
# ndarrays/NumPy scalars in its classifier, so it has no equivalent
# divergence.)

_NP_CASTS = {f"{p}{b}" for p in ("int", "uint", "float")
             for b in (8, 16, 32, 64)} | {"bool_", "bool"}


def _dtype_guard(tree, params, args, globals_snapshot, node_intervals,
                 has_np_ref=None):
    """(decline reason, return spec) for NumPy dtype semantics."""
    # Fast path: no NumPy argument and no np.* reference means no
    # dtype semantics to preserve (NumPy scalars hiding inside a
    # Python container decline at conversion, which requires exact
    # homogeneous Python kinds).  Skipping the container scans here
    # keeps pure-Python kernels (dot over lists) from paying guard
    # overhead proportional to input size on every call.
    if has_np_ref is None:
        has_np_ref = any(
            isinstance(n, ast.Attribute)
            and isinstance(n.value, ast.Name)
            and n.value.id in ("np", "numpy")
            for n in ast.walk(tree))
    if not has_np_ref and not any(
            _is_ndarray(a) or _numpy_scalar_type(a) is not None
            for a in args):
        return None, None
    aliases = _alias_map(tree, params)
    env = {}          # name -> NumericType or None (unknown/non-numeric)
    containers = {}   # name -> (container kind, elem NumericType, ndim)
    conflicts = set() # names with path-dependent numeric type
    reasons = []
    checking = [False]

    def reason(msg):
        if checking[0] and not reasons:
            reasons.append(msg)

    def interval_of(node):
        iv = node_intervals.get(id(node))
        return iv if isinstance(iv, tuple) else None

    def in_range(node, nt):
        iv = interval_of(node)
        rng = nt.int_range()
        return iv is not None and rng is not None and \
            rng[0] <= iv[0] and iv[1] <= rng[1]

    # -- sources ---------------------------------------------------------
    has_numpy = False
    for name, a in zip(params, args):
        nt = _numpy_scalar_type(a)
        if nt is not None:
            env[name] = nt
            has_numpy = True
        elif _is_ndarray(a):
            elem = NumericType.from_numpy_dtype(a.dtype)
            if elem is None:
                return (f"numba engine declined: ndarray dtype "
                        f"{a.dtype.name} semantics cannot be "
                        "preserved"), None
            containers[name] = ("ndarray", elem, a.ndim)
            env[name] = None
            has_numpy = True
        elif is_exact(type(a), (list, tuple)):
            kind = _homogeneous_kind(a) if a else None
            elem = {"int": NumericType.python_int(),
                    "float": NumericType.python_float()}.get(kind)
            containers[name] = (_type_tag(type(a)), elem, 1)
            env[name] = None
        elif type(a) is dict:
            kinds = _dict_kinds(a)
            elem = {"int": NumericType.python_int(),
                    "float": NumericType.python_float()}.get(
                        kinds[1]) if kinds else None
            containers[name] = ("dict", elem, 1)
            env[name] = None
        elif type(a) is str:
            containers[name] = ("str", None, 1)
            env[name] = None
        else:
            env[name] = NumericType.from_python_value(a)
    for name, val in globals_snapshot.items():
        env[name] = NumericType.from_python_value(val)

    # Loop-carried names per node: narrow arithmetic on a loop-carried
    # value cannot be range-proven from one abstract iteration (the
    # interval analysis widens augassigns by trip count, but a plain
    # ``s = s + x`` assignment is only rechecked once), so it declines
    # unless it is the augassign form with a repeat-widened interval.
    loop_carried = {}

    def mark_loops(node, carried):
        if isinstance(node, (ast.For, ast.While)):
            assigned = {n.id for n in ast.walk(node)
                        if isinstance(n, ast.Name)
                        and isinstance(n.ctx, ast.Store)}
            carried = carried | assigned
        loop_carried[id(node)] = carried
        for child in ast.iter_child_nodes(node):
            mark_loops(child, carried)

    mark_loops(tree, frozenset())

    def root_container(node):
        """(container descriptor, subscript depth, has slice)."""
        depth = 0
        sliced = False
        while isinstance(node, ast.Subscript):
            if isinstance(node.slice, ast.Slice):
                sliced = True
            elif isinstance(node.slice, ast.Tuple):
                depth += len(node.slice.elts)
            else:
                depth += 1
            node = node.value
        if isinstance(node, ast.Name):
            name = node.id
            if name in aliases:
                name = params[aliases[name]]
            if name in containers:
                return containers[name], depth, sliced
        return None, depth, sliced

    def join_types(types):
        types = [t for t in types if t is not None]
        if not types:
            return None
        if all(t == types[0] for t in types):
            return types[0]
        return None

    def weak_operand_reason(lt, rt, result, left_node, right_node):
        """NEP 50 weak-operand range check, or a decline reason.

        A weak Python integer is converted to the promoted dtype
        before arithmetic; NumPy raises OverflowError when the
        operand itself is out of range, even if the result would
        fit (int8(-127) + 128).  Proving the *result* in range is
        therefore not enough -- each weak operand's interval must
        fit the promoted dtype.  Division is exempt (it promotes
        to float64: int8(-127) / 128 is fine) and comparisons are
        handled separately (int8(127) < 128 is True, no check).
        """
        for t, operand in ((lt, left_node), (rt, right_node)):
            if t is None:
                continue
            rng = t.weak_range_check_against(result)
            if rng is None:
                continue
            iv = interval_of(operand) if operand is not None else None
            if iv is None or not (rng[0] <= iv[0] and iv[1] <= rng[1]):
                return ("numba engine declined: weak Python integer "
                        f"operand may be out of bounds for {result} "
                        "(CPython raises OverflowError before "
                        "arithmetic; Numba promotion would not)")
        return None

    def check_arith(node, op, lt, rt, result, left_node=None,
                    right_node=None):
        """Decline reason for a binary/augassign operation, or None."""
        if result is None:
            return ("numba engine declined: NumPy dtype promotion "
                    f"of {lt} and {rt} cannot be established")
        if result.kind == "bool":
            return ("numba engine declined: bool dtype arithmetic "
                    "semantics cannot be preserved")
        if not isinstance(op, ast.Div):
            r = weak_operand_reason(lt, rt, result, left_node,
                                    right_node)
            if r:
                return r
        if isinstance(op, ast.Div):
            if result.kind == "float" and result.bits < 64:
                return ("numba engine declined: float32 division "
                        "precision cannot be preserved")
            return None
        if isinstance(op, (ast.Add, ast.Sub, ast.Mult)):
            if result.kind == "float":
                if result.bits < 64:
                    return (f"numba engine declined: {result} "
                            "arithmetic precision cannot be preserved "
                            "by Numba float64 promotion")
                return None
            if result.is_narrow_int or \
                    (result.kind == "integer" and not result.signed
                     and result.bits < 64):
                carried = loop_carried.get(id(node), frozenset())
                names = {n.id for n in ast.walk(node)
                         if isinstance(n, ast.Name)
                         and isinstance(n.ctx, ast.Load)}
                if not isinstance(node, ast.AugAssign) and \
                        names & carried:
                    return (f"numba engine declined: {result} "
                            "arithmetic on a loop-carried value "
                            "cannot be proven in range")
                if not in_range(node, result):
                    return (f"numba engine declined: {result} "
                            "arithmetic may wrap; Numba promotion "
                            "would not reproduce dtype overflow")
            return None
        # FloorDiv / Mod / Pow / bitwise / shifts / MatMult.
        if result.is_numpy and not (
                result.kind == "integer" and result.bits == 64
                and result.signed):
            return (f"numba engine declined: {result} "
                    f"{type(op).__name__} semantics cannot be "
                    "preserved by Numba promotion")
        return None

    def expr_type(node):
        if isinstance(node, ast.Constant):
            return NumericType.from_python_value(node.value)
        if isinstance(node, ast.Name):
            if node.id in conflicts:
                return None
            if node.id in containers:
                return None
            return env.get(node.id)
        if isinstance(node, ast.Subscript):
            cont, depth, sliced = root_container(node)
            if cont is not None:
                if sliced or depth < cont[2]:
                    return None      # subarray / row, not a scalar
                return cont[1]
            if isinstance(node.value, (ast.List, ast.Tuple)):
                return join_types([expr_type(e)
                                   for e in node.value.elts])
            if isinstance(node.value, ast.Dict):
                return join_types([expr_type(v)
                                   for v in node.value.values])
            return None
        if isinstance(node, ast.BinOp):
            # Whole-array arithmetic is not modelled.
            for side in (node.left, node.right):
                cont, depth, sliced = root_container(side)
                if cont is not None and cont[0] == "ndarray" and \
                        (sliced or depth < cont[2]):
                    reason("numba engine declined: ndarray "
                           "arithmetic semantics cannot be preserved")
                    return None
                if isinstance(side, ast.Name) and \
                        side.id in containers and \
                        containers[side.id][0] == "ndarray":
                    reason("numba engine declined: ndarray "
                           "arithmetic semantics cannot be preserved")
                    return None
            lt, rt = expr_type(node.left), expr_type(node.right)
            if lt is None or rt is None:
                if (lt is not None and lt.is_numpy) or \
                        (rt is not None and rt.is_numpy):
                    reason("numba engine declined: NumPy-typed "
                           "arithmetic with an unproven operand type")
                return None
            result = lt.promote(rt)
            if lt.is_numpy or rt.is_numpy:
                r = check_arith(node, node.op, lt, rt, result,
                                node.left, node.right)
                if r:
                    reason(r)
            return result
        if isinstance(node, ast.UnaryOp):
            if isinstance(node.op, ast.Not):
                expr_type(node.operand)
                return NumericType.python_bool()
            t = expr_type(node.operand)
            if t is None:
                return None
            if isinstance(node.op, ast.Invert):
                if t.is_numpy and not (t.kind == "integer"
                                       and t.bits == 64 and t.signed):
                    reason(f"numba engine declined: {t} invert "
                           "semantics cannot be preserved")
                return t
            # USub / UAdd: exact for floats, wrap for narrow ints.
            if t.is_numpy and t.kind == "integer" and \
                    (t.is_narrow_int or not t.signed):
                if not in_range(node, t):
                    reason(f"numba engine declined: {t} negation "
                           "may wrap; Numba promotion would not "
                           "reproduce dtype overflow")
            if t.kind == "bool" and t.is_numpy:
                reason("numba engine declined: bool dtype "
                       "arithmetic semantics cannot be preserved")
            return t
        if isinstance(node, ast.BoolOp):
            return join_types([expr_type(v) for v in node.values])
        if isinstance(node, ast.Compare):
            operands = [node.left] + list(node.comparators)
            types = [expr_type(o) for o in operands]
            for (o1, t1), (o2, t2) in zip(zip(operands, types),
                                          zip(operands[1:], types[1:])):
                for ot, tt, oo in ((t1, t2, o2), (t2, t1, o1)):
                    if ot is not None and ot.is_numpy and \
                            ot.kind == "integer" and not ot.signed:
                        # Unsigned vs signed: Numba comparison
                        # promotion differs from NumPy's.
                        if tt is not None and tt.is_numpy and \
                                tt.kind == "integer" and tt.signed:
                            reason("numba engine declined: unsigned/"
                                   "signed NumPy comparison semantics "
                                   "cannot be preserved")
                        elif tt is not None and tt.origin == "python" \
                                and tt.kind == "integer":
                            iv = interval_of(oo)
                            if iv is None or iv[0] < 0:
                                reason("numba engine declined: "
                                       "unsigned NumPy comparison "
                                       "against a possibly negative "
                                       "value cannot be preserved")
            return NumericType.python_bool()
        if isinstance(node, ast.IfExp):
            expr_type(node.test)
            bt, ot = expr_type(node.body), expr_type(node.orelse)
            if bt is not None and ot is not None and bt != ot and \
                    (bt.is_numpy or ot.is_numpy):
                # Selection, not promotion: CPython returns one of
                # the operands with its exact type (the first on a
                # tie for min/max); a unified native type would
                # silently change it on some paths.
                reason("numba engine declined: mixed-type selection "
                       "return type cannot be preserved")
                return None
            return join_types([bt, ot])
        if isinstance(node, ast.Call):
            return call_type(node)
        if isinstance(node, ast.Attribute):
            if node.attr in ("size", "ndim"):
                return NumericType.python_int()
            return None
        return None

    def call_type(node):
        f = node.func
        if isinstance(f, ast.Name):
            name = f.id
            arg_types = [expr_type(a) for a in node.args]
            if name in ("len", "ord"):
                return NumericType.python_int()
            if name == "int":
                return NumericType.python_int()
            if name == "float":
                return NumericType.python_float()
            if name == "bool":
                return NumericType.python_bool()
            if name == "abs" and arg_types:
                t = arg_types[0]
                if t is not None and t.is_numpy and \
                        t.kind == "integer" and t.signed and \
                        t.is_narrow_int:
                    iv = interval_of(node.args[0])
                    lo = t.int_range()[0]
                    if iv is None or iv[0] <= lo:
                        reason(f"numba engine declined: abs({t}) "
                               "may wrap at the dtype minimum")
                return t
            if name in ("min", "max"):
                if len(node.args) == 1:
                    cont, depth, sliced = root_container(node.args[0])
                    if cont is not None and not sliced:
                        return cont[1]
                    if isinstance(node.args[0], ast.Name) and \
                            node.args[0].id in containers:
                        return containers[node.args[0].id][1]
                    return arg_types[0] if arg_types else None
                # min/max select an operand; they do not promote.
                # CPython returns the winning operand with its exact
                # type, and the first operand on a tie, so mixed
                # exact types (int8 vs int64, NumPy vs Python) have
                # a value-dependent return type a unified native
                # result cannot reproduce.  Decline mixed selection;
                # homogeneous selection keeps the operand type.
                if not arg_types or any(t is None for t in arg_types):
                    return None
                if any(t != arg_types[0] for t in arg_types[1:]):
                    reason("numba engine declined: mixed-dtype "
                           f"{name}() selection return type cannot "
                           "be preserved")
                    return None
                return arg_types[0]
            return None
        if isinstance(f, ast.Attribute):
            base = f.value.id if isinstance(f.value, ast.Name) else None
            if base in ("math",):
                for a in node.args:
                    expr_type(a)
                return NumericType.python_int() if f.attr in (
                    "floor", "ceil", "trunc", "gcd") else \
                    NumericType.python_float()
            if base in ("np", "numpy"):
                arg_types = [expr_type(a) for a in node.args]
                if f.attr in _NP_CASTS:
                    cast = NumericType.from_numpy_dtype(
                        "bool" if f.attr.startswith("bool") else f.attr)
                    # Explicit casts follow their own conversion
                    # rule: np.int8(128) raises OverflowError on
                    # NumPy >= 2 (it wrapped before), so a weak
                    # operand that may be out of the cast dtype's
                    # range declines rather than guessing the
                    # installed NumPy's behaviour.
                    if cast is not None and arg_types and \
                            arg_types[0] is not None:
                        r = weak_operand_reason(
                            arg_types[0], None, cast,
                            node.args[0], None)
                        if r:
                            reason(r)
                    return cast
                reason(f"numba engine declined: numpy.{f.attr}() "
                       "dtype semantics cannot be established")
                return None
            if f.attr == "get" and isinstance(f.value, ast.Name) and \
                    f.value.id in containers:
                elem = containers[f.value.id][1]
                if len(node.args) >= 2:
                    dt = expr_type(node.args[1])
                    if elem is not None and dt is not None and \
                            elem != dt and (elem.is_numpy or dt.is_numpy):
                        reason("numba engine declined: mixed-type "
                               "dict.get() selection return type "
                               "cannot be preserved")
                        return None
                    return join_types([elem, dt])
                return elem
            for a in node.args:
                expr_type(a)
            if f.attr in ("startswith", "endswith"):
                return NumericType.python_bool()
            return None
        return None

    def container_of(node):
        if isinstance(node, ast.Name):
            name = node.id
            if name in aliases:
                name = params[aliases[name]]
            return containers.get(name)
        if isinstance(node, (ast.List, ast.Tuple)):
            return (type(node).__name__.lower(),
                    join_types([expr_type(e) for e in node.elts]), 1)
        if isinstance(node, ast.Dict):
            return ("dict",
                    join_types([expr_type(v) for v in node.values]), 1)
        if isinstance(node, ast.Subscript):
            cont, depth, sliced = root_container(node)
            if cont is not None and (sliced or depth < cont[2]):
                return cont
        return None

    # Guaranteed-accumulator pattern: ``s = <python scalar>`` then an
    # unconditional ``s += <numpy expr>`` as a direct statement of a
    # for loop over a provably non-empty iterable, with no other
    # assignment.  The return type is then the promoted NumPy type
    # on every path; without the guarantee it is path-dependent
    # (python scalar if the loop never runs) and must decline.
    def guaranteed_accumulators():
        assigns = {}
        for node in ast.walk(tree):
            if isinstance(node, ast.Assign):
                for t in node.targets:
                    if isinstance(t, ast.Name):
                        assigns.setdefault(t.id, []).append(("assign", node))
            elif isinstance(node, ast.AugAssign) and \
                    isinstance(node.target, ast.Name):
                assigns.setdefault(node.target.id, []).append(
                    ("aug", node))
        out = set()
        lengths = {name: (_safe_len(a) or 0)
                   for name, a in zip(params, args)
                   if is_exact(type(a), (list, tuple, dict, str))
                   or _is_ndarray(a)}

        def nonempty(it):
            if isinstance(it, ast.Name):
                return lengths.get(it.id, 0) > 0
            if isinstance(it, ast.Call) and isinstance(it.func, ast.Name):
                if it.func.id == "range" and it.args:
                    last = it.args[-1]
                    if isinstance(last, ast.Constant) and \
                            type(last.value) is int:
                        return last.value > 0
                    if isinstance(last, ast.Call) and \
                            isinstance(last.func, ast.Name) and \
                            last.func.id == "len" and last.args and \
                            isinstance(last.args[0], ast.Name):
                        return lengths.get(last.args[0].id, 0) > 0
                if it.func.id == "enumerate" and it.args:
                    return nonempty(it.args[0])
            return False

        for node in ast.walk(tree):
            if not isinstance(node, ast.For) or not nonempty(node.iter):
                continue
            for stmt in node.body:
                if isinstance(stmt, (ast.Break, ast.Continue,
                                     ast.Return, ast.If)):
                    break
                if isinstance(stmt, ast.AugAssign) and \
                        isinstance(stmt.target, ast.Name):
                    name = stmt.target.id
                    kinds = [k for k, _ in assigns.get(name, [])]
                    if kinds.count("assign") == 1 and \
                            kinds.count("aug") >= 1 and \
                            all(k in ("assign", "aug") for k in kinds):
                        out.add(name)
        return out

    accumulators = guaranteed_accumulators()

    def note_type(name, t):
        if t is None:
            return
        cur = env.get(name)
        if cur is None:
            if name not in containers:
                env[name] = t
        elif cur != t:
            if name in accumulators and cur.origin == "python" and \
                    t.is_numpy:
                env[name] = t      # guaranteed promotion, see above
            elif name in accumulators and t.origin == "python" and \
                    cur.is_numpy:
                pass               # init seen after augassign type
            else:
                conflicts.add(name)

    # Flow-insensitive type collection to a fixed point.
    for _ in range(8):
        before = (dict(env), dict(containers), set(conflicts))
        for node in ast.walk(tree):
            if isinstance(node, ast.Assign):
                cont = container_of(node.value)
                for t in node.targets:
                    if isinstance(t, ast.Name):
                        if cont is not None:
                            if t.id in containers and \
                                    containers[t.id] != cont:
                                conflicts.add(t.id)
                            containers[t.id] = cont
                        else:
                            note_type(t.id, expr_type(node.value))
                    elif isinstance(t, (ast.Tuple, ast.List)) and \
                            isinstance(node.value, (ast.Tuple, ast.List)) \
                            and len(t.elts) == len(node.value.elts):
                        for elt, v in zip(t.elts, node.value.elts):
                            if isinstance(elt, ast.Name):
                                note_type(elt.id, expr_type(v))
            elif isinstance(node, ast.AnnAssign) and node.value is not None:
                if isinstance(node.target, ast.Name):
                    cont = container_of(node.value)
                    if cont is not None:
                        containers[node.target.id] = cont
                    else:
                        note_type(node.target.id, expr_type(node.value))
            elif isinstance(node, ast.AugAssign) and \
                    isinstance(node.target, ast.Name):
                cur = env.get(node.target.id)
                rt = expr_type(node.value)
                if cur is not None and rt is not None:
                    note_type(node.target.id, cur.promote(rt))
            elif isinstance(node, ast.For):
                elem = None
                cont, depth, sliced = root_container(node.iter)
                if cont is not None and not sliced and depth < cont[2]:
                    elem = cont[1]
                elif isinstance(node.iter, ast.Name) and \
                        node.iter.id in containers:
                    c = containers[node.iter.id]
                    if c[0] == "ndarray" and c[2] > 1:
                        elem = None     # iterating rows, not scalars
                    else:
                        elem = c[1]
                elif isinstance(node.iter, ast.Call) and \
                        isinstance(node.iter.func, ast.Name) and \
                        node.iter.func.id in ("range", "prange"):
                    elem = NumericType.python_int()
                if isinstance(node.target, ast.Name):
                    note_type(node.target.id, elem)
                elif isinstance(node.target, (ast.Tuple, ast.List)):
                    elts = node.target.elts
                    if isinstance(node.iter, ast.Call) and \
                            isinstance(node.iter.func, ast.Name) and \
                            node.iter.func.id == "enumerate" and \
                            len(elts) == 2 and node.iter.args:
                        inner = node.iter.args[0]
                        icont = containers.get(inner.id) \
                            if isinstance(inner, ast.Name) else None
                        if isinstance(elts[0], ast.Name):
                            note_type(elts[0].id,
                                      NumericType.python_int())
                        if isinstance(elts[1], ast.Name):
                            note_type(elts[1].id,
                                      icont[1] if icont else None)
                    else:
                        for elt in elts:
                            if isinstance(elt, ast.Name):
                                conflicts.add(elt.id)
        if (dict(env), dict(containers), set(conflicts)) == before:
            break

    # -- checking pass ----------------------------------------------------
    checking[0] = True
    for node in ast.walk(tree):
        if isinstance(node, (ast.BinOp, ast.UnaryOp, ast.Compare,
                             ast.Call, ast.IfExp)):
            expr_type(node)
        elif isinstance(node, ast.AugAssign):
            if isinstance(node.target, ast.Name):
                if node.target.id in containers:
                    if containers[node.target.id][0] == "ndarray":
                        reason("numba engine declined: in-place "
                               "ndarray augassign dtype semantics "
                               "cannot be preserved")
                    expr_type(node.value)
                else:
                    cur = env.get(node.target.id)
                    # Pre-promotion type: for a guaranteed accumulator
                    # env already holds the promoted type, which is
                    # also the augassign result type.
                    rt = expr_type(node.value)
                    if cur is not None and rt is not None and \
                            (cur.is_numpy or rt.is_numpy):
                        result = cur.promote(rt)
                        r = check_arith(node, node.op, cur, rt, result,
                                        node.target, node.value)
                        if r:
                            reason(r)
            elif isinstance(node.target, ast.Subscript):
                cont, depth, sliced = root_container(node.target)
                vt = expr_type(node.value)
                if cont is not None and cont[0] == "ndarray" and \
                        not sliced and depth >= cont[2]:
                    elem = cont[1]
                    # In-place element augassign: the weak-operand
                    # range check applies before any copy-back
                    # (a[0] += 128 on int8 raises OverflowError and
                    # leaves the array untouched), and a result that
                    # may wrap declines -- CPython warns (or raises
                    # FloatingPointError under errstate over='raise')
                    # on the wrap, Numba would silently commit it.
                    if not isinstance(node.op, (ast.Add, ast.Sub,
                                                ast.Mult)):
                        reason("numba engine declined: ndarray "
                               "element augassign operator dtype "
                               "semantics cannot be preserved")
                    elif vt is not None and vt.kind != elem.kind and \
                            not (vt.kind == "integer"
                                 and elem.kind == "float"):
                        reason("numba engine declined: ndarray "
                               "element augassign kind change cannot "
                               "be preserved")
                    elif vt is not None:
                        r = weak_operand_reason(elem, vt, elem,
                                                node.target,
                                                node.value)
                        if r:
                            reason(r)
                        elif elem.kind == "integer" and \
                                elem.bits is not None and \
                                elem.bits < 64 and \
                                not in_range(node, elem):
                            reason("numba engine declined: ndarray "
                                   f"element augassign on {elem} may "
                                   "wrap (CPython warns / errstate "
                                   "raises; Numba would silently "
                                   "commit)")
                elif cont is not None and cont[0] in ("list", "dict"):
                    if vt is not None and vt.is_numpy:
                        reason("numba engine declined: NumPy-typed "
                               "value stored into a Python container "
                               "would lose its dtype")
        elif isinstance(node, (ast.Assign, ast.AnnAssign)):
            targets = node.targets if isinstance(node, ast.Assign) \
                else [node.target]
            if node.value is None:
                continue
            vt = expr_type(node.value)
            for t in targets:
                if not isinstance(t, ast.Subscript):
                    continue
                cont, depth, sliced = root_container(t)
                if cont is None:
                    continue
                if cont[0] == "ndarray" and not sliced and \
                        depth >= cont[2]:
                    elem = cont[1]
                    if vt is not None and vt.kind == "float" and \
                            elem.kind == "integer":
                        reason("numba engine declined: float store "
                               "into an integer ndarray cannot be "
                               "proven equivalent")
                    elif elem.kind == "integer" and \
                            elem.bits is not None and \
                            not (vt is not None and vt == elem):
                        # CPython raises OverflowError for an
                        # out-of-range store into a fixed-width
                        # array; Numba wraps.  Prove in range.
                        if not in_range(node.value, elem):
                            reason("numba engine declined: store "
                                   f"into {elem} ndarray may be out "
                                   "of range (CPython raises, Numba "
                                   "wraps)")
                elif cont[0] in ("list", "dict", "tuple"):
                    if vt is not None and vt.is_numpy:
                        reason("numba engine declined: NumPy-typed "
                               "value stored into a Python container "
                               "would lose its dtype")
    if reasons:
        return reasons[0], None

    # -- return type -------------------------------------------------------
    def spec_for(node):
        """(spec, ok): exact return-type reconstruction for a value."""
        if isinstance(node, (ast.Tuple, ast.List)):
            specs = []
            ok = True
            for elt in node.elts:
                s, elt_ok = spec_for(elt)
                specs.append(s)
                ok = ok and elt_ok
            if not ok:
                return None, False
            if all(s is None for s in specs):
                return None, True
            return (type(node).__name__.lower(), tuple(specs)), True
        if isinstance(node, ast.Name) and node.id in containers:
            cont = containers[node.id]
            if cont[0] in ("list", "tuple") and cont[1] is not None \
                    and cont[1].is_numpy:
                return ("list_elem", cont[1].dtype_name), True
            if cont[0] == "dict" and cont[1] is not None and \
                    cont[1].is_numpy:
                return ("dict_value", cont[1].dtype_name), True
            return None, True     # identity/plain container return
        if isinstance(node, ast.Dict):
            vt = join_types([expr_type(v) for v in node.values])
            if vt is not None and vt.is_numpy:
                return ("dict_value", vt.dtype_name), True
            return None, True
        if isinstance(node, ast.Constant) and \
                is_exact(type(node.value), (str, type(None), bytes)):
            return None, True
        if isinstance(node, ast.JoinedStr):
            return None, True
        t = expr_type(node)
        if t is None:
            return None, False    # unproven: may be a NumPy scalar
        if t.is_numpy:
            return ("numpy", t.dtype_name), True
        return None, True

    def definitely_returns(stmts):
        if not stmts:
            return False
        last = stmts[-1]
        if isinstance(last, ast.Return):
            return True
        if isinstance(last, ast.If) and last.orelse:
            return definitely_returns(last.body) and \
                definitely_returns(last.orelse)
        return False

    specs = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Return):
            if node.value is None:
                specs.add(("none",))
                continue
            spec, ok = spec_for(node.value)
            if not ok:
                return ("numba engine declined: return type cannot "
                        "be proven (NumPy scalar vs Python scalar)"), \
                    None
            specs.add(spec)
    if len(specs) > 1:
        return ("numba engine declined: return type is "
                "path-dependent (NumPy scalar vs Python scalar)"), None
    spec = specs.pop() if specs else None
    if spec == ("none",):
        spec = None
    elif spec is not None and not definitely_returns(tree.body):
        return ("numba engine declined: return type is "
                "path-dependent (NumPy scalar vs implicit None)"), None
    return None, spec


# ---------------------------------------------------------------------------
# Integer interval analysis (overflow guard)
# ---------------------------------------------------------------------------
# Interval = (lo, hi) for ints, None = float/unknown-not-int.
# _UNKNOWN_INT marks an integer value we cannot bound -> decline.

_UNKNOWN_INT = object()


def _join(a, b):
    if a is _UNKNOWN_INT or b is _UNKNOWN_INT:
        return _UNKNOWN_INT
    if a is None or b is None:
        return None
    return (min(a[0], b[0]), max(a[1], b[1]))


def _check(iv):
    if iv is _UNKNOWN_INT:
        return False
    if iv is None:
        return True
    return -_SAFE_INT <= iv[0] and iv[1] <= _SAFE_INT


class _Interval:
    """Abstract execution bounding every intermediate integer."""

    def __init__(self, tree, params, args, globals_snapshot):
        self.tree = tree
        self.params = params
        self.env = {}
        self.key_env = {}     # dict param -> key interval (or None)
        self._lengths = {}    # exact lengths (immutable / unmutated)
        self._max_lengths = {}  # upper-bound lengths (growing dicts)
        self.guards = []      # (while lineno, col, vars, threshold)
        self.ok = True
        # id(node) -> joined interval across every abstract visit;
        # the dtype guard uses these to prove narrow-dtype arithmetic
        # stays in range (wrap-equivalent under Numba promotion).
        self.node_intervals = {}
        for name, a in zip(params, args):
            self.env[name] = self._arg_interval(a)
            if is_exact(type(a), (list, dict, str)) or _is_ndarray(a):
                self._lengths[name] = _safe_len(a) or 0
                self._max_lengths[name] = _safe_len(a) or 0
            if type(a) is dict and a and \
                    all(type(k) is int for k in a):
                self.key_env[name] = (min(a), max(a))
            elif type(a) is dict:
                self.key_env[name] = None
        for name, val in globals_snapshot.items():
            self.env[name] = (val, val) if type(val) is int else None
        # Names holding containers (their env interval is an element
        # bound, not a scalar): never overflow-guard compared.
        self._container_names = {
            name for name, a in zip(params, args)
            if is_exact(type(a), (list, dict, str)) or _is_ndarray(a)}
        self._dict_names = {name for name, a in zip(params, args)
                            if type(a) is dict}
        for sub in ast.walk(tree):
            if isinstance(sub, (ast.Assign, ast.AnnAssign)) and \
                    isinstance(sub.value, (ast.List, ast.Dict,
                                           ast.Tuple)):
                targets = sub.targets if isinstance(sub, ast.Assign) \
                    else [sub.target]
                for t in targets:
                    if isinstance(t, ast.Name):
                        self._container_names.add(t.id)
                        if isinstance(sub.value, ast.Dict):
                            self._dict_names.add(t.id)

    @staticmethod
    def _arg_interval(a):
        t = type(a)
        if t is int:
            return (a, a)
        if t is bool:
            return (int(a), int(a))
        if t is list and a and type(a[0]) is int:
            return (min(a), max(a))
        if t is dict and a and all(type(v) is int for v in a.values()):
            return (min(a.values()), max(a.values()))
        if _is_ndarray(a) and a.dtype.kind in "iu" and a.size:
            return (int(a.min()), int(a.max()))
        nt = _numpy_scalar_type(a)
        if nt is not None and nt.kind in ("integer", "bool"):
            return (int(a), int(a))
        return None

    def run(self):
        self._block(self.tree.body, repeat=1)
        return self.ok

    # -- expressions ---------------------------------------------------
    def expr(self, node):
        iv = self._expr(node)
        prev = self.node_intervals.get(id(node))
        if prev is None:
            self.node_intervals[id(node)] = iv
        elif prev is not _UNKNOWN_INT:
            self.node_intervals[id(node)] = _join(prev, iv)
        return iv

    def _expr(self, node):
        if not self.ok:
            return None
        if isinstance(node, ast.Constant):
            v = node.value
            if type(v) is int:
                return (v, v)
            if type(v) is bool:
                return (int(v), int(v))
            return None
        if isinstance(node, ast.Name):
            return self.env.get(node.id, _UNKNOWN_INT)
        if isinstance(node, ast.Subscript):
            self.expr(node.slice)
            base = node.value
            if isinstance(base, ast.Name):
                return self.env.get(base.id, _UNKNOWN_INT)
            return _UNKNOWN_INT
        if isinstance(node, ast.BinOp):
            return self._binop(node)
        if isinstance(node, ast.UnaryOp):
            iv = self.expr(node.operand)
            if iv is None or iv is _UNKNOWN_INT:
                return iv
            if isinstance(node.op, ast.USub):
                return self._bounded((-iv[1], -iv[0]))
            if isinstance(node.op, ast.Invert):
                return self._bounded((-iv[1] - 1, -iv[0] - 1))
            return None
        if isinstance(node, ast.BoolOp):
            for v in node.values:
                self.expr(v)
            return (0, 1)
        if isinstance(node, (ast.Compare,)):
            self.expr(node.left)
            for c in node.comparators:
                self.expr(c)
            return (0, 1)
        if isinstance(node, ast.IfExp):
            self.expr(node.test)
            return _join(self.expr(node.body), self.expr(node.orelse))
        if isinstance(node, ast.Call):
            return self._call(node)
        if isinstance(node, ast.Attribute):
            return _UNKNOWN_INT if node.attr in ("size",) else None
        if isinstance(node, (ast.Tuple, ast.List)):
            for e in node.elts:
                self.expr(e)
            return None
        if isinstance(node, ast.Dict):
            for k in node.keys:
                if k is not None:
                    self.expr(k)
            val_ivs = [self.expr(v) for v in node.values]
            int_ivs = [iv for iv in val_ivs if isinstance(iv, tuple)]
            if int_ivs and len(int_ivs) == len(val_ivs):
                return (min(iv[0] for iv in int_ivs),
                        max(iv[1] for iv in int_ivs))
            return None
        # Anything else: unknown; only unsafe if it feeds int arithmetic,
        # which _binop enforces via _UNKNOWN_INT propagation.
        for child in ast.iter_child_nodes(node):
            if isinstance(child, ast.expr):
                self.expr(child)
        return _UNKNOWN_INT

    def _bounded(self, iv):
        if not _check(iv):
            self.ok = False
        return iv

    def _binop(self, node):
        a, b = self.expr(node.left), self.expr(node.right)
        if a is None or b is None:
            return None  # float arithmetic: no int overflow
        if a is _UNKNOWN_INT or b is _UNKNOWN_INT:
            self.ok = False
            return _UNKNOWN_INT
        op = node.op
        if isinstance(op, ast.Add):
            iv = (a[0] + b[0], a[1] + b[1])
        elif isinstance(op, ast.Sub):
            iv = (a[0] - b[1], a[1] - b[0])
        elif isinstance(op, ast.Mult):
            prods = [a[0] * b[0], a[0] * b[1], a[1] * b[0], a[1] * b[1]]
            iv = (min(prods), max(prods))
        elif isinstance(op, (ast.FloorDiv, ast.Mod)):
            if b[0] <= 0 <= b[1]:
                self.ok = False
                return _UNKNOWN_INT
            iv = (-max(abs(a[0]), abs(a[1])), max(abs(a[0]), abs(a[1])))
            if isinstance(op, ast.Mod):
                m = max(abs(b[0]), abs(b[1]))
                iv = (-m, m)
        elif isinstance(op, ast.Pow):
            if b[0] < 0 or b[1] > 4096:
                self.ok = False
                return _UNKNOWN_INT
            base = max(abs(a[0]), abs(a[1]))
            if base > 1:
                import math as _math
                if b[1] * _math.log2(base) > 62:
                    self.ok = False
                    return _UNKNOWN_INT
            iv = (-(base ** b[1]), base ** b[1])
        elif isinstance(op, ast.LShift):
            if b[0] < 0 or b[1] > 62:
                self.ok = False
                return _UNKNOWN_INT
            iv = (a[0] << b[1] if a[0] < 0 else a[0] << b[0],
                  a[1] << b[1] if a[1] > 0 else a[1] << b[0])
        elif isinstance(op, ast.RShift):
            if b[0] < 0:
                self.ok = False
                return _UNKNOWN_INT
            iv = (a[0] >> b[0], a[1] >> b[0])
        elif isinstance(op, (ast.BitOr, ast.BitAnd, ast.BitXor)):
            m = max(abs(a[0]), abs(a[1]), abs(b[0]), abs(b[1]))
            bits = m.bit_length() + 1
            iv = (-(1 << bits), (1 << bits))
        elif isinstance(op, ast.Div):
            return None
        else:
            self.ok = False
            return _UNKNOWN_INT
        return self._bounded(iv)

    def _call(self, node):
        f = node.func
        name = f.id if isinstance(f, ast.Name) else getattr(f, "attr", None)
        arg_ivs = [self.expr(a) for a in node.args]
        for kw in node.keywords:
            self.expr(kw.value)
        if name == "len":
            if node.args and isinstance(node.args[0], ast.Name):
                arg = node.args[0].id
                if arg in self._lengths:
                    n = self._lengths[arg]
                    return (n, n)
                if arg in self._max_lengths:
                    return (0, self._max_lengths[arg])
            return (0, 1 << 31)
        if name == "ord":
            return (0, 0x10FFFF)
        if name == "get":
            # dict.get(k, default): value interval joined with default.
            base = node.func.value if isinstance(node.func,
                                                ast.Attribute) else None
            val_iv = self.env.get(base.id, _UNKNOWN_INT) \
                if isinstance(base, ast.Name) else _UNKNOWN_INT
            if len(arg_ivs) >= 2:
                return _join(val_iv, arg_ivs[1])
            # No default: result may be None; unboundable as int.
            return _UNKNOWN_INT
        if name in ("keys", "values", "items", "startswith", "endswith"):
            return None
        if name == "abs" and arg_ivs:
            iv = arg_ivs[0]
            if iv is None or iv is _UNKNOWN_INT:
                return iv
            return self._bounded((0, max(abs(iv[0]), abs(iv[1]))))
        if name in ("min", "max") and arg_ivs:
            if any(iv is None for iv in arg_ivs):
                return None
            if any(iv is _UNKNOWN_INT for iv in arg_ivs):
                self.ok = False
                return _UNKNOWN_INT
            if name == "min":
                return (min(iv[0] for iv in arg_ivs),
                        min(iv[1] for iv in arg_ivs))
            return (max(iv[0] for iv in arg_ivs),
                    max(iv[1] for iv in arg_ivs))
        if name == "int":
            iv = arg_ivs[0] if arg_ivs else (0, 0)
            if iv is None:
                # int(float): bound by float arg unknown -> unsafe if the
                # float could exceed int64; decline conservatively.
                self.ok = False
                return _UNKNOWN_INT
            return iv
        if name in ("float", "bool"):
            return None if name == "float" else (0, 1)
        if name in ("floor", "ceil", "trunc"):
            self.ok = False
            return _UNKNOWN_INT
        return None  # math/numpy float functions

    # -- statements ----------------------------------------------------
    def _block(self, stmts, repeat):
        for stmt in stmts:
            if not self.ok:
                return
            self._stmt(stmt, repeat)

    def _note_literal_length(self, targets, value):
        length = None
        if isinstance(value, ast.Constant) and type(value.value) is str:
            length = len(value.value)
        elif isinstance(value, (ast.List, ast.Tuple)):
            length = len(value.elts)
        elif isinstance(value, ast.Dict):
            length = len(value.keys)
        if length is not None:
            for t in targets:
                if isinstance(t, ast.Name):
                    self._lengths[t.id] = length
                    self._max_lengths[t.id] = length

    def _assign_target(self, target, iv, repeat, aug_op=None, rhs_iv=None,
                       value_node=None):
        if isinstance(target, ast.Name):
            if aug_op is not None and \
                    target.id in getattr(self, "_counter_vars", {}):
                # Counter stepping toward its bound: interval is the
                # proven counter range, not repeat-scaled.
                self.env[target.id] = self._counter_vars[target.id]
                return
            if aug_op is not None:
                cur = self.env.get(target.id, _UNKNOWN_INT)
                if cur is None or rhs_iv is None:
                    self.env[target.id] = None
                    return
                if cur is _UNKNOWN_INT or rhs_iv is _UNKNOWN_INT:
                    self.ok = False
                    return
                # Delta applied `repeat` times (loop trip count).
                if isinstance(aug_op, ast.Add):
                    lo = cur[0] + repeat * rhs_iv[0] if rhs_iv[0] < 0 \
                        else cur[0]
                    hi = cur[1] + repeat * rhs_iv[1] if rhs_iv[1] > 0 \
                        else cur[1]
                    # Also intermediate values stay within [lo, hi] only
                    # if delta sign is consistent; mixed sign: widen.
                    if rhs_iv[0] < 0 < rhs_iv[1]:
                        lo = cur[0] + repeat * rhs_iv[0]
                        hi = cur[1] + repeat * rhs_iv[1]
                    self.env[target.id] = self._bounded((lo, hi))
                elif isinstance(aug_op, ast.Sub):
                    lo = cur[0] - repeat * rhs_iv[1] if rhs_iv[1] > 0 \
                        else cur[0]
                    hi = cur[1] - repeat * rhs_iv[0] if rhs_iv[0] < 0 \
                        else cur[1]
                    if rhs_iv[0] < 0 < rhs_iv[1]:
                        lo = cur[0] - repeat * rhs_iv[1]
                        hi = cur[1] - repeat * rhs_iv[0]
                    self.env[target.id] = self._bounded((lo, hi))
                elif isinstance(aug_op, ast.Mult):
                    base = max(abs(cur[0]), abs(cur[1]),
                               abs(rhs_iv[0]), abs(rhs_iv[1]))
                    if base > 1 and repeat > 1:
                        self.ok = False
                        return
                    prods = [cur[0] * rhs_iv[0], cur[0] * rhs_iv[1],
                             cur[1] * rhs_iv[0], cur[1] * rhs_iv[1]]
                    self.env[target.id] = self._bounded(
                        (min(prods), max(prods)))
                else:
                    # Other aug ops in a loop: one application bound,
                    # repeated application of //, %, shifts etc. is
                    # monotone-shrinking or checked per-op; be safe.
                    if repeat > 1 and isinstance(
                            aug_op, (ast.LShift, ast.Pow)):
                        self.ok = False
                        return
                    fake = ast.BinOp(left=ast.Name(id=target.id,
                                                   ctx=ast.Load()),
                                     op=aug_op, right=ast.Constant(value=0))
                    saved = self.env.get(target.id)
                    # evaluate with rhs interval substituted
                    a, b = cur, rhs_iv
                    node = fake
                    orig_expr = self.expr
                    self.expr = lambda n, _a=a, _b=b: _a if isinstance(
                        n, ast.Name) else _b
                    try:
                        iv2 = self._binop(node)
                    finally:
                        self.expr = orig_expr
                    self.env[target.id] = iv2
            else:
                old = self.env.get(target.id)
                if repeat > 1 and old is not None and iv is not None \
                        and old is not _UNKNOWN_INT \
                        and iv is not _UNKNOWN_INT:
                    iv = _join(old, iv)
                    self.env[target.id] = iv
                    if value_node is not None:
                        # Re-check the RHS under the widened interval:
                        # later iterations see the joined value, so
                        # intermediates must stay bounded there too
                        # (e.g. LCG state = (a*state+c) % m).
                        iv2 = self.expr(value_node)
                        if iv2 is not None and iv2 is not _UNKNOWN_INT:
                            self.env[target.id] = _join(iv, iv2)
                    return
                self.env[target.id] = iv
        elif isinstance(target, (ast.Tuple, ast.List)):
            for elt in target.elts:
                self._assign_target(elt, _UNKNOWN_INT, repeat)
        elif isinstance(target, ast.Subscript):
            slice_iv = self.expr(target.slice)
            base = target.value
            if isinstance(base, ast.Name) and \
                    base.id in self._dict_names:
                if isinstance(slice_iv, tuple):
                    cur_key = self.key_env.get(base.id)
                    self.key_env[base.id] = slice_iv if cur_key is None \
                        else _join(cur_key, slice_iv)
                # A store may add a key each execution.
                self._max_lengths[base.id] = \
                    self._max_lengths.get(base.id, 0) + repeat
                self._lengths.pop(base.id, None)
            if aug_op is not None and isinstance(base, ast.Name):
                # Element augassign repeated `repeat` times: widen
                # the element interval by the accumulated delta.
                cur = self.env.get(base.id)
                if cur is None:
                    cur = (0, 0)
                if cur is _UNKNOWN_INT or rhs_iv is _UNKNOWN_INT:
                    self.ok = False
                    return
                if rhs_iv is None:
                    self.env[base.id] = None
                    return
                if isinstance(aug_op, ast.Add):
                    lo = cur[0] + repeat * rhs_iv[0] \
                        if rhs_iv[0] < 0 else cur[0]
                    hi = cur[1] + repeat * rhs_iv[1] \
                        if rhs_iv[1] > 0 else cur[1]
                    if rhs_iv[0] < 0 < rhs_iv[1]:
                        lo = cur[0] + repeat * rhs_iv[0]
                        hi = cur[1] + repeat * rhs_iv[1]
                    self.env[base.id] = self._bounded((lo, hi))
                elif isinstance(aug_op, ast.Sub):
                    lo = cur[0] - repeat * rhs_iv[1] \
                        if rhs_iv[1] > 0 else cur[0]
                    hi = cur[1] - repeat * rhs_iv[0] \
                        if rhs_iv[0] < 0 else cur[1]
                    if rhs_iv[0] < 0 < rhs_iv[1]:
                        lo = cur[0] - repeat * rhs_iv[1]
                        hi = cur[1] - repeat * rhs_iv[0]
                    self.env[base.id] = self._bounded((lo, hi))
                elif repeat > 1:
                    self.ok = False
                else:
                    self.env[base.id] = self._bounded(
                        _join(cur, iv)) if isinstance(iv, tuple) else iv
                return
            if iv is not None and not _check(iv):
                self.ok = False
            # Container element interval widens to include stored value.
            if isinstance(base, ast.Name) and isinstance(iv, tuple):
                cur = self.env.get(base.id)
                if cur is None:
                    self.env[base.id] = iv
                elif cur is not _UNKNOWN_INT:
                    self.env[base.id] = self._bounded(_join(cur, iv))

    def _stmt(self, node, repeat):
        if isinstance(node, ast.Expr):
            self.expr(node.value)
        elif isinstance(node, ast.Assign):
            iv = self.expr(node.value)
            self._note_literal_length(node.targets, node.value)
            for t in node.targets:
                self._assign_target(t, iv, repeat, value_node=node.value)
        elif isinstance(node, ast.AnnAssign):
            if node.value is not None:
                iv = self.expr(node.value)
                self._note_literal_length([node.target], node.value)
                self._assign_target(node.target, iv, repeat)
        elif isinstance(node, ast.AugAssign):
            # Record the target's pre-operation interval: the dtype
            # guard's weak-operand check needs it when the target is
            # the weak Python operand (s = 128; s += int8_value).
            if isinstance(node.target, ast.Name):
                prev = self.node_intervals.get(id(node.target))
                cur_iv = self.env.get(node.target.id)
                if prev is None:
                    self.node_intervals[id(node.target)] = cur_iv
                elif prev is not _UNKNOWN_INT:
                    self.node_intervals[id(node.target)] = _join(
                        prev, cur_iv)
            rhs = self.expr(node.value)
            self._assign_target(node.target, rhs, repeat,
                                aug_op=node.op, rhs_iv=rhs)
            # Record the repeat-widened result interval for the
            # dtype guard's narrow-range proof.
            base = node.target
            while isinstance(base, ast.Subscript):
                base = base.value
            if isinstance(base, ast.Name):
                iv = self.env.get(base.id)
                prev = self.node_intervals.get(id(node))
                if prev is None:
                    self.node_intervals[id(node)] = iv
                elif prev is not _UNKNOWN_INT:
                    self.node_intervals[id(node)] = _join(prev, iv)
        elif isinstance(node, ast.Return):
            if node.value is not None:
                iv = self.expr(node.value)
                if iv is not None and not _check(iv):
                    self.ok = False
        elif isinstance(node, ast.If):
            self.expr(node.test)
            saved = dict(self.env)
            self._block(node.body, repeat)
            body_env = self.env
            self.env = dict(saved)
            self._block(node.orelse, repeat)
            for k in set(body_env) | set(self.env):
                self.env[k] = _join(body_env.get(k, _UNKNOWN_INT),
                                    self.env.get(k, _UNKNOWN_INT))
        elif isinstance(node, ast.For):
            trips, var_iv = self._iter_info(node.iter)
            if trips is None:
                self.ok = False
                return
            if isinstance(node.target, ast.Name):
                self.env[node.target.id] = var_iv
            elif isinstance(node.target, (ast.Tuple, ast.List)):
                ivs = var_iv if isinstance(var_iv, list) else \
                    [var_iv] * len(node.target.elts)
                for elt, iv in zip(node.target.elts, ivs):
                    if isinstance(elt, ast.Name):
                        self.env[elt.id] = iv
            self._block(node.body, repeat * max(trips, 1))
            self._block(node.orelse, repeat)
        elif isinstance(node, ast.While):
            self._while(node, repeat)
        elif isinstance(node, ast.Delete):
            for t in node.targets:
                if isinstance(t, ast.Subscript):
                    self.expr(t.slice)
        elif isinstance(node, (ast.Break, ast.Continue, ast.Pass)):
            pass
        else:
            self.ok = False

    # -- while loops ----------------------------------------------------
    # Three proof strategies, in order:
    # 1. Counter pattern: trip count derived from the condition, body
    #    analysed with that repeat count (accumulators scale).
    # 2. Fixpoint: abstract iteration reaches a stable bounded env
    #    (float loops, constant assignments, shrinking values).
    # 3. Guard transformation: loop-carried integers are checked at
    #    the top of every iteration in a transformed copy against a
    #    threshold T chosen so one iteration's arithmetic from
    #    [-T, T] provably stays within the safe int64 range.  A
    #    tripped guard raises before any wrap; the transactional
    #    layer discards copies and falls back to CPython/Rust, so
    #    Collatz-style growth is exact for every input -- small
    #    inputs run in Numba, huge ones fall back.

    @staticmethod
    def _assigned_names(stmts):
        names = set()
        for stmt in stmts:
            for sub in ast.walk(stmt):
                if isinstance(sub, ast.Name) and \
                        isinstance(sub.ctx, ast.Store):
                    names.add(sub.id)
        return names

    def _counter_trips(self, node):
        """(var, trips, var_interval) for counter while loops."""
        test = node.test
        if isinstance(test, ast.BoolOp) and isinstance(test.op, ast.And):
            # Counter conjunct among others (Mandelbrot: escape test
            # and it < 200): the counter still bounds trips, since
            # it steps unconditionally every iteration.
            for value in test.values:
                if isinstance(value, ast.Compare):
                    found = self._counter_for(node, value)
                    if found is not None:
                        return found
            return None
        return self._counter_for(node, test)

    def _counter_for(self, node, test):
        if not (isinstance(test, ast.Compare) and len(test.ops) == 1
                and len(test.comparators) == 1):
            return None
        op = test.ops[0]
        if isinstance(test.left, ast.Name) and \
                isinstance(op, (ast.Lt, ast.LtE, ast.Gt, ast.GtE)):
            var, bound_node, flipped = test.left.id, \
                test.comparators[0], False
        elif isinstance(test.comparators[0], ast.Name) and \
                isinstance(op, (ast.Lt, ast.LtE, ast.Gt, ast.GtE)):
            var, bound_node, flipped = test.comparators[0].id, \
                test.left, True
            op = {ast.Lt: ast.Gt, ast.LtE: ast.GtE,
                  ast.Gt: ast.Lt, ast.GtE: ast.LtE}[type(op)]()
        else:
            return None
        iv = self.env.get(var)
        if not isinstance(iv, tuple):
            return None
        # Exactly one top-level augassign stepping toward the bound,
        # no other assignment to the counter anywhere in the body.
        steps = []
        for stmt in node.body:
            if isinstance(stmt, ast.AugAssign) and \
                    isinstance(stmt.target, ast.Name) and \
                    stmt.target.id == var:
                steps.append(stmt)
        if len(steps) != 1:
            return None
        step_node = steps[0]
        if not (isinstance(step_node.value, ast.Constant)
                and type(step_node.value.value) is int
                and step_node.value.value > 0):
            return None
        step = step_node.value.value
        increasing = isinstance(op, (ast.Lt, ast.LtE))
        if increasing != isinstance(step_node.op, ast.Add):
            return None
        if not increasing and not isinstance(step_node.op, ast.Sub):
            return None
        for stmt in node.body:
            for sub in ast.walk(stmt):
                if isinstance(sub, ast.Name) and sub.id == var and \
                        isinstance(sub.ctx, ast.Store) and \
                        sub is not step_node.target:
                    return None
        bound = self.expr(bound_node)
        if not isinstance(bound, tuple):
            return None
        if increasing:
            span = bound[1] - iv[0]
            var_iv = (iv[0], bound[1] + step)
        else:
            span = iv[1] - bound[0]
            var_iv = (bound[0] - step, iv[1])
        trips = max(0, span // step + 2)
        return var, trips, var_iv

    def _while(self, node, repeat):
        counter = self._counter_trips(node)
        if counter is not None:
            var, trips, var_iv = counter
            self.expr(node.test)
            self.env[var] = var_iv
            saved = getattr(self, "_counter_vars", {})
            self._counter_vars = {**saved, var: var_iv}
            try:
                self._block(node.body, repeat * max(trips, 1))
            finally:
                self._counter_vars = saved
            self.env[var] = var_iv
            self._block(node.orelse, repeat)
            return
        # Fixpoint proof attempt.
        pre = dict(self.env)
        guards_mark = len(self.guards)
        env = dict(pre)
        for _ in range(10):
            self.env = dict(env)
            self.ok = True
            self.expr(node.test)
            self._block(node.body, repeat)
            if not self.ok:
                break
            joined = {k: _join(env.get(k, _UNKNOWN_INT),
                               self.env.get(k, _UNKNOWN_INT))
                      for k in set(env) | set(self.env)}
            if joined == env:
                self.env = joined
                self._block(node.orelse, repeat)
                return
            # Widen growing bounds to top so divergence fails fast.
            widened = {}
            for k, iv in joined.items():
                old = env.get(k)
                if isinstance(iv, tuple) and isinstance(old, tuple):
                    lo = iv[0] if iv[0] >= old[0] else -_SAFE_INT - 1
                    hi = iv[1] if iv[1] <= old[1] else _SAFE_INT + 1
                    widened[k] = (lo, hi)
                else:
                    widened[k] = iv
            env = widened
            if any(isinstance(iv, tuple) and not _check(iv)
                   for iv in env.values()):
                break
        # Guard transformation fallback.
        del self.guards[guards_mark:]
        self.env = dict(pre)
        self.ok = True
        if self._while_guard(node, repeat, pre):
            self._block(node.orelse, repeat)
            return
        self.ok = False

    def _while_guard(self, node, repeat, pre):
        assigned = self._assigned_names(node.body)
        # Integer variables that persist across iterations: assigned
        # in the body, integer-typed before the loop, not containers.
        carried = sorted(
            name for name in assigned
            if isinstance(pre.get(name), tuple)
            and name not in self._container_names)
        # A variable read in the condition/body before assignment in
        # the body must be guarded (present before the loop); other
        # integer growth through unguarded locals cannot be proven.
        read_first = {n.id for n in ast.walk(node.test)
                      if isinstance(n, ast.Name)
                      and isinstance(n.ctx, ast.Load)}
        seen_assigned = set()
        for stmt in node.body:
            for sub in ast.walk(stmt):
                if isinstance(sub, ast.Name) and \
                        isinstance(sub.ctx, ast.Load) and \
                        sub.id not in seen_assigned:
                    read_first.add(sub.id)
            seen_assigned |= self._assigned_names([stmt])
        for name in read_first & assigned:
            if name not in carried and \
                    isinstance(pre.get(name), tuple):
                return False
            if name not in pre and name in assigned:
                # Read before write with no pre-loop value: CPython
                # would raise; Numba compilation declines anyway.
                return False
        if not carried:
            return False
        for exp in range(60, 29, -2):
            threshold = 1 << exp
            guards_mark = len(self.guards)
            self.env = dict(pre)
            for name in carried:
                self.env[name] = (-threshold, threshold)
            self.ok = True
            self.expr(node.test)
            self._block(node.body, 1)
            if self.ok:
                post = {k: _join(pre.get(k, _UNKNOWN_INT),
                                 self.env.get(k, _UNKNOWN_INT))
                        for k in set(pre) | set(self.env)}
                self.env = post
                self.guards.append((node.lineno, node.col_offset,
                                    tuple(carried), threshold))
                return True
            del self.guards[guards_mark:]
        self.env = dict(pre)
        self.ok = True
        return False

    def _iter_info(self, node):
        """(trip count, loop-var interval) or (None, None)."""
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            if node.func.id == "range":
                bounds = []
                for a in node.args:
                    iv = self.expr(a)
                    if iv is None or iv is _UNKNOWN_INT or iv[0] != iv[1]:
                        # Non-constant bound: use worst-case magnitude.
                        if iv is None or iv is _UNKNOWN_INT:
                            return None, None
                        bounds.append(iv)
                    else:
                        bounds.append(iv)
                if len(bounds) == 1:
                    lo, hi = 0, bounds[0][1]
                elif len(bounds) >= 2:
                    lo, hi = bounds[0][0], bounds[1][1]
                else:
                    return None, None
                trips = max(0, hi - lo)
                return trips, (lo, max(lo, hi - 1))
            if node.func.id in ("enumerate", "zip") and node.args:
                return self._iter_info(node.args[0])
            if node.func.id == "prange":
                return self._iter_info(ast.Call(
                    func=ast.Name(id="range", ctx=ast.Load()),
                    args=node.args, keywords=[]))
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) \
                and node.func.attr == "prange":
            fake = ast.Call(func=ast.Name(id="range", ctx=ast.Load()),
                            args=node.args, keywords=[])
            return self._iter_info(fake)
        if isinstance(node, ast.Name):
            length = self._lengths.get(
                node.id, self._max_lengths.get(node.id))
            if length is None:
                return None, None
            if node.id in self.key_env:
                # Iterating a dict yields keys.
                return length, self.key_env[node.id]
            return length, self.env.get(node.id, _UNKNOWN_INT)
        if isinstance(node, ast.Call) and isinstance(node.func,
                                                     ast.Attribute) \
                and isinstance(node.func.value, ast.Name):
            base = node.func.value.id
            length = self._lengths.get(
                base, self._max_lengths.get(base))
            if length is None:
                return None, None
            if node.func.attr == "keys":
                return length, self.key_env.get(base, _UNKNOWN_INT)
            if node.func.attr == "values":
                return length, self.env.get(base, _UNKNOWN_INT)
            if node.func.attr == "items":
                return length, [self.key_env.get(base, _UNKNOWN_INT),
                                self.env.get(base, _UNKNOWN_INT)]
        return None, None


# ---------------------------------------------------------------------------
# Layout proof + float-warning guard
# ---------------------------------------------------------------------------

def _layout_provably_disjoint(a):
    """True if no two elements of ndarray ``a`` share memory.

    Sufficient condition: sort dimensions by |stride| ascending;
    each dimension's |stride| must clear the whole span covered by
    all previous dimensions plus one element.  C/F-contiguous,
    transposed and regularly sliced arrays pass; a multidimensional
    self-overlapping view (``as_strided`` with strides (8, 8) on a
    2x2 int64 array, where a[0,1] and a[1,0] are the same cell)
    fails, as do broadcast (stride 0) dimensions.  Anything this
    cannot prove is treated as overlapping.
    """
    dims = sorted((abs(s), n) for n, s in zip(a.shape, a.strides)
                  if n > 1)
    span = 0
    for stride, n in dims:
        if stride < span + a.itemsize:
            return False
        span += (n - 1) * stride
    return True


def _float_warning_guard(tree, params, args, globals_snapshot):
    """Decline reason if native float ops could swallow a warning.

    NumPy scalar/array float arithmetic reports overflow, divide by
    zero, invalid operations and underflow through the errstate
    policy: 'warn' emits RuntimeWarning (which warning filters may
    turn into an error), 'call'/'print'/'log' have side effects,
    'raise' raises FloatingPointError.  Numba computes silently.
    When the effective policy for a category is observable, a
    NumPy-typed float operation may run natively only if float
    interval bounds over the actual arguments prove no FP
    exception can occur; otherwise decline so the CPython fallback
    reproduces the warning/exception exactly once.  Pure Python
    float arithmetic has no RuntimeWarning semantics and is not
    gated here.
    """
    if tree is None:
        return None
    has_np_float = any(
        (_is_ndarray(a) and a.dtype.kind == "f") or
        (_is_numpy_scalar(a) and a.dtype.kind == "f")
        for a in args)
    has_np_cast = any(
        isinstance(n, ast.Attribute) and n.attr in
        ("float64", "float32", "float16")
        and isinstance(n.value, ast.Name)
        and n.value.id in ("np", "numpy")
        for n in ast.walk(tree))
    if not has_np_float and not has_np_cast:
        return None
    try:
        import numpy as np
        err = np.geterr()
    except Exception:
        return None
    # 'warn' is treated as observable regardless of warnings
    # filters: filter matching is per message-regex/module/line/
    # category, so a filter ignoring some *other* RuntimeWarning
    # does not make this one unobservable, and filters can change
    # between guard and call.  Matching them here was too broad
    # and swallowed real warnings; only errstate 'ignore' (the
    # NumPy-level policy) makes a category unobservable.
    active = set()
    for cat in ("over", "divide", "invalid", "under"):
        policy = err.get(cat, "ignore")
        if policy in ("raise", "call", "print", "log", "warn"):
            active.add(cat)
    if not active:
        return None

    INF = float("inf")
    # Float interval bounds (lo, hi); None = unknown/unbounded.
    def arg_bounds(a):
        if is_exact(type(a), (int, float, bool)):
            v = float(a)
            return (v, v) if v == v and abs(v) != INF else None
        if _is_numpy_scalar(a):
            v = float(a.item())
            return (v, v) if v == v and abs(v) != INF else None
        if _is_ndarray(a) and a.dtype.kind in "fiu":
            if not a.size:
                return (0.0, 0.0)
            lo, hi = float(a.min()), float(a.max())
            return (lo, hi) if lo == lo and hi == hi and \
                abs(lo) != INF and abs(hi) != INF else None
        if is_exact(type(a), (list, tuple)) and a and \
                element_types_subset(a, (int, float)):
            lo, hi = float(min(a)), float(max(a))
            return (lo, hi) if abs(lo) != INF and abs(hi) != INF \
                else None
        if type(a) is dict and a and \
                element_types_subset(a.values(), (int, float)):
            vals = list(a.values())
            return (float(min(vals)), float(max(vals)))
        return None

    env = {}
    for name, a in zip(params, args):
        env[name] = arg_bounds(a)
    for name, v in (globals_snapshot or {}).items():
        if is_exact(type(v), (int, float)):
            env[name] = (float(v), float(v))
    # Abstract memory: element bounds per container root.  The
    # initial argument bounds go stale the moment the function
    # writes an element (``a[0] = 1e308; return a[0] * a[0]``), so
    # every store joins its value bounds into the root's element
    # bounds (weak update: other elements keep their bounds), and
    # subscript reads consult memory, not the entry snapshot.
    # Aliases (``b = a``) share a root set; a store through any
    # alias invalidates/joins every aliased root.  Iteration to a
    # fixed point with widening-to-unknown covers stores in loops
    # whose values depend on the container itself.
    mem = {}
    for name, a in zip(params, args):
        if is_exact(type(a), (list, tuple, dict)) or _is_ndarray(a):
            mem[name] = arg_bounds(a)
    # Transitive may-alias sets from the shared analysis: a store
    # through ``d`` after ``c = a; d = c`` joins ``a``'s memory,
    # in any source order (the old walk-order union missed
    # chains whose links appeared out of order).
    aliases = _alias_sets(tree, list(mem))

    def join_bounds(x, y):
        if x is None or y is None:
            return None
        return (min(x[0], y[0]), max(x[1], y[1]))

    def root_names(node):
        root = node
        while isinstance(root, ast.Subscript):
            root = root.value
        if isinstance(root, ast.Name):
            return aliases.get(root.id, {root.id})
        return set()

    def mul_bounds(x, y):
        if x is None or y is None:
            return None
        vals = [x[0] * y[0], x[0] * y[1], x[1] * y[0], x[1] * y[1]]
        if any(v != v or abs(v) == INF for v in vals):
            return None
        return (min(vals), max(vals))

    def bounds(node, depth=0):
        if depth > 40:
            return None
        if isinstance(node, ast.Constant) and \
                is_exact(type(node.value), (int, float)):
            v = float(node.value)
            return (v, v)
        if isinstance(node, ast.Name):
            # Container names carry element bounds in abstract
            # memory (entry bounds joined with stores); scalar
            # names carry env bounds.
            if node.id in mem:
                return mem[node.id]
            return env.get(node.id)
        if isinstance(node, ast.Subscript):
            # Element read: abstract-memory bounds for the root
            # (entry bounds joined with every stored value), never
            # the stale entry snapshot alone.
            roots = root_names(node)
            if not roots:
                return None
            out = None
            for root in roots:
                b = mem.get(root, env.get(root))
                out = b if out is None else join_bounds(out, b)
                if out is None:
                    return None
            return out
        if isinstance(node, (ast.List, ast.Tuple)):
            out = (0.0, 0.0)
            for elt in node.elts:
                out = join_bounds(out, bounds(elt, depth + 1))
                if out is None:
                    return None
            return out
        if isinstance(node, ast.Dict):
            out = (0.0, 0.0)
            for val in node.values:
                out = join_bounds(out, bounds(val, depth + 1))
                if out is None:
                    return None
            return out
        if isinstance(node, ast.UnaryOp) and \
                isinstance(node.op, (ast.USub, ast.UAdd)):
            b = bounds(node.operand, depth + 1)
            return (-b[1], -b[0]) if b else None
        if isinstance(node, ast.BinOp):
            x = bounds(node.left, depth + 1)
            y = bounds(node.right, depth + 1)
            if x is None or y is None:
                return None
            if isinstance(node.op, ast.Add):
                return (x[0] + y[0], x[1] + y[1])
            if isinstance(node.op, ast.Sub):
                return (x[0] - y[1], x[1] - y[0])
            if isinstance(node.op, ast.Mult):
                return mul_bounds(x, y)
            if isinstance(node.op, ast.Div):
                if y[0] <= 0 <= y[1]:
                    return None
                return mul_bounds(x, (1.0 / y[1], 1.0 / y[0])
                                  if y[0] > 0 else
                                  (1.0 / y[1], 1.0 / y[0]))
            if isinstance(node.op, ast.Pow):
                if y[0] == y[1] and y[0] in (2.0, 3.0):
                    return mul_bounds(x, x) if y[0] == 2.0 else \
                        mul_bounds(mul_bounds(x, x), x)
                return None
            if isinstance(node.op, (ast.Mod, ast.FloorDiv)):
                if y[0] <= 0 <= y[1]:
                    return None
                m = max(abs(y[0]), abs(y[1]))
                return (-m, m)
            return None
        if isinstance(node, ast.Call) and \
                isinstance(node.func, ast.Name):
            name = node.func.id
            if name == "abs" and node.args:
                b = bounds(node.args[0], depth + 1)
                if b is None:
                    return None
                return (0.0, max(abs(b[0]), abs(b[1]))) if \
                    b[0] <= 0 <= b[1] else \
                    (min(abs(b[0]), abs(b[1])),
                     max(abs(b[0]), abs(b[1])))
            if name in ("min", "max") and len(node.args) > 1:
                bs = [bounds(a, depth + 1) for a in node.args]
                if any(b is None for b in bs):
                    return None
                if name == "min":
                    return (min(b[0] for b in bs),
                            min(b[1] for b in bs))
                return (max(b[0] for b in bs),
                        max(b[1] for b in bs))
            if name in ("float", "int") and node.args:
                return bounds(node.args[0], depth + 1)
            if name == "len":
                return (0.0, 1e9)
            return None
        if isinstance(node, ast.IfExp):
            x = bounds(node.body, depth + 1)
            y = bounds(node.orelse, depth + 1)
            if x is None or y is None:
                return None
            return (min(x[0], y[0]), max(x[1], y[1]))
        return None

    # Variable bounds to a fixed point; loop accumulators widen by
    # trip count when known, else become unknown.
    lengths = {name: _safe_len(a) for name, a in zip(params, args)}

    def trips(node):
        it = node.iter
        if isinstance(it, ast.Call) and isinstance(it.func, ast.Name) \
                and it.func.id in ("range", "prange"):
            if len(it.args) == 1:
                a0 = it.args[0]
                if isinstance(a0, ast.Constant) and \
                        type(a0.value) is int:
                    return max(0, a0.value)
                if isinstance(a0, ast.Call) and \
                        isinstance(a0.func, ast.Name) and \
                        a0.func.id == "len" and a0.args and \
                        isinstance(a0.args[0], ast.Name):
                    return lengths.get(a0.args[0].id)
            if len(it.args) >= 2 and all(
                    isinstance(a, ast.Constant) and
                    type(a.value) is int for a in it.args[:2]):
                return max(0, it.args[1].value - it.args[0].value)
            return None
        if isinstance(it, ast.Name):
            return lengths.get(it.id)
        if isinstance(it, ast.Call) and isinstance(it.func, ast.Name) \
                and it.func.id in ("enumerate", "zip") and it.args:
            inner = it.args[0]
            return lengths.get(inner.id) if \
                isinstance(inner, ast.Name) else None
        return None

    loop_mult = {}
    for node in ast.walk(tree):
        if isinstance(node, (ast.For, ast.While)):
            t = trips(node) if isinstance(node, ast.For) else None
            for sub in ast.walk(node):
                if isinstance(sub, ast.AugAssign) and \
                        isinstance(sub.target, ast.Name):
                    cur = loop_mult.get(sub.target.id, 1)
                    loop_mult[sub.target.id] = \
                        None if t is None or cur is None else cur * t
    env_base = dict(env)
    for _outer in range(5):
        env.clear()
        env.update(env_base)
        initial = {}
        for _ in range(6):
            changed = False
            for node in ast.walk(tree):
                targets = []
                if isinstance(node, ast.Assign):
                    targets = [t.id for t in node.targets
                               if isinstance(t, ast.Name)]
                    value = bounds(node.value)
                elif isinstance(node, ast.AugAssign) and \
                        isinstance(node.target, ast.Name):
                    targets = [node.target.id]
                    step = bounds(node.value)
                    cur = initial.get(node.target.id,
                                      env.get(node.target.id))
                    mult = loop_mult.get(node.target.id, 1)
                    if step is None or cur is None or mult is None:
                        value = None
                    elif isinstance(node.op, ast.Add):
                        lo = cur[0] + mult * min(step[0], 0.0) + \
                            (step[0] if step[0] > 0 else 0.0)
                        hi = cur[1] + mult * max(step[1], 0.0) + \
                            (step[1] if step[1] < 0 else 0.0)
                        # First iteration is included in mult trips;
                        # the expression above over-approximates safely
                        # for the common accumulator shape.
                        value = (min(cur[0], lo), max(cur[1], hi))
                    elif isinstance(node.op, ast.Sub):
                        value = (cur[0] - mult * max(step[1], 0.0),
                                 cur[1] - mult * min(step[0], 0.0))
                    elif isinstance(node.op, ast.Mult):
                        value = mul_bounds(cur, step) if mult == 1 else None
                    else:
                        value = None
                elif isinstance(node, ast.For) and \
                        isinstance(node.target, ast.Name):
                    targets = [node.target.id]
                    root = node.iter
                    value = (mem.get(root.id, env.get(root.id))
                             if isinstance(root, ast.Name) else None)
                    value = value if isinstance(root, ast.Name) \
                        else (0.0, float(trips(node) or 0)) \
                        if trips(node) is not None else None
                else:
                    continue
                if isinstance(node, ast.Assign):
                    for name in targets:
                        if value is not None:
                            old_i = initial.get(name)
                            initial[name] = value if old_i is None else (
                                min(old_i[0], value[0]),
                                max(old_i[1], value[1]))
                for name in targets:
                    old = env.get(name, "unset")
                    if old == "unset":
                        env[name] = value
                        changed = True
                    elif old is not None and value is not None:
                        joined = (min(old[0], value[0]),
                                  max(old[1], value[1]))
                        if joined != old:
                            # Widening beyond the initial bound more
                            # than once means growth we cannot bound.
                            env[name] = joined
                            changed = True
                    elif old is not None and value is None:
                        # Reassignment to an unboundable value: the
                        # entry bound is stale, params included.
                        env[name] = None
                        changed = True
            if not changed:
                break
        else:
            # No fixed point: bounds still growing, treat assigned
            # variables as unknown rather than trusting a partial bound.
            for node in ast.walk(tree):
                if isinstance(node, ast.Assign):
                    for t in node.targets:
                        if isinstance(t, ast.Name) and t.id not in params:
                            env[t.id] = None

        # Abstract-memory update: join every stored value into
        # its root's element bounds (weak update), through
        # aliases.  Stores whose value depends on the container
        # itself iterate to a fixed point; still growing after
        # the iteration cap widens to unknown.
        mem_before = dict(mem)
        for node in ast.walk(tree):
            stores = []
            if isinstance(node, ast.Assign):
                for t in node.targets:
                    if isinstance(t, ast.Subscript):
                        stores.append((root_names(t),
                                       bounds(node.value)))
                    elif isinstance(t, ast.Name) and isinstance(
                            node.value, (ast.List, ast.Tuple,
                                         ast.Dict)):
                        stores.append(({t.id}, bounds(node.value)))
            elif isinstance(node, ast.AnnAssign) and node.value:
                if isinstance(node.target, ast.Subscript):
                    stores.append((root_names(node.target),
                                   bounds(node.value)))
            elif isinstance(node, ast.AugAssign):
                if isinstance(node.target, ast.Subscript):
                    stores.append((root_names(node.target), bounds(
                        ast.BinOp(left=node.target, op=node.op,
                                  right=node.value))))
                elif isinstance(node.target, ast.Name) and \
                        node.target.id in mem:
                    stores.append(({node.target.id},
                                   bounds(node.value)))
            elif isinstance(node, ast.Call) and \
                    isinstance(node.func, ast.Attribute) and \
                    node.func.attr in _MUTATING_ATTRS:
                roots = root_names(node.func.value) \
                    if isinstance(node.func.value,
                                  (ast.Name, ast.Subscript)) else set()
                for arg in node.args:
                    stores.append((roots, bounds(arg)))
            for roots, stored in stores:
                for root in roots:
                    if root in mem or root in aliases:
                        mem[root] = join_bounds(
                            mem.get(root, (0.0, 0.0)), stored)
        if mem == mem_before:
            break
    else:
        for root in mem:
            if mem[root] != mem_before.get(root):
                mem[root] = None
        # Final env pass against widened memory.
        env.clear()
        env.update(env_base)
        initial = {}
        for _ in range(6):
            changed = False
            for node in ast.walk(tree):
                targets = []
                if isinstance(node, ast.Assign):
                    targets = [t.id for t in node.targets
                               if isinstance(t, ast.Name)]
                    value = bounds(node.value)
                elif isinstance(node, ast.AugAssign) and \
                        isinstance(node.target, ast.Name):
                    targets = [node.target.id]
                    step = bounds(node.value)
                    cur = initial.get(node.target.id,
                                      env.get(node.target.id))
                    mult = loop_mult.get(node.target.id, 1)
                    if step is None or cur is None or mult is None:
                        value = None
                    elif isinstance(node.op, ast.Add):
                        lo = cur[0] + mult * min(step[0], 0.0) + \
                            (step[0] if step[0] > 0 else 0.0)
                        hi = cur[1] + mult * max(step[1], 0.0) + \
                            (step[1] if step[1] < 0 else 0.0)
                        # First iteration is included in mult trips;
                        # the expression above over-approximates safely
                        # for the common accumulator shape.
                        value = (min(cur[0], lo), max(cur[1], hi))
                    elif isinstance(node.op, ast.Sub):
                        value = (cur[0] - mult * max(step[1], 0.0),
                                 cur[1] - mult * min(step[0], 0.0))
                    elif isinstance(node.op, ast.Mult):
                        value = mul_bounds(cur, step) if mult == 1 else None
                    else:
                        value = None
                elif isinstance(node, ast.For) and \
                        isinstance(node.target, ast.Name):
                    targets = [node.target.id]
                    root = node.iter
                    value = (mem.get(root.id, env.get(root.id))
                             if isinstance(root, ast.Name) else None)
                    value = value if isinstance(root, ast.Name) \
                        else (0.0, float(trips(node) or 0)) \
                        if trips(node) is not None else None
                else:
                    continue
                if isinstance(node, ast.Assign):
                    for name in targets:
                        if value is not None:
                            old_i = initial.get(name)
                            initial[name] = value if old_i is None else (
                                min(old_i[0], value[0]),
                                max(old_i[1], value[1]))
                for name in targets:
                    old = env.get(name, "unset")
                    if old == "unset":
                        env[name] = value
                        changed = True
                    elif old is not None and value is not None:
                        joined = (min(old[0], value[0]),
                                  max(old[1], value[1]))
                        if joined != old:
                            # Widening beyond the initial bound more
                            # than once means growth we cannot bound.
                            env[name] = joined
                            changed = True
                    elif old is not None and value is None:
                        # Reassignment to an unboundable value: the
                        # entry bound is stale, params included.
                        env[name] = None
                        changed = True
            if not changed:
                break
        else:
            # No fixed point: bounds still growing, treat assigned
            # variables as unknown rather than trusting a partial bound.
            for node in ast.walk(tree):
                if isinstance(node, ast.Assign):
                    for t in node.targets:
                        if isinstance(t, ast.Name) and t.id not in params:
                            env[t.id] = None

    # Conversion effects: a narrowing cast is an operation with
    # its own FP-exception semantics.  Storing a float64 into a
    # float32/float16 array (or an explicit np.float32(x) cast)
    # warns 'overflow encountered in cast' under over='warn' --
    # and partial mutation before a warning-as-error must stay
    # visible -- but Numba's silent conversion swallows it.
    # The arithmetic check below never saw stores, so
    # ``a[0] = 1e300`` into float32 proved "safe" and lost the
    # warning.  Decline unless interval bounds prove the stored
    # value fits the destination dtype; the CPython fallback
    # then reproduces warning/exception and partial mutation
    # exactly once.  Same for float stores outside an integer
    # dtype's range (NumPy raises/warns, Numba truncates).
    _FMAX = {"float16": 65504.0, "float32": 3.4028234663852886e38}
    _FMIN_NORMAL = {"float16": 6.103515625e-05,
                    "float32": 1.1754943508222875e-38}
    param_dtype = {name: a.dtype for name, a in zip(params, args)
                   if _is_ndarray(a)}

    def conversion_reason(dtype_name, value_node):
        b = bounds(value_node)
        if dtype_name in _FMAX:
            if "over" in active and (b is None or
                                     max(abs(b[0]), abs(b[1]))
                                     > _FMAX[dtype_name]):
                return ("numba engine declined: narrowing float "
                        f"cast to {dtype_name} overflow warning "
                        "semantics cannot be preserved")
            if "under" in active and b != (0.0, 0.0) and (
                    b is None or
                    (b[0] < _FMIN_NORMAL[dtype_name]
                     and b[1] > -_FMIN_NORMAL[dtype_name]
                     and not (b[0] >= _FMIN_NORMAL[dtype_name]
                              or b[1] <= -_FMIN_NORMAL[dtype_name]))):
                return ("numba engine declined: narrowing float "
                        f"cast to {dtype_name} underflow warning "
                        "semantics cannot be preserved")
        return None

    for node in ast.walk(tree):
        stores = []
        if isinstance(node, ast.Assign):
            for t in node.targets:
                if isinstance(t, ast.Subscript):
                    stores.append((t, node.value))
        elif isinstance(node, ast.AnnAssign) and node.value:
            if isinstance(node.target, ast.Subscript):
                stores.append((node.target, node.value))
        elif isinstance(node, ast.AugAssign) and \
                isinstance(node.target, ast.Subscript):
            stores.append((node.target, ast.BinOp(
                left=node.target, op=node.op, right=node.value)))
        for target, value_node in stores:
            for root in root_names(target):
                dt = param_dtype.get(root)
                if dt is None:
                    continue
                reason = conversion_reason(dt.name, value_node)
                if reason:
                    return reason
                if dt.kind in "iu":
                    b = bounds(value_node)
                    info = None
                    try:
                        import numpy as _np
                        info = _np.iinfo(dt)
                    except Exception:
                        pass
                    if info is not None and (b is None or
                                             b[0] < info.min or
                                             b[1] > info.max):
                        return ("numba engine declined: store "
                                f"outside {dt.name} range "
                                "conversion semantics cannot be "
                                "preserved")
        if isinstance(node, ast.Call) and \
                isinstance(node.func, ast.Attribute) and \
                node.func.attr in ("float32", "float16") and \
                isinstance(node.func.value, ast.Name) and \
                node.func.value.id in ("np", "numpy") and node.args:
            reason = conversion_reason(node.func.attr, node.args[0])
            if reason:
                return reason

    LIMIT = 1e308
    for node in ast.walk(tree):
        op = None
        left = right = None
        if isinstance(node, ast.BinOp) and isinstance(
                node.op, (ast.Add, ast.Sub, ast.Mult, ast.Div,
                          ast.FloorDiv, ast.Mod, ast.Pow)):
            op, left, right = node.op, node.left, node.right
        elif isinstance(node, ast.AugAssign) and isinstance(
                node.op, (ast.Add, ast.Sub, ast.Mult, ast.Div,
                          ast.FloorDiv, ast.Mod, ast.Pow)):
            op, left, right = node.op, node.target, node.value
        elif isinstance(node, ast.Call) and \
                isinstance(node.func, ast.Attribute) and \
                isinstance(node.func.value, ast.Name) and \
                node.func.value.id in ("math", "np", "numpy"):
            # Transcendentals can raise invalid/overflow warnings
            # on NumPy scalars; not proven here.
            return ("numba engine declined: float warning semantics "
                    f"({sorted(active)[0]} policy) cannot be "
                    "preserved for this operation")
        else:
            continue
        x, y = bounds(left), bounds(right)
        result = bounds(ast.BinOp(left=left, op=op, right=right))
        if isinstance(op, (ast.Div, ast.FloorDiv, ast.Mod)) and \
                "divide" in active:
            if y is None or y[0] <= 0 <= y[1]:
                return ("numba engine declined: float divide-by-zero "
                        "warning semantics cannot be preserved")
        if "invalid" in active:
            if x is None or y is None:
                return ("numba engine declined: float invalid-"
                        "operation warning semantics cannot be "
                        "preserved")
            if isinstance(op, ast.Pow) and x[0] < 0 and \
                    not (y[0] == y[1] and y[0] == int(y[0])):
                return ("numba engine declined: float invalid-"
                        "operation warning semantics cannot be "
                        "preserved")
        if "over" in active:
            if result is None or max(abs(result[0]),
                                     abs(result[1])) > LIMIT:
                return ("numba engine declined: float overflow "
                        "warning semantics cannot be preserved")
        if "under" in active and isinstance(
                op, (ast.Mult, ast.Div, ast.Pow)):
            exact_zero = (x is not None and x == (0.0, 0.0)) or \
                (y is not None and y == (0.0, 0.0)
                 and isinstance(op, ast.Mult))
            if not exact_zero and (result is None or
                                   min(abs(result[0]),
                                       abs(result[1])) < 1e-300):
                return ("numba engine declined: float underflow "
                        "warning semantics cannot be preserved")
    return None


def _identity_result_compatible(result, arg):
    """True if a Numba result could be the converted ``arg`` itself.

    Converted containers come back as ndarray/typed List/Dict and
    NumPy scalars as their Python item, so kind compatibility is
    not exact type equality -- but a None/scalar result for a
    container parameter (or vice versa) cannot be identity.
    """
    if arg is None:
        return result is None
    if result is None:
        return False
    if type(arg) is list:
        return _is_ndarray(result) or _is_typed_list(result) or \
            type(result) is list
    if type(arg) is dict:
        return _is_typed_dict(result) or type(result) is dict
    if _is_ndarray(arg):
        return _is_ndarray(result)
    if _is_numpy_scalar(arg):
        return is_exact(type(result), (bool, int, float, str, bytes))
    if type(arg) is tuple:
        return type(result) is tuple
    return type(result) is type(arg)


# ---------------------------------------------------------------------------
# Engine
# ---------------------------------------------------------------------------

class NumbaEngine:
    """Numba dispatcher(s) + semantic compatibility layer."""

    def __init__(self, func, *, fastmath=False, parallel=False,
                 tree=None, params=None):
        numba = _load_numba()
        if numba is None:
            raise ImportError("numba is not installed")
        self._func = func
        self._fastmath = fastmath
        self._parallel = parallel
        if tree is None:
            try:
                src = textwrap.dedent(inspect.getsource(func))
                tree = next(n for n in ast.walk(ast.parse(src))
                            if isinstance(n, ast.FunctionDef))
            except Exception:
                tree = None
        if tree is not None:
            # Analyse the body only: the decorator expression
            # (@cp.jit(engine=...)) and default expressions are not
            # part of the function Numba compiles, and screening
            # them declined every decorator-form function.
            tree = copy.deepcopy(tree)
            tree.decorator_list = []
            tree.args.defaults = []
            tree.args.kw_defaults = [None] * len(tree.args.kwonlyargs)
        self._tree = tree
        if params is None and tree is not None:
            params = [a.arg for a in tree.args.posonlyargs + tree.args.args]
        self._params = params or []
        self._analysis = _analyze(func, tree, self._params)
        try:
            self._return_provenance = _return_provenance(
                tree, self._params)
        except Exception:
            self._return_provenance = frozenset({("unknown",)})
        self._has_np_ref = tree is not None and any(
            isinstance(n, ast.Attribute)
            and isinstance(n.value, ast.Name)
            and n.value.id in ("np", "numpy") for n in ast.walk(tree))
        self._dispatchers = {}   # globals snapshot -> dispatcher
        self._verified = set()   # (spec key, globals snapshot)
        self._declined = {}      # spec key -> permanent reason
        self._kind_cache = {}    # arg-kind signature -> guard verdict

    # -- keys / guards --------------------------------------------------
    def _globals_snapshot(self):
        globs = getattr(self._func, "__globals__", {}) or {}
        snap = []
        for name in self._analysis.globals_used:
            val = globs.get(name)
            if not is_exact(type(val), (int, float, bool)):
                return None
            snap.append((name, val))
        return tuple(snap)

    def _spec_key(self, args, descriptors=None):
        # Validated descriptors (trusted classifier) are computed
        # once per call and reused by the guard and spec key, so
        # classification/attribute inspection never repeats.
        if descriptors is None:
            descriptors = tuple(_trust_classify(a) for a in args)
        parts = []
        for a, desc in zip(args, descriptors):
            t = type(a)
            if t is bool:
                parts.append(("bool",))
            elif t is int:
                parts.append(("int", a.bit_length() // 16))
            elif t is float:
                parts.append(("float",))
            elif t is str:
                parts.append(("str", len(a).bit_length()))
            elif t is list:
                et = _type_tag(type(a[0])) if a else "empty"
                parts.append(("list", et, len(a).bit_length()))
            elif t is dict:
                kinds = _dict_kinds(a)
                parts.append(("dict", kinds, len(a).bit_length()))
            elif desc[0] == "numpy_scalar":
                parts.append(("numpy_scalar", desc[1]))
            elif desc[0] == "ndarray":
                parts.append(("ndarray", desc[1], desc[3], desc[5],
                              tuple(n.bit_length() for n in desc[4]),
                              desc[6]))
            else:
                parts.append((_type_tag(t),))
        return tuple(parts)

    def _validated_descriptors(self, args):
        """Trusted descriptors + validated homogeneity facts.

        Computed once per call and reused by the spec key, guard
        eligibility and conversion, so a 200k-element list is
        identity-scanned once, not once per subsystem.
        Returns tuple of (descriptor, homog_type_id|None).
        """
        out = []
        for a in args:
            desc = _trust_classify(a)
            homog = None
            if desc[0] in ("list", "tuple") and a:
                t0 = type(a[0])
                if homogeneous_exact(a, t0):
                    homog = id(t0)
            out.append((desc, homog))
        return tuple(out)

    def precheck(self, args):
        """Guard + spec key once; try_call reuses the verdict
        instead of re-running every guard (needs_verification and
        try_call previously each ran the full guard)."""
        snap = self._globals_snapshot()
        validated = self._validated_descriptors(args)
        descriptors = tuple(d for d, _h in validated)
        reason, plan, return_spec = self._guard(
            args, snap, descriptors, validated)
        key = self._spec_key(args, descriptors)
        return {"snap": snap, "validated": validated,
                "descriptors": descriptors, "reason": reason,
                "plan": plan, "return_spec": return_spec,
                "key": key,
                "needs_verification": not reason and
                (key, snap, plan) not in self._verified}

    def needs_verification(self, args):
        return self.precheck(args)["needs_verification"]

    def _dispatcher(self, snap, plan=()):
        key = (snap, plan)
        if key not in self._dispatchers:
            numba = _load_numba()
            func = self._guarded_func(plan) if plan else self._func
            self._dispatchers[key] = numba.njit(
                fastmath=self._fastmath, parallel=self._parallel,
                boundscheck=True, cache=False)(func)
        return self._dispatchers[key]

    def _guarded_func(self, plan):
        """Copy of the function with iteration-top overflow guards.

        Decorators/annotations/default expressions are stripped (so
        nothing user-defined is re-evaluated); defaults are restored
        as objects.  Globals are a snapshot copy, so the dispatcher's
        frozen globals match the specialisation key.
        """
        tree = copy.deepcopy(self._tree)
        tree.decorator_list = []
        tree.returns = None
        for arg in tree.args.posonlyargs + tree.args.args + \
                tree.args.kwonlyargs:
            arg.annotation = None
        if tree.args.vararg:
            tree.args.vararg.annotation = None
        if tree.args.kwarg:
            tree.args.kwarg.annotation = None
        tree.args.defaults = []
        tree.args.kw_defaults = [None] * len(tree.args.kwonlyargs)
        guards = {(line, col): (vars_, threshold)
                  for line, col, vars_, threshold in plan}
        for node in ast.walk(tree):
            if isinstance(node, ast.While) and \
                    (node.lineno, node.col_offset) in guards:
                vars_, threshold = guards[(node.lineno,
                                           node.col_offset)]
                tests = []
                for name in vars_:
                    tests.append(ast.Compare(
                        left=ast.Name(id=name, ctx=ast.Load()),
                        ops=[ast.Gt()],
                        comparators=[ast.Constant(value=threshold)]))
                    tests.append(ast.Compare(
                        left=ast.Name(id=name, ctx=ast.Load()),
                        ops=[ast.Lt()],
                        comparators=[ast.Constant(value=-threshold)]))
                guard = ast.If(
                    test=ast.BoolOp(op=ast.Or(), values=tests),
                    body=[ast.Raise(
                        exc=ast.Call(
                            func=ast.Name(id="OverflowError",
                                          ctx=ast.Load()),
                            args=[ast.Constant(
                                value="copperhead numba overflow guard")],
                            keywords=[]),
                        cause=None)],
                    orelse=[])
                node.body.insert(0, guard)
        module = ast.Module(body=[tree], type_ignores=[])
        ast.fix_missing_locations(module)
        namespace = dict(getattr(self._func, "__globals__", {}) or {})
        exec(compile(module, "<copperhead-numba-guard>", "exec"),
             namespace)
        func = namespace[tree.name]
        func.__defaults__ = getattr(self._func, "__defaults__", None)
        func.__kwdefaults__ = getattr(self._func, "__kwdefaults__",
                                      None)
        return func

    def _guard(self, args, snap, descriptors=None, validated=None):
        """Per-call semantic guard.

        Returns (decline reason, guard plan, return spec): the plan
        is the while-loop overflow-guard plan, the spec is the
        dtype guard's exact return-type reconstruction.
        """
        if self._analysis.reason:
            return self._analysis.reason, (), None
        # Direct-param provenance is allowed through the guard:
        # _verify compares the full outcome identity graph
        # against CPython and declines if the native result is
        # not the argument object (min/max selection, stale
        # alias), while a true identity return is mapped back
        # to the caller's object.  Stored-element/shared/nested
        # identity declines here, before any native run.
        identity = _identity_risk(
            self._return_provenance, args,
            allow_direct_param=True)
        if identity:
            return f"numba engine declined: {identity}", (), None
        # Rebound mutable parameter: the binding no longer denotes
        # its argument root, so root-keyed guards cannot be
        # trusted for it.  Decline this call; Rust/CPython apply
        # the mutation to the right caller container exactly once.
        # Scalar rebinding (``n = n + 1`` beside a container
        # mutation) stays eligible: neither the argument nor any
        # assigned source can be a mutable container.
        if self._analysis.rebound_params and \
                self._analysis.has_container_mutation:
            if descriptors is None:
                descriptors = tuple(_trust_classify(a) for a in args)

            def arg_mutable(i):
                return i < len(descriptors) and descriptors[i][0] in \
                    ("list", "dict", "ndarray")

            _ever = _ever_alias_map(self._tree, self._params)

            def may_mutable(node, depth=0):
                if node is None or depth > 8:
                    return True
                if isinstance(node, ast.Name):
                    if node.id in self._params:
                        return arg_mutable(
                            self._params.index(node.id))
                    # Local: mutable only if it may alias a mutable
                    # parameter (ever-alias superset).
                    return any(arg_mutable(i)
                               for i in _ever.get(node.id, ()))
                if isinstance(node, ast.Constant):
                    return False
                if isinstance(node, (ast.List, ast.Dict, ast.Set,
                                     ast.Subscript)):
                    return True
                if isinstance(node, ast.Call):
                    f = node.func
                    if isinstance(f, ast.Name) and f.id in (
                            "len", "abs", "int", "float", "bool",
                            "ord", "round"):
                        return False
                    return True
                if isinstance(node, ast.BinOp):
                    return may_mutable(node.left, depth + 1) or \
                        may_mutable(node.right, depth + 1)
                if isinstance(node, ast.IfExp):
                    return may_mutable(node.body, depth + 1) or \
                        may_mutable(node.orelse, depth + 1)
                if isinstance(node, ast.BoolOp):
                    return any(may_mutable(v, depth + 1)
                               for v in node.values)
                if isinstance(node, (ast.Compare, ast.UnaryOp)):
                    return False
                return True

            for idx, sources in \
                    self._analysis.rebound_params.items():
                if arg_mutable(idx) or any(
                        may_mutable(s) for s in sources):
                    return ("numba engine declined: parameter "
                            f"{self._params[idx]} is rebound and the "
                            "function mutates a container; binding "
                            "no longer denotes its argument root"), \
                        (), None
        if snap is None:
            return "numba engine declined: guarded global changed type", (), None
        # Trusted classification first: exact type identity before
        # any attribute access.  Object-bearing dtypes (structured
        # hasobject included, not just kind 'O') and zero-dim
        # ndarrays decline rank-/dtype-aware instead of crashing
        # len()-based analyses or copying Python objects.
        if descriptors is None:
            descriptors = tuple(_trust_classify(a) for a in args)
        for desc in descriptors:
            if desc[0] == "ndarray" and desc[7]:
                return ("numba engine declined: object-bearing dtype "
                        "(hasobject) semantics cannot be preserved"), (), None
            if desc[0] == "ndarray" and desc[3] == 0:
                return ("numba engine declined: zero-dim ndarray "
                        "rank semantics cannot be preserved"), (), None
            if desc[0] == "numpy_scalar" and desc[3]:
                return ("numba engine declined: object-bearing NumPy "
                        "scalar semantics cannot be preserved"), (), None
        # Eligibility gate before analyses that assume homogeneous
        # exact containers: unsupported objects and containers
        # holding them decline here, so interval/kind/dtype
        # analysis never compares, hashes or inspects user objects.
        _scalar_types = (bool, int, float, str, bytes, type(None))
        for idx, (a, desc) in enumerate(zip(args, descriptors)):
            kind = desc[0]
            homog = validated[idx][1] if validated else None
            if homog is not None and homog in \
                    {id(t) for t in _scalar_types}:
                continue
            if kind in ("bool", "int", "float", "str", "bytes",
                        "none", "ndarray", "numpy_scalar"):
                continue
            if kind in ("list", "tuple") and \
                    element_types_subset(a, _scalar_types):
                continue
            if kind == "dict" and \
                    element_types_subset(a, _scalar_types) and \
                    element_types_subset(a.values(), _scalar_types):
                continue
            return ("numba engine declined: unsupported argument "
                    f"type {_type_tag(type(a))}"), (), None
        # NumPy errstate: under over/divide/invalid/under='raise',
        # CPython raises FloatingPointError where Numba would
        # silently produce the wrapped/inf/NaN result.  Decline so
        # the fallback reproduces the exact exception (and leaves
        # containers untouched).  Only checked when NumPy is
        # involved, so pure-Python kernels pay nothing.
        if self._has_np_ref or any(
                _is_ndarray(a) or _is_numpy_scalar(a) for a in args):
            try:
                import numpy as np
                err = np.geterr()
            except Exception:
                err = {}
            raised = [k for k in ("over", "divide", "invalid",
                                  "under") if err.get(k) == "raise"]
            if raised:
                return ("numba engine declined: numpy errstate "
                        f"{raised[0]}='raise' semantics cannot be "
                        "preserved"), (), None
            # warn/call/print/log policies are observable too:
            # native float ops must be proven exception-free for
            # these arguments or decline (see _float_warning_guard).
            fw = _float_warning_guard(
                self._tree, self._params, args, dict(snap))
            if fw:
                return fw, (), None
        containers = [a for a in args
                      if is_exact(type(a), (list, dict)) or _is_ndarray(a)]
        if len({id(c) for c in containers}) != len(containers):
            return ("numba engine declined: same container passed twice "
                    "(aliasing)"), (), None
        # Distinct ndarray objects can share memory (views).  Copies
        # would lose the aliasing relationship and copy-back would
        # overwrite mutations made through the other view, so any
        # pair that may share memory declines.  This also covers a
        # returned parameter overlapping another argument.
        arrays = [(i, a) for i, a in enumerate(args) if _is_ndarray(a)]
        if arrays:
            import numpy as np
            for pos, (i, a) in enumerate(arrays):
                if dtype_hasobject(a.dtype):
                    return ("numba engine declined: object-bearing "
                            "dtype (hasobject) semantics cannot be "
                            "preserved"), (), None
                # Self-overlapping elements (stride 0 / sub-itemsize
                # strides): a materialised copy cannot reproduce
                # sequential aliased writes.
                for dim, stride in zip(a.shape, a.strides):
                    if dim > 1 and abs(stride) < a.itemsize:
                        return ("numba engine declined: ndarray "
                                "elements overlap themselves "
                                "(strided aliasing)"), (), None
                # Multidimensional self-overlap: strides (8, 8) on
                # a 2x2 int64 view make a[0,1] and a[1,0] the same
                # cell.  A materialised copy cannot reproduce
                # sequential aliased writes, so a mutated parameter
                # needs a provably disjoint layout.
                if i in self._analysis.mutates_params and \
                        not _layout_provably_disjoint(a):
                    return ("numba engine declined: ndarray layout "
                            "cannot be proven non-overlapping "
                            "(self-overlapping strided view)"), (), None
                if not a.flags["WRITEABLE"] and \
                        i in self._analysis.mutates_params:
                    return ("numba engine declined: function mutates "
                            "a read-only ndarray; fallback raises "
                            "the genuine ValueError"), (), None
                for _j, b in arrays[pos + 1:]:
                    if np.may_share_memory(a, b):
                        return ("numba engine declined: ndarray "
                                "arguments may share memory "
                                "(overlapping views)"), (), None
        # Type preservation: element/variable/return kinds.  The
        # verdict depends only on argument kinds, so cache it --
        # the AST walk must not tax every call.
        def signature_part(a):
            # Cheap first-element kinds: a mixed container declines
            # at conversion regardless of the cached kind verdict.
            if type(a) is list:
                return ("list", _scalar_kind(a[0]) if a else None)
            if type(a) is tuple:
                return ("tuple", _scalar_kind(a[0]) if a else None)
            if type(a) is dict:
                if not a:
                    return ("dict", None, None)
                k, v = next(iter(a.items()))
                return ("dict", _scalar_kind(k), _scalar_kind(v))
            if _is_ndarray(a):
                return _arg_container(a)
            return ("scalar", _type_tag(type(a)))

        signature = tuple(signature_part(a) for a in args) + \
            (tuple((n, _type_tag(type(v))) for n, v in snap),)
        if signature not in self._kind_cache:
            self._kind_cache[signature] = _kind_guard(
                self._tree, self._params, args, dict(snap))
        reason = self._kind_cache[signature]
        if reason:
            return reason, (), None
        # Integer overflow interval analysis on actual values.
        iv = _Interval(self._tree, self._params, args, dict(snap))
        if not iv.run():
            return ("numba engine declined: integer overflow cannot be "
                    "proven safe for these arguments"), (), None
        # NumPy dtype semantics: narrow/float32 arithmetic only when
        # proven wrap/precision-equivalent; exact return type.
        reason, return_spec = _dtype_guard(
            self._tree, self._params, args, dict(snap),
            iv.node_intervals, has_np_ref=self._has_np_ref)
        if reason:
            return reason, (), None
        return None, tuple(iv.guards), return_spec

    # -- transactional call ---------------------------------------------
    def _run_converted(self, dispatcher, args, validated=None):
        """Run Numba on copies. Returns (result, converted_copies)."""
        converted = []
        for idx, a in enumerate(args):
            homog = validated[idx][1] if validated else None
            c, ok = _to_numba_arg(a, homog)
            if not ok:
                raise _Decline(
                    "numba engine: unsupported argument type "
                    f"{_type_tag(type(a))}")
            converted.append(c)
        result = dispatcher(*converted)
        return result, converted

    def _map_result(self, result, args, converted, return_spec=None):
        """Map a Numba result back, preserving parameter identity
        and reconstructing exact NumPy scalar return types.

        Identity mapping only when the analysis proved every path
        returns that parameter (unambiguous alias / never-rebound
        parameter, no fallthrough) *and* the actual result kind
        is compatible with it -- a ``None`` fallthrough result or
        a scalar result for a container parameter is a value
        return, never the stale argument.  Verification compares
        the mapped result against CPython's actual result, so a
        misclassification declines instead of being masked here.
        """
        if self._analysis.returns_param is not None:
            arg = args[self._analysis.returns_param]
            if _identity_result_compatible(result, arg):
                return arg
        for i, c in enumerate(converted):
            # Identity mapping only for containers: a scalar result
            # can be identical to a converted scalar argument by
            # coincidence (small-int caching: result -1 `is` the
            # argument -1), which must not bypass return-type
            # reconstruction.
            if result is c and (_is_ndarray(c) or _is_typed_list(c)
                                or _is_typed_dict(c)):
                return args[i]
        return _apply_return_spec(result, return_spec)

    def _copy_back(self, args, converted):
        """Copy mutations back exactly once; decline reason or None.

        Preflight first: if any read-only ndarray actually changed
        (a mutation path the static screen could not see), decline
        before touching any original, so the CPython fallback
        applies the function -- including its genuine ValueError --
        exactly once.  A read-only array that was only read needs
        no copy-back at all.
        """
        for a, c in zip(args, converted):
            if _is_ndarray(a) and _is_ndarray(c) and \
                    not a.flags["WRITEABLE"] and \
                    not _values_match(a, c):
                return ("numba engine declined: function mutates a "
                        "read-only ndarray; fallback raises the "
                        "genuine ValueError")
        for i, (a, c) in enumerate(zip(args, converted)):
            if i not in self._analysis.mutates_params:
                # The function cannot mutate this parameter (directly
                # or through an alias): no copy-back needed, which
                # also keeps read-only arrays and large read-only
                # lists free of pointless copying.
                continue
            if type(a) is list and (_is_ndarray(c) or
                                    _is_typed_list(c)):
                new_vals = c.tolist() if _is_ndarray(c) else list(c)
                # Reuse stored element objects whose exact value
                # survives, so element identity (a[0] is x) is
                # not silently replaced by an equal reconstruction.
                pool = {}
                for old in a:
                    pool.setdefault(
                        (type(old), repr(old)), []).append(old)
                restored = []
                for v in new_vals:
                    bucket = pool.get((type(v), repr(v)))
                    if bucket and _values_match(bucket[0], v):
                        restored.append(bucket.pop(0))
                    else:
                        restored.append(v)
                a[:] = restored
            elif type(a) is dict and _is_typed_dict(c):
                # Preserve caller identity and the converted dict's
                # actual insertion order: delete+reinsert moves a
                # key to the end in CPython, and the typed Dict
                # records exactly that order.  Reuse original key
                # objects (and unchanged value objects) so key /
                # value identity survives copy-back.
                old_keys = {(type(k), repr(k)): k for k in a}
                old_vals = {(type(k), repr(k)): v
                            for k, v in a.items()}
                new = {}
                for k, v in dict(c).items():
                    key = old_keys.get((type(k), repr(k)), k)
                    old_v = old_vals.get((type(k), repr(k)))
                    if old_v is not None and \
                            type(old_v) is type(v) and \
                            _values_match(old_v, v):
                        v = old_v
                    new[key] = v
                a.clear()
                a.update(new)
            elif _is_ndarray(a) and _is_ndarray(c):
                if a.flags["WRITEABLE"]:
                    a[:] = c
                # Read-only and unchanged (preflight): nothing to do.
        return None

    def _mutated_match(self, expected_args, converted):
        for exp, c in zip(expected_args, converted):
            if type(exp) is dict:
                if not _values_match(exp, c):
                    return False
            elif type(exp) is list and _is_typed_list(c):
                if not _values_match(exp, list(c)):
                    return False
            elif type(exp) is list:
                if not _values_match(exp, c.tolist()):
                    return False
            elif _is_ndarray(exp):
                if not _values_match(exp, c):
                    return False
        return True

    def try_call(self, args, py_func, probe_variants=(),
                 precheck=None):
        """Call via Numba transactionally; return (ok, value_or_reason).

        Originals are mutated (copy-back) only after a verified
        successful run, exactly once.  Declines leave originals
        untouched so the caller's CPython/Rust fallback applies the
        function's effects exactly once.
        """
        if precheck is None:
            precheck = self.precheck(args)
        snap = precheck["snap"]
        validated = precheck["validated"]
        key = precheck["key"]
        if key in self._declined:
            return False, self._declined[key]
        reason = precheck["reason"]
        plan = precheck["plan"]
        return_spec = precheck["return_spec"]
        if reason:
            return False, reason
        dispatcher = self._dispatcher(snap, plan)
        vkey = (key, snap, plan)
        try:
            result, converted = self._run_converted(
                dispatcher, args, validated)
        except _Decline as e:
            return False, str(e)
        except Exception as e:
            # Compile errors are permanent for this specialisation;
            # runtime errors (bounds, div-zero) decline this call only
            # so CPython raises the genuine exception.
            msg = f"numba engine declined: {type(e).__name__}: {e}"
            if type(e).__name__ in ("TypingError", "LoweringError",
                                    "UnsupportedError", "NotImplementedError"):
                self._declined[key] = msg
            return False, msg
        if vkey not in self._verified:
            verdict = self._verify(dispatcher, args, converted, result,
                                   py_func, probe_variants, snap, plan,
                                   return_spec)
            if verdict is not None:
                self._declined[key] = verdict
                return False, verdict
            self._verified.add(vkey)
        decline = self._copy_back(args, converted)
        if decline:
            return False, decline
        return True, self._map_result(result, args, converted,
                                      return_spec)

    def _verify(self, dispatcher, args, converted, result, py_func,
                probe_variants, snap, plan=(), return_spec=None):
        """Differential verification on copies; reason or None.

        Probe variants are synthesised inputs: for while-loop
        functions a variant can be non-terminating even when the
        real call terminates (Collatz probes 0 / -1).  Variants that
        change an int argument's sign, zero it, or grow it are
        skipped for while functions, and every verification case
        runs with a timeout -- a timed-out variant is skipped, a
        timed-out main case declines (CPython fallback then has
        exactly CPython's behaviour).
        """
        import threading
        has_while = self._tree is not None and any(
            isinstance(n, ast.While) for n in ast.walk(self._tree))
        cases = [(args, converted, result, True, return_spec)]
        for variant in probe_variants:
            if has_while and any(
                    type(a) is int and type(v) is int and
                    (v == 0 and a != 0 or (v < 0) != (a < 0)
                     or abs(v) > abs(a))
                    for a, v in zip(args, variant)):
                continue
            vreason, vplan, vspec = self._guard(variant, snap)
            if vreason or vplan != plan:
                # Variant needs a different guard plan than the
                # dispatcher under test; skipping is safe.
                continue
            outcome = {}

            def run_variant(variant=variant, outcome=outcome):
                try:
                    outcome["value"] = self._run_converted(
                        dispatcher, variant)
                except Exception as e:
                    outcome["error"] = e

            thread = threading.Thread(target=run_variant, daemon=True)
            thread.start()
            thread.join(5.0)
            if thread.is_alive() or "value" not in outcome:
                continue
            vresult, vconverted = outcome["value"]
            cases.append((variant, vconverted, vresult, False, vspec))
        for case_args, case_converted, case_result, is_main, \
                case_spec in cases:
            py_args = copy.deepcopy(list(case_args))
            outcome = {}

            def run_py(py_args=py_args, outcome=outcome):
                # Record warnings: verification runs on copies and
                # must not duplicate a warning the real call emits
                # once, but a CPython warning the native candidate
                # cannot reproduce is a semantic mismatch.
                import warnings as _warnings
                try:
                    with _warnings.catch_warnings(
                            record=True) as caught:
                        _warnings.simplefilter("always")
                        outcome["value"] = py_func(*py_args)
                    # Category identity, not __name__: distinct
                    # same-named warning classes are different
                    # semantics, and reading __name__ off a user
                    # warning class can run metaclass code.
                    outcome["warnings"] = tuple(
                        (w.category, type(w.message),
                         str(w.message)) for w in caught)
                except Exception as e:
                    outcome["error"] = e

            thread = threading.Thread(target=run_py, daemon=True)
            thread.start()
            thread.join(5.0)
            if thread.is_alive():
                if is_main:
                    return ("numba engine declined: CPython verification "
                            "timed out; fallback preserves semantics")
                continue
            if "error" in outcome:
                return ("numba engine declined: CPython raises on "
                        "verification input; fallback preserves exception")
            if outcome.get("warnings"):
                return ("numba engine declined: CPython emits "
                        f"{outcome['warnings'][0][0]} on verification "
                        "input; native warning semantics cannot be "
                        "proven equivalent")
            expected = outcome["value"]
            # Post-execution state as the *caller* would see it:
            # simulate copy-back onto fresh copies of the original
            # arguments first, then map the result against those
            # simulated caller objects.  Comparing converted copies
            # alone missed the rebound parameter bug -- the
            # converted ``b`` held the mutation, but copy-back
            # never wrote it to the caller's ``b``.  Mapping
            # against the pre-copy-back originals would likewise
            # compare a mutated identity return against its stale
            # contents.
            simulated = copy.deepcopy(list(case_args))
            decline = self._copy_back(simulated, case_converted)
            if decline:
                return decline
            got = self._map_result(case_result, simulated,
                                   case_converted, case_spec)
            # Compare CPython's *actual* result -- value and exact
            # type -- never a presumed identity return.  Substituting
            # ``py_args[returns_param]`` for ``expected`` hid the
            # stale-alias bug (``c = a; c += 1; d = c; return d``
            # verified as returning ``a`` because both sides were
            # replaced by the argument).  The identity relation
            # must match too: ``expected is py_args[i]`` exactly
            # where ``got is simulated[i]``, so an equal-valued
            # non-identity return (or a stale identity return of
            # an equal value) declines instead of passing.
            from .autotuner import _outcome_match
            # Container identity graph + root identity strict;
            # scalar identity is guard-declined by provenance
            # (stored element / shared / nested) or root-checked
            # here, while dict-key objects reconstructed by
            # copy-back are not identity-mapped to arguments.
            if not _outcome_match(expected, py_args, got, simulated,
                                  scalar_identity=False):
                return ("numba engine declined: result/state/identity "
                        "differs from CPython "
                        f"({got!r} != {expected!r})")
            if not self._mutated_match(py_args, case_converted):
                return ("numba engine declined: container mutation "
                        "differs from CPython")
            for exp, sim in zip(py_args, simulated):
                if (type(exp) is list or type(exp) is dict or
                        _is_ndarray(exp)) and \
                        not _values_match(exp, sim):
                    return ("numba engine declined: post-copy-back "
                            "container state differs from CPython")
        return None


class _Decline(Exception):
    pass
