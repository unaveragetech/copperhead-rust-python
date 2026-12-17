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

``fastmath`` stays off unless the caller explicitly granted float
reassociation / approximate math.  Numba remains optional: absence
degrades gracefully to Rust/CPython.
"""

import ast
import copy
import inspect
import textwrap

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
    return type(a).__module__ == "numpy" and type(a).__name__ == "ndarray"


def _is_typed_dict(a):
    return type(a).__module__.startswith("numba") and \
        type(a).__name__ == "Dict"


def _is_typed_list(a):
    return type(a).__module__.startswith("numba") and \
        type(a).__name__ == "List"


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
    types = set(map(type, values))
    if len(types) != 1:
        return None
    t = types.pop()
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


def _to_numba_arg(a):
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
        kind = _homogeneous_kind(a)
        if kind is None:
            return None, False
        if kind == "str":
            from numba import typed
            out = typed.List.empty_list(_numba_type("str"))
            for x in a:
                out.append(x)
            return out, True
        import numpy as np
        try:
            arr = np.array(a, dtype=np.int64 if kind == "int"
                           else np.float64)
        except (TypeError, ValueError, OverflowError):
            return None, False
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
    return None, False


def _values_match(expected, got):
    """Strict differential comparison: types *and* values.

    ``2 == 2.0 == True`` in Python, but a Numba candidate that turns
    a float store into an int (or a bool into an int) has changed
    observable semantics, so leaf types must match exactly.  NumPy
    scalars are normalised through ``.item()`` first -- that is the
    conversion ``_plain_result`` already applies to results, and it
    preserves the int/float/bool distinction.
    """
    for side in ("expected", "got"):
        v = expected if side == "expected" else got
        if type(v).__module__ == "numpy" and not _is_ndarray(v):
            try:
                v = v.item()
            except Exception:
                return False
            if side == "expected":
                expected = v
            else:
                got = v
    if _is_ndarray(expected) or _is_ndarray(got):
        try:
            return (_is_ndarray(expected) and _is_ndarray(got)
                    and expected.dtype == got.dtype
                    and expected.shape == got.shape
                    and bool((expected == got).all()))
        except Exception:
            return False
    if type(expected) is dict or _is_typed_dict(expected) or \
            type(got) is dict or _is_typed_dict(got):
        try:
            e, g = dict(expected), dict(got)
        except Exception:
            return False
        # Key order and key types: 1, 1.0 and True are equal keys in
        # Python but observably different objects in the dict.
        if [(type(k), k) for k in e] != [(type(k), k) for k in g]:
            return False
        return all(_values_match(e[k], g[k]) for k in e)
    if _is_typed_list(expected) or _is_typed_list(got):
        try:
            return _values_match(list(expected), list(got))
        except Exception:
            return False
    if type(expected) is list or type(got) is list:
        return type(expected) is list and type(got) is list and \
            len(expected) == len(got) and all(
                _values_match(e, g) for e, g in zip(expected, got))
    if type(expected) is tuple or type(got) is tuple:
        return type(expected) is tuple and type(got) is tuple and \
            len(expected) == len(got) and all(
                _values_match(e, g) for e, g in zip(expected, got))
    if type(expected) is not type(got):
        return False
    if type(expected) is float:
        if expected != expected and got != got:  # both NaN
            return True
        return expected == got
    return expected == got


def _plain_result(r):
    """Numba result -> plain Python (ndarray becomes list, as before)."""
    if _is_typed_dict(r):
        return {k: _plain_result(v) for k, v in r.items()}
    if _is_typed_list(r):
        return [_plain_result(x) for x in r]
    if _is_ndarray(r):
        return r.tolist()
    if type(r).__module__ == "numpy":
        try:
            return r.item()
        except Exception:
            return r
    if type(r) is tuple:
        return tuple(_plain_result(x) for x in r)
    return r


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


def _alias_map(tree, params):
    """Local name -> param index for unambiguous ``b = param`` aliases.

    A local assigned anything else (or assigned a parameter and later
    rebound) is not an alias.  Mutation through an alias is mutation
    of the parameter, for copy-back, read-only and type guards.
    """
    aliases = {}
    ambiguous = set()
    for node in ast.walk(tree):
        targets = values = None
        if isinstance(node, ast.Assign) and len(node.targets) == 1:
            targets, values = node.targets, [node.value]
        elif isinstance(node, ast.AnnAssign) and node.value is not None:
            targets, values = [node.target], [node.value]
        if targets is None:
            continue
        t, v = targets[0], values[0]
        if isinstance(t, (ast.Tuple, ast.List)) and \
                isinstance(v, (ast.Tuple, ast.List)) and \
                len(t.elts) == len(v.elts):
            pairs = list(zip(t.elts, v.elts))
        else:
            pairs = [(t, v)]
        for t, v in pairs:
            if not isinstance(t, ast.Name) or t.id in params:
                continue
            if isinstance(v, ast.Name) and v.id in params:
                idx = params.index(v.id)
                if t.id in aliases and aliases[t.id] != idx:
                    ambiguous.add(t.id)
                aliases[t.id] = idx
            elif t.id in aliases:
                ambiguous.add(t.id)
    for name in ambiguous:
        aliases.pop(name, None)
    return aliases


def _ever_alias_map(tree, params):
    """Local name -> set of param indices it is ever assigned from.

    Mutation through a sometimes-alias (``b = v`` on one path,
    ``b = [0]`` on another) may or may not reach the parameter, so
    copy-back/read-only handling must assume it can.
    """
    ever = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign) and len(node.targets) == 1:
            t, v = node.targets[0], node.value
            pairs = list(zip(t.elts, v.elts)) if \
                isinstance(t, (ast.Tuple, ast.List)) and \
                isinstance(v, (ast.Tuple, ast.List)) and \
                len(t.elts) == len(v.elts) else [(t, v)]
            for t, v in pairs:
                if isinstance(t, ast.Name) and t.id not in params and \
                        isinstance(v, ast.Name) and v.id in params:
                    ever.setdefault(t.id, set()).add(params.index(v.id))
    return ever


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
        idx = param_index(name)
        if idx is not None:
            an.mutates_params.add(idx)
        for idx in ever_aliases.get(name, ()):
            an.mutates_params.add(idx)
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
            if type(val).__name__ == "module":
                continue
            if type(val) in (int, float, bool):
                if name not in an.globals_used:
                    an.globals_used.append(name)
                continue
            an.reason = (f"numba engine declined: global {name} is not a "
                         "guardable scalar")
            return an
        if isinstance(node, (ast.Subscript,)) and \
                isinstance(node.ctx, ast.Store):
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
            if isinstance(v, ast.Name) and v.id in params and \
                    v.id not in body_assigned:
                # Identity return only when the parameter is never
                # rebound; `x = x * 3; return x` returns a value.
                idx = params.index(v.id)
                if an.returns_param is not None and an.returns_param != idx:
                    an.reason = ("numba engine declined: returns different "
                                 "parameters on different paths")
                    return an
                an.returns_param = idx
            elif isinstance(v, (ast.Tuple, ast.List)):
                for elt in ast.walk(v):
                    if isinstance(elt, ast.Name) and elt.id in params:
                        an.reason = ("numba engine declined: container "
                                     "identity inside a returned tuple/list")
                        return an
    # Identity mapping is only sound when *every* return returns the
    # same parameter; mixed returns decline.
    if an.returns_param is not None:
        for node in ast.walk(tree):
            if isinstance(node, ast.Return):
                v = node.value
                if not (isinstance(v, ast.Name)
                        and params.index(v.id) == an.returns_param
                        if isinstance(v, ast.Name) and v.id in params
                        else False):
                    an.reason = ("numba engine declined: mixed "
                                 "identity/value returns")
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
        return ("ndarray", kind)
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
            add_kind(name, _scalar_kind(a) or
                     ("bool" if type(a) is bool else _KIND_UNKNOWN))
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
                if idx is not None and type(args[idx]) in (list, dict):
                    return ("numba engine declined: in-place "
                            f"{type(args[idx]).__name__} augassign "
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
        for name, a in zip(params, args):
            self.env[name] = self._arg_interval(a)
            if type(a) in (list, dict, str) or _is_ndarray(a):
                self._lengths[name] = len(a)
                self._max_lengths[name] = len(a)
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
            if type(a) in (list, dict, str) or _is_ndarray(a)}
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
        return None

    def run(self):
        self._block(self.tree.body, repeat=1)
        return self.ok

    # -- expressions ---------------------------------------------------
    def expr(self, node):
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
            rhs = self.expr(node.value)
            self._assign_target(node.target, rhs, repeat,
                                aug_op=node.op, rhs_iv=rhs)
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
        self._tree = tree
        if params is None and tree is not None:
            params = [a.arg for a in tree.args.posonlyargs + tree.args.args]
        self._params = params or []
        self._analysis = _analyze(func, tree, self._params)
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
            if type(val) not in (int, float, bool):
                return None
            snap.append((name, val))
        return tuple(snap)

    def _spec_key(self, args):
        parts = []
        for a in args:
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
                et = type(a[0]).__name__ if a else "empty"
                parts.append(("list", et, len(a).bit_length()))
            elif t is dict:
                kinds = _dict_kinds(a)
                parts.append(("dict", kinds, len(a).bit_length()))
            elif _is_ndarray(a):
                layout = ("C" if a.flags["C_CONTIGUOUS"] else
                          "F" if a.flags["F_CONTIGUOUS"] else "A")
                parts.append(("ndarray", a.dtype.str, a.ndim, layout,
                              tuple(s.bit_length() for s in a.shape),
                              bool(a.flags["WRITEABLE"])))
            else:
                parts.append((t.__name__,))
        return tuple(parts)

    def needs_verification(self, args):
        snap = self._globals_snapshot()
        reason, plan = self._guard(args, snap)
        if reason:
            return False
        return (self._spec_key(args), snap, plan) not in self._verified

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

    def _guard(self, args, snap):
        """Per-call semantic guard; (decline reason, guard plan)."""
        if self._analysis.reason:
            return self._analysis.reason, ()
        if snap is None:
            return "numba engine declined: guarded global changed type", ()
        containers = [a for a in args
                      if type(a) in (list, dict) or _is_ndarray(a)]
        if len({id(c) for c in containers}) != len(containers):
            return ("numba engine declined: same container passed twice "
                    "(aliasing)"), ()
        # Distinct ndarray objects can share memory (views).  Copies
        # would lose the aliasing relationship and copy-back would
        # overwrite mutations made through the other view, so any
        # pair that may share memory declines.  This also covers a
        # returned parameter overlapping another argument.
        arrays = [(i, a) for i, a in enumerate(args) if _is_ndarray(a)]
        if arrays:
            import numpy as np
            for pos, (i, a) in enumerate(arrays):
                if a.dtype.kind == "O":
                    return ("numba engine declined: object-dtype "
                            "ndarray semantics cannot be preserved"), ()
                # Self-overlapping elements (stride 0 / sub-itemsize
                # strides): a materialised copy cannot reproduce
                # sequential aliased writes.
                for dim, stride in zip(a.shape, a.strides):
                    if dim > 1 and abs(stride) < a.itemsize:
                        return ("numba engine declined: ndarray "
                                "elements overlap themselves "
                                "(strided aliasing)"), ()
                if not a.flags["WRITEABLE"] and \
                        i in self._analysis.mutates_params:
                    return ("numba engine declined: function mutates "
                            "a read-only ndarray; fallback raises "
                            "the genuine ValueError"), ()
                for _j, b in arrays[pos + 1:]:
                    if np.may_share_memory(a, b):
                        return ("numba engine declined: ndarray "
                                "arguments may share memory "
                                "(overlapping views)"), ()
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
            return ("scalar", type(a).__name__)

        signature = tuple(signature_part(a) for a in args) + \
            (tuple((n, type(v).__name__) for n, v in snap),)
        if signature not in self._kind_cache:
            self._kind_cache[signature] = _kind_guard(
                self._tree, self._params, args, dict(snap))
        reason = self._kind_cache[signature]
        if reason:
            return reason, ()
        # Integer overflow interval analysis on actual values.
        iv = _Interval(self._tree, self._params, args, dict(snap))
        if not iv.run():
            return ("numba engine declined: integer overflow cannot be "
                    "proven safe for these arguments"), ()
        return None, tuple(iv.guards)

    # -- transactional call ---------------------------------------------
    def _run_converted(self, dispatcher, args):
        """Run Numba on copies. Returns (result, converted_copies)."""
        converted = []
        for a in args:
            c, ok = _to_numba_arg(a)
            if not ok:
                raise _Decline(
                    f"numba engine: unsupported argument type "
                    f"{type(a).__name__}")
            converted.append(c)
        result = dispatcher(*converted)
        return result, converted

    def _map_result(self, result, args, converted):
        """Map a Numba result back, preserving parameter identity."""
        if self._analysis.returns_param is not None:
            return args[self._analysis.returns_param]
        for i, c in enumerate(converted):
            if result is c:
                return args[i]
        return _plain_result(result)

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
            if type(a) is list and _is_ndarray(c):
                a[:] = c.tolist()
            elif type(a) is list and _is_typed_list(c):
                a[:] = list(c)
            elif type(a) is dict and _is_typed_dict(c):
                # Preserve caller identity and the converted dict's
                # actual insertion order: delete+reinsert moves a
                # key to the end in CPython, and the typed Dict
                # records exactly that order.
                new = dict(c)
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

    def try_call(self, args, py_func, probe_variants=()):
        """Call via Numba transactionally; return (ok, value_or_reason).

        Originals are mutated (copy-back) only after a verified
        successful run, exactly once.  Declines leave originals
        untouched so the caller's CPython/Rust fallback applies the
        function's effects exactly once.
        """
        snap = self._globals_snapshot()
        key = self._spec_key(args)
        if key in self._declined:
            return False, self._declined[key]
        reason, plan = self._guard(args, snap)
        if reason:
            return False, reason
        dispatcher = self._dispatcher(snap, plan)
        vkey = (key, snap, plan)
        try:
            result, converted = self._run_converted(dispatcher, args)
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
                                   py_func, probe_variants, snap, plan)
            if verdict is not None:
                self._declined[key] = verdict
                return False, verdict
            self._verified.add(vkey)
        decline = self._copy_back(args, converted)
        if decline:
            return False, decline
        return True, self._map_result(result, args, converted)

    def _verify(self, dispatcher, args, converted, result, py_func,
                probe_variants, snap, plan=()):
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
        cases = [(args, converted, result, True)]
        for variant in probe_variants:
            if has_while and any(
                    type(a) is int and type(v) is int and
                    (v == 0 and a != 0 or (v < 0) != (a < 0)
                     or abs(v) > abs(a))
                    for a, v in zip(args, variant)):
                continue
            vreason, vplan = self._guard(variant, snap)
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
            cases.append((variant, vconverted, vresult, False))
        for case_args, case_converted, case_result, is_main in cases:
            py_args = copy.deepcopy(list(case_args))
            outcome = {}

            def run_py(py_args=py_args, outcome=outcome):
                try:
                    outcome["value"] = py_func(*py_args)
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
            expected = outcome["value"]
            got = self._map_result(case_result, case_args, case_converted)
            # Identity-return: compare values, identity is restored by
            # _map_result on the real call.
            exp_cmp = py_args[self._analysis.returns_param] \
                if self._analysis.returns_param is not None else expected
            if not _values_match(exp_cmp, _plain_result(got)
                                 if _is_ndarray(got) else got) and \
                    not _values_match(exp_cmp, got):
                return ("numba engine declined: result differs from "
                        f"CPython ({got!r} != {expected!r})")
            if not self._mutated_match(py_args, case_converted):
                return ("numba engine declined: container mutation "
                        "differs from CPython")
        return None


class _Decline(Exception):
    pass
