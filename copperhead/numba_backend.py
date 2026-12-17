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
* **Transactional mutation.**  Numba always runs on copies.  The
  first call per specialisation is differentially verified against
  CPython (return value *and* mutated containers, on copies, plus
  branch-aware probes).  Mutations are copied back to the caller's
  containers only after a verified successful run, exactly once;
  a decline or fallback never double-applies them.  Returning a
  parameter returns the caller's original object (identity kept).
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


def _to_numba_arg(a):
    """Copy-convert an argument for Numba.  Returns (converted, ok).

    Containers are always copies, so a Numba run can never mutate the
    caller's objects directly; copy-back happens transactionally.
    """
    t = type(a)
    if t is bool or t is float:
        return a, True
    if t is int:
        if not (_I64_MIN <= a <= _I64_MAX):
            return None, False
        return a, True
    if t is list:
        if not a:
            return None, False
        et = type(a[0])
        if et is int or et is float:
            import numpy as np
            if et is int and any(type(x) is not int or
                                 not (_I64_MIN <= x <= _I64_MAX)
                                 for x in a):
                return None, False
            try:
                return np.array(a, dtype=np.int64 if et is int
                                else np.float64), True
            except (TypeError, ValueError, OverflowError):
                return None, False
        return None, False
    if _is_ndarray(a):
        return a.copy(), True
    return None, False


def _values_match(expected, got):
    if type(expected) is float and type(got) is float:
        if expected != expected and got != got:  # both NaN
            return True
        return expected == got
    if _is_ndarray(expected) or _is_ndarray(got):
        try:
            return (type(expected).__name__ == "ndarray"
                    and type(got).__name__ == "ndarray"
                    and expected.shape == got.shape
                    and bool((expected == got).all()))
        except Exception:
            return False
    if type(expected) is list and type(got) is list:
        return len(expected) == len(got) and all(
            _values_match(e, g) for e, g in zip(expected, got))
    if type(expected) is tuple and type(got) is tuple:
        return len(expected) == len(got) and all(
            _values_match(e, g) for e, g in zip(expected, got))
    if type(expected) is bool or type(got) is bool:
        return type(expected) is type(got) and expected == got
    return expected == got


def _plain_result(r):
    """Numba result -> plain Python (ndarray becomes list, as before)."""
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


def _analyze(func, tree, params):
    an = _Analysis()
    if tree is None:
        an.reason = "numba engine declined: source unavailable for semantic screen"
        return an
    if getattr(func, "__closure__", None):
        an.reason = "numba engine declined: closure variables cannot be guarded"
        return an
    globs = getattr(func, "__globals__", {}) or {}
    assigned = set(params)
    for node in ast.walk(tree):
        if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store):
            assigned.add(node.id)
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) \
                and node is not tree:
            an.reason = "numba engine declined: nested functions"
            return an
    for node in ast.walk(tree):
        if isinstance(node, (ast.Global, ast.Nonlocal, ast.Import,
                             ast.ImportFrom, ast.Yield, ast.YieldFrom,
                             ast.Await, ast.Try, ast.With, ast.Raise,
                             ast.Delete, ast.ClassDef, ast.Lambda,
                             ast.Dict, ast.Set, ast.Starred)):
            an.reason = (f"numba engine declined: {type(node).__name__} "
                         "semantics cannot be preserved")
            return an
        if isinstance(node, ast.Attribute):
            base = node.value.id if isinstance(node.value, ast.Name) else None
            ok = any(base == mod and (attr is None or node.attr == attr)
                     for mod, attr in _ALLOWED_ATTRS)
            if node.attr in ("shape", "size", "ndim"):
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
                if base not in ("math", "numpy", "np", "numba"):
                    an.reason = "numba engine declined: method call cannot be proven pure"
                    return an
            else:
                an.reason = "numba engine declined: indirect call cannot be proven pure"
                return an
        if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load):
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
            if base.id in params:
                if base is not node.value:
                    an.reason = ("numba engine declined: nested parameter "
                                 "mutation cannot be copied back")
                    return an
                an.mutates_params.add(params.index(base.id))
            # Local containers created inside the function may be
            # mutated freely: no caller state is involved.
        if isinstance(node, ast.AugAssign) and \
                isinstance(node.target, ast.Attribute):
            an.reason = "numba engine declined: attribute mutation"
            return an
        if isinstance(node, ast.Return) and node.value is not None:
            v = node.value
            if isinstance(v, ast.Name) and v.id in params:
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
        self.ok = True
        for name, a in zip(params, args):
            self.env[name] = self._arg_interval(a)
        for name, val in globals_snapshot.items():
            self.env[name] = (val, val) if type(val) is int else None

    @staticmethod
    def _arg_interval(a):
        t = type(a)
        if t is int:
            return (a, a)
        if t is bool:
            return (int(a), int(a))
        if t is list and a and type(a[0]) is int:
            return (min(a), max(a))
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
            if b[0] < 0 or b[1] > 62:
                self.ok = False
                return _UNKNOWN_INT
            base = max(abs(a[0]), abs(a[1]))
            if base > 1 and b[1] * max(1, base.bit_length()) > 63:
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
            return (0, 1 << 31)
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

    def _assign_target(self, target, iv, repeat, aug_op=None, rhs_iv=None,
                       value_node=None):
        if isinstance(target, ast.Name):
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
            self.expr(target.slice)
            if iv is not None and not _check(iv):
                self.ok = False
            # Container element interval widens to include stored value.
            base = target.value
            if isinstance(base, ast.Name) and iv is not None:
                cur = self.env.get(base.id)
                if cur is not None and cur is not _UNKNOWN_INT:
                    self.env[base.id] = self._bounded(_join(cur, iv))

    def _stmt(self, node, repeat):
        if isinstance(node, ast.Expr):
            self.expr(node.value)
        elif isinstance(node, ast.Assign):
            iv = self.expr(node.value)
            for t in node.targets:
                self._assign_target(t, iv, repeat, value_node=node.value)
        elif isinstance(node, ast.AnnAssign):
            if node.value is not None:
                iv = self.expr(node.value)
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
                for elt in node.target.elts:
                    if isinstance(elt, ast.Name):
                        self.env[elt.id] = var_iv
            self._block(node.body, repeat * max(trips, 1))
            self._block(node.orelse, repeat)
        elif isinstance(node, ast.While):
            # Loop-carried integer growth cannot be bounded in general
            # (e.g. Collatz 3n+1).  Conservative: decline Numba when a
            # while body does integer arithmetic beyond a bounded
            # counter decrement/increment toward the condition.
            if self._while_int_risk(node):
                self.ok = False
                return
            self.expr(node.test)
            self._block(node.body, repeat)
            self._block(node.orelse, repeat)
        elif isinstance(node, (ast.Break, ast.Continue, ast.Pass)):
            pass
        else:
            self.ok = False

    def _while_int_risk(self, node):
        for sub in ast.walk(node):
            if isinstance(sub, ast.AugAssign) and isinstance(
                    sub.op, (ast.Mult, ast.Pow, ast.LShift)):
                if isinstance(sub.target, ast.Name) and isinstance(
                        self.env.get(sub.target.id), tuple):
                    return True
            if isinstance(sub, ast.Assign) and any(
                    isinstance(n, ast.BinOp) and isinstance(
                        n.op, (ast.Add, ast.Mult))
                    for n in ast.walk(sub.value)):
                # x = x + c / x = c * x style growth inside while,
                # only when x is integer-typed (floats cannot overflow
                # int64; mandelbrot's zi = 2*zr*zi is float).
                names = {n.id for n in ast.walk(sub.value)
                         if isinstance(n, ast.Name)}
                targets = {t.id for t in sub.targets
                           if isinstance(t, ast.Name)
                           and isinstance(self.env.get(t.id), tuple)}
                if names & targets:
                    return True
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
            # Iterating a container param: trips unknown here; caller
            # supplies lengths via env marker set in run() wrapper.
            length = self._lengths.get(node.id)
            if length is None:
                return None, None
            return length, self.env.get(node.id, _UNKNOWN_INT)
        return None, None

    _lengths = {}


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
            elif t is list:
                et = type(a[0]).__name__ if a else "empty"
                parts.append(("list", et, len(a).bit_length()))
            elif _is_ndarray(a):
                layout = ("C" if a.flags["C_CONTIGUOUS"] else
                          "F" if a.flags["F_CONTIGUOUS"] else "A")
                parts.append(("ndarray", a.dtype.str, a.ndim, layout,
                              tuple(s.bit_length() for s in a.shape)))
            else:
                parts.append((t.__name__,))
        return tuple(parts)

    def needs_verification(self, args):
        snap = self._globals_snapshot()
        return (self._spec_key(args), snap) not in self._verified

    def _dispatcher(self, snap):
        if snap not in self._dispatchers:
            numba = _load_numba()
            self._dispatchers[snap] = numba.njit(
                fastmath=self._fastmath, parallel=self._parallel,
                boundscheck=True, cache=False)(self._func)
        return self._dispatchers[snap]

    def _guard(self, args, snap):
        """Per-call semantic guard; returns decline reason or None."""
        if self._analysis.reason:
            return self._analysis.reason
        if snap is None:
            return "numba engine declined: guarded global changed type"
        containers = [a for a in args
                      if type(a) is list or _is_ndarray(a)]
        if len({id(c) for c in containers}) != len(containers):
            return ("numba engine declined: same container passed twice "
                    "(aliasing)")
        # Integer overflow interval analysis on actual values.
        iv = _Interval(self._tree, self._params, args, dict(snap))
        iv._lengths = {name: len(a) for name, a in zip(self._params, args)
                       if type(a) is list or _is_ndarray(a)}
        if not iv.run():
            return ("numba engine declined: integer overflow cannot be "
                    "proven safe for these arguments")
        return None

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
        for a, c in zip(args, converted):
            if type(a) is list and _is_ndarray(c):
                a[:] = c.tolist()
            elif _is_ndarray(a) and _is_ndarray(c):
                a[:] = c

    def _mutated_match(self, expected_args, converted):
        for exp, c in zip(expected_args, converted):
            if type(exp) is list:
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
        reason = self._guard(args, snap)
        if reason:
            return False, reason
        dispatcher = self._dispatcher(snap)
        vkey = (key, snap)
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
                                   py_func, probe_variants, snap)
            if verdict is not None:
                self._declined[key] = verdict
                return False, verdict
            self._verified.add(vkey)
        self._copy_back(args, converted)
        return True, self._map_result(result, args, converted)

    def _verify(self, dispatcher, args, converted, result, py_func,
                probe_variants, snap):
        """Differential verification on copies; reason or None."""
        cases = [(args, converted, result)]
        for variant in probe_variants:
            if self._guard(variant, snap):
                continue
            try:
                vresult, vconverted = self._run_converted(dispatcher,
                                                          variant)
            except Exception:
                continue
            cases.append((variant, vconverted, vresult))
        for case_args, case_converted, case_result in cases:
            py_args = copy.deepcopy(list(case_args))
            try:
                expected = py_func(*py_args)
            except Exception:
                return ("numba engine declined: CPython raises on "
                        "verification input; fallback preserves exception")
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
