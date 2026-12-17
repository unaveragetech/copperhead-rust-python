"""Trusted argument classification: exact type identity only.

Every engine must decide what an argument *is* before it may look
at it.  Attribute inspection (``a.dtype``, ``hasattr(a, "item")``),
module/name string matching (``type(a).__module__ == "numpy"``) and
equality/hashing of type objects (``type(a) in (list, tuple)``,
``set(map(type, xs))``) all execute user code on untrusted objects:
properties, descriptors, and metaclass ``__eq__``/``__hash__`` hooks
can run -- or lie -- before eligibility is established.  A fake
``numpy.ndarray`` (a class with ``__module__ = "numpy"`` and
``__name__ = "ndarray"``) must be just an unsupported object.

This module is the single classifier all backends share:

* identity only -- ``type(a) is T`` against exact builtin types and
  the exact NumPy/Numba classes captured at import time;
* no attribute access on an object until its exact type is proven
  trusted (ndarray ``dtype``/``shape`` are read only after
  ``type(a) is numpy.ndarray``);
* element-type scans compare ``id(type(x))`` integers, so hashing
  or comparing a custom type object never happens;
* descriptors are plain tuples of strings/ints/bools, safe as
  cache keys, and carry the facts guards need (dtype string,
  ``hasobject``, rank, layout, writeable) so downstream code does
  not re-inspect the object;
* no ``__name__``/``__module__``/``__qualname__``/``repr`` access on
  any type object, trusted or not: those are attribute lookups on
  the metaclass, and a metaclass ``__getattribute__`` hook runs
  (or lies) on ``type(x).__name__`` just as surely as on a
  property.  Descriptors carry identity tags from a fixed table
  (``type_tag``), never names read off the object.

This module also hosts the shared transitive alias analysis
(``alias_analysis``) so every guard -- copy-back, read-only,
kind/dtype, abstract memory -- resolves ``c = a; d = c`` chains
the same way.  A direct-only alias map lost mutations made
through a second hop: the parameter looked read-only, copy-back
was skipped, and the caller's container silently kept its old
value.
"""

import ast as _ast

_EXACT_SCALARS = (bool, int, float, str, bytes, type(None))

_NUMPY = None
_NUMPY_TRIED = False
_NDARRAY_TYPE = None
_NUMPY_SCALAR_TYPES = frozenset()
_NUMBA_TYPED = None
_NUMBA_TRIED = False


def _load_numpy():
    global _NUMPY, _NUMPY_TRIED, _NDARRAY_TYPE, _NUMPY_SCALAR_TYPES
    if not _NUMPY_TRIED:
        _NUMPY_TRIED = True
        try:
            import numpy
            _NUMPY = numpy
            _NDARRAY_TYPE = numpy.ndarray
            scalars = set(numpy.sctypeDict.values())
            # sctypeDict misses a few exact scalar classes on some
            # versions; add the documented ones by identity.
            for name in ("bool_", "int8", "int16", "int32", "int64",
                         "uint8", "uint16", "uint32", "uint64",
                         "float16", "float32", "float64", "longdouble",
                         "complex64", "complex128", "clongdouble",
                         "datetime64", "timedelta64", "str_", "bytes_",
                         "void", "object_"):
                t = getattr(numpy, name, None)
                if isinstance(t, type):
                    scalars.add(t)
            scalars.discard(numpy.ndarray)
            _NUMPY_SCALAR_TYPES = frozenset(scalars)
        except Exception:
            _NUMPY = None
    return _NUMPY


def _load_numba_typed():
    global _NUMBA_TYPED, _NUMBA_TRIED
    if not _NUMBA_TRIED:
        _NUMBA_TRIED = True
        try:
            from numba import typed
            _NUMBA_TYPED = (typed.Dict, typed.List)
        except Exception:
            _NUMBA_TYPED = None
    return _NUMBA_TYPED


def is_exact(t, types):
    """``t in types`` by identity: no metaclass __eq__/__hash__."""
    return any(t is x for x in types)


# Identity tags: fixed strings for exact types we recognise.
# Anything else is "unsupported" -- deliberately indistinguishable,
# because distinguishing it would require reading __name__ /
# __module__ off its metaclass (user code) or trusting an id()
# that may be reused after the class is freed.
_TYPE_TAGS = {id(bool): "bool", id(int): "int", id(float): "float",
              id(str): "str", id(bytes): "bytes",
              id(type(None)): "none", id(list): "list",
              id(tuple): "tuple", id(dict): "dict", id(set): "set",
              id(frozenset): "frozenset"}


def type_tag(t):
    """Fixed tag for an exact type object; no attribute access."""
    tag = _TYPE_TAGS.get(id(t))
    if tag is not None:
        return tag
    if _load_numpy() is not None:
        if t is _NDARRAY_TYPE:
            return "ndarray"
        if is_exact(t, _NUMPY_SCALAR_TYPES):
            return "numpy_scalar"
    return "unsupported"


_POINTER_SCAN_OK = None


def _type_pointer_array(values):
    """NumPy uint64 view of id(type(x)) for each element, or None.

    ``set(map(type, xs))`` hashes type objects (metaclass hooks);
    ``set(map(id, map(type, xs)))`` is safe but slow (an int object
    per element).  The type objects themselves are already in a
    list built at C speed; reading that list's ob_item pointer
    array as integers compares identities vectorised, executing
    no user code.  Layout is verified once at runtime; any doubt
    falls back to the id() scan.
    """
    global _POINTER_SCAN_OK
    if _POINTER_SCAN_OK is False:
        return None
    try:
        import ctypes
        import sys
        # Layout gate BEFORE any dereference.  Offset 24 is
        # PyListObject.ob_item only for 64-bit CPython with the
        # classic var-object header (refcnt, type, ob_size, then
        # ob_item): validated for CPython 3.9-3.13, GIL build.
        # Free-threaded builds change the object header, 3.14+
        # is unvalidated, and other implementations (PyPy etc.)
        # have no such layout at all -- on any of those, reading
        # id(list)+24 would dereference an arbitrary offset.
        # They take the safe id() scan instead, which executes
        # no user code either, just slower.
        if sys.implementation.name != "cpython" or \
                not (3, 9) <= sys.version_info[:2] <= (3, 13) or \
                ctypes.sizeof(ctypes.c_void_p) != 8:
            _POINTER_SCAN_OK = False
            return None
        import sysconfig
        if sysconfig.get_config_var("Py_GIL_DISABLED"):
            _POINTER_SCAN_OK = False
            return None
        np = _load_numpy()
        if np is None:
            _POINTER_SCAN_OK = False
            return None
        if _POINTER_SCAN_OK is None:
            # Validate on a probe list we own before trusting the
            # layout on caller data: ob_size (offset 16) must be
            # the probe length and ob_item (offset 24) must point
            # at exactly the probe's element pointers.
            probe = [float, int, str]
            ob_size = ctypes.c_ssize_t.from_address(
                id(probe) + 16).value
            probe_item = ctypes.c_void_p.from_address(
                id(probe) + 24).value
            probe_arr = np.ctypeslib.as_array(
                (ctypes.c_uint64 * 3).from_address(probe_item)) \
                if probe_item else None
            _POINTER_SCAN_OK = bool(
                ob_size == 3 and probe_arr is not None and
                (probe_arr == [id(float), id(int), id(str)]).all())
            if not _POINTER_SCAN_OK:
                return None
        types = list(map(type, values))
        if not types:
            return np.empty(0, dtype=np.uint64), types
        if ctypes.c_ssize_t.from_address(id(types) + 16).value \
                != len(types):
            _POINTER_SCAN_OK = False
            return None
        ob_item = ctypes.c_void_p.from_address(id(types) + 24).value
        if not ob_item:
            _POINTER_SCAN_OK = False
            return None
        arr = np.ctypeslib.as_array(
            (ctypes.c_uint64 * len(types)).from_address(ob_item))
        # Keep `types` alive: arr views its ob_item array.
        return arr, types
    except Exception:
        _POINTER_SCAN_OK = False
        return None


def element_type_ids(values):
    """Set of id(type(x)) -- identity scan, hashes only ints."""
    got = _type_pointer_array(values)
    if got is not None:
        arr, _keepalive = got
        import numpy as np
        return set(np.unique(arr).tolist())
    return set(map(id, map(type, values)))


def homogeneous_exact(values, t):
    """True if every element's exact type is ``t`` (no user code)."""
    got = _type_pointer_array(values)
    if got is not None:
        arr, _keepalive = got
        return bool((arr == id(t)).all())
    return element_type_ids(values) == {id(t)}


def is_ndarray(a):
    """Exact numpy.ndarray (subclasses decline: their overrides are
    user code).  No attribute access on untrusted objects."""
    if _load_numpy() is None:
        return False
    return type(a) is _NDARRAY_TYPE


def is_numpy_scalar(a):
    if _load_numpy() is None:
        return False
    return is_exact(type(a), _NUMPY_SCALAR_TYPES)


def is_typed_dict(a):
    typed = _load_numba_typed()
    return typed is not None and type(a) is typed[0]


def is_typed_list(a):
    typed = _load_numba_typed()
    return typed is not None and type(a) is typed[1]


def dtype_hasobject(dtype):
    """True if a (trusted) NumPy dtype can hold Python objects,
    including structured/subarray dtypes whose kind is not 'O'."""
    try:
        return bool(dtype.hasobject)
    except Exception:
        return True     # unprovable: treat as object-bearing


def classify(a):
    """Trusted descriptor for one argument; plain hashable tuple.

    Kinds: ('bool'|'int'|'float'|'str'|'bytes'|'none',),
    ('list'|'tuple', first_elem_type_tag|None, len),
    ('dict', first_key_type_tag|None, len),
    ('ndarray', dtype_str, kind, ndim, shape, layout, writeable,
     hasobject), ('numpy_scalar', dtype_str, kind, hasobject),
    ('typed_dict',), ('typed_list',), ('unsupported',).

    Element/key tags come from ``type_tag`` (fixed table by type
    identity): reading ``type(x).__name__`` would run a metaclass
    ``__getattribute__`` hook on an untrusted element class.
    Unsupported objects carry no name at all for the same reason;
    two distinct fake classes share the descriptor and both are
    simply unsupported.
    """
    t = type(a)
    if t is bool:
        return ("bool",)
    if t is int:
        return ("int",)
    if t is float:
        return ("float",)
    if t is str:
        return ("str",)
    if t is bytes:
        return ("bytes",)
    if t is type(None):
        return ("none",)
    if t is list or t is tuple:
        return ("list" if t is list else "tuple",
                type_tag(type(a[0])) if a else None, len(a))
    if t is dict:
        return ("dict",
                type_tag(type(next(iter(a)))) if a else None,
                len(a))
    if is_ndarray(a):
        dt = a.dtype
        layout = ("C" if a.flags["C_CONTIGUOUS"] else
                  "F" if a.flags["F_CONTIGUOUS"] else "A")
        return ("ndarray", dt.str, dt.kind, a.ndim, tuple(a.shape),
                layout, bool(a.flags["WRITEABLE"]),
                dtype_hasobject(dt))
    if is_numpy_scalar(a):
        return ("numpy_scalar", a.dtype.str, a.dtype.kind,
                dtype_hasobject(a.dtype))
    if is_typed_dict(a):
        return ("typed_dict",)
    if is_typed_list(a):
        return ("typed_list",)
    return ("unsupported",)


def eligible_descriptor(desc):
    """True if a descriptor may be copied/tournamented: exact
    scalars/containers, or ndarrays/scalars without object data."""
    kind = desc[0]
    if kind in ("bool", "int", "float", "str", "bytes", "none",
                "list", "tuple", "dict"):
        return True
    if kind == "numpy_scalar":
        return not desc[3]          # hasobject (object_/void)
    if kind == "ndarray":
        return not desc[7]          # hasobject
    return False


def element_types_subset(values, types):
    """True if every element's exact type is one of ``types``."""
    got = _type_pointer_array(values)
    if got is not None:
        arr, _keepalive = got
        if not len(arr):
            return True
        import numpy as np
        return bool(np.isin(arr, [id(t) for t in types]).all())
    allowed = {id(t) for t in types}
    return element_type_ids(values) <= allowed


# ---------------------------------------------------------------------------
# Transitive alias analysis (shared by every guard)
# ---------------------------------------------------------------------------

def _assignment_pairs(tree):
    """(target_name, value_node) for simple name assignments.

    Covers ``x = v``, ``x: T = v``, tuple unpacking of literals,
    chained ``x = y = v`` and walrus ``(x := v)``.  AugAssign /
    for-targets rebind names too; callers that care about
    rebinding scan those separately (``alias_analysis`` does).
    """
    pairs = []
    for node in _ast.walk(tree):
        if isinstance(node, _ast.Assign):
            for t in node.targets:
                if isinstance(t, (_ast.Tuple, _ast.List)) and \
                        isinstance(node.value, (_ast.Tuple, _ast.List)) \
                        and len(t.elts) == len(node.value.elts) and \
                        len(node.targets) == 1:
                    for te, ve in zip(t.elts, node.value.elts):
                        if isinstance(te, _ast.Name):
                            pairs.append((te.id, ve))
                elif isinstance(t, _ast.Name):
                    pairs.append((t.id, node.value))
        elif isinstance(node, _ast.AnnAssign) and \
                node.value is not None and \
                isinstance(node.target, _ast.Name):
            pairs.append((node.target.id, node.value))
        elif isinstance(node, _ast.NamedExpr) and \
                isinstance(node.target, _ast.Name):
            pairs.append((node.target.id, node.value))
    return pairs


def _target_names(target):
    """Names bound by an assignment/for/delete target node.

    Only names in binding position: ``del c[0]`` / ``c[0] = v``
    mutate ``c``, they do not rebind it, so a subscript/attribute
    base name is not collected.
    """
    if isinstance(target, _ast.Name):
        return [target.id]
    if isinstance(target, (_ast.Tuple, _ast.List)):
        names = []
        for elt in target.elts:
            names.extend(_target_names(elt))
        return names
    if isinstance(target, _ast.Starred):
        return _target_names(target.value)
    return []


def alias_analysis(tree, params):
    """(aliases, ever_aliases): transitive parameter aliasing.

    ``aliases``: local name -> param index for names that are
    *unambiguously* that parameter on every path, following chains
    (``c = a; d = c`` makes both ``c`` and ``d`` aliases of ``a``,
    in any source order -- the analysis iterates to a fixed
    point, it does not depend on walk order).  A name assigned a
    parameter (directly or through a chain) and also assigned
    anything else, or assigned two different parameters, is
    ambiguous and drops out of ``aliases``.

    ``ever_aliases``: name -> set of param indices it is ever
    assigned from, transitively.  Mutation through a
    sometimes-alias may or may not reach the parameter, so
    copy-back / read-only / abstract-memory handling must assume
    it can.  This is the conservative superset every guard uses;
    a direct-only version of this map is what lost ``d[0] = b``
    mutations after ``c = a; d = c``.

    Parameter names are included: rebinding a parameter
    (``a = b; a[0] = 7``) makes the binding ``a`` a may-alias of
    root ``b`` as well as root ``a`` (the pre-rebind value on
    other paths).  Skipping parameter targets -- treating the
    name as permanently its own root -- lost exactly that
    mutation: copy-back covered ``a`` only, so the caller's
    ``b`` kept its old value.  Consumers must union a
    parameter's own index with its ever-set.

    Invalidation propagates transitively: a name bound by
    anything other than a simple alias assignment -- augassign,
    a for/comprehension/delete/tuple-unpack target, a branch
    assignment of a non-alias value, ... -- is not an
    unambiguous alias, and neither is any name assigned from it
    (or from a rebound parameter), however long the chain.
    ``c = a; c += 1; d = c`` makes ``d`` a value, not ``a``;
    popping only ``c`` after elimination left ``d`` classified
    as ``a`` and identity-return mapping handed back the stale
    argument.  ``ever_aliases`` is *not* narrowed by this: ``c``
    and ``d`` stay may-aliases for mutation purposes.
    """
    params = list(params)
    pairs = _assignment_pairs(tree)
    # ever: fixed point over name->name edges.
    ever = {}
    changed = True
    while changed:
        changed = False
        for name, value in pairs:
            if not isinstance(value, _ast.Name):
                continue
            src = value.id
            idxs = set(ever.get(src, ()))
            if src in params:
                idxs.add(params.index(src))
            if idxs and not idxs <= ever.get(name, set()):
                ever.setdefault(name, set()).update(idxs)
                changed = True
    # Every binding form, split into simple-pair bindings (the
    # pairs above, judged by elimination below) and unknown
    # bindings: a name bound by an unknown form may hold anything,
    # so it can never be an unambiguous alias nor a valid alias
    # source.  ``bound`` additionally records simple bindings, to
    # tell a never-rebound parameter (a pure root source) from a
    # rebound one (``a += 1; c = a`` -- ``c`` is a value, not the
    # argument).  Flow-insensitive: a binding on any branch, in
    # any source order, counts.
    bound = set()
    unknown_bound = set()

    def bind(names, unknown=False):
        bound.update(names)
        if unknown:
            unknown_bound.update(names)

    match_types = tuple(
        t for t in (getattr(_ast, "MatchAs", None),
                    getattr(_ast, "MatchStar", None),
                    getattr(_ast, "MatchMapping", None))
        if t is not None)
    for node in _ast.walk(tree):
        if isinstance(node, _ast.Assign):
            for t in node.targets:
                if isinstance(t, _ast.Name):
                    bind([t.id])
                elif isinstance(t, (_ast.Tuple, _ast.List)):
                    if isinstance(node.value,
                                  (_ast.Tuple, _ast.List)) and \
                            len(t.elts) == len(node.value.elts) and \
                            len(node.targets) == 1:
                        for te in t.elts:
                            if isinstance(te, _ast.Name):
                                bind([te.id])
                            else:
                                # Nested/starred element: its
                                # names get unpacked pieces, not
                                # the paired literal element.
                                bind(_target_names(te), unknown=True)
                    else:
                        # Unpacking a non-literal (or a chained
                        # tuple target): element sources unknown.
                        bind(_target_names(t), unknown=True)
        elif isinstance(node, _ast.AnnAssign):
            if node.value is not None:
                if isinstance(node.target, _ast.Name):
                    bind([node.target.id])
                else:
                    bind(_target_names(node.target), unknown=True)
        elif isinstance(node, _ast.NamedExpr):
            bind(_target_names(node.target))
        elif isinstance(node, _ast.AugAssign):
            if isinstance(node.target, _ast.Name):
                bind([node.target.id], unknown=True)
        elif isinstance(node, (_ast.For, _ast.AsyncFor,
                               _ast.comprehension)):
            bind(_target_names(node.target), unknown=True)
        elif isinstance(node, _ast.Delete):
            for t in node.targets:
                bind(_target_names(t), unknown=True)
        elif isinstance(node, (_ast.With, _ast.AsyncWith)):
            for item in node.items:
                if item.optional_vars is not None:
                    bind(_target_names(item.optional_vars),
                         unknown=True)
        elif isinstance(node, _ast.ExceptHandler):
            if node.name:
                bind([node.name], unknown=True)
        elif isinstance(node, (_ast.FunctionDef,
                               _ast.AsyncFunctionDef,
                               _ast.ClassDef)):
            if node is not tree:
                bind([node.name], unknown=True)
        elif isinstance(node, _ast.Import):
            for a in node.names:
                bind([a.asname or a.name.split(".")[0]],
                     unknown=True)
        elif isinstance(node, _ast.ImportFrom):
            for a in node.names:
                if a.name != "*":
                    bind([a.asname or a.name], unknown=True)
        elif isinstance(node, (_ast.Global, _ast.Nonlocal)):
            bind(list(node.names), unknown=True)
        elif match_types and isinstance(node, match_types):
            name = getattr(node, "name", None) or \
                getattr(node, "rest", None)
            if name:
                bind([name], unknown=True)
    # Unambiguous: candidate elimination.  Start from names ever
    # assigned from exactly one parameter and never unknown-bound;
    # remove any name with an assignment whose source is not a
    # never-rebound parameter or a surviving alias of it.  Seeding
    # elimination with the unknown-bound names already excluded
    # (rather than popping them afterwards) is what propagates
    # invalidation downstream: ``d = c`` drops in the fixed point
    # once ``c`` is not a surviving alias, and so does every name
    # assigned from ``d``.  Order-independent by construction.
    # Parameter names are roots, never unambiguous aliases: a
    # rebound parameter may hold its own argument or another's.
    aliases = {name: next(iter(idxs)) for name, idxs in ever.items()
               if len(idxs) == 1 and name not in params
               and name not in unknown_bound}
    changed = True
    while changed:
        changed = False
        for name, value in pairs:
            if name not in aliases:
                continue
            idx = aliases[name]
            ok = isinstance(value, _ast.Name) and (
                (value.id in params and value.id not in bound
                 and params.index(value.id) == idx)
                or aliases.get(value.id) == idx)
            if not ok:
                del aliases[name]
                changed = True
    return aliases, ever


def alias_sets(tree, roots):
    """Name -> set of root names it may alias, transitively.

    For abstract-memory style analyses keyed by container root
    name rather than parameter index.  Fixed point over
    name->name assignments, any source order, branches included
    (may-alias: union over paths).
    """
    sets = {r: {r} for r in roots}
    pairs = [(n, v.id) for n, v in _assignment_pairs(tree)
             if isinstance(v, _ast.Name)]
    changed = True
    while changed:
        changed = False
        for name, src in pairs:
            if src in sets:
                cur = sets.setdefault(name, set())
                if not sets[src] <= cur:
                    cur.update(sets[src])
                    changed = True
                # Roots learn their aliases too, so a store
                # through any member joins every root.
                for root in list(cur):
                    rset = sets.setdefault(root, {root})
                    if name not in rset:
                        rset.add(name)
                        changed = True
    return sets
