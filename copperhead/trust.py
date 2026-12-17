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


# ---------------------------------------------------------------------------
# Return provenance / identity analysis (shared by every engine)
# ---------------------------------------------------------------------------
#
# Native engines reconstruct results by value.  That is exact for
# computed values, but Python also guarantees *identity* for some
# returns: ``return a[0]`` is the stored element object,
# ``return min(a, b)`` is one of the operands, ``x, y = a;
# return x`` is an element, and ``return (a, a)`` shares one
# mutable object twice.  Reconstructing those by value silently
# breaks ``is`` (and mutation through one alias of a shared
# result).  This analysis produces provenance descriptors for
# every return/yield; engines evaluate them against the actual
# arguments and decline native execution when identity is
# observable but cannot be reconstructed.  Ndarray elements are
# exempt: ``arr[0]`` manufactures a fresh NumPy scalar each time,
# so there is no stored object whose identity could be lost.

def _nested_tag(tag):
    kind = tag[0]
    if kind.startswith("nested_"):
        return tag
    return ("nested_" + kind,) + tag[1:]


def _element_tag(tag):
    kind = tag[0]
    if kind == "param":
        return ("element", tag[1])
    if kind in ("element", "nested_element"):
        return tag if kind == "element" else ("element", tag[1])
    if kind in ("local", "local_value"):
        return ("element_local", tag[1])
    if kind in ("builtin", "concat_element"):
        return ("element_unknown",)
    return ("element_unknown",)


def _concat_tags(tags):
    """Element provenance of a container concatenation/repetition.

    ``a + b`` / ``a * 3`` build a fresh container holding the
    *same* element objects.  Provenance alone does not know
    whether a parameter is a container or a scalar (``a + b``
    on floats is arithmetic), so the descriptor keeps the
    operand tag and identity_risk_for_args decides from the
    actual argument type.  Nested tags (elements of a local
    literal) already describe element identity and pass through.
    """
    out = set()
    for t in tags:
        if t[0].startswith("nested_") or t[0] == "concat_element":
            out.add(t)
        elif t[0] in ("param", "element", "local"):
            out.add(("concat_element", t))
        # Unknown (global / unknown-call result): no provenance
        # to track; x * GLOBAL_K is arithmetic, not repetition.
    return out


def return_provenance(tree, params):
    """Provenance descriptors for all return/yield values.

    Returns a frozenset of descriptor tuples: ``("param", i)``
    direct parameter return, ``("element", i)`` stored element of
    parameter ``i`` (subscript / unpack / min-max / dict.get),
    ``("nested_*", ...)`` the same inside a returned container,
    ``("shared", name)`` a repeated name/subscript inside one
    returned structure, ``("local", name)`` a local container.
    Flow-insensitive union over assignments, like alias_analysis.
    """
    if tree is None:
        return frozenset()
    params = list(params)
    # name -> provenance tags of its value
    prov = {name: {("param", i)} for i, name in enumerate(params)}

    def expr_tags(node, depth=0):
        if node is None or depth > 12:
            return set()
        if isinstance(node, _ast.Name):
            return set(prov.get(node.id, {("unknown",)}))
        if isinstance(node, _ast.Constant):
            return set()
        if isinstance(node, _ast.Subscript):
            base = expr_tags(node.value, depth + 1)
            if isinstance(node.slice, _ast.Slice):
                # Slice is a fresh container of the same elements.
                return {_nested_tag(_element_tag(t)) for t in base}
            return {_element_tag(t) for t in base}
        if isinstance(node, _ast.Starred):
            return expr_tags(node.value, depth + 1)
        if isinstance(node, _ast.IfExp):
            return expr_tags(node.body, depth + 1) | \
                expr_tags(node.orelse, depth + 1)
        if isinstance(node, _ast.BoolOp):
            out = set()
            for v in node.values:
                out |= expr_tags(v, depth + 1)
            return out
        if isinstance(node, (_ast.Tuple, _ast.List, _ast.Set)):
            out = set()
            for elt in node.elts:
                out |= {_nested_tag(t)
                        for t in expr_tags(elt, depth + 1)}
            return out
        if isinstance(node, _ast.Dict):
            out = set()
            for k in node.keys:
                if k is not None:
                    out |= {_nested_tag(t)
                            for t in expr_tags(k, depth + 1)}
            for v in node.values:
                out |= {_nested_tag(t)
                        for t in expr_tags(v, depth + 1)}
            return out
        if isinstance(node, _ast.Call):
            func = node.func
            if isinstance(func, _ast.Name):
                name = func.id
                if name in ("min", "max"):
                    if len(node.args) == 1:
                        # Selection from a container: an element,
                        # or the default= object when empty.
                        out = {_element_tag(t) for t in
                               expr_tags(node.args[0], depth + 1)}
                        for kw in node.keywords:
                            if kw.arg == "default":
                                out |= expr_tags(kw.value, depth + 1)
                        return out
                    out = set()
                    for a in node.args:
                        out |= expr_tags(a, depth + 1)
                    return out
                if name in ("int", "float", "abs", "str", "bytes",
                            "round") and node.args:
                    # Identity-preserving builtins, conditionally:
                    # int(x) is x for exact int, float(x) is x for
                    # exact float, abs/round(x) is x for exact int
                    # (abs only when non-negative; abs(float) is a
                    # fresh float), str/bytes(x) is x for exact
                    # str/bytes.  The descriptor carries the inner
                    # provenance; risk evaluation checks the actual
                    # argument type/value per call, so a warmed
                    # conversion call cannot bless a later identity
                    # call of the same specialisation.
                    return {("builtin", name, t) for t in
                            expr_tags(node.args[0], depth + 1)}
                if name in ("list", "tuple", "set", "frozenset",
                            "sorted", "reversed", "dict"):
                    out = set()
                    for a in node.args:
                        out |= {_nested_tag(_element_tag(t))
                                for t in expr_tags(a, depth + 1)}
                    return out
                if name in ("len", "bool",
                            "ord", "sum",
                            "range", "enumerate", "zip", "type",
                            "isinstance", "repr", "hash", "id",
                            "format", "ascii", "chr", "hex", "oct",
                            "bin", "divmod", "pow", "complex",
                            "bytearray", "memoryview"):
                    return set()
                # Unknown call: may return an argument/element.
                out = set()
                for a in node.args:
                    out |= expr_tags(a, depth + 1)
                return out or {("unknown",)}
            if isinstance(func, _ast.Attribute):
                base = expr_tags(func.value, depth + 1)
                if func.attr in ("get", "pop", "setdefault"):
                    # Stored element, or the default object.
                    out = {_element_tag(t) for t in base}
                    if len(node.args) > 1:
                        out |= expr_tags(node.args[1], depth + 1)
                    return out
                if func.attr in ("keys", "items"):
                    # Key objects themselves are stored identity.
                    return {("nested_key_element", t[1])
                            if t[0] == "param" else
                            _nested_tag(_element_tag(t))
                            for t in base}
                if func.attr in ("values", "copy", "tolist"):
                    return {_nested_tag(_element_tag(t))
                            for t in base}
                if func.attr in ("item",):
                    return set()
                return set()
            return {("unknown",)}
        if isinstance(node, _ast.BinOp):
            # Container concatenation / repetition keeps element
            # identity: a+b and a*3 hold the same element objects
            # (repeatedly, for repetition).  Scalar +/* is
            # arithmetic; the concat_element descriptor lets risk
            # evaluation distinguish by actual argument type.
            if isinstance(node.op, (_ast.Add, _ast.Mult)):
                return (_concat_tags(expr_tags(node.left, depth + 1)) |
                        _concat_tags(expr_tags(node.right, depth + 1)))
            return set()
        if isinstance(node, (_ast.ListComp, _ast.SetComp,
                             _ast.GeneratorExp)):
            out = set()
            for gen in node.generators:
                out |= {_element_tag(t)
                        for t in expr_tags(gen.iter, depth + 1)}
            # Element expression may transform; only a bare name
            # (the loop target) keeps element identity.
            if isinstance(node.elt, _ast.Name):
                return {_nested_tag(t) for t in out}
            return set()
        if isinstance(node, _ast.DictComp):
            return set()
        return set()

    # Fixed-point propagation through assignments / unpacking /
    # for-targets.  Union over paths (may-provenance).
    changed = True
    rounds = 0
    while changed and rounds < 20:
        changed = False
        rounds += 1

        def bind(name, tags):
            nonlocal changed
            cur = prov.setdefault(name, set())
            if not tags <= cur:
                cur.update(tags)
                changed = True

        for node in _ast.walk(tree):
            if isinstance(node, _ast.Assign):
                for t in node.targets:
                    if isinstance(t, _ast.Name):
                        tags = expr_tags(node.value)
                        if isinstance(node.value,
                                      (_ast.List, _ast.Dict,
                                       _ast.Set, _ast.ListComp,
                                       _ast.SetComp, _ast.DictComp)):
                            tags = tags | {("local", t.id)}
                        elif not tags:
                            tags = {("local_value", t.id)}
                        bind(t.id, tags)
                    elif isinstance(t, (_ast.Tuple, _ast.List)):
                        if isinstance(node.value,
                                      (_ast.Tuple, _ast.List)) and \
                                len(t.elts) == len(node.value.elts) \
                                and len(node.targets) == 1:
                            for te, ve in zip(t.elts,
                                              node.value.elts):
                                for nm in _target_names(te):
                                    bind(nm, expr_tags(ve) or
                                         {("local_value", nm)})
                        else:
                            src = expr_tags(node.value)
                            tags = {_element_tag(x) for x in src}
                            for nm in _target_names(t):
                                bind(nm, tags or
                                     {("local_value", nm)})
            elif isinstance(node, _ast.AnnAssign) and \
                    node.value is not None and \
                    isinstance(node.target, _ast.Name):
                bind(node.target.id,
                     expr_tags(node.value) or
                     {("local_value", node.target.id)})
            elif isinstance(node, _ast.NamedExpr) and \
                    isinstance(node.target, _ast.Name):
                bind(node.target.id,
                     expr_tags(node.value) or
                     {("local_value", node.target.id)})
            elif isinstance(node, (_ast.For, _ast.AsyncFor,
                                   _ast.comprehension)):
                src = expr_tags(node.iter)
                tags = {_element_tag(x) for x in src}
                for nm in _target_names(node.target):
                    bind(nm, tags or {("local_value", nm)})
            elif isinstance(node, _ast.AugAssign) and \
                    isinstance(node.target, _ast.Name):
                # Scalar augassign computes a new value; container
                # augassign keeps the container.  Union is the
                # conservative may-provenance either way, but a
                # pure scalar param must not stay "param" (that
                # was the stale-alias bug): mark local_value and
                # drop the direct param tag for this name.
                nm = node.target.id
                cur = prov.get(nm, set())
                new = {t for t in cur
                       if t[0] in ("local", "nested_param",
                                   "nested_element",
                                   "concat_element")}
                # Container augassign (x += y / x *= n) keeps the
                # container and gains the other side's elements.
                if isinstance(node.op, (_ast.Add, _ast.Mult)) and \
                        any(t[0] in ("local", "param",
                                     "nested_param",
                                     "nested_element",
                                     "concat_element")
                            for t in cur):
                    # Only a container target gains elements;
                    # scalar accumulation (s += x) is arithmetic.
                    new |= _concat_tags(expr_tags(node.value))
                new.add(("local_value", nm))
                if new != cur:
                    prov[nm] = new
                    changed = True

    descriptors = set()
    for node in _ast.walk(tree):
        value = None
        if isinstance(node, _ast.Return):
            value = node.value
        elif isinstance(node, (_ast.Yield, _ast.YieldFrom)):
            value = node.value
        if value is None:
            continue
        descriptors |= expr_tags(value)
        # Repeated name/subscript inside one returned structure:
        # sharing is observable even for a local computed scalar.
        if isinstance(value, (_ast.Tuple, _ast.List, _ast.Set,
                              _ast.Dict)):
            # Only a name/subscript appearing as a bare element
            # (or dict key/value) twice shares identity; a name
            # merely read twice inside computations (x, x*2.0)
            # does not.
            seen = {}

            def visit(node):
                if isinstance(node, (_ast.Tuple, _ast.List,
                                     _ast.Set)):
                    for elt in node.elts:
                        visit(elt)
                elif isinstance(node, _ast.Dict):
                    for k in node.keys:
                        if k is not None:
                            visit(k)
                    for v in node.values:
                        visit(v)
                elif isinstance(node, _ast.Name):
                    key = ("name", node.id)
                    seen[key] = seen.get(key, 0) + 1
                elif isinstance(node, _ast.Subscript):
                    try:
                        key = ("sub", _ast.dump(node))
                    except Exception:
                        return
                    seen[key] = seen.get(key, 0) + 1

            visit(value)
            for (kind, name), count in seen.items():
                if count > 1:
                    descriptors.add(("shared", name))
            # Shared local provenance through alias names:
            # x = a + 1.0; y = x; return (x, y) -- the two
            # elements carry the same local_value tag even though
            # the names differ, and native reconstruction would
            # make two distinct floats.  Count provenance tags
            # with multiplicity over the returned structure.
            counts = {}

            def count_visit(node):
                if isinstance(node, (_ast.Tuple, _ast.List,
                                     _ast.Set)):
                    for elt in node.elts:
                        count_visit(elt)
                elif isinstance(node, _ast.Dict):
                    for k in node.keys:
                        if k is not None:
                            count_visit(k)
                    for v in node.values:
                        count_visit(v)
                else:
                    for t in expr_tags(node):
                        counts[t] = counts.get(t, 0) + 1

            count_visit(value)
            for t, count in counts.items():
                if count > 1 and t[0] in (
                        "nested_local_value", "nested_local",
                        "local_value", "local",
                        # x = a + 1.0; y = x; return (x, y):
                        # both elements carry the same computed-
                        # value provenance tag.  Two separate
                        # computations with the same tag decline
                        # conservatively -- sharing cannot be
                        # disproven flow-insensitively.
                        "nested_concat_element", "concat_element",
                        "nested_builtin", "builtin"):
                    descriptors.add(("shared_local", t[-1]))
    # Mutation provenance: storing an identity-bearing object
    # into a container (a[0] = b, a.append(b), a['x'] = b[0])
    # makes that object's identity caller-visible through the
    # container.  By-value copy-back reconstructs an equal but
    # distinct object -- or worse, reuses the equal-valued object
    # already stored there (a[0] = b where a[0] == b but
    # a[0] is not b).  Descriptors record container + value
    # provenance for every store; risk evaluation declines when
    # the stored object has observable identity.
    def store_descriptors(container_node, value_node,
                          elements=False):
        out = set()
        for ct in expr_tags(container_node):
            vtags = expr_tags(value_node)
            if elements:
                vtags = {_element_tag(t) for t in vtags} | \
                    {t for t in vtags
                     if t[0].startswith("nested_")}
            for vt in vtags:
                out.add(("store", ct, vt))
        return out

    for node in _ast.walk(tree):
        if isinstance(node, (_ast.Assign, _ast.AnnAssign)):
            value = node.value
            if value is None:
                continue
            targets = node.targets if isinstance(
                node, _ast.Assign) else [node.target]
            for t in targets:
                for sub in _ast.walk(t):
                    if isinstance(sub, _ast.Subscript):
                        descriptors |= store_descriptors(
                            sub.value, value)
                        # The key object itself is stored too
                        # (dict keys; list indices are not stored).
                        if not isinstance(sub.slice, _ast.Slice):
                            for ct in expr_tags(sub.value):
                                for vt in expr_tags(sub.slice):
                                    descriptors.add(
                                        ("store_key", ct, vt))
                    elif isinstance(sub, _ast.Attribute):
                        descriptors.add(("store_unknown",))
        elif isinstance(node, _ast.Call) and \
                isinstance(node.func, _ast.Attribute):
            attr = node.func.attr
            base = node.func.value
            if attr in ("append", "insert", "add") and node.args:
                descriptors |= store_descriptors(
                    base, node.args[-1])
            elif attr in ("extend", "update") and node.args:
                descriptors |= store_descriptors(
                    base, node.args[0], elements=True)
            elif attr == "setdefault" and len(node.args) > 1:
                descriptors |= store_descriptors(
                    base, node.args[1])
                descriptors |= store_descriptors(
                    base, node.args[0])
    return frozenset(descriptors)


def object_provenance(tree, params):
    """Shared object-provenance IR for every engine.

    One analysis, consumed identically by the Rust guard, the
    Numba guard and the auto tournament/revalidation path, so a
    form one engine declines cannot slip through another (or
    through a cached auto choice warmed on identity-safe
    values).  Currently the return+mutation provenance
    descriptors of return_provenance().
    """
    return return_provenance(tree, params)


def _scalar_identity_observable(v):
    t = type(v)
    if t is float or t is str or t is bytes or t is complex:
        return True
    if t is int:
        # CPython caches -5..256 only; -6 is a fresh object.
        return not -5 <= v <= 256
    if is_exact(t, (list, dict, tuple, set, frozenset)) or \
            is_ndarray(v) or is_numpy_scalar(v):
        return True
    return False


def _element_identity_observable(a):
    """True if a stored element of ``a`` has observable identity."""
    t = type(a)
    if is_ndarray(a):
        return False  # fresh NumPy scalar per access
    if t is str or t is bytes:
        return False  # characters/ints are manufactured/cached
    if t is dict:
        vals = list(a.values())
    elif is_exact(t, (list, tuple, set, frozenset)):
        vals = a
    else:
        return True
    if not vals:
        return False
    # Homogeneous small ints are interned; anything else stored
    # in a container is an object whose identity a return of the
    # element would expose.
    if element_types_subset(vals, (int,)):
        try:
            return max(vals) > 256 or min(vals) < -5
        except Exception:
            return True
    if element_types_subset(vals, (bool, type(None))):
        return False
    return True


def _builtin_identity_observable(name, v):
    """True if builtin ``name(v)`` is ``v`` itself, observably."""
    t = type(v)
    if name in ("int", "round"):
        return t is int and _scalar_identity_observable(v)
    if name == "abs":
        return t is int and v >= 0 and \
            _scalar_identity_observable(v)
    if name == "float":
        return t is float
    if name == "str":
        return t is str
    if name == "bytes":
        return t is bytes
    return False


def _tag_identity_observable(tag, args):
    """True if provenance ``tag`` denotes an object whose identity
    native by-value reconstruction would lose for these args."""
    kind = tag[0]
    if kind.startswith("nested_"):
        return _tag_identity_observable(
            (kind[len("nested_"):],) + tag[1:], args)
    if kind == "param":
        i = tag[1]
        return i < len(args) and \
            _scalar_identity_observable(args[i])
    if kind == "element":
        i = tag[1]
        return i < len(args) and \
            _element_identity_observable(args[i])
    if kind == "key_element":
        i = tag[1]
        if i >= len(args) or type(args[i]) is not dict:
            return True
        keys = list(args[i].keys())
        if not keys:
            return False
        if element_types_subset(keys, (int,)):
            return max(keys) > 256 or min(keys) < -5
        if element_types_subset(keys, (bool, type(None))):
            return False
        return True
    if kind == "builtin":
        name, inner = tag[1], tag[2]
        if inner[0] == "param" and inner[1] < len(args):
            return _builtin_identity_observable(
                name, args[inner[1]])
        if inner[0] == "element" and inner[1] < len(args):
            a = args[inner[1]]
            if is_ndarray(a) or type(a) in (str, bytes):
                return False
            vals = (list(a.keys()) + list(a.values())
                    if type(a) is dict else
                    list(a) if is_exact(
                        type(a), (list, tuple, set, frozenset))
                    else [])
            return any(_builtin_identity_observable(name, v)
                       for v in vals)
        # Local/unknown inner: identity vs the local is only
        # observable if also shared/returned, which the shared
        # descriptors cover; unknown fails closed.
        return inner[0] in ("unknown", "element_unknown")
    if kind == "concat_element":
        inner = tag[1]
        if inner[0] == "param" and inner[1] < len(args):
            a = args[inner[1]]
            return type(a) in (list, tuple) and \
                _element_identity_observable(a)
        if inner[0] == "element":
            # a[0] + b[0]: concatenation only if the elements
            # are themselves containers; scalar element
            # arithmetic carries no element identity.
            i = inner[1]
            if i >= len(args):
                return True
            a = args[i]
            vals = (list(a.values()) if type(a) is dict else
                    list(a) if is_exact(
                        type(a), (list, tuple, set, frozenset))
                    else [])
            return any(type(v) in (list, tuple) and
                       _element_identity_observable(v)
                       for v in vals)
        if inner[0] == "unknown":
            return True
        return False    # local container: nested tags cover it
    if kind in ("unknown", "element_unknown"):
        return True
    return False        # local / local_value / element_local


def identity_risk_for_args(descriptors, args,
                           allow_direct_param=False):
    """Decline reason if native reconstruction would lose identity.

    Evaluated per call against the actual arguments: a cached
    specialisation / auto choice warmed on identity-safe values
    (small ints, unequal assignment, abs of a negative) must not
    bless a later call whose identity is observable.

    ``allow_direct_param``: the engine identity-maps a sole direct
    parameter return (Numba), so ``("param", i)`` alone is safe.
    """
    for desc in descriptors:
        kind = desc[0]
        if kind == "param" and allow_direct_param:
            continue
        if kind in ("shared", "shared_local", "store_unknown"):
            return ("shared/local object identity inside a "
                    "returned structure cannot be reconstructed "
                    "by value")
        if kind in ("store", "store_key"):
            _k, container_tag, value_tag = desc
            # Ndarray stores convert to the dtype scalar: the
            # stored object's identity is not retained.
            if container_tag[0] == "param" and \
                    container_tag[1] < len(args) and \
                    is_ndarray(args[container_tag[1]]):
                continue
            if kind == "store_key":
                # Only dict keys are stored objects.  Str/bytes/
                # small-int keys reconstruct to the interned/
                # cached object; other key objects (float,
                # tuple, big int) keep identity observably.
                if container_tag[0] == "param" and \
                        container_tag[1] < len(args) and \
                        type(args[container_tag[1]]) is not dict:
                    continue
                if value_tag[0] == "param" and \
                        value_tag[1] < len(args) and \
                        type(args[value_tag[1]]) in (str, bytes):
                    continue
            # Storing a computed local into a container exposes
            # no second reference; storing a parameter / stored
            # element / identity-builtin result does -- copy-back
            # would substitute an equal-but-distinct object (or
            # reuse the equal object already there).
            if value_tag[0] in ("local", "local_value",
                                "element_local",
                                "nested_local",
                                "nested_local_value"):
                continue
            if _tag_identity_observable(value_tag, args):
                return ("identity of an object stored into a "
                        "container (assignment / append / "
                        "setdefault) cannot be reconstructed "
                        "by value")
            continue
        if _tag_identity_observable(desc, args):
            return ("object identity (parameter / stored element "
                    "/ selection / identity builtin / container "
                    "concatenation) cannot be reconstructed "
                    "by value")
    return None
