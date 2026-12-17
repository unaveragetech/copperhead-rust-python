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
  not re-inspect the object.
"""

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
        if sys.implementation.name != "cpython" or \
                ctypes.sizeof(ctypes.c_void_p) != 8:
            _POINTER_SCAN_OK = False
            return None
        np = _load_numpy()
        if np is None:
            _POINTER_SCAN_OK = False
            return None
        types = list(map(type, values))
        if not types:
            return np.empty(0, dtype=np.uint64), types
        ob_item = ctypes.c_void_p.from_address(id(types) + 24).value
        arr = np.ctypeslib.as_array(
            (ctypes.c_uint64 * len(types)).from_address(ob_item))
        if _POINTER_SCAN_OK is None:
            probe = [float, int, str]
            probe_item = ctypes.c_void_p.from_address(
                id(probe) + 24).value
            probe_arr = np.ctypeslib.as_array(
                (ctypes.c_uint64 * 3).from_address(probe_item))
            _POINTER_SCAN_OK = bool(
                (probe_arr == [id(float), id(int), id(str)]).all())
            if not _POINTER_SCAN_OK:
                return None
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
    ('list'|'tuple', first_elem_type_name|None, len),
    ('dict', first_key_type_name|None, len),
    ('ndarray', dtype_str, kind, ndim, shape, layout, writeable,
     hasobject), ('numpy_scalar', dtype_str, kind),
    ('typed_dict',), ('typed_list',), ('unsupported', type_name).

    ``type_name`` for unsupported objects is read from the type
    object only for messages/keys; it is never trusted as identity
    (two distinct fake classes share a descriptor, and both are
    simply unsupported).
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
                type(a[0]).__name__ if a else None, len(a))
    if t is dict:
        return ("dict", type(next(iter(a))).__name__ if a else None,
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
    return ("unsupported", t.__name__)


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
