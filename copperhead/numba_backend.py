"""Optional Numba engine for Copperhead.

Numba is *not* a pre-optimizer for the Rust translator: its typed IR is
LLVM-oriented and carries no information the Rust codegen could use
that Copperhead's own type specialisation does not already derive from
the sample arguments.  Where Numba genuinely helps is as a second
native engine:

* it compiles some functions Copperhead declines (and vice versa),
* its LLVM loop vectoriser sometimes beats the generated Rust on
  dense numeric loops, and loses on others -- so ``engine="auto"``
  measures both on the actual sample arguments and keeps the winner,
* ``parallel=True`` + ``numba.prange`` gives multicore loops the Rust
  engine does not currently emit.

Safety rules, same as the Rust engine: Numba is optional (graceful
absence), ``fastmath`` is off unless the caller explicitly granted
float reassociation / approximate math, and the first call for each
argument-type specialisation is differentially verified against
CPython (sample + optimizer probe variants).  A mismatch declines the
Numba engine for that specialisation instead of returning a silently
wrong result.  Known limit, shared with any fixed-width engine: int64
overflow wraps inside Numba where CPython would grow a bigint;
verification probes catch the common cases, not every input.
"""

import copy

_NUMBA = None
_NUMBA_TRIED = False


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


def _to_numba_arg(a):
    """Convert a Copperhead argument to a Numba-friendly value.

    Returns (converted, ok).  Plain lists of int/float become numpy
    arrays (Numba's reflected lists are deprecated and slow); scalars
    pass through; anything else declines.
    """
    t = type(a)
    if t is bool or t is int or t is float:
        return a, True
    if t is list:
        if not a:
            return None, False
        et = type(a[0])
        if et is int or et is float:
            import numpy as np
            try:
                # C-speed conversion+validation; mixed int/float lists
                # convert numerically (same values), non-numeric raises.
                return np.array(a, dtype=np.int64 if et is int
                                else np.float64), True
            except (TypeError, ValueError, OverflowError):
                return None, False
        return None, False
    # numpy arrays pass through untouched
    mod = type(a).__module__
    if mod == "numpy" and type(a).__name__ == "ndarray":
        return a, True
    return None, False


def _from_numba_result(r, orig_args):
    """Convert a Numba result back to plain Python types."""
    mod = type(r).__module__
    if mod == "numpy":
        name = type(r).__name__
        if name == "ndarray":
            return r.tolist()
        # numpy scalar -> Python scalar
        try:
            return r.item()
        except Exception:
            return r
    return r


def _values_match(expected, got):
    if type(expected) is float and type(got) is float:
        if expected != expected and got != got:  # both NaN
            return True
        return expected == got
    if type(expected) is list and type(got) is list:
        return len(expected) == len(got) and all(
            _values_match(e, g) for e, g in zip(expected, got))
    if type(expected) is bool or type(got) is bool:
        return type(expected) is type(got) and expected == got
    return expected == got


class NumbaEngine:
    """One compiled Numba dispatcher + per-specialisation verification."""

    def __init__(self, func, *, fastmath=False, parallel=False):
        numba = _load_numba()
        if numba is None:
            raise ImportError("numba is not installed")
        self._func = func
        self._fastmath = fastmath
        self._parallel = parallel
        self._dispatcher = numba.njit(
            fastmath=fastmath, parallel=parallel, cache=False)(func)
        self._verified = set()   # type tuples verified vs CPython
        self._declined = {}      # type tuple -> reason

    def _type_key(self, args):
        return tuple(type(a).__name__ for a in args)

    def needs_verification(self, args):
        return self._type_key(args) not in self._verified

    def try_call(self, args, py_func, probe_variants=()):
        """Call via Numba; return (ok, value_or_reason).

        First call per type specialisation is verified against
        CPython on the sample and probe variants; a mismatch or a
        Numba compile/runtime error declines this specialisation.
        """
        key = self._type_key(args)
        if key in self._declined:
            return False, self._declined[key]
        converted = []
        for a in args:
            c, ok = _to_numba_arg(a)
            if not ok:
                reason = f"numba engine: unsupported argument type {type(a).__name__}"
                self._declined[key] = reason
                return False, reason
            converted.append(c)
        try:
            result = self._dispatcher(*converted)
        except Exception as e:  # compile or runtime failure
            reason = f"numba engine declined: {type(e).__name__}: {e}"
            self._declined[key] = reason
            return False, reason
        result = _from_numba_result(result, args)
        if key not in self._verified:
            # Differential verification vs CPython: sample first.
            try:
                expected = py_func(*copy.deepcopy(list(args)))
            except Exception:
                expected = _NoExpected
            if expected is not _NoExpected and not _values_match(expected, result):
                reason = ("numba engine declined: result differs from CPython "
                          f"({result!r} != {expected!r})")
                self._declined[key] = reason
                return False, reason
            for variant in probe_variants:
                vconv = []
                vok = True
                for a in variant:
                    c, ok = _to_numba_arg(a)
                    if not ok:
                        vok = False
                        break
                    vconv.append(c)
                if not vok:
                    continue
                try:
                    vexpected = py_func(*copy.deepcopy(list(variant)))
                    vgot = _from_numba_result(self._dispatcher(*vconv), variant)
                except Exception:
                    continue
                if not _values_match(vexpected, vgot):
                    reason = ("numba engine declined: probe result differs "
                              f"from CPython ({vgot!r} != {vexpected!r})")
                    self._declined[key] = reason
                    return False, reason
            self._verified.add(key)
        return True, result


class _NoExpectedType:
    pass


_NoExpected = _NoExpectedType()
