"""Autotuner: measured tournament between verified engine candidates.

Candidates are callables that have *already* passed semantic
verification against CPython (the caller guarantees this; the tuner
never trades correctness for speed).  Timing is interleaved
(round-robin, rotating order) with median-of-reps, so drift or a
single slow rep cannot crown the wrong engine, and candidates are
the full production dispatch path, so conversion/guard/copy-back
overhead is measured, not hidden.

Argument eligibility is checked *before* any copying: deep-copying
an unsupported object would execute its ``__deepcopy__`` -- user
code the real call may never run.  Only exact builtin scalars,
exact list/tuple/dict containers of them (bounded nesting), and
exact NumPy arrays/scalars are tournament-eligible; anything else
runs the original function exactly once.

Candidate protocol: a candidate may return a plain value (any
value, including a legitimate ``(False, x)`` tuple -- that is a
result, not a failure signal), or a :class:`CandidateOutcome`
wrapper to report success/failure explicitly.  Only the wrapper
type is interpreted; there is no tuple-shape heuristic.
"""
import copy
import itertools
import math
import statistics
import struct
import time
import warnings
from typing import NamedTuple

from .trust import (classify as _trust_classify,
                    element_types_subset,
                    eligible_descriptor, is_exact, is_ndarray,
                    is_numpy_scalar)

_EXACT_SCALARS = (int, float, bool, str, bytes, type(None))
# Bound on identity-graph comparison work: beyond this many
# (expected, actual) pairs the outcome is treated as a mismatch
# (fail closed -- the candidate is disqualified, never crowned on
# an unverified outcome).  Cycles terminate via the identity maps
# long before this bound; it caps pathological huge/deep results.
_MAX_GRAPH_PAIRS = 1_000_000
# Bound on pairwise ndarray buffer-sharing checks (quadratic).
_MAX_SHARING_ARRAYS = 64


class CandidateOutcome(NamedTuple):
    """Explicit candidate success/failure report.

    ``CandidateOutcome.success(value)`` / ``CandidateOutcome(True,
    value)``: the candidate succeeded and produced ``value`` (which
    may itself be ``(False, x)`` or even another CandidateOutcome).
    ``CandidateOutcome.failure(reason)`` / ``CandidateOutcome(False,
    reason=...)``: the candidate declined/failed and must not win,
    however fast it returned.

    Returning a CandidateOutcome always means this protocol; a
    candidate whose genuine result *is* a CandidateOutcome must
    wrap it: ``CandidateOutcome.success(that_outcome)``.
    """

    ok: bool
    value: object = None
    reason: object = None

    @classmethod
    def success(cls, value=None):
        return cls(True, value)

    @classmethod
    def failure(cls, reason=None):
        return cls(False, None, reason)


def _unwrap_outcome(result):
    """(ok, value) for a candidate return; plain values succeed."""
    if isinstance(result, CandidateOutcome):
        return bool(result.ok), result.value
    return True, result


def args_eligible(args, _depth=0, _budget=None):
    """True if args may be copied/tournamented without user code.

    Bounded: nesting depth and total container count are capped;
    large flat containers are checked at C speed via element type
    *ids* (hashing/comparing type objects would run metaclass
    hooks) so a 200k-element list stays cheap.  Classification is
    the shared trusted classifier: exact type identity before any
    attribute access, structured dtypes with object fields
    (``dtype.hasobject``) rejected like plain object dtype.
    """
    if _budget is None:
        _budget = [1000]
    if _depth > 6:
        return False
    container_types = _EXACT_SCALARS + (list, tuple, dict)
    for a in args:
        t = type(a)
        if is_exact(t, _EXACT_SCALARS):
            continue
        if t is list or t is tuple:
            if _budget[0] <= 0:
                return False
            _budget[0] -= 1
            if not a:
                continue
            if element_types_subset(a, _EXACT_SCALARS):
                continue
            if element_types_subset(a, container_types):
                if not args_eligible(
                        [x for x in a
                         if is_exact(type(x), (list, tuple, dict))],
                        _depth + 1, _budget):
                    return False
                continue
            return False
        if t is dict:
            if _budget[0] <= 0:
                return False
            _budget[0] -= 1
            if not a:
                continue
            if not element_types_subset(a, _EXACT_SCALARS):
                return False
            if element_types_subset(a.values(), _EXACT_SCALARS):
                continue
            if element_types_subset(a.values(), container_types):
                if not args_eligible(
                        [x for x in a.values()
                         if is_exact(type(x), (list, tuple, dict))],
                        _depth + 1, _budget):
                    return False
                continue
            return False
        # Exact ndarray / NumPy scalar via the trusted classifier;
        # object-bearing dtypes (incl. structured hasobject) are
        # ineligible because deepcopy would execute element code.
        if eligible_descriptor(_trust_classify(a)):
            if is_ndarray(a):
                # Buffer graph must be preservable: base chain
                # must end at an owning ndarray.  Arrays backed
                # by bytes/memoryview/other objects are rejected
                # rather than silently detached by deepcopy.
                base = a.base
                while is_ndarray(base):
                    base = base.base
                if base is not None:
                    return False
            continue
        return False
    return True


def _validate_readonly_indices(args, readonly_indices):
    """Normalised frozenset of shared/readonly argument indices.

    Negative indices count from the end, as usual.  Bools, non-ints
    and out-of-range indices raise ValueError before any candidate
    runs -- a silently mis-shared mutable argument would corrupt
    every repetition.
    """
    if readonly_indices is None:
        return frozenset()
    n = len(args)
    out = set()
    try:
        iterator = iter(readonly_indices)
    except TypeError:
        raise ValueError(
            "readonly_indices must be an iterable of indices")
    for i in iterator:
        if type(i) is not int:  # bool is not an index here
            raise ValueError(
                "readonly_indices entries must be ints, got %r" % (i,))
        j = i + n if i < 0 else i
        if not 0 <= j < n:
            raise ValueError(
                "readonly index %r out of range for %d args" % (i, n))
        out.add(j)
    return frozenset(out)


def _copy_args(args, readonly):
    """Fresh argument list; readonly indices share the original.

    Assumes eligibility and indices already validated.  The caller
    promises no candidate (reference included) mutates a readonly
    argument or anything reachable from it, and that readonly
    arguments are not aliased into mutable ones; sharing then
    cannot leak state between repetitions, and a large readonly
    argument costs no deepcopy per rep.

    Aliasing among the copied arguments is preserved (one deepcopy
    memo), and a copied argument that contains a readonly argument
    as a subobject keeps referencing the shared original (the memo
    is seeded with it), so identity shape matches the real call.
    One exception: if the *same object* sits at both a readonly
    and a mutable index, it is copied like a mutable argument --
    sharing it would let a candidate mutate the caller's object
    through the mutable index.  Both indices then see the one
    shared copy, preserving their aliasing.
    """
    shared = {i for i in readonly
              if not any(j not in readonly and args[j] is args[i]
                         for j in range(len(args)))}
    # Ndarray buffer graph: deepcopy detaches views from their
    # base (a view copy becomes an independent array), losing
    # strides/writeability/view-mapping semantics the tournament
    # is supposed to verify.  Reconstruct views over one copied
    # root buffer per ultimate base instead.  A readonly argument
    # whose buffer is shared with a copied argument cannot stay
    # shared either -- candidate mutation through the copy would
    # leak into the caller's buffer.
    def reachable_arrays(root):
        out, seen, stack = [], set(), [root]
        while stack:
            node = stack.pop()
            if is_ndarray(node):
                if id(node) not in seen:
                    seen.add(id(node))
                    out.append(node)
            elif type(node) in (list, tuple):
                if id(node) not in seen:
                    seen.add(id(node))
                    stack.extend(node)
            elif type(node) is dict:
                if id(node) not in seen:
                    seen.add(id(node))
                    stack.extend(node.keys())
                    stack.extend(node.values())
        return out

    per_index = [reachable_arrays(a) for a in args]
    if shared and any(per_index):
        try:
            import numpy as _np
            for i in list(shared):
                for j in range(len(args)):
                    if j in shared:
                        continue
                    if any(_np.shares_memory(x, y)
                           for x in per_index[i]
                           for y in per_index[j]):
                        shared.discard(i)
                        break
        except Exception:
            shared = set()
    memo = {id(args[i]): args[i] for i in shared}
    copied_arrays = []
    for i, arrs in enumerate(per_index):
        if i not in shared:
            copied_arrays.extend(arrs)
    if copied_arrays:
        import numpy as _np
        # Reconstruct the full base chain, not just a view over
        # the root: intermediate bases have their own shape /
        # strides / writeability / hidden contents, and
        # view.base identity is observable.  The ultimate root
        # copy preserves hidden contents outside every view;
        # its writeability is restored too (a readonly root
        # behind a view must not come back writeable).
        all_nodes = {}
        for arr in copied_arrays:
            node = arr
            while is_ndarray(node):
                all_nodes[id(node)] = node
                node = node.base
            ultimate = arr
            while is_ndarray(ultimate.base):
                ultimate = ultimate.base
            if ultimate.base is not None:
                raise ValueError(
                    "ndarray buffer graph cannot be preserved")
        # Roots first, then views in chain order (a view's
        # buffer is its immediate base copy, so .base matches).
        pending = [a for a in all_nodes.values()
                   if id(a) not in memo]
        while pending:
            progressed = False
            for arr in list(pending):
                if arr.base is None:
                    memo[id(arr)] = _np.array(
                        arr, copy=True, order="K")
                elif id(arr.base) in memo:
                    memo[id(arr)] = _np.ndarray(
                        arr.shape, dtype=arr.dtype,
                        buffer=memo[id(arr.base)],
                        offset=arr.ctypes.data -
                        arr.base.ctypes.data,
                        strides=arr.strides)
                else:
                    continue
                pending = [x for x in pending if x is not arr]
                progressed = True
            if not progressed:
                raise ValueError(
                    "ndarray buffer graph cannot be preserved")
        # Writeability after all views exist (a readonly root
        # must not block constructing its views).
        for arr in all_nodes.values():
            view = memo[id(arr)]
            if not arr.flags["WRITEABLE"]:
                view.flags.writeable = False
    return [args[i] if i in shared
            else copy.deepcopy(args[i], memo)
            for i in range(len(args))]


def safe_deepcopy_args(args, readonly_indices=()):
    """Deep-copy eligible args; raise ValueError if ineligible.

    Eligibility is proven first, so the copy can never execute
    user ``__deepcopy__``/``__reduce__`` code.  Indices listed in
    ``readonly_indices`` are shared, not copied (see _copy_args
    for the contract); the default copies everything.
    """
    readonly = _validate_readonly_indices(args, readonly_indices)
    if not args_eligible(args):
        raise ValueError("arguments are not tournament-eligible")
    return _copy_args(args, readonly)


def benchmark(fn, args, reps=5, readonly_indices=()):
    """Median-of-reps seconds for fn(*copied args); None on failure.

    ``fn`` receives the argument list, as in tournament().  A
    CandidateOutcome.failure (or an exception) is a failure; any
    plain return value -- including ``(False, x)`` -- is a success.
    ``readonly_indices`` arguments are shared across reps instead
    of deep-copied (default: everything copied, as before).

    Warnings are suppressed while timing: candidates run repeatedly
    on copies, and a warning the real call should emit once (e.g.
    NumPy overflow) must not be duplicated by the tournament.
    """
    if reps <= 0:
        return None
    readonly = _validate_readonly_indices(args, readonly_indices)
    if not args_eligible(args):
        raise ValueError("arguments are not tournament-eligible")
    times = []
    for _ in range(reps):
        a = _copy_args(args, readonly)
        t0 = time.perf_counter()
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                result = fn(a)
        except Exception:
            return None
        elapsed = time.perf_counter() - t0
        ok, _value = _unwrap_outcome(result)
        if not ok:
            return None
        times.append(elapsed)
    return statistics.median(times) if times else None


def _float_match(expected, actual):
    """Float equality; NaN payload/sign and signed zero strict.

    NaN payloads are observable (struct.pack / numpy view), so
    two NaNs match only with identical bit patterns -- sign
    alone let a candidate rewrite the payload and still verify.
    """
    if math.isnan(expected) or math.isnan(actual):
        return struct.pack(">d", expected) == \
            struct.pack(">d", actual)
    if expected != actual:
        return False
    # Equal and nonzero (or infinite): sign already agrees.
    return expected != 0.0 or \
        math.copysign(1.0, expected) == math.copysign(1.0, actual)


def _complex_match(expected, actual):
    return _float_match(expected.real, actual.real) and \
        _float_match(expected.imag, actual.imag)


def _numpy_scalar_match(expected, actual):
    """Exact-dtype NumPy scalar equality; signed zero is strict."""
    if expected.dtype != actual.dtype:
        return False
    kind = expected.dtype.kind
    try:
        import numpy as _np
        if kind == "f":
            if _np.isnan(expected) or _np.isnan(actual):
                # Payload-exact: raw bytes of the scalar.
                return expected.tobytes() == actual.tobytes()
            return bool(expected == actual) and \
                bool(_np.signbit(expected)) == \
                bool(_np.signbit(actual))
        if kind == "c":
            if _np.isnan(expected.real) or _np.isnan(actual.real) \
                    or _np.isnan(expected.imag) or \
                    _np.isnan(actual.imag):
                return expected.tobytes() == actual.tobytes()
            return _complex_match(complex(expected), complex(actual))
        if kind == "O":
            return expected is actual
        return bool(expected == actual)
    except Exception:
        return False


def _array_chain(arr):
    """[arr, base, ..., ultimate root] for exact ndarrays."""
    chain = []
    node = arr
    while is_ndarray(node):
        chain.append(node)
        node = node.base
    return chain


def _ndarray_match(expected, actual, metadata=True):
    """dtype/shape/value equality; NaN sign / signed zero strict.

    With ``metadata`` (tournament state comparison), strides,
    writeability and view/base mapping must also match: a
    contiguous copy is not a strided view, and a writeable copy
    is not a read-only array.  Internal value comparisons
    (Numba copy-back preflight) pass metadata=False, since the
    converted copy legitimately differs in layout.
    """
    if expected.dtype != actual.dtype or \
            expected.shape != actual.shape:
        return False
    if metadata:
        # Full base chain + ultimate root: shape/strides/
        # writeability/offset at every level, and the root's
        # hidden contents (elements outside the view are
        # caller-visible through the base and through later
        # mutation).  Comparing only the immediate base let a
        # candidate return a view over a different root buffer
        # with different hidden data / root writeability.
        echain, achain = _array_chain(expected), _array_chain(actual)
        if len(echain) != len(achain):
            return False
        if (expected.base is None) != (actual.base is None):
            return False
        if expected.base is not None and \
                not is_ndarray(expected.base) and \
                type(expected.base) is not type(actual.base):
            return False
        for e_node, a_node in zip(echain, achain):
            if e_node.dtype != a_node.dtype or \
                    e_node.shape != a_node.shape or \
                    e_node.strides != a_node.strides or \
                    bool(e_node.flags["WRITEABLE"]) != \
                    bool(a_node.flags["WRITEABLE"]):
                return False
            if is_ndarray(e_node.base) and is_ndarray(a_node.base):
                if e_node.ctypes.data - e_node.base.ctypes.data != \
                        a_node.ctypes.data - a_node.base.ctypes.data:
                    return False
        eroot, aroot = echain[-1], achain[-1]
        if eroot is not expected and \
                not _ndarray_match(eroot, aroot, metadata=False):
            return False
    kind = expected.dtype.kind
    if kind == "O":
        # Comparing object elements would run user __eq__.
        return expected is actual
    try:
        import numpy as _np
        if kind in ("f", "c"):
            # Byte equality: signed zero and NaN payloads strict.
            # (Long-double padding bytes are not value bits, so
            # oversized dtypes fall back to sign comparison.)
            if expected.dtype.itemsize <= (8 if kind == "f" else 16):
                return expected.tobytes() == actual.tobytes()
            if kind == "f":
                return bool(((_np.isnan(expected) &
                              _np.isnan(actual) &
                              (_np.signbit(expected) ==
                               _np.signbit(actual))) |
                             ((expected == actual) &
                              (_np.signbit(expected) ==
                               _np.signbit(actual)))).all())
            return _complex_match(
                complex(expected.flat[0]) if expected.size else 0j,
                complex(actual.flat[0]) if actual.size else 0j) \
                if expected.size <= 1 else bool(
                    (expected == actual).all())
        if kind == "V":
            # Structured/void: byte equality keeps signed zero and
            # NaN payloads strict (fail closed) without user code.
            return expected.tobytes() == actual.tobytes()
        return bool((expected == actual).all())
    except Exception:
        return False


def _leaf_match(expected, actual):
    """Non-container equality; exact types, signed zero strict.

    Unknown types (anything but exact scalars/complex/NumPy
    scalars) match only by identity -- comparing them could run
    user code, and distinct-but-equal unknowns fail closed.
    """
    if type(expected) is not type(actual):
        return False
    t = type(expected)
    if t is float:
        return _float_match(expected, actual)
    if t is complex:
        return _complex_match(expected, actual)
    if is_exact(t, _EXACT_SCALARS):
        return expected == actual
    if is_numpy_scalar(expected):
        return _numpy_scalar_match(expected, actual)
    return expected is actual


def _is_flat_leaf_container(node):
    """Large container of plain leaves only (C-speed type scan).

    Such a node, when it is the identical object on both sides,
    need not be walked element by element on every rep; its
    element ids are registered as a set so scalar identity
    against other roots is still checked.  Anything containing
    containers/ndarrays/unknown objects is traversed.
    """
    if len(node) <= 64:
        return False
    leaf_types = _EXACT_SCALARS + (complex,)
    if type(node) is dict:
        return element_types_subset(node.keys(), leaf_types) and \
            element_types_subset(node.values(), leaf_types)
    return element_types_subset(node, leaf_types)


def _graph_match(exp_roots, act_roots, ndarray_metadata=True,
                 scalar_identity=True):
    """Identity-graph isomorphism between expected/actual roots.

    Containers (exact list/tuple/dict) and exact ndarrays are
    graph nodes: the mapping expected-node -> actual-node must be
    a bijection, so sharing is preserved exactly -- a subobject
    shared twice (or shared with an argument, or cyclic) on one
    side must be the corresponding shared node on the other, and
    distinct-but-equal subobjects must stay distinct.  Dict key
    order and key types/values (signed zero included) must match;
    keys are graph nodes too, so a tuple key that *is* an argument
    must be the corresponding argument on the other side.  Leaves
    compare by _leaf_match.  Ndarray nodes additionally preserve
    buffer sharing (a view of an argument must not become an
    independent copy, or vice versa).

    Iterative with a pair budget, so cycles and deep nesting
    terminate; exceeding the budget is a mismatch (fail closed).
    An identical large flat-leaf node on both sides (a shared
    readonly argument) is recorded in the maps but not walked
    element by element; identical nodes containing subobjects
    are traversed so their nested identity is recorded too, and
    any later occurrence must map to that same object.
    """
    exp_map = {}   # id(expected node) -> actual node
    act_map = {}   # id(actual node) -> expected node
    flat_id_sets = []  # element ids of identical flat containers
    array_pairs = []
    stack = [iter(zip(exp_roots, act_roots))]
    pairs = 0
    while stack:
        try:
            expected, actual = next(stack[-1])
        except StopIteration:
            stack.pop()
            continue
        pairs += 1
        if pairs > _MAX_GRAPH_PAIRS:
            return False
        te = type(expected)
        if te is not type(actual):
            return False
        if te is list or te is tuple or te is dict or \
                (not is_exact(te, _EXACT_SCALARS) and
                 te is not complex and is_ndarray(expected)):
            prev_actual = exp_map.get(id(expected))
            if prev_actual is not None:
                if prev_actual is not actual:
                    return False
                continue  # already matched (covers cycles)
            if id(actual) in act_map:
                return False  # actual node already claimed
            exp_map[id(expected)] = actual
            act_map[id(actual)] = expected
            if te is list or te is tuple or te is dict:
                if len(expected) != len(actual):
                    return False
                if expected is actual and \
                        _is_flat_leaf_container(expected):
                    elements = (list(expected.keys()) +
                                list(expected.values())
                                if te is dict else expected)
                    ids = set(map(id, elements))
                    # A previously seen scalar that lives in this
                    # identical container must map to itself.
                    for eid in ids & exp_map.keys():
                        if id(exp_map[eid]) != eid:
                            return False
                    for aid in ids & act_map.keys():
                        if id(act_map[aid]) != aid:
                            return False
                    flat_id_sets.append(ids)
                elif te is dict:
                    stack.append(iter(itertools.chain(
                        zip(expected.keys(), actual.keys()),
                        zip(expected.values(), actual.values()))))
                else:
                    stack.append(iter(zip(expected, actual)))
            else:  # exact ndarray
                array_pairs.append((expected, actual))
                if expected is not actual and \
                        not _ndarray_match(
                            expected, actual,
                            metadata=ndarray_metadata):
                    return False
                elif expected is actual and ndarray_metadata:
                    pass  # identical object: metadata trivially equal
            continue
        # Scalar identity graph: int/float/str/bytes/complex and
        # NumPy scalars are nodes too.  A stored element returned
        # by the reference (result is args[0][0]) must be the
        # corresponding stored element on the candidate side, not
        # an equal reconstruction; shared scalars must stay
        # shared and distinct equal scalars must stay distinct.
        # bool/None are singletons and need no mapping.
        if scalar_identity and te is not bool and \
                expected is not None and \
                (is_exact(te, _EXACT_SCALARS) or te is complex or
                 is_numpy_scalar(expected)):
            if any(id(expected) in ids for ids in flat_id_sets) \
                    and actual is not expected:
                return False
            if any(id(actual) in ids for ids in flat_id_sets) \
                    and expected is not actual:
                return False
            prev_actual = exp_map.get(id(expected))
            if prev_actual is not None:
                if prev_actual is not actual:
                    return False
            elif id(actual) in act_map:
                return False
            else:
                exp_map[id(expected)] = actual
                act_map[id(actual)] = expected
        if not _leaf_match(expected, actual):
            return False
    if ndarray_metadata:
        for exp_arr, act_arr in array_pairs:
            eb, ab = exp_arr.base, act_arr.base
            if eb is not None and id(eb) in exp_map and \
                    exp_map[id(eb)] is not ab:
                return False
            if ab is not None and id(ab) in act_map and \
                    act_map[id(ab)] is not eb:
                return False
            # Ultimate root identity: a view whose root *is* an
            # argument (or another result array) must map to the
            # corresponding root, not a detached buffer with
            # equal visible contents.
            eroot = _array_chain(exp_arr)[-1]
            aroot = _array_chain(act_arr)[-1]
            if id(eroot) in exp_map and \
                    exp_map[id(eroot)] is not aroot:
                return False
            if id(aroot) in act_map and \
                    act_map[id(aroot)] is not eroot:
                return False
        for i in range(len(array_pairs)):
            for j in range(i + 1, len(array_pairs)):
                exp_root_i = _array_chain(array_pairs[i][0])[-1]
                exp_root_j = _array_chain(array_pairs[j][0])[-1]
                act_root_i = _array_chain(array_pairs[i][1])[-1]
                act_root_j = _array_chain(array_pairs[j][1])[-1]
                if (exp_root_i is exp_root_j) != \
                        (act_root_i is act_root_j):
                    return False
    if len(array_pairs) > _MAX_SHARING_ARRAYS:
        return False
    if len(array_pairs) > 1:
        try:
            import numpy as _np
            for i in range(len(array_pairs)):
                for j in range(i + 1, len(array_pairs)):
                    exp_i, act_i = array_pairs[i]
                    exp_j, act_j = array_pairs[j]
                    exp_share = bool(_np.shares_memory(exp_i, exp_j))
                    act_share = bool(_np.shares_memory(act_i, act_j))
                    if exp_share != act_share:
                        return False
                    if exp_share and \
                            exp_i.ctypes.data - exp_j.ctypes.data != \
                            act_i.ctypes.data - act_j.ctypes.data:
                        return False
        except Exception:
            return False
    return True


def _state_match(expected, actual, _depth=0,
                 ndarray_metadata=True):
    """Exact state comparison (types and identity shape included).

    ``2`` never matches ``2.0`` or ``True``; ``-0.0`` never matches
    ``0.0`` (float, NumPy float scalar/array, dict keys, nested);
    NaN matches NaN in the same position; dict key order matters;
    ndarray dtype/shape/values must match; shared subobjects and
    cycles must have the same identity shape on both sides.  Only
    eligible argument shapes and candidate results reach here, and
    unknown types match by identity only, so no user code runs.
    ``_depth`` is accepted for compatibility and ignored -- the
    comparison is iterative and pair-budgeted, not depth-capped.
    """
    return _graph_match([expected], [actual],
                        ndarray_metadata=ndarray_metadata)


def _outcome_match(exp_result, exp_args, act_result, act_args,
                   scalar_identity=True):
    """Result + post-execution argument state, identity included.

    Root aliasing is exact for every type: if the reference result
    *is* one of its arguments, the candidate result must be the
    corresponding argument, and argument/argument aliasing must be
    preserved.  Below the roots, the whole result+args graph must
    be identity-isomorphic (see _graph_match): nested containers
    sharing subobjects with each other or with an argument, dict
    order/types, and cycles all have to match.
    """
    if len(exp_args) != len(act_args):
        return False
    for i in range(len(exp_args)):
        if (exp_result is exp_args[i]) != \
                (act_result is act_args[i]):
            return False
        for j in range(len(exp_args)):
            if (exp_args[i] is exp_args[j]) != \
                    (act_args[i] is act_args[j]):
                return False
    return _graph_match([exp_result] + list(exp_args),
                        [act_result] + list(act_args),
                        scalar_identity=scalar_identity)


def _warnings_match(expected, actual):
    """Warning outcomes match by category *identity*.

    Comparing category.__name__ let a candidate warn with a
    distinct same-named class (or a subclass) and still verify;
    warning filters and except clauses dispatch on the class
    object, so identity is the semantics.  Message type identity
    and text must match too.
    """
    if len(expected) != len(actual):
        return False
    for (ecat, emsg_type, emsg), (acat, amsg_type, amsg) in \
            zip(expected, actual):
        if ecat is not acat or emsg_type is not amsg_type or \
                emsg != amsg:
            return False
    return True


def tournament(candidates, args, reps=7, reference="python",
               readonly_indices=()):
    """candidates: {name: fn(list_of_args)}.  Returns (winner, table).

    Interleaved timing: each round runs every candidate once, in
    rotating order, on a fresh copy; the table holds medians.
    Winner is the fastest median among candidates that succeeded
    on every rep.  The caller applies the native-vs-Python
    margin/startup policy.

    Candidate returns: plain values are results (a legitimate
    ``(False, x)`` tuple included); only an explicit
    CandidateOutcome.failure -- or an exception, or an outcome
    mismatch below -- disqualifies a candidate.

    Post-execution verification: when a reference candidate is
    present, its result and mutated-argument state are captured
    first, and every other candidate repetition must reproduce
    both exactly (types, signed zero, dict order, identity graph).
    A candidate whose return value matches but whose container
    mutation is lost or double-applied is disqualified, however
    fast -- the rebound-parameter bug (``a = b; a[0] = 7``) won a
    tournament on return value alone while the caller's ``b``
    never changed.

    Fail closed on the reference: if the reference candidate is
    present but raises (or returns CandidateOutcome.failure) on
    the capture run *or on any timing repetition*, or its
    warnings/outcome change between reps, there is no stable
    verified expected outcome, so no native candidate may win.
    Warnings are part of the outcome: every candidate must emit
    exactly the reference's warnings (category + message), so a
    native candidate that swallows a NumPy overflow warning is
    disqualified however fast.  The return is
    ``(reference, {name: None for every candidate})`` -- winner
    is the reference name and the all-None table is the explicit
    failure signal; callers must not read it as "every native
    declined".  The same reference fallback applies when no
    candidate records a time (all failed, or reps <= 0).  With no
    reference candidate present there is nothing to verify
    against: candidates are timed unverified and the first listed
    is the fallback winner, as before.

    ``readonly_indices``: argument indices shared (not copied)
    across the capture run and every rep; see _copy_args for the
    no-mutation/no-aliasing contract.  Default copies everything.
    """
    names = list(candidates)
    if not names:
        return None, {}
    readonly = _validate_readonly_indices(args, readonly_indices)
    if not args_eligible(args):
        raise ValueError("arguments are not tournament-eligible")
    times = {name: [] for name in names}
    failed = set()
    expected = None
    expected_warnings = ()

    def run_recorded(fn, a):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            result = fn(a)
        return result, tuple(
            (w.category, type(w.message), str(w.message))
            for w in caught)

    if reference in candidates:
        ref_args = _copy_args(args, readonly)
        try:
            ref_result, expected_warnings = run_recorded(
                candidates[reference], ref_args)
        except Exception:
            return reference, {name: None for name in names}
        ok, ref_value = _unwrap_outcome(ref_result)
        if not ok:
            return reference, {name: None for name in names}
        expected = (ref_value, ref_args)
    for rep in range(reps):
        order = names[rep % len(names):] + names[:rep % len(names)]
        for name in order:
            if name in failed:
                continue
            a = _copy_args(args, readonly)
            t0 = time.perf_counter()
            try:
                result, caught = run_recorded(candidates[name], a)
            except Exception:
                if name == reference and expected is not None:
                    # Reference raised during timing: the captured
                    # outcome is not stable, fail closed.
                    return reference, {n: None for n in names}
                failed.add(name)
                continue
            elapsed = time.perf_counter() - t0
            ok, value = _unwrap_outcome(result)
            if not ok:
                if name == reference and expected is not None:
                    return reference, {n: None for n in names}
                failed.add(name)
                continue
            if expected is not None:
                if not _warnings_match(expected_warnings, caught) or \
                        not _outcome_match(expected[0], expected[1],
                                           value, a):
                    if name == reference:
                        return reference, {n: None for n in names}
                    failed.add(name)
                    continue
            times[name].append(elapsed)
    table = {name: (statistics.median(times[name])
                    if times[name] and name not in failed else None)
             for name in names}
    winner, best = None, None
    for name in names:
        t = table[name]
        if t is not None and (best is None or t < best):
            winner, best = name, t
    if winner is None:
        winner = reference if reference in candidates else names[0]
    return winner, table
