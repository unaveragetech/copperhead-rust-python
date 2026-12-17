"""NumPy dtype semantics (1.3.5): unified NumericType + dtype guard.

Independent-review reproducers: Numba promotes narrow NumPy integers
to int64, so int8(127)+int8(1) came back 128 instead of the wrapped
int8(-128), uint8(0)-1 came back huge instead of uint8(255), and a
plain array read returned int/float instead of the NumPy scalar type
CPython returns (verification normalised through .item(), hiding
it).  CPython semantics must win in explicit numba and auto modes;
declining Numba is always acceptable, silently wrong is not.  Safe
cases (int64/float64, proven in-range narrow arithmetic) must still
run natively with the exact return type reconstructed.
"""
import pytest

import copperhead as cp
from copperhead.numba_backend import _values_match, numba_available
from copperhead.unified_ir import NumericType

needs_numba = pytest.mark.skipif(not numba_available(),
                                 reason="numba not installed")
ENGINES = ["numba", "auto"]


def add(a):
    return a[0] + a[1]


def sub(a):
    return a[0] - a[1]


def read(a):
    return a[0]


def branch(a):
    x = a[0] + a[1]
    return 1 if x < 0 else 2


def total(a):
    s = 0
    for i in range(len(a)):
        s += a[i]
    return s


def dot(a, b):
    s = 0.0
    for i in range(len(a)):
        s += a[i] * b[i]
    return s


def increment(a):
    a[0] += 1
    return a[0]


def store300(a):
    a[0] = 300
    return a[0]


def square(x):
    return x * x


# -- unified numeric type system -------------------------------------------

def test_numeric_type_promotion():
    i8 = NumericType.from_numpy_dtype("int8")
    u8 = NumericType.from_numpy_dtype("uint8")
    f32 = NumericType.from_numpy_dtype("float32")
    assert (i8.origin, i8.kind, i8.bits, i8.signed, i8.overflow) == \
        ("numpy", "integer", 8, True, "numpy_wrap")
    assert i8.int_range() == (-128, 127)
    assert u8.int_range() == (0, 255)
    # Weak Python scalars adopt the NumPy dtype (NEP 50).
    assert i8.promote(NumericType.python_int()) == i8
    assert f32.promote(NumericType.python_float()) == f32
    assert i8.promote(NumericType.python_float()) == \
        NumericType.from_numpy_dtype("float64")
    # NumPy x NumPy promotion.
    assert i8.promote(u8) == NumericType.from_numpy_dtype("int16")
    assert i8.promote(NumericType.from_numpy_dtype("int64")) == \
        NumericType.from_numpy_dtype("int64")
    assert f32.promote(NumericType.from_numpy_dtype("float64")) == \
        NumericType.from_numpy_dtype("float64")
    # Python arbitrary precision and Rust checked arithmetic.
    assert NumericType.python_int().overflow == "arbitrary"
    assert NumericType.rust_int().overflow == "checked_fallback"
    assert NumericType.from_numpy_dtype("complex128") is None


def test_values_match_numpy_scalar_strict():
    np = pytest.importorskip("numpy")
    assert _values_match(np.int8(3), np.int8(3))
    assert not _values_match(np.int8(3), 3)
    assert not _values_match(np.int8(3), np.int64(3))
    assert not _values_match(np.float32(1.5), 1.5)
    assert _values_match(np.float64(1.5), np.float64(1.5))


# -- review reproducers ------------------------------------------------------

@needs_numba
@pytest.mark.parametrize("engine", ENGINES)
def test_int8_add_wrap(engine):
    np = pytest.importorskip("numpy")
    f = cp.jit(add, engine=engine, warn=False)
    safe = f(np.array([1, 2], dtype=np.int8))
    assert safe == 3 and type(safe) is np.int8
    wrapped = f(np.array([127, 1], dtype=np.int8))
    assert wrapped == -128 and type(wrapped) is np.int8


@needs_numba
@pytest.mark.parametrize("engine", ENGINES)
def test_uint8_wrap(engine):
    np = pytest.importorskip("numpy")
    f = cp.jit(add, engine=engine, warn=False)
    assert f(np.array([255, 1], dtype=np.uint8)) == 0
    g = cp.jit(sub, engine=engine, warn=False)
    r = g(np.array([0, 1], dtype=np.uint8))
    assert r == 255 and type(r) is np.uint8


@needs_numba
@pytest.mark.parametrize("engine", ENGINES)
def test_return_type_reconstruction(engine):
    np = pytest.importorskip("numpy")
    f = cp.jit(read, engine=engine, warn=False)
    for dtype in (np.int64, np.int8, np.uint8, np.float32, np.float64):
        r = f(np.array([3], dtype=dtype))
        assert type(r) is dtype, (dtype, type(r))


@needs_numba
@pytest.mark.parametrize("engine", ENGINES)
def test_float32_arithmetic_declines(engine):
    np = pytest.importorskip("numpy")
    f = cp.jit(add, engine=engine, warn=False)
    r = f(np.array([1.5, 2.5], dtype=np.float32))
    assert r == 4.0 and type(r) is np.float32
    assert f.numba_calls == 0     # precision cannot be preserved
    g = cp.jit(add, engine=engine, warn=False)
    r = g(np.array([1.5, 2.5], dtype=np.float64))
    assert r == 4.0 and type(r) is np.float64


@needs_numba
@pytest.mark.parametrize("engine", ENGINES)
def test_branch_on_wrapped_intermediate(engine):
    np = pytest.importorskip("numpy")
    f = cp.jit(branch, engine=engine, warn=False)
    assert f(np.array([1, 2], dtype=np.int8)) == 2
    # 127+1 wraps to -128 in CPython, so the branch must see < 0.
    assert f(np.array([127, 1], dtype=np.int8)) == 1


@needs_numba
@pytest.mark.parametrize("engine", ENGINES)
def test_accumulator_types(engine):
    np = pytest.importorskip("numpy")
    f = cp.jit(total, engine=engine, warn=False)
    r = f(np.array([1, 2, 3], dtype=np.int64))
    assert r == 6 and type(r) is np.int64
    r = f(np.array([127, 1], dtype=np.int8))
    assert r == -128 and type(r) is np.int8
    # Empty loop: CPython returns the python int initialiser.
    r = f(np.array([], dtype=np.int64))
    assert r == 0 and type(r) is int
    g = cp.jit(dot, engine=engine, warn=False)
    r = g(np.array([1.0, 2.0]), np.array([3.0, 4.0]))
    assert r == 11.0 and type(r) is np.float64


@needs_numba
@pytest.mark.parametrize("engine", ENGINES)
def test_element_augassign_wraps(engine):
    np = pytest.importorskip("numpy")
    f = cp.jit(increment, engine=engine, warn=False)
    a = np.array([127], dtype=np.int8)
    r = f(a)
    assert r == -128 and type(r) is np.int8
    assert a.tolist() == [-128]


@needs_numba
@pytest.mark.parametrize("engine", ENGINES)
def test_out_of_range_store_raises(engine):
    np = pytest.importorskip("numpy")
    f = cp.jit(store300, engine=engine, warn=False)
    a = np.zeros(1, dtype=np.int8)
    with pytest.raises(OverflowError):
        f(a)
    assert a.tolist() == [0]      # fallback applied exactly once


@needs_numba
@pytest.mark.parametrize("engine", ENGINES)
def test_numpy_scalar_arguments(engine):
    np = pytest.importorskip("numpy")
    f = cp.jit(square, engine=engine, warn=False)
    r = f(np.int8(10))
    assert r == 100 and type(r) is np.int8
    r = f(np.int8(20))            # wraps in CPython
    assert r == -112 and type(r) is np.int8
    r = f(np.float32(1.5))
    assert r == 2.25 and type(r) is np.float32


@needs_numba
def test_decorator_form_uses_numba():
    # @cp.jit(engine=...) previously declined every Numba candidate:
    # the decorator expression was screened as a method call.
    np = pytest.importorskip("numpy")

    @cp.jit(engine="numba", warn=False)
    def read_first(a):
        return a[0]

    r = read_first(np.array([3], dtype=np.int64))
    assert r == 3 and type(r) is np.int64
    assert read_first.numba_calls == 1


def test_rust_engine_dtype_audit():
    # The Rust classifier declines ndarrays and NumPy scalars to
    # CPython, so dtype semantics there are exact by construction.
    np = pytest.importorskip("numpy")
    f = cp.jit(add, engine="rust", warn=False)
    r = f(np.array([127, 1], dtype=np.int8))
    assert r == -128 and type(r) is np.int8
    g = cp.jit(square, engine="rust", warn=False)
    r = g(np.int8(20))
    assert r == -112 and type(r) is np.int8
    assert g.python_calls >= 1 and g.native_calls == 0


# -- NEP 50 weak-operand validation (1.3.6) ----------------------------------
# A weak Python integer is converted to the promoted dtype before
# arithmetic: int8(-127) + 128 raises OverflowError even though the
# result (1) fits, because 128 is not representable in int8.  Proving
# the result in range is not enough.  Comparisons differ
# (int8(127) < 128 is True) and casts differ (np.int8(128) raises on
# NumPy >= 2); declining to CPython preserves whichever semantics
# the installed NumPy implements, so these tests compare against
# CPython rather than hard-coding promotion outcomes.

def add_weak(a, b):
    return a[0] + b


def inc_weak(a, b):
    a[0] += b
    return a[0]


def aug_local_weak(a, b):
    s = b
    s += a[0]
    return s


def cmp_weak(a, b):
    return a[0] < b


@needs_numba
@pytest.mark.parametrize("engine", ENGINES)
def test_weak_operand_out_of_bounds_raises(engine):
    np = pytest.importorskip("numpy")
    f = cp.jit(add_weak, engine=engine, warn=False)
    r = f(np.array([-127], dtype=np.int8), 1)
    assert r == -126 and type(r) is np.int8
    if engine == "numba":
        assert f.numba_calls == 1      # safe case still native
    # auto may legitimately pick CPython for this tiny call.
    with pytest.raises(OverflowError):
        f(np.array([-127], dtype=np.int8), 128)
    with pytest.raises(OverflowError):
        f(np.array([127], dtype=np.int8), -129)
    with pytest.raises(OverflowError):
        f(np.array([0], dtype=np.uint8), 256)
    with pytest.raises(OverflowError):
        f(np.array([255], dtype=np.uint8), -1)
    with pytest.raises(OverflowError):
        f(np.array([-2**63], dtype=np.int64), 2**63)


@needs_numba
@pytest.mark.parametrize("engine", ENGINES)
def test_weak_operand_augassign_untouched(engine):
    np = pytest.importorskip("numpy")
    f = cp.jit(inc_weak, engine=engine, warn=False)
    a = np.array([1], dtype=np.int8)
    assert f(a, 1) == 2 and a.tolist() == [2]
    a = np.array([-127], dtype=np.int8)
    with pytest.raises(OverflowError):
        f(a, 128)
    assert a.tolist() == [-127]        # mutation not committed
    g = cp.jit(aug_local_weak, engine=engine, warn=False)
    assert g(np.array([1], dtype=np.int8), 1) == 2
    with pytest.raises(OverflowError):
        g(np.array([-127], dtype=np.int8), 128)


@needs_numba
@pytest.mark.parametrize("engine", ENGINES)
def test_weak_comparison_no_range_check(engine):
    np = pytest.importorskip("numpy")
    f = cp.jit(cmp_weak, engine=engine, warn=False)
    assert f(np.array([127], dtype=np.int8), 128) == True  # noqa: E712
    assert f(np.array([-128], dtype=np.int8), -129) == False  # noqa: E712


@needs_numba
@pytest.mark.parametrize("engine", ENGINES)
def test_errstate_and_warning_semantics(engine):
    import warnings
    np = pytest.importorskip("numpy")
    f = cp.jit(inc_weak, engine=engine, warn=False)
    a = np.array([100], dtype=np.int8)
    assert f(a, 1) == 101
    # Wrap: CPython warns; the native candidate must not silently
    # commit without the warning.
    a = np.array([100], dtype=np.int8)
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        r = f(a, np.int8(100))
    assert r == -56 and a.tolist() == [-56]
    assert any(issubclass(x.category, RuntimeWarning) for x in w)
    # errstate over='raise': FloatingPointError, array untouched.
    a = np.array([100], dtype=np.int8)
    with np.errstate(over="raise"):
        with pytest.raises(FloatingPointError):
            f(a, np.int8(100))
    assert a.tolist() == [100]


@needs_numba
@pytest.mark.parametrize("engine", ENGINES)
def test_dtype_boundary_differential_fuzz(engine):
    """min-1/min/max/max+1 weak operands per dtype vs CPython.

    Compares result, exact type, exception type, mutation and
    warning categories.  Promotion rules changed across NumPy
    versions (NEP 50 in NumPy 2.0); comparing against the installed
    CPython/NumPy keeps this valid on either side of that change.
    """
    import copy
    import warnings
    np = pytest.importorskip("numpy")

    def run(fn, args):
        a = copy.deepcopy(args)
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            try:
                r = fn(*a)
                out = ("ok", repr(r), type(r).__name__)
            except Exception as e:
                out = ("exc", type(e).__name__)
        return out, [repr(x) for x in a], \
            sorted(x.category.__name__ for x in w)

    dtypes = [np.int8, np.int16, np.int32, np.int64,
              np.uint8, np.uint16, np.uint32, np.uint64]
    for raw in (add_weak, inc_weak):
        f = cp.jit(raw, engine=engine, warn=False)
        # Establish a safe native specialisation first.
        f(np.array([1], dtype=np.int8), 1)
        for dt in dtypes:
            info = np.iinfo(dt)
            for val in (info.min, 0, info.max):
                for b in (info.min - 1, info.min, -1, 0, 1,
                          info.max, info.max + 1):
                    args = (np.array([val], dtype=dt), int(b))
                    assert run(f, args) == run(raw, args), \
                        (raw.__name__, dt, val, b)
