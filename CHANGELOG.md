# Changelog

## 1.3.13 — 2026-12-17

### Fixed
- **Object provenance IR (shared).** One provenance analysis
  (`object_provenance`) now feeds the Rust guard, the Numba
  guard and auto revalidation, covering return *and* mutation
  identity: small-int cache bound corrected to -5..256 (``-6``
  is a fresh object), equal-valued assignment provenance
  (``a[0] = b`` where ``a[0] == b`` but ``a[0] is not b`` no
  longer reuses the stored object), identity builtins
  (``int``/``float``/``abs``/``round``/``str``/``bytes``,
  ``min``/``max``, ``dict.get`` defaults), shared local scalars
  through alias names (``x = a + 1.0; y = x; return (x, y)``),
  and list/tuple concatenation + repetition element identity.
  Identity risk is evaluated per call against the actual
  arguments, and a warmed auto choice is revalidated before
  reuse, so identity-safe warm-up values cannot bless a later
  identity-observable call.
- **Ndarray root buffer identity.** Tournament state comparison
  checks the full base chain and the ultimate root's hidden
  contents and writeability; argument copying reconstructs the
  base chain over one copied root, preserving root identity
  relations, offsets, strides and writeability at every level.
- **Warning class identity + NaN payload.** Warning outcomes
  compare category/message type by identity, not ``__name__``;
  NaN comparison is payload-exact (float, complex, NumPy
  scalars and arrays), not sign-only.

## 1.3.12 — 2026-12-17

### Fixed
- **Return identity provenance (critical).** Native engines
  reconstruct results by value, which silently broke identity:
  explicit Rust returned two independent lists for ``(a, a)``,
  and both engines (plus admitted auto) returned equal-but-
  distinct objects for stored-element returns ``a[0]`` (large
  int / float / str), ``min``/``max`` selection, and tuple
  unpacking. A shared return-provenance analysis
  (``copperhead/trust.py``) now produces descriptors for every
  return/yield; engines decline native execution when identity
  is observable but cannot be reconstructed, and a sole direct
  parameter return is reconstructed as the caller's exact
  object in Rust as well as Numba. Computed values, small-int
  elements, and ndarray elements (fresh NumPy scalar per access)
  stay native.
- **Graph verifier nested scalar identity.** Scalars are
  identity-graph nodes in tournament outcome comparison: a
  result that *is* a stored element, repeated shared scalars,
  and distinct-but-equal scalars must match exactly, including
  inside large flat containers.
- **Ndarray state match + deepcopy buffer graph.** Tournament
  state comparison now checks strides, writeability, and
  view/base mapping (a contiguous copy is not a strided view;
  a writeable copy is not read-only). Tournament argument
  copying reconstructs views over one copied root buffer,
  preserving sharing, offsets, strides, and writeability;
  arrays backed by non-ndarray buffers are rejected from the
  tournament instead of being silently detached.
- **Comparator consolidation.** Numba's internal comparison
  delegates to the canonical comparator: signed zero *and* NaN
  sign are strict everywhere (float, complex, NumPy scalars and
  arrays), exact types and dict order included. Copy-back
  reuses stored key/element objects whose exact value survives.
- **Tournament fail-closed + warnings.** If the reference
  raises, fails, warns differently, or changes outcome during
  timing repetitions, no native candidate may win. Warnings
  are part of the verified outcome: candidates must emit
  exactly the reference's warnings (category + message), and
  Numba verification declines when CPython warns on a
  verification input.
- **Demotion per specialisation scope.** Backend declines and
  demotion are keyed by specialisation + physical descriptor;
  demoting Numba/Rust for one argument shape no longer demotes
  it for every other shape.

## 1.3.11 — 2026-12-17

### Fixed
- **Stale scalar alias (critical).** ``c = a; c += 1; d = c;
  return d`` returned the stale argument ``a`` in the Numba
  engine, as did loop-target rebinding (``for c in range(3)``).
  Alias elimination ran with rebound names still valid alias
  sources and popped only the rebound name, so ``d`` survived as
  an alias of ``a``. Invalidation now propagates transitively:
  every binding form (augassign, for/comprehension targets,
  delete, non-literal unpacking, walrus, with/except/match
  captures) seeds elimination, and any name assigned from a
  rebound or ambiguous source drops out. Differential
  verification no longer substitutes the presumed identity
  return for CPython's actual result -- it compares the real
  result's value, exact type, and identity relation to the
  arguments, so a stale identity return declines instead of
  verifying against itself. Conditional identity returns with a
  fallthrough path (``if flag: return a``) no longer return
  ``a`` instead of ``None``.
- **Tournament verification.** A reference (CPython) exception
  now fails the tournament closed: no candidate is timed or
  crowned, and native engines collect no demotion declines for
  a Python exception. Candidate failure is an explicit
  ``CandidateOutcome`` protocol type, so a legitimate
  ``(False, x)`` return value is verified as a value instead of
  being read as a decline. Post-execution comparison is strict
  about signed zero (``-0.0`` never matches ``0.0``, including
  NumPy scalars/arrays and dict keys) and compares the full
  nested identity graph -- shared subobjects, nested argument
  identity, cycles, and ndarray buffer sharing must match, not
  just top-level identity.
- **Rust fallback demotion, connected.** Auto mode choosing
  Rust but falling back in production (missing spec, container
  mismatch, guard fallback, native error, generator fallback)
  now records a Rust decline and evicts the cached choice;
  three declines demote Rust from future tournaments. Selection
  failure fails closed to CPython instead of defaulting to
  Rust. Specialisation keys include the physical container
  descriptor, so ``list[int]`` and an int64 ndarray (both
  ``list[int]`` to the classifier) no longer share a cached
  engine choice, nor do read-only / F-order / different-shape
  arrays.
- **Work estimator.** Reassigned and computed loop bounds are
  abstractly interpreted (``m = n * 2; range(m)``,
  ``m = len(a)``, ``n //= 2``, branch joins, walrus, local
  containers), ``len`` vs ``size`` are distinct for ndarrays
  (``len``/iteration is ``shape[0]``, ``sum`` touches every
  element), and unknown bounds route to measured admission
  (call count / accumulated Python time) instead of being
  trivial-rejected forever. Tournament repetitions share
  proven read-only flat containers instead of deep-copying them,
  and the Rust candidate no longer snapshots containers it
  discards.

## 1.3.10 — 2026-12-17

### Fixed
- **Parameter rebinding (critical).** ``a = b; a[0] = 7`` lost
  the mutation in both ``engine="numba"`` and ``engine="auto"``:
  the binding ``a`` was treated as permanently denoting argument
  root ``a``, so copy-back never wrote the caller's ``b`` while
  the function returned the new value (and won the auto
  tournament on that return value). Alias analysis is now
  may-alias over argument roots -- a rebound parameter denotes
  its own root and its source's root, transitively, for
  copy-back, read-only, kind/dtype and abstract-memory guards --
  and a rebound *mutable* parameter declines the Numba
  candidate per call (scalar rebinding stays eligible), so
  Rust/CPython apply the mutation to the right container
  exactly once. Differential verification now simulates
  copy-back onto the original arguments and compares the
  post-execution state the caller would see, and the auto
  tournament disqualifies any candidate whose result or
  post-execution container state (types, dict order, identity
  shape) differs from the CPython reference, however fast.
- **Work estimator range bounds.** Admission estimated
  ``range(n)`` by ``abs(n)`` and multi-argument ranges by their
  last argument: ``range(-100000)`` (zero trips) admitted
  immediately, ``range(0, n, 1000)`` was estimated by the step.
  Trips are now exact start/stop/step arithmetic (negative
  bound = zero work, stepped range divides, downward range
  counts), and nested loops multiply recursively -- an
  ``n``-by-``n`` nest is quadratic work, not linear.

### Changed
- **Backend demotion.** A native engine that declines three
  times (guard reject, tournament disqualification, or
  post-choice decline) is removed from future auto tournaments
  for that function instead of paying its guard/compile cost on
  every new specialisation.
- Alias-graph differential fuzzing in the test suite: generated
  alias/rebind/branch/tuple programs (plus overlapping views)
  compared against CPython on result, post-state, identity,
  exception type and warnings, for numba and auto.

## 1.3.9 — 2026-12-16

### Fixed
- **Transitive aliases (critical).** The alias map only recognised
  direct ``b = param`` assignments, so after ``c = a; d = c`` a
  mutation through ``d`` (``d[0] = b``) was invisible: the
  parameter looked read-only, copy-back was skipped, and the
  caller's container silently kept its old value while the
  function returned the new one. One shared transitive analysis
  (``copperhead.trust.alias_analysis`` / ``alias_sets``, fixed
  point, source-order independent) now feeds every guard --
  copy-back, read-only parameters, kind/dtype guards, and the
  float guard's abstract memory. Sometimes-aliases
  (``c = a`` on one path, ``c = [0]`` on another) are may-aliases
  for mutation purposes, and returning an unambiguous alias is
  identity return of the parameter.
- **Narrowing float cast assignment.** Storing a float64 into a
  float32/float16 array is a conversion with its own FP-exception
  semantics (``overflow encountered in cast`` under
  ``over='warn'``), but the float-warning guard only checked
  arithmetic, so ``a[0] = 1e300`` into float32 ran natively and
  swallowed the warning. Conversion-effect analysis now declines
  narrowing stores and explicit ``np.float32``/``np.float16``
  casts unless interval bounds prove the value fits the
  destination dtype (overflow and underflow), and likewise float
  stores outside an integer dtype's range; the CPython fallback
  reproduces the warning/exception and partial-mutation state
  exactly once. Safe narrowing stores still run natively.
- **Metaclass ``__getattribute__`` hooks in the classifier.**
  ``type(x).__name__`` is an attribute lookup on the metaclass:
  a class whose metaclass hooks ``__getattribute__`` ran user
  code during classification of itself or of a container holding
  it. The classifier (and spec keys / decline messages) now use
  identity tags from a fixed table -- no ``__name__``,
  ``__module__``, ``__qualname__`` or ``repr`` access on any type
  object, trusted or not. Unsupported objects carry no name in
  their descriptor.
- **ctypes list-layout portability.** The type-pointer
  homogeneity scan read ``PyListObject.ob_item`` at offset 24
  after only a probe check -- an offset that is only valid for
  64-bit CPython with the classic var-object header. The layout
  is now gated *before* any dereference to validated
  interpreters (CPython 3.9-3.13, 64-bit, GIL build;
  free-threaded and 3.14+ excluded until validated) and
  probe-validated on an owned list first; everything else takes
  the safe ``id()`` identity scan.

### Changed
- **Complexity-aware compilation admission (engine="auto").**
  Admission now estimates per-call work from the AST (static ops
  plus loop-body ops x trip count; whole-container builtins by
  length). An int argument's magnitude counts as work only when
  it bounds a loop -- ``tiny(10**18)`` for ``return n + 1`` is
  one addition and no longer triggers a two-engine compile and
  tournament. Trivial work (<256 estimated ops/call) never
  compiles, however often it repeats; large work (>=8192 ops)
  admits immediately; in between, admission waits for repetition
  or accumulated Python time, with a payback estimate (compile
  cost vs measured per-call saving) recorded in the engine note.

## 1.3.8 — 2026-12-16

### Fixed
- **Float interval stale after array writes.** The float-warning
  guard bounded subscript reads by the argument's entry element
  bounds, so `a[0] = 1e308; return a[0] * a[0]` proved itself safe
  from the small entry value and Numba swallowed the overflow
  warning. The guard now runs an abstract memory: every store
  (subscript/augassign, through aliases, in loops) joins its value
  bounds into the container root's element bounds, subscript reads
  consult memory, and iteration to a fixed point widens to unknown
  when growth cannot be bounded. Declines fall back to CPython, so
  partial mutation before a warning-as-error stays visible exactly
  as CPython leaves it.
- **Warning-filter matching too broad.** `warn` observability was
  decided by the first warnings filter matching RuntimeWarning,
  but filter matching is per message-regex/module/line/category --
  a filter ignoring some other warning hid real overflow warnings.
  `warn` is now always treated as observable; only errstate
  `ignore` makes a category unobservable.
- **Trust boundary (unified classifier).** Argument classification
  inspected attributes (`getattr(a, "dtype")`, `hasattr(a, "item")`),
  matched module/name strings (a fake `numpy.ndarray` class was
  treated as an array), and compared/hashed type objects
  (`type(a) in (list, tuple)`, `set(map(type, xs))`), executing
  properties and metaclass `__eq__`/`__hash__` hooks before
  eligibility. All backends now share `copperhead.trust`: exact
  type identity against captured NumPy/Numba classes before any
  attribute access, element homogeneity by type-pointer identity,
  and plain-tuple descriptors safe as cache keys. Structured
  dtypes with object fields (`dtype.hasobject`, kind not `O`) and
  object-bearing NumPy scalars decline everywhere, including the
  tournament copy path.
- **Zero-dim ndarray crash.** `len()`-based analyses raised
  `TypeError` on 0-d arrays. Rank is checked in the trusted
  descriptor; zero-dim ndarrays decline the Numba candidate
  rank-aware and run exactly in CPython/Rust fallback.

### Changed
- **Adaptive compilation admission (engine="auto").** A small,
  unfamiliar specialisation now runs in Python first, counted and
  timed per descriptor; the tournament + native compilation happen
  only when the work is large (size bucket >= 13), repeated
  (>= 8 calls), or has accumulated >= 10ms of Python time. A
  one-off tiny auto call no longer pays seconds of compilation.
- **Validated descriptor reuse.** Classification is derived from
  the trusted descriptor (homogeneity, dtype, rank, range facts)
  and cached by it; the Numba guard/spec-key/conversion share one
  validated descriptor + precheck per call instead of re-scanning
  containers per subsystem (200k dot: Numba dispatch 15.3ms vs
  16.8ms baseline in the regression harness).

## 1.3.7 — 2026-12-16

### Fixed
- **Mixed-dtype min/max selection** (independent-review
  reproducers). `min`/`max` select an operand; they do not promote.
  The dtype guard modelled them as promotion, so after a first call
  whose winner matched the promoted type, later calls returned the
  promoted dtype instead of the winning operand's exact type (tie:
  first operand). Mixed exact-type selection (including ternary and
  `dict.get` defaults) now declines the Numba candidate;
  homogeneous selection keeps the operand type.
- **Multidimensional self-overlapping arrays.** An `as_strided`
  view with strides (8, 8) on a 2x2 int64 array makes `a[0,1]` and
  `a[1,0]` the same cell; the old stride check only caught
  sub-itemsize strides, so native mutation on a materialised copy
  silently diverged. A mutated ndarray parameter now needs a
  provably disjoint layout (sorted-stride span proof; contiguous,
  transposed and regularly sliced arrays pass), else it declines.
- **Float warning semantics.** Under an observable errstate policy
  (`warn` -- including warning-as-error filters -- `call`, `print`,
  `log`, `raise`), NumPy float overflow/divide/invalid/underflow
  must warn or raise exactly as CPython does; Numba computes
  silently. A float interval guard over the actual arguments now
  proves native float operations exception-free per call (safe
  kernels, including float64 dot, still run natively) or declines
  so the fallback reproduces the `RuntimeWarning`/exception once.
- **Auto tournament executed user code.** Choosing an engine
  deep-copied the arguments first, running `__deepcopy__` on
  unsupported objects the real call might never copy. Eligibility
  (exact builtin scalars/containers, bounded nesting, exact NumPy
  arrays/scalars) is now proven before any copying; unsupported
  arguments run the original function exactly once.

### Changed
- **Tournament honesty.** Candidates are the full production
  dispatch path (classification, snapshot, guard/conversion,
  copy-back), timed interleaved in rotating order with
  median-of-7 instead of best-of-5 in blocks. Native must beat
  CPython by a margin (median <= 85% of Python) and, for tiny
  workloads where startup dominates (Python median under 20us),
  be at least twice as fast, or CPython honestly wins.

## 1.3.6 — 2026-12-16

### Fixed
- **NEP 50 weak-operand validation** (independent-review
  reproducers). A weak Python integer is converted to the promoted
  dtype before arithmetic, so `int8(-127) + 128` raises
  `OverflowError` even though the result fits -- proving the
  *result* in range was not enough, and Numba returned `1` (the
  in-place form committed the mutation). `NumericType` now tracks
  the operand conversion policy separately from the result type
  (`weak_range_checked` / `strong_dtype` / `checked_native`), and
  the dtype guard requires every weak integer operand's interval to
  fit the promoted dtype before binary/augassign arithmetic and
  copy-back. Comparisons keep their different rule
  (`int8(127) < 128` is `True`, no range check); explicit casts
  decline when a weak operand may be out of the cast dtype's range
  (`np.int8(128)` raises on NumPy >= 2, wrapped before -- declining
  preserves the installed NumPy's semantics either way).
- **NumPy warning/errstate semantics.** Element augassign that may
  wrap declines (CPython warns, or raises `FloatingPointError`
  under `errstate(over="raise")`; Numba silently committed), and
  any NumPy-involved call declines while an errstate category is
  `"raise"`. Tournament timing and differential verification
  suppress warnings on their copies so a warning the real call
  emits once is never duplicated.
- **Return-type identity false positive.** A scalar result identical
  to a converted scalar argument by small-int caching (`-1 is -1`)
  bypassed NumPy return-type reconstruction; identity mapping is
  now container-only.

### Changed
- **CPython is an auto-tournament candidate**, cached per
  specialisation *and size bucket*: conversion/guard overhead made
  native dot product slower than CPython, so plain Python must be
  able to win the measured tournament (with a fast path that skips
  the element scan once CPython has won a size bucket).
- **List conversion/guard overhead cut.** Exact homogeneity checks
  run at C speed (`set(map(type, ...))`), the dtype guard exits
  early for pure-Python kernels, Numba list conversion goes through
  `array.array` + `np.frombuffer`, proven read-only container
  parameters skip copyback snapshot/decode/apply, and copyback
  buffers bulk-copy through `array.array`. Benchmark harness dot
  (200k): plain Rust 74.5 -> 16.8 ms, forward 27.7 -> 16.5 ms,
  Numba 27.9 -> 16.8 ms (CPython 10.6 ms -- auto now picks CPython
  there, honestly, instead of losing to it). Baseline regenerated.

## 1.3.5 — 2026-12-16

### Added
- **Unified numeric type system** (`unified_ir.NumericType`): origin
  (python/rust/numpy), kind, bit width, signedness and overflow
  policy (arbitrary precision / checked-fallback / NumPy wrap /
  IEEE), with NEP 50 promotion modelling -- Python scalars are weak
  and adopt a NumPy operand's dtype, NumPy operands promote by
  kind/width. `FunctionIR` carries per-parameter numeric types.

### Fixed
- **NumPy dtype semantics in the Numba engine** (independent-review
  reproducers). Numba promotes narrow NumPy integers to int64, so
  `int8(127) + int8(1)` returned 128 instead of the wrapped
  `int8(-128)`, `uint8(0) - 1` returned a huge value instead of
  `uint8(255)`, float32 arithmetic computed in float64, and a plain
  array read returned `int`/`float` instead of the NumPy scalar
  type CPython returns -- verification normalised NumPy scalars
  through `.item()`, hiding the type divergence. A dtype guard now
  tracks `NumericType` through expressions: int64/float64 NumPy
  arithmetic runs natively (exact), narrow-integer `+`/`-`/`*` runs
  only when interval analysis proves the result stays in dtype
  range (wrap-equivalent; a later call whose values could wrap
  declines that call), and float32 arithmetic, mixed narrow
  promotions, bitwise/shift/floor-div/mod/power on narrow or
  unsigned types, unsigned-vs-signed comparisons, out-of-range
  stores into narrow arrays (CPython raises `OverflowError`, Numba
  wraps), NumPy-typed values stored into Python containers, and
  path-dependent return types all decline to Rust/CPython. Results
  CPython would type as NumPy scalars are reconstructed to the
  exact dtype (including guaranteed-accumulator returns), NumPy
  scalar arguments are supported, and differential verification
  compares NumPy scalar types dtype-exactly. The Rust engine was
  audited for the same class: its classifier declines ndarrays and
  NumPy scalars to CPython, so it cannot diverge this way.
- **Decorator-form Numba eligibility.** `@cp.jit(engine="numba")`
  previously declined every Numba candidate (the decorator
  expression was screened as an impure method call); the analysis
  now screens the function body only.

## 1.3.4 — 2026-12-16

### Fixed
- **Numba container semantics** (independent-review reproducers).
  Ndarray arguments that may share memory (overlapping views,
  checked with `np.may_share_memory`) decline the Numba candidate
  instead of silently losing aliased writes through independent
  copies; self-overlapping strided arrays decline likewise.
  Read-only ndarrays can be read natively (no copy-back), while
  mutating one declines so the fallback raises CPython's genuine
  `ValueError` exactly once. Dict copy-back now rebuilds in the
  converted dict's actual insertion order, so delete+reinsert
  moves the key to the end exactly as CPython does. A per-call
  kind guard proves container stores, variables and returns keep
  one exact type kind -- a float stored into an int list (even
  conditionally, after a verified specialisation), type-unifying
  returns/locals, and alias mutation all decline rather than
  truncate/unify. Differential verification now compares types
  as well as values (`2` never passes for `2.0` or `True`), and
  copy-back only touches parameters the function can mutate.
- **Bundle completeness.** `benchmarks/optimizer_showcase.py` and
  `benchmarks/numba_benchmark.py` are included in the release
  bundle, so `benchmarks/regression.py` starts from the zip.

## 1.3.3 — 2026-12-16

### Added
- **Numba while-loop growth guards.** While loops whose integer
  growth cannot be bounded statically (Collatz `3n+1`) now run in
  Numba behind iteration-top overflow guards: loop-carried
  integers are checked every iteration against a threshold chosen
  so one iteration's arithmetic provably stays within int64.
  Tripping the guard raises before any wrap and the call falls
  back transactionally -- exact for every input, small inputs in
  Numba, huge ones in CPython/Rust. Counter while loops (including
  escape-condition counters such as Mandelbrot's `it < 200`) are
  proved by trip count, with accumulators scaled by trips.
  Verification probes that could be non-terminating for while
  functions (Collatz 0 / -1) are filtered and time-boxed.
- **Numba strings and dicts.** `str` arguments (indexing, len, ord,
  comparison, concatenation, iteration) and homogeneous `dict`
  arguments (exact int/float/str keys and values, converted to
  `numba.typed.Dict` copies) are eligible, with transactional
  copy-back preserving caller identity and key order; local dict
  literals and annotated empty dicts work; mixed-type and empty
  dicts decline precisely. Benchmark gains string-checksum and
  dict-lookup cases (Numba wins checksum; dict conversion overhead
  makes Numba lose lookup -- measured, not hidden).

### Fixed
- Returning a *rebound* parameter (`x = x * 3; return x`) was
  misclassified as an identity return in both the Numba analysis
  and auto-mode selection; it is a value return.
- Subscript augassign (`counts[k] += 1`) element intervals now
  widen by loop trip count; local literal lengths and dict key
  intervals are tracked for overflow proofs.

## 1.3.2 — 2026-12-16

### Fixed
- **Numba semantic compatibility layer.** Independent review found
  five silently-wrong cases in the Numba/auto engines; all fixed:
  integer overflow now guarded by interval analysis on actual
  arguments (`square(2**32)` falls back instead of wrapping to 0);
  container mutation is transactional (Numba runs on copies,
  copy-back exactly once after verified success, never
  double-applied on fallback); returning a parameter preserves
  object identity (auto mode excludes the Rust copy path for such
  functions); scalar globals are part of the specialisation key and
  recompiled/re-verified when they change; bounds checking enabled
  in njit. Conservative eligibility screening declines Numba for
  impure/closure/aliasing/identity cases it cannot preserve --
  Rust remains the default engine. Tournament benchmarks only
  genuinely successful verified candidates, on copies.
- Bundle now includes `benchmarks/regression.py` and its baseline.

## 1.3.1 — 2026-12-16

### Added
- **Benchmark regression harness** (`benchmarks/regression.py`):
  showcase + extended/handwritten + optimizer + Numba workloads,
  CPython/plain/forward/Numba engines, interleaved median-of-5,
  correctness verified per engine, committed baseline JSON,
  `--check` regression gate (25% + 0.5ms VM-variance guard).

### Optimized
- **Char scalarisation (optimizer v8).** A one-char string variable
  (`c = s[i]`, compared to one-char literals / `ord(c)`) is now an
  i64 codepoint instead of a fresh `Vec<u32>` allocation per
  iteration. String checksum forward 83.97 -> 5.18 ms, parse-ints
  forward 102.81 -> 4.36 ms in the regression harness (~16-24x);
  any unaccounted use declines the rewrite.
- **Alloc elision:** `(vec![...]).to_vec()` clone removed.

## 1.3.0 — 2026-12-16

### Added
- **Numba engine + multi-backend tournament.** `@cp.jit(engine="numba")`
  runs optional Numba njit, differentially verified vs CPython
  (sample + branch-aware probes), fastmath off unless level-5 float
  permissions granted, `parallel=True`/`simd=True` for prange.
  `engine="auto"` / `backend="hybrid"` / `autotune=True` measures
  verified Rust vs Numba candidates on first-call arguments and
  keeps the faster per specialisation. Default remains Rust.
- **Analysis modules:** `numba_bridge` (typed-IR/CFG facts before
  LLVM lowering), `unified_ir`, `autotuner`, `backend_selector`;
  `fn.optimization_report()`, `fn.backend_comparison()`,
  `fn.export_rust()`. Optional `[accelerated]` extra; graceful
  absence. Numba benchmark column incl. Twin-Singularities-like
  render (`benchmarks/numba_benchmark.py`).

## 1.2.7 — 2026-12-16

### Fixed
- **Identity-based trust boundary (independent verification).**
  Validation itself could execute user code: `type(v) in (...)`
  tuple membership ran a custom metaclass `__eq__`, and
  `isinstance(v, _CallableRef)` consulted a spoofed `__class__`
  property. Every external object in the optimizer/probe paths is
  now classified by identity only (`type(v) is X` / `_type_is`);
  the audit covered type-membership, `isinstance`, equality, hash
  and repr on external objects across the interpreter, folding,
  probe synthesis/dedup, verification comparison, sample
  classification and export. Rejecting a value never executes it.
- **Mutable `math.isfinite`/`floor`/`nextafter`/`frexp`.** The
  finite check is now exact-float infinity comparison; the rest
  are captured at import and identity-validated (exact builtin
  type, name, owning module), with exact fallbacks. Translator
  math constants are captured as validated exact floats.
- **Positional-only argument binding.** `co_argcount` already
  includes positional-only parameters; adding
  `co_posonlyargcount` counted them twice and shifted keyword-only
  names. Keyword use of a positional-only name now declines
  (CPython raises `TypeError`), unless `**kwargs` captures it.
- Optimizer version bumped to 7. 10 new regression tests; full
  suite (258) passes on Python 3.12 and 3.13.

## 1.2.6 — 2026-12-16

### Fixed
- **Mutable math constants purity bug (independent retest).** The
  bounded interpreter verified the `math` module by identity but
  loaded `math.pi`/`e`/`tau` unvalidated; a replaced `math.pi`
  object had its `__add__` executed during boundary extraction.
  Math constants are now read via `vars(math)` with exact
  int/float validation, and **every** value entering the
  interpreter stack passes central exact-type/bounded validation
  (`_stack_value`), whatever its origin.
- **Python 3.13 bytecode.** The interpreter now handles
  `LOAD_FAST_LOAD_FAST` / `STORE_FAST_LOAD_FAST` /
  `STORE_FAST_STORE_FAST` superinstructions, `CALL_KW`, and the
  3.13 callable/self-or-null stack placement (detected by stack
  shape, so 3.11/3.12 keep working). Positional folding, safe
  defaults/kwargs, and nested helpers fold again on 3.13.
  Verified with simulated 3.13 instruction streams (this machine
  runs 3.12; no 3.13 interpreter available here).
- **Cache-key repr.** `_eval_safe_call` built its cache key with
  `repr(args)` before validating arguments, running a custom
  `__repr__`. Arguments are now exact-type validated first and
  keyed structurally (`_safe_key`) without repr/hash/eq on user
  objects. Probe dedup and float equality got the same treatment.
- **Float summation.** Interpreted `sum()` now uses the genuine
  builtin on validated exact data, matching CPython's compensated
  summation: `sum((1e16, 1.0, -1e16))` folds to `1.0`, not `0.0`.
- **Builtin namespace resolution.** Globals resolution uses
  `fn.__builtins__` (the namespace CPython actually resolves
  against, dict or module form) instead of
  `globals["__builtins__"]`; AST folding resolves safe builtins
  through a supplied `__builtins__` namespace rather than
  assuming the real builtin. Optimizer version bumped to 6.
- 11 new regression tests covering each finding.

## 1.2.5 — 2026-12-16

### Fixed
- **Magic-boundary purity bug (independent review).** Probe
  extraction previously *executed* "pure-looking" helper functions
  to learn comparison boundaries, allowlisting builtin names rather
  than objects: a user function named `abs` shadowing the builtin
  was run during speculative extraction, side effects included.
  Constant calls are now resolved by **bounded interpretation**
  instead of execution: allowlisted builtins are resolved by object
  identity, plain helpers are interpreted straight-line over exact
  bounded scalars/containers (subclasses decline), globals and
  closure cells are read without invoking their contents, control
  flow and unsupported operations decline the boundary, and a fixed
  instruction budget bounds the work. The helper is never called.
  Coverage preserved: literal returns, scalar globals/closures,
  simple arithmetic, genuine builtin calls, safe defaults/kwargs,
  positional arguments, nested helpers, real `math` constants.
  Coverage lost, by design: helpers with branches/loops or other
  unsupported bytecode no longer yield boundaries (ordinary
  verification still runs). Optimizer version bumped to 5.
- **Export load hardening.** `copperhead optimize --export-rust` no
  longer evaluates non-literal module assignments or function
  defaults/annotations while loading a file; non-literal assignments
  are skipped with a warning. A fake `math` module object is no
  longer trusted for `math.pi`-style constants (identity check).
- 25 new purity regression tests (shadowed builtin, custom builtin
  namespace, impure default callable, overloaded equality, custom
  int operators, fake math module, unsupported control flow, unsafe
  subclasses, custom conversion/repr, export load, ...).
  237 tests passed.

## 1.2.4 — 2026-12-16

### Added
- **Runtime-computed magic boundaries are probed.** Differential
  verification now folds globals/closure values, simple local
  definitions, arithmetic over those, `in` collections, and safe
  constant calls (allowlisted builtins and pure-looking user
  functions evaluated with a timeout; impure or unresolvable calls
  are never evaluated). Linear boundaries in one or more parameters
  (`x + y == LIMIT`) are solved against the sample.
- **Deep container branch probes.** Element paths such as
  `xs[i][j] == c`, `d["k"] == c`, match sequence/mapping patterns,
  and derived locals (`y = xs[0][1] + 1; if y == c`) are mutated in
  deep-copied probe variants; the sample is never mutated.
- **Full-i64 magic constants.** The old 2,000,000 cap is gone:
  `x == 1000000000` is probed exactly with neighbours. The
  verification timeout remains the guard against loop-trip
  explosion.
- **No-source diagnostics.** Functions defined in a REPL, via `-c`,
  or `exec()` still run as plain Python (the translator needs source
  AST), but `explain()` now states that clearly, reports bytecode
  comparison constants when found, and says Copperhead never
  silently compiles from bytecode. Sample-argument arity is still
  validated from bytecode parameter names.
- **Clearer unannotated eager error.** Still raises `cp.Unsupported`
  by design (never silently unverified), now with a concrete
  annotation and `sample_args=(...)` example in parameter order.
- **Extended benchmark.** Hand-written Rust comparison grows from 7
  to 17 workloads (branchy, string, dict, nested loops, recursion,
  sorting/searching, matrix, parsing, optimizer/list,
  optimizer/algorithm), measuring plain plus forward levels 1/4/5,
  median-of-9 native / median-of-3 CPython, every column verified
  equal. Measured 2026-12-16 (Python 3.12.3, rustc 1.100.1, Linux
  x86_64, AMD EPYC 9D25): plain median 60% of hand-written speed,
  forward L4 median 62%; Monte Carlo forward 3.24x vs plain, series
  294x; string/parsing remain weakest (10%/5%), and forward
  regressions on insertion sort/Mandelbrot are reported, not hidden.
  Optimizer version bumped to 4 (probe behaviour changed; cache keys
  follow).

## 1.2.3 — 2026-12-16

### Added
- **Annotations-only eager compilation is now verified.**
  `fn.compile()` and `@cp.jit(eager=True)` synthesize sample
  arguments from parameter annotations/defaults (`int`/`float`/
  `bool`/`str`/`bytes`, `list[int|float|str]`,
  `dict[int|str, int|float]`, tuples of scalars; real generic
  aliases like `list[int]` and `dict[str, int]` included) and run
  the same branch-aware differential verification as `sample_args=`
  and the first-call path, with per-transform rollback. This closes
  the last eager-compilation gap: previously annotations-only eager
  acceptance relied on proof guards + rollback with no probes. A
  parameter that can be neither annotated nor defaulted into a
  sample now raises `cp.Unsupported` naming it and telling you to
  pass `sample_args=` — eager compilation is never silently
  unverified.
- **Magic-constant probing.** Differential verification now extracts
  comparison constants from the function AST
  (`optimizer.extract_magic_constants`) and aims probes at them:
  `==`/`!=`/`<`/`<=`/`>`/`>=` against a parameter or a linear form
  (`x + 1 == 12345` solves to `x = 12344`), `in`-literal collections,
  match-case literals, and element comparisons (`xs[k] == c`), each
  hit exactly with +/-1 / float-`nextafter` neighbours, capped at 16
  magic probes (32 total) and skipping int constants beyond
  2,000,000 so a probe cannot become a huge loop. First-call and
  eager verification both benefit. Remaining honest limits:
  constants computed at runtime, branches on derived state deep in a
  container, and functions with no source (plain Python fallback).

## 1.2.2 — 2026-12-16

### Added
- **Sample-argument eager compilation.** `@cp.jit(sample_args=(...))`
  (also `@cp.compile(sample_args=...)`) compiles at decoration time
  from example arguments; `fn.compile(sample_args)` triggers the same
  compile explicitly after decoration. With the forward optimizer,
  eager candidates now run the identical branch-aware differential
  verification as the first-call path — the sample plus
  `optimizer.probe_inputs` variants (bool flips, shrunk ints,
  truncated containers) compared against the plain build, with
  per-transform rollback naming any dropped transform in
  `explain(...)`. This closes the 1.2.1 limitation where eager
  compilation without arguments relied on proof guards + rollback
  only. Sample arguments are validated loudly (`TypeError` on wrong
  shape/arity, `cp.Unsupported` on an unspecialisable type) and
  deep-copied, so eager compilation never mutates the caller's
  containers. Works for plain JIT eager compilation too;
  `fn.compile()` with no arguments reuses the decorator's
  `sample_args=` or falls back to parameter annotations.

## 1.2.1 — 2026-12-16

Correctness fixes for the forward optimizer, from independent review of
1.2.0. The optimizer itself is unchanged in scope; these close
silently-wrong and silently-falling-back paths.

### Fixed
- **Dead-store elimination across branches (critical).** DCE treated a
  conditional assignment as killing an earlier store:
  `x = 10; if b { x = 20; } return x` optimized to return `0` for
  `b=False`. Liveness is now control-flow aware: a store is removed
  only when overwritten on every execution path before any read (no
  branch/loop/block boundary between the stores), or never read again
  on any path including loop back-edges. Regression tests cover the
  branch, nested-loop, if/else, loop-carried, and try/except shapes.
- **Dead-initialiser removal deleting loop resets.** A per-iteration
  reset matching the declaration literal (e.g. `hgt = 0.0` inside a
  loop) was removed, so the variable accumulated across iterations.
  Resets inside a loop the declaration sits outside are now kept.
- **CSE hoisting a nested loop variable.** Loop-invariant hoisting only
  checked the outer loop's header/assignments, so `(k as f64)` was
  hoisted above the loop that binds `k`. Shadowing `let`/`for`
  bindings, compound assignment, and `&mut` capture in the loop body
  now disqualify a candidate. Together with the reset fix, the Ocean
  gallery function now optimizes and verifies instead of falling back.
- **Sieve candidate did not compile.** Bounds elision emitted
  `unsafe { *v.get_unchecked_mut(i) } = x`; an unsafe block is not a
  place expression. Now emits `*unsafe { v.get_unchecked_mut(i) } = x`,
  and a test asserts the optimized sieve build is actually accepted,
  not silently replaced by the plain build.
- **Export verification without Cargo.** `copperhead optimize
  --export-rust` now falls back to compiling the library and
  equivalence tests directly with `rustc` when Cargo is absent, and
  reports `rustc_test_returncode`; previously the report had no
  return-code key and the export test raised `KeyError` on
  rustc-only installs.
- **Bundle README** no longer claims the optimizer is missing from the
  bundled wheel (it ships since 1.2.0).

### Added
- **Branch-aware differential verification.** The optimized candidate
  is checked against the plain build on the first call's arguments
  plus synthesized probes (bool flips, sign-preserving shrunk ints,
  truncated containers; `optimizer.probe_inputs`), with a timeout so a
  non-terminating probe is a verification failure, not a hang.
  Sample-only checking is what let the branch bug through.
- **Per-transform rollback.** If the full candidate fails to compile or
  verify, transforms are re-accepted greedily in level order and only
  the responsible transform is dropped (named in `explain(...)`),
  instead of discarding the whole optimization.
- Branchy differential fuzz tests (conditional stores, loop-carried
  values, both branch outcomes, True first).

## 1.2.0 — 2026-12-16

### Added
- Forward optimizer (`copperhead/optimizer.py`, docs in
  `docs/OPTIMIZER.md`): opt-in via `@cp.jit(optimize="forward")` or
  `optimize=1..5`; the default code path is unchanged. A beam search over
  proof-guarded transformations evolves the generated Rust towards
  hand-written form: dead-prelude elimination, loop idioms and iterator
  zip, bounds/overflow elision and floor-div/mod native forms where
  interval/guard/allocation analysis proves the check cannot fire,
  strength reduction, type narrowing, read-only slices (no input copy or
  copyback clone), CSE/hoisting, DCE, constant propagation, inline hints,
  recursion-depth elision for acyclic call graphs, and readable names.
  Levels 0-4 preserve exact CPython semantics; level 5 adds float
  reassociation and approximate math only with the explicit
  `allow_float_reassoc` / `allow_approx_math` permissions. The winning
  candidate is differentially verified against the plain build on the
  first call and discarded on any mismatch or build failure; the compile
  cache key includes the optimizer version and settings fingerprint.
- Algorithm substitutions at level 4+: arithmetic series and sum of
  squares to O(1) closed forms in checked `i128` with `i64::try_from`
  and CPython fallback (`Err(1)`) on overflow, geometric power, iterator
  count/min/max/position, slice fill, and `extend_from_slice` copy.
  Substitutions are skipped inside `try`/`except`.
- Export CLI: `copperhead optimize simulation.py --level 5
  --export-rust` writes a standalone Cargo project (`simulation.rs`,
  `Cargo.toml`, `optimization-report.json`, `benchmark-results.json`,
  `equivalence-tests.rs`, `README.md`), formatted with rustfmt when
  available and verified with `cargo test` unless `--no-verify` is
  given. Without `--export-rust` it prints the optimization report JSON.

- Hand-written Rust benchmark (`benchmarks/handwritten/`): idiomatic
  hand-written Rust for the seven showcase workloads, compiled with the
  same rustc flags and called through the same ctypes boundary. Copperhead
  runs at a median 51% of hand-written speed (32-79% across cases); the
  gap analysis is in `benchmarks/handwritten/RESULTS.md`.
- Release bundle zip (`benchmarks/make_bundle.py`): one deterministic
  zip with the exact PyPI sdist + wheel (sha256-verified against PyPI),
  docs, the hand-written benchmark, optimizer docs, runnable examples and
  a manifest. The Rust toolchain is not bundled (hundreds of MB,
  platform-specific); install `rustc` via rustup.

## 1.1.0 — 2026-12-16

### Added
- Mutating list/dict arguments: append/extend/insert/remove/pop/sort/
  reverse/clear, item and slice assignment, `del`, `+=`, `*=`, `|=`;
  changes are copied back preserving object identity, with
  snapshot/restore before any Python re-run on native error. The same
  container passed twice, and array/numpy mutation, run in Python.
- Returning dicts, local dicts and dict literals, dict
  pop/setdefault/update/clear/copy, list/dict comprehensions.
- `try`/`except`/`else`/`finally` with native handlers (error codes map
  to exception types incl. hierarchy matching), `raise` with message,
  bare re-raise, `assert` with message, `str(e)` in handlers.
  Uncaught errors re-run in Python for the genuine exception/message.
- `str(x)`, `int(str[, base])`, `float(str)` with CPython parsing rules.
- Complete `str` method set with exact Unicode semantics (case mapping
  incl. multi-char and final sigma, split/join/strip/replace/search,
  partition, padding, predicates, format/format_map/f-strings with the
  full format-spec language, encode/decode utf-8/ascii/latin-1,
  translate/maketrans, repr/ascii). Tables generated from CPython's
  unicodedata at codegen time, cached, embedded only when needed.
- Tuples may contain str/list/dict/bytes values; tuple returns encode
  buffer elements. `sorted`/`list`/`dict()` builtins; `list(reversed())`
  (bare `reversed()` falls back: it is an iterator in Python).
- Generators: `yield`/`yield from` (list/str/range/dict/genexp), return
  value via `StopIteration.value`, partial yields before an exception
  then the genuine Python exception. Materialised on first `next()` —
  values/order/errors exact, side-effect timing documented; infinite
  generators and `x = yield` (send semantics) fall back loudly.

## 1.0.0 — 2026-12-16

### Removed (breaking)
- Legacy v0.1.0 modules retired: `transpiler`, `parser`, `compiler`,
  `registry`, `llm`, `interpreter`, `debugger`, examples, and the old
  console-script commands built on them. The `copperhead` CLI is now
  minimal (`--version`, `doctor`, `cache info|clear`). Legacy names in
  `copperhead/__init__` (`Vec`, `HashMap`, `Option`, `Result`, `mut`,
  `ref`, `math`, import hook) are gone; annotation aliases (`cp.i64`
  etc.), `jit`, `compile` and `no_gil` remain. Everything removed is
  preserved in git history.

### Fixed
- int/int division is now correctly rounded, matching CPython exactly
  (previously 1 ulp off for large ints).
- Chained assignment of a list (`a = b = [...]`) falls back to Python
  instead of breaking aliasing semantics.
- Bool/mixed lists are no longer compiled as `list[int]` (element type
  changed `True` to `1`).

### Added
- Strings: `str` arguments compile natively (code-point representation,
  exact Unicode semantics) — `len`, indexing, iteration, comparison,
  slicing, membership, concatenation, repetition, `startswith`/`endswith`/
  `find`/`count`/`index`, `ord`/`chr`, `min`/`max`.
- Dicts: `dict[int, int|float]` and `dict[str, int|float]` arguments —
  `d[k]` (missing key re-runs for the genuine `KeyError`), `d.get(k,
  default)`, `k in d`, `len`, and iteration over keys/`keys()`/`values()`/
  `items()` in insertion order. Lookup is a linear scan up to 64 entries,
  then an entry-built hash index (O(1) average). Mutating a dict
  argument and empty dicts fall back.
- Tuples of scalars as values: multi-value returns, constant and runtime
  indexing, unpacking call results and tuple variables, tuple arguments.
  Unpack length mismatches re-run in Python for the genuine `ValueError`.
- List slicing `xs[a:b:c]` with exact CPython clamping (negative bounds
  and steps, omitted bounds); slices work in assignments, `len`/`sum`/
  `min`/`max`, for loops, `enumerate`/`zip`, and membership.
- Membership `x in xs` / `x not in xs` for int/float lists with exact
  cross-type equality; a NaN needle re-runs in Python so identity-or-
  equality semantics stay exact.
- `enumerate(xs[, start])` and `zip(xs, ys)` in for loops.
- `min(xs)` / `max(xs)` over a list.
- `round(x)` with Python half-to-even semantics.
- `q, r = divmod(a, b)` for int and float.
- Differential fuzz tests against CPython.

- Returning `str`, `list[int]` and `list[float]` from compiled functions
  (slices, concatenation and repetition included), via a copy-out buffer
  protocol with explicit free — no leaks. List concatenation/repetition
  (`xs + ys`, `xs * n`) also compile generally.

### Performance
- Compile cache: libraries stripped (4.45MB → 0.31MB each, same speed),
  LRU pruning under `COPPERHEAD_CACHE_MAX_MB` (default 512MB; the cache
  previously grew unbounded), concurrent compiles of the same function
  serialised with a lock, retained `.rs` files dropped, and the
  `rustc -vV` version probe disk-cached (~30ms saved per process).
  First-call compile is rustc-bound (~0.25s warm for a representative
  function; codegen itself is <1ms).
- Redundant bounds checks elided after index validation
  (sieve benchmark ~99ms → ~90ms on the development machine).
- Generated code built with `codegen-units=1`.

## 0.2.0

- `@cp.jit`: decorate a Python function, get a native Rust
  implementation compiled with `rustc` and called via `ctypes`.
- Exact CPython semantics with loud fallback for anything unsupported.
- Published to PyPI as `copperhead-rust-python` via trusted publishing.
