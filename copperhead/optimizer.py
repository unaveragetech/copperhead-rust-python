"""Forward optimizer for Copperhead's generated Rust.

The JIT's code generator is deliberately conservative: it emits a large
shared prelude of Python-semantics helpers and, at every operation, the
check that makes the operation exact for *all* inputs (checked integer
arithmetic, floor-division helpers, bounds validation, range-loop
scaffolding).  Most of those checks are load-bearing in general -- remove
one without proof and ``3 * n + 1`` silently wraps where CPython would
produce a big int, or ``-7 // 2`` truncates instead of flooring.

This module evolves the generated Rust towards what a person would write
by hand, but only along steps it can *prove* preserve exact CPython
semantics for the specific function being compiled:

* a small abstract interpreter (interval analysis + enclosing-guard facts
  + allocation-length relations) establishes ranges and signs;
* each transformation fires only when its proof obligation is discharged
  by that analysis (see ``docs/OPTIMIZER.md`` for the catalog and the
  safety argument for every transform);
* transformations are explored with a beam search whose objective is a
  complexity/runtime cost model (lines, helper definitions, checked
  operations and helper calls remaining), optionally plus a measured
  runtime supplied by the caller;
* the caller (``copperhead.jit``) additionally verifies the winning
  candidate against the unoptimized build on the first call's arguments
  before accepting it, and falls back to the plain build on any mismatch
  or build failure.

The optimizer is opt-in (``@cp.jit(optimize="forward")``); the default
code path is byte-for-byte unchanged.
"""

from __future__ import annotations

import ast
import hashlib
import math
import re
import types as _types
from dataclasses import dataclass, field
from typing import Callable, Dict, FrozenSet, List, Optional, Sequence, Tuple

OPTIMIZER_VERSION = "8"

# ---------------------------------------------------------------------------
# Identity-based trust boundary
#
# Every external object that enters the optimizer/probe paths (globals,
# closure cells, defaults, sample arguments, function outputs, module
# attributes) is classified by *identity* only.  The obvious spellings
# are not safe on arbitrary objects:
#
# * ``type(v) in (list, tuple)`` -- tuple membership compares with
#   ``==``, so a custom metaclass ``__eq__`` runs during validation;
# * ``isinstance(v, _CallableRef)`` -- consults ``v.__class__``, which
#   may be a user property with side effects;
# * ``_is_finite(v)`` -- the math module is mutable, so the
#   attribute may be a user function by the time it is called.
#
# ``type(v)`` itself never invokes user code (it ignores a spoofed
# ``__class__``), so all classification goes through ``_type_is`` /
# ``type(v) is X``, and every math callable is either captured and
# identity-validated at import or reimplemented from exact-float
# primitives.  Rejecting a value must never execute it.
# ---------------------------------------------------------------------------

_POS_INF = 1e999
_NEG_INF = -1e999


def _type_is(v, *allowed) -> bool:
    """``type(v)`` is one of ``allowed``, by identity only."""
    actual = type(v)
    return any(actual is t for t in allowed)


def _type_is_one_of(actual, allowed) -> bool:
    """A type object is one of ``allowed``, by identity only."""
    return any(actual is t for t in allowed)


def _is_finite(v) -> bool:
    """math.isfinite for exact int/float, without touching the
    mutable math module.  Anything else is not finite here."""
    if type(v) is int or type(v) is bool:
        return True
    if type(v) is float:
        return _NEG_INF < v < _POS_INF
    return False


def _trusted_math_fn(name):
    """The genuine math.<name> builtin, or None.  Validated by exact
    type, name and owning module, so a replaced attribute -- even
    one replaced before this module was imported -- is not trusted."""
    fn = vars(math).get(name)
    if type(fn) is _types.BuiltinFunctionType \
            and fn.__name__ == name and fn.__self__ is math:
        return fn
    return None


_MATH_FLOOR = _trusted_math_fn("floor")
_MATH_FREXP = _trusted_math_fn("frexp")
_MATH_NEXTAFTER = _trusted_math_fn("nextafter")


def _math_floor(v):
    """math.floor for an exact finite float, trusted path only."""
    if _MATH_FLOOR is not None:
        return _MATH_FLOOR(v)
    return int(v // 1.0)


def _math_nextafter(v, toward):
    """math.nextafter for exact floats, trusted path only."""
    if _MATH_NEXTAFTER is not None:
        return _MATH_NEXTAFTER(v, toward)
    import struct
    if v != v or toward != toward:
        return v
    if v == toward:
        return toward
    if v == 0.0:
        return 5e-324 if toward > 0 else -5e-324
    bits = struct.unpack("<q", struct.pack("<d", v))[0]
    bits += 1 if (toward > v) == (v > 0) else -1
    return struct.unpack("<d", struct.pack("<q", bits))[0]


def _str_one_of(v, options) -> bool:
    """Exact-str membership: equality only ever runs on exact strs."""
    return type(v) is str and any(v == option for option in options)

MIN_I64 = -(2 ** 63)
MAX_I64 = 2 ** 63 - 1
# mk_vec in the prelude refuses allocations above 2**28 elements (the call
# re-runs in Python), so a successfully allocated local Vec has at most
# that many elements.  Several proofs lean on this engine invariant.
MK_VEC_CAP = 1 << 28

Interval = Tuple[int, int]
FULL: Interval = (MIN_I64, MAX_I64)


# ---------------------------------------------------------------------------
# Settings / results
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class OptimizerSettings:
    """Knobs for the forward search.  ``enabled=None`` derives the
    transform set from ``level`` (see LEVEL_TRANSFORMS).

    Levels: 0 = plain generated Rust; 1 = readability/cleanup;
    2 = + proven loop/float/floor-div idioms; 3 = + proven check
    elision, iterator/memory forms, CSE/hoisting, DCE; 4 = + strict
    algorithm substitutions (closed forms, iterator counts, fills);
    5 = level 4 plus, *only* with the explicit permission flags below,
    floating-point reassociation and approximate math.  Levels 0-4 and
    level 5 without permissions preserve exact CPython semantics.
    """

    beam_width: int = 4
    enabled: Optional[FrozenSet[str]] = None
    level: int = 4
    allow_float_reassoc: bool = False
    allow_approx_math: bool = False
    # Objective weights (lower is better).  Checked ops and helper calls
    # dominate because they sit in hot loops; lines/helpers are the
    # "least complicated" term.
    w_line: float = 1.0
    w_helper_def: float = 4.0
    w_checked: float = 6.0
    w_helper_call: float = 6.0
    w_byte: float = 0.005
    # Weight for a caller-supplied measured runtime (seconds), if any.
    w_runtime: float = 1.0e6
    # Credit per #[inline(always)] helper: the static proxy for the
    # runtime term when no measured runtime is supplied.
    w_inline: float = 3.0
    # Penalty per remaining range-loop scaffold: hand-written feel and
    # the per-iteration done-flag/checked-increment it carries.
    w_scaffold: float = 15.0
    w_loop: float = 40.0   # per remaining loop (drives substitutions)
    w_copy: float = 8.0    # per entry copy/clone (drives readonly_slice)
    w_cse: float = 4.0     # credit per hoisted shared expression

    def fingerprint(self) -> str:
        en = "all" if self.enabled is None else ",".join(sorted(self.enabled))
        raw = (f"v{OPTIMIZER_VERSION}|level={self.level}|"
               f"reassoc={self.allow_float_reassoc}|approx={self.allow_approx_math}|"
               f"beam={self.beam_width}|{en}|"
               f"{self.w_line},{self.w_helper_def},{self.w_checked},"
               f"{self.w_helper_call},{self.w_byte},{self.w_runtime},{self.w_inline},{self.w_scaffold},{self.w_loop},{self.w_copy},{self.w_cse}")
        return hashlib.sha256(raw.encode()).hexdigest()[:12]


@dataclass
class TransformRecord:
    name: str
    count: int
    justification: str


@dataclass
class SourceStats:
    lines: int
    bytes: int
    helper_defs: int
    checked_ops: int
    helper_calls: int
    inline_attrs: int = 0
    scaffolds: int = 0
    loops: int = 0
    copies: int = 0
    cse_lets: int = 0
    partial_lets: int = 0

    def score(self, s: OptimizerSettings) -> float:
        return (self.lines * s.w_line + self.helper_defs * s.w_helper_def
                + self.checked_ops * s.w_checked
                + self.helper_calls * s.w_helper_call
                + self.bytes * s.w_byte
                - self.inline_attrs * s.w_inline
                + self.scaffolds * s.w_scaffold
                + self.loops * s.w_loop
                + self.copies * s.w_copy
                - self.cse_lets * s.w_cse
                - self.partial_lets * 25.0)


@dataclass
class OptimizeResult:
    source: str
    transforms: List[TransformRecord]
    before: SourceStats
    after: SourceStats
    settings: OptimizerSettings = field(default_factory=OptimizerSettings)
    verified: Optional[bool] = None  # set by the caller after differential check
    # Transforms the caller had to drop (per-transform rollback) because
    # the full candidate failed to compile or verify; empty normally.
    dropped: List[str] = field(default_factory=list)

    @property
    def changed(self) -> bool:
        return bool(self.transforms)

    def summary(self) -> str:
        parts = [f"{t.name}x{t.count}" for t in self.transforms]
        return (f"optimizer v{OPTIMIZER_VERSION}: "
                f"{self.before.lines}->{self.after.lines} lines, "
                f"helpers {self.before.helper_defs}->{self.after.helper_defs}, "
                f"checked {self.before.checked_ops}->{self.after.checked_ops}, "
                f"helper calls {self.before.helper_calls}->{self.after.helper_calls}"
                + (f" [{', '.join(parts)}]" if parts else " [no transforms]"))


_HELPER_CALLS = ("fdiv_i", "mod_i", "fdiv_f", "mod_f", "div_f", "div_i",
                 "ix", "ck", "pow_f", "f2i")


_STATS_CACHE: Dict[str, "SourceStats"] = {}


def source_stats(src: str) -> SourceStats:
    key = hashlib.sha256(src.encode()).hexdigest()
    if key in _STATS_CACHE:
        return _STATS_CACHE[key]
    stats = _source_stats_uncached(src)
    if len(_STATS_CACHE) > 64:
        _STATS_CACHE.clear()
    _STATS_CACHE[key] = stats
    return stats


def _source_stats_uncached(src: str) -> SourceStats:
    helpers = len([name for name in re.findall(
        r"(?m)^(?:#\[[^\]]*\] )?(?:pub )?(?:fn|struct|type|const|static) ([A-Za-z_]\w*)", src)
        if not name.startswith("cp_")])
    return SourceStats(
        lines=src.count("\n") + (0 if src.endswith("\n") else 1),
        bytes=len(src.encode()),
        helper_defs=helpers,
        checked_ops=len(re.findall(r"\.checked_(?:add|sub|mul|neg|pow|div|shl|shr)\b", src)),
        helper_calls=len(re.findall(
            r"\b(?:" + "|".join(_HELPER_CALLS) + r")\s*\(", src)),
        inline_attrs=len(re.findall(r"#\[inline\(always\)\]", src)),
        scaffolds=len(re.findall(r"let mut __dn\d+ = false", src)),
        loops=len(re.findall(r"(?m)^[ ]*(?:for |while |loop \{)", src)),
        copies=len(re.findall(r"\.to_vec\(\)|\.clone\(\)",
                              src[src.rfind("fn cp_entry"):]))
        if "fn cp_entry" in src else 0,
        cse_lets=len(re.findall(r"let __cse\d+ =", src)),
        partial_lets=len(re.findall(r"let mut __partial\d+ =", src)),
    )


# ---------------------------------------------------------------------------
# Rust lexing utilities (strings / chars / comments / raw strings aware)
# ---------------------------------------------------------------------------

def _skip_atom(src: str, i: int) -> Optional[int]:
    """If a string/char/comment/raw-string starts at i, return index past it."""
    n = len(src)
    c = src[i]
    if c == "/" and i + 1 < n and src[i + 1] == "/":
        j = src.find("\n", i)
        return n if j < 0 else j
    if c == "/" and i + 1 < n and src[i + 1] == "*":
        depth, j = 1, i + 2
        while j < n and depth:
            if src.startswith("/*", j):
                depth += 1
                j += 2
            elif src.startswith("*/", j):
                depth -= 1
                j += 2
            else:
                j += 1
        return j
    if c == '"':
        j = i + 1
        while j < n:
            if src[j] == "\\":
                j += 2
            elif src[j] == '"':
                return j + 1
            else:
                j += 1
        return n
    if c == "r" and i + 1 < n and src[i + 1] in '#"':
        m = re.match(r'r(#+)"', src[i:])
        if m:
            end = '"' + m.group(1)
            j = src.find(end, i + m.end())
            return n if j < 0 else j + len(end)
        if src[i + 1] == '"':
            j = src.find('"', i + 2)
            return n if j < 0 else j + 1
    if c == "b" and i + 1 < n and src[i + 1] == '"':
        return _skip_atom(src, i + 1)
    if c == "'":
        # Char literal vs lifetime: 'x', '\n', '\u{...}', b'=' vs 'a, 'static.
        m = re.match(r"'(?:\\(?:u\{[0-9a-fA-F]+\}|x[0-9a-fA-F]{2}|.)|[^'\\])'", src[i:])
        if m:
            return i + m.end()
    if c == "b" and i + 1 < n and src[i + 1] == "'":
        m = re.match(r"b'(?:\\.|[^'\\])'", src[i:])
        if m:
            return i + m.end()
    return None


def _match_delim(src: str, i: int) -> int:
    """Index of the delimiter matching src[i] in (){}[], or -1."""
    pairs = {"(": ")", "{": "}", "[": "]"}
    open_c, close_c = src[i], pairs[src[i]]
    depth, j, n = 0, i, len(src)
    while j < n:
        if src[j] in '/\"\'rb':
            skipped = _skip_atom(src, j)
            if skipped is not None:
                j = skipped
                continue
        ch = src[j]
        if ch == open_c:
            depth += 1
        elif ch == close_c:
            depth -= 1
            if depth == 0:
                return j
        j += 1
    return -1


def _split_top(text: str, sep: str = ",") -> List[str]:
    """Split on sep at delimiter depth 0."""
    out, depth, start, i, n = [], 0, 0, 0, len(text)
    while i < n:
        if text[i] in '/\"\'rb':
            skipped = _skip_atom(text, i)
            if skipped is not None:
                i = skipped
                continue
        ch = text[i]
        if ch in "([{":
            depth += 1
        elif ch in ")]}":
            depth -= 1
        elif depth == 0 and text.startswith(sep, i):
            out.append(text[start:i])
            i += len(sep)
            start = i
            continue
        i += 1
    out.append(text[start:])
    return out


def _find_top(text: str, needle: str) -> int:
    """Index of needle at delimiter depth 0, or -1."""
    depth, i, n = 0, 0, len(text)
    while i < n:
        if text[i] in '/\"\'rb':
            skipped = _skip_atom(text, i)
            if skipped is not None:
                i = skipped
                continue
        ch = text[i]
        if ch in "([{":
            depth += 1
        elif ch in ")]}":
            depth -= 1
        elif depth == 0 and text.startswith(needle, i):
            return i
        i += 1
    return -1


_IDENT = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")


def _idents(text: str) -> List[str]:
    # Blank out strings/comments so their contents cannot keep items alive
    # (keeping extra items would be safe, dropping needed ones would not;
    # blanking is the accurate direction for reachability).
    out, i, n = [], 0, len(text)
    while i < n:
        skipped = _skip_atom(text, i)
        if skipped is not None:
            out.append(" ")
            i = skipped
        else:
            out.append(text[i])
            i += 1
    return _IDENT.findall("".join(out))


def _strip_parens(expr: str) -> str:
    e = expr.strip()
    while len(e) >= 2 and e[0] == "(" and _match_delim(e, 0) == len(e) - 1:
        inner = e[1:-1].strip()
        # A parenthesised tuple stays a tuple; stripping one layer of a
        # double-parenthesised tuple is fine, stripping the only layer
        # would turn (a, b) into a comma expression -- refuse that.
        if _find_top(inner, ",") >= 0 and not (
                inner.startswith("(") and _match_delim(inner, 0) == len(inner) - 1):
            break
        e = inner
    return e


def _norm(expr: str) -> str:
    """Normalise an expression for textual equality checks."""
    e = _strip_parens(expr)
    e = re.sub(r"\s+", "", e)
    e = re.sub(r"\((\d+)i64\)", r"\1", e)
    e = e.replace("(&", "(").replace("[..]).len()", ".len()")
    return e


_INT_LIT = re.compile(r"^(-?\d+)(?:i64|i32|usize|u32|u64)?$")
_FLOAT_LIT = re.compile(r"^(-?(?:\d+\.\d*|\.\d+|\d+)(?:[eE][+-]?\d+)?)(?:f64|f32)?$")


def _int_literal(expr: str) -> Optional[int]:
    e = _strip_parens(re.sub(r"\s+as\s+(?:i64|f64|usize)$", "",
                             _strip_parens(expr)))
    m = re.match(r"^-\s*(\d+)(?:i64)?$", e)
    if m:
        return -int(m.group(1))
    m = _INT_LIT.match(e)
    return int(m.group(1)) if m else None


def _float_literal(expr: str) -> Optional[float]:
    e = _strip_parens(re.sub(r"\s+as\s+(?:f64|i64)$", "",
                             _strip_parens(expr)))
    if "." not in e and "e" not in e and "E" not in e:
        return None
    m = _FLOAT_LIT.match(e)
    if not m:
        return None
    try:
        return float(m.group(1))
    except ValueError:
        return None


# ---------------------------------------------------------------------------
# Top-level item splitting (for dead-prelude elimination)
# ---------------------------------------------------------------------------

@dataclass
class _Item:
    start: int
    end: int
    text: str
    kind: str          # fn/struct/type/const/static/macro/impl/invoke/other
    name: str          # defined name ('' if none)
    keep_always: bool = False


def _split_items(src: str) -> List[_Item]:
    items: List[_Item] = []
    i, n = 0, len(src)
    while i < n:
        # Skip whitespace between items (attached to the following item so
        # reconstruction is exact when everything is kept).
        start = i
        while i < n and src[i] in " \t\r\n":
            i += 1
        if i >= n:
            if start < n:
                items.append(_Item(start, n, src[start:n], "other", "", True))
            break
        # Inner attributes (#![...]) and comments are their own keep-always
        # items; outer attributes (#[...]) belong to the next item.
        if src.startswith("#![", i):
            j = _match_delim(src, i + 2)
            j = n if j < 0 else j + 1
            items.append(_Item(start, j, src[start:j], "other", "", True))
            i = j
            continue
        if src.startswith("//", i) or src.startswith("/*", i):
            j = _skip_atom(src, i) or i + 1
            items.append(_Item(start, j, src[start:j], "other", "", True))
            i = j
            continue
        # Scan one item: ends at a top-level ';' or at the '}' closing its
        # first top-level '{' (fn/struct/impl/macro bodies, const arrays
        # end with ';' after the brace -- handled by the ';' rule when the
        # brace is an initializer: see below).
        j, depth, saw_brace = i, 0, False
        end = n
        while j < n:
            skipped = _skip_atom(src, j)
            if skipped is not None:
                j = skipped
                continue
            ch = src[j]
            if ch == "{":
                depth += 1
                saw_brace = True
            elif ch == "}":
                depth -= 1
                if depth == 0 and saw_brace:
                    # `const X: T = &[...];` / `static` initializers and
                    # macro invocations may continue to ';'.  A fn/impl/
                    # struct item ends here unless a ';' immediately
                    # follows (tuple struct / invocation).
                    k = j + 1
                    while k < n and src[k] in " \t":
                        k += 1
                    end = k + 1 if k < n and src[k] == ";" else j + 1
                    break
            elif ch == ";" and depth == 0:
                end = j + 1
                break
            j += 1
        else:
            end = n
        text = src[start:end]
        kind, name, keep = _classify_item(text)
        items.append(_Item(start, end, text, kind, name, keep))
        i = end
    return items


def _classify_item(text: str) -> Tuple[str, str, bool]:
    t = text.strip()
    # Strip leading attributes for classification.
    while t.startswith("#["):
        j = _match_delim(t, 1)
        if j < 0:
            break
        t = t[j + 1:].lstrip()
    keep = "#[no_mangle]" in text
    m = re.match(r"(?:pub\s+)?(?:extern\s+\"C\"\s+)?fn\s+([A-Za-z_]\w*)", t)
    if m:
        return "fn", m.group(1), keep or m.group(1).startswith("cp_")
    m = re.match(r"(?:pub\s+)?struct\s+([A-Za-z_]\w*)", t)
    if m:
        return "struct", m.group(1), keep
    m = re.match(r"(?:pub\s+)?type\s+([A-Za-z_]\w*)", t)
    if m:
        return "type", m.group(1), keep
    m = re.match(r"(?:pub\s+)?const\s+([A-Za-z_]\w*)", t)
    if m:
        return "const", m.group(1), keep
    m = re.match(r"(?:pub\s+)?static\s+(?:mut\s+)?([A-Za-z_]\w*)", t)
    if m:
        return "static", m.group(1), keep
    m = re.match(r"macro_rules!\s*([A-Za-z_]\w*)", t)
    if m:
        return "macro", m.group(1), keep
    m = re.match(r"impl(?:\s*<[^>]*>)?\s+(?:[A-Za-z_]\w*\s+for\s+)?([A-Za-z_]\w*)", t)
    if m:
        return "impl", m.group(1), keep
    m = re.match(r"([A-Za-z_]\w*)!\s*[({[]", t)
    if m:
        # Macro invocation, e.g. dict_i_impl!(DictII, i64); -- its target
        # type is the first identifier inside the delimiters.
        inner = _idents(t[m.end():])
        return "invoke", inner[0] if inner else "", keep
    return "other", "", True


# ---------------------------------------------------------------------------
# Analysis: intervals, guards, allocation lengths over the user functions
# ---------------------------------------------------------------------------

@dataclass
class _FnInfo:
    name: str
    start: int          # offset of 'fn' in source
    body_start: int     # offset of '{'
    body_end: int       # offset of matching '}'
    params: List[Tuple[str, str]]   # (name, rust type)
    decl_types: Dict[str, str]


_ANALYSIS_CACHE: Dict[str, "_Analysis"] = {}


def _analysis(src: str) -> "_Analysis":
    key = hashlib.sha256(src.encode()).hexdigest()
    hit = _ANALYSIS_CACHE.get(key)
    if hit is None:
        if len(_ANALYSIS_CACHE) > 32:
            _ANALYSIS_CACHE.clear()
        hit = _Analysis(src)
        _ANALYSIS_CACHE[key] = hit
    return hit


def _blank_atoms(src: str) -> str:
    """src with strings/chars/comments blanked to spaces (offsets kept),
    so textual scans never match inside a literal."""
    out, i, n = [], 0, len(src)
    while i < n:
        skipped = _skip_atom(src, i)
        if skipped is not None and skipped > i:
            out.append(" " * (skipped - i))
            i = skipped
        else:
            out.append(src[i])
            i += 1
    return "".join(out)


def _loop_spans(body: str) -> List[Tuple[int, int]]:
    """(start, end) spans of loop bodies in a function body: the brace
    block of every for/while/loop header.  Conservative: a header whose
    brace cannot be matched yields no span, and callers that need
    certainty also reject any loop keyword between the points they
    compare."""
    blanked = _blank_atoms(body)
    spans = []
    for m in re.finditer(r"(?m)^[ ]*(?:for |while |loop \{)", blanked):
        brace = blanked.find("{", m.start())
        if brace < 0:
            continue
        # The header brace must be on the header line(s) before any ';'
        # that would make this a different construct.
        if ";" in blanked[m.start():brace] and "for " not in m.group(0):
            continue
        close = _match_delim(blanked, brace)
        if close > brace:
            spans.append((brace, close))
    return spans


def _in_loop(spans: Sequence[Tuple[int, int]], pos: int) -> bool:
    return any(start < pos < end for start, end in spans)


_CONTROL_WORDS = re.compile(
    r"\b(?:if|else|while|for|loop|match|return|break|continue)\b")


def _straight_line_between(body: str, start: int, end: int) -> bool:
    """True when every execution path from `start` to `end` reaches
    `end` without branching: no block boundaries and no control-flow
    keywords in between.  This is the liveness condition dead-store
    elimination needs -- a later assignment only kills an earlier store
    if it overwrites it on *every* path, so a conditional assignment
    inside `if b { x = 20; }` must not kill `x = 10;` before it."""
    between = _blank_atoms(body[start:end])
    if "{" in between or "}" in between:
        return False
    return not _CONTROL_WORDS.search(between)


class _Analysis:
    """Facts about the generated user functions (``cp_*`` except cp_entry).

    Intervals come from a widening fixpoint over assignments; guard facts
    (enclosing ``if``/loop conditions, early-return/break guards, range
    loop bounds) refine them at a specific program point; allocation
    relations record ``len(v)`` for locals built by ``mk_vec``.
    """

    def __init__(self, src: str):
        self.src = src
        self.fns: List[_FnInfo] = []
        for m in re.finditer(r"\bfn\s+(cp_\w+)\s*\(", src):
            if m.group(1) == "cp_entry" or m.group(1).startswith("cp_free_"):
                continue
            paren = src.index("(", m.start())
            close = _match_delim(src, paren)
            if close < 0:
                continue
            brace = src.find("{", close)
            if brace < 0:
                continue
            body_end = _match_delim(src, brace)
            if body_end < 0:
                continue
            params = []
            for part in _split_top(src[paren + 1:close]):
                pm = re.match(r"\s*(?:mut\s+)?([A-Za-z_]\w*)\s*:\s*(.+?)\s*$", part, re.S)
                if pm:
                    params.append((pm.group(1), pm.group(2)))
            body = src[brace:body_end]
            decl_types = {name: ty for name, ty in params}
            for dm in re.finditer(r"\blet\s+mut\s+([A-Za-z_]\w*)\s*:\s*([^=;]+)=", body):
                decl_types[dm.group(1)] = dm.group(2).strip()
            self.fns.append(_FnInfo(m.group(1), m.start(), brace, body_end,
                                    params, decl_types))
        self._intervals: Dict[str, Dict[str, Interval]] = {}
        self._alloc_len: Dict[str, Dict[str, str]] = {}
        self._alloc_pos: Dict[str, Dict[str, int]] = {}
        for fn in self.fns:
            self._analyse_fn(fn)

    # -- per-function fixpoint -------------------------------------------
    def _analyse_fn(self, fn: _FnInfo) -> None:
        body = self.src[fn.body_start:fn.body_end]
        intervals: Dict[str, Interval] = {name: FULL for name, _ in fn.params}
        assignments: List[Tuple[str, str]] = []
        captured_starts = set()
        alloc_len: Dict[str, str] = {}
        alloc_pos: Dict[str, int] = {}
        # Every assignment [let mut] NAME [: TYPE] = EXPR; at any nesting.
        # Missing one would make intervals unsound (a loop variable whose
        # only captured assignment is its 0 initialiser looks constant),
        # so this scan is deliberately comprehensive and the evaluator
        # is conservative on anything it does not understand.
        for m in re.finditer(
                r"(?<![\w.])(?:let\s+(?:mut\s+)?)?([A-Za-z_]\w*)"
                r"(?:\s*:\s*[^=;]+?)?\s*=(?![=>])\s*([^;]+);", body):
            name, rhs = m.group(1), m.group(2).strip()
            if name in ("if", "while", "for", "match", "return"):
                continue
            if rhs.startswith("(") and "||" in rhs:
                continue  # try/except closure, not a value assignment
            assignments.append((name, rhs))
            captured_starts.add(m.start(1))
            mk = re.match(r"mk_vec\(.*,\s*(.+)\)\?$", rhs, re.S)
            if mk and _split_top(rhs[rhs.index("(") + 1:-2]).__len__() >= 2:
                # len(v) == max(n, 0) and n <= MK_VEC_CAP or the call
                # already returned Err(10); record the length expression.
                args = _split_top(rhs[rhs.index("(") + 1:rhs.rindex(")")])
                if len(args) == 2:
                    alloc_len[name] = args[1].strip()
                    alloc_pos[name] = fn.body_start + m.end()
            elif re.match(r"vec!\[", rhs):
                inner = rhs[rhs.index("[") + 1:rhs.rindex("]")]
                alloc_len[name] = str(len(_split_top(inner)) if inner.strip() else 0)
                alloc_pos[name] = fn.body_start + m.end()
        # A vec that is ever length-mutated loses its allocation relation.
        for name in list(alloc_len):
            if re.search(rf"\b{re.escape(name)}\.(?:push|pop|insert|remove|clear|"
                         rf"extend|extend_from_slice|splice|truncate|resize|"
                         rf"append|drain|retain)\b", body):
                del alloc_len[name]
        self._alloc_len[fn.name] = alloc_len
        self._alloc_pos[fn.name] = alloc_pos

        # Variables bound by patterns (for/closure/match/tuple-let),
        # compound-assigned, or passed by &mut: unknown unless the
        # binding itself gives a range.  Without this, e.g. a for-loop
        # variable would keep only its declaration initialiser interval.
        bound: Dict[str, Interval] = {}
        for m in re.finditer(r"\bfor\s+&?([A-Za-z_]\w*)\s+in\s+([^\{]+)\{", body):
            var, iterable = m.group(1), m.group(2).strip()
            facts = _range_facts(var, iterable)
            iv = FULL
            for _v, op, rhs in facts:
                riv = self._eval(rhs, intervals, fn, None)
                if op == ">=":
                    iv = (max(iv[0], riv[0]), iv[1])
                elif op == "<":
                    iv = (iv[0], min(iv[1], riv[1] - 1 if riv[1] > MIN_I64 else MIN_I64))
                elif op == "<=":
                    iv = (iv[0], min(iv[1], riv[1]))
            bound[var] = iv
        for m in re.finditer(r"\bfor\s+\(([^)]*)\)\s+in\b", body):
            for var in _idents(m.group(1)):
                bound.setdefault(var, FULL)
        for m in re.finditer(r"\|([^|]*)\|", body):
            for var in _idents(m.group(1)):
                bound.setdefault(var, FULL)
        for m in re.finditer(r"\b(?:Some|Ok|Err)\(([A-Za-z_]\w*)\)\s*=>", body):
            bound.setdefault(m.group(1), FULL)
        for m in re.finditer(r"\blet\s+\(([^)]*)\)\s*=", body):
            for var in _idents(m.group(1)):
                bound.setdefault(var, FULL)
        for m in re.finditer(r"(?<![\w.])([A-Za-z_]\w*)\s*(?:\+=|-=|\*=|/=|%=|&=|\|=|\^=|<<=|>>=)", body):
            bound[m.group(1)] = FULL
        for m in re.finditer(r"&mut\s+([A-Za-z_]\w*)\b", body):
            # Passed by mutable reference to a helper: may be rewritten.
            # (Container params are &mut Vec; scalar &mut does not occur
            # in generated code, but stay sound if it ever does.)
            if fn.decl_types.get(m.group(1), "").startswith("Vec") is False and \
                    "&mut Vec" not in fn.decl_types.get(m.group(1), ""):
                bound.setdefault(m.group(1), FULL)
        # Any assignment target not captured above (inside a try closure
        # header span, tuple unpacking, ...) makes the variable unknown.
        for m in re.finditer(r"(?<![\w.])([A-Za-z_]\w*)\s*=(?![=>])", body):
            if m.start(1) not in captured_starts and \
                    m.group(1) not in ("if", "while", "for", "match", "let"):
                # Declaration `let mut x: T = ..` captures at the name too;
                # a bare occurrence here is a real uncaptured assignment.
                bound[m.group(1)] = FULL
        self._bound = getattr(self, "_bound", {})
        self._bound[fn.name] = bound

        for _round in range(10):
            changed = False
            for name, iv in bound.items():
                old = intervals.get(name)
                joined = iv if old is None else (min(old[0], iv[0]),
                                                 max(old[1], iv[1]))
                if joined != old:
                    intervals[name] = joined
                    changed = True
            for name, rhs in assignments:
                if fn.decl_types.get(name) == "f64" or "f64" in rhs:
                    iv = FULL  # float values: integer intervals do not apply
                else:
                    iv = self._eval(rhs, intervals, fn, None)
                old = intervals.get(name)
                if old is None:
                    intervals[name] = iv
                    changed = True
                else:
                    joined = (min(old[0], iv[0]), max(old[1], iv[1]))
                    if joined != old:
                        # Widen after a few rounds so counters converge:
                        # a bound that is still moving jumps to the i64
                        # extreme (sound: it only loses precision).
                        if _round >= 4:
                            joined = (MIN_I64 if joined[0] < old[0] else old[0],
                                      MAX_I64 if joined[1] > old[1] else old[1])
                        intervals[name] = joined
                        changed = True
            if not changed:
                break
        self._intervals[fn.name] = intervals
        if not hasattr(self, "_assignments"):
            self._assignments = {}
        self._assignments[fn.name] = assignments

    def fn_at(self, pos: int) -> Optional[_FnInfo]:
        for fn in self.fns:
            if fn.body_start <= pos <= fn.body_end:
                return fn
        return None

    def alloc_len(self, fn: _FnInfo, vec: str) -> Optional[str]:
        return self._alloc_len.get(fn.name, {}).get(vec)

    # -- guard facts at a program point -----------------------------------
    def guards_at(self, pos: int) -> List[Tuple[str, str, str]]:
        """Inequalities (var, op, expr) known true at pos, var on the left."""
        memo = getattr(self, "_guards_memo", None)
        if memo is None:
            memo = self._guards_memo = {}
        if pos in memo:
            return memo[pos]
        result = self._guards_at_uncached(pos)
        memo[pos] = result
        return result

    def _guards_at_uncached(self, pos: int) -> List[Tuple[str, str, str]]:
        fn = self.fn_at(pos)
        if fn is None:
            return []
        src = self.src
        facts: List[Tuple[str, str, str]] = []
        # Walk enclosing blocks from the function body to pos.
        stack: List[Tuple[int, str]] = []  # (brace pos, header text)
        i = fn.body_start
        boundary = fn.body_start
        while i < pos:
            skipped = _skip_atom(src, i)
            if skipped is not None:
                i = min(skipped, pos)
                continue
            ch = src[i]
            if ch == "{":
                stack.append((i, src[boundary:i]))
                boundary = i + 1
            elif ch == "}":
                if stack:
                    stack.pop()
                boundary = i + 1
            elif ch == ";":
                boundary = i + 1
            i += 1
        for depth, (brace, header) in enumerate(stack):
            h = header.strip()
            # if COND { ... } / else if COND { ... }
            m = re.search(r"\bif\s+(.+)$", h, re.S)
            if m and not h.startswith("else") or (m and "else" in h):
                if m:
                    facts += _condition_facts(m.group(1), True)
            # while COND { ... }
            m = re.search(r"\bwhile\s+(.+)$", h, re.S)
            if m:
                facts += _condition_facts(m.group(1), True)
            # for VAR in START..END { ... }
            m = re.search(r"\bfor\s+&?([A-Za-z_]\w*)\s+in\s+(.+)$", h, re.S)
            if m:
                facts += _range_facts(m.group(1), m.group(2))
            # Range-loop scaffolding: the block before `loop {` declares
            # __i/__e/__s and the loop body assigns VAR = __i.
            if h == "loop" or h.endswith(" loop"):
                facts += self._scaffold_facts(fn, brace, pos)
            # Early-exit guards earlier in this block: statements before
            # pos at this block's own nesting level.
            facts += self._early_exit_facts(brace, pos)
        return facts

    def _scaffold_facts(self, fn: _FnInfo, loop_brace: int,
                        pos: int) -> List[Tuple[str, str, str]]:
        src = self.src
        # The scaffolding lets sit just before `loop {`.
        window = src[max(fn.body_start, loop_brace - 600):loop_brace]
        m = re.search(r"let\s+mut\s+(__i\d+)\s*:\s*i64\s*=\s*([^;]+);\s*"
                      r"let\s+(__e\d+)\s*:\s*i64\s*=\s*([^;]+);\s*"
                      r"let\s+(__s\d+)\s*:\s*i64\s*=\s*([^;]+);", window)
        if not m:
            return []
        start, end, step = m.group(2).strip(), m.group(4).strip(), m.group(6).strip()
        if _int_literal(step) != 1:
            return []
        # Loop variable: `VAR = __iN;` at the top of the loop body.
        body_head = src[loop_brace:pos]
        vm = re.search(rf"\b([A-Za-z_]\w*)\s*=\s*{re.escape(m.group(1))}\s*;", body_head)
        if not vm:
            return []
        var = vm.group(1)
        return [(var, ">=", start), (var, "<", end)]

    def _early_exit_facts(self, brace: int, pos: int) -> List[Tuple[str, str, str]]:
        """`if COND { return/break/continue ... }` before pos in this block
        (at the block's own level) means COND is false after it."""
        src = self.src
        facts: List[Tuple[str, str, str]] = []
        i, depth = brace + 1, 0
        seg_start = i
        while i < pos:
            skipped = _skip_atom(src, i)
            if skipped is not None:
                i = min(skipped, pos)
                continue
            ch = src[i]
            if ch == "{":
                if depth == 0:
                    header = src[seg_start:i].strip()
                    m = re.search(r"\bif\s+(.+)$", header, re.S)
                    if m:
                        close = _match_delim(src, i)
                        if 0 <= close < pos:
                            inner = src[i + 1:close].strip()
                            if re.match(r"(return\b|break\s*;|continue\s*;)", inner):
                                facts += _condition_facts(m.group(1), False)
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    seg_start = i + 1
            elif ch == ";" and depth == 0:
                seg_start = i + 1
            i += 1
        return facts

    # -- interval evaluation ----------------------------------------------
    def interval(self, expr: str, pos: Optional[int]) -> Interval:
        fn = self.fn_at(pos) if pos is not None else None
        base = dict(self._intervals.get(fn.name, {})) if fn else {}
        if pos is not None and fn is not None:
            # Allocation-cap bounds: a mk_vec allocation that already
            # succeeded had length <= 2**28, bounding its size variable.
            for vec, alloc in self._alloc_len.get(fn.name, {}).items():
                if self._alloc_pos.get(fn.name, {}).get(vec, 0) > pos:
                    continue
                var = None
                cap = None
                a = _norm(alloc)
                m = re.fullmatch(r"ck\((\w+)\.checked_add\((\d+)\)\)\?", a)
                if m:
                    var, cap = m.group(1), MK_VEC_CAP - int(m.group(2))
                m = re.fullmatch(r"ck\((\w+)\.checked_mul\(\1\)\)\?", a)
                if m:
                    var, cap = m.group(1), int(MK_VEC_CAP ** 0.5)
                m = re.fullmatch(r"(\w+)\+(\d+)", a)
                if m:
                    var, cap = m.group(1), MK_VEC_CAP - int(m.group(2))
                if var is not None and cap is not None:
                    lo, hi = base.get(var, FULL)
                    # Only the upper bound follows (negative sizes make
                    # mk_vec return an empty vec, no lower bound).
                    base[var] = (lo, min(hi, cap))
            # Refine variable bounds with numeric guard facts.
            # Single-assignment temps (__e2 = n + 1) recomputed with the
            # refined environment, so bounds through them are usable.
            counts: Dict[str, int] = {}
            for name, _rhs in self._assignments.get(fn.name, []):
                counts[name] = counts.get(name, 0) + 1
            for name, rhs in self._assignments.get(fn.name, []):
                if name.startswith("__") and counts[name] == 1:
                    base[name] = self._eval(rhs, base, fn, pos, depth=1)
            for var, op, rhs in self.guards_at(pos):
                riv = self._eval(rhs, base, fn, pos, depth=1)
                lo, hi = base.get(var, FULL)
                if op == ">=":
                    lo = max(lo, riv[0])
                elif op == ">":
                    lo = max(lo, riv[0] + 1 if riv[0] < MAX_I64 else MAX_I64)
                elif op == "<=":
                    hi = min(hi, riv[1])
                elif op == "<":
                    hi = min(hi, riv[1] - 1 if riv[1] > MIN_I64 else MIN_I64)
                base[var] = (lo, hi)
        return self._eval(expr, base, fn, pos)

    def _eval(self, expr: str, env: Dict[str, Interval],
              fn: Optional[_FnInfo], pos: Optional[int], depth: int = 0) -> Interval:
        if depth > 24:
            return FULL
        e = expr.strip()
        for _ in range(4):
            e2 = _strip_parens(e)
            if e2.endswith("?"):
                e2 = e2[:-1].strip()
            if e2 == e:
                break
            e = e2
        lit = _int_literal(e)
        if lit is not None:
            return (lit, lit)
        if re.fullmatch(r"[A-Za-z_]\w*", e):
            return env.get(e, FULL)
        # Casts: EXPR as i64 / usize / u32 (f64 handled by callers).
        m = re.match(r"^(.+?)\s+as\s+(i64|usize|u32|u64|i32)$", e, re.S)
        if m and _find_top(e, " as ") == len(m.group(1)):
            inner = self._eval(m.group(1), env, fn, pos, depth + 1)
            if m.group(2) in ("usize", "u32", "u64"):
                return (max(inner[0], 0), inner[1])
            return inner
        # len() of a Vec/slice: non-negative; mk_vec locals are capped.
        m = re.fullmatch(r"(?:&)?([A-Za-z_]\w*)(?:\[\.\.\])?\.len\(\)", _norm(e).replace(" ", ""))
        if m or re.search(r"\.len\(\)$", e):
            vec = m.group(1) if m else None
            if fn is not None and vec and self.alloc_len(fn, vec) is not None:
                return (0, MK_VEC_CAP)
            return (0, MAX_I64)
        # Helper calls with known result ranges.
        m = re.match(r"^(mod_i|fdiv_i|ix|ck)\s*\(", e)
        if m:
            open_i = e.index("(")
            close = _match_delim(e, open_i)
            if close == len(e) - 1:
                args = _split_top(e[open_i + 1:close])
                if m.group(1) == "ck" and len(args) == 1:
                    return self._eval(args[0], env, fn, pos, depth + 1)
                if m.group(1) == "ix":
                    return (0, MAX_I64)
                if len(args) == 2:
                    a = self._eval(args[0], env, fn, pos, depth + 1)
                    b = self._eval(args[1], env, fn, pos, depth + 1)
                    if m.group(1) == "mod_i" and b[0] > 0:
                        return (0, b[1] - 1)
                    if m.group(1) == "mod_i" and b[1] < 0:
                        return (b[0] + 1, 0)
                    if m.group(1) == "fdiv_i" and b[0] > 0 and a[0] >= 0:
                        return (0, a[1] // b[0])
                    return FULL
        # Checked arithmetic: on the success path the result fits i64.
        # The outermost checked op is the one whose argument list closes
        # at the end of the expression.
        m = None
        for cand in re.finditer(r"\.checked_(add|sub|mul|neg)\s*\(", e):
            open_c = e.index("(", cand.start())
            if _match_delim(e, open_c) == len(e) - 1:
                m = cand
                break
        if m:
            recv = e[:m.start()]
            open_i = e.index("(", m.start())
            close = _match_delim(e, open_i)
            if close == len(e) - 1:
                a = self._eval(recv, env, fn, pos, depth + 1)
                if m.group(1) == "neg":
                    return _clamp_i64((-a[1], -a[0]))
                b = self._eval(e[open_i + 1:close], env, fn, pos, depth + 1)
                return _clamp_i64(_arith(m.group(1), a, b))
        # Unary minus / not.
        if e.startswith("-"):
            inner = self._eval(e[1:], env, fn, pos, depth + 1)
            return _clamp_i64((-inner[1], -inner[0]))
        # Binary operators, lowest precedence first.
        for ops in (("<<", ">>"), ("+", "-"), ("*", "/", "%"), ("&", "|", "^")):
            split = _split_binary(e, ops)
            if split:
                lhs, op, rhs = split
                a = self._eval(lhs, env, fn, pos, depth + 1)
                b = self._eval(rhs, env, fn, pos, depth + 1)
                if op == "+":
                    return _arith("add", a, b)
                if op == "-":
                    return _arith("sub", a, b)
                if op == "*":
                    # Symbolic cap: x * n with x < n and an n*n mk_vec
                    # allocation already succeeded => product < 2**28.
                    cap = self._product_cap(lhs, rhs, fn, pos)
                    if cap is not None:
                        return (0, cap)
                    return _arith("mul", a, b)
                if op == "%" and b[0] > 0 and a[0] >= 0:
                    return (0, b[1] - 1)
                if op == "&" and b[0] >= 0 and a[0] >= 0:
                    return (0, b[1])
                if op == ">>" and a[0] >= 0 and b[0] >= 0:
                    return (0, a[1] >> min(b[0], 62) if a[1] < (1 << 62) else MAX_I64)
                return FULL
        return FULL

    def _product_cap(self, lhs: str, rhs: str, fn: Optional[_FnInfo],
                     pos: Optional[int]) -> Optional[int]:
        """x * n (or n * x) where a guard gives 0 <= x < n and some local
        Vec was allocated with length n*n via mk_vec (so n*n <= 2**28 on
        any path reaching here): the product is < 2**28."""
        if fn is None or pos is None:
            return None
        x, n = _strip_parens(lhs), _strip_parens(rhs)
        for a, b in ((x, n), (n, x)):
            if not (re.fullmatch(r"[A-Za-z_]\w*", a) and re.fullmatch(r"[A-Za-z_]\w*", b)):
                continue
            allocs = self._alloc_len.get(fn.name, {})
            if not any(_is_product_of(expr, b)
                       and self._alloc_pos.get(fn.name, {}).get(vec, 0) < pos
                       for vec, expr in allocs.items()):
                continue
            facts = self.guards_at(pos)
            if (a, "<", b) in [(v, o, _strip_parens(r)) for v, o, r in facts] and \
                    self.interval(a, pos)[0] >= 0:
                return MK_VEC_CAP
        return None

    # -- proof obligations --------------------------------------------------
    def prove_nonneg(self, expr: str, pos: int) -> bool:
        return self.interval(expr, pos)[0] >= 0

    def prove_positive(self, expr: str, pos: int) -> bool:
        return self.interval(expr, pos)[0] > 0

    def prove_lt_len(self, expr: str, vec: str, pos: int) -> bool:
        """0 <= expr < len(vec) at pos."""
        if not self.prove_nonneg(expr, pos):
            return False
        fn = self.fn_at(pos)
        if fn is None:
            return False
        e = _strip_parens(expr)
        facts = [(v, o, _norm(r)) for v, o, r in self.guards_at(pos)]
        # Resolve single-assignment temps in bounds: i < __e2 where
        # __e2 = ck(n.checked_add(1))? and len(flags) == that expression.
        body = self.src[fn.body_start:fn.body_end]
        resolved = []
        for v, o, r in facts:
            if re.fullmatch(r"__\w+", r):
                defs = re.findall(rf"(?<![\w.]){re.escape(r)}"
                                  rf"(?:\s*:\s*[^=;]+?)?\s*=(?![=>])\s*([^;]+);",
                                  body)
                if len(defs) == 1:
                    r = _norm(defs[0])
            resolved.append((v, o, r))
        facts = resolved
        alloc = self.alloc_len(fn, vec)
        # Direct guard: expr < len(vec) (in either spelling).
        len_forms = {_norm(f"{vec}.len() as i64"), _norm(f"(&{vec}[..]).len() as i64"),
                     _norm(f"{vec}.len()")}
        if re.fullmatch(r"[A-Za-z_]\w*", e):
            for v, o, r in facts:
                if v == e and o == "<" and r in len_forms:
                    return True
                # expr <= bound and len(vec) == bound + 1 (allocation).
                if v == e and o == "<=" and alloc is not None \
                        and _is_plus_one(alloc, r):
                    return True
                if v == e and o == "<" and alloc is not None \
                        and _norm(alloc) == r:
                    return True
            # Numeric: interval hi below a literal allocation length.
            if alloc is not None:
                lit = _int_literal(alloc)
                if lit is not None and self.interval(e, pos)[1] < lit:
                    return True
        # Index arithmetic i*n + j into an n*n allocation, i,j in [0, n).
        m = re.match(r"^(.+?)\s*\+\s*([A-Za-z_]\w*)$", e, re.S)
        if m and alloc is not None:
            prod = _strip_parens(m.group(1))
            # prod may be ck(i.checked_mul(n))? or (i * n)
            pm = re.match(r"^(?:ck\()?([A-Za-z_]\w*)(?:\.checked_mul\((\w+)\)\)\?|\s*\*\s*(\w+))$",
                          prod)
            if pm:
                i_var, n_var = pm.group(1), pm.group(2) or pm.group(3)
                j_var = m.group(2)
                if _is_product_of(alloc, n_var):
                    fact_set = {(v, o, r) for v, o, r in facts}
                    if (i_var, "<", n_var) in fact_set and \
                            (j_var, "<", n_var) in fact_set and \
                            self.prove_nonneg(i_var, pos) and \
                            self.prove_nonneg(j_var, pos):
                        return True
        return False

    def prove_no_overflow(self, op: str, a: str, b: Optional[str],
                          pos: int, site_var: Optional[str] = None) -> bool:
        """checked_op(a, b) cannot overflow at pos."""
        ia = self.interval(a, pos)
        if op == "neg":
            return ia[0] > MIN_I64
        assert b is not None
        ib = self.interval(b, pos)
        if op == "mul":
            cap = self._product_cap(a, b, self.fn_at(pos), pos)
            if cap is not None:
                return True
        result = _arith(op, ia, ib)
        if MIN_I64 <= result[0] and result[1] <= MAX_I64:
            return True
        # var + 1 / var - 1 with a guard var < end (end is i64, so
        # var <= MAX-1) or var > start (var >= MIN+1).
        if _int_literal(b) == 1 and re.fullmatch(r"[A-Za-z_]\w*",
                                                 _strip_parens(a)):
            var = _strip_parens(a)
            for v, o, _r in self.guards_at(pos):
                if v == var and ((op == "add" and o == "<")
                                 or (op == "sub" and o == ">")):
                    return True
            # Counter rule: var starts at a non-negative constant, its
            # only mutation is this +1, and it sits inside a range loop
            # with non-negative start executed at most once (not nested
            # in another loop): increments <= trip count <= MAX, and the
            # value before the last increment is at most MAX-1.
            if op == "add" and site_var == var:
                return self._counter_proof(var, pos)
        return False

    def _counter_proof(self, var: str, pos: int) -> bool:
        fn = self.fn_at(pos)
        if fn is None:
            return False
        body = self.src[fn.body_start:fn.body_end]
        # Mutations of var: assignments other than a constant init and
        # the checked +1 itself disqualify.
        inits = 0
        for m in re.finditer(rf"(?m)^[ \t]*(?:let\s+mut\s+)?{re.escape(var)}"
                             rf"(?:\s*:\s*[^=;]+)?\s*=\s*(.+);[ \t]*$", body):
            rhs = m.group(1).strip()
            if re.fullmatch(rf"ck\({re.escape(var)}\.checked_add\(\(?1(?:i64)?\)?\)\)\?",
                            rhs):
                continue
            lit = _int_literal(rhs)
            if lit is not None and lit >= 0:
                inits += 1
                continue
            if re.fullmatch(r"0(?:i64)?", rhs):
                inits += 1
                continue
            return False
        if inits == 0:
            return False
        # Enclosing loops: exactly one range loop (scaffold or for-range)
        # with non-negative start, and no enclosing while/loop besides it.
        facts = self.guards_at(pos)
        starts = [r for v, o, r in facts if o == ">=" and v != var]
        if not starts:
            return False
        # Count loop headers enclosing pos.
        loops = 0
        i = fn.body_start
        stack: List[str] = []
        boundary = fn.body_start
        while i < pos:
            skipped = _skip_atom(self.src, i)
            if skipped is not None:
                i = min(skipped, pos)
                continue
            ch = self.src[i]
            if ch == "{":
                stack.append(self.src[boundary:i].strip())
                boundary = i + 1
            elif ch == "}":
                if stack:
                    stack.pop()
                boundary = i + 1
            elif ch == ";":
                boundary = i + 1
            i += 1
        for header in stack:
            if re.search(r"\bloop\s*$", header) or re.search(r"\bfor\s+.+\bin\b", header) \
                    or re.search(r"\bwhile\b", header):
                loops += 1
        if loops != 1:
            return False
        # The range start must be provably non-negative.
        return any(self.interval(s, pos)[0] >= 0 for s in starts)


def _clamp_i64(iv: Interval) -> Interval:
    return (max(iv[0], MIN_I64), min(iv[1], MAX_I64))


def _arith(op: str, a: Interval, b: Interval) -> Interval:
    if op == "add":
        return (a[0] + b[0], a[1] + b[1])
    if op == "sub":
        return (a[0] - b[1], a[1] - b[0])
    if op == "mul":
        vals = [a[0] * b[0], a[0] * b[1], a[1] * b[0], a[1] * b[1]]
        return (min(vals), max(vals))
    return FULL


def _split_binary(e: str, ops: Sequence[str]) -> Optional[Tuple[str, str, str]]:
    """Split at the rightmost top-level operator in ops (left-assoc)."""
    depth, i, n = 0, 0, len(e)
    best: Optional[Tuple[int, str]] = None
    while i < n:
        if e[i] in '/\"\'rb':
            skipped = _skip_atom(e, i)
            if skipped is not None:
                i = skipped
                continue
        ch = e[i]
        if ch in "([{":
            depth += 1
        elif ch in ")]}":
            depth -= 1
        elif depth == 0:
            for op in ops:
                if e.startswith(op, i):
                    # Not part of ==, <=, >=, !=, ->, =>, &&, ||.
                    nxt = e[i + len(op):i + len(op) + 1]
                    prv = e[i - 1:i]
                    if nxt == "=" or prv in "<>=!&|":
                        continue
                    if op == "-" and (i == 0 or prv in "(,"):
                        continue  # unary
                    if op == "*" and prv in "(,":
                        continue  # deref
                    if op == "&" and (prv in "(," or nxt == "&"):
                        continue
                    best = (i, op)
        i += 1
    if best is None:
        return None
    i, op = best
    lhs, rhs = e[:i].strip(), e[i + len(op):].strip()
    if not lhs or not rhs:
        return None
    return lhs, op, rhs


def _condition_facts(cond: str, truth: bool) -> List[Tuple[str, str, str]]:
    """Inequality facts from a condition known true (or false)."""
    c = _strip_parens(cond.strip())
    if c.startswith("!"):
        return _condition_facts(c[1:], not truth)
    # a && b true => both; a || b false => both false.
    for sep, need in (("&&", True), ("||", False)):
        idx = _find_top(c, sep)
        if idx >= 0:
            if truth == need:
                return (_condition_facts(c[:idx], truth)
                        + _condition_facts(c[idx + 2:], truth))
            return []
    m = re.match(r"^(.+?)\s*(<=|>=|==|!=|<|>)\s*(.+)$", c, re.S)
    if not m or _find_top(c, m.group(2)) != len(m.group(1)):
        # Ensure the operator is top-level (not inside a call/parens).
        for op in ("<=", ">=", "==", "!=", "<", ">"):
            idx = _find_top(c, op)
            if idx > 0:
                m = re.match(r"^(.+?)\s*(<=|>=|==|!=|<|>)\s*(.+)$",
                             c[:idx] + " " + op + " " + c[idx + len(op):], re.S)
                break
        else:
            return []
    lhs, op, rhs = m.group(1).strip(), m.group(2), m.group(3).strip()
    flip = {"<": ">=", ">": "<=", "<=": ">", ">=": "<", "==": "!=", "!=": "=="}
    if not truth:
        op = flip[op]
    if op in ("==", "!="):
        return []
    swap = {"<": ">", ">": "<", "<=": ">=", ">=": "<="}
    if re.fullmatch(r"[A-Za-z_]\w*", _strip_parens(lhs)):
        return [(_strip_parens(lhs), op, rhs)]
    if re.fullmatch(r"[A-Za-z_]\w*", _strip_parens(rhs)):
        return [(_strip_parens(rhs), swap[op], lhs)]
    return []


def _range_facts(var: str, iterable: str) -> List[Tuple[str, str, str]]:
    it = _strip_parens(iterable.strip())
    idx = _find_top(it, "..=")
    if idx >= 0:
        return [(var, ">=", it[:idx].strip()), (var, "<=", it[idx + 3:].strip())]
    idx = _find_top(it, "..")
    if idx >= 0 and not it[idx:].startswith("..."):
        return [(var, ">=", it[:idx].strip()), (var, "<", it[idx + 2:].strip())]
    return []


def _is_plus_one(alloc: str, bound_norm: str) -> bool:
    """alloc == bound + 1 (in checked or plain spelling)?"""
    a = _norm(alloc)
    if a == f"ck({bound_norm}.checked_add(1))?":
        return True
    if a == f"{bound_norm}+1":
        return True
    return False


def _is_product_of(alloc: str, var: str) -> bool:
    a = _norm(alloc)
    return a in (f"ck({var}.checked_mul({var}))?", f"{var}*{var}",
                 f"ck({var}.checked_mul({var}))")


# ---------------------------------------------------------------------------
# Transformation plumbing
# ---------------------------------------------------------------------------

# name -> (what it does, why it is safe).  Mirrored in docs/OPTIMIZER.md.
TRANSFORM_CATALOG: Dict[str, Tuple[str, str]] = {
    "dead_prelude": (
        "Remove prelude helpers unreachable from the compiled functions",
        "Reachability closure from cp_entry/cp_free_* exports; an item is "
        "kept if any kept item names it (impl blocks and macro invocations "
        "are kept when their target type is reachable)."),
    "loop_idiom": (
        "Range-loop scaffolding -> for-range; list iteration -> for-&x; "
        "loop+break-guard -> while",
        "Only for literal step 1 (or -1 with literal end), where the "
        "scaffolding's step-0 error and overflow-done flag are provably "
        "unreachable; the loop variable is still assigned each iteration "
        "when it is used after the loop or mutated in the body."),
    "iterator_zip": (
        "Index loop over range(len(a)) reading a[i]/b[i] -> iter()/zip()",
        "Loop variable used only in those reads, lists unmutated in the "
        "body, element types Copy; a length guard reproduces the "
        "IndexError (Err(4)) a shorter second list would raise. Skipped "
        "inside try/except, where error timing is observable."),
    "bounds_elision": (
        "ix(i, v.len())? -> i as usize where 0 <= i < len(v) is proven",
        "Proof from range-loop bounds, allocation-length relations "
        "(len(flags) == n+1 with j <= n), or i*n+j into an n*n allocation "
        "with i,j < n. Otherwise ix stays: it is what turns a bad index "
        "into a Python IndexError."),
    "floor_div_mod_native": (
        "mod_i/fdiv_i -> % / / & >> where signs are proven",
        "Floor and truncating division agree when dividend and divisor "
        "have the same sign (or dividend is 0); divisor proven non-zero "
        "drops the ZeroDivision check. Power-of-two divisors become "
        "mask/shift. Unproven signs keep the helper: -7 // 2 == -4."),
    "overflow_elision": (
        "ck(x.checked_op(y))? -> x op y where overflow is proven impossible",
        "Interval analysis (e.g. state in [0, 2**31) so "
        "1103515245*state+12345 < i64::MAX), guard facts (n >= 2 after "
        "the fib base case), the mk_vec 2**28 allocation cap, and the "
        "counter rule (a +1 counter inside one non-negative range loop "
        "cannot reach i64::MAX). Unproven checks stay: they are what "
        "hands big-int results back to CPython."),
    "float_div_native": (
        "div_f(x, const) -> x / const (or x * 2**-k for power-of-two const)",
        "div_f only adds a zero-divisor check; a non-zero constant "
        "discharges it. Scaling by a power of two is exact, so "
        "multiplication by the reciprocal is bit-identical."),
    "const_propagation": (
        "Literal folding, redundant casts/parens, dead initialisers, "
        "unreachable Err(1), len() spelling",
        "Each rewrite is a syntactic identity in Rust; dead-init removal "
        "requires the same literal re-assigned before any read."),
    "depth_param_elision": (
        "Remove the __d recursion-depth parameter when the call graph is acyclic",
        "Depth is then bounded by the number of compiled functions "
        "(< 1500), so the Err(5) guard can never fire. Recursive "
        "functions keep it: it reproduces RecursionError."),
    "inline_helpers": (
        "#[inline(always)] on small non-recursive helpers",
        "Inlining hint only; no semantic change."),
    "dce": (
        "Dead declaration/store elimination",
        "Only pure right-hand sides with no later read before "
        "reassignment or function end."),
    "cse_hoisting": (
        "Common-subexpression elimination and loop-invariant hoisting",
        "Pure int/len/cast expressions only; float arithmetic is not "
        "reassociated. Invariants must not be assigned or mutated in "
        "the loop."),
    "readonly_slice": (
        "Read-only list parameter &mut Vec<T> -> &[T]",
        "Parameter never mutated, never passed by &mut/value, every use "
        "slice-compatible; entry then skips the input copy and the "
        "copyback clone. The caller is told which containers are "
        "read-only so it does not apply the empty copyback."),
    "algorithm_substitution": (
        "Closed forms and iterator algorithms for accumulation loops",
        "Arithmetic series / sum of squares / geometric power in i128 "
        "with Err(1) CPython fallback on overflow; iterator count/min/"
        "max/position, slice fill, extend_from_slice copy. Skipped "
        "inside try/except where error timing is observable."),
    "float_reassoc": (
        "Float reduction into 4 partial sums (level 5 + permission)",
        "Reassociation changes rounding; only with explicit permission."),
    "approx_math": (
        "Approximate reciprocal-sqrt / pow-to-sqrt (level 5 + permission)",
        "Changes results beyond last-ulp; only with explicit permission."),
    "readable_names": (
        "cp_<name>_<n> and generated temps renamed to meaningful names",
        "Renaming only, collision-checked per scope; runs last."),
    "char_scalarize": (
        "One-char string variable Vec<u32> -> i64 codepoint",
        "Every assignment is a one-element vec/index and every use a "
        "one-char literal comparison or ord(); one-char string "
        "comparison is codepoint comparison. Removes a Vec allocation "
        "per iteration. Any unaccounted use aborts the rewrite."),
    "alloc_elision": (
        "(vec![...]).to_vec() -> vec![...]",
        "vec! already owns a Vec; the clone is unobservable."),
    "type_narrowing": (
        "Index loop variable i64 -> usize; 0/1 Vec<i64> -> Vec<bool>",
        "usize: variable only indexes the vec whose length bounds the "
        "loop. bool: every write is a 0/1 literal and every read is a "
        "truthiness test, so the narrower element type is unobservable "
        "except in memory bandwidth."),
}


def _apply_replacements(src: str, reps: List[Tuple[int, int, str]]) -> str:
    reps = sorted(reps)
    out, last = [], 0
    for start, end, text in reps:
        if start < last:
            continue  # overlapping: first (leftmost) wins; caller re-runs
        out.append(src[last:start])
        out.append(text)
        last = end
    out.append(src[last:])
    return "".join(out)


def _call_sites(src: str, name: str) -> List[Tuple[int, int, List[str], bool]]:
    """(start, end, args, has_question) for `name(args)` / `name(args)?`."""
    out = []
    for m in re.finditer(rf"\b{name}\s*\(", src):
        open_i = src.index("(", m.start())
        close = _match_delim(src, open_i)
        if close < 0:
            continue
        end = close + 1
        has_q = end < len(src) and src[end] == "?"
        if has_q:
            end += 1
        args = _split_top(src[open_i + 1:close]) if src[open_i + 1:close].strip() else []
        out.append((m.start(), end, [a.strip() for a in args], has_q))
    return out


def _receiver_span(src: str, dot: int) -> Optional[Tuple[int, int]]:
    """Span of the primary expression ending just before src[dot] == '.'."""
    i = dot - 1
    while i >= 0 and src[i] in " \t":
        i -= 1
    if i < 0:
        return None
    end = i + 1
    if src[i] == "?":
        i -= 1
    if i >= 0 and src[i] in ")]}":
        # Scan backwards for the matching opener.
        pairs = {")": "(", "]": "[", "}": "{"}
        depth, j = 0, i
        while j >= 0:
            ch = src[j]
            if ch in ")]}":
                depth += 1
            elif ch in "([{":
                depth -= 1
                if depth == 0:
                    break
            j -= 1
        if j < 0:
            return None
        i = j - 1
        # Include a preceding callee name / path: ck(...), a.b(...), vec![...]
        while i >= 0 and (src[i].isalnum() or src[i] in "_.!:"):
            i -= 1
        return (i + 1, end)
    while i >= 0 and (src[i].isalnum() or src[i] in "_."):
        i -= 1
    if i + 1 >= end:
        return None
    return (i + 1, end)


def _in_user_fn(analysis: _Analysis, pos: int) -> bool:
    return analysis.fn_at(pos) is not None


# ---------------------------------------------------------------------------
# Individual transformations.  Each returns (new_source, count, justification)
# and must only fire under its proof obligation.
# ---------------------------------------------------------------------------

def _t_dead_prelude(src: str) -> Tuple[str, int, str]:
    items = _split_items(src)
    kept = [it.keep_always for it in items]
    # cp_free_<kind> is only needed when cp_entry actually hands out a
    # buffer of that kind; the caller tolerates missing free functions
    # for kinds it never receives.
    entry = src[src.rfind("fn cp_entry"):] if "fn cp_entry" in src else ""
    buffer_kinds = set(re.findall(r"\*mut \*mut (\w+)", entry))
    for idx, it in enumerate(items):
        if it.name.startswith("cp_free_") and \
                it.name[len("cp_free_"):] not in buffer_kinds:
            kept[idx] = False
    referenced = set()
    for it, k in zip(items, kept):
        if k:
            referenced.update(_idents(it.text))
    changed = True
    while changed:
        changed = False
        for idx, it in enumerate(items):
            if kept[idx] or not it.name:
                continue
            if it.name.startswith("cp_free_"):
                continue
            if it.name in referenced:
                kept[idx] = True
                referenced.update(_idents(it.text))
                changed = True
    # Standalone comments belong to the item that follows them; drop
    # comments whose item was removed (orphaned helper explanations).
    for idx, it in enumerate(items):
        if it.kind == "other" and it.text.strip().startswith("//"):
            following = next((kept[j] for j in range(idx + 1, len(items))
                              if items[j].kind != "other"), False)
            if not following:
                kept[idx] = False
    removed = [it for it, k in zip(items, kept) if not k]
    if not removed:
        return src, 0, ""
    out = "".join(it.text for it, k in zip(items, kept) if k)
    if not out.endswith("\n"):
        out += "\n"
    return out, len(removed), (
        f"{len(removed)} unreachable prelude items removed "
        f"(reachability closure from cp_entry/cp_free_* exports)")


_RANGE_SCAFFOLD = re.compile(
    r"(?P<indent>[ ]*)\{\n"
    r"[ ]*let mut (?P<iv>__i\d+): i64 = (?P<start>[^;]+); "
    r"let (?P<ev>__e\d+): i64 = (?P<end>[^;]+); "
    r"let (?P<sv>__s\d+): i64 = (?P<step>[^;]+);\n"
    r"[ ]*if (?P=sv) == 0 \{ return Err\(2\); \}\n"
    r"[ ]*let mut (?P<dn>__dn\d+) = false;\n"
    r"[ ]*loop \{\n"
    r"[ ]*if (?P=dn) \|\| !\(if (?P=sv) > 0 \{ (?P=iv) < (?P=ev) \} "
    r"else \{ (?P=iv) > (?P=ev) \}\) \{ break; \}\n"
    r"[ ]*(?P<var>[A-Za-z_]\w*) = (?P=iv);\n"
    r"[ ]*match (?P=iv)\.checked_add\((?P=sv)\) "
    r"\{ Some\(v\) => (?P=iv) = v, None => (?P=dn) = true \}\n")


def _reindent(body: str, indent: str) -> str:
    """Re-indent a loop body so its shallowest line sits at indent."""
    lines = body.split("\n")
    indents = [len(l) - len(l.lstrip(" ")) for l in lines if l.strip()]
    if not indents:
        return body
    shift = min(indents) - len(indent)
    if shift <= 0:
        return body
    return "\n".join(l[shift:] if len(l) >= shift else l for l in lines)


def _t_loop_idiom(src: str) -> Tuple[str, int, str]:
    total = 0
    for _ in range(64):  # nested loops: one scaffold per pass
        analysis = _analysis(src)
        m = None
        for cand in _RANGE_SCAFFOLD.finditer(src):
            if _in_user_fn(analysis, cand.start()):
                m = cand
                break
        if m is None:
            break
        step = _int_literal(m.group("step"))
        loop_brace = src.index("loop {", m.start()) + len("loop ")
        loop_close = _match_delim(src, loop_brace)
        scaffold_close = loop_close + 1
        while scaffold_close < len(src) and src[scaffold_close] in " \t\n":
            scaffold_close += 1
        if loop_close < 0 or scaffold_close >= len(src) \
                or src[scaffold_close] != "}":
            break
        body = src[m.end():loop_close]
        temps = [m.group(g) for g in ("iv", "ev", "sv", "dn")]
        if any(re.search(rf"\b{t}\b", body) for t in temps):
            break
        indent = m.group("indent")
        var = m.group("var")
        fn = analysis.fn_at(m.start())
        after = src[scaffold_close + 1:fn.body_end] if fn else ""
        var_used_after = bool(re.search(rf"\b{re.escape(var)}\b", after))
        var_assigned = bool(re.search(
            rf"(?m)^[ ]*{re.escape(var)}\s*=(?!=)", body))
        start, end = m.group("start").strip(), m.group("end").strip()
        hoist = ""
        if "?" in end:
            hoist += f"{indent}let {m.group('ev')}: i64 = {end};\n"
            end = m.group("ev")
        if "?" in start:
            hoist += f"{indent}let {m.group('iv')}: i64 = {start};\n"
            start = m.group("iv")
        if step == 1:
            iterable = f"{start}..{end}"
        elif step == -1 and _int_literal(end) is not None:
            iterable = f"({_int_literal(end) + 1}..={start}).rev()"
        else:
            break  # unproven step: scaffolding is load-bearing
        if var_used_after or var_assigned:
            header = f"{indent}for {m.group('iv')} in {iterable} {{\n"
            assign = f"{indent}    {var} = {m.group('iv')};\n"
            replacement = hoist + header + assign + _reindent(body, indent + "    ").rstrip() + f"\n{indent}}}"
        else:
            header = f"{indent}for {var} in {iterable} {{\n"
            replacement = hoist + header + _reindent(body, indent + "    ").rstrip() + f"\n{indent}}}"
        src = src[:m.start()] + replacement + src[scaffold_close + 1:]
        total += 1
    # List iteration: { let __w = &v[..]; for __k in 0..__w.len() {
    #     x = unsafe { *__w.get_unchecked(__k) }; BODY } }
    src, n = _list_iter_idiom(src)
    total += n
    src, n = _while_idiom(src)
    total += n
    if not total:
        return src, 0, ""
    return src, total, ("range scaffolding/list-index/while-guard loops "
                        "rewritten as for/while idioms (literal step proven)")


_LIST_ITER = re.compile(
    r"(?P<indent>[ ]*)\{ let (?P<w>__w\d+) = &(?P<vec>[A-Za-z_]\w*)\[\.\.\];\n"
    r"[ ]*for (?P<k>__k\d+) in 0\.\.(?P=w)\.len\(\) \{\n"
    r"[ ]*(?P<var>[A-Za-z_]\w*) = unsafe \{ \*(?P=w)\.get_unchecked\((?P=k)\) \};\n")


def _list_iter_idiom(src: str) -> Tuple[str, int]:
    total = 0
    for _ in range(64):
        analysis = _analysis(src)
        m = None
        for cand in _LIST_ITER.finditer(src):
            if _in_user_fn(analysis, cand.start()):
                m = cand
                break
        if m is None:
            break
        for_brace = src.index("{", src.index("for ", m.start()))
        for_close = _match_delim(src, for_brace)
        block_close = for_close + 1
        while block_close < len(src) and src[block_close] in " \t\n":
            block_close += 1
        if for_close < 0 or block_close >= len(src) or src[block_close] != "}":
            break
        body = src[m.end():for_close]
        vec, var = m.group("vec"), m.group("var")
        fn = analysis.fn_at(m.start())
        decl = fn.decl_types.get(var, "") if fn else ""
        if decl not in ("i64", "f64", "bool", "u32"):
            break  # non-Copy element: &x pattern would change semantics
        if re.search(rf"\b{m.group('w')}\b|\b{m.group('k')}\b", body):
            break
        if _vec_mutated(body, vec):
            break  # iterator borrows vec; mutation would not compile
        after = src[block_close + 1:fn.body_end] if fn else ""
        indent = m.group("indent")
        if re.search(rf"\b{re.escape(var)}\b", after) or re.search(
                rf"(?m)^[ ]*{re.escape(var)}\s*=(?!=)", body):
            replacement = (f"{indent}for &__opt_item in {vec}.iter() {{\n"
                           f"{indent}    {var} = __opt_item;\n"
                           + _reindent(body, indent + "    ").rstrip() + f"\n{indent}}}")
        else:
            replacement = (f"{indent}for &{var} in {vec}.iter() {{\n"
                           + _reindent(body, indent + "    ").rstrip() + f"\n{indent}}}")
        src = src[:m.start()] + replacement + src[block_close + 1:]
        total += 1
    return src, total


def _vec_mutated(body: str, vec: str) -> bool:
    v = re.escape(vec)
    return bool(re.search(
        rf"\b{v}\s*\.\s*(?:push|pop|insert|remove|clear|extend|sort|reverse|"
        rf"splice|truncate|resize|append|drain|retain)\b"
        rf"|&mut\s+{v}\b"
        rf"|^[ ]*{v}\s*(?:\[[^\]]*\]\s*)?=(?!=)", body, re.M))


def _while_idiom(src: str) -> Tuple[str, int]:
    total = 0
    for _ in range(64):
        analysis = _analysis(src)
        found = None
        for m in re.finditer(r"(?m)^(?P<indent>[ ]*)loop \{\n"
                             r"[ ]*if !\((?P<cond>.+)\) \{ break; \}\n", src):
            if not _in_user_fn(analysis, m.start()):
                continue
            cond = m.group("cond")
            # cond must be one balanced expression on this line.
            if _match_delim("(" + cond + ")", 0) != len(cond) + 1:
                continue
            # Not a range scaffold (handled above / load-bearing there).
            if "__dn" in cond or "__s" in cond:
                continue
            found = m
            break
        if found is None:
            break
        m = found
        cond = _strip_parens(m.group("cond"))
        replacement = f"{m.group('indent')}while {cond} {{\n"
        src = src[:m.start()] + replacement + src[m.end():]
        total += 1
    return src, total


def _t_iterator_zip(src: str) -> Tuple[str, int, str]:
    total = 0
    for _ in range(32):
        analysis = _analysis(src)
        done = False
        for m in re.finditer(r"(?m)^(?P<indent>[ ]*)for (?P<var>[A-Za-z_]\w*) "
                             r"in 0\.\.(?P<end>[^\n{]+) \{\n", src):
            if not _in_user_fn(analysis, m.start()):
                continue
            fn = analysis.fn_at(m.start())
            fn_text = src[fn.body_start:fn.body_end]
            if "__flow" in fn_text or "__res" in fn_text:
                continue  # try/except: error timing is observable
            end_norm = _norm(m.group("end"))
            base_vec = None
            for vec in fn.decl_types:
                if end_norm in (_norm(f"{vec}.len() as i64"),
                                _norm(f"(&{vec}[..]).len() as i64")):
                    base_vec = vec
                    break
            if base_vec is None:
                continue
            brace = src.index("{", m.start())
            close = _match_delim(src, brace)
            if close < 0:
                continue
            body = src[m.end():close]
            var = m.group("var")
            # Index-read patterns using var.
            pat = re.compile(
                r"unsafe \{ \*(?P<vec>[A-Za-z_]\w*)\.get_unchecked\("
                r"(?:ix\(" + re.escape(var) + r", (?P=vec)\.len\(\)\)\?|"
                r"\(?" + re.escape(var) + r"\)? as usize)\) \}"
                r"|(?P<vec2>[A-Za-z_]\w*)\[(?:ix\(" + re.escape(var) +
                r", (?P=vec2)\.len\(\)\)\?|\(?" + re.escape(var) +
                r"\)? as usize)\]")
            reads = list(pat.finditer(body))
            if not reads:
                continue
            vecs: List[str] = []
            for r in reads:
                v = r.group("vec") or r.group("vec2")
                if v not in vecs:
                    vecs.append(v)
            if base_vec not in vecs:
                vecs.insert(0, base_vec)
            # Every use of var must be inside a read pattern.
            masked = pat.sub(" ", body)
            if re.search(rf"\b{re.escape(var)}\b", masked):
                continue
            if any(_vec_mutated(body, v) for v in vecs):
                continue
            # Element types must be Copy.
            copy_elems = ("Vec<i64>", "Vec<f64>", "Vec<bool>", "Vec<u32>",
                          "&mut Vec<i64>", "&mut Vec<f64>", "&mut Vec<bool>",
                          "&mut Vec<u32>", "&[i64]", "&[f64]", "&[bool]",
                          "&[u32]")
            if any(fn.decl_types.get(v, "") not in copy_elems for v in vecs):
                continue
            after = src[close + 1:fn.body_end]
            if re.search(rf"\b{re.escape(var)}\b", after):
                continue
            new_body = pat.sub(
                lambda r: f"__opt_{(r.group('vec') or r.group('vec2'))}", body)
            indent = m.group("indent")
            guards = "".join(
                f"{indent}if {v}.len() < {base_vec}.len() "
                f"{{ return Err(4); }}\n"
                for v in vecs if v != base_vec)
            if len(vecs) == 1:
                binding = f"&__opt_{vecs[0]}"
                iterable = f"{vecs[0]}.iter()"
            else:
                binding = "(" + ", ".join(f"&__opt_{v}" for v in vecs) + ")"
                iterable = ".zip(".join(f"{v}.iter()" for v in vecs) + \
                    ")" * (len(vecs) - 1)
                if len(vecs) > 2:
                    # zip chains nest: ((a, b), c)
                    binding = "(" * (len(vecs) - 2) + \
                        f"&__opt_{vecs[0]}, &__opt_{vecs[1]}" + \
                        "".join(f"), &__opt_{v}" for v in vecs[2:]) + ")"
            replacement = (guards + f"{indent}for {binding} in {iterable} {{\n"
                           + _reindent(new_body, indent + "    ").rstrip() + f"\n{indent}}}")
            src = src[:m.start()] + replacement + src[close + 1:]
            total += 1
            done = True
            break
        if not done:
            break
    if not total:
        return src, 0, ""
    return src, total, ("index loops rewritten as iter()/zip() with an "
                        "Err(4) length guard for shorter lists")


def _t_bounds_elision(src: str) -> Tuple[str, int, str]:
    total = 0
    for _ in range(32):
        analysis = _analysis(src)
        reps: List[Tuple[int, int, str]] = []
        for start, end, args, has_q in _call_sites(src, "ix"):
            if not has_q or len(args) != 2 or not _in_user_fn(analysis, start):
                continue
            expr, len_expr = args
            lm = re.fullmatch(r"([A-Za-z_]\w*)\.len\(\)", len_expr.strip())
            if not lm:
                continue
            vec = lm.group(1)
            if not analysis.prove_lt_len(expr, vec, start):
                continue
            # let __iN = ix(..)?; vec[__iN] = ..  ->  vec[expr as usize] = ..
            let_m = re.search(rf"let (__i\d+) = $", src[max(0, start - 40):start])
            if let_m:
                temp = let_m.group(1)
                tail = src[end:end + 200]
                use_m = re.match(rf";\n([ ]*){re.escape(vec)}\[{temp}\] = ", tail)
                if use_m:
                    stmt_start = start - len(let_m.group(0))
                    # *unsafe { .. } -- deref OUTSIDE the block: an
                    # unsafe block is not a place expression, so
                    # `unsafe { *v.get_unchecked_mut(i) } = x` does not
                    # compile (sieve, 1.2.0).
                    reps.append((stmt_start, end + use_m.end(),
                                 f"*unsafe {{ {vec}"
                                 f".get_unchecked_mut(({expr}) as usize) }} = "))
                    continue
            reps.append((start, end,
                         f"{expr} as usize" if re.fullmatch(r"[A-Za-z_]\w*", expr)
                         else f"({expr}) as usize"))
        if not reps:
            break
        # Bare vec[(expr) as usize] reads/writes become get_unchecked
        # only via the ix replacement above when already inside
        # get_unchecked; plain indexing keeps rustc's own check, which
        # the proof shows never fires and LLVM elides.
        new_src = _apply_replacements(src, reps)
        if new_src == src:
            break
        total += len(reps)
        src = new_src
    if not total:
        return src, 0, ""
    return src, total, ("ix() bounds validation elided where "
                        "0 <= index < len(vec) is proven")


def _t_floor_div_mod(src: str) -> Tuple[str, int, str]:
    total = 0
    for _ in range(32):
        analysis = _analysis(src)
        reps = []
        for name in ("mod_i", "fdiv_i"):
            for start, end, args, has_q in _call_sites(src, name):
                if not has_q or len(args) != 2 or not _in_user_fn(analysis, start):
                    continue
                a, b = args
                b_lit = _int_literal(b)
                ia = analysis.interval(a, start)
                if b_lit is not None and b_lit > 0 and ia[0] >= 0:
                    if name == "mod_i" and b_lit & (b_lit - 1) == 0:
                        text = f"(({a}) & {b_lit - 1}i64)" if b_lit > 1 else "0i64"
                    elif name == "fdiv_i" and b_lit & (b_lit - 1) == 0:
                        k = b_lit.bit_length() - 1
                        text = f"(({a}) >> {k})" if k else f"({a})"
                    elif name == "mod_i":
                        text = f"(({a}) % {b_lit}i64)"
                    else:
                        text = f"(({a}) / {b_lit}i64)"
                elif b_lit is not None and b_lit < 0 and ia[1] <= 0:
                    op = "%" if name == "mod_i" else "/"
                    text = f"(({a}) {op} ({b_lit}i64))"
                elif analysis.prove_nonneg(a, start) and \
                        analysis.prove_positive(b, start):
                    op = "%" if name == "mod_i" else "/"
                    text = f"(({a}) {op} ({b}))"
                else:
                    continue  # sign unproven: helper is load-bearing
                reps.append((start, end, text))
        if not reps:
            break
        new_src = _apply_replacements(src, reps)
        if new_src == src:
            break
        total += len(reps)
        src = new_src
    if not total:
        return src, 0, ""
    return src, total, ("floor-div/mod helpers replaced by native ops "
                        "where operand signs are proven")


def _t_overflow_elision(src: str) -> Tuple[str, int, str]:
    total = 0
    for _ in range(64):
        analysis = _analysis(src)
        reps = []
        for m in re.finditer(r"\.checked_(add|sub|mul|neg)\s*\(", src):
            if not _in_user_fn(analysis, m.start()):
                continue
            recv_span = _receiver_span(src, m.start())
            if recv_span is None:
                continue
            open_i = src.index("(", m.start())
            close = _match_delim(src, open_i)
            if close < 0:
                continue
            # Must be ck(RECV.checked_op(ARG))? wrapped.
            before = src[max(0, recv_span[0] - 3):recv_span[0]]
            after = src[close + 1:close + 3]
            if before != "ck(" or after != ")?":
                continue
            op = m.group(1)
            recv = src[recv_span[0]:recv_span[1]]
            arg = src[open_i + 1:close].strip()
            start, end = recv_span[0] - 3, close + 3
            # Assignment target on this statement, for the counter rule.
            stmt_start = max(src.rfind(";", 0, start), src.rfind("{", 0, start),
                             src.rfind("\n", 0, start))
            tm = re.search(r"([A-Za-z_]\w*)\s*=(?!=)",
                           src[stmt_start + 1:start])
            site_var = tm.group(1) if tm else None
            recv_lit, arg_lit = _int_literal(recv), _int_literal(arg)
            text = None
            if op == "neg" and recv_lit is not None and recv_lit > MIN_I64:
                text = f"({-recv_lit}i64)"
            elif recv_lit is not None and arg_lit is not None:
                val = {"add": recv_lit + arg_lit, "sub": recv_lit - arg_lit,
                       "mul": recv_lit * arg_lit}.get(op)
                if val is not None and MIN_I64 <= val <= MAX_I64:
                    text = f"({val}i64)"
            elif op in ("add", "sub") and arg_lit == 0:
                text = f"({recv})"
            elif op == "mul" and arg_lit == 1:
                text = f"({recv})"
            elif op == "mul" and recv_lit == 1:
                text = f"({arg})"
            elif op == "mul" and arg_lit == 0 and "?" not in recv \
                    and "(" not in recv:
                text = "(0i64)"
            elif analysis.prove_no_overflow(
                    op, recv, arg if op != "neg" else None, start,
                    site_var=site_var):
                sym = {"add": "+", "sub": "-", "mul": "*"}[op] \
                    if op != "neg" else None
                text = f"(-({recv}))" if op == "neg" else f"({recv} {sym} {arg})"
            if text is not None:
                reps.append((start, end, text))
        if not reps:
            break
        # Innermost first: drop reps that contain another rep.
        reps.sort(key=lambda r: (r[1] - r[0]))
        chosen: List[Tuple[int, int, str]] = []
        for r in reps:
            if any(r[0] < c[1] and c[0] < r[1] for c in chosen):
                continue
            chosen.append(r)
        new_src = _apply_replacements(src, chosen)
        if new_src == src:
            break
        total += len(chosen)
        src = new_src
    if not total:
        return src, 0, ""
    return src, total, ("checked arithmetic replaced by plain ops where "
                        "overflow is proven impossible (intervals/guards/"
                        "allocation cap/counter rule)")


def _t_float_div(src: str) -> Tuple[str, int, str]:
    total = 0
    for _ in range(32):
        analysis = _analysis(src)
        reps = []
        for start, end, args, has_q in _call_sites(src, "div_f"):
            if not has_q or len(args) != 2 or not _in_user_fn(analysis, start):
                continue
            a, b = args
            b_lit = _float_literal(b)
            if b_lit is None or b_lit == 0.0 or not _is_finite(b_lit):
                continue
            mantissa = _MATH_FREXP(abs(b_lit))[0] if _MATH_FREXP is not None else None
            if mantissa is None:
                continue
            if mantissa == 0.5:
                inv = 1.0 / b_lit
                inv_text = repr(inv)
                if "." not in inv_text and "e" not in inv_text:
                    inv_text += ".0"
                text = f"(({a}) * {inv_text}f64)"
            else:
                text = f"(({a}) / ({b}))"
            reps.append((start, end, text))
        if not reps:
            break
        new_src = _apply_replacements(src, reps)
        if new_src == src:
            break
        total += len(reps)
        src = new_src
    if not total:
        return src, 0, ""
    return src, total, ("div_f by a non-zero constant inlined "
                        "(power-of-two divisors become exact scaling)")


def _t_const_propagation(src: str) -> Tuple[str, int, str]:
    total = 0
    analysis = _analysis(src)
    for fn in analysis.fns:
        body = src[fn.body_start:fn.body_end]
        new = body
        # ((expr)) -> (expr)
        for _ in range(16):
            reps = []
            i = 0
            while i < len(new) - 1:
                skipped = _skip_atom(new, i)
                if skipped is not None:
                    i = skipped
                    continue
                if new[i] == "(" and new[i + 1] == "(":
                    outer = _match_delim(new, i)
                    inner = _match_delim(new, i + 1)
                    if outer > 0 and inner == outer - 1:
                        reps.append((i, i + 1, ""))
                        reps.append((outer, outer + 1, ""))
                        i = outer + 1
                        continue
                i += 1
            if not reps:
                break
            total += len(reps) // 2
            new = _apply_replacements(new, reps)
        # Redundant casts and len() spelling.
        for pat, repl in (
                (r"\(([^()]+ as f64)\) as f64", r"(\1)"),
                (r"\(([^()]+ as i64)\) as i64", r"(\1)"),
                (r"\((\d+\.\d+f64)\) as f64", r"(\1)"),
                (r"\(\(&([A-Za-z_]\w*)\[\.\.\]\)\.len\(\) as i64\)",
                 r"(\1.len() as i64)"),
                (r"\(&([A-Za-z_]\w*)\[\.\.\]\)\.len\(\)", r"\1.len()"),
                # Strip literal parens, but never when they are a call's
                # argument parens: checked_add(1i64) must not become
                # checked_add1i64.
                (r"(?<![A-Za-z0-9_])\((\d+(?:\.\d+)?(?:i64|f64))\)", r"\1"),
        ):
            new, n = re.subn(pat, repl, new)
            total += n
        # (EXPR as f64) as f64 -> (EXPR as f64), balanced version.
        for _ in range(8):
            reps = []
            for m in re.finditer(r"\) as (f64|i64)\b", new):
                close = m.start()
                # matching opener
                depth, j = 0, close
                while j >= 0:
                    if new[j] == ")":
                        depth += 1
                    elif new[j] == "(":
                        depth -= 1
                        if depth == 0:
                            break
                    j -= 1
                if j < 0:
                    continue
                inner = new[j + 1:close].strip()
                if _strip_parens(inner).endswith("as " + m.group(1)) or \
                        _float_literal(inner) is not None:
                    reps.append((close, m.end(), ""))
            if not reps:
                break
            total += len(reps)
            new = _apply_replacements(new, reps)
        # if (cond) { -> if cond {
        def _if_strip(m: re.Match) -> str:
            cond = m.group(2)
            if _match_delim("(" + cond + ")", 0) != len(cond) + 1:
                return m.group(0)
            return f"{m.group(1)} {_strip_parens(cond)} {{"
        new, n = re.subn(r"(?m)^([ ]*(?:if|while)) \((.*)\) \{$",
                         _if_strip, new)
        total += n
        # Dead initialiser: let mut v: T = LIT; ... v = (LIT); with no
        # read of v in between.
        for dm in list(re.finditer(
                r"(?m)^[ ]*let mut ([A-Za-z_]\w*): [^=;]+ = ([^;]+);\n", new)):
            var, lit = dm.group(1), dm.group(2).strip()
            am = None
            for cand in re.finditer(
                    rf"(?m)^[ ]*{re.escape(var)} = ([^;]+);\n", new[dm.end():]):
                rhs = cand.group(1).strip()
                if _norm(rhs) == _norm(lit) or (
                        _int_literal(rhs) is not None
                        and _int_literal(rhs) == _int_literal(lit)) or (
                        _float_literal(rhs) is not None
                        and _float_literal(rhs) == _float_literal(lit)):
                    am = cand
                    break
            if not am:
                continue
            between = new[dm.end():dm.end() + am.start()]
            # Other declarations don't read var; any other mention does.
            between_no_decls = re.sub(r"(?m)^[ ]*let mut [^;]+;\n", "", between)
            if re.search(rf"\b{re.escape(var)}\b", between_no_decls):
                continue
            # Loop back-edge: if the redundant assignment sits inside a
            # loop the declaration does not, a later statement in the
            # loop may modify var before the next iteration reaches the
            # assignment again -- then it is a real reset, not dead.
            # (let x=0; while .. { x=0; x=x+1; } must keep x=0.)
            spans = _loop_spans(new)
            assign_pos = dm.end() + am.start()
            if _in_loop(spans, assign_pos) and not any(
                    s < dm.start() < assign_pos < e for s, e in spans):
                continue
            start = dm.end() + am.start()
            new = new[:start] + new[dm.end() + am.end():]
            total += 1
        # Unreachable trailing Err(1) after a plain return.
        new, n = re.subn(r"(?m)^([ ]*return (?:Ok|Err)\(.*;\n)[ ]*Err\(1\)\n?$",
                         r"\1", new)
        total += n
        if new != body:
            src = src[:fn.body_start] + new + src[fn.body_end:]
            analysis = _analysis(src)
    if not total:
        return src, 0, ""
    return src, total, ("syntactic identities: paren/cast simplification, "
                        "dead initialisers, unreachable Err(1)")


def _t_depth_param(src: str) -> Tuple[str, int, str]:
    analysis = _analysis(src)
    names = [fn.name for fn in analysis.fns]
    if not names or len(names) >= 1500:
        return src, 0, ""
    graph: Dict[str, List[str]] = {}
    for fn in analysis.fns:
        body = src[fn.body_start:fn.body_end]
        graph[fn.name] = [n for n in names
                          if re.search(rf"\b{re.escape(n)}\s*\(", body)]
    # Cycle check (DFS colours).
    colour: Dict[str, int] = {}

    def visit(node: str) -> bool:
        colour[node] = 1
        for nxt in graph.get(node, []):
            if colour.get(nxt) == 1:
                return False
            if colour.get(nxt, 0) == 0 and not visit(nxt):
                return False
        colour[node] = 2
        return True

    if not all(colour.get(n, 0) != 0 or visit(n) for n in names):
        return src, 0, ""  # recursive: depth guard is load-bearing
    total = 0
    # Remove call-site depth arguments first (user fns + cp_entry).
    for name in names:
        for _ in range(64):
            sites = _call_sites(src, name)
            changed = False
            for start, end, args, has_q in sites:
                if not args:
                    continue
                last = _norm(args[-1])
                if last in ("__d+1", "0"):
                    # Rebuild the call without the last argument.
                    open_i = src.index("(", start)
                    new_args = ", ".join(args[:-1])
                    text = f"{name}({new_args})" + ("?" if has_q else "")
                    src = src[:start] + text + src[end:]
                    total += 1
                    changed = True
                    break
            if not changed:
                break
    # Remove the parameter and the guard line.
    src, n = re.subn(r", __d: u32\)", ")", src)
    total += n
    src, n = re.subn(r"(?m)^[ ]*if __d > 1500 \{ return Err\(5\); \}\n", "", src)
    total += n
    if "__d" in src:
        return src, 0, ""  # something still references it; bail out whole
    if not total:
        return src, 0, ""
    return src, total, ("acyclic call graph: recursion-depth parameter "
                        "and guard removed (depth bounded by fn count)")


def _t_inline_helpers(src: str) -> Tuple[str, int, str]:
    items = _split_items(src)
    entry = next((it for it in items if it.name == "cp_entry"), None)
    root_names = set(_idents(entry.text)) if entry else set()
    reps = []
    for it in items:
        if it.kind != "fn" or "#[inline" in it.text or "#[no_mangle]" in it.text:
            continue
        if it.name in root_names:
            continue  # called once from cp_entry
        body_lines = it.text.count("\n")
        recursive = len(re.findall(rf"\b{re.escape(it.name)}\s*\(", it.text)) > 1
        if recursive:
            continue
        if it.name.startswith("cp_") and body_lines <= 14:
            reps.append((it.start, it.start, "#[inline(always)]\n"))
        elif not it.name.startswith("cp_") and body_lines <= 3:
            reps.append((it.start, it.start, "#[inline(always)]\n"))
    if not reps:
        return src, 0, ""
    # Insert after leading whitespace of the item.
    fixed = []
    for start, _end, text in reps:
        i = start
        while i < len(src) and src[i] in " \t\r\n":
            i += 1
        fixed.append((i, i, text))
    return _apply_replacements(src, fixed), len(fixed), (
        "small non-recursive helpers marked #[inline(always)]")


def _t_type_narrowing(src: str) -> Tuple[str, int, str]:
    total = 0
    # usize index loop variable.
    for _ in range(32):
        analysis = _analysis(src)
        done = False
        for m in re.finditer(r"(?m)^(?P<indent>[ ]*)for (?P<var>[A-Za-z_]\w*) "
                             r"in 0\.\.\(?(?:&)?(?P<vec>[A-Za-z_]\w*)(?:\[\.\.\]\))?\.len\(\) as i64\)? \{\n",
                             src):
            if not _in_user_fn(analysis, m.start()):
                continue
            fn = analysis.fn_at(m.start())
            brace = src.index("{", m.start())
            close = _match_delim(src, brace)
            if close < 0:
                continue
            body = src[m.end():close]
            var, vec = m.group("var"), m.group("vec")
            masked = re.sub(rf"\b{re.escape(var)} as usize\b", " ", body)
            masked = re.sub(rf"ix\({re.escape(var)}, {re.escape(vec)}\.len\(\)\)\?",
                            " ", masked)
            if re.search(rf"\b{re.escape(var)}\b", masked):
                continue  # var used as i64 somewhere: keep i64
            if re.search(rf"\b{re.escape(var)}\b", src[close + 1:fn.body_end]):
                continue
            new_body = re.sub(rf"\b{re.escape(var)} as usize\b", var, body)
            new_body = re.sub(
                rf"ix\({re.escape(var)}, {re.escape(vec)}\.len\(\)\)\?",
                var, new_body)
            indent = m.group("indent")
            replacement = (f"{indent}for {var} in 0..{vec}.len() {{\n"
                           + _reindent(new_body, indent + "    ").rstrip() + f"\n{indent}}}")
            src = src[:m.start()] + replacement + src[close + 1:]
            total += 1
            done = True
            break
        if not done:
            break
    # Vec<i64> of 0/1 -> Vec<bool>.
    src, n = _bool_narrowing(src)
    total += n
    if not total:
        return src, 0, ""
    return src, total, ("index variable narrowed to usize / 0-1 vec "
                        "narrowed to Vec<bool> where proven")


def _bool_narrowing(src: str) -> Tuple[str, int]:
    analysis = _analysis(src)
    total = 0
    for fn in analysis.fns:
        body = src[fn.body_start:fn.body_end]
        for var, decl in list(fn.decl_types.items()):
            if decl != "Vec<i64>":
                continue
            v = re.escape(var)
            # Allocation must be mk_vec(0/1 literal, n).
            alloc = re.search(rf"\b{v} = mk_vec\(\(?([01])(?:i64)?\)?,", body)
            if not alloc:
                continue
            # Every element write is a 0/1 literal; no other mutation;
            # var never escapes (return/pass/assign elsewhere).
            writes = re.findall(rf"(?m)^[ ]*(?:\*?unsafe \{{ \*?{v}\.get_unchecked_mut"
                                rf"\([^)]*\) \}}|{v}\[[^\]]*\]) = ([^;]+);", body)
            if any(_int_literal(w) not in (0, 1) for w in writes):
                continue
            if _vec_mutated(body, var):
                continue
            if re.search(rf"return Ok\([^)]*\b{v}\b|&mut {v}\b|"
                         rf"\b\w+ = {v}\b(?!\[)", body):
                continue
            # Every read is a truthiness/comparison-to-zero test.
            reads = re.findall(rf"unsafe \{{ \*{v}\.get_unchecked\([^)]*\) \}}"
                               rf"(?:\s*(!=|==)\s*0(?:i64)?)?", body)
            plain_reads = len(re.findall(rf"\b{v}\[", body))
            if plain_reads:
                continue
            if any(op == "" for op in reads):
                continue
            new = body
            new = re.sub(rf"(let mut {v}: )Vec<i64>", r"\1Vec<bool>", new)
            new = re.sub(rf"(\b{v} = mk_vec\()\(?([01])(?:i64)?\)?,",
                         lambda mm: mm.group(1) + ("true" if mm.group(2) == "1"
                                                   else "false") + ",", new)
            new = re.sub(rf"(\*unsafe \{{ {v}\.get_unchecked_mut\([^)]*\) \}} = )"
                         rf"\(?([01])(?:i64)?\)?;",
                         lambda mm: mm.group(1) + ("true" if mm.group(2) == "1"
                                                   else "false") + ";", new)
            new = re.sub(rf"(unsafe \{{ \*{v}\.get_unchecked\([^)]*\) \}})"
                         rf"\s*!=\s*0(?:i64)?", r"\1", new)
            new = re.sub(rf"(unsafe \{{ \*{v}\.get_unchecked\([^)]*\) \}})"
                         rf"\s*==\s*0(?:i64)?", r"!\1", new)
            if new != body and not re.search(rf"\b{v}\b[^;]*\b(?:0i64|1i64)\b", new):
                src = src[:fn.body_start] + new + src[fn.body_end:]
                analysis = _analysis(src)
                total += 1
    return src, total


def _t_char_scalarize(src: str) -> Tuple[str, int, str]:
    """Single-char string variable Vec<u32> -> i64 codepoint.

    ``c = s[i]`` allocates a one-element Vec every iteration and every
    ``c == "a"`` / ``ord(c)`` allocates again.  When every assignment
    to the variable is a one-element vec literal/index and every use
    is a comparison against a one-char literal or the ord() pattern,
    the variable is exactly a codepoint: comparisons of one-char
    strings are codepoint comparisons.  Any unaccounted use in the
    function body aborts the rewrite for that variable.
    """
    total = 0
    for _ in range(16):
        analysis = _analysis(src)
        applied = False
        for fn in analysis.fns:
            body = src[fn.body_start:fn.body_end]
            for decl in re.finditer(
                    r"let mut (\w+): Vec<u32> = Vec::new\(\);", body):
                var = decl.group(1)
                work = body
                work, _n = re.subn(
                    r"\{ let (\w+) = \(" + var + r"\)\.to_vec\(\); if \1"
                    r"\.len\(\) != 1 \{ return Err\(2\); \} \1\[0\]"
                    r" as i64 \}", var, work)
                work, _n = re.subn(
                    r"\{ let (\w+) = vec!\[(\d+)u32\]; \(&" + var +
                    r"\[\.\.\] (==|!=|>=|<=|>|<) &\1\[\.\.\]\) \}",
                    lambda m: f"({var} {m.group(3)} {m.group(2)}i64)",
                    work)
                work, n_asn = re.subn(
                    r"\b" + var + r" = vec!\[(\{.*?\})\];",
                    lambda m: f"{var} = ({m.group(1)} as i64);", work,
                    flags=re.S)
                work, n_lit = re.subn(
                    r"\b" + var + r" = vec!\[(\d+)u32\];",
                    lambda m: f"{var} = {m.group(1)}i64;", work)
                if not (n_asn or n_lit):
                    continue
                # No other assignment form may remain.
                if re.search(r"\b" + var + r" = (?!\(|\d+i64;)", work):
                    continue
                work = work.replace(
                    f"let mut {var}: Vec<u32> = Vec::new();",
                    f"let mut {var}: i64 = 0;", 1)
                # checked_* arithmetic on the codepoint is scalar-safe
                # (ord(c) - 48 becomes c.checked_sub(48)).
                masked = re.sub(r"\b" + var + r"\.checked_\w+", "0i64", work)
                rest = re.findall(
                    r"\b" + var + r"\b(\s*(?:\[|\.|\())?", masked)
                if any(sfx.strip() in ("[", ".", "(") for sfx in rest):
                    continue
                src = src[:fn.body_start] + work + src[fn.body_end:]
                total += 1
                applied = True
                break
            if applied:
                break
        if not applied:
            break
    return src, total, ("one-char string vars scalarised to i64 "
                        "codepoints (per-iteration Vec alloc removed)")


def _t_alloc_elision(src: str) -> Tuple[str, int, str]:
    """(vec![...]).to_vec() -> vec![...]: vec! already owns a Vec."""
    src, n = re.subn(r"\(vec!\[([^\]]*)\]\)\.to_vec\(\)", r"vec![\1]", src)
    return src, n, "redundant .to_vec() clone of vec! literal removed"


_TRANSFORMS: Dict[str, Callable[[str], Tuple[str, int, str]]] = {
    "dead_prelude": _t_dead_prelude,
    "loop_idiom": _t_loop_idiom,
    "iterator_zip": _t_iterator_zip,
    "bounds_elision": _t_bounds_elision,
    "floor_div_mod_native": _t_floor_div_mod,
    "overflow_elision": _t_overflow_elision,
    "float_div_native": _t_float_div,
    "const_propagation": _t_const_propagation,
    "depth_param_elision": _t_depth_param,
    "inline_helpers": _t_inline_helpers,
    "type_narrowing": _t_type_narrowing,
    "char_scalarize": _t_char_scalarize,
    "alloc_elision": _t_alloc_elision,
}

# Sensible default exploration order (beam search still tries subsets and
# other orders; this only breaks ties).
_DEFAULT_ORDER = [
    # dead_prelude first: it is orthogonal to the other transforms and
    # its large score win would otherwise prune every path that has not
    # applied it yet.  Helpers orphaned by later transforms are removed
    # by the polish phase.
    "dead_prelude", "loop_idiom", "iterator_zip", "bounds_elision",
    "floor_div_mod_native", "overflow_elision", "float_div_native",
    "type_narrowing", "const_propagation", "depth_param_elision",
    "inline_helpers",
]
# ---------------------------------------------------------------------------
# Beam search over transformation sequences
# ---------------------------------------------------------------------------

@dataclass
class _State:
    source: str
    applied: Tuple[str, ...]
    records: List[TransformRecord]
    score: float
    last_index: int = -1


def optimize_source(src: str,
                    settings: Optional[OptimizerSettings] = None,
                    measure: Optional[Callable[[str], float]] = None
                    ) -> OptimizeResult:
    """Evolve generated Rust towards the least complicated / most
    optimized form reachable by proof-guarded transformations.

    Beam search over transformation subsets/orders.  The objective is
    the static cost model in :class:`OptimizerSettings` (lines, helper
    definitions, checked ops, helper calls, bytes, inline credit) plus,
    when ``measure`` is supplied, ``w_runtime * measure(source)`` --
    the measured-runtime term used by offline benchmarking, where
    compiling and timing every candidate is affordable.  The JIT path
    uses the static model only (compiling every candidate on first call
    would cost far more than it saves) and verifies the winner
    differentially instead.
    """
    settings = settings or OptimizerSettings()
    before = source_stats(src)
    if settings.level <= 0 and settings.enabled is None:
        return OptimizeResult(src, [], before, before, settings)
    level_set = LEVEL_TRANSFORMS.get(max(0, min(5, settings.level)),
                                     LEVEL_TRANSFORMS[4])
    enabled = [name for name in _DEFAULT_ORDER
               if (name in level_set if settings.enabled is None
                   else name in settings.enabled)]

    def score_of(source: str) -> float:
        score = source_stats(source).score(settings)
        if measure is not None:
            score += settings.w_runtime * measure(source)
        return score

    initial = _State(src, (), [], score_of(src))
    best = initial
    beam = [initial]
    seen = {hashlib.sha256(src.encode()).hexdigest()}
    for _depth in range(len(enabled)):
        candidates: List[_State] = []
        for state in beam:
            for idx, name in enumerate(enabled):
                # Subsets in the canonical order: interactions that need
                # a second pass (dead helpers orphaned by later
                # transforms, parens introduced by inlining) are handled
                # by the polish phase below, so the search itself stays
                # a beam over subsets rather than permutations.
                if idx <= state.last_index:
                    continue
                try:
                    if name in _SETTINGS_TRANSFORMS:
                        new_src, count, justification = \
                            _TRANSFORMS[name](state.source, settings)
                    else:
                        new_src, count, justification = \
                            _TRANSFORMS[name](state.source)
                except Exception:
                    continue  # a transform that cannot prove itself is skipped
                if not count or new_src == state.source:
                    continue
                digest = hashlib.sha256(new_src.encode()).hexdigest()
                if digest in seen:
                    continue
                seen.add(digest)
                candidates.append(_State(
                    new_src, state.applied + (name,),
                    state.records + [TransformRecord(name, count, justification)],
                    score_of(new_src), idx))
        if not candidates:
            break
        candidates.sort(key=lambda s: (s.score, s.applied))
        if candidates[0].score < best.score:
            best = candidates[0]
        # Beam with diversity: top states overall, plus the best state
        # at each pipeline position.  Without this, a transform with a
        # large immediate win (overflow elision) prunes paths that took
        # a smaller early win (loop idiom) but enable more later.
        beam = candidates[:max(1, settings.beam_width)]
        seen_idx = {s.last_index for s in beam}
        for cand in candidates:
            if cand.last_index not in seen_idx:
                beam.append(cand)
                seen_idx.add(cand.last_index)
    # Polish phase: re-apply cleanup transforms that later transforms
    # may have re-enabled (orphaned helpers, introduced parens, dead
    # stores), until fixpoint.
    polish = [n for n in ("const_propagation", "dce", "dead_prelude")
              if n in enabled]
    for _ in range(4):
        changed = False
        for name in polish:
            try:
                new_src, count, justification = _TRANSFORMS[name](best.source)
            except Exception:
                continue
            if count and new_src != best.source:
                best = _State(new_src, best.applied + (name,),
                              best.records + [TransformRecord(
                                  name, count, justification)],
                              score_of(new_src), best.last_index)
                changed = True
        if not changed:
            break
    if best is initial or not best.records:
        return OptimizeResult(src, [], before, before, settings)
    # Readable renaming runs last (analysis keys on the cp_ prefix).
    if settings.enabled is None and "readable_names" in level_set or \
            settings.enabled is not None and "readable_names" in settings.enabled:
        try:
            new_src, count, justification = _t_readable_names(best.source)
        except Exception:
            count = 0
        if count and new_src != best.source:
            best = _State(new_src, best.applied + ("readable_names",),
                          best.records + [TransformRecord(
                              "readable_names", count, justification)],
                          score_of(new_src), best.last_index)
    header = (f"// Optimized by copperhead forward optimizer "
              f"v{OPTIMIZER_VERSION} ({settings.fingerprint()}): "
              + ", ".join(f"{r.name}x{r.count}" for r in best.records) + "\n")
    out = header + best.source
    return OptimizeResult(out, best.records, before, source_stats(out), settings)


# ---------------------------------------------------------------------------
# Differential verification helper (used by tests / offline proof)
# ---------------------------------------------------------------------------

def differential_check(reference: Callable, candidate: Callable,
                       cases: Sequence[Tuple]) -> List[Tuple[Tuple, object, object]]:
    """Run both callables on each argument tuple; return mismatches as
    (args, reference_outcome, candidate_outcome) where an outcome is
    ('ok', value) or ('err', exception_type_name).  Floats compare
    exactly (bit-for-bit via repr, so -0.0 != 0.0 and NaN == NaN)."""
    def outcome(fn, args):
        # Deep-copy mutable args so each side sees the same input.
        import copy
        try:
            return ("ok", fn(*copy.deepcopy(args)))
        except Exception as e:  # noqa: BLE001 - comparing exception types
            return ("err", type(e).__name__)

    def same(a, b) -> bool:
        if a[0] != b[0]:
            return False
        if a[0] == "err":
            return a[1] == b[1]
        return _values_equal(a[1], b[1])

    mismatches = []
    for args in cases:
        ref, cand = outcome(reference, args), outcome(candidate, args)
        if not same(ref, cand):
            mismatches.append((args, ref, cand))
    return mismatches


# Magic-constant probing: branches guarded by a value the sample does
# not hit (``if x == 12345:``) were unreachable by sample-derived
# probes.  Extract comparison boundaries from the AST and aim probes
# at them.  This includes literals, folded globals/closure values and
# simple local definitions, safe constant calls, linear expressions in
# one or more parameters (``x + y == LIMIT``), and element paths deep
# in containers (``xs[0][1] == c``, ``d["k"]["n"] == c``).  Bounded:
# at most _MAGIC_PROBE_CAP magic probes.  Int boundaries are accepted
# across the whole i64 range (a 10**9 probe is just a value; the
# caller's verification timeout guards against loop-trip explosion).
_MAGIC_PROBE_CAP = 16
_MAGIC_INT_LIMIT = MAX_I64
_SAFE_BUILTINS = {
    "abs": abs, "min": min, "max": max, "len": len, "int": int,
    "float": float, "str": str, "bool": bool, "round": round,
    "sum": sum,
}
_MISSING = object()


def _const_value(node):
    """Literal scalar value of an AST node, or None if not a plain
    literal.  bool is returned as bool (checked before int)."""
    if type(node) is ast.Constant:
        if _type_is(node.value, bool, int, float, str):
            return node.value
        return None
    if type(node) is ast.UnaryOp and _type_is(node.op, ast.USub, ast.UAdd):
        v = _const_value(node.operand)
        if _type_is(v, int, float):
            return -v if type(node.op) is ast.USub else v
    return None


def _is_scalar(v) -> bool:
    return _type_is(v, bool, int, float, str)


def _bounded_const(v, _depth=0):
    """Accept folded values only when small enough to probe with.
    Exact types only -- subclasses decline, so no user operator or
    descriptor can run during folding."""
    if _depth > 32:
        return _MISSING
    if type(v) is int:
        return v if MIN_I64 <= v <= MAX_I64 else _MISSING
    if type(v) is float:
        return v if _is_finite(v) else _MISSING
    if type(v) is str:
        return v if len(v) <= 4096 else _MISSING
    if type(v) is bool:
        return v
    if _type_is(v, list, tuple, set, frozenset):
        if len(v) > 256:
            return _MISSING
        vals = [_bounded_const(x, _depth + 1) for x in v]
        if any(x is _MISSING for x in vals):
            return _MISSING
        return type(v)(vals)
    if type(v) is dict:
        if len(v) > 256:
            return _MISSING
        out = {}
        for k, val in v.items():
            bk = _bounded_const(k, _depth + 1)
            bv = _bounded_const(val, _depth + 1)
            if bk is _MISSING or bv is _MISSING:
                return _MISSING
            out[bk] = bv
        return out
    return _MISSING


# --- Bounded interpretation of constant calls -------------------------
# Magic-boundary extraction must never *execute* a user helper to learn
# its return value: compilation and execution are different things, and
# a helper that looks pure by name (a shadowed ``abs``, an impure
# default-argument callable, a custom ``int`` subclass with overloaded
# operators, a callable whose ``__eq__`` has side effects) can mutate
# application state during what should be a read-only probe.  Instead,
# helper bytecode is *interpreted* by the restricted straight-line
# interpreter below: builtin callables are resolved by object identity,
# only exact bounded scalar/container values flow through it, globals
# and closure cells are read without invoking their contents, only a
# small set of arithmetic/stack operations is understood, control flow
# and unsupported operations decline (``_MISSING`` -- the boundary is
# skipped and ordinary verification still runs), and a fixed
# instruction budget bounds the work.  The helper itself is never
# called.  A missing optimization hint is preferable to an unexpected
# change in application state.
_INTERP_BUDGET = 512
_INTERP_MAX_DEPTH = 8
_NULL = object()


class _CallableRef:
    """A callable the interpreter may *interpret* (never invoke):
    a genuine allowlisted builtin (identity-checked) or a plain
    Python function whose bytecode will be interpreted in turn."""
    __slots__ = ("kind", "obj")

    def __init__(self, kind, obj):
        self.kind = kind      # "builtin" | "function" | "math"
        self.obj = obj


def _is_safe_builtin(fn) -> bool:
    # Identity only: ``fn in _SAFE_BUILTINS.values()`` would invoke a
    # user-defined __eq__ during the membership test itself.
    return any(fn is allowed for allowed in _SAFE_BUILTINS.values())


def _external_value(v):
    """Convert a value read from globals/closure/defaults into
    something the interpreter may hold: an identity-checked builtin
    or plain function reference, the real ``math`` module, or an
    exact bounded scalar/container copy.  Subclasses and arbitrary
    objects decline -- their operators/descriptors are never run."""
    import types
    if _is_safe_builtin(v):
        return _CallableRef("builtin", v)
    if type(v) is types.FunctionType:
        return _CallableRef("function", v)
    if v is math:
        return _CallableRef("math", v)
    if v is None:
        return None
    try:
        return _bounded_const(v)
    except RecursionError:
        return _MISSING


def _interp_data(v):
    """Validate an interpreter stack value as exact bounded data."""
    if type(v) is _CallableRef or v is _NULL:
        return _MISSING
    if v is None:
        return None
    try:
        return _bounded_const(v)
    except RecursionError:
        return _MISSING


def _stack_value(v):
    """Central operand validation: EVERY value entering the
    interpreter stack passes through here, whatever its origin
    (constants, globals, closures, defaults, attributes such as
    ``math.pi``, subscripts, call results).  Only _NULL, an
    identity-checked _CallableRef, None, or an exact bounded
    scalar/container copy may be held; subclasses and arbitrary
    objects decline so their operators/descriptors never run."""
    if v is _NULL or type(v) is _CallableRef or v is None:
        return v
    return _interp_data(v)


def _safe_key(v, _depth=0):
    """Structural cache/dedup key built without repr()/hash()/eq on
    user objects.  Exact types only; anything else returns None
    (caller declines or skips dedup rather than touching it)."""
    if _depth > 32:
        return None
    t = type(v)
    if v is None or _type_is_one_of(t, (bool, int, str)):
        return (t.__name__, v)
    if t is float:
        return ("float", v.hex())  # distinguishes -0.0 / nan payloads
    if _type_is_one_of(t, (list, tuple)):
        items = [_safe_key(x, _depth + 1) for x in v]
        if any(k is None for k in items):
            return None
        return (t.__name__, tuple(items))
    if _type_is_one_of(t, (set, frozenset)):
        items = [_safe_key(x, _depth + 1) for x in v]
        if any(k is None for k in items):
            return None
        return (t.__name__, tuple(sorted(items, key=repr)))
    if t is dict:
        items = []
        for k, val in v.items():
            kk, vv = _safe_key(k, _depth + 1), _safe_key(val, _depth + 1)
            if kk is None or vv is None:
                return None
            items.append((kk, vv))
        return ("dict", tuple(sorted(items, key=repr)))
    return None


def _math_const(name):
    """math.pi/e/tau with exact-type validation: the module is
    genuine (identity) but its attributes are mutable, so a
    replaced math.pi must never reach the stack unvalidated."""
    if not _str_one_of(name, ("pi", "e", "tau")):
        return _MISSING
    value = _exact_str_get(vars(math), name)
    if not _type_is(value, int, float):
        return _MISSING
    return _bounded_const(value)


def _interp_binop(op, a, b):
    """Arithmetic over exact types only, with size guards.  Operands
    are exact builtin scalars/containers (never subclasses), so the
    operators below cannot dispatch to user code."""
    if type(a) is _CallableRef or type(b) is _CallableRef \
            or a is _NULL or b is _NULL:
        return _MISSING
    # Repeat / power / shift explosion guards.
    if op == "**" and type(b) is int and abs(b) > 64:
        return _MISSING
    if op in ("<<", ">>") and type(b) is int and abs(b) > 4096:
        return _MISSING
    if op == "*" and ((_type_is(a, str, list, tuple) and type(b) is int
                       and abs(b) > 256)
                      or (_type_is(b, str, list, tuple)
                          and type(a) is int and abs(a) > 256)):
        return _MISSING
    try:
        if op == "+":
            result = a + b
        elif op == "-":
            result = a - b
        elif op == "*":
            result = a * b
        elif op == "/":
            result = a / b
        elif op == "//":
            result = a // b
        elif op == "%":
            if type(a) is str:
                return _MISSING  # %-formatting: not interpreted
            result = a % b
        elif op == "**":
            result = a ** b
        elif op == "<<":
            result = a << b
        elif op == ">>":
            result = a >> b
        elif op == "|":
            result = a | b
        elif op == "&":
            result = a & b
        elif op == "^":
            result = a ^ b
        elif op == "@":
            return _MISSING
        else:
            return _MISSING
    except Exception:
        return _MISSING
    # Intermediate size caps (final results are bounded tighter).
    if type(result) is int and result.bit_length() > 8192:
        return _MISSING
    if _type_is(result, str, list, tuple, set, frozenset, dict) \
            and len(result) > 8192:
        return _MISSING
    if type(result) is float and not _is_finite(result):
        return _MISSING
    # Exact-type check on the way out (e.g. int subclasses cannot
    # arise from exact operands, but stay explicit).
    if result is not None and not _type_is(result, bool, int, float, str, list, tuple, set, frozenset, dict):
        return _MISSING
    return result


def _apply_safe_builtin(fn, args, kwargs):
    """Apply a genuine allowlisted builtin to exact bounded data.
    ``fn`` is identity-checked by the caller; arguments are exact
    types, so no user code can run.  Implemented by dispatching to
    the builtin itself only where that is plainly inert."""
    for v in list(args) + list(kwargs.values()):
        if _interp_data(v) is _MISSING and v is not None:
            return _MISSING
    try:
        if fn is abs:
            if len(args) != 1 or kwargs or not _type_is(args[0], bool, int, float):
                return _MISSING
            return abs(args[0])
        if fn is len:
            if len(args) != 1 or kwargs or not _type_is(args[0], str, list, tuple, set, frozenset, dict):
                return _MISSING
            return len(args[0])
        if fn is bool:
            if len(args) > 1 or kwargs:
                return _MISSING
            return bool(args[0]) if args else False
        if fn is int:
            if kwargs or not 1 <= len(args) <= 2:
                return _MISSING
            if len(args) == 2:
                if type(args[0]) is not str or type(args[1]) is not int \
                        or len(args[0]) > 128:
                    return _MISSING
                return int(args[0], args[1])
            if not _type_is(args[0], bool, int, float, str) \
                    or (type(args[0]) is str and len(args[0]) > 128):
                return _MISSING
            return int(args[0])
        if fn is float:
            if kwargs or len(args) != 1 or not _type_is(args[0], bool, int, float, str) \
                    or (type(args[0]) is str and len(args[0]) > 128):
                return _MISSING
            return float(args[0])
        if fn is str:
            if kwargs or len(args) != 1 or not _type_is(args[0], bool, int, float, str):
                return _MISSING
            return str(args[0])
        if fn is round:
            if kwargs or not 1 <= len(args) <= 2 \
                    or not _type_is(args[0], bool, int, float):
                return _MISSING
            if len(args) == 2:
                if type(args[1]) is not int or abs(args[1]) > 100:
                    return _MISSING
                return round(args[0], args[1])
            return round(args[0])
        if fn is sum:
            if kwargs or not 1 <= len(args) <= 2 \
                    or not _type_is(args[0], list, tuple, set, frozenset):
                return _MISSING
            total = args[1] if len(args) == 2 else 0
            if not _type_is(total, bool, int, float):
                return _MISSING
            items = list(args[0])
            if any(not _type_is(item, bool, int, float)
                   for item in items):
                return _MISSING
            # Genuine builtin sum on validated exact data: preserves
            # CPython's compensated float summation (3.12+), which a
            # manual loop does not reproduce.
            result = sum(items, total)
            if type(result) is int and result.bit_length() > 8192:
                return _MISSING
            return result
        if fn is min or fn is max:
            if kwargs:
                return _MISSING
            if len(args) == 1 and _type_is(args[0], list, tuple, set, frozenset, str):
                items = list(args[0])
            else:
                items = list(args)
            if not items or any(not _type_is(v, bool, int, float, str)
                                for v in items):
                return _MISSING
            return min(items) if fn is min else max(items)
    except Exception:
        return _MISSING
    return _MISSING


def _exact_str_get(d, name):
    """dict lookup by exact-str key without hashing/comparing any
    non-str key the dict may contain (a crafted globals/kwdefaults
    dict could carry a key whose __hash__/__eq__ has side effects;
    iterating an exact dict hashes nothing)."""
    if type(d) is not dict or type(name) is not str:
        return _MISSING
    for k, v in d.items():
        if type(k) is str and k == name:
            return v
    return _MISSING


def _bind_interp_args(fn, args, kwargs):
    """Bind call arguments to parameter names without invoking
    anything.  Defaults are read (never called) and must convert to
    exact data or an interpretable reference.  Returns a locals
    dict or _MISSING."""
    code = fn.__code__
    flags = code.co_flags
    if flags & 0x20 or flags & 0x80 or flags & 0x100:  # gen/coro/async
        return _MISSING
    # co_argcount already includes positional-only parameters;
    # adding co_posonlyargcount would count them twice and shift
    # the keyword-only names.
    pos_count = code.co_argcount
    posonly_count = getattr(code, "co_posonlyargcount", 0)
    pos_names = list(code.co_varnames[:pos_count])
    posonly_names = pos_names[:posonly_count]
    kwonly_names = list(code.co_varnames[pos_count:
                                         pos_count + code.co_kwonlyargcount])
    defaults = fn.__defaults__
    if defaults is None:
        defaults = ()
    elif type(defaults) is not tuple:
        return _MISSING
    kwdefaults = fn.__kwdefaults__
    if kwdefaults is None:
        kwdefaults = {}
    elif type(kwdefaults) is not dict:
        return _MISSING
    bound = {}
    extra_pos = []
    for i, value in enumerate(args):
        if i < len(pos_names):
            bound[pos_names[i]] = value
        else:
            extra_pos.append(value)
    if extra_pos and not flags & 0x04:  # no *args parameter
        return _MISSING
    extra_kw = {}
    for name, value in kwargs.items():
        if type(name) is not str:
            return _MISSING
        if name in posonly_names:
            # Positional-only parameters cannot be passed by keyword:
            # CPython raises TypeError, unless **kwargs captures the
            # name (it then lands in that dict, unbound).
            if flags & 0x08:
                extra_kw[name] = value
            else:
                return _MISSING
        elif name in pos_names or name in kwonly_names:
            if name in bound:
                return _MISSING
            bound[name] = value
        elif flags & 0x08:  # **kwargs parameter
            extra_kw[name] = value
        else:
            return _MISSING
    # Positional defaults align with the tail of pos_names.
    default_map = {}
    if defaults:
        for name, value in zip(pos_names[len(pos_names) - len(defaults):],
                               defaults):
            default_map[name] = value
    for name in pos_names:
        if name not in bound:
            if name not in default_map:
                return _MISSING
            converted = _external_value(default_map[name])
            if converted is _MISSING:
                return _MISSING
            bound[name] = converted
    for name in kwonly_names:
        if name not in bound:
            default = _exact_str_get(kwdefaults, name)
            if default is _MISSING:
                return _MISSING
            converted = _external_value(default)
            if converted is _MISSING:
                return _MISSING
            bound[name] = converted
    # *args / **kwargs locals, as exact data.
    idx = pos_count + code.co_kwonlyargcount
    if flags & 0x04:
        bound[code.co_varnames[idx]] = tuple(extra_pos)
        idx += 1
    if flags & 0x08:
        bound[code.co_varnames[idx]] = dict(extra_kw)
    # Arguments themselves must be exact data (references may only
    # arrive via defaults/globals/closure, where they are checked).
    for name, value in list(bound.items()):
        if type(value) is _CallableRef:
            continue
        if value is not None and _interp_data(value) is _MISSING:
            return _MISSING
    return bound


def _resolve_global(fn, name):
    """Resolve a global name for the interpreter without invoking
    anything.  A name that merely *matches* an allowlisted builtin
    is not trusted: the resolved object must be that builtin."""
    globs = fn.__globals__
    if type(globs) is not dict:
        return _MISSING
    value = _exact_str_get(globs, name)
    if value is not _MISSING:
        return _external_value(value)
    if name in _SAFE_BUILTINS:
        # fn.__builtins__ is the namespace CPython actually resolves
        # against for this function (dict or module form); reading
        # globs["__builtins__"] can pick the wrong one when the
        # globals dict was replaced/mutated after creation.
        try:
            builtins_ns = fn.__builtins__
        except Exception:
            builtins_ns = _exact_str_get(globs, "__builtins__")
        if builtins_ns is _MISSING:
            return _CallableRef("builtin", _SAFE_BUILTINS[name])
        if type(builtins_ns) is dict:
            value = _exact_str_get(builtins_ns, name)
        elif type(builtins_ns) is _types.ModuleType:
            value = _exact_str_get(vars(builtins_ns), name)
        else:
            return _MISSING
        if value is _SAFE_BUILTINS[name]:
            return _CallableRef("builtin", value)
        return _MISSING
    return _MISSING


_BINARY_OPS = {
    "BINARY_ADD": "+", "BINARY_SUBTRACT": "-", "BINARY_MULTIPLY": "*",
    "BINARY_TRUE_DIVIDE": "/", "BINARY_FLOOR_DIVIDE": "//",
    "BINARY_MODULO": "%", "BINARY_POWER": "**",
    "BINARY_LSHIFT": "<<", "BINARY_RSHIFT": ">>",
    "BINARY_OR": "|", "BINARY_AND": "&", "BINARY_XOR": "^",
    "BINARY_MATRIX_MULTIPLY": "@",
    "INPLACE_ADD": "+", "INPLACE_SUBTRACT": "-",
    "INPLACE_MULTIPLY": "*", "INPLACE_TRUE_DIVIDE": "/",
    "INPLACE_FLOOR_DIVIDE": "//", "INPLACE_MODULO": "%",
    "INPLACE_POWER": "**", "INPLACE_LSHIFT": "<<",
    "INPLACE_RSHIFT": ">>", "INPLACE_OR": "|", "INPLACE_AND": "&",
    "INPLACE_XOR": "^", "INPLACE_MATRIX_MULTIPLY": "@",
}


def _interpret_function(fn, args, kwargs, budget, depth,
                        _instructions=None, _py_version=None):
    """Interpret a plain function's bytecode straight-line.

    Returns exact bounded data or _MISSING.  The function is never
    invoked; unsupported bytecode (control flow, attribute/method
    access, stores beyond locals, imports, comprehensions, ...)
    declines the whole boundary."""
    import dis
    import sys
    if depth > _INTERP_MAX_DEPTH:
        return _MISSING
    bound = _bind_interp_args(fn, args, kwargs)
    if bound is _MISSING:
        return _MISSING
    code = fn.__code__
    freevars = code.co_freevars
    closure = fn.__closure__ or ()
    stack = []
    kw_names = None
    version = _py_version or sys.version_info

    def pop():
        return stack.pop() if stack else _MISSING

    def push(value):
        """Every stack entry is centrally validated (see
        _stack_value); returns False when the value declines."""
        validated = _stack_value(value)
        if validated is _MISSING:
            return False
        stack.append(validated)
        return True

    instructions = (_instructions if _instructions is not None
                    else dis.get_instructions(fn))
    for ins in instructions:
        budget[0] -= 1
        if budget[0] < 0:
            return _MISSING
        op = ins.opname
        if op in ("RESUME", "NOP", "CACHE", "PRECALL", "KW_NAMES",
                  "COPY_FREE_VARS", "MAKE_CELL"):
            if op == "KW_NAMES":
                kw_names = tuple(ins.argval)
            continue
        elif op == "PUSH_NULL":
            stack.append(_NULL)
        elif op == "LOAD_CONST":
            value = ins.argval
            if value is None:
                stack.append(None)
            else:
                converted = _interp_data(value)
                if converted is _MISSING:
                    return _MISSING
                stack.append(converted)
        elif op == "RETURN_CONST":
            value = ins.argval
            return None if value is None else _interp_data(value)
        elif op in ("LOAD_FAST", "LOAD_FAST_CHECK",
                    "LOAD_FAST_AND_CLEAR"):
            name = ins.argval
            if name not in bound:
                return _MISSING
            stack.append(bound[name])
            if op == "LOAD_FAST_AND_CLEAR":
                del bound[name]
        elif op in ("LOAD_FAST_LOAD_FAST", "LOAD_FAST_BORROW_LOAD_FAST_BORROW"):
            # 3.13+ superinstruction: argval is the (name, name) pair.
            names = ins.argval
            if type(names) is not tuple or len(names) != 2:
                return _MISSING
            for name in names:
                if name not in bound or not push(bound[name]):
                    return _MISSING
        elif op == "STORE_FAST_LOAD_FAST":
            names = ins.argval
            if type(names) is not tuple or len(names) != 2:
                return _MISSING
            value = pop()
            if value is _MISSING or value is _NULL:
                return _MISSING
            bound[names[0]] = value
            if names[1] not in bound or not push(bound[names[1]]):
                return _MISSING
        elif op == "STORE_FAST_STORE_FAST":
            names = ins.argval
            if type(names) is not tuple or len(names) != 2:
                return _MISSING
            for name in names:
                value = pop()
                if value is _MISSING or value is _NULL:
                    return _MISSING
                bound[name] = value
        elif op == "STORE_FAST":
            value = pop()
            if value is _MISSING or value is _NULL:
                return _MISSING
            bound[ins.argval] = value
        elif op == "DELETE_FAST":
            bound.pop(ins.argval, None)
        elif op == "LOAD_GLOBAL":
            # 3.11/3.12: NULL pushed before the callable.
            # 3.13+: callable first, NULL (self-or-null) after it.
            push_null = ins.arg is not None and ins.arg & 1
            if push_null and (3, 11) <= version < (3, 13):
                stack.append(_NULL)
            value = _resolve_global(fn, ins.argval)
            if value is _MISSING or not push(value):
                return _MISSING
            if push_null and version >= (3, 13):
                stack.append(_NULL)
        elif op == "LOAD_DEREF":
            name = ins.argval
            if name in bound:
                stack.append(bound[name])
            elif name in freevars:
                idx = freevars.index(name)
                if idx >= len(closure):
                    return _MISSING
                try:
                    cell_value = closure[idx].cell_contents
                except ValueError:
                    return _MISSING
                value = _external_value(cell_value)
                if value is _MISSING:
                    return _MISSING
                stack.append(value)
            else:
                return _MISSING
        elif op == "LOAD_ATTR":
            # Only real math-module scalar constants.
            base = pop()
            if not (type(base) is _CallableRef
                    and base.kind == "math"
                    and _str_one_of(ins.argval, ("pi", "e", "tau"))):
                return _MISSING
            value = _math_const(ins.argval)
            if value is _MISSING or not push(value):
                return _MISSING
        elif op == "POP_TOP":
            if pop() is _MISSING:
                return _MISSING
        elif op == "DUP_TOP":
            if not stack:
                return _MISSING
            stack.append(stack[-1])
        elif op == "DUP_TOP_TWO":
            if len(stack) < 2:
                return _MISSING
            stack.extend(stack[-2:])
        elif op == "ROT_TWO":
            if len(stack) < 2:
                return _MISSING
            stack[-1], stack[-2] = stack[-2], stack[-1]
        elif op == "ROT_THREE":
            if len(stack) < 3:
                return _MISSING
            stack[-1], stack[-2], stack[-3] = \
                stack[-2], stack[-3], stack[-1]
        elif op == "ROT_FOUR":
            if len(stack) < 4:
                return _MISSING
            stack[-1], stack[-2], stack[-3], stack[-4] = \
                stack[-2], stack[-3], stack[-4], stack[-1]
        elif op == "SWAP":
            n = ins.arg
            if n < 2 or len(stack) < n:
                return _MISSING
            stack[-1], stack[-n] = stack[-n], stack[-1]
        elif op == "COPY":
            n = ins.arg
            if n < 1 or len(stack) < n:
                return _MISSING
            stack.append(stack[-n])
        elif op in ("UNARY_NEGATIVE", "UNARY_POSITIVE", "UNARY_NOT",
                    "UNARY_INVERT"):
            value = pop()
            if value is _MISSING or type(value) is _CallableRef \
                    or value is _NULL:
                return _MISSING
            try:
                if op == "UNARY_NEGATIVE":
                    if not _type_is(value, bool, int, float):
                        return _MISSING
                    stack.append(-value)
                elif op == "UNARY_POSITIVE":
                    if not _type_is(value, bool, int, float):
                        return _MISSING
                    stack.append(+value)
                elif op == "UNARY_NOT":
                    stack.append(not value)
                else:
                    if not _type_is(value, bool, int):
                        return _MISSING
                    stack.append(~value)
            except Exception:
                return _MISSING
        elif op == "BINARY_OP" or op in _BINARY_OPS:
            symbol = ins.argrepr if op == "BINARY_OP" else _BINARY_OPS[op]
            # 3.12 BINARY_OP argval is the symbol; in-place variants
            # report e.g. '+=' on some versions -- normalize.
            if type(symbol) is str and symbol.endswith("=") \
                    and symbol not in ("==", "<=", ">=", "!="):
                symbol = symbol[:-1]
            b, a = pop(), pop()
            if a is _MISSING or b is _MISSING:
                return _MISSING
            result = _interp_binop(symbol, a, b)
            if result is _MISSING:
                return _MISSING
            stack.append(result)
        elif op == "COMPARE_OP":
            b, a = pop(), pop()
            if a is _MISSING or b is _MISSING \
                    or type(a) is _CallableRef \
                    or type(b) is _CallableRef \
                    or a is _NULL or b is _NULL:
                return _MISSING
            symbol = ins.argrepr or ins.argval
            if symbol not in ("==", "!=", "<", "<=", ">", ">="):
                # 3.13 encodes comparison index in oparg high bits.
                idx = (ins.arg >> 4) if type(ins.arg) is int else -1
                symbol = ("<", "<=", "==", "!=", ">", ">=")[idx] \
                    if 0 <= idx < 6 else None
            try:
                if symbol == "==":
                    result = a == b
                elif symbol == "!=":
                    result = a != b
                elif symbol == "<":
                    result = a < b
                elif symbol == "<=":
                    result = a <= b
                elif symbol == ">":
                    result = a > b
                elif symbol == ">=":
                    result = a >= b
                else:
                    return _MISSING
            except Exception:
                return _MISSING
            if type(result) is not bool:
                return _MISSING
            stack.append(result)
        elif op == "IS_OP":
            b, a = pop(), pop()
            if a is _MISSING or b is _MISSING:
                return _MISSING
            result = a is b
            stack.append(not result if ins.arg else result)
        elif op == "CONTAINS_OP":
            b, a = pop(), pop()
            if a is _MISSING or b is _MISSING \
                    or type(a) is _CallableRef \
                    or not _type_is(b, str, list, tuple, set, frozenset, dict):
                return _MISSING
            try:
                result = a in b
            except Exception:
                return _MISSING
            stack.append(not result if ins.arg else result)
        elif op in ("BUILD_TUPLE", "BUILD_LIST", "BUILD_SET"):
            n = ins.arg
            if len(stack) < n:
                return _MISSING
            items = stack[len(stack) - n:] if n else []
            del stack[len(stack) - n:]
            if any(type(v) is _CallableRef or v is _NULL
                   for v in items):
                return _MISSING
            try:
                built = {"BUILD_TUPLE": tuple, "BUILD_LIST": list,
                         "BUILD_SET": set}[op](items)
            except Exception:
                return _MISSING
            stack.append(built)
        elif op == "BUILD_MAP":
            n = ins.arg
            if len(stack) < 2 * n:
                return _MISSING
            items = stack[len(stack) - 2 * n:] if n else []
            del stack[len(stack) - 2 * n:]
            built = {}
            for i in range(0, len(items), 2):
                k, v = items[i], items[i + 1]
                if type(k) is _CallableRef or type(
                        v) is _CallableRef or k is _NULL or v is _NULL:
                    return _MISSING
                try:
                    built[k] = v
                except Exception:
                    return _MISSING
            stack.append(built)
        elif op == "BUILD_CONST_KEY_MAP":
            n = ins.arg
            keys = pop()
            if keys is _MISSING or type(keys) is not tuple \
                    or len(keys) != n or len(stack) < n:
                return _MISSING
            values = stack[len(stack) - n:] if n else []
            del stack[len(stack) - n:]
            if any(type(v) is _CallableRef or v is _NULL
                   for v in values):
                return _MISSING
            try:
                stack.append(dict(zip(keys, values)))
            except Exception:
                return _MISSING
        elif op == "UNPACK_SEQUENCE":
            value = pop()
            if not _type_is(value, list, tuple) \
                    or len(value) != ins.arg:
                return _MISSING
            stack.extend(reversed(value))
        elif op == "BINARY_SUBSCR":
            key, base = pop(), pop()
            if base is _MISSING or key is _MISSING \
                    or type(base) is _CallableRef \
                    or type(key) is _CallableRef \
                    or not _type_is(base, str, list, tuple, dict) \
                    or not _type_is(key, bool, int, str):
                return _MISSING
            try:
                item = base[key]
            except Exception:
                return _MISSING
            if not push(item):
                return _MISSING
        elif op in ("CALL", "CALL_KW", "CALL_FUNCTION",
                    "CALL_FUNCTION_KW"):
            if op in ("CALL_FUNCTION_KW", "CALL_KW"):
                # Keyword names tuple sits on top of the stack
                # (3.13 CALL_KW; pre-3.11 CALL_FUNCTION_KW).
                kw_tuple = pop()
                if type(kw_tuple) is not tuple or any(
                        type(k) is not str for k in kw_tuple):
                    return _MISSING
                kw_names = tuple(kw_tuple)
            nargs = ins.arg
            if nargs is None or len(stack) < nargs + 1:
                return _MISSING
            call_args = stack[len(stack) - nargs:] if nargs else []
            del stack[len(stack) - nargs:]
            # Callable/NULL placement differs by version and is
            # detected by stack shape, not assumed:
            #   3.11/3.12: [NULL, callable, args...]
            #   3.13+:     [callable, self-or-null, args...]
            # A non-NULL self is a method call: not interpreted.
            if stack and stack[-1] is _NULL and len(stack) >= 2 \
                    and type(stack[-2]) is _CallableRef:
                pop()  # self-or-null (3.13+)
                callee = pop()
            else:
                callee = pop()
                if op in ("CALL", "CALL_KW") and stack \
                        and stack[-1] is _NULL:
                    pop()  # NULL below callable (3.11/3.12)
            if not type(callee) is _CallableRef:
                return _MISSING
            call_kwargs = {}
            if kw_names:
                if len(kw_names) > len(call_args):
                    return _MISSING
                kw_values = call_args[len(call_args) - len(kw_names):]
                call_args = call_args[:len(call_args) - len(kw_names)]
                call_kwargs = dict(zip(kw_names, kw_values))
                kw_names = None
            if any(type(v) is _CallableRef or v is _NULL
                   for v in list(call_args) + list(call_kwargs.values())):
                return _MISSING
            if callee.kind == "builtin":
                result = _apply_safe_builtin(callee.obj, call_args,
                                             call_kwargs)
            elif callee.kind == "function":
                result = _interpret_function(callee.obj, call_args,
                                             call_kwargs, budget,
                                             depth + 1)
            else:
                return _MISSING
            if result is _MISSING or not push(result):
                return _MISSING
        elif op == "RETURN_VALUE":
            value = pop()
            if value is _MISSING:
                return _MISSING
            return None if value is None else _interp_data(value)
        else:
            # Control flow, attribute/method access, imports, stores
            # beyond locals, comprehensions, formatting, class
            # creation, ... -- decline, never guess.
            return _MISSING
    return _MISSING


def _eval_safe_call(fn, args, kwargs, cache):
    """Resolve a constant call by bounded interpretation.

    ``fn`` must be a genuine allowlisted builtin (identity) or a
    plain Python function, which is interpreted -- never invoked.
    Anything else returns _MISSING and the boundary is skipped."""
    # Validate exact types BEFORE building any cache key: repr()
    # on an unvalidated argument would run a custom __repr__.
    safe_args = []
    for v in args:
        converted = _stack_value(v)
        if converted is _MISSING or type(converted) is _CallableRef \
                or converted is _NULL:
            return _MISSING
        safe_args.append(converted)
    safe_kwargs = {}
    for k, v in kwargs.items():
        if type(k) is not str:
            return _MISSING
        converted = _stack_value(v)
        if converted is _MISSING or type(converted) is _CallableRef \
                or converted is _NULL:
            return _MISSING
        safe_kwargs[k] = converted
    args, kwargs = tuple(safe_args), safe_kwargs
    key = (id(fn), _safe_key(args),
           _safe_key(tuple(sorted(kwargs.items()))))
    if key[1] is None or key[2] is None:
        return _MISSING
    if key in cache:
        return cache[key]
    result = _MISSING
    import types
    if _is_safe_builtin(fn):
        result = _apply_safe_builtin(fn, list(args), dict(kwargs))
    elif type(fn) is types.FunctionType:
        result = _interpret_function(fn, list(args), dict(kwargs),
                                     [_INTERP_BUDGET], 0)
    if result is not None:
        result = _interp_data(result)
    cache[key] = result
    return result


class _ProbeAnalysis:
    """Folded constants + linear forms over parameter atoms.

    An atom is ``("p", index)`` for a scalar parameter or
    ``("c", index, path)`` for an element deep in a container
    parameter.  A linear form is ``(coeffs, const)`` meaning
    ``sum(coeff * atom) + const``.  A representation is one of
    ``("const", value)``, ``("linear", coeffs, const)`` or
    ``("ref", index, path)`` (a container parameter / sub-container).
    Local names may have several representations (one per assignment
    shape found); variants are capped so extraction stays cheap.
    """

    def __init__(self, tree, params, globals_=None, closure=None):
        self.tree = tree
        self.params = [p for p in params if type(p) is str]
        # Only exact-str keys cross the trust boundary: copying a
        # crafted dict wholesale would hash every key it contains.
        # Values stay unvalidated here; each use validates them.
        self.env = {}
        for source in (globals_, closure):
            if type(source) is dict:
                for k, v in source.items():
                    if type(k) is str:
                        self.env[k] = v
        self.call_cache = {}
        self.local_defs = {}
        self._collect_local_defs()

    # -- local definitions -------------------------------------------
    def _collect_local_defs(self):
        assigns = []
        for node in ast.walk(self.tree):
            if type(node) is ast.Assign and len(node.targets) == 1:
                assigns.append((node.targets[0], node.value))
            elif type(node) is ast.AnnAssign and node.value is not None:
                assigns.append((node.target, node.value))
            elif type(node) is ast.AugAssign \
                    and type(node.target) is ast.Name:
                # x += c  ==  x = x + c for probe purposes.
                assigns.append((node.target, ast.BinOp(
                    left=ast.Name(id=node.target.id, ctx=ast.Load()),
                    op=node.op, right=node.value)))
        # Each assignment contributes representations; evaluating one
        # assignment sees every *other* assignment's contribution (so
        # x = x + 1 uses x's prior form, not its own output, and the
        # fixed point cannot invent x+2, x+3, ...).  A reassigned
        # parameter keeps its original atom as one variant, since
        # comparisons before the assignment see the original value.
        contributions = [[] for _ in assigns]

        def rebuild(exclude=None):
            self.local_defs = {}
            for target, _value in assigns:
                if type(target) is ast.Name and target.id in self.params:
                    idx = self.params.index(target.id)
                    self.local_defs.setdefault(target.id, [
                        ("linear", ((("p", idx), 1),), 0),
                        ("ref", idx, ())])
            for i, pairs in enumerate(contributions):
                if i == exclude:
                    continue
                for name, rep in pairs:
                    bucket = self.local_defs.setdefault(name, [])
                    if rep not in bucket and len(bucket) < 8:
                        bucket.append(rep)

        for _ in range(4):
            changed = False
            for i, (target, value) in enumerate(assigns):
                rebuild(exclude=i)
                pairs = []
                if type(target) is ast.Name:
                    pairs = [(target.id, r)
                             for r in self.representations(value)]
                elif _type_is(target, ast.Tuple, ast.List):
                    for v in self.fold_variants(value):
                        if _type_is(v, list, tuple) \
                                and len(v) == len(target.elts):
                            for elt, item in zip(target.elts, v):
                                if type(elt) is ast.Name:
                                    pairs.append((elt.id, ("const", item)))
                if pairs != contributions[i]:
                    contributions[i] = pairs
                    changed = True
            if not changed:
                break
        rebuild()

    # -- folding ------------------------------------------------------
    def fold_variants(self, node, depth=0):
        """Possible folded constant values of an expression."""
        if depth > 12:
            return []
        out = []

        def add(v):
            v = _bounded_const(v)
            if v is not _MISSING and v not in out and len(out) < 8:
                out.append(v)

        if type(node) is ast.Constant:
            if _is_scalar(node.value) or node.value is None:
                add(node.value)
        elif type(node) is ast.Name:
            if node.id in self.local_defs:
                for rep in self.local_defs[node.id]:
                    if rep[0] == "const":
                        add(rep[1])
            elif node.id not in self.params and node.id in self.env:
                add(self.env[node.id])
        elif _type_is(node, ast.List, ast.Tuple, ast.Set):
            combos = [[]]
            for elt in node.elts:
                vals = self.fold_variants(elt, depth + 1)
                if not vals:
                    combos = []
                    break
                combos = [c + [v] for c in combos for v in vals][:8]
            for combo in combos:
                try:
                    add({"List": list, "Tuple": tuple,
                         "Set": set}[type(node).__name__](combo))
                except TypeError:
                    pass
        elif type(node) is ast.Dict:
            combos = [{}]
            for k_node, v_node in zip(node.keys, node.values):
                if k_node is None:
                    combos = []
                    break
                keys = self.fold_variants(k_node, depth + 1)
                vals = self.fold_variants(v_node, depth + 1)
                if not keys or not vals:
                    combos = []
                    break
                new = []
                for base in combos:
                    for k in keys:
                        for v in vals:
                            try:
                                d = dict(base)
                                d[k] = v
                                new.append(d)
                            except TypeError:
                                pass
                combos = new[:8]
            for combo in combos:
                add(combo)
        elif type(node) is ast.UnaryOp:
            for v in self.fold_variants(node.operand, depth + 1):
                try:
                    if type(node.op) is ast.USub:
                        add(-v)
                    elif type(node.op) is ast.UAdd:
                        add(+v)
                    elif type(node.op) is ast.Not:
                        add(not v)
                    elif type(node.op) is ast.Invert:
                        add(~v)
                except Exception:
                    pass
        elif type(node) is ast.BinOp:
            for a in self.fold_variants(node.left, depth + 1):
                for b in self.fold_variants(node.right, depth + 1):
                    # Guard against huge repeat/power folds.
                    if type(node.op) is ast.Pow and type(b) is int \
                            and abs(b) > 64:
                        continue
                    if type(node.op) is ast.Mult and (
                            (_type_is(a, str, list, tuple) and type(b) is int
                             and abs(b) > 256)
                            or (_type_is(b, str, list, tuple)
                                and type(a) is int and abs(a) > 256)):
                        continue
                    try:
                        add(self._apply_binop(node.op, a, b))
                    except Exception:
                        pass
        elif type(node) is ast.BoolOp:
            vals = [self.fold_variants(v, depth + 1) for v in node.values]
            if all(vals):
                combos = [[]]
                for options in vals:
                    combos = [c + [v] for c in combos for v in options][:8]
                for combo in combos:
                    result = combo[0]
                    for v in combo[1:]:
                        result = (result and v) if type(
                            node.op) is ast.And else (result or v)
                    add(result)
        elif type(node) is ast.IfExp:
            for test in self.fold_variants(node.test, depth + 1):
                branch = node.body if test else node.orelse
                for v in self.fold_variants(branch, depth + 1):
                    add(v)
        elif type(node) is ast.Compare:
            operands = [node.left] + list(node.comparators)
            combos = [[]]
            for operand in operands:
                vals = self.fold_variants(operand, depth + 1)
                if not vals:
                    combos = []
                    break
                combos = [c + [v] for c in combos for v in vals][:8]
            for combo in combos:
                try:
                    ok = True
                    for op, a, b in zip(node.ops, combo, combo[1:]):
                        ok = ok and self._apply_compare(op, a, b)
                    add(ok)
                except Exception:
                    pass
        elif type(node) is ast.Subscript:
            for base in self.fold_variants(node.value, depth + 1):
                for key in self.fold_variants(node.slice, depth + 1):
                    try:
                        add(base[key])
                    except Exception:
                        pass
        elif type(node) is ast.Attribute:
            # math.pi / math.e style constants, real math module only
            # (identity -- a fake module named "math" with attribute
            # descriptors must never be touched).
            if type(node.value) is ast.Name:
                mod = self.env.get(node.value.id)
                if mod is math and _str_one_of(node.attr, ("pi", "e", "tau")):
                    value = _math_const(node.attr)
                    if value is not _MISSING:
                        add(value)
        elif type(node) is ast.Call:
            fn = _MISSING
            if type(node.func) is ast.Name:
                if node.func.id in _SAFE_BUILTINS and \
                        node.func.id not in self.local_defs:
                    if node.func.id in self.env:
                        fn = self.env[node.func.id]
                    elif "__builtins__" in self.env:
                        # Resolve through the supplied namespace --
                        # assuming the real builtin here picks the
                        # wrong namespace when it was replaced.
                        ns = self.env["__builtins__"]
                        if type(ns) is dict:
                            fn = _exact_str_get(ns, node.func.id)
                        else:
                            import types as _t
                            fn = (_exact_str_get(vars(ns), node.func.id)
                                  if type(ns) is _t.ModuleType
                                  else _MISSING)
                    else:
                        fn = _SAFE_BUILTINS[node.func.id]
                elif node.func.id in self.env:
                    fn = self.env[node.func.id]
            import types as _types
            if fn is not _MISSING and (type(fn) is _types.FunctionType
                                       or _is_safe_builtin(fn)):
                arg_options = [self.fold_variants(a, depth + 1)
                               for a in node.args]
                kw_options = []
                ok = all(arg_options)
                for kw in node.keywords:
                    if kw.arg is None:
                        ok = False
                        break
                    vals = self.fold_variants(kw.value, depth + 1)
                    if not vals:
                        ok = False
                        break
                    kw_options.append((kw.arg, vals))
                if ok:
                    combos = [[]]
                    for options in arg_options:
                        combos = [c + [v] for c in combos
                                  for v in options][:8]
                    kw_combos = [{}]
                    for name, options in kw_options:
                        kw_combos = [dict(base, **{name: v})
                                     for base in kw_combos
                                     for v in options][:8]
                    for args in combos:
                        for kwargs in kw_combos:
                            add(_eval_safe_call(fn, tuple(args), kwargs,
                                                self.call_cache))
        return out

    @staticmethod
    def _apply_binop(op, a, b):
        if type(op) is ast.Add:
            return a + b
        if type(op) is ast.Sub:
            return a - b
        if type(op) is ast.Mult:
            return a * b
        if type(op) is ast.Div:
            return a / b
        if type(op) is ast.FloorDiv:
            return a // b
        if type(op) is ast.Mod:
            return a % b
        if type(op) is ast.Pow:
            return a ** b
        if type(op) is ast.BitOr:
            return a | b
        if type(op) is ast.BitAnd:
            return a & b
        if type(op) is ast.BitXor:
            return a ^ b
        if type(op) is ast.LShift:
            if type(b) is int and abs(b) > 128:
                raise ValueError("shift too large")
            return a << b
        if type(op) is ast.RShift:
            return a >> b
        raise ValueError("unsupported operator")

    @staticmethod
    def _apply_compare(op, a, b):
        if type(op) is ast.Eq:
            return a == b
        if type(op) is ast.NotEq:
            return a != b
        if type(op) is ast.Lt:
            return a < b
        if type(op) is ast.LtE:
            return a <= b
        if type(op) is ast.Gt:
            return a > b
        if type(op) is ast.GtE:
            return a >= b
        if type(op) is ast.In:
            return a in b
        if type(op) is ast.NotIn:
            return a not in b
        raise ValueError("unsupported comparison")

    # -- representations / linear forms -------------------------------
    def representations(self, node, depth=0):
        if depth > 12:
            return []
        out = []

        def add(rep):
            if rep not in out and len(out) < 8:
                out.append(rep)

        if type(node) is ast.Name:
            if node.id in self.local_defs:
                for rep in self.local_defs[node.id]:
                    add(rep)
                return out
            if node.id in self.params:
                idx = self.params.index(node.id)
                add(("linear", ( (("p", idx), 1), ), 0))
                add(("ref", idx, ()))
                return out
        if type(node) is ast.Subscript:
            for rep in self.representations(node.value, depth + 1):
                if rep[0] == "ref":
                    for key in self.fold_variants(node.slice, depth + 1):
                        if _type_is(key, int, str) and type(key) is not bool:
                            path = rep[2] + (key,)
                            if len(path) <= 6:
                                add(("ref", rep[1], path))
                                add(("linear",
                                     ((("c", rep[1], path), 1),), 0))
            # fall through: a folded container subscript is a const
        if type(node) is ast.UnaryOp and type(node.op) is ast.USub:
            for rep in self.representations(node.operand, depth + 1):
                if rep[0] == "linear":
                    add(("linear",
                         tuple((a, -c) for a, c in rep[1]), -rep[2]))
        if type(node) is ast.BinOp and _type_is(
                node.op, ast.Add, ast.Sub, ast.Mult, ast.Div):
            lefts = self.representations(node.left, depth + 1)
            rights = self.representations(node.right, depth + 1)
            for left in lefts:
                for right in rights:
                    combined = self._combine(node.op, left, right)
                    if combined is not None:
                        add(combined)
        if type(node) is ast.IfExp:
            for branch in (node.body, node.orelse):
                for rep in self.representations(branch, depth + 1):
                    if rep[0] == "linear":
                        add(rep)
        for value in self.fold_variants(node, depth + 1):
            if _is_scalar(value):
                add(("const", value))
        return out

    @staticmethod
    def _as_linear(rep):
        if rep[0] == "linear":
            return dict(rep[1]), rep[2]
        if rep[0] == "const" and _type_is(rep[1], int, float) \
                and type(rep[1]) is not bool:
            return {}, rep[1]
        return None

    def _combine(self, op, left, right):
        ll, rr = self._as_linear(left), self._as_linear(right)
        if ll is None or rr is None:
            return None
        (lc, lk), (rc, rk) = ll, rr
        if _type_is(op, ast.Add, ast.Sub):
            sign = 1 if type(op) is ast.Add else -1
            coeffs = dict(lc)
            for atom, coef in rc.items():
                coeffs[atom] = coeffs.get(atom, 0) + sign * coef
                if coeffs[atom] == 0:
                    del coeffs[atom]
            return ("linear", tuple(sorted(coeffs.items(), key=repr)),
                    lk + sign * rk)
        if type(op) is ast.Mult:
            if not lc and _type_is(lk, int, float) and abs(lk) <= 100000:
                return ("linear",
                        tuple(sorted(((a, c * lk) for a, c in rc.items()),
                                     key=repr)), rk * lk)
            if not rc and _type_is(rk, int, float) and abs(rk) <= 100000:
                return ("linear",
                        tuple(sorted(((a, c * rk) for a, c in lc.items()),
                                     key=repr)), lk * rk)
            return None
        if type(op) is ast.Div:
            if not rc and rk not in (0, 0.0):
                return ("linear",
                        tuple(sorted(((a, c / rk) for a, c in lc.items()),
                                     key=repr)), lk / rk)
            return None
        return None

    # -- comparison boundaries ----------------------------------------
    def constraints(self):
        """Linear boundary constraints: sum(coeff*atom)+const == 0,
        plus ("atom_eq", atom, value) for str/bool equality."""
        out = []

        def record(item):
            if item not in out and len(out) < 128:
                out.append(item)

        def record_pair(left_node, right_node):
            for left in self.representations(left_node):
                for right in self.representations(right_node):
                    ll, rr = self._as_linear(left), self._as_linear(right)
                    if ll is not None and rr is not None:
                        combined = self._combine(ast.Sub(), left, right)
                        if combined is not None and combined[1]:
                            record(("linear", combined[1], combined[2]))
                        continue
                    # Single atom vs str/bool constant.
                    for rep, other in ((left, right), (right, left)):
                        if rep[0] == "linear" and len(rep[1]) == 1 \
                                and rep[1][0][1] == 1 and rep[2] == 0 \
                                and other[0] == "const" \
                                and _type_is(other[1], str, bool):
                            record(("atom_eq", rep[1][0][0], other[1]))

        def record_membership(left_node, right_node):
            containers = self.fold_variants(right_node)
            if not containers and _type_is(
                    right_node, ast.Tuple, ast.List, ast.Set):
                containers = [[v for elt in right_node.elts
                               for v in self.fold_variants(elt)]]
            for container in containers:
                if _type_is(container, list, tuple, set, frozenset):
                    for value in container:
                        if _is_scalar(value):
                            for rep in self.representations(left_node):
                                if rep[0] == "linear":
                                    combined = self._combine(
                                        ast.Sub(), rep, ("const", value)) \
                                        if _type_is(value, int, float) \
                                        and type(value) is not bool else None
                                    if combined is not None and combined[1]:
                                        record(("linear", combined[1],
                                                combined[2]))
                                    elif len(rep[1]) == 1 \
                                            and rep[1][0][1] == 1 \
                                            and rep[2] == 0 \
                                            and _type_is(value, str, bool):
                                        record(("atom_eq", rep[1][0][0],
                                                value))

        match_type = getattr(ast, "Match", None)
        for node in ast.walk(self.tree):
            if type(node) is ast.Compare:
                operands = [node.left] + list(node.comparators)
                for op, left, right in zip(node.ops, operands, operands[1:]):
                    if _type_is(op, ast.In, ast.NotIn):
                        record_membership(left, right)
                    else:
                        record_pair(left, right)
            elif match_type is not None and type(node) is match_type:
                self._record_match(node, record)
        return out

    def _record_match(self, node, record):
        subject_reps = self.representations(node.subject)

        def record_value(rep, value):
            if rep[0] == "linear" and _type_is(value, int, float) \
                    and type(value) is not bool:
                combined = self._combine(ast.Sub(), rep, ("const", value))
                if combined is not None and combined[1]:
                    record(("linear", combined[1], combined[2]))
            elif rep[0] == "linear" and len(rep[1]) == 1 \
                    and rep[1][0][1] == 1 and rep[2] == 0 \
                    and _type_is(value, str, bool):
                record(("atom_eq", rep[1][0][0], value))

        def walk_pattern(rep, pattern):
            if type(pattern) is ast.MatchOr:
                for sub in pattern.patterns:
                    walk_pattern(rep, sub)
            elif type(pattern) is ast.MatchValue:
                for value in self.fold_variants(pattern.value):
                    record_value(rep, value)
            elif type(pattern) is ast.MatchSingleton:
                record_value(rep, pattern.value)
            elif type(pattern) is ast.MatchSequence and rep[0] == "ref":
                for i, sub in enumerate(pattern.patterns):
                    if type(sub) is ast.MatchStar:
                        continue
                    path = rep[2] + (i,)
                    walk_pattern(("ref", rep[1], path), sub)
                    walk_pattern(("linear",
                                  ((("c", rep[1], path), 1),), 0), sub)
            elif type(pattern) is ast.MatchMapping and rep[0] == "ref":
                for key_node, sub in zip(pattern.keys, pattern.patterns):
                    for key in self.fold_variants(key_node):
                        if _type_is(key, int, str):
                            path = rep[2] + (key,)
                            walk_pattern(("ref", rep[1], path), sub)
                            walk_pattern(("linear",
                                          ((("c", rep[1], path), 1),), 0),
                                         sub)

        for case in node.cases:
            for rep in subject_reps:
                walk_pattern(rep, case.pattern)


def extract_magic_constants(tree, params, globals=None, closure=None) -> Dict[int, list]:
    """Comparison boundaries from a function AST, mapped to the
    parameter index they guard: {index: [values...]}.

    Handles ==/!=/</<=/>/>= against parameters, linear forms in one
    or more parameters (``x + 1 == 12345``, ``x + y == LIMIT``),
    ``in`` collections, match-case patterns, and element paths deep
    in containers (``xs[k] == c`` as ``(k, c)``, ``xs[i][j] == c``
    as ``((i, j), c)``, ``d["k"] == c`` as ``("k", c)``).  Constants
    may be literals, folded globals/closure values, simple local
    definitions, arithmetic over those, or constant calls resolved
    by bounded interpretation (identity-checked allowlisted
    builtins; plain user functions are interpreted straight-line,
    never invoked; anything unsupported declines the boundary).  Multi-atom
    boundaries are reported under the first atom's index as
    ``("multi", ((index, path, value), ...))`` solved with the other
    atoms at zero -- probe_inputs solves them against the actual
    sample instead.  Int boundaries span the full i64 range."""
    params = list(params)
    analysis = _ProbeAnalysis(tree, params, globals, closure)
    found: Dict[int, list] = {}

    def record(idx, value):
        bucket = found.setdefault(idx, [])
        if value not in bucket:
            bucket.append(value)

    def record_atom(atom, value):
        if atom[0] == "p":
            record(atom[1], value)
        else:
            path = atom[2]
            record(atom[1], (path[0], value) if len(path) == 1
                   else (path, value))

    for constraint in analysis.constraints():
        if constraint[0] == "atom_eq":
            record_atom(constraint[1], constraint[2])
            continue
        _kind, coeffs, const = constraint
        if len(coeffs) == 1:
            atom, coef = coeffs[0]
            if coef == 0:
                continue
            value = -const / coef
            if type(const) is int and type(coef) is int \
                    and (-const) % coef == 0:
                value = (-const) // coef
            if type(value) is int and not (MIN_I64 <= value <= MAX_I64):
                continue
            if type(value) is float and not _is_finite(value):
                continue
            record_atom(atom, value)
        else:
            solved = []
            for atom, coef in coeffs:
                if coef == 0:
                    continue
                value = -const / coef
                if type(const) is int and type(coef) is int \
                        and (-const) % coef == 0:
                    value = (-const) // coef
                path = () if atom[0] == "p" else atom[2]
                solved.append((atom[1], path, value))
            if solved:
                record(solved[0][0], ("multi", tuple(solved)))
    return found


def _atom_sample_value(sample, atom):
    idx = atom[1]
    if idx >= len(sample):
        return _MISSING
    value = sample[idx]
    if atom[0] == "p":
        return value
    for key in atom[2]:
        try:
            if _type_is(value, list, tuple) and type(key) is int:
                value = value[key]
            elif type(value) is dict:
                value = value[key]
            else:
                return _MISSING
        except (IndexError, KeyError, TypeError):
            return _MISSING
    return value


def _set_atom(sample, atom, value):
    """Deep-copied sample with one atom replaced, or None."""
    import copy
    variant = copy.deepcopy(list(sample))
    idx = atom[1]
    if idx >= len(variant):
        return None
    if atom[0] == "p":
        variant[idx] = value
        return variant

    def set_path(container, path):
        key = path[0]
        if len(path) == 1:
            if type(container) is list and type(key) is int \
                    and -len(container) <= key < len(container):
                container[key] = value
                return container
            if type(container) is tuple and type(key) is int \
                    and -len(container) <= key < len(container):
                items = list(container)
                items[key] = value
                return tuple(items)
            if type(container) is dict and key in container:
                container[key] = value
                return container
            return _MISSING
        if type(container) is list and type(key) is int \
                and -len(container) <= key < len(container):
            child = set_path(container[key], path[1:])
            if child is _MISSING:
                return _MISSING
            container[key] = child
            return container
        if type(container) is tuple and type(key) is int \
                and -len(container) <= key < len(container):
            child = set_path(container[key], path[1:])
            if child is _MISSING:
                return _MISSING
            items = list(container)
            items[key] = child
            return tuple(items)
        if type(container) is dict and key in container:
            child = set_path(container[key], path[1:])
            if child is _MISSING:
                return _MISSING
            container[key] = child
            return container
        return _MISSING

    updated = set_path(variant[idx], atom[2])
    if updated is _MISSING:
        return None
    variant[idx] = updated
    return variant


def _boundary_values(sample_value, exact):
    """Exact boundary value plus neighbours, typed like the sample."""
    out = []
    if type(sample_value) is bool:
        if type(exact) is bool:
            out.append(exact)
    elif type(sample_value) is int:
        if type(exact) is bool:
            return []
        if type(exact) is int:
            candidates = [exact, exact - 1, exact + 1]
        elif type(exact) is float and _is_finite(exact):
            if exact.is_integer():
                candidates = [int(exact), int(exact) - 1, int(exact) + 1]
            else:
                lo = _math_floor(exact)
                candidates = [lo, lo + 1]
        else:
            return []
        out = [v for v in candidates if MIN_I64 <= v <= MAX_I64]
    elif type(sample_value) is float:
        if _type_is(exact, int, float) and type(exact) is not bool \
                and _is_finite(exact) and abs(exact) <= 1e308:
            fv = float(exact)
            out = [fv, _math_nextafter(fv, _NEG_INF),
                   _math_nextafter(fv, _POS_INF)]
    elif type(sample_value) is str:
        if type(exact) is str:
            out.append(exact)
    deduped = []
    for v in out:
        if v not in deduped:
            deduped.append(v)
    return deduped


def _magic_probe_variants(sample, tree, params, globals_=None,
                          closure=None):
    """Sample variants hitting each comparison boundary exactly
    (plus neighbours), solving multi-atom constraints against the
    sample's other atoms."""
    analysis = _ProbeAnalysis(tree, params, globals_, closure)
    variants = []
    for constraint in analysis.constraints():
        if len(variants) >= _MAGIC_PROBE_CAP:
            break
        if constraint[0] == "atom_eq":
            _kind, atom, value = constraint
            current = _atom_sample_value(sample, atom)
            if current is _MISSING:
                continue
            for candidate in _boundary_values(current, value):
                variant = _set_atom(sample, atom, candidate)
                if variant is not None and variant not in variants:
                    variants.append(variant)
            continue
        _kind, coeffs, const = constraint
        # Prefer a scalar parameter as the solved atom, then a
        # container element that exists in the sample.
        ordered = sorted(coeffs, key=lambda item: 0 if item[0][0] == "p"
                         else 1)
        for atom, coef in ordered:
            if coef == 0:
                continue
            current = _atom_sample_value(sample, atom)
            if current is _MISSING or type(current) is bool \
                    or not _type_is(current, int, float):
                continue
            rest = const
            ok = True
            for other, other_coef in coeffs:
                if other == atom:
                    continue
                other_value = _atom_sample_value(sample, other)
                if other_value is _MISSING \
                        or not _type_is(other_value, int, float) \
                        or type(other_value) is bool:
                    ok = False
                    break
                rest += other_coef * other_value
            if not ok:
                continue
            exact = -rest / coef
            if type(rest) is int and type(coef) is int \
                    and (-rest) % coef == 0:
                exact = (-rest) // coef
            added = False
            for candidate in _boundary_values(current, exact):
                variant = _set_atom(sample, atom, candidate)
                if variant is not None and variant not in variants:
                    variants.append(variant)
                    added = True
                    if len(variants) >= _MAGIC_PROBE_CAP:
                        break
            if added:
                break
    return variants[:_MAGIC_PROBE_CAP]


def _magic_variants(sample_value, values):
    """Probe replacements for one argument hitting its magic values
    (as returned by extract_magic_constants): exact value first, then
    neighbours (int +/-1, float nextafter).  Element paths -- shallow
    ``(pos, value)`` and deep ``((i, j), value)`` -- mutate a copy of
    the container.  Values whose type cannot match the sample
    argument are skipped."""
    out = []
    for v in values:
        if type(v) is tuple and v and v[0] == "multi":
            continue  # solved against the full sample in probe_inputs
        if type(v) is tuple and len(v) == 2:
            key, elem = v
            path = key if type(key) is tuple else (key,)
            current = sample_value
            ok = True
            for step in path:
                try:
                    if _type_is(current, list, tuple) and type(step) is int:
                        current = current[step]
                    elif type(current) is dict:
                        current = current[step]
                    else:
                        ok = False
                        break
                except (IndexError, KeyError, TypeError):
                    ok = False
                    break
            if not ok:
                continue
            for candidate in _boundary_values(current, elem):
                variant = _set_atom([sample_value], ("c", 0, path), candidate)
                if variant is not None:
                    out.append(variant[0])
            continue
        out.extend(_boundary_values(sample_value, v))
    deduped = []
    for v in out:
        if v not in deduped:
            deduped.append(v)
    return deduped


def bytecode_constants(code) -> list:
    """Scalar constants embedded in a code object (excluding None and
    docstrings), in order.  Used to explain no-source functions:
    bytecode can reveal comparison constants, but Copperhead's
    translator needs source AST, so such functions still run as
    plain Python -- never silently compiled from bytecode."""
    out = []
    for value in getattr(code, "co_consts", ()):
        if _is_scalar(value) and value not in out:
            out.append(value)
    return out


def extract_bytecode_constants(code, params=None) -> Dict[int, list]:
    """Best-effort parameter->constants map from bytecode: a direct
    LOAD_FAST parameter / LOAD_CONST pair feeding a COMPARE_OP.
    Diagnostic/probe-extraction aid for no-source functions; it does
    not make them compilable.  Derived comparisons (x + y == c,
    x == BASE + 1) are intentionally not guessed here -- their
    constants still appear in bytecode_constants()."""
    import dis
    names = list(params or getattr(code, "co_varnames", ())[
        :getattr(code, "co_argcount", 0)])
    instructions = list(dis.get_instructions(code))
    found: Dict[int, list] = {}
    for i, ins in enumerate(instructions):
        if ins.opname != "COMPARE_OP" or i < 2:
            continue
        a, b = instructions[i - 2], instructions[i - 1]
        pair = None
        if a.opname in ("LOAD_FAST", "LOAD_DEREF") \
                and a.argval in names and b.opname == "LOAD_CONST":
            pair = (a.argval, b.argval)
        elif b.opname in ("LOAD_FAST", "LOAD_DEREF") \
                and b.argval in names and a.opname == "LOAD_CONST":
            pair = (b.argval, a.argval)
        if pair is not None and _is_scalar(pair[1]):
            bucket = found.setdefault(names.index(pair[0]), [])
            if pair[1] not in bucket:
                bucket.append(pair[1])
    return found

def probe_inputs(sample: Sequence, tree=None, params=None,
                 globals=None, closure=None) -> List[Tuple]:
    """Branch-aware differential probes derived from the first call's
    arguments.  Verifying only on the sample misses alternate execution
    paths (the 1.2.0 dead-store bug passed branch(True) and silently
    broke branch(False)), so synthesize variants that flip branch
    outcomes where that is cheap and safe:

    * magic-boundary probes first, when the function AST and parameter
      names are supplied: every comparison boundary is hit exactly,
      with +/-1 / nextafter neighbours.  Boundaries may be literals,
      folded globals/closure values, simple local definitions,
      arithmetic over those, safe constant calls, linear forms in one
      or more parameters (``x + y == LIMIT`` solved against the
      sample), ``in`` collections, match patterns, and element paths
      deep in containers (``xs[i][j] == c``, ``d["k"] == c``).  Int
      boundaries span the full i64 range;
    * every bool flipped individually, and all bools flipped together;
    * ints shrunk toward zero (0, +/-1, +/-2, same sign as the sample
      so a countdown loop cannot be sent negative);
    * floats 0.0 / +/-1.0 with the sample's sign;
    * strings "" and a one-char string;
    * lists truncated to 1 and to 3 elements (cheaper, exercises
      short/empty-ish loop paths); dicts reduced to one entry.

    Limits, honestly: constants behind impure or unresolvable calls,
    branches on state derived through unsupported operations, and
    container paths absent from the sample remain unreachable; a
    probe that does not terminate is treated by the caller as a
    verification failure, not a hang.  Capped at 16 probes, or 32 when
    magic-boundary probes are included (at most 16 of those)."""
    import copy
    sample = list(sample)
    probes: List[Tuple] = []
    seen = set()

    sample_key = _safe_key(tuple(sample))
    if sample_key is not None:
        seen.add(sample_key)

    def add(args) -> None:
        args = list(args)
        key = _safe_key(tuple(args))
        if key is None:
            # Never repr/eq user data: an unkeyable variant that is
            # elementwise *identical* to the sample is the sample.
            if len(args) == len(sample) and all(
                    x is y for x, y in zip(args, sample)):
                return
            key = ("unkeyable", len(probes))
        if key not in seen:
            seen.add(key)
            probes.append(tuple(copy.deepcopy(args)))

    magic_count = 0
    if tree is not None and params:
        for variant in _magic_probe_variants(
                sample, tree, params, globals, closure):
            before = len(probes)
            add(variant)
            if len(probes) > before:
                magic_count += 1
    bool_idx = [i for i, a in enumerate(sample) if type(a) is bool]
    for i in bool_idx:
        variant = list(sample)
        variant[i] = not variant[i]
        add(variant)
    if len(bool_idx) > 1:
        variant = list(sample)
        for i in bool_idx:
            variant[i] = not variant[i]
        add(variant)
    for i, a in enumerate(sample):
        variants = []
        if type(a) is bool:
            continue
        if type(a) is int:
            sign = -1 if a < 0 else 1
            variants = [0, sign, 2 * sign]
        elif type(a) is float:
            sign = -1.0 if a < 0 else 1.0
            variants = [0.0, sign]
        elif type(a) is str:
            variants = ["", "a"]
        elif type(a) is list and a:
            variants = [a[:1], a[:3]]
        elif type(a) is dict and a:
            variants = [dict(list(a.items())[:1])]
        for v in variants:
            variant = list(sample)
            variant[i] = v
            add(variant)
    return probes[:32 if magic_count else 16]

def _values_equal(a, b) -> bool:
    """Exact-type structural equality for verification outputs.
    A custom __eq__/__class__ on a returned object must not run
    during validation, so non-exact types compare by identity only
    (a mismatch simply falls back to the plain build)."""
    if type(a) is float or type(b) is float:
        return type(a) is float and type(b) is float \
            and a.hex() == b.hex()
    if _type_is(a, list, tuple) and type(a) is type(b):
        return len(a) == len(b) and all(
            _values_equal(x, y) for x, y in zip(a, b))
    if type(a) is dict and type(b) is dict:
        if len(a) != len(b):
            return False
        for k, v in a.items():
            if not _type_is(k, bool, int, float, str) \
                    or k not in b or not _values_equal(v, b[k]):
                return False
        return True
    if _type_is(a, bool, int, str) and type(a) is type(b):
        return a == b
    return a is b


# ---------------------------------------------------------------------------
# Expanded transforms: DCE, CSE/hoisting, readonly slices, algorithm
# substitution, level-5 float transforms, readable renaming
# ---------------------------------------------------------------------------

def _t_dce(src: str) -> Tuple[str, int, str]:
    total = 0
    for _ in range(16):
        analysis = _analysis(src)
        changed = False
        for fn in analysis.fns:
            body = src[fn.body_start:fn.body_end]
            params = {name for name, _ in fn.params}
            new = body
            # Unused local declarations with pure initialisers (a call
            # or `?` in the initialiser could have observable effects).
            for m in list(re.finditer(
                    r"(?m)^[ ]*let mut ([A-Za-z_]\w*): [^=;]+ = ([^;]+);\n", new)):
                var, init = m.group(1), m.group(2)
                if "?" in init or re.search(
                        r"(?<!\w)(?!(?:Vec::new|::default)\b)[A-Za-z_]\w*\s*\(",
                        init):
                    continue
                if len(re.findall(rf"\b{re.escape(var)}\b",
                                  _blank_atoms(new))) == 1:
                    new = new[:m.start()] + new[m.end():]
                    total += 1
                    changed = True
                    break
            if changed:
                src = src[:fn.body_start] + new + src[fn.body_end:]
                break
            # Dead stores: V = PURE; is dead only when V is overwritten
            # on EVERY execution path before any read, or never read
            # again on any path (including loop back-edges).  Textual
            # "next occurrence is an assignment" is NOT enough: in
            #   x = 10; if b { x = 20; } return x;
            # the conditional assignment does not kill x = 10 (the
            # b == false path reads it).  That bug shipped in 1.2.0.
            spans = _loop_spans(new)
            blanked = _blank_atoms(new)
            for m in re.finditer(r"(?m)^(?P<indent>[ ]*)([A-Za-z_]\w*) = ([^;]+);\n",
                                 new):
                var, rhs = m.group(2), m.group(3)
                if var in params or var not in fn.decl_types:
                    continue
                if any(c in rhs for c in "?([/%") or \
                        "(" in rhs.replace(" as ", ""):
                    continue  # only pure literal/var/arithmetic stores
                rest = blanked[m.end():]
                occurrences = list(re.finditer(rf"\b{re.escape(var)}\b", rest))
                if not occurrences:
                    # Never read again textually; still live if a loop
                    # back-edge can carry it to a read earlier in the
                    # loop body, so only fire outside loops.
                    dead = not _in_loop(spans, m.start())
                else:
                    first = occurrences[0]
                    dead = False
                    if re.match(rf"{re.escape(var)}\s*=(?!=)",
                                rest[first.start():]):
                        # Reassigned before any read -- unless the
                        # reassigning statement's RHS reads the old
                        # value (state = f(state)), which keeps it live,
                        # or the reassignment is conditional (branch,
                        # loop, early exit between the two stores).
                        stmt_end = rest.find(";", first.start())
                        stmt = rest[first.start():stmt_end]
                        assign_pos = m.end() + first.start()
                        dead = (len(re.findall(rf"\b{re.escape(var)}\b",
                                               stmt)) == 1
                                and _straight_line_between(
                                    new, m.end(), assign_pos))
                if dead:
                    new = new[:m.start()] + new[m.end():]
                    total += 1
                    changed = True
                    break
            if changed:
                src = src[:fn.body_start] + new + src[fn.body_end:]
                break
        if not changed:
            break
    if not total:
        return src, 0, ""
    return src, total, "dead declarations/stores removed (pure RHS, no later read)"


_CSE_PATTERNS = [
    re.compile(r"\(\(&[A-Za-z_]\w*\[\.\.\]\)\.len\(\) as i64\)"),
    re.compile(r"\b[A-Za-z_]\w*\.len\(\)(?: as i64)?"),
    re.compile(r"\b[A-Za-z_]\w* \* [A-Za-z_]\w* \+ [A-Za-z_]\w*\b"),
    re.compile(r"\b[A-Za-z_]\w* \* [A-Za-z_]\w*\b"),
    re.compile(r"\([A-Za-z_]\w* as f64\)"),
]


def _cse_candidates(body: str, fn: _FnInfo) -> List[str]:
    found: Dict[str, int] = {}
    for pat in _CSE_PATTERNS:
        for m in pat.finditer(body):
            cand = m.group(0)
            vars_ = [v for v in _idents(cand)
                     if v not in ("len", "as", "i64", "f64")]
            # Arithmetic candidates only over i64 variables (float CSE
            # within a statement is exact too, but reassociation risk
            # across occurrences makes us conservative).
            if " * " in cand or " + " in cand:
                if any(fn.decl_types.get(v) != "i64" for v in vars_):
                    continue
            found[cand] = found.get(cand, 0) + 1
    return [c for c, n in found.items() if n >= 2 and len(c) >= 7]


def _t_cse_hoisting(src: str) -> Tuple[str, int, str]:
    total = 0
    counter = [0]

    def fresh() -> str:
        counter[0] += 1
        return f"__cse{counter[0]}"

    for _ in range(32):
        analysis = _analysis(src)
        applied = False
        for fn in analysis.fns:
            body = src[fn.body_start:fn.body_end]
            for cand in _cse_candidates(body, fn):
                vars_ = [v for v in _idents(cand)
                         if v not in ("len", "as", "i64", "f64")]
                # Mode A: twice in one statement -> hoist above it.
                for line_m in re.finditer(r"(?m)^(?P<indent>[ ]*)(?P<line>[^\n]*;\n)",
                                          body):
                    line = line_m.group("line")
                    if line.strip().startswith(("if ", "while ", "for ", "let __cse")):
                        continue
                    if line.count(cand) >= 2:
                        name = fresh()
                        indent = line_m.group("indent")
                        new_line = line.replace(cand, name)
                        new_body = (body[:line_m.start()]
                                    + f"{indent}let {name} = {cand};\n"
                                    + indent + new_line
                                    + body[line_m.end():])
                        src = src[:fn.body_start] + new_body + src[fn.body_end:]
                        total += 1
                        applied = True
                        break
                if applied:
                    break
                # Mode B: loop-invariant -> hoist before the loop.
                for loop_m in re.finditer(
                        r"(?m)^(?P<indent>[ ]*)(?:for [^\n]*|while [^\n]*) \{\n",
                        body):
                    brace = body.index("{", loop_m.start())
                    close = _match_delim(body, brace)
                    if close < 0:
                        continue
                    loop_body = body[loop_m.end():close]
                    if cand not in loop_body:
                        continue
                    if any(re.search(rf"(?m)^[ ]*{re.escape(v)}\s*=(?!=)",
                                     loop_body) for v in vars_):
                        continue
                    # Shadowing (let/for binding of the same name),
                    # compound assignment, or &mut capture inside the
                    # loop would make the candidate non-invariant or
                    # refer to a different variable.
                    if any(re.search(
                            rf"\blet\s+(?:mut\s+)?{re.escape(v)}\b"
                            rf"|\bfor\s+[^ {{]*\b{re.escape(v)}\b"
                            rf"|\b{re.escape(v)}\s*[-+*/%&|^]="
                            rf"|&mut\s+{re.escape(v)}\b",
                            loop_body) for v in vars_):
                        continue
                    if any(_vec_mutated(loop_body, v) for v in vars_
                           if ".len()" in cand):
                        continue
                    # Loop variable must not feed the candidate.
                    header = loop_m.group(0)
                    if any(re.search(rf"\bfor &?{re.escape(v)}\b", header)
                           for v in vars_):
                        continue
                    name = fresh()
                    indent = loop_m.group("indent")
                    new_loop_body = loop_body.replace(cand, name)
                    new_body = (body[:loop_m.start()]
                                + f"{indent}let {name} = {cand};\n"
                                + body[loop_m.start():loop_m.end()]
                                + new_loop_body + body[close:])
                    src = src[:fn.body_start] + new_body + src[fn.body_end:]
                    total += 1
                    applied = True
                    break
                if applied:
                    break
            if applied:
                break
        if not applied:
            break
    if not total:
        return src, 0, ""
    return src, total, ("common subexpressions / loop invariants hoisted "
                        "(pure int/len/cast expressions only)")


def readonly_containers(src: str) -> Tuple[int, ...]:
    """Container parameter indices the optimizer proved read-only and
    converted to slices (entry setup binds them as &[T], copyback is an
    empty buffer the caller must not apply)."""
    entry = src.rfind("fn cp_entry")
    if entry < 0:
        return ()
    return tuple(int(i) for i in re.findall(
        r"let c(\d+): &\[", src[entry:]))


def _t_readonly_slice(src: str) -> Tuple[str, int, str]:
    analysis = _analysis(src)
    entry_m = re.search(r"fn cp_entry\(", src)
    if entry_m is None or not analysis.fns:
        return src, 0, ""
    # Root function: the one cp_entry calls.
    entry_text = src[entry_m.start():]
    root = None
    for fn in analysis.fns:
        if re.search(rf"\b{re.escape(fn.name)}\s*\(", entry_text):
            root = fn
            break
    if root is None:
        return src, 0, ""
    body = src[root.body_start:root.body_end]
    total = 0
    for idx, (name, ty) in enumerate(root.params):
        m = re.fullmatch(r"&mut Vec<(\w+)>", ty)
        if not m:
            continue
        elem = m.group(1)
        if _vec_mutated(body, name):
            continue
        # Every use must be a slice-compatible read: name.method,
        # name[index], &name[..].  Anything else (passing by value,
        # &name as &Vec, clone) disqualifies.
        uses = list(re.finditer(rf"\b{re.escape(name)}\b", body))
        ok = True
        for use in uses:
            tail = body[use.end():use.end() + 12]
            if tail.startswith(".clone()"):
                ok = False
                break
            if tail.startswith(".") or tail.startswith("["):
                continue
            ok = False
            break
        if not ok:
            continue
        setup_pat = re.compile(
            rf"let mut c{idx}: Vec<{elem}> = (unsafe \{{ std::slice::"
            rf"from_raw_parts\([^\n]*?\}})\.to_vec\(\);")
        if not setup_pat.search(src):
            continue
        src = setup_pat.sub(rf"let c{idx}: &[{elem}] = \1;", src, count=1)
        # Signature: mut name: &mut Vec<T> -> name: &[T]
        src = re.sub(rf"\bmut {re.escape(name)}: &mut Vec<{elem}>",
                     f"{name}: &[{elem}]", src, count=1)
        # Entry call argument &mut c{idx} -> c{idx}
        src = src.replace(f"&mut c{idx},", f"c{idx},").replace(
            f"&mut c{idx})", f"c{idx})")
        # Copyback writes become empty buffers (caller skips applying).
        cb_pat = re.compile(
            rf"\{{ let mut b = c{idx}\.clone\(\); unsafe \{{ "
            rf"\*m{idx}_0_ptr = b\.as_mut_ptr\(\); \*m{idx}_0_len = b\.len\(\); "
            rf"\*m{idx}_0_cap = b\.capacity\(\); \}} std::mem::forget\(b\); \}}")
        src, n = cb_pat.subn(
            f"{{ unsafe {{ *m{idx}_0_ptr = std::ptr::null_mut(); "
            f"*m{idx}_0_len = 0; *m{idx}_0_cap = 0; }} }}", src)
        if n == 0:
            continue
        total += 1
        analysis = _analysis(src)
        root = next((f for f in analysis.fns if f.name == root.name), root)
        body = src[root.body_start:root.body_end]
    if not total:
        return src, 0, ""
    return src, total, ("read-only list parameters become slices: no "
                        "input copy, no copyback clone per call")


def _series_replacement(indent: str, acc: str, var: str, start: str,
                        end: str, expr_kind: str, a: int, b: int,
                        var_used_after: bool) -> str:
    lines = [
        f"{indent}// Algorithm substitution: O(n) accumulation loop -> "
        f"O(1) closed form",
        f"{indent}// in i128; overflow returns Err(1) so CPython "
        f"recomputes the exact result.",
        f"{indent}let __series_start: i64 = {start};",
        f"{indent}let __series_end: i64 = {end};",
    ]
    if expr_kind == "squares":
        lines += [
            f"{indent}{acc} = {{",
            f"{indent}    let __f = |__m: i128| -> Option<i128> {{",
            f"{indent}        __m.checked_mul(__m + 1)?.checked_mul(2 * __m + 1)"
            f".map(|__p| __p / 6)",
            f"{indent}    }};",
            f"{indent}    let __sum = if __series_end > __series_start {{",
            f"{indent}        __f(__series_end as i128 - 1)"
            f".and_then(|__hi| __f(__series_start as i128 - 1)"
            f".map(|__lo| __hi - __lo)).ok_or(1)?",
            f"{indent}    }} else {{ 0 }};",
            f"{indent}    i64::try_from({acc} as i128 + __sum)"
            f".map_err(|_| 1)?",
            f"{indent}}};",
        ]
    else:
        lines += [
            f"{indent}{acc} = {{",
            f"{indent}    let __count: i128 = (__series_end as i128 "
            f"- __series_start as i128).max(0);",
            f"{indent}    let __sum_i: i128 = __count"
            f".checked_mul(__series_start as i128 + __series_end as i128 - 1)"
            f".ok_or(1)? / 2;",
            f"{indent}    let __sum: i128 = {a}i128.checked_mul(__sum_i)"
            f".and_then(|__v| __v.checked_add({b}i128.checked_mul(__count)?))"
            f".ok_or(1)?;",
            f"{indent}    i64::try_from({acc} as i128 + __sum)"
            f".map_err(|_| 1)?",
            f"{indent}}};",
        ]
    if var_used_after:
        lines.append(f"{indent}if __series_end > __series_start "
                     f"{{ {var} = __series_end - 1; }}")
    return "\n".join(lines) + "\n"


def _t_algorithm_substitution(src: str) -> Tuple[str, int, str]:
    total = 0
    notes: List[str] = []
    for _ in range(32):
        analysis = _analysis(src)
        applied = False
        for fn in analysis.fns:
            body = src[fn.body_start:fn.body_end]
            if "__flow" in body or "__res" in body:
                continue  # try/except: error timing/type is observable
            # --- arithmetic series / sum of squares / geometric ---
            m = re.search(
                r"(?m)^(?P<indent>[ ]*)for (?P<var>[A-Za-z_]\w*) in "
                r"(?P<start>[^\n]+?)\.\.(?P<end>[^\n{]+) \{\n"
                r"[ ]*(?P<acc>[A-Za-z_]\w*) = (?P<rhs>[^\n]+);\n"
                r"[ ]*\}\n", body)
            if m and fn.decl_types.get(m.group("acc")) == "i64":
                var, acc, rhs = m.group("var"), m.group("acc"), m.group("rhs")
                indent = m.group("indent")
                start, end = m.group("start").strip(), m.group("end").strip()
                after = body[m.end():]
                var_used_after = bool(re.search(rf"\b{re.escape(var)}\b", after))
                replacement = None
                note = ""
                add_m = re.fullmatch(
                    rf"ck\({re.escape(acc)}\.checked_add\((.+)\)\)\?", rhs)
                mul_m = re.fullmatch(
                    rf"ck\({re.escape(acc)}\.checked_mul\((.+)\)\)\?", rhs)
                if add_m:
                    expr = _strip_parens(add_m.group(1))
                    kind, a, b = None, 1, 0
                    if expr == var:
                        kind = "linear"
                    elif re.fullmatch(rf"{re.escape(var)} \* {re.escape(var)}", expr) \
                            or re.fullmatch(
                                rf"ck\({re.escape(var)}\.checked_mul"
                                rf"\({re.escape(var)}\)\)\?", expr):
                        kind = "squares"
                    else:
                        lm = re.fullmatch(
                            rf"(?:(-?\d+)(?:i64)? \* {re.escape(var)}|"
                            rf"{re.escape(var)} \* (-?\d+)(?:i64)?)"
                            rf"(?: \+ (-?\d+)(?:i64)?)?", expr)
                        cm = re.fullmatch(rf"{re.escape(var)} \+ (-?\d+)(?:i64)?",
                                          expr)
                        const = _int_literal(expr)
                        if lm:
                            kind = "linear"
                            a = int(lm.group(1) or lm.group(2))
                            b = int(lm.group(3) or 0)
                        elif cm:
                            kind, a, b = "linear", 1, int(cm.group(1))
                        elif const is not None:
                            kind, a, b = "linear", 0, const
                    if kind and abs(a) <= 10 ** 6 and abs(b) <= 10 ** 12:
                        replacement = _series_replacement(
                            indent, acc, var, start, end, kind, a, b,
                            var_used_after)
                        note = ("arithmetic series" if kind == "linear"
                                else "sum of squares")
                elif mul_m:
                    const = _int_literal(mul_m.group(1))
                    if const is not None and abs(const) > 1:
                        replacement = (
                            f"{indent}// Algorithm substitution: repeated "
                            f"multiplication -> checked power in i128;\n"
                            f"{indent}// overflow returns Err(1) for CPython "
                            f"fallback.\n"
                            f"{indent}let __series_start: i64 = {start};\n"
                            f"{indent}let __series_end: i64 = {end};\n"
                            f"{indent}{acc} = {{\n"
                            f"{indent}    let __count: i128 = "
                            f"(__series_end as i128 - __series_start as i128)"
                            f".max(0);\n"
                            f"{indent}    if {acc} == 0 || __count == 0 "
                            f"{{ {acc} }}\n"
                            f"{indent}    else if __count > 127 "
                            f"{{ return Err(1); }}\n"
                            f"{indent}    else {{ i64::try_from({acc} as i128 "
                            f"* ({const}i128).checked_pow(__count as u32)"
                            f".ok_or(1)?).map_err(|_| 1)? }}\n"
                            f"{indent}}};\n")
                        if var_used_after:
                            replacement += (
                                f"{indent}if __series_end > __series_start "
                                f"{{ {var} = __series_end - 1; }}\n")
                        note = "geometric power"
                if replacement is not None:
                    new_body = body[:m.start()] + replacement + body[m.end():]
                    src = src[:fn.body_start] + new_body + src[fn.body_end:]
                    total += 1
                    notes.append(note)
                    applied = True
                    break
            # --- count / min / max / copy over an iterator ---
            m = re.search(
                r"(?m)^(?P<indent>[ ]*)for &(?P<var>[A-Za-z_]\w*) in "
                r"(?P<vec>[A-Za-z_]\w*)\.iter\(\) \{\n", body)
            if m:
                var, vec, indent = m.group("var"), m.group("vec"), m.group("indent")
                _close = _match_delim(body, body.index("{", m.start()))
                inner = body[m.end():_close].strip() if _close > 0 else ""
                m_end = _close + 2 if _close > 0 else m.end()
                replacement = None
                note = ""
                cm = re.fullmatch(
                    rf"if (.+) \{{\n[ ]*([A-Za-z_]\w*) = "
                    rf"ck\(\2\.checked_add\(\(?1i64\)?\)\)\?;\n[ ]*\}}", inner, re.S)
                if cm and re.search(rf"\b{re.escape(var)}\b", cm.group(1)) \
                        and "?" not in cm.group(1):
                    cond = _strip_parens(cm.group(1))
                    replacement = (
                        f"{indent}// Algorithm substitution: counting loop "
                        f"-> iterator count.\n"
                        f"{indent}{cm.group(2)} = ck({cm.group(2)}"
                        f".checked_add({vec}.iter()"
                        f".filter(|&&{var}| {cond}).count() as i64))?;\n")
                    note = "iterator count"
                mm = re.fullmatch(
                    rf"if \(*{re.escape(var)} (<|>) ([A-Za-z_]\w*)\)* \{{\n"
                    rf"[ ]*\2 = {re.escape(var)};\n[ ]*\}}", inner)
                if mm and fn.decl_types.get(mm.group(2)) == "i64":
                    which = "min" if mm.group(1) == "<" else "max"
                    replacement = (
                        f"{indent}// Algorithm substitution: {which} loop "
                        f"-> iterator {which}.\n"
                        f"{indent}if let Some(&__opt_{which}) = {vec}.iter()"
                        f".{which}() {{ if __opt_{which} {mm.group(1)} "
                        f"{mm.group(2)} {{ {mm.group(2)} = __opt_{which}; }} }}\n")
                    note = f"iterator {which}"
                pm = re.fullmatch(
                    r"(?:let _ = \{ )?([A-Za-z_]\w*)\.push\("
                    + re.escape(var) + r"\);(?: \(\) ?;? ?\};?)?", inner)
                if pm and fn.decl_types.get(pm.group(1), "").startswith("Vec"):
                    replacement = (
                        f"{indent}// Algorithm substitution: copy loop -> "
                        f"extend_from_slice (pre-sized by the source).\n"
                        f"{indent}{pm.group(1)}.extend_from_slice(&{vec});\n")
                    note = "extend_from_slice copy"
                if replacement is not None:
                    new_body = body[:m.start()] + replacement + body[m_end:]
                    src = src[:fn.body_start] + new_body + src[fn.body_end:]
                    total += 1
                    notes.append(note)
                    applied = True
                    break
            # --- fill / linear search over an index loop ---
            m = re.search(
                r"(?m)^(?P<indent>[ ]*)for (?P<var>[A-Za-z_]\w*) in 0\.\."
                r"\(+&?(?P<vec>[A-Za-z_]\w*)(?:\[\.\.\]\))?\.len\(\) as i64\)+ \{\n", body)
            if m:
                var, vec, indent = m.group("var"), m.group("vec"), m.group("indent")
                _close = _match_delim(body, body.index("{", m.start()))
                inner = body[m.end():_close].strip() if _close > 0 else ""
                m_end = _close + 2 if _close > 0 else m.end()
                after = body[m_end:]
                replacement = None
                note = ""
                fm = re.fullmatch(
                    rf"(?:\*unsafe \{{ {re.escape(vec)}\.get_unchecked_mut"
                    rf"\(\(?{re.escape(var)}\)? as usize\) \}}|"
                    rf"{re.escape(vec)}\[(?:\(?{re.escape(var)}\)? as usize)\]|"
                    rf"let __i\d+ = ix\({re.escape(var)}, "
                    rf"{re.escape(vec)}\.len\(\)\)\?;\n[ ]*"
                    rf"{re.escape(vec)}\[(?:__i\d+)\]) = ([^;]+);",
                    inner)
                if fm and not re.search(rf"\b{re.escape(var)}\b", fm.group(1)) \
                        and not re.search(rf"\b{re.escape(var)}\b", after):
                    replacement = (
                        f"{indent}// Algorithm substitution: fill loop -> "
                        f"slice fill.\n"
                        f"{indent}{vec}.fill({fm.group(1)});\n")
                    note = "slice fill"
                sm = re.fullmatch(
                    rf"if \(*unsafe \{{ \*{re.escape(vec)}\.get_unchecked"
                    rf"\(ix\({re.escape(var)}, {re.escape(vec)}\.len\(\)\)\?\) \}}"
                    rf" == ([A-Za-z_]\w*|-?\d+(?:i64)?)\)* \{{\n"
                    rf"[ ]*return Ok\({re.escape(var)}\);\n[ ]*\}}", inner)
                if sm:
                    replacement = (
                        f"{indent}// Algorithm substitution: linear search "
                        f"-> iterator position.\n"
                        f"{indent}if let Some(__pos) = {vec}.iter()"
                        f".position(|&__item| __item == {sm.group(1)}) "
                        f"{{ return Ok(__pos as i64); }}\n")
                    note = "iterator position search"
                if replacement is not None:
                    new_body = body[:m.start()] + replacement + body[m_end:]
                    src = src[:fn.body_start] + new_body + src[fn.body_end:]
                    total += 1
                    notes.append(note)
                    applied = True
                    break
        if not applied:
            break
    if not total:
        return src, 0, ""
    return src, total, ("algorithm substitutions: " + ", ".join(notes)
                        + " (i128 closed forms, Err(1) CPython fallback "
                          "on overflow; skipped inside try/except)")


def _t_float_reassoc(src: str, settings: OptimizerSettings) -> Tuple[str, int, str]:
    if settings.level < 5 or not settings.allow_float_reassoc:
        return src, 0, ""
    total = 0
    for _ in range(16):
        analysis = _analysis(src)
        applied = False
        for fn in analysis.fns:
            body = src[fn.body_start:fn.body_end]
            # Dot product over zip.
            m = re.search(
                r"(?m)^(?P<indent>[ ]*)for \(&(?P<x>[A-Za-z_]\w*), "
                r"&(?P<y>[A-Za-z_]\w*)\) in (?P<a>[A-Za-z_]\w*)\.iter\(\)"
                r"\.zip\((?P<b>[A-Za-z_]\w*)\.iter\(\)\) \{\n"
                r"[ ]*(?P<acc>[A-Za-z_]\w*) = \(\6 \+ \(\2 \* \3\)\);\n"
                r"[ ]*\}\n", body)
            if m and fn.decl_types.get(m.group("acc")) == "f64":
                indent, acc = m.group("indent"), m.group("acc")
                a, b = m.group("a"), m.group("b")
                replacement = (
                    f"{indent}// Level 5 (permission granted): float "
                    f"reassociation into 4 partial sums.\n"
                    f"{indent}let mut __partial0 = {acc};\n"
                    f"{indent}let mut __partial1 = 0.0f64;\n"
                    f"{indent}let mut __partial2 = 0.0f64;\n"
                    f"{indent}let mut __partial3 = 0.0f64;\n"
                    f"{indent}for (__chunk_a, __chunk_b) in {a}.chunks_exact(4)"
                    f".zip({b}.chunks_exact(4)) {{\n"
                    f"{indent}    __partial0 += __chunk_a[0] * __chunk_b[0];\n"
                    f"{indent}    __partial1 += __chunk_a[1] * __chunk_b[1];\n"
                    f"{indent}    __partial2 += __chunk_a[2] * __chunk_b[2];\n"
                    f"{indent}    __partial3 += __chunk_a[3] * __chunk_b[3];\n"
                    f"{indent}}}\n"
                    f"{indent}for (&__x, &__y) in {a}.chunks_exact(4).remainder()"
                    f".iter().zip({b}.chunks_exact(4).remainder().iter()) {{\n"
                    f"{indent}    __partial0 += __x * __y;\n"
                    f"{indent}}}\n"
                    f"{indent}{acc} = (__partial0 + __partial1) "
                    f"+ (__partial2 + __partial3);\n")
                # Remainder zip is only correct when b is at least as
                # long as a; the zip guard from iterator_zip guarantees
                # that when present.  Require it.
                if f"if {b}.len() < {a}.len()" not in body:
                    continue
                new_body = body[:m.start()] + replacement + body[m.end():]
                src = src[:fn.body_start] + new_body + src[fn.body_end:]
                total += 1
                applied = True
                break
            # Plain float sum over an iterator.
            m = re.search(
                r"(?m)^(?P<indent>[ ]*)for &(?P<x>[A-Za-z_]\w*) in "
                r"(?P<a>[A-Za-z_]\w*)\.iter\(\) \{\n"
                r"[ ]*(?P<acc>[A-Za-z_]\w*) = \(\4 \+ \2\);\n"
                r"[ ]*\}\n", body)
            if m and fn.decl_types.get(m.group("acc")) == "f64":
                indent, acc, a = m.group("indent"), m.group("acc"), m.group("a")
                replacement = (
                    f"{indent}// Level 5 (permission granted): float "
                    f"reassociation into 4 partial sums.\n"
                    f"{indent}let mut __partial0 = {acc};\n"
                    f"{indent}let mut __partial1 = 0.0f64;\n"
                    f"{indent}let mut __partial2 = 0.0f64;\n"
                    f"{indent}let mut __partial3 = 0.0f64;\n"
                    f"{indent}for __chunk in {a}.chunks_exact(4) {{\n"
                    f"{indent}    __partial0 += __chunk[0];\n"
                    f"{indent}    __partial1 += __chunk[1];\n"
                    f"{indent}    __partial2 += __chunk[2];\n"
                    f"{indent}    __partial3 += __chunk[3];\n"
                    f"{indent}}}\n"
                    f"{indent}for &__x in {a}.chunks_exact(4).remainder() {{\n"
                    f"{indent}    __partial0 += __x;\n"
                    f"{indent}}}\n"
                    f"{indent}{acc} = (__partial0 + __partial1) "
                    f"+ (__partial2 + __partial3);\n")
                new_body = body[:m.start()] + replacement + body[m.end():]
                src = src[:fn.body_start] + new_body + src[fn.body_end:]
                total += 1
                applied = True
                break
        if not applied:
            break
    if not total:
        return src, 0, ""
    return src, total, ("float reduction reassociated into 4 partial sums "
                        "(level 5, explicit permission; results may differ "
                        "in last ulps from CPython order)")


def _t_approx_math(src: str, settings: OptimizerSettings) -> Tuple[str, int, str]:
    if settings.level < 5 or not settings.allow_approx_math:
        return src, 0, ""
    total = 0
    analysis = _analysis(src)
    for fn in analysis.fns:
        body = src[fn.body_start:fn.body_end]
        new = body
        # 1/sqrt(x) -> f32 reciprocal sqrt (approx, ~1e-7 relative).
        new, n = re.subn(
            r"div_f\(1\.0f64, \(\{ let \w+: f64 = ([^;]+); "
            r"mc\(.+?\)\? \}\) as f64\)\?",
            r"((\1 as f32).sqrt().recip() as f64)", new)
        total += n
        new, n = re.subn(
            r"div_f\(1\.0f64, \(([^()]+)\)\.sqrt\(\)\)\?",
            r"((\1 as f32).sqrt().recip() as f64)", new)
        total += n
        new, n = re.subn(
            r"\(1\.0f64 / \(([^()]+)\)\.sqrt\(\)\)",
            r"((\1 as f32).sqrt().recip() as f64)", new)
        total += n
        # pow_f(x, 0.5) -> sqrt(x) (differs in last ulp from powf).
        new, n = re.subn(r"pow_f\(([^,]+), 0\.5f64\)\?",
                         r"((\1).sqrt())", new)
        total += n
        if new != body:
            src = src[:fn.body_start] + new + src[fn.body_end:]
            analysis = _analysis(src)
    if not total:
        return src, 0, ""
    return src, total, ("approximate math: f32 reciprocal-sqrt / pow-to-sqrt "
                        "(level 5, explicit permission)")


_RUST_KEYWORDS = {
    "as", "break", "const", "continue", "crate", "else", "enum", "extern",
    "false", "fn", "for", "if", "impl", "in", "let", "loop", "match", "mod",
    "move", "mut", "pub", "ref", "return", "self", "Self", "static",
    "struct", "super", "trait", "true", "type", "unsafe", "use", "where",
    "while", "async", "await", "dyn",
}


def _t_readable_names(src: str) -> Tuple[str, int, str]:
    """Final polish: cp_<name>_<n> -> <name>, generated temps -> words.

    Runs last because earlier analysis keys user functions by the cp_
    prefix."""
    total = 0
    analysis = _analysis(src)
    # Function names first (global).
    taken = set(_idents(src))
    for fn in analysis.fns:
        m = re.fullmatch(r"cp_(.+)_\d+", fn.name)
        if not m:
            continue
        base = m.group(1)
        if base in _RUST_KEYWORDS:
            base = base + "_fn"
        name, suffix = base, 2
        while name in taken and name != fn.name:
            name = f"{base}_{suffix}"
            suffix += 1
        if name != fn.name:
            src = re.sub(rf"\b{re.escape(fn.name)}\b", name, src)
            taken.add(name)
            total += 1
    # Temp names inside each user function (now renamed; find by body
    # search for the new names is fragile, so re-derive spans from the
    # renamed source by matching fn definitions that return R<...>).
    temp_rules = [
        (r"__opt_item", lambda m: "item"),
        (r"__opt_([A-Za-z_]\w*)", lambda m: m.group(1) + "_item"),
        (r"__e\d+", lambda m: "end"),
        (r"__s\d+", lambda m: "step"),
        (r"__dn\d+", lambda m: "done"),
        (r"__w\d+", lambda m: "slice"),
        (r"__k\d+", lambda m: "index"),
        (r"__i\d+", lambda m: "index"),
        (r"__v\d+", lambda m: "value"),
        (r"__t\d+", lambda m: "temp"),
        (r"__res\d+", lambda m: "result"),
        (r"__flow\d+", lambda m: "flow"),
        (r"__excmsg", lambda m: "exception_message"),
        (r"__exc\d+", lambda m: "exception_code"),
        (r"__ret\d+", lambda m: "return_value"),
        (r"__yielded", lambda m: "yielded"),
        (r"__cse(\d+)", lambda m: "shared_" + m.group(1)),
        (r"__series_([A-Za-z_]\w*)", lambda m: "series_" + m.group(1)),
        (r"__partial(\d+)", lambda m: "partial_" + m.group(1)),
        (r"__chunk_([A-Za-z_]\w*)", lambda m: "chunk_" + m.group(1)),
        (r"__chunk", lambda m: "chunk"),
        (r"__pos", lambda m: "position"),
        (r"__item", lambda m: "item"),
        (r"__x", lambda m: "x_value"),
        (r"__y", lambda m: "y_value"),
        (r"__f", lambda m: "square_sum_to"),
        (r"__m", lambda m: "m"),
        (r"__hi", lambda m: "hi"),
        (r"__lo", lambda m: "lo"),
        (r"__sum_i", lambda m: "sum_of_indices"),
        (r"__sum", lambda m: "series_sum"),
        (r"__count", lambda m: "count"),
        (r"__d", lambda m: "depth"),
        (r"__([A-Za-z_]\w*)", lambda m: m.group(1)),
    ]
    # Rename temps per function body to avoid collisions across scopes.
    for item in _split_items(src):
        if item.kind != "fn" or item.name in ("cp_entry",) \
                or item.name.startswith("cp_free_"):
            continue
        if "-> R<" not in item.text:
            continue  # prelude helper: leave its internals alone
        text = item.text
        used = set(_idents(text))
        mapping: Dict[str, str] = {}
        for temp in sorted(set(re.findall(r"__[A-Za-z_]\w*", text))):
            for pat, make in temp_rules:
                m = re.fullmatch(pat, temp)
                if m:
                    base = make(m)
                    break
            else:
                base = temp[2:]
            if base in _RUST_KEYWORDS:
                base += "_value"
            name, suffix = base, 2
            while name in used and mapping.get(temp) != name:
                name = f"{base}_{suffix}"
                suffix += 1
            mapping[temp] = name
            used.add(name)
        if mapping:
            new_text = re.sub(r"__[A-Za-z_]\w*",
                              lambda m: mapping.get(m.group(0), m.group(0)),
                              text)
            if new_text != text:
                src = src[:item.start] + new_text + src[item.end:]
                total += len(mapping)
                # Item offsets shifted; restart with fresh splitting.
                return _t_readable_names_continue(src, total)
    if not total:
        return src, 0, ""
    return src, total, "generated names replaced with meaningful names"


def _t_readable_names_continue(src: str, already: int) -> Tuple[str, int, str]:
    # Function names are already renamed; only temps remain.  Re-run the
    # temp pass by treating the source as-is (fn rename finds no cp_).
    src2, n, _ = _t_readable_names(src)
    return src2, already + n, "generated names replaced with meaningful names"


_TRANSFORMS.update({
    "dce": _t_dce,
    "cse_hoisting": _t_cse_hoisting,
    "readonly_slice": _t_readonly_slice,
    "algorithm_substitution": _t_algorithm_substitution,
    "float_reassoc": _t_float_reassoc,
    "approx_math": _t_approx_math,
    "readable_names": _t_readable_names,
})
_DEFAULT_ORDER = [
    "dead_prelude", "char_scalarize", "alloc_elision", "loop_idiom",
    "algorithm_substitution",
    "iterator_zip", "bounds_elision", "floor_div_mod_native",
    "overflow_elision", "float_div_native", "type_narrowing",
    "readonly_slice", "cse_hoisting", "const_propagation", "dce",
    "depth_param_elision", "inline_helpers", "float_reassoc",
    "approx_math",
]
# readable_names is applied as a final polish, not searched.

LEVEL_TRANSFORMS: Dict[int, List[str]] = {
    0: [],
    1: ["dead_prelude", "const_propagation", "dce",
        "depth_param_elision", "inline_helpers", "readable_names"],
    2: ["dead_prelude", "loop_idiom", "floor_div_mod_native",
        "float_div_native", "const_propagation", "dce",
        "depth_param_elision", "inline_helpers", "readable_names"],
    3: ["dead_prelude", "loop_idiom", "iterator_zip", "bounds_elision",
        "floor_div_mod_native", "overflow_elision", "float_div_native",
        "type_narrowing", "char_scalarize", "alloc_elision",
        "readonly_slice", "cse_hoisting",
        "const_propagation", "dce", "depth_param_elision",
        "inline_helpers", "readable_names"],
    4: list(_DEFAULT_ORDER) + ["readable_names"],
    5: list(_DEFAULT_ORDER) + ["readable_names"],
}
_SETTINGS_TRANSFORMS = {"float_reassoc", "approx_math"}


# ---------------------------------------------------------------------------
# Standalone Rust export: copperhead optimize simulation.py --level 5
# --export-rust  ->  optimized/{simulation.rs, Cargo.toml,
# optimization-report.json, benchmark-results.json, equivalence-tests.rs,
# README.md}
# ---------------------------------------------------------------------------

def _annotation_sample(ann) -> Tuple[object, str]:
    """(sample value, copperhead argtype) for a parameter annotation."""
    import ast as _ast
    if ann is None:
        return 3, "int"
    text = _ast.unparse(ann).replace(" ", "")
    table = {
        "int": (3, "int"), "float": (1.5, "float"), "bool": (True, "bool"),
        "str": ("banana", "str"),
        "list[int]": ([1, 2, 3], "list[int]"),
        "list[float]": ([1.0, 2.0, 3.0], "list[float]"),
        "list[str]": (["a", "bb"], "list[str]"),
        "dict[int,int]": ({1: 2, 3: 4}, "dict[int,int]"),
        "dict[str,int]": ({"a": 1}, "dict[str,int]"),
        "dict[int,float]": ({1: 1.5}, "dict[int,float]"),
        "dict[str,float]": ({"a": 1.5}, "dict[str,float]"),
    }
    return table.get(text, (3, "int"))


def _is_literal_expr(node, known_names) -> bool:
    """Literal-only expression: safe to evaluate at export load time
    without running user code (no calls, no attribute access beyond
    math constants, no names except earlier literal constants)."""
    import ast as _ast
    if type(node) is _ast.Constant:
        return node.value is None or _type_is(node.value, bool, int, float, str, bytes)
    if _type_is(node, _ast.Tuple, _ast.List, _ast.Set):
        return all(_is_literal_expr(e, known_names) for e in node.elts)
    if type(node) is _ast.Dict:
        return all(k is not None and _is_literal_expr(k, known_names)
                   and _is_literal_expr(v, known_names)
                   for k, v in zip(node.keys, node.values))
    if type(node) is _ast.UnaryOp:
        return _is_literal_expr(node.operand, known_names)
    if type(node) is _ast.BinOp:
        return (_is_literal_expr(node.left, known_names)
                and _is_literal_expr(node.right, known_names))
    if type(node) is _ast.Name:
        return node.id in known_names
    if type(node) is _ast.Attribute:
        return (type(node.value) is _ast.Name
                and node.value.id == "math"
                and _str_one_of(node.attr, ("pi", "e", "tau")))
    return False


def _load_export_functions(py_path: str):
    """Extract functions/literal constants/math imports from a Python
    file and exec only those.  Module-level application code does not
    run: non-literal assignments are skipped with a warning, and
    function defaults/annotations are stripped before exec so merely
    loading the file cannot invoke user code.  (Export later calls
    the exported functions themselves for equivalence/benchmarks --
    that is the explicit purpose of the export command.)"""
    import ast as _ast
    with open(py_path, encoding="utf-8") as f:
        source = f.read()
    tree = _ast.parse(source, filename=py_path)
    kept, decorated, warnings = [], [], []
    literal_names = set()
    saved_annotations = {}
    for node in tree.body:
        if type(node) is _ast.Import and all(
                a.name == "math" for a in node.names):
            kept.append(node)
        elif type(node) is _ast.ImportFrom and node.module == "math":
            kept.append(node)
        elif _type_is(node, _ast.Assign, _ast.AnnAssign):
            targets = node.targets if type(
                node) is _ast.Assign else [node.target]
            names = [t.id for t in targets
                     if type(t) is _ast.Name]
            if node.value is not None and len(names) == len(targets) \
                    and _is_literal_expr(node.value, literal_names):
                kept.append(node)  # literal constants (inlined)
                literal_names.update(names)
            else:
                warnings.append(
                    f"skipped non-literal module assignment at line "
                    f"{getattr(node, 'lineno', '?')} (not evaluated)")
        elif type(node) is _ast.FunctionDef:
            dec_names = [_ast.unparse(d) for d in node.decorator_list]
            if any(d.startswith(("cp.jit", "cp.compile", "copperhead.jit",
                                 "copperhead.compile")) for d in dec_names):
                decorated.append(node.name)
            node.decorator_list = []
            saved_annotations[node.name] = {
                a.arg: a.annotation
                for a in node.args.posonlyargs + node.args.args}
            # Defaults/annotations would evaluate at def time; the
            # exporter reads them from the AST, so strip for exec.
            node.args.defaults = []
            node.args.kw_defaults = [None] * len(node.args.kw_defaults)
            for arg in (node.args.posonlyargs + node.args.args
                        + node.args.kwonlyargs):
                arg.annotation = None
            if node.args.vararg is not None:
                node.args.vararg.annotation = None
            if node.args.kwarg is not None:
                node.args.kwarg.annotation = None
            node.returns = None
            kept.append(node)
        else:
            warnings.append(
                f"skipped module-level {type(node).__name__} at line "
                f"{getattr(node, 'lineno', '?')} (not exported)")
    module = _ast.Module(body=kept, type_ignores=[])
    _ast.fix_missing_locations(module)
    import copperhead as _cp
    namespace = {"__name__": "__copperhead_export__", "cp": _cp,
                 "copperhead": _cp}
    exec(compile(module, py_path, "exec"), namespace)  # noqa: S102
    names = decorated or [n.name for n in kept
                          if type(n) is _ast.FunctionDef]
    functions = []
    for name in names:
        fn = namespace.get(name)
        if fn is None:
            continue
        tree_fn = next(n for n in kept
                       if type(n) is _ast.FunctionDef and n.name == name)
        params = [a.arg for a in tree_fn.args.posonlyargs + tree_fn.args.args]
        anns = saved_annotations.get(name, {})
        samples, argtypes = [], []
        for param in params:
            sample, argtype = _annotation_sample(anns.get(param))
            samples.append(sample)
            argtypes.append(argtype)
        functions.append({
            "name": name, "py_func": fn, "params": params,
            "samples": samples, "argtypes": tuple(argtypes),
            "annotated": all(anns.get(p) is not None for p in params),
        })
    return functions, warnings


def _rust_literal(value, rust_type: str) -> Optional[str]:
    if rust_type == "i64":
        return f"{value}i64"
    if rust_type == "f64":
        return f"{value!r}f64"
    if rust_type == "bool":
        return "true" if value else "false"
    if rust_type in ("&[i64]", "&[f64]", "&[u32]"):
        elem = rust_type[2:-1]
        if type(value) is str:
            items = [f"{ord(c)}u32" for c in value]
        else:
            items = [_rust_literal(v, elem) for v in value]
        return "&[" + ", ".join(items) + "]"
    if rust_type in ("Vec<i64>", "Vec<f64>", "Vec<u32>", "Vec<bool>"):
        elem = rust_type[4:-1]
        if type(value) is str:
            items = [f"{ord(c)}u32" for c in value]
        else:
            items = [_rust_literal(v, elem) for v in value]
        return "vec![" + ", ".join(items) + "]"
    return None


def _equivalence_cases(fn_info) -> List[Tuple]:
    pools = {
        "int": [0, 1, 2, 3, 10, -1, -7, 100],
        "float": [0.0, 1.5, -2.5, 10.0],
        "bool": [True, False],
        "str": ["", "a", "banana", "Hello"],
        "list[int]": [[1], [1, 2, 3], [-5, 0, 5], [7, 7, 7]],
        "list[float]": [[1.0], [1.0, 2.0, 3.0], [-1.5, 0.5]],
        "list[str]": [["a"], ["a", "bb"]],
    }
    argtypes = fn_info["argtypes"]
    if not argtypes:
        return [()]
    if any(t not in pools for t in argtypes):
        return [tuple(fn_info["samples"])]
    if len(argtypes) == 1:
        return [(v,) for v in pools[argtypes[0]]]
    cases = []
    size = max(len(pools[t]) for t in argtypes)
    for i in range(size):
        cases.append(tuple(pools[t][i % len(pools[t])] for t in argtypes))
    cases.append(tuple(fn_info["samples"]))
    return cases


def export_project(py_path: str, out_dir: str, level: int = 5,
                   allow_float_reassoc: bool = False,
                   allow_approx_math: bool = False,
                   verify: bool = True, benchmark: bool = True) -> dict:
    """Export optimized standalone Rust for the functions in py_path.

    Writes simulation.rs / Cargo.toml / optimization-report.json /
    benchmark-results.json / equivalence-tests.rs / README.md into
    out_dir (file stem follows the input), optionally runs
    ``cargo test`` there, and returns the report dict."""
    import copy as _copy
    import json as _json
    import os as _os
    import subprocess as _subprocess
    import time as _time

    from .jit import _build_rust, jit as _jit

    stem = _os.path.splitext(_os.path.basename(py_path))[0]
    package = re.sub(r"[^A-Za-z0-9_]", "_", stem)
    functions, warnings = _load_export_functions(py_path)
    if not functions:
        raise ValueError(f"no exportable functions found in {py_path}")
    settings = OptimizerSettings(
        level=level, allow_float_reassoc=allow_float_reassoc,
        allow_approx_math=allow_approx_math)

    merged_items: List[str] = []
    seen_items = set()
    report_functions = []
    test_blocks: List[str] = []
    benchmarks = []

    for info in functions:
        jf = _jit(info["py_func"])
        src, root, _crate = _build_rust(jf, info["argtypes"])
        result = optimize_source(src, settings)
        # Merge items, dropping the ctypes entry/free functions and
        # deduplicating shared helpers across functions.
        fn_signature = None
        for item in _split_items(result.source):
            if item.name == "cp_entry" or item.name.startswith("cp_free_"):
                continue
            if item.text.strip().startswith("#!["):
                continue  # one inner attribute is emitted in the header
            if "Optimized by copperhead forward optimizer" in item.text:
                continue  # per-function header; report carries the detail
            key = (item.kind, item.name, item.text.strip()[:80])
            if item.name and (item.kind, item.name) in seen_items:
                continue
            if item.name:
                seen_items.add((item.kind, item.name))
            text = item.text
            if item.kind in ("fn", "struct", "type") and "pub " not in text:
                text = re.sub(r"(?m)^(\#\[inline\(always\)\]\n)?(fn |struct |type )",
                              r"\1pub \2", text, count=1)
            merged_items.append(text)
            if item.kind == "fn" and item.name.startswith(info["name"]):
                sig_m = re.search(r"pub fn \w+\(([^)]*)\) -> ([^{]+)\{", text)
                if sig_m:
                    fn_signature = (item.name, sig_m.group(1), sig_m.group(2).strip())
        report_functions.append({
            "name": info["name"],
            "params": info["params"],
            "argtypes": list(info["argtypes"]),
            "annotated": info["annotated"],
            "return_type": root.ret,
            "before": vars(result.before),
            "after": vars(result.after),
            "transforms": [{"name": r.name, "count": r.count,
                            "justification": r.justification}
                           for r in result.transforms],
        })
        # Equivalence tests from CPython-computed expected values.
        if fn_signature is not None:
            rust_name, params_text, _ret = fn_signature
            param_types = []
            for part in _split_top(params_text):
                pm = re.match(r"\s*(?:mut\s+)?\w+\s*:\s*(.+?)\s*$", part, re.S)
                param_types.append(pm.group(1) if pm else "")
            # Drop a trailing depth parameter if present.
            if param_types and param_types[-1] == "u32" and \
                    len(param_types) > len(info["params"]):
                param_types = param_types[:-1]
                depth_arg = ", 0"
            else:
                depth_arg = ""
            lines = [f"#[test]\nfn equivalence_{info['name']}() {{"]
            for case in _equivalence_cases(info):
                args_copy = _copy.deepcopy(list(case))
                try:
                    expected = info["py_func"](*_copy.deepcopy(list(case)))
                    expected_err = None
                except Exception as e:  # noqa: BLE001
                    expected, expected_err = None, type(e).__name__
                bindings, call_args, ok = [], [], True
                for i, (value, rust_type) in enumerate(
                        zip(case, param_types)):
                    if rust_type.startswith("&mut Vec<"):
                        lit = _rust_literal(value, rust_type[5:])
                        if lit is None:
                            ok = False
                            break
                        bindings.append(f"    let mut arg{i} = {lit};")
                        call_args.append(f"&mut arg{i}")
                    else:
                        lit = _rust_literal(value, rust_type)
                        if lit is None:
                            ok = False
                            break
                        call_args.append(lit)
                if not ok:
                    continue
                lines.extend(bindings)
                call = f"{package}::{rust_name}({', '.join(call_args)}{depth_arg})"
                if expected_err is not None:
                    lines.append(f"    assert!({call}.is_err(), "
                                 f"\"expected {expected_err}\");")
                elif type(expected) is float:
                    import struct as _struct
                    bits = _struct.unpack("<Q", _struct.pack("<d", expected))[0]
                    lines.append(
                        f"    assert_eq!({call}.map(|v| v.to_bits()), "
                        f"Ok({bits}u64));")
                elif type(expected) is bool:
                    lines.append(f"    assert_eq!({call}, "
                                 f"Ok({'true' if expected else 'false'}));")
                elif type(expected) is int:
                    lines.append(f"    assert_eq!({call}, Ok({expected}i64));")
                elif type(expected) is list and all(
                        type(v) is int and not type(v) is bool
                        for v in expected):
                    lit = _rust_literal(expected, "Vec<i64>")
                    lines.append(f"    assert_eq!({call}, Ok({lit}));")
                elif type(expected) is list and all(
                        type(v) is float for v in expected):
                    lit = _rust_literal(expected, "Vec<f64>")
                    lines.append(f"    assert_eq!({call}, Ok({lit}));")
                elif type(expected) is str:
                    lit = _rust_literal(expected, "Vec<u32>")
                    lines.append(f"    assert_eq!({call}, Ok({lit}));")
                elif expected is None:
                    lines.append(f"    assert_eq!({call}, Ok(()));")
                else:
                    lines.append(f"    assert!({call}.is_ok());")
                # Mutated container check.
                for i, (value, rust_type) in enumerate(
                        zip(case, param_types)):
                    if rust_type.startswith("&mut Vec<") and \
                            type(args_copy[i]) is list:
                        # args_copy was not passed to Python; recompute
                        # mutation by running Python on a fresh copy.
                        probe = _copy.deepcopy(list(case))
                        try:
                            info["py_func"](*probe)
                        except Exception:
                            continue
                        lit = _rust_literal(probe[i], rust_type[5:])
                        if lit is not None:
                            lines.append(f"    assert_eq!(arg{i}, {lit});")
            lines.append("}")
            test_blocks.append("\n".join(lines))
        # Benchmark: Python vs plain JIT vs optimized JIT, same args.
        if benchmark:
            bench_args = []
            for sample, argtype in zip(info["samples"], info["argtypes"]):
                if argtype == "int":
                    bench_args.append(1000)
                elif argtype == "list[int]":
                    bench_args.append(list(range(1000)))
                elif argtype == "list[float]":
                    bench_args.append([float(i) for i in range(1000)])
                else:
                    bench_args.append(_copy.deepcopy(sample))
            try:
                info["py_func"](*_copy.deepcopy(bench_args))
            except Exception:
                bench_args = _copy.deepcopy(info["samples"])

            def _time_calls(fn, args):
                fn(*_copy.deepcopy(args))  # warm up / compile
                calls = 1
                while True:
                    start = _time.perf_counter()
                    for _ in range(calls):
                        fn(*_copy.deepcopy(args))
                    elapsed = _time.perf_counter() - start
                    if elapsed >= 0.05 or calls >= 1_000_000:
                        return elapsed / calls, calls
                    calls *= 4

            plain = _jit(info["py_func"])
            optimized = _jit(info["py_func"], optimize=level,
                             allow_float_reassoc=allow_float_reassoc,
                             allow_approx_math=allow_approx_math)
            entry = {"name": info["name"], "args": repr(bench_args)[:120]}
            for label, fn in (("python", info["py_func"]),
                              ("copperhead_plain", plain),
                              ("copperhead_optimized", optimized)):
                try:
                    per_call, calls = _time_calls(fn, bench_args)
                    entry[label] = {"seconds_per_call": per_call,
                                    "calls_timed": calls}
                except Exception as e:  # noqa: BLE001
                    entry[label] = {"error": f"{type(e).__name__}: {e}"}
            if "seconds_per_call" in entry.get("python", {}) and \
                    "seconds_per_call" in entry.get("copperhead_optimized", {}):
                entry["optimized_speedup_vs_python"] = (
                    entry["python"]["seconds_per_call"]
                    / entry["copperhead_optimized"]["seconds_per_call"])
            benchmarks.append(entry)

    header = (
        f"//! Optimized Rust exported from `{stem}.py` by Copperhead's\n"
        f"//! forward optimizer (level {level}"
        + (", float reassociation permitted" if allow_float_reassoc else "")
        + (", approximate math permitted" if allow_approx_math else "")
        + ").\n"
        "//! Standalone: no Copperhead or Python needed.\n"
        "//!\n"
        "//! Functions return `Result<T, i32>`; the error code mirrors\n"
        "//! the CPython exception the original would raise (1 overflow,\n"
        "//! 2 ValueError, 3 ZeroDivisionError, 4 IndexError,\n"
        "//! 5 RecursionError, 6 KeyError, 10 fallback).  Under the JIT\n"
        "//! those codes re-run the call in CPython for the exact result;\n"
        "//! standalone callers should handle them as errors.\n"
        "//! Strings cross as `Vec<u32>` code points, matching CPython\n"
        "//! string indexing exactly.\n"
        "#![allow(unused, non_snake_case, unused_mut, unused_parens, "
        "unused_assignments, unused_variables, dead_code, "
        "unreachable_code, overflowing_literals)]\n\n")
    rust_source = header + "".join(
        item if item.endswith("\n") else item + "\n"
        for item in merged_items)
    # Format with rustfmt when available (readable Rust is the product).
    formatted = _rustfmt(rust_source)
    if formatted is not None:
        rust_source = formatted

    _os.makedirs(out_dir, exist_ok=True)
    files = {
        f"{stem}.rs": rust_source,
        "Cargo.toml": (
            f"[package]\nname = \"{package}\"\nversion = \"0.1.0\"\n"
            f"edition = \"2021\"\n\n[lib]\npath = \"{stem}.rs\"\n\n"
            f"[[test]]\nname = \"equivalence-tests\"\n"
            f"path = \"equivalence-tests.rs\"\n\n"
            f"[profile.release]\nopt-level = 3\n"),
        "equivalence-tests.rs": (
            "// Equivalence tests: expected values computed by CPython\n"
            "// from the original Python functions.\n\n"
            + "\n\n".join(test_blocks) + "\n"),
    }
    report = {
        "source": py_path, "level": level,
        "allow_float_reassoc": allow_float_reassoc,
        "allow_approx_math": allow_approx_math,
        "optimizer_version": OPTIMIZER_VERSION,
        "settings_fingerprint": settings.fingerprint(),
        "functions": report_functions,
        "warnings": warnings,
        "verified": None,
    }
    files["optimization-report.json"] = _json.dumps(report, indent=2) + "\n"
    files["benchmark-results.json"] = _json.dumps(
        {"method": "best adaptive timing, same arguments for Python, "
                   "plain Copperhead JIT and optimized JIT; compile time "
                   "excluded (warm-up call first)",
         "results": benchmarks}, indent=2) + "\n"
    files["README.md"] = _export_readme(stem, package, level, report,
                                        benchmarks)
    for name, content in files.items():
        with open(_os.path.join(out_dir, name), "w", encoding="utf-8") as f:
            f.write(content)
    if verify:
        cargo = _shutil_which("cargo")
        if cargo is None:
            # rustc-only fallback: compile the library as an rlib and
            # the equivalence tests against it, no Cargo needed.
            rustc = _shutil_which("rustc")
            if rustc is None:
                report["verified"] = {"cargo_test": "cargo not found",
                                      "rustc_test": "rustc not found"}
            else:
                lib = _os.path.join(out_dir, f"lib{package}.rlib")
                exe = _os.path.join(out_dir, "equivalence-test")
                steps = [
                    [rustc, "--edition=2021", "--crate-name", package,
                     "--crate-type", "rlib",
                     _os.path.join(out_dir, f"{stem}.rs"), "-o", lib],
                    [rustc, "--edition=2021", "--test",
                     _os.path.join(out_dir, "equivalence-tests.rs"),
                     "--extern", f"{package}={lib}", "-o", exe],
                    [exe],
                ]
                rc, out_tail, err_tail = 0, "", ""
                for cmd in steps:
                    proc = _subprocess.run(cmd, capture_output=True,
                                           text=True, timeout=900)
                    rc = proc.returncode
                    out_tail, err_tail = proc.stdout[-2000:], proc.stderr[-2000:]
                    if rc != 0:
                        break
                report["verified"] = {
                    "cargo_test": "cargo not found; rustc fallback",
                    "rustc_test_returncode": rc,
                    "stdout_tail": out_tail,
                    "stderr_tail": err_tail,
                }
        else:
            proc = _subprocess.run(
                [cargo, "test", "--quiet"], cwd=out_dir,
                capture_output=True, text=True, timeout=900)
            report["verified"] = {
                "cargo_test_returncode": proc.returncode,
                "stdout_tail": proc.stdout[-2000:],
                "stderr_tail": proc.stderr[-2000:],
            }
        with open(_os.path.join(out_dir, "optimization-report.json"),
                  "w", encoding="utf-8") as f:
            f.write(_json.dumps(report, indent=2) + "\n")
    return report


def _shutil_which(name: str) -> Optional[str]:
    import os as _os
    import shutil as _shutil
    found = _shutil.which(name)
    if found:
        return found
    for suffix in ("", ".exe"):
        cand = _os.path.join(_os.path.expanduser("~"), ".cargo", "bin",
                             name + suffix)
        if _os.path.exists(cand):
            return cand
    return None


def _rustfmt(source: str) -> Optional[str]:
    import subprocess as _subprocess
    rustfmt = _shutil_which("rustfmt")
    if rustfmt is None:
        return None
    try:
        proc = _subprocess.run(
            [rustfmt, "--edition", "2021"], input=source,
            capture_output=True, text=True, timeout=60)
    except Exception:
        return None
    return proc.stdout if proc.returncode == 0 and proc.stdout else None


def _export_readme(stem: str, package: str, level: int, report: dict,
                   benchmarks: list) -> str:
    lines = [
        f"# {stem} — optimized Rust export",
        "",
        f"Generated by Copperhead's forward optimizer at level {level} "
        f"from `{stem}.py`. Standalone: build and test with Cargo, no "
        "Python or Copperhead needed.",
        "",
        "```sh",
        "cargo test          # equivalence tests vs CPython expected values",
        "cargo build --release",
        "```",
        "",
        "## Functions",
        "",
    ]
    for fn in report["functions"]:
        transforms = ", ".join(
            f"{t['name']}x{t['count']}" for t in fn["transforms"]) or "none"
        lines.append(
            f"- `{fn['name']}({', '.join(fn['params'])})` — "
            f"{fn['before']['lines']} -> {fn['after']['lines']} lines of "
            f"Rust; transforms: {transforms}")
    lines += [
        "",
        "Functions return `Result<T, i32>`; error codes mirror the "
        "CPython exception (1 overflow, 2 ValueError, "
        "3 ZeroDivisionError, 4 IndexError, 5 RecursionError, "
        "6 KeyError, 10 fallback). Strings are `Vec<u32>` code points.",
        "",
        "## Benchmarks",
        "",
        "See `benchmark-results.json` (Python vs plain Copperhead JIT vs "
        "optimized, same arguments, compile time excluded).",
        "",
    ]
    for bench in benchmarks:
        if "optimized_speedup_vs_python" in bench:
            lines.append(
                f"- `{bench['name']}`: optimized is "
                f"{bench['optimized_speedup_vs_python']:.1f}x the Python "
                "speed on the benchmark arguments.")
    lines += [
        "",
        "## Verification",
        "",
        "`equivalence-tests.rs` asserts CPython-computed expected values "
        "(including error cases) against the exported Rust. "
        "`optimization-report.json` records every transformation and its "
        "justification. Strict levels (0-4, and 5 without permissions) "
        "preserve exact CPython semantics; level-5 float reassociation / "
        "approximate math require explicit permission flags.",
        "",
    ]
    return "\n".join(lines)
