"""
Copperhead JIT: decorate a Python function, get a native Rust implementation.

    import copperhead as cp

    @cp.jit
    def fib(n):
        if n < 2:
            return n
        return fib(n - 1) + fib(n - 2)

    fib(35)          # first call compiles to Rust (cached on disk), then runs natively

How it works
------------
* On the first call the function is *specialised* on the runtime types of its
  arguments (int / float / bool / list[int] / list[float] / array / numpy 1-D).
* The function body is translated to Rust with **Python semantics** (floor
  division, negative indexing, overflow-checked integer arithmetic, ...).
* The Rust is built with ``rustc`` into a shared library (cached by content hash)
  and called through ``ctypes``.  ``ctypes`` releases the GIL during the call, so
  compiled functions can run truly in parallel on threads.
* Correctness first: any construct the translator cannot reproduce *exactly*
  makes the function fall back to plain Python (one warning, with the reason).
  Anything that goes wrong at run time in native code (integer overflow, zero
  division, bad index, domain errors, ...) re-runs the call in Python so the
  genuine Python result / exception is produced.  Compiled functions must
  therefore be pure (no printing, no I/O, no mutating of their arguments) -
  the translator rejects anything else.
"""

from __future__ import annotations

import array
import ast
import ctypes
import functools
import hashlib
import inspect
import math as _math
import os
import shutil
import subprocess
import sys
import tempfile
import time
import textwrap
import types
import threading
import warnings
from typing import Any, Callable, Dict, List, Optional, Tuple

from .trust import (alias_analysis as _alias_analysis,
                    classify as _trust_classify, element_type_ids,
                    homogeneous_exact,
                    identity_risk_for_args as _identity_risk,
                    is_exact, is_ndarray as _trust_is_ndarray,
                    object_provenance as _return_provenance,
                    type_tag as _type_tag)

__all__ = [
    "jit", "JitFunction", "CopperheadWarning", "Unsupported", "BuildError",
    "rust_available", "clear_cache", "cache_dir",
]

INT, FLOAT, BOOL, LINT, LFLT = "int", "float", "bool", "list[int]", "list[float]"
STR = "str"      # Vec<u32> of code points
CHAR = "char"    # one code point, u32; a 1-char str in Python terms
LSTR = "list[str]"
BYTES = "bytes"
NONE = "none"
RS = {INT: "i64", FLOAT: "f64", BOOL: "bool", LINT: "Vec<i64>", LFLT: "Vec<f64>",
      STR: "Vec<u32>", CHAR: "u32", LSTR: "Vec<Vec<u32>>", BYTES: "Vec<u8>", NONE: "()"}


def _dict_type(k, v) -> str:
    return f"dict[{k},{v}]"


def _is_dict(t) -> bool:
    return isinstance(t, str) and t.startswith("dict[")


def _dict_kv(t):
    inner = t[len("dict["):-1]
    k, v = inner.split(",")
    return k, v


def _tuple_type(elems) -> str:
    return "tuple[" + ",".join(elems) + "]"


def _is_tuple(t) -> bool:
    return isinstance(t, str) and t.startswith("tuple[")


def _tuple_elems(t) -> List[str]:
    inner = t[len("tuple["):-1]
    if not inner:
        return []
    out, depth, cur = [], 0, ""
    for ch in inner:
        if ch == "[":
            depth += 1
        elif ch == "]":
            depth -= 1
        if ch == "," and depth == 0:
            out.append(cur)
            cur = ""
        else:
            cur += ch
    out.append(cur)
    return out


def _rs(t: str) -> str:
    """Rust type for a Copperhead type (tuples are Rust tuples of scalars)."""
    if _is_tuple(t):
        elems = _tuple_elems(t)
        if len(elems) == 1:
            return f"({_rs(elems[0])},)"
        return "(" + ", ".join(_rs(e) for e in elems) + ")"
    if _is_dict(t):
        k, v = _dict_kv(t)
        return "Dict" + ("I" if k == INT else "S") + ("I" if v == INT else "F")
    return RS[t]
ELEM = {LINT: INT, LFLT: FLOAT, LSTR: STR}
LISTOF = {INT: LINT, FLOAT: LFLT, STR: LSTR}
SCALARS = (INT, FLOAT, BOOL)
MAX_I64 = 2 ** 63 - 1
MIN_I64 = -(2 ** 63)
ALL = None  # sentinel: "every variable is defined" (unreachable code)


class CopperheadWarning(UserWarning):
    """Emitted (once per function) when a function falls back to Python."""


class Unsupported(Exception):
    """The function uses something that cannot be translated exactly."""


class BuildError(Exception):
    """rustc failed or is unavailable."""


class _NeedRet(Exception):
    def __init__(self, key):
        self.key = key


# ─────────────────────────────────────────────────────────────────────────────
# Rust prelude (helpers that reproduce Python semantics)
# ─────────────────────────────────────────────────────────────────────────────
PRELUDE = r'''#![allow(unused, non_snake_case, unused_mut, unused_parens, unused_assignments,
         unused_variables, dead_code, unreachable_code, overflowing_literals)]
type R<T> = Result<T, i32>;
#[inline(always)] fn ck<T>(o: Option<T>) -> R<T> { o.ok_or(1) }
#[inline(always)] fn fdiv_i(a: i64, b: i64) -> R<i64> {
    if b == 0 { return Err(3); }
    let q = a.checked_div(b).ok_or(1)?;
    let r = a % b;
    if r != 0 && ((r < 0) != (b < 0)) { ck(q.checked_sub(1)) } else { Ok(q) }
}
#[inline(always)] fn mod_i(a: i64, b: i64) -> R<i64> {
    if b == 0 { return Err(3); }
    if b == -1 { return Ok(0); }
    let r = a % b;
    if r != 0 && ((r < 0) != (b < 0)) { Ok(r + b) } else { Ok(r) }
}
#[inline(always)] fn div_f(a: f64, b: f64) -> R<f64> { if b == 0.0 { Err(3) } else { Ok(a / b) } }
// Correctly-rounded i64/i64 -> f64, matching CPython long_true_divide.
// (a as f64)/(b as f64) double-rounds and is 1 ulp off for large ints.
fn div_i(a: i64, b: i64) -> R<f64> {
    if b == 0 { return Err(3); }
    if a == 0 { return Ok(0.0f64.copysign((a < 0) as i32 as f64 - (b < 0) as i32 as f64)); }
    let neg = (a < 0) != (b < 0);
    let x = (a as i128).unsigned_abs();
    let y = (b as i128).unsigned_abs();
    let e = (128 - x.leading_zeros()) as i32 - (128 - y.leading_zeros()) as i32;
    let s = 60 - e;
    let (num, den) = if s >= 0 { (x << s, y) } else { (x, y << (-s)) };
    let q = num / den;
    let sticky = num % den != 0;
    let d = (128 - q.leading_zeros()) as i32 - 53;
    let mut mant = q >> d;
    let dropped = q & ((1u128 << d) - 1);
    let half = 1u128 << (d - 1);
    if dropped > half || (dropped == half && (sticky || mant % 2 == 1)) { mant += 1; }
    let mut exp = d - s;
    if mant == (1u128 << 53) { mant >>= 1; exp += 1; }
    let v = (mant as f64) * 2.0f64.powi(exp);
    Ok(if neg { -v } else { v })
}
fn divmod_f(a: f64, b: f64) -> R<(f64, f64)> {
    if b == 0.0 { return Err(3); }
    let mut m = a % b;
    let mut d = (a - m) / b;
    if m != 0.0 {
        if (b < 0.0) != (m < 0.0) { m += b; d -= 1.0; }
    } else {
        m = 0.0f64.copysign(b);
    }
    let fd;
    if d != 0.0 {
        let f = d.floor();
        fd = if d - f > 0.5 { f + 1.0 } else { f };
    } else {
        fd = 0.0f64.copysign(a / b);
    }
    Ok((fd, m))
}
#[inline(always)] fn fdiv_f(a: f64, b: f64) -> R<f64> { Ok(divmod_f(a, b)?.0) }
#[inline(always)] fn mod_f(a: f64, b: f64) -> R<f64> { Ok(divmod_f(a, b)?.1) }
fn pow_f(a: f64, b: f64) -> R<f64> {
    if a == 0.0 && b < 0.0 { return Err(3); }
    if a < 0.0 && a.is_finite() && b.is_finite() && b.fract() != 0.0 { return Err(2); }
    let r = a.powf(b);
    if r.is_infinite() && a.is_finite() && b.is_finite() { return Err(1); }
    Ok(r)
}
#[inline(always)] fn ix(i: i64, n: usize) -> R<usize> {
    let j = if i < 0 { i + n as i64 } else { i };
    if j < 0 || j >= n as i64 { Err(4) } else { Ok(j as usize) }
}
#[inline(always)] fn f2i(x: f64) -> R<i64> {
    if x.is_nan() { Err(2) }
    else if !x.is_finite() || x >= 9.223372036854775807e18 || x < -9.223372036854775808e18 { Err(1) }
    else { Ok(x as i64) }
}
#[inline(always)] fn mc(r: f64, any_nan: bool, all_finite: bool) -> R<f64> {
    if r.is_nan() && !any_nan { return Err(2); }
    if r.is_infinite() && all_finite { return Err(1); }
    Ok(r)
}
fn sum_i(v: &[i64]) -> R<i64> {
    let mut s = 0i64;
    for &x in v { s = s.checked_add(x).ok_or(1)?; }
    Ok(s)
}
// CPython slice semantics (PySlice_AdjustIndices): clamp bounds, negative
// step walks backwards, step 0 errors (call re-runs in Python -> ValueError).
fn slice_vec<T: Clone>(v: &[T], lo: Option<i64>, hi: Option<i64>, st: Option<i64>) -> R<Vec<T>> {
    let step = st.unwrap_or(1);
    if step == 0 { return Err(2); }
    let n = v.len() as i64;
    let (lower, upper) = if step > 0 { (0i64, n) } else { (-1i64, n - 1) };
    let clamp = |x: i64| -> i64 {
        let mut x = x;
        if x < 0 {
            x += n;
            if x < lower { x = lower; }
        } else if x > upper {
            x = upper;
        }
        x
    };
    let start = match lo {
        Some(x) => clamp(x),
        None => if step > 0 { 0 } else { n - 1 },
    };
    let stop = match hi {
        Some(x) => clamp(x),
        None => if step > 0 { n } else { -1 },
    };
    let mut out = Vec::new();
    let mut i = start;
    if step > 0 {
        while i < stop { out.push(v[i as usize].clone()); i += step; }
    } else {
        while i > stop { out.push(v[i as usize].clone()); i += step; }
    }
    Ok(out)
}
// Membership: exact CPython equality. A NaN needle errors so the call
// re-runs in Python, where identity-or-equality decides (same NaN object
// in the list is True; a distinct NaN is False -- identity is lost over
// ctypes, so native code must not guess).
fn contains_i(v: &[i64], x: i64) -> R<bool> { Ok(v.iter().any(|&y| y == x)) }
fn contains_f(v: &[f64], x: f64) -> R<bool> {
    if x.is_nan() { return Err(10); }
    Ok(v.iter().any(|&y| y == x))
}
fn eq_i_f(i: i64, f: f64) -> bool {
    f.is_finite() && f.fract() == 0.0
        && f >= -9223372036854775808.0 && f < 9223372036854775808.0
        && (f as i64) == i
}
fn contains_i_in_f(v: &[f64], x: i64) -> R<bool> { Ok(v.iter().any(|&y| eq_i_f(x, y))) }
fn contains_f_in_i(v: &[i64], x: f64) -> R<bool> {
    if x.is_nan() { return Err(10); }
    Ok(v.iter().any(|&y| eq_i_f(y, x)))
}
// Strings are &[u32] code points: len/index/slice/order match CPython
// exactly for all of Unicode (UTF-8 bytes would not: s[i] is a code point).
fn str_contains(hay: &[u32], needle: &[u32]) -> bool {
    if needle.is_empty() { return true; }
    if needle.len() > hay.len() { return false; }
    hay.windows(needle.len()).any(|w| w == needle)
}
// Dicts cross as parallel key/value arrays in insertion order (iteration
// uses the arrays, so order is unchanged). Lookup: linear scan for small
// dicts; for >64 entries the function entry builds an open-addressing
// hash index once (O(n) build, O(1) average lookup) -- wins when a call
// does many lookups, which is the hot-loop case. Slots store index+1.
const DICT_HASH_MIN: usize = 64;
fn fx_mix(mut h: u64, x: u64) -> u64 {
    h = (h.rotate_left(5) ^ x).wrapping_mul(0x517cc1b727220a95);
    h
}
fn dict_index_i(keys: &[i64]) -> Vec<u32> {
    if keys.len() <= DICT_HASH_MIN { return Vec::new(); }
    let cap = (keys.len() * 2).next_power_of_two();
    let mask = cap - 1;
    let mut t = vec![0u32; cap];
    for (i, &k) in keys.iter().enumerate() {
        let mut h = (fx_mix(0, k as u64) as usize) & mask;
        while t[h] != 0 { h = (h + 1) & mask; }
        t[h] = (i + 1) as u32;
    }
    t
}
fn dict_find_i(idx: &[u32], keys: &[i64], k: i64) -> Option<usize> {
    if idx.is_empty() {
        return keys.iter().position(|&x| x == k);
    }
    let mask = idx.len() - 1;
    let mut h = (fx_mix(0, k as u64) as usize) & mask;
    loop {
        let s = idx[h];
        if s == 0 { return None; }
        let i = (s - 1) as usize;
        if keys[i] == k { return Some(i); }
        h = (h + 1) & mask;
    }
}
fn dict_get_i<T: Copy>(idx: &[u32], keys: &[i64], vals: &[T], k: i64) -> R<T> {
    match dict_find_i(idx, keys, k) { Some(i) => Ok(vals[i]), None => Err(6) }
}
fn dict_get_or_i<T: Copy>(idx: &[u32], keys: &[i64], vals: &[T], k: i64, d: T) -> T {
    match dict_find_i(idx, keys, k) { Some(i) => vals[i], None => d }
}
fn dict_contains_i(idx: &[u32], keys: &[i64], k: i64) -> bool {
    dict_find_i(idx, keys, k).is_some()
}
fn dict_contains_f_in_i(idx: &[u32], keys: &[i64], x: f64) -> bool {
    // 1.0 in {1: ...} is True in CPython; NaN is never equal to an int key.
    if x.is_finite() && x.fract() == 0.0
        && x >= -9223372036854775808.0 && x < 9223372036854775808.0 {
        dict_find_i(idx, keys, x as i64).is_some()
    } else { false }
}
// Str keys: flattened code points + offsets (off.len() == nkeys + 1).
fn dict_key_str<'a>(kd: &'a [u32], ko: &[i64], i: usize) -> &'a [u32] {
    &kd[ko[i] as usize..ko[i + 1] as usize]
}
fn dict_hash_str(k: &[u32]) -> u64 {
    let mut h = fx_mix(0, k.len() as u64);
    for &c in k { h = fx_mix(h, c as u64); }
    h
}
fn dict_index_str(kd: &[u32], ko: &[i64], n: usize) -> Vec<u32> {
    if n <= DICT_HASH_MIN { return Vec::new(); }
    let cap = (n * 2).next_power_of_two();
    let mask = cap - 1;
    let mut t = vec![0u32; cap];
    for i in 0..n {
        let mut h = (dict_hash_str(dict_key_str(kd, ko, i)) as usize) & mask;
        while t[h] != 0 { h = (h + 1) & mask; }
        t[h] = (i + 1) as u32;
    }
    t
}
fn dict_find_str(idx: &[u32], kd: &[u32], ko: &[i64], n: usize, k: &[u32]) -> Option<usize> {
    if idx.is_empty() {
        return (0..n).find(|&i| dict_key_str(kd, ko, i) == k);
    }
    let mask = idx.len() - 1;
    let mut h = (dict_hash_str(k) as usize) & mask;
    loop {
        let s = idx[h];
        if s == 0 { return None; }
        let i = (s - 1) as usize;
        if dict_key_str(kd, ko, i) == k { return Some(i); }
        h = (h + 1) & mask;
    }
}
fn dict_get_str<T: Copy>(idx: &[u32], kd: &[u32], ko: &[i64], vals: &[T], k: &[u32]) -> R<T> {
    match dict_find_str(idx, kd, ko, vals.len(), k) {
        Some(i) => Ok(vals[i]), None => Err(6)
    }
}
fn dict_get_or_str<T: Copy>(idx: &[u32], kd: &[u32], ko: &[i64], vals: &[T], k: &[u32], d: T) -> T {
    match dict_find_str(idx, kd, ko, vals.len(), k) {
        Some(i) => vals[i], None => d
    }
}
fn dict_contains_str(idx: &[u32], kd: &[u32], ko: &[i64], k: &[u32]) -> bool {
    dict_find_str(idx, kd, ko, ko.len() - 1, k).is_some()
}
// Dict values: owned structs so dicts can be locals, returned, and
// mutated through &mut parameters (copy-back at the entry boundary).
#[derive(Clone, Default)] struct DictII { k: Vec<i64>, v: Vec<i64>, idx: Vec<u32> }
#[derive(Clone, Default)] struct DictIF { k: Vec<i64>, v: Vec<f64>, idx: Vec<u32> }
#[derive(Clone, Default)] struct DictSI { kd: Vec<u32>, ko: Vec<i64>, v: Vec<i64>, idx: Vec<u32> }
#[derive(Clone, Default)] struct DictSF { kd: Vec<u32>, ko: Vec<i64>, v: Vec<f64>, idx: Vec<u32> }
fn dict_reindex_i(k: &[i64]) -> Vec<u32> { dict_index_i(k) }
fn dict_reindex_s(kd: &[u32], ko: &[i64], n: usize) -> Vec<u32> { dict_index_str(kd, ko, n) }

macro_rules! dict_i_impl { ($name:ident, $vt:ty) => {
    impl $name {
        fn set(&mut self, k: i64, v: $vt) {
            match dict_find_i(&self.idx, &self.k, k) {
                Some(i) => self.v[i] = v,
                None => { self.k.push(k); self.v.push(v);
                          if self.k.len() > DICT_HASH_MIN { self.idx = dict_index_i(&self.k); } }
            }
        }
        fn del(&mut self, k: i64) -> R<()> {
            match dict_find_i(&self.idx, &self.k, k) {
                Some(i) => { self.k.remove(i); self.v.remove(i);
                             self.idx = dict_index_i(&self.k); Ok(()) }
                None => Err(6)
            }
        }
        fn pop(&mut self, k: i64) -> R<$vt> {
            match dict_find_i(&self.idx, &self.k, k) {
                Some(i) => { self.k.remove(i); let v = self.v.remove(i);
                             self.idx = dict_index_i(&self.k); Ok(v) }
                None => Err(6)
            }
        }
    }
} }
dict_i_impl!(DictII, i64);
dict_i_impl!(DictIF, f64);
macro_rules! dict_s_impl { ($name:ident, $vt:ty) => {
    impl $name {
        fn set(&mut self, k: &[u32], v: $vt) {
            match dict_find_str(&self.idx, &self.kd, &self.ko, self.v.len(), k) {
                Some(i) => self.v[i] = v,
                None => { if self.ko.is_empty() { self.ko.push(0); }
                          self.kd.extend_from_slice(k);
                          self.ko.push(self.kd.len() as i64);
                          self.v.push(v);
                          if self.v.len() > DICT_HASH_MIN {
                              self.idx = dict_index_str(&self.kd, &self.ko, self.v.len()); } }
            }
        }
        fn del(&mut self, k: &[u32]) -> R<()> {
            match dict_find_str(&self.idx, &self.kd, &self.ko, self.v.len(), k) {
                Some(i) => { self.remove_at(i); Ok(()) }
                None => Err(6)
            }
        }
        fn pop(&mut self, k: &[u32]) -> R<$vt> {
            match dict_find_str(&self.idx, &self.kd, &self.ko, self.v.len(), k) {
                Some(i) => { let v = self.v[i]; self.remove_at(i); Ok(v) }
                None => Err(6)
            }
        }
        fn remove_at(&mut self, i: usize) {
            let (a, b) = (self.ko[i] as usize, self.ko[i + 1] as usize);
            self.kd.drain(a..b);
            let removed = (b - a) as i64;
            self.ko.remove(i + 1);
            for o in self.ko.iter_mut().skip(i + 1) { *o -= removed; }
            self.v.remove(i);
            self.idx = dict_index_str(&self.kd, &self.ko, self.v.len());
        }
    }
} }
dict_s_impl!(DictSI, i64);
dict_s_impl!(DictSF, f64);
// List mutation helpers (exact CPython errors via error codes).
fn list_insert<T>(v: &mut Vec<T>, i: i64, x: T) {
    let n = v.len() as i64;
    let j = if i < 0 { (i + n).max(0) } else { i.min(n) };
    v.insert(j as usize, x);
}
fn list_pop<T>(v: &mut Vec<T>, i: i64) -> R<T> {
    let j = ix(i, v.len()).map_err(|_| 4)?;
    Ok(v.remove(j))
}
fn list_remove_i(v: &mut Vec<i64>, x: i64) -> R<()> {
    match v.iter().position(|&y| y == x) {
        Some(i) => { v.remove(i); Ok(()) }
        None => Err(2)
    }
}
fn list_remove_f(v: &mut Vec<f64>, x: f64) -> R<()> {
    if x.is_nan() { return Err(10); }
    match v.iter().position(|&y| y == x) {
        Some(i) => { v.remove(i); Ok(()) }
        None => Err(2)
    }
}
fn list_remove_s(v: &mut Vec<Vec<u32>>, x: &[u32]) -> R<()> {
    match v.iter().position(|y| y.as_slice() == x) {
        Some(i) => { v.remove(i); Ok(()) }
        None => Err(2)
    }
}
fn sort_i(v: &mut Vec<i64>, rev: bool) {
    if rev { v.sort_unstable_by(|a, b| b.cmp(a)); } else { v.sort_unstable(); }
}
fn sort_f(v: &mut Vec<f64>, rev: bool) -> R<()> {
    if v.iter().any(|x| x.is_nan()) { return Err(10); }
    if rev { v.sort_by(|a, b| b.partial_cmp(a).unwrap()); }
    else { v.sort_by(|a, b| a.partial_cmp(b).unwrap()); }
    Ok(())
}
fn sort_s(v: &mut Vec<Vec<u32>>, rev: bool) {
    if rev { v.sort_by(|a, b| b.cmp(a)); } else { v.sort(); }
}
fn slice_assign<T: Clone>(v: &mut Vec<T>, lo: Option<i64>, hi: Option<i64>,
                          st: Option<i64>, items: Vec<T>) -> R<()> {
    let step = st.unwrap_or(1);
    if step == 0 { return Err(2); }
    let n = v.len() as i64;
    if step == 1 {
        let clamp = |x: i64| -> i64 {
            let mut x = x;
            if x < 0 { x += n; if x < 0 { x = 0; } } else if x > n { x = n; }
            x
        };
        let start = lo.map(clamp).unwrap_or(0);
        let mut stop = hi.map(clamp).unwrap_or(n);
        if stop < start { stop = start; }
        v.splice(start as usize..stop as usize, items);
        return Ok(());
    }
    // Extended slice: lengths must match exactly.
    let (lower, upper) = if step > 0 { (0i64, n) } else { (-1i64, n - 1) };
    let clamp = |x: i64| -> i64 {
        let mut x = x;
        if x < 0 { x += n; if x < lower { x = lower; } }
        else if x > upper { x = upper; }
        x
    };
    let start = lo.map(clamp).unwrap_or(if step > 0 { 0 } else { n - 1 });
    let stop = hi.map(clamp).unwrap_or(if step > 0 { n } else { -1 });
    let mut idxs = Vec::new();
    let mut i = start;
    if step > 0 { while i < stop { idxs.push(i); i += step; } }
    else { while i > stop { idxs.push(i); i += step; } }
    if idxs.len() != items.len() { return Err(2); }
    for (j, item) in idxs.iter().zip(items) { v[*j as usize] = item; }
    Ok(())
}

// Error codes: 1 OverflowError, 2 ValueError, 3 ZeroDivisionError,
// 4 IndexError, 5 RecursionError, 6 KeyError, 7 TypeError,
// 8 AssertionError, 9 RuntimeError, 10 internal fallback (re-run in
// Python, never catchable), 12 StopIteration, 15 UnicodeEncodeError,
// 16 UnicodeDecodeError.
fn exc_msg(code: i64) -> Vec<u32> {
    let m = match code {
        1 => "integer overflow",
        2 => "invalid value",
        3 => "division by zero",
        4 => "index out of range",
        5 => "maximum recursion depth exceeded",
        6 => "key not found",
        7 => "type error",
        8 => "assertion failed",
        9 => "runtime error",
        12 => "StopIteration",
        _ => "error",
    };
    m.chars().map(|c| c as u32).collect()
}

fn str_of_i(x: i64) -> Vec<u32> { x.to_string().chars().map(|c| c as u32).collect() }
fn str_of_b(x: bool) -> Vec<u32> {
    (if x { "True" } else { "False" }).chars().map(|c| c as u32).collect()
}
fn str_of_f(x: f64) -> Vec<u32> { to_cps(&py_float_repr(x)) }

fn parse_int_str(s: &[u32], base: i64) -> R<i64> {
    let txt: String = s.iter().filter_map(|&c| char::from_u32(c)).collect();
    if txt.chars().count() != s.len() { return Err(2); }
    let t = txt.trim();
    if t.is_empty() { return Err(2); }
    let (sign, rest) = if let Some(r) = t.strip_prefix('-') { (-1i128, r) }
        else if let Some(r) = t.strip_prefix('+') { (1i128, r) } else { (1i128, t) };
    let (radix, digits) = if base == 0 {
        if let Some(r) = rest.strip_prefix("0x").or(rest.strip_prefix("0X")) { (16, r) }
        else if let Some(r) = rest.strip_prefix("0o").or(rest.strip_prefix("0O")) { (8, r) }
        else if let Some(r) = rest.strip_prefix("0b").or(rest.strip_prefix("0B")) { (2, r) }
        else { (10, rest) }
    } else if (2..=36).contains(&base) {
        let r = if base == 16 { rest.strip_prefix("0x").or(rest.strip_prefix("0X")).unwrap_or(rest) }
            else if base == 8 { rest.strip_prefix("0o").or(rest.strip_prefix("0O")).unwrap_or(rest) }
            else if base == 2 { rest.strip_prefix("0b").or(rest.strip_prefix("0B")).unwrap_or(rest) }
            else { rest };
        (base as u32, r)
    } else { return Err(2); };
    if digits.is_empty() || digits.starts_with('_') || digits.ends_with('_')
        || digits.contains("__") { return Err(2); }
    let clean: String = digits.chars().filter(|&c| c != '_').collect();
    if clean.is_empty() { return Err(2); }
    // CPython: leading zeros not allowed with base 0 unless all zeros.
    if base == 0 && radix == 10 && clean.len() > 1 && clean.starts_with('0')
        && clean.chars().any(|c| c != '0') { return Err(2); }
    if !clean.chars().all(|c| c.is_digit(radix)) { return Err(2); }
    let v = i128::from_str_radix(&clean, radix).map_err(|_| 10)?;
    let v = sign * v;
    if v < i64::MIN as i128 || v > i64::MAX as i128 { return Err(10); }
    Ok(v as i64)
}
fn parse_float_str(s: &[u32]) -> R<f64> {
    let txt: String = s.iter().filter_map(|&c| char::from_u32(c)).collect();
    if txt.chars().count() != s.len() { return Err(2); }
    let t = txt.trim();
    if t.is_empty() || t.starts_with('_') || t.ends_with('_') || t.contains("__") {
        return Err(2);
    }
    let clean: String = t.chars().filter(|&c| c != '_').collect();
    let low = clean.to_ascii_lowercase();
    let v = match low.as_str() {
        "inf" | "+inf" | "infinity" | "+infinity" => f64::INFINITY,
        "-inf" | "-infinity" => f64::NEG_INFINITY,
        "nan" | "+nan" | "-nan" => f64::NAN,
        _ => clean.parse::<f64>().map_err(|_| 2)?,
    };
    Ok(v)
}
// Return-buffer protocol: entry leaks the result Vec via out-params
// (ptr/len/cap); Python copies the data out, then calls the matching
// cp_free_* to drop the Vec. No leak, no double-free: ownership moves
// exactly once, and Python frees in a finally block.
#[no_mangle] pub extern "C" fn cp_free_i64(p: *mut i64, n: usize, c: usize) {
    if c > 0 { unsafe { drop(Vec::from_raw_parts(p, n, c)); } }
}
#[no_mangle] pub extern "C" fn cp_free_f64(p: *mut f64, n: usize, c: usize) {
    if c > 0 { unsafe { drop(Vec::from_raw_parts(p, n, c)); } }
}
#[no_mangle] pub extern "C" fn cp_free_u32(p: *mut u32, n: usize, c: usize) {
    if c > 0 { unsafe { drop(Vec::from_raw_parts(p, n, c)); } }
}
#[no_mangle] pub extern "C" fn cp_free_u8(p: *mut u8, n: usize, c: usize) {
    if c > 0 { unsafe { drop(Vec::from_raw_parts(p, n, c)); } }
}
// ---- format-spec mini-language (CPython) ----
struct FSpec {
    fill: u32, align: u8, sign: u8, alt: bool, zero: bool,
    width: i64, group: u8, prec: i64, typ: u8,
}
fn parse_spec(s: &[u32]) -> R<FSpec> {
    let mut sp = FSpec { fill: 32, align: 0, sign: 0, alt: false, zero: false,
                         width: -1, group: 0, prec: -1, typ: 0 };
    let mut i = 0usize;
    let is_align = |c: u32| c == 60 || c == 62 || c == 94 || c == 61;
    if s.len() >= 2 && is_align(s[1]) && s[0] != 123 && s[0] != 125 {
        sp.fill = s[0];
        sp.align = s[1] as u8;
        i = 2;
    } else if !s.is_empty() && is_align(s[0]) {
        sp.align = s[0] as u8;
        i = 1;
    }
    if i < s.len() && (s[i] == 43 || s[i] == 45 || s[i] == 32) {
        sp.sign = s[i] as u8;
        i += 1;
    }
    if i < s.len() && s[i] == 35 { sp.alt = true; i += 1; }
    if i < s.len() && s[i] == 48 { sp.zero = true; i += 1; }
    let mut w = -1i64;
    while i < s.len() && (48..=57).contains(&s[i]) {
        w = if w < 0 { (s[i] - 48) as i64 } else { w * 10 + (s[i] - 48) as i64 };
        i += 1;
    }
    sp.width = w;
    if i < s.len() && (s[i] == 44 || s[i] == 95) {
        sp.group = s[i] as u8;
        i += 1;
    }
    if i < s.len() && s[i] == 46 {
        i += 1;
        let mut p = 0i64;
        let mut any = false;
        while i < s.len() && (48..=57).contains(&s[i]) {
            p = p * 10 + (s[i] - 48) as i64;
            any = true;
            i += 1;
        }
        if !any { return Err(2); }
        sp.prec = p;
    }
    if i < s.len() {
        sp.typ = s[i] as u8;
        i += 1;
    }
    if i != s.len() { return Err(2); }
    Ok(sp)
}
fn group_digits(digits: &str, sep: u8, every: usize) -> String {
    if sep == 0 || digits.len() <= every { return digits.to_string(); }
    let mut out = String::new();
    let bytes = digits.as_bytes();
    for (i, &b) in bytes.iter().enumerate() {
        if i > 0 && (digits.len() - i) % every == 0 { out.push(sep as char); }
        out.push(b as char);
    }
    out
}
fn apply_pad(body: Vec<u32>, sp: &FSpec, numeric: bool, sign_len: usize) -> Vec<u32> {
    if sp.width < 0 || (body.len() as i64) >= sp.width { return body; }
    let total = (sp.width as usize) - body.len();
    let align = if sp.align != 0 { sp.align }
        else if sp.zero && numeric { b'=' }
        else if numeric { b'>' } else { b'<' };
    let fill = if sp.zero && sp.align == 0 && numeric { 48 } else { sp.fill };
    match align {
        b'<' => {
            let mut out = body;
            out.extend(std::iter::repeat(fill).take(total));
            out
        }
        b'>' => {
            let mut out = vec![fill; total];
            out.extend(body);
            out
        }
        b'^' => {
            let left = total / 2;
            let mut out = vec![fill; left];
            out.extend(body);
            out.extend(std::iter::repeat(fill).take(total - left));
            out
        }
        b'=' => {
            let mut out: Vec<u32> = body[..sign_len].to_vec();
            out.extend(std::iter::repeat(fill).take(total));
            out.extend_from_slice(&body[sign_len..]);
            out
        }
        _ => body,
    }
}
fn to_cps(txt: &str) -> Vec<u32> { txt.chars().map(|c| c as u32).collect() }
fn fmt_int(x: i64, spec: &[u32]) -> R<Vec<u32>> {
    let sp = parse_spec(spec)?;
    let typ = if sp.typ == 0 { b'd' } else { sp.typ };
    if typ == b'c' {
        if x < 0 || x > 0x10FFFF { return Err(2); }
        if sp.sign != 0 || sp.alt || sp.group != 0 || sp.prec >= 0 { return Err(2); }
        return Ok(apply_pad(vec![x as u32], &sp, false, 0));
    }
    if ![b'd', b'b', b'o', b'x', b'X', b'n'].contains(&typ) { return Err(2); }
    if sp.prec >= 0 { return Err(2); }
    let neg = x < 0;
    let mag = (x as i128).unsigned_abs() as u64;
    let (digits, prefix) = match typ {
        b'b' => (format!("{:b}", mag), if sp.alt { "0b" } else { "" }),
        b'o' => (format!("{:o}", mag), if sp.alt { "0o" } else { "" }),
        b'x' => (format!("{:x}", mag), if sp.alt { "0x" } else { "" }),
        b'X' => (format!("{:X}", mag), if sp.alt { "0X" } else { "" }),
        _ => (format!("{}", mag), ""),
    };
    let group = if typ == b'n' && sp.group == 0 { b',' } else { sp.group };
    let every = if typ == b'b' || typ == b'o' || typ == b'x' || typ == b'X' { 4 } else { 3 };
    let digits = group_digits(&digits, group, every);
    let sign = if neg { "-" } else if sp.sign == b'+' { "+" }
        else if sp.sign == b' ' { " " } else { "" };
    let body = format!("{}{}{}", sign, prefix, digits);
    Ok(apply_pad(to_cps(&body), &sp, true, sign.len() + prefix.len()))
}
fn fmt_float(x: f64, spec: &[u32]) -> R<Vec<u32>> {
    let sp = parse_spec(spec)?;
    let typ = sp.typ;
    if typ != 0 && ![b'e', b'E', b'f', b'F', b'g', b'G', b'%'].contains(&typ) {
        return Err(2);
    }
    if x.is_nan() || x.is_infinite() {
        let base = if x.is_nan() { "nan" } else if x > 0.0 { "inf" } else { "-inf" };
        let upper = typ == b'E' || typ == b'F' || typ == b'G';
        let mut body = if upper { base.to_uppercase() } else { base.to_string() };
        if !body.starts_with('-') {
            if sp.sign == b'+' { body = format!("+{}", body); }
            else if sp.sign == b' ' { body = format!(" {}", body); }
        }
        if typ == b'%' { body.push('%'); }
        let sl = if body.starts_with('-') || body.starts_with('+') || body.starts_with(' ') { 1 } else { 0 };
        // zero padding does not apply to inf/nan in CPython (spaces used)
        let mut sp2 = FSpec { fill: 32, align: sp.align, sign: sp.sign, alt: sp.alt,
                              zero: false, width: sp.width, group: sp.group,
                              prec: sp.prec, typ: sp.typ };
        if sp2.align == b'=' { sp2.align = b'>'; }
        return Ok(apply_pad(to_cps(&body), &sp2, true, sl));
    }
    let prec = if sp.prec >= 0 { sp.prec as usize } else { 6 };
    let mut body: String;
    match typ {
        0 => {
            if sp.prec >= 0 {
                // format(x, '.3') == g-style with prec significant digits
                body = fmt_g(x, sp.prec as usize, sp.alt, false);
            } else {
                body = py_float_repr(x);
            }
        }
        b'f' | b'F' => { body = format!("{:.*}", prec, x); }
        b'e' | b'E' => {
            body = format!("{:.*e}", prec, x);
            body = fix_exp(&body, typ == b'E');
        }
        b'g' | b'G' => {
            body = fmt_g(x, if sp.prec < 0 { 6 } else { sp.prec as usize }, sp.alt, typ == b'G');
        }
        b'%' => {
            body = format!("{:.*}", prec, x * 100.0);
            body.push('%');
        }
        _ => return Err(2),
    }
    if sp.alt && typ != 0 && !body.contains('.') && !body.contains('e') && !body.contains('E') {
        if typ == b'%' {
            body.insert(body.len() - 1, '.');
        } else {
            body.push('.');
        }
    }
    // sign handling: Rust already emitted '-' for negatives
    let mut sign_len = 0usize;
    if body.starts_with('-') {
        sign_len = 1;
    } else if sp.sign == b'+' {
        body = format!("+{}", body);
        sign_len = 1;
    } else if sp.sign == b' ' {
        body = format!(" {}", body);
        sign_len = 1;
    }
    if sp.group != 0 {
        body = group_float(&body, sp.group, sign_len);
    }
    Ok(apply_pad(to_cps(&body), &sp, true, sign_len))
}
fn group_float(body: &str, sep: u8, sign_len: usize) -> String {
    let (sign, rest) = body.split_at(sign_len);
    let (int_part, tail) = match rest.find(|c| c == '.' || c == 'e' || c == 'E' || c == '%') {
        Some(i) => rest.split_at(i),
        None => (rest, ""),
    };
    format!("{}{}{}", sign, group_digits(int_part, sep, 3), tail)
}
fn fix_exp(body: &str, upper: bool) -> String {
    // Rust: 1.000000e16 / 1e-5 ; CPython: 1.000000e+16 / 1e-05
    if let Some(pos) = body.find('e') {
        let (mant, exp) = body.split_at(pos);
        let exp = &exp[1..];
        let (esign, edigits) = if let Some(r) = exp.strip_prefix('-') {
            ("-", r)
        } else if let Some(r) = exp.strip_prefix('+') {
            ("+", r)
        } else { ("+", exp) };
        let ed = if edigits.len() < 2 { format!("0{}", edigits) } else { edigits.to_string() };
        format!("{}{}{}{}", mant, if upper { "E" } else { "e" }, esign, ed)
    } else {
        body.to_string()
    }
}
fn py_float_repr(x: f64) -> String {
    if x.is_nan() { return "nan".into(); }
    if x.is_infinite() { return if x > 0.0 { "inf".into() } else { "-inf".into() }; }
    if x == 0.0 {
        return if x.is_sign_negative() { "-0.0".into() } else { "0.0".into() };
    }
    let r = format!("{:?}", x);
    if r.contains('e') {
        let fixed = fix_exp(&r, false);
        // CPython uses exponent form only for exp < -4 or >= 16
        if let Some(pos) = fixed.find('e') {
            let exp: i32 = fixed[pos + 2..].parse().unwrap_or(0);
            let sign = &fixed[pos + 1..pos + 2];
            let exp = if sign == "-" { -exp } else { exp };
            if (-4..16).contains(&exp) {
                return format!("{}", x);
            }
        }
        return fixed;
    }
    if r.contains('.') { r } else { format!("{}.0", r) }
}
fn fmt_g(x: f64, prec: usize, alt: bool, upper: bool) -> String {
    let p = if prec == 0 { 1 } else { prec };
    if x == 0.0 {
        let mut body = if alt {
            if p > 1 { format!("0.{}", "0".repeat(p - 1)) } else { "0.".into() }
        } else { "0".into() };
        if x.is_sign_negative() { body = format!("-{}", body); }
        return body;
    }
    let exp = x.abs().log10().floor() as i32;
    if exp < -4 || exp >= p as i32 {
        // scientific, prec-1 digits after point, strip trailing zeros
        let mut body = format!("{:.*e}", p - 1, x);
        if !alt {
            if let Some(pos) = body.find('e') {
                let (mant, e) = body.split_at(pos);
                let mant = mant.trim_end_matches('0').trim_end_matches('.');
                body = format!("{}{}", mant, e);
            }
        }
        fix_exp(&body, upper)
    } else {
        let decimals = (p as i32 - 1 - exp).max(0) as usize;
        let mut body = format!("{:.*}", decimals, x);
        if !alt && body.contains('.') {
            body = body.trim_end_matches('0').trim_end_matches('.').to_string();
        }
        body
    }
}
fn fmt_str(s: &[u32], spec: &[u32]) -> R<Vec<u32>> {
    let sp = parse_spec(spec)?;
    if sp.typ != 0 && sp.typ != b's' { return Err(2); }
    if sp.sign != 0 || sp.alt || sp.group != 0 { return Err(2); }
    if sp.align == b'=' { return Err(2); }
    let mut body: Vec<u32> = s.to_vec();
    if sp.prec >= 0 && (body.len() as i64) > sp.prec {
        body.truncate(sp.prec as usize);
    }
    Ok(apply_pad(body, &sp, false, 0))
}
fn mk_vec<T: Clone>(x: T, n: i64) -> R<Vec<T>> {
    if n <= 0 { return Ok(Vec::new()); }
    if n > (1i64 << 28) { return Err(10); }
    Ok(vec![x; n as usize])
}
'''

MAX_DEPTH = 1500  # native recursion depth before handing back to Python


_STR_HELPERS = r'''
fn in_ranges(t: &[(u32, u32)], c: u32) -> bool {
    t.binary_search_by(|&(a, b)| {
        if c < a { std::cmp::Ordering::Greater }
        else if c > b { std::cmp::Ordering::Less }
        else { std::cmp::Ordering::Equal }
    }).is_ok()
}
fn map_lookup(t: &[(u32, u32)], c: u32) -> Option<u32> {
    t.binary_search_by_key(&c, |&(a, _)| a).ok().map(|i| t[i].1)
}
fn multi_lookup(t: &[(u32, u32, u32, u32, u32)], c: u32) -> Option<(u32, [u32; 3])> {
    t.binary_search_by_key(&c, |&(a, _, _, _, _)| a).ok()
        .map(|i| (t[i].1, [t[i].2, t[i].3, t[i].4]))
}
fn case_map(s: &[u32], single: &[(u32, u32)], multi: &[(u32, u32, u32, u32, u32)],
            lower_sigma: bool) -> Vec<u32> {
    let mut out = Vec::with_capacity(s.len());
    for (i, &c) in s.iter().enumerate() {
        if lower_sigma && c == 0x3A3 {
            // Final sigma: preceded by cased (ignoring case-ignorable
            // approximations: combining marks Mn/Me/Cf/Lm/Sk are in the
            // printable complement mostly) and not followed by cased.
            let mut prev_cased = false;
            for &p in s[..i].iter().rev() {
                if in_ranges(U_CASED, p) { prev_cased = true; break; }
                if in_ranges(U_ALPHA, p) { break; }
            }
            let mut next_cased = false;
            for &p in s[i + 1..].iter() {
                if in_ranges(U_CASED, p) { next_cased = true; break; }
                if in_ranges(U_ALPHA, p) { break; }
            }
            out.push(if prev_cased && !next_cased { 0x3C2 } else { 0x3C3 });
            continue;
        }
        if let Some((n, ms)) = multi_lookup(multi, c) {
            out.extend_from_slice(&ms[..n as usize]);
        } else if let Some(m) = map_lookup(single, c) {
            out.push(m);
        } else {
            out.push(c);
        }
    }
    out
}
fn str_upper(s: &[u32]) -> Vec<u32> { case_map(s, U_MAP_UPPER, U_MULTI_UPPER, false) }
fn str_lower(s: &[u32]) -> Vec<u32> { case_map(s, U_MAP_LOWER, U_MULTI_LOWER, true) }
fn str_casefold(s: &[u32]) -> Vec<u32> { case_map(s, U_MAP_CASEFOLD, U_MULTI_CASEFOLD, false) }
fn str_swapcase(s: &[u32]) -> Vec<u32> { case_map(s, U_MAP_SWAPCASE, U_MULTI_SWAPCASE, true) }
fn str_title(s: &[u32]) -> Vec<u32> {
    let mut out = Vec::with_capacity(s.len());
    let mut prev_cased = false;
    for (i, &c) in s.iter().enumerate() {
        if in_ranges(U_CASED, c) {
            if prev_cased {
                if c == 0x3A3 {
                    let next_cased = s[i + 1..].iter()
                        .find(|&&p| in_ranges(U_CASED, p) || in_ranges(U_ALPHA, p))
                        .map(|&p| in_ranges(U_CASED, p)).unwrap_or(false);
                    out.push(if next_cased { 0x3C3 } else { 0x3C2 });
                }
                else if let Some((n, ms)) = multi_lookup(U_MULTI_LOWER, c) {
                    out.extend_from_slice(&ms[..n as usize]);
                } else if let Some(m) = map_lookup(U_MAP_LOWER, c) { out.push(m); }
                else { out.push(c); }
            } else {
                if let Some((n, ms)) = multi_lookup(U_MULTI_TITLE, c) {
                    out.extend_from_slice(&ms[..n as usize]);
                } else if let Some(m) = map_lookup(U_MAP_TITLE, c) { out.push(m); }
                else { out.push(c); }
            }
            prev_cased = true;
        } else {
            out.push(c);
            prev_cased = false;
        }
    }
    out
}
fn str_capitalize(s: &[u32]) -> Vec<u32> {
    if s.is_empty() { return Vec::new(); }
    // Lowercase the whole string first so final-sigma context is right,
    // then titlecase the first character.
    let lowered = str_lower(s);
    let mut out = Vec::with_capacity(s.len());
    let c = s[0];
    if let Some((n, ms)) = multi_lookup(U_MULTI_TITLE, c) {
        out.extend_from_slice(&ms[..n as usize]);
    } else if let Some(m) = map_lookup(U_MAP_TITLE, c) { out.push(m); }
    else { out.push(c); }
    let drop = match multi_lookup(U_MULTI_LOWER, c) {
        Some((n, _)) => n as usize,
        None => 1,
    };
    out.extend_from_slice(&lowered[drop.min(lowered.len())..]);
    out
}
fn is_space_c(c: u32) -> bool { in_ranges(U_SPACE, c) }
fn str_split_ws(s: &[u32], maxsplit: i64, right: bool) -> Vec<Vec<u32>> {
    let mut parts: Vec<Vec<u32>> = Vec::new();
    if !right {
        let mut i = 0usize;
        while i < s.len() {
            while i < s.len() && is_space_c(s[i]) { i += 1; }
            if i >= s.len() { break; }
            if maxsplit >= 0 && parts.len() as i64 >= maxsplit {
                parts.push(s[i..].to_vec());
                return parts;
            }
            let start = i;
            while i < s.len() && !is_space_c(s[i]) { i += 1; }
            parts.push(s[start..i].to_vec());
        }
        parts
    } else {
        let mut end = s.len();
        while end > 0 {
            while end > 0 && is_space_c(s[end - 1]) { end -= 1; }
            if end == 0 { break; }
            if maxsplit >= 0 && parts.len() as i64 >= maxsplit {
                parts.push(s[..end].to_vec());
                parts.reverse();
                return parts;
            }
            let mut start = end;
            while start > 0 && !is_space_c(s[start - 1]) { start -= 1; }
            parts.push(s[start..end].to_vec());
            end = start;
        }
        parts.reverse();
        parts
    }
}
fn find_sub(hay: &[u32], needle: &[u32], from: usize) -> Option<usize> {
    if needle.is_empty() { return if from <= hay.len() { Some(from) } else { None }; }
    if needle.len() > hay.len() || from > hay.len() - needle.len() { return None; }
    (from..=hay.len() - needle.len()).find(|&i| &hay[i..i + needle.len()] == needle)
}
fn rfind_sub(hay: &[u32], needle: &[u32], upto: usize) -> Option<usize> {
    if needle.is_empty() { return Some(upto.min(hay.len())); }
    if needle.len() > hay.len() { return None; }
    let max_start = upto.min(hay.len()).saturating_sub(needle.len());
    if upto < needle.len() { return None; }
    (0..=max_start).rev().find(|&i| &hay[i..i + needle.len()] == needle)
}
fn str_split_sep(s: &[u32], sep: &[u32], maxsplit: i64, right: bool) -> R<Vec<Vec<u32>>> {
    if sep.is_empty() { return Err(2); }
    let mut parts: Vec<Vec<u32>> = Vec::new();
    if !right {
        let mut start = 0usize;
        loop {
            if maxsplit >= 0 && parts.len() as i64 >= maxsplit { break; }
            match find_sub(s, sep, start) {
                Some(i) => { parts.push(s[start..i].to_vec()); start = i + sep.len(); }
                None => break,
            }
        }
        parts.push(s[start..].to_vec());
        Ok(parts)
    } else {
        let mut end = s.len();
        loop {
            if maxsplit >= 0 && parts.len() as i64 >= maxsplit { break; }
            match rfind_sub(&s[..end], sep, end) {
                Some(i) => { parts.push(s[i + sep.len()..end].to_vec()); end = i; }
                None => break,
            }
        }
        parts.push(s[..end].to_vec());
        parts.reverse();
        Ok(parts)
    }
}
fn str_splitlines(s: &[u32], keepends: bool) -> Vec<Vec<u32>> {
    let mut out: Vec<Vec<u32>> = Vec::new();
    let mut start = 0usize;
    let mut i = 0usize;
    while i < s.len() {
        let c = s[i];
        let brk = match c {
            0x0A | 0x0B | 0x0C | 0x1C | 0x1D | 0x1E | 0x85 | 0x2028 | 0x2029 => Some(1),
            0x0D => Some(if i + 1 < s.len() && s[i + 1] == 0x0A { 2 } else { 1 }),
            _ => None,
        };
        if let Some(w) = brk {
            let end = if keepends { i + w } else { i };
            out.push(s[start..end].to_vec());
            i += w;
            start = i;
        } else {
            i += 1;
        }
    }
    if start < s.len() { out.push(s[start..].to_vec()); }
    out
}
fn str_strip(s: &[u32], chars: Option<&[u32]>, left: bool, right: bool) -> Vec<u32> {
    let pred = |c: u32| match chars {
        Some(cs) => cs.contains(&c),
        None => is_space_c(c),
    };
    let mut a = 0usize;
    let mut b = s.len();
    if left { while a < b && pred(s[a]) { a += 1; } }
    if right { while b > a && pred(s[b - 1]) { b -= 1; } }
    s[a..b].to_vec()
}
fn str_replace(s: &[u32], old: &[u32], new: &[u32], count: i64) -> Vec<u32> {
    let mut out: Vec<u32> = Vec::new();
    let mut done = 0i64;
    if old.is_empty() {
        // Insert new before each char and at end, up to count times.
        for &c in s {
            if count < 0 || done < count { out.extend_from_slice(new); done += 1; }
            out.push(c);
        }
        if count < 0 || done < count { out.extend_from_slice(new); }
        return out;
    }
    let mut start = 0usize;
    loop {
        if count >= 0 && done >= count { break; }
        match find_sub(s, old, start) {
            Some(i) => {
                out.extend_from_slice(&s[start..i]);
                out.extend_from_slice(new);
                start = i + old.len();
                done += 1;
            }
            None => break,
        }
    }
    out.extend_from_slice(&s[start..]);
    out
}
fn adjust_bounds(len: usize, start: Option<i64>, end: Option<i64>) -> (usize, usize) {
    let n = len as i64;
    let mut a = start.unwrap_or(0);
    let mut b = end.unwrap_or(n);
    if a < 0 { a += n; if a < 0 { a = 0; } }
    if b < 0 { b += n; if b < 0 { b = 0; } }
    if b > n { b = n; }
    (a as usize, b as usize)
}
fn str_find_b(s: &[u32], needle: &[u32], start: Option<i64>, end: Option<i64>,
              right: bool) -> i64 {
    let (a, b) = adjust_bounds(s.len(), start, end);
    if a > s.len() { return -1; }
    if needle.is_empty() {
        if right {
            return if a <= b { b as i64 } else { -1 };
        }
        return if a <= b { a as i64 } else { -1 };
    }
    if b < a || b - a < needle.len() { return -1; }
    let hay = &s[a..b];
    let r = if right { rfind_sub(hay, needle, hay.len()) } else { find_sub(hay, needle, 0) };
    match r { Some(i) => (a + i) as i64, None => -1 }
}
fn str_count_b(s: &[u32], needle: &[u32], start: Option<i64>, end: Option<i64>) -> i64 {
    let (a, b) = adjust_bounds(s.len(), start, end);
    if a > b { return 0; }
    let hay = &s[a..b];
    if needle.is_empty() { return hay.len() as i64 + 1; }
    let mut cnt = 0i64;
    let mut i = 0usize;
    while let Some(j) = find_sub(hay, needle, i) {
        cnt += 1;
        i = j + needle.len();
    }
    cnt
}
fn str_startswith_b(s: &[u32], prefix: &[u32], start: Option<i64>, end: Option<i64>) -> bool {
    let (a, b) = adjust_bounds(s.len(), start, end);
    if a > b { return prefix.is_empty() && a <= s.len(); }
    s[a..b].starts_with(prefix)
}
fn str_endswith_b(s: &[u32], suffix: &[u32], start: Option<i64>, end: Option<i64>) -> bool {
    let (a, b) = adjust_bounds(s.len(), start, end);
    if a > b { return suffix.is_empty() && a <= s.len(); }
    s[a..b].ends_with(suffix)
}
fn pad_str(s: &[u32], width: i64, fill: u32, side: i64) -> Vec<u32> {
    // side: -1 left-justify, 1 right-justify, 0 center (extra on right
    // when odd? CPython: left gets (width-len)/2 + (width&len&1))
    let n = s.len() as i64;
    if width <= n { return s.to_vec(); }
    let total = (width - n) as usize;
    let (l, r) = match side {
        -1 => (0, total),
        1 => (total, 0),
        _ => {
            let left = total / 2 + (if ((total as i64) & width & 1) != 0 { 1 } else { 0 });
            (left, total - left)
        }
    };
    let mut out = vec![fill; l];
    out.extend_from_slice(s);
    out.extend(std::iter::repeat(fill).take(r));
    out
}
fn str_zfill(s: &[u32], width: i64) -> Vec<u32> {
    let n = s.len() as i64;
    if width <= n { return s.to_vec(); }
    let zeros = (width - n) as usize;
    let mut out: Vec<u32> = Vec::new();
    let mut start = 0usize;
    if !s.is_empty() && (s[0] == 43 || s[0] == 45) {
        out.push(s[0]);
        start = 1;
    }
    out.extend(std::iter::repeat(48u32).take(zeros));
    out.extend_from_slice(&s[start..]);
    out
}
fn str_expandtabs(s: &[u32], tabsize: i64) -> Vec<u32> {
    let mut out: Vec<u32> = Vec::new();
    let mut col = 0i64;
    for &c in s {
        if c == 9 {
            if tabsize > 0 {
                let n = tabsize - (col % tabsize);
                out.extend(std::iter::repeat(32u32).take(n as usize));
                col += n;
            }
        } else {
            out.push(c);
            if c == 10 || c == 13 { col = 0; } else { col += 1; }
        }
    }
    out
}
fn str_join(sep: &[u32], parts: &[Vec<u32>]) -> Vec<u32> {
    let mut out: Vec<u32> = Vec::new();
    for (i, p) in parts.iter().enumerate() {
        if i > 0 { out.extend_from_slice(sep); }
        out.extend_from_slice(p);
    }
    out
}
fn all_pred(s: &[u32], t: &[(u32, u32)]) -> bool {
    !s.is_empty() && s.iter().all(|&c| in_ranges(t, c))
}
fn str_isalpha(s: &[u32]) -> bool { all_pred(s, U_ALPHA) }
fn str_isdecimal(s: &[u32]) -> bool { all_pred(s, U_DECIMAL) }
fn str_isdigit(s: &[u32]) -> bool { all_pred(s, U_DIGIT) }
fn str_isnumeric(s: &[u32]) -> bool { all_pred(s, U_NUMERIC) }
fn str_isspace(s: &[u32]) -> bool { all_pred(s, U_SPACE) }
fn str_isalnum(s: &[u32]) -> bool {
    !s.is_empty() && s.iter().all(|&c| in_ranges(U_ALPHA, c) || in_ranges(U_DECIMAL, c)
        || in_ranges(U_DIGIT, c) || in_ranges(U_NUMERIC, c))
}
fn str_isascii(s: &[u32]) -> bool { s.iter().all(|&c| c < 128) }
fn str_isprintable(s: &[u32]) -> bool { s.iter().all(|&c| in_ranges(U_PRINTABLE, c)) }
fn str_isidentifier(s: &[u32]) -> bool {
    !s.is_empty() && in_ranges(U_XID_START, s[0])
        && s[1..].iter().all(|&c| in_ranges(U_XID_CONT, c))
}
fn str_islower(s: &[u32]) -> bool {
    let mut cased = false;
    for &c in s {
        if in_ranges(U_CASED, c) {
            cased = true;
            if !in_ranges(U_LOWER_C, c) { return false; }
        }
    }
    cased
}
fn str_isupper(s: &[u32]) -> bool {
    let mut cased = false;
    for &c in s {
        if in_ranges(U_CASED, c) {
            cased = true;
            if !in_ranges(U_UPPER_C, c) { return false; }
        }
    }
    cased
}
fn str_istitle(s: &[u32]) -> bool {
    let mut cased = false;
    let mut prev_cased = false;
    for &c in s {
        if in_ranges(U_CASED, c) {
            cased = true;
            if prev_cased {
                if !in_ranges(U_LOWER_C, c) { return false; }
            } else if !in_ranges(U_TITLE_C, c) && !in_ranges(U_UPPER_C, c) {
                return false;
            }
            prev_cased = true;
        } else {
            prev_cased = false;
        }
    }
    cased
}
fn encode_utf8(s: &[u32], errors: i64) -> R<Vec<u8>> {
    // errors: 0 strict, 1 replace, 2 ignore, 3 backslashreplace
    let mut out: Vec<u8> = Vec::new();
    for &c in s {
        match char::from_u32(c) {
            Some(ch) => {
                let mut buf = [0u8; 4];
                out.extend_from_slice(ch.encode_utf8(&mut buf).as_bytes());
            }
            None => match errors {
                0 => return Err(15),
                1 => out.push(63),
                2 => {}
                _ => out.extend_from_slice(format!("\\u{:04x}", c).as_bytes()),
            },
        }
    }
    Ok(out)
}
fn encode_ascii(s: &[u32], errors: i64, latin: bool) -> R<Vec<u8>> {
    let limit = if latin { 256 } else { 128 };
    let mut out: Vec<u8> = Vec::new();
    for &c in s {
        if c < limit { out.push(c as u8); }
        else {
            match errors {
                0 => return Err(15),
                1 => out.push(63),
                2 => {}
                _ => out.extend_from_slice(format!("\\u{:04x}", c).as_bytes()),
            }
        }
    }
    Ok(out)
}
fn decode_utf8(b: &[u8], errors: i64) -> R<Vec<u32>> {
    // errors: 0 strict, 1 replace, 2 ignore
    let mut out: Vec<u32> = Vec::new();
    let mut i = 0usize;
    while i < b.len() {
        match std::str::from_utf8(&b[i..]) {
            Ok(txt) => {
                out.extend(txt.chars().map(|c| c as u32));
                break;
            }
            Err(e) => {
                let valid = e.valid_up_to();
                let txt = std::str::from_utf8(&b[i..i + valid]).unwrap();
                out.extend(txt.chars().map(|c| c as u32));
                if errors == 0 { return Err(16); }
                if errors == 1 { out.push(0xFFFD); }
                let skip = e.error_len().unwrap_or(b.len() - i - valid);
                i += valid + skip.max(1);
            }
        }
    }
    Ok(out)
}
fn repr_str(s: &[u32], ascii_only: bool) -> Vec<u32> {
    let has_single = s.contains(&39);
    let has_double = s.contains(&34);
    let quote = if has_single && !has_double { 34u32 } else { 39u32 };
    let mut out: Vec<u32> = vec![quote];
    for &c in s {
        match c {
            92 => out.extend_from_slice(&[92, 92]),
            10 => out.extend_from_slice(&[92, 110]),
            13 => out.extend_from_slice(&[92, 114]),
            9 => out.extend_from_slice(&[92, 116]),
            c if c == quote => { out.push(92); out.push(c); }
            c if (ascii_only && c >= 128) || !in_ranges(U_PRINTABLE, c) => {
                let esc = if c < 0x100 { format!("\\x{:02x}", c) }
                    else if c < 0x10000 { format!("\\u{:04x}", c) }
                    else { format!("\\U{:08x}", c) };
                out.extend(esc.chars().map(|x| x as u32));
            }
            c => out.push(c),
        }
    }
    out.push(quote);
    out
}
'''


# ─────────────────────────────────────────────────────────────────────────────
# Unicode tables for str methods, generated from this Python's unicodedata
# so case mapping / categories match CPython exactly (incl. multi-char
# mappings like ß -> SS). Cached on disk; embedded only when a str method
# that needs them is compiled.
# ─────────────────────────────────────────────────────────────────────────────
_UNICODE_PRELUDE = None


def _ranges(cps):
    out = []
    for c in cps:
        if out and c == out[-1][1] + 1:
            out[-1][1] = c
        else:
            out.append([c, c])
    return out


def _unicode_prelude() -> str:
    global _UNICODE_PRELUDE
    if _UNICODE_PRELUDE is not None:
        return _UNICODE_PRELUDE
    import unicodedata
    import hashlib
    h = hashlib.sha1(_STR_HELPERS.encode()).hexdigest()[:8]
    cache = os.path.join(cache_dir(),
                         f"unicode-{sys.version_info[0]}.{sys.version_info[1]}-"
                         f"{unicodedata.unidata_version}-{h}.rs")
    try:
        with open(cache, encoding="utf-8") as f:
            _UNICODE_PRELUDE = f.read()
            return _UNICODE_PRELUDE
    except OSError:
        pass
    preds = {k: [] for k in ("alpha", "decimal", "digit", "numeric", "space",
                             "printable", "xid_start", "xid_cont", "cased",
                             "lower_c", "upper_c", "title_c")}
    maps = {k: ([], []) for k in ("upper", "lower", "title", "casefold", "swapcase")}
    for c in range(0x110000):
        if 0xD800 <= c <= 0xDFFF:
            continue
        ch = chr(c)
        cat = unicodedata.category(ch)
        if cat[0] == "L":
            preds["alpha"].append(c)
        if cat == "Nd":
            preds["decimal"].append(c)
        try:
            unicodedata.digit(ch)
            preds["digit"].append(c)
        except ValueError:
            pass
        try:
            unicodedata.numeric(ch)
            preds["numeric"].append(c)
        except ValueError:
            pass
        if ch.isspace():
            preds["space"].append(c)
        if ch.isprintable():
            preds["printable"].append(c)
        if ch.isidentifier():
            preds["xid_start"].append(c)
        if ("a" + ch).isidentifier():
            preds["xid_cont"].append(c)
        if cat in ("Ll", "Lu", "Lt"):
            preds["cased"].append(c)
        if ch.islower():
            preds["lower_c"].append(c)
        if ch.isupper():
            preds["upper_c"].append(c)
        if ch.istitle():
            preds["title_c"].append(c)
        for name, fn in (("upper", str.upper), ("lower", str.lower),
                         ("title", str.title), ("casefold", str.casefold),
                         ("swapcase", str.swapcase)):
            m = fn(ch)
            if m != ch:
                single, multi = maps[name]
                if len(m) == 1:
                    single.append((c, ord(m)))
                else:
                    multi.append((c, [ord(x) for x in m]))
    parts = []
    for name, cps in preds.items():
        rs = _ranges(cps)
        body = ",".join(f"({a},{b})" for a, b in rs)
        parts.append(f"static U_{name.upper()}: &[(u32,u32)] = &[{body}];")
    for name, (single, multi) in maps.items():
        body = ",".join(f"({a},{b})" for a, b in single)
        parts.append(f"static U_MAP_{name.upper()}: &[(u32,u32)] = &[{body}];")
        mb = []
        for a, ms in multi:
            padded = (ms + [0, 0, 0])[:3]
            mb.append(f"({a},{len(ms)},{padded[0]},{padded[1]},{padded[2]})")
        parts.append(f"static U_MULTI_{name.upper()}: &[(u32,u32,u32,u32,u32)] = "
                     f"&[{','.join(mb)}];")
    parts.append(_STR_HELPERS)
    _UNICODE_PRELUDE = "\n".join(parts)
    try:
        with open(cache, "w", encoding="utf-8") as f:
            f.write(_UNICODE_PRELUDE)
    except OSError:
        pass
    return _UNICODE_PRELUDE


# ─────────────────────────────────────────────────────────────────────────────
# Translator
# ─────────────────────────────────────────────────────────────────────────────
_CMP = {ast.Eq: "==", ast.NotEq: "!=", ast.Lt: "<", ast.LtE: "<=", ast.Gt: ">", ast.GtE: ">="}

# Captured once, exact floats only: the math module is mutable, so a
# replaced math.pi must not flow into generated code unvalidated.
_MATH_CONST = {
    _k: (_v if type(_v) is float else _d)
    for _k, _v, _d in (("pi", _math.pi, 3.141592653589793),
                       ("e", _math.e, 2.718281828459045),
                       ("tau", _math.tau, 6.283185307179586))
}
_MATH_FN1 = {  # name -> rust method
    "sqrt": "sqrt", "sin": "sin", "cos": "cos", "tan": "tan", "atan": "atan",
    "exp": "exp", "log2": "log2", "log10": "log10", "asin": "asin", "acos": "acos",
    "sinh": "sinh", "cosh": "cosh", "tanh": "tanh",
}


def _fmt_float(v: float) -> str:
    if v != v:
        return "f64::NAN"
    if v in (float("inf"), float("-inf")):
        return "f64::INFINITY" if v > 0 else "f64::NEG_INFINITY"
    r = repr(v)
    if "e" not in r and "." not in r:
        r += ".0"
    return f"({r}f64)"


def _ann_to_type(ann) -> Optional[str]:
    if ann is int:
        return INT
    if ann is float:
        return FLOAT
    if ann is bool:
        return BOOL
    if isinstance(ann, str):
        s = ann.replace(" ", "")
        if s in ("int", "i8", "i16", "i32", "i64", "u8", "u16", "u32", "u64", "usize", "isize",
                 "cp.i64", "cp.i32", "cp.u32", "cp.u64", "cp.usize"):
            return INT
        if s in ("float", "f32", "f64", "cp.f64", "cp.f32"):
            return FLOAT
        if s == "bool":
            return BOOL
        if s == "str":
            return STR
        if s in ("list[int]", "List[int]"):
            return LINT
        if s in ("list[float]", "List[float]"):
            return LFLT
        if s in ("list[str]", "List[str]"):
            return LSTR
        if s == "bytes":
            return BYTES
        if s == "None":
            return NONE
        if s.startswith("dict[") and s.endswith("]"):
            parts = s[len("dict["):-1].split(",")
            if len(parts) == 2 and parts[0] in ("int", "str") and parts[1] in ("int", "float"):
                return _dict_type(parts[0], parts[1])
        if s.startswith("tuple[") and s.endswith("]"):
            inner = s[len("tuple["):-1]
            elems = inner.split(",") if inner else []
            m = {"int": INT, "float": FLOAT, "bool": BOOL,
                 "str": STR, "bytes": BYTES}
            if elems and all(e in m for e in elems):
                return _tuple_type([m[e] for e in elems])
    # Real annotation objects: list[int], dict[str, float],
    # tuple[int, float], typing.List[int], ... (not string form).
    import typing as _typing
    origin = _typing.get_origin(ann)
    args = _typing.get_args(ann)
    if origin is list and len(args) == 1:
        return {INT: LINT, FLOAT: LFLT, STR: LSTR}.get(_ann_to_type(args[0]))
    if origin is dict and len(args) == 2:
        kt, vt = _ann_to_type(args[0]), _ann_to_type(args[1])
        if kt in (INT, STR) and vt in (INT, FLOAT):
            return _dict_type(kt, vt)
    if origin is tuple and args:
        elems = [_ann_to_type(a) for a in args]
        if all(e in (INT, FLOAT, BOOL, STR, BYTES) for e in elems):
            return _tuple_type(elems)
    if ann is str:
        return STR
    if ann is bytes:
        return BYTES
    if ann is list:
        return None  # element type unknown
    return None


def _sample_for_type(t: Optional[str]):
    """A representative sample value for a Copperhead type tag, or
    None if no specialisable sample exists.  Values are small and
    non-trivial (non-empty containers, non-zero scalars) so eager
    verification exercises real paths; probe variants derived from
    them flip bools, shrink ints, truncate containers, and hit
    magic constants.  Fresh containers on every call."""
    if t == INT:
        return 3
    if t == FLOAT:
        return 1.5
    if t == BOOL:
        return True
    if t == STR:
        return "abc"
    if t == LINT:
        return [3, 1, 2]
    if t == LFLT:
        return [1.5, 2.5, 0.5]
    if t == LSTR:
        return ["a", "bb"]
    if t == BYTES:
        return b"abc"
    if _is_dict(t):
        kt, vt = _dict_kv(t)
        keys = [1, 2] if kt == INT else ["a", "b"]
        vals = [10, 20] if vt == INT else [1.5, 2.5]
        return dict(zip(keys, vals))
    if _is_tuple(t):
        elems = [_sample_for_type(e) for e in _tuple_elems(t)]
        if elems and all(e is not None for e in elems):
            return tuple(elems)
    return None


def _free_lookup(py, name: str):
    """Resolve a non-local name for function `py`: closure cell, then module globals."""
    code = py.__code__
    if name in code.co_freevars and py.__closure__:
        cell = py.__closure__[code.co_freevars.index(name)]
        try:
            return True, cell.cell_contents
        except ValueError:
            return False, None
    g = py.__globals__
    if name in g:
        return True, g[name]
    return False, None


class _Unit:
    def __init__(self, name, jf, argtypes, ret):
        self.name = name
        self.jf = jf
        self.argtypes = argtypes
        self.ret = ret
        self.code = ""
        self.yield_type = None
        self.leaf = True
        self.guards: List[Tuple[str, Any]] = []


class _Crate:
    """One Rust compilation unit = one root specialisation + every callee it needs."""

    def __init__(self):
        self.units: Dict[Tuple[int, Tuple[str, ...]], _Unit] = {}
        self.counter = 0
        self.guards: List[Tuple[str, Any]] = []

    def unit_for(self, jf: "JitFunction", argtypes: Tuple[str, ...], caller_key=None) -> _Unit:
        key = (id(jf), argtypes)
        if key in self.units:
            u = self.units[key]
            if u.ret is None:
                raise _NeedRet(key)
            return u
        return self._build(jf, argtypes, key)

    def _build(self, jf, argtypes, key) -> _Unit:
        if jf._tree is None:
            raise Unsupported(f"callee '{jf.__name__}': {jf._reasons.get((), 'source not available')}")
        self.counter += 1
        name = f"cp_{jf.__name__}_{self.counter}"
        ann_ret = _ann_to_type(jf._py.__annotations__.get("return")) if hasattr(jf._py, "__annotations__") else None
        unit = _Unit(name, jf, argtypes, ann_ret)
        self.units[key] = unit
        candidates = [ann_ret] if ann_ret else [None, INT, FLOAT, BOOL, STR, LINT, LFLT]
        snapshot = dict(self.units)
        guard_snapshot = list(self.guards)
        first_err: Optional[Exception] = None
        for cand in candidates:
            unit.ret = cand
            unit.leaf = True
            try:
                gen = _FnGen(self, jf, argtypes, unit, fixed_ret=cand)
                unit.code = gen.generate()
                unit.ret = gen.ret
                return unit
            except _NeedRet as nr:
                if nr.key != key:
                    del self.units[key]
                    raise Unsupported("mutually recursive functions need return annotations "
                                      "(e.g. `-> int`)")
            except Unsupported as e:
                if cand is None or ann_ret:
                    del self.units[key]
                    raise
                first_err = first_err or e
            self.units = dict(snapshot)
            self.units[key] = unit
            self.guards = list(guard_snapshot)
        del self.units[key]
        raise Unsupported("recursive function: add a return annotation (e.g. `-> int`)"
                          + (f" [{first_err}]" if first_err else ""))


class _FnGen:
    def __init__(self, crate: _Crate, jf: "JitFunction", argtypes, unit: _Unit, fixed_ret):
        self.crate = crate
        self.jf = jf
        self.unit = unit
        self.tree: ast.FunctionDef = jf._tree
        self.argtypes = argtypes
        self.fixed_ret = fixed_ret
        self.ret: Optional[str] = fixed_ret
        self.vars: Dict[str, str] = {}
        self.defined: Optional[set] = set()
        self.tmp = 0
        a = self.tree.args
        if a.vararg or a.kwarg or a.kwonlyargs:
            raise Unsupported("*args / **kwargs / keyword-only arguments")
        self.params = [x.arg for x in a.posonlyargs + a.args]
        if len(self.params) != len(argtypes):
            raise Unsupported("argument count mismatch")
        self.arg_set = set(self.params)
        self.mutated_lists = self._scan_mutations()
        self.loop_depth = 0
        self.is_generator = getattr(jf, "_is_generator", False)
        self.yield_type: Optional[str] = None
        self.try_stack = []
        self.exc_vars = set()
        for p, t in zip(self.params, argtypes):
            self.vars[p] = t
            self.defined.add(p)

    # ---- helpers ------------------------------------------------------------
    def _scan_mutations(self) -> set:
        names = set()
        for n in ast.walk(self.tree):
            if isinstance(n, (ast.Assign, ast.AugAssign, ast.AnnAssign)):
                targets = n.targets if isinstance(n, ast.Assign) else [n.target]
                for t in targets:
                    for sub in ast.walk(t):
                        if isinstance(sub, ast.Subscript) and isinstance(sub.value, ast.Name):
                            names.add(sub.value.id)
            elif isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute) \
                    and isinstance(n.func.value, ast.Name) and n.func.attr in (
                        "append", "extend", "insert", "remove", "pop", "clear",
                        "sort", "reverse", "update", "setdefault", "popitem"):
                names.add(n.func.value.id)
        return names

    def fresh(self, base="t"):
        self.tmp += 1
        return f"__{base}{self.tmp}"

    def err(self, node, msg):
        line = getattr(node, "lineno", None)
        where = f" (line {line + self.jf._line_offset})" if line else ""
        raise Unsupported(f"{msg}{where}")

    def lookup_free(self, name: str):
        """Resolve a non-local name to a Python object (closure, then globals)."""
        return _free_lookup(self.jf._py, name)

    # ---- generate -----------------------------------------------------------
    def generate(self) -> str:
        lines, defined, term = self.block(self.tree.body)
        if self.is_generator:
            if self.ret is None:
                self.ret = NONE
            if not term:
                default = {INT: "0", FLOAT: "0.0", BOOL: "false", NONE: "()",
                           STR: "Vec::new()", BYTES: "Vec::new()"}.get(self.ret)
                if default is None:
                    if self.ret in ELEM or _is_dict(self.ret):
                        default = f"{_rs(self.ret)}::default()"
                    else:
                        self.err(self.tree, "generator return type needs explicit return")
                lines = lines + [f"return Ok({default});"]
            self.unit.yield_type = self.yield_type or NONE
        else:
            if not term:
                self.err(self.tree, "function can reach its end without returning a value")
            if self.ret is None:
                self.err(self.tree, "function never returns a value")
        sig = []
        for p, t in zip(self.params, self.argtypes):
            if t in SCALARS or _is_tuple(t):
                sig.append(f"mut {p}: {_rs(t)}")
            elif t == STR:
                sig.append(f"mut {p}: Vec<u32>")
            elif t == BYTES:
                sig.append(f"mut {p}: Vec<u8>")
            elif _is_dict(t):
                sig.append(f"mut {p}: &mut {_rs(t)}")
            else:
                sig.append(f"mut {p}: &mut {_rs(t)}")
        if self.is_generator:
            yt = self.yield_type or NONE
            y_rs = {INT: "i64", FLOAT: "f64", BOOL: "bool", STR: "Vec<u32>",
                    NONE: "i64"}[yt]
            sig.append(f"__yielded: &mut Vec<{y_rs}>")
        sig.append("__d: u32")
        decls = []
        for v, t in self.vars.items():
            if v in self.arg_set:
                continue
            if _is_tuple(t):
                init = "(" + ", ".join({INT: "0", FLOAT: "0.0", BOOL: "false"}[e]
                                        for e in _tuple_elems(t)) + ("," if len(_tuple_elems(t)) == 1 else "") + ")"
            elif _is_dict(t):
                init = f"{_rs(t)}::default()"
            elif t == NONE:
                init = "()"
            else:
                init = {INT: "0", FLOAT: "0.0", BOOL: "false", CHAR: "0"}.get(t, "Vec::new()")
            decls.append(f"    let mut {v}: {_rs(t)} = {init};")
        head = f"fn {self.unit.name}({', '.join(sig)}) -> R<{_rs(self.ret)}> {{\n"
        if not self.unit.leaf:
            head += f"    if __d > {MAX_DEPTH} {{ return Err(5); }}\n"
        body = "\n".join("    " + l for l in lines)
        return head + "\n".join(decls) + ("\n" if decls else "") + body + "\n    Err(1)\n}\n"

    # ---- statements ---------------------------------------------------------
    def block(self, stmts, ) -> Tuple[List[str], Optional[set], bool]:
        out: List[str] = []
        term = False
        for i, s in enumerate(stmts):
            if term:
                break  # unreachable remainder: ignore like Python would never run it
            if i == 0 and isinstance(s, ast.Expr) and isinstance(s.value, ast.Constant) \
                    and isinstance(s.value.value, str):
                continue  # docstring
            lines, t = self.stmt(s)
            out.extend(lines)
            term = term or t
        return out, (ALL if term else (None if self.defined is ALL else set(self.defined))), term

    @staticmethod
    def _meet(a, b):
        if a is ALL:
            return b
        if b is ALL:
            return a
        return a & b

    def declare(self, node, name, typ):
        old = self.vars.get(name)
        if old is None:
            self.vars[name] = typ
        elif old != typ:
            self.err(node, f"variable '{name}' changes type from {old} to {typ}; "
                           f"keep one type per variable (e.g. initialise with 0.0 for floats)")
        if self.defined is not ALL:
            self.defined.add(name)

    def stmt(self, s) -> Tuple[List[str], bool]:
        m = getattr(self, "s_" + type(s).__name__, None)
        if m is None:
            self.err(s, f"unsupported statement '{type(s).__name__}'")
        return m(s)

    def s_Pass(self, s):
        return [], False

    def _flow_exit(self, kind):
        """Lines exiting the innermost try closure with flow kind
        (1 return, 2 break, 3 continue), or None if not crossing a try."""
        if not self.try_stack:
            return None
        ctx = self.try_stack[-1]
        if kind in (2, 3) and self.loop_depth > ctx["loop_depth"]:
            return None  # loop is inside the try: normal break/continue
        return [f"{ctx['flow']} = {kind};", "return Ok(());"]

    def s_Break(self, s):
        if not self.loop_depth:
            self.err(s, "break outside loop")
        lines = self._flow_exit(2)
        return (lines if lines else ["break;"]), True

    def s_Continue(self, s):
        if not self.loop_depth:
            self.err(s, "continue outside loop")
        lines = self._flow_exit(3)
        return (lines if lines else ["continue;"]), True

    _EXC_CODES = {
        "OverflowError": 1, "ValueError": 2, "ZeroDivisionError": 3,
        "IndexError": 4, "RecursionError": 5, "KeyError": 6,
        "TypeError": 7, "AssertionError": 8, "RuntimeError": 9,
        "StopIteration": 12, "UnicodeEncodeError": 15,
        "UnicodeDecodeError": 16, "MemoryError": 1,
        "ArithmeticError": 3, "LookupError": 4, "Exception": 9,
        "BaseException": 9,
    }
    _EXC_MATCH = {
        "OverflowError": {1}, "ValueError": {2, 15, 16},
        "ZeroDivisionError": {3}, "IndexError": {4},
        "RecursionError": {5}, "KeyError": {6}, "TypeError": {7},
        "AssertionError": {8}, "RuntimeError": {5, 9},
        "StopIteration": {12}, "UnicodeEncodeError": {15},
        "UnicodeDecodeError": {16}, "UnicodeError": {15, 16},
        "MemoryError": {1}, "ArithmeticError": {1, 3},
        "LookupError": {4, 6}, "Exception": None, "BaseException": None,
    }

    def s_Raise(self, s):
        if s.exc is None:
            if not self.try_stack or not self.try_stack[-1].get("in_handler"):
                self.err(s, "bare raise outside an except handler")
            return [f"return Err({self.try_stack[-1]['exc']} as i32);"], True
        exc = s.exc
        msg_lines = []
        if isinstance(exc, ast.Call):
            if not isinstance(exc.func, ast.Name) or exc.func.id not in self._EXC_CODES:
                self.err(s, "raise of unsupported exception type")
            code = self._EXC_CODES[exc.func.id]
            if len(exc.args) > 1 or exc.keywords:
                self.err(s, "raise with multiple arguments")
            if exc.args:
                mc, mt = self.ex(exc.args[0])
                if mt == CHAR:
                    mc = f"vec![{mc}]"
                elif mt == STR:
                    mc = f"({mc}).to_vec()"
                elif mt in (INT, FLOAT, BOOL):
                    mc = f"str_of_{'i' if mt == INT else 'f' if mt == FLOAT else 'b'}({mc})"
                else:
                    self.err(s, "exception message must be a string")
                self._ensure_excmsg()
                msg_lines = [f"__excmsg = {mc};"]
        elif isinstance(exc, ast.Name) and exc.id in self._EXC_CODES:
            code = self._EXC_CODES[exc.id]
        else:
            self.err(s, "raise of unsupported exception")
        if s.cause is not None:
            cc, ct = self.ex(s.cause)
            msg_lines.append(f"let _ = {cc};")
        return msg_lines + [f"return Err({code});"], True

    def _ensure_excmsg(self):
        if "__excmsg" not in self.vars:
            self.vars["__excmsg"] = STR
            if self.defined is not ALL:
                self.defined.add("__excmsg")

    def s_Assert(self, s):
        lines = []
        if s.msg is not None:
            mc, mt = self.ex(s.msg)
            if mt == CHAR:
                mc = f"vec![{mc}]"
            elif mt == STR:
                mc = f"({mc}).to_vec()"
            else:
                self.err(s, "assert message must be a string")
            self._ensure_excmsg()
            lines.append(f"if !({self.truth(s.test)}) {{ __excmsg = {mc}; return Err(8); }}")
            return lines, False
        return [f"if !({self.truth(s.test)}) {{ return Err(8); }}"], False

    def s_Expr(self, s):
        v = s.value
        if isinstance(v, ast.Yield):
            if v.value is None:
                self._set_yield_type(NONE, s)
                return ["__yielded.push(0);"], False
            c, t = self.ex(v.value)
            if t == CHAR:
                c, t = f"vec![{c}]", STR
            if isinstance(v.value, ast.Name) and (t in ELEM or _is_dict(t)):
                self.err(s, "yielding a list/dict is not supported")
            self._set_yield_type(t, s)
            if t == STR and isinstance(v.value, ast.Name):
                c = f"({c}).to_vec()"
            return [f"__yielded.push({c});"], False
        if isinstance(v, ast.YieldFrom):
            return self._yield_from(s, v), False
        if isinstance(v, ast.Call):
            c, t = self.ex(v)
            return [f"let _ = {c};"], False
        if isinstance(v, ast.Constant):
            return [], False
        self.err(s, "expression statements are not supported")

    def _set_yield_type(self, t, node):
        if t not in (INT, FLOAT, BOOL, STR, NONE):
            self.err(node, f"yielding {t} is not supported "
                           "(int/float/bool/str/None)")
        if self.yield_type is None:
            self.yield_type = t
        elif self.yield_type != t:
            self.err(node, f"generator yields both {self.yield_type} and {t}")

    def _range_args(self, it):
        if it.keywords or not 1 <= len(it.args) <= 3:
            self.err(it, "range() takes 1-3 arguments")
        parts = []
        for a in it.args:
            c, t = self.ex(a)
            if t != INT:
                self.err(it, "range() arguments must be int")
            parts.append(f"({c})")
        if len(parts) == 1:
            return "0", parts[0], "1"
        if len(parts) == 2:
            return parts[0], parts[1], "1"
        return parts[0], parts[1], parts[2]

    def _yield_from(self, s, v):
        it = v.value
        if isinstance(it, ast.Call) and isinstance(it.func, ast.Name) \
                and it.func.id == "range":
            self._set_yield_type(INT, s)
            lo, hi, step = self._range_args(it)
            k = self.fresh("i")
            return [f"{{ if ({step}) == 0 {{ return Err(2); }} "
                    f"let mut {k} = {lo}; while if ({step}) > 0 "
                    f"{{ {k} < ({hi}) }} else {{ {k} > ({hi}) }} "
                    f"{{ __yielded.push({k}); {k} = ck({k}.checked_add({step}))?; }} }}"]
        if isinstance(it, ast.Name) and self.vars.get(it.id) in ELEM:
            nm, lt = it.id, self.vars[it.id]
            self.need_defined(nm, s)
            self._set_yield_type(ELEM[lt], s)
            if lt == LSTR:
                return [f"__yielded.extend({nm}.iter().cloned());"]
            return [f"__yielded.extend({nm}.iter().copied());"]
        ref = self._str_ref(it)
        if ref is not None:
            setup, refcode = ref
            self._set_yield_type(STR, s)
            return [f"{{ {setup}__yielded.extend(({refcode}).iter().map(|&c| vec![c])); }}"]
        nm = self._dict_name(it)
        if nm is not None:
            kt, _ = _dict_kv(self.vars[nm])
            self._set_yield_type(kt, s)
            if kt == INT:
                return [f"__yielded.extend({nm}.k.iter().copied());"]
            k = self.fresh("i")
            return [f"for {k} in 0..{nm}.v.len() {{ "
                    f"__yielded.push(dict_key_str(&{nm}.kd, &{nm}.ko, {k}).to_vec()); }}"]
        if isinstance(it, ast.GeneratorExp):
            vec, lt = self._comprehension(it)
            self._set_yield_type(ELEM[lt], s)
            return [f"__yielded.extend({vec});"]
        self.err(s, "yield from needs a list, str, range, dict or generator expression")

    def s_Return(self, s):
        if s.value is None:
            if self.ret is None:
                self.ret = NONE
            elif self.ret != NONE:
                self.err(s, f"function returns both {self.ret} and none")
            lines = self._flow_exit(1)
            return (lines if lines else ["return Ok(());"]), True
        if isinstance(s.value, ast.List) or (isinstance(s.value, ast.BinOp)
                and isinstance(s.value.op, ast.Mult)
                and (isinstance(s.value.left, ast.List) or isinstance(s.value.right, ast.List))):
            hint = self.ret if self.ret in ELEM else None
            c, t = self.list_expr(s.value, hint)
        else:
            c, t = self.ex(s.value)
        if t == CHAR:
            c, t = f"vec![{c}]", STR
        if t in ELEM and isinstance(s.value, ast.Name) and s.value.id in self.arg_set:
            c = f"({c}).clone()"  # returning an argument: copy, never alias caller's list
        if t == STR and isinstance(s.value, ast.Name):
            c = f"({c}).to_vec()"
        if _is_dict(t) and isinstance(s.value, ast.Name):
            c = f"({c}).clone()"
        if t not in SCALARS and t not in (STR, LINT, LFLT, LSTR, BYTES, NONE) \
                and not _is_tuple(t) and not _is_dict(t):
            self.err(s, "unsupported return type")
        if self.ret is None:
            self.ret = t
        elif self.ret != t:
            self.err(s, f"function returns both {self.ret} and {t}; return one consistent type")
        if self.try_stack:
            ctx = self.try_stack[-1]
            if ctx.get("ret_var") is None:
                rv = self.fresh("ret")
                ctx["ret_var"] = rv
                self.vars[rv] = t
                if self.defined is not ALL:
                    self.defined.add(rv)
            return [f"{ctx['ret_var']} = {c};"] + self._flow_exit(1), True
        return [f"return Ok({c});"], True

    def need_defined(self, name, node):
        if self.defined is not ALL and name not in self.defined:
            self.err(node, f"variable '{name}' may be used before assignment")

    def assign_value(self, node, target, value) -> List[str]:
        if isinstance(target, ast.Name):
            return self.assign_name(node, target.id, value)
        if isinstance(target, ast.Subscript):
            if not isinstance(target.value, ast.Name):
                self.err(node, "unsupported subscript assignment")
            nm = target.value.id
            t = self.vars.get(nm)
            self.need_defined(nm, node)
            if _is_dict(t):
                kt, vt = _dict_kv(t)
                vc, vty = self.ex(value)
                if vty != vt:
                    if vt == FLOAT and vty == INT:
                        vc = f"({vc} as f64)"
                    else:
                        self.err(node, f"cannot store {vty} into {t}")
                if kt == INT:
                    kc, kty = self.ex(target.slice)
                    if kty == BOOL:
                        kc = f"({kc} as i64)"
                    elif kty != INT:
                        self.err(node, "dict key must be int")
                    return [f"{nm}.set({kc}, {vc});"]
                ref = self._str_ref(target.slice)
                if ref is not None:
                    setup, refcode = ref
                    return [f"{{ {setup}{nm}.set({refcode}, {vc}); }}"]
                kc, kty = self.ex(target.slice)
                if kty != CHAR:
                    self.err(node, "dict key must be str")
                return [f"{nm}.set(&[{kc}], {vc});"]
            if t in (STR, BYTES):
                self.err(node, "strings/bytes are immutable")
            if t not in ELEM:
                self.err(node, f"'{nm}' is not a list or dict")
            if isinstance(target.slice, ast.Slice):
                # slice assignment
                items = self._iterable_vec(value, ELEM[t], node)
                sl = target.slice
                def bound(nd):
                    if nd is None or (isinstance(nd, ast.Constant) and nd.value is None):
                        return "None"
                    c, bt = self.ex(nd)
                    if bt == BOOL:
                        c = f"({c} as i64)"
                    elif bt != INT:
                        self.err(node, "slice bounds must be int or None")
                    return f"Some({c})"
                return [f"slice_assign(&mut {nm}, {bound(sl.lower)}, {bound(sl.upper)}, "
                        f"{bound(sl.step)}, {items})?;"]
            ic, it = self.ex(target.slice)
            if it == BOOL:
                ic = f"({ic} as i64)"
            elif it != INT:
                self.err(node, "list index must be int")
            vc, vt = self.ex(value)
            if vt == CHAR and ELEM[t] == STR:
                vc = f"vec![{vc}]"
            elif vt != ELEM[t]:
                if ELEM[t] == FLOAT and vt == INT:
                    vc = f"({vc} as f64)"
                else:
                    self.err(node, f"cannot store {vt} into {t}")
            k = self.fresh("i")
            return [f"let {k} = ix({ic}, {nm}.len())?;",
                    f"{nm}[{k}] = {vc};"]
        if isinstance(target, ast.Tuple):
            self.err(node, "tuple assignment target here is not supported")
        self.err(node, "unsupported assignment target")

    def _iterable_vec(self, node, elem_t, err_node):
        """Rust Vec<elem> code from an iterable expression (list/str/dict
        keys/range/list literal), for extend/slice-assign/join etc."""
        if isinstance(node, ast.List):
            if not node.elts:
                return f"Vec::<{_rs(elem_t)}>::new()"
            codes = []
            for e in node.elts:
                c, t = self.ex(e)
                if t == CHAR and elem_t == STR:
                    c = f"vec![{c}]"
                elif t != elem_t:
                    if elem_t == FLOAT and t == INT:
                        c = f"({c} as f64)"
                    else:
                        self.err(err_node, f"iterable element {t} does not match {elem_t}")
                codes.append(c)
            return f"vec![{', '.join(codes)}]"
        ref = self._list_ref(node)
        if ref is not None:
            setup, refcode, lt = ref
            if ELEM[lt] != elem_t:
                self.err(err_node, f"iterable element {ELEM[lt]} does not match {elem_t}")
            return f"{{ {setup}({refcode}).to_vec() }}"
        sref = self._str_ref(node)
        if sref is not None:
            if elem_t != STR:
                self.err(err_node, "iterating a string gives str elements")
            setup, refcode = sref
            return (f"{{ {setup}({refcode}).iter().map(|&c| vec![c]).collect::<Vec<Vec<u32>>>() }}")
        nm = self._dict_name(node)
        if nm is not None:
            kt, vt = _dict_kv(self.vars[nm])
            if kt != elem_t:
                self.err(err_node, "dict keys do not match element type")
            if kt == INT:
                return f"{nm}.k.clone()"
            return (f"(0..{nm}.v.len()).map(|j| dict_key_str(&{nm}.kd, &{nm}.ko, j).to_vec())"
                    f".collect::<Vec<Vec<u32>>>()")
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) \
                and node.func.id == "range" and not node.keywords and 1 <= len(node.args) <= 3:
            if elem_t != INT:
                self.err(err_node, "range() gives int elements")
            parts = []
            for a in node.args:
                c, t = self.ex(a)
                if t != INT:
                    self.err(err_node, "range() arguments must be int")
                parts.append(c)
            if len(parts) == 1:
                start, stop, step = "0i64", parts[0], "1i64"
            elif len(parts) == 2:
                start, stop, step = parts[0], parts[1], "1i64"
            else:
                start, stop, step = parts
            o, i, e, st = self.fresh("v"), self.fresh("i"), self.fresh("e"), self.fresh("s")
            return (f"{{ let mut {o}: Vec<i64> = Vec::new(); let mut {i}: i64 = {start}; "
                    f"let {e}: i64 = {stop}; let {st}: i64 = {step}; "
                    f"if {st} == 0 {{ return Err(2); }} "
                    f"while if {st} > 0 {{ {i} < {e} }} else {{ {i} > {e} }} "
                    f"{{ {o}.push({i}); match {i}.checked_add({st}) "
                    f"{{ Some(v) => {i} = v, None => break }} }} {o} }}")
        # generator expression / list comprehension producing elem_t
        if isinstance(node, (ast.GeneratorExp, ast.ListComp)):
            code, t = self._comprehension(node)
            if t not in ELEM or ELEM[t] != elem_t:
                self.err(err_node, "comprehension element type does not match")
            return code
        c, t = self.ex(node)
        if t in ELEM and ELEM[t] == elem_t:
            return f"({c}).clone()"
        self.err(err_node, "unsupported iterable")

    def assign_name(self, node, nm, value) -> List[str]:
        if isinstance(value, ast.List) or (isinstance(value, ast.BinOp) and isinstance(value.op, ast.Mult)
                                          and (isinstance(value.left, ast.List) or isinstance(value.right, ast.List))):
            code, t = self.list_expr(value, self.vars.get(nm))
            if nm in self.arg_set:
                self.err(node, f"rebinding list argument '{nm}' is not supported")
            self.declare(node, nm, t)
            return [f"{nm} = {code};"]
        c, t = self.ex(value)
        if t in ELEM and isinstance(value, ast.Name):
            self.err(node, "assigning one list variable to another (aliasing) is not supported; "
                           "use xs.copy() or xs[:] for a copy")
        if _is_dict(t) and isinstance(value, ast.Name):
            self.err(node, "assigning one dict variable to another (aliasing) is not supported; "
                           "use d.copy() for a copy")
        if t == STR:
            c = f"({c}).to_vec()"
        if t == CHAR:
            c, t = f"vec![{c}]", STR
        if nm in self.arg_set and (t in ELEM or _is_dict(t)):
            self.err(node, f"rebinding container argument '{nm}' is not supported")
        self.declare(node, nm, t)
        return [f"{nm} = {c};"]

    def list_expr(self, value, hint=None):
        if isinstance(value, ast.List):
            if not value.elts:
                if hint in ELEM:
                    return "Vec::new()", hint
                self.err(value, "empty list literal needs a type: write `x: list[int] = []`")
            codes = []
            for e in value.elts:
                c, t = self.ex(e)
                if t == CHAR:
                    c, t = f"vec![{c}]", STR
                elif t == STR:
                    c = f"({c}).to_vec()"
                codes.append((c, t))
            et = codes[0][1]
            if et not in LISTOF or any(t != et for _, t in codes):
                self.err(value, "list literals must contain only ints, only floats or only strings")
            return f"vec![{', '.join(c for c, _ in codes)}]", LISTOF[et]
        left, right = value.left, value.right
        lst, cnt = (left, right) if isinstance(left, ast.List) else (right, left)
        if len(lst.elts) != 1:
            self.err(value, "only [x] * n list repetition is supported")
        ec, et = self.ex(lst.elts[0])
        if et == CHAR:
            ec, et = f"vec![{ec}]", STR
        elif et == STR:
            ec = f"({ec}).to_vec()"
        if et not in LISTOF:
            self.err(value, "list elements must be int, float or str")
        cc, ct = self.ex(cnt)
        if ct != INT:
            self.err(value, "list repetition count must be int")
        return f"mk_vec({ec}, {cc})?", LISTOF[et]

    def s_Assign(self, s):
        lines: List[str] = []
        if len(s.targets) == 1 and isinstance(s.targets[0], ast.Tuple):
            tgt = s.targets[0]
            if (isinstance(s.value, ast.Call) and isinstance(s.value.func, ast.Name)
                    and s.value.func.id == "divmod" and len(s.value.args) == 2
                    and not s.value.keywords and len(tgt.elts) == 2
                    and all(isinstance(e, ast.Name) for e in tgt.elts)):
                ac, at = self.ex(s.value.args[0])
                bc, bt = self.ex(s.value.args[1])
                if at == INT and bt == INT:
                    q, r = self.fresh("q"), self.fresh("r")
                    lines = [f"let {q} = fdiv_i({ac}, {bc})?;",
                             f"let {r} = mod_i({ac}, {bc})?;"]
                    typ = INT
                elif at in (INT, FLOAT) and bt in (INT, FLOAT):
                    a2 = f"({ac} as f64)" if at == INT else ac
                    b2 = f"({bc} as f64)" if bt == INT else bc
                    q, r = self.fresh("q"), self.fresh("r")
                    lines = [f"let ({q}, {r}) = divmod_f({a2}, {b2})?;"]
                    typ = FLOAT
                else:
                    self.err(s, "divmod() needs numbers")
                for e, k in zip(tgt.elts, (q, r)):
                    self.declare(s, e.id, typ)
                    lines.append(f"{e.id} = {k};")
                return lines, False
            if not all(isinstance(e, ast.Name) for e in tgt.elts):
                self.err(s, "tuple assignment targets must be simple names")
            if isinstance(s.value, ast.Tuple):
                if len(s.value.elts) != len(tgt.elts):
                    # Statically known mismatch: re-run in Python for the
                    # genuine ValueError (after evaluating the RHS, like
                    # CPython does).
                    for e in s.value.elts:
                        c, t = self.ex(e)
                        lines.append(f"let {self.fresh('u')} = {c};")
                    lines.append("return Err(1);")
                    return lines, True
                tmps = []
                for e in s.value.elts:
                    c, t = self.ex(e)
                    if t == CHAR:
                        c, t = f"vec![{c}]", STR
                    k = self.fresh("u")
                    lines.append(f"let {k} = {c};")
                    tmps.append((k, t))
                for e, (k, t) in zip(tgt.elts, tmps):
                    self.declare(s, e.id, t)
                    lines.append(f"{e.id} = {k};")
                return lines, False
            # Unpack a tuple value: call result, tuple variable, etc.
            c, t = self.ex(s.value)
            if t == LSTR:
                k = self.fresh("u")
                lines.append(f"let {k} = {c};")
                lines.append(f"if {k}.len() != {len(tgt.elts)} {{ return Err(2); }}")
                for i, e in enumerate(tgt.elts):
                    self.declare(s, e.id, STR)
                    lines.append(f"{e.id} = {k}[{i}].clone();")
                return lines, False
            if not _is_tuple(t):
                self.err(s, "only tuple values can be unpacked")
            k = self.fresh("u")
            lines.append(f"let {k} = {c};")
            elems = _tuple_elems(t)
            if len(elems) != len(tgt.elts):
                lines.append("return Err(1);")
                return lines, True
            for i, e in enumerate(tgt.elts):
                self.declare(s, e.id, elems[i])
                lines.append(f"{e.id} = {k}.{i};")
            return lines, False
        if len(s.targets) > 1 and (isinstance(s.value, ast.List)
                                   or (isinstance(s.value, ast.BinOp)
                                       and isinstance(s.value.op, ast.Mult))):
            self.err(s, "chained assignment of a list (a = b = [...]) aliases in Python "
                        "and is not supported")
        for t in s.targets:
            lines += self.assign_value(s, t, s.value)
        return lines, False

    def s_AnnAssign(self, s):
        if s.value is None:
            self.err(s, "annotation without value")
        if isinstance(s.target, ast.Name) and isinstance(s.value, (ast.List, ast.Dict)) \
                and not getattr(s.value, "elts", getattr(s.value, "keys", [])):
            hint = _ann_to_type(ast.unparse(s.annotation))
            if hint is None or (hint not in ELEM and not _is_dict(hint)):
                self.err(s, "empty container annotation must be list[int]/list[float]/"
                            "list[str]/dict[int|str, int|float]")
            self.declare(s, s.target.id, hint)
            init = f"{_rs(hint)}::default()" if _is_dict(hint) else "Vec::new()"
            return [f"{s.target.id} = {init};"], False
        tgt_t = _ann_to_type(ast.unparse(s.annotation))
        lines = self.assign_value(s, s.target, s.value)
        if tgt_t and isinstance(s.target, ast.Name) and self.vars.get(s.target.id) != tgt_t \
                and self.vars.get(s.target.id) in SCALARS:
            self.err(s, f"value does not match annotation {tgt_t}")
        return lines, False

    def s_AugAssign(self, s):
        # list += iterable / list *= n / dict |= dict : in-place mutation
        if isinstance(s.target, ast.Name):
            nm = s.target.id
            t = self.vars.get(nm)
            self.need_defined(nm, s)
            if t in ELEM and isinstance(s.op, ast.Add):
                items = self._iterable_vec(s.value, ELEM[t], s)
                k = self.fresh("v")
                return [f"let {k} = {items}; {nm}.extend({k});"], False
            if t in ELEM and isinstance(s.op, ast.Mult):
                cc, ct = self.ex(s.value)
                if ct == BOOL:
                    cc = f"({cc} as i64)"
                elif ct != INT:
                    self.err(s, "list repetition count must be int")
                a, o, i = self.fresh("v"), self.fresh("v"), self.fresh("i")
                return [f"{{ let {a} = {nm}.clone(); let mut {o}: {_rs(t)} = Vec::new(); "
                        f"let mut {i}: i64 = 0; while {i} < {cc} {{ "
                        f"if {o}.len() + {a}.len() > (1usize << 28) {{ return Err(10); }} "
                        f"{o}.extend({a}.iter().cloned()); {i} += 1; }} "
                        f"{'*' if nm in self.arg_set else ''}{nm} = {o}; }}"], False
            if _is_dict(t) and isinstance(s.op, ast.BitOr):
                return self._dict_update(s, nm, s.value), False
        load = ast.copy_location(
            ast.Name(id=s.target.id, ctx=ast.Load()) if isinstance(s.target, ast.Name) else
            ast.Subscript(value=s.target.value, slice=s.target.slice, ctx=ast.Load()), s)
        if isinstance(s.target, ast.Name):
            self.need_defined(s.target.id, s)
        binop = ast.copy_location(ast.BinOp(left=load, op=s.op, right=s.value), s)
        return self.assign_value(s, s.target, binop), False

    def _dict_update(self, node, nm, arg):
        t = self.vars[nm]
        kt, vt = _dict_kv(t)
        other = self._dict_name(arg)
        lines = []
        if other is not None:
            if self.vars[other] != t:
                self.err(node, "dict update needs matching key/value types")
            k = self.fresh("k")
            if kt == INT:
                lines.append(
                    f"for {k} in 0..{other}.v.len() {{ let __kk = {other}.k[{k}]; "
                    f"let __vv = {other}.v[{k}]; {nm}.set(__kk, __vv); }}")
            else:
                lines.append(
                    f"for {k} in 0..{other}.v.len() {{ "
                    f"let __kk = dict_key_str(&{other}.kd, &{other}.ko, {k}).to_vec(); "
                    f"let __vv = {other}.v[{k}]; {nm}.set(&__kk, __vv); }}")
            return lines
        if isinstance(arg, ast.Dict):
            c, ct = self.ex(arg)
            if ct != t:
                self.err(node, "dict update needs matching key/value types")
            k, o = self.fresh("k"), self.fresh("d")
            if kt == INT:
                lines.append(f"{{ let {o} = {c}; for {k} in 0..{o}.v.len() "
                             f"{{ {nm}.set({o}.k[{k}], {o}.v[{k}]); }} }}")
            else:
                lines.append(f"{{ let {o} = {c}; for {k} in 0..{o}.v.len() "
                             f"{{ let __kk = dict_key_str(&{o}.kd, &{o}.ko, {k}).to_vec(); "
                             f"{nm}.set(&__kk, {o}.v[{k}]); }} }}")
            return lines
        self.err(node, "dict update argument must be a dict variable or literal")

    def s_Delete(self, s):
        lines = []
        for target in s.targets:
            if not isinstance(target, ast.Subscript) or not isinstance(target.value, ast.Name):
                self.err(s, "del is only supported on list/dict items")
            nm = target.value.id
            t = self.vars.get(nm)
            self.need_defined(nm, s)
            if _is_dict(t):
                kt, vt = _dict_kv(t)
                if kt == INT:
                    kc, kty = self.ex(target.slice)
                    if kty == BOOL:
                        kc = f"({kc} as i64)"
                    elif kty != INT:
                        self.err(s, "dict key must be int")
                    lines.append(f"{nm}.del({kc})?;")
                else:
                    ref = self._str_ref(target.slice)
                    if ref is not None:
                        setup, refcode = ref
                        lines.append(f"{{ {setup}{nm}.del({refcode})?; }}")
                    else:
                        kc, kty = self.ex(target.slice)
                        if kty != CHAR:
                            self.err(s, "dict key must be str")
                        lines.append(f"{nm}.del(&[{kc}])?;")
            elif t in ELEM:
                if isinstance(target.slice, ast.Slice):
                    sl = target.slice
                    def bound(nd):
                        if nd is None or (isinstance(nd, ast.Constant) and nd.value is None):
                            return "None"
                        c, bt = self.ex(nd)
                        if bt == BOOL:
                            c = f"({c} as i64)"
                        elif bt != INT:
                            self.err(s, "slice bounds must be int or None")
                        return f"Some({c})"
                    lines.append(f"slice_assign(&mut {nm}, {bound(sl.lower)}, {bound(sl.upper)}, "
                                 f"{bound(sl.step)}, Vec::new())?;")
                else:
                    ic, it = self.ex(target.slice)
                    if it == BOOL:
                        ic = f"({ic} as i64)"
                    elif it != INT:
                        self.err(s, "list index must be int")
                    k = self.fresh("i")
                    lines.append(f"let {k} = ix({ic}, {nm}.len())?; {nm}.remove({k});")
            else:
                self.err(s, "del is only supported on list/dict items")
        return lines, False

    def s_If(self, s):
        cond = self.truth(s.test)
        d0 = None if self.defined is ALL else set(self.defined)
        l1, d1, t1 = self.block(s.body)
        self.defined = None if d0 is ALL else set(d0)
        l2, d2, t2 = self.block(s.orelse) if s.orelse else ([], (None if d0 is ALL else set(d0)), False)
        self.defined = self._meet(d1, d2)
        out = [f"if {cond} {{"] + ["    " + l for l in l1]
        if l2:
            out += ["} else {"] + ["    " + l for l in l2]
        out.append("}")
        return out, (t1 and t2)

    def s_While(self, s):
        if s.orelse:
            self.err(s, "while/else")
        cond = self.truth(s.test)
        d0 = None if self.defined is ALL else set(self.defined)
        self.loop_depth += 1
        body, _, _ = self.block(s.body)
        self.loop_depth -= 1
        self.defined = d0
        out = ["loop {", f"    if !({cond}) {{ break; }}"] + ["    " + l for l in body] + ["}"]
        infinite = (isinstance(s.test, ast.Constant) and s.test.value is True
                    and not any(isinstance(n, ast.Break) for n in ast.walk(ast.Module(body=s.body, type_ignores=[]))))
        return out, infinite

    def s_Try(self, s):
        self._ensure_excmsg()
        flow = self.fresh("flow")
        exc = self.fresh("exc")
        res = self.fresh("res")
        res2 = self.fresh("res")
        self.vars[flow] = INT
        self.vars[exc] = INT
        if self.defined is not ALL:
            self.defined.add(flow)
            self.defined.add(exc)
        d0 = None if self.defined is ALL else set(self.defined)
        ctx = {"flow": flow, "exc": exc, "loop_depth": self.loop_depth,
               "ret_var": None, "in_handler": False}
        # try body in a closure: `?` propagates Err(code) out of the
        # closure; return/break/continue crossing the try set flow flags.
        self.try_stack.append(ctx)
        body, d_try, body_term = self.block(s.body)
        self.try_stack.pop()
        # else body (only on clean completion)
        self.defined = d_try
        ctx2 = dict(ctx)
        self.try_stack.append(ctx2)
        else_lines, d_else, _ = self.block(s.orelse) if s.orelse else ([], d_try, False)
        # handlers
        handler_blocks = []
        handler_terms = []
        for h in s.handlers:
            if h.type is None:
                match_codes = None
            elif isinstance(h.type, ast.Name):
                if h.type.id not in self._EXC_MATCH:
                    self.err(s, f"except {h.type.id} is not supported")
                match_codes = self._EXC_MATCH[h.type.id]
            elif isinstance(h.type, ast.Tuple):
                match_codes = set()
                for e in h.type.elts:
                    if not isinstance(e, ast.Name) or e.id not in self._EXC_MATCH:
                        self.err(s, "unsupported exception type in except tuple")
                    m = self._EXC_MATCH[e.id]
                    if m is None:
                        match_codes = None
                        break
                    match_codes |= m
            else:
                self.err(s, "unsupported except type")
            self.defined = None if d0 is None else set(d0)
            if h.name:
                self.declare(s, h.name, INT)
                self.exc_vars.add(h.name)
            ctx2["in_handler"] = True
            hlines, d_h, h_term = self.block(h.body)
            handler_terms.append(h_term)
            ctx2["in_handler"] = False
            if h.name:
                hlines = [f"{h.name} = {exc};"] + hlines
            handler_blocks.append((match_codes, hlines))
        self.try_stack.pop()
        # share ret_var between ctx/ctx2
        ret_var = ctx.get("ret_var") or ctx2.get("ret_var")
        ctx["ret_var"] = ctx2["ret_var"] = ret_var
        # finally body: outer try context applies
        self.defined = None if d0 is None else set(d0)
        fin_lines, d_fin, fin_term = self.block(s.finalbody) if s.finalbody else ([], d0, False)
        self.defined = d_fin
        out = [f"{flow} = 0;",
               f"let {res}: R<()> = (|| -> R<()> {{"]
        out += ["    " + l for l in body]
        out += ["    Ok(())", "})();"]
        # dispatch closure (else / handlers), same flow treatment
        out.append(f"let {res2}: R<()> = (|| -> R<()> {{")
        out.append(f"    match {res} {{")
        out.append(f"        Ok(()) => {{ if {flow} == 0 {{")
        out += ["            " + l for l in else_lines]
        out.append("        } Ok(()) }")
        out.append(f"        Err(__e) => {{ {exc} = __e as i64; "
                   f"if __excmsg.is_empty() {{ __excmsg = exc_msg({exc}); }}")
        first = True
        for match_codes, hlines in handler_blocks:
            if match_codes is None:
                cond = "__e != 10"
            else:
                cond = " || ".join(f"__e == {c}" for c in sorted(match_codes)) or "false"
            kw = "if" if first else "else if"
            first = False
            out.append(f"            {kw} {cond} {{")
            out += ["                " + l for l in hlines]
            out.append("                Ok(())")
            out.append("            }")
        if handler_blocks:
            out.append("            else { Err(__e) }")
        else:
            out.append("            Err(__e)")
        out.append("        }")
        out.append("    }")
        out.append("})();")
        out += fin_lines
        # propagate unhandled error, then flow actions
        out.append(f"if let Err(__e) = {res2} {{ return Err(__e); }}")
        if ret_var is not None:
            # return through outer try if present
            saved = self.try_stack
            if saved:
                octx = saved[-1]
                if octx.get("ret_var") is None:
                    rv = self.fresh("ret")
                    octx["ret_var"] = rv
                    self.vars[rv] = self.ret
                    if self.defined is not ALL:
                        self.defined.add(rv)
                out.append(f"if {flow} == 1 {{ {octx['ret_var']} = {ret_var}; "
                           f"{octx['flow']} = 1; return Ok(()); }}")
            else:
                out.append(f"if {flow} == 1 {{ return Ok({ret_var}); }}")
        # break/continue through outer try or directly
        for kind, kw in ((2, "break"), (3, "continue")):
            if self.try_stack and self.loop_depth <= self.try_stack[-1]["loop_depth"]:
                octx = self.try_stack[-1]
                out.append(f"if {flow} == {kind} {{ {octx['flow']} = {kind}; return Ok(()); }}")
            elif self.loop_depth:
                out.append(f"if {flow} == {kind} {{ {kw}; }}")
        term = body_term and all(handler_terms) and not s.orelse
        return out, term

    def s_For(self, s):
        if s.orelse:
            self.err(s, "for/else")
        if isinstance(s.target, ast.Tuple):
            return self._for_pair(s)
        if not isinstance(s.target, ast.Name):
            self.err(s, "for-loop target must be a simple name")
        it = s.iter
        tgt = s.target.id
        if isinstance(tgt, str) and tgt in self.arg_set and self.vars[tgt] in ELEM:
            self.err(s, "loop variable shadows a list argument")
        if isinstance(it, ast.Call) and isinstance(it.func, ast.Name) and it.func.id == "range" \
                and not it.keywords and 1 <= len(it.args) <= 3:
            parts = []
            for a in it.args:
                c, t = self.ex(a)
                if t != INT:
                    self.err(s, "range() arguments must be int")
                parts.append(c)
            if len(parts) == 1:
                start, stop, step = "0", parts[0], "1"
            elif len(parts) == 2:
                start, stop, step = parts[0], parts[1], "1"
            else:
                start, stop, step = parts
            i, e, st, dn = self.fresh("i"), self.fresh("e"), self.fresh("s"), self.fresh("dn")
            d0 = set(self.defined) if self.defined is not ALL else ALL
            self.declare(s, tgt, INT)
            self.loop_depth += 1
            body, _, _ = self.block(s.body)
            self.loop_depth -= 1
            self.defined = d0
            out = ["{", f"    let mut {i}: i64 = {start}; let {e}: i64 = {stop}; let {st}: i64 = {step};",
                   f"    if {st} == 0 {{ return Err(2); }}", f"    let mut {dn} = false;",
                   f"    loop {{", f"        if {dn} || !(if {st} > 0 {{ {i} < {e} }} else {{ {i} > {e} }}) {{ break; }}",
                   f"        {tgt} = {i};",
                   f"        match {i}.checked_add({st}) {{ Some(v) => {i} = v, None => {dn} = true }}"]
            out += ["        " + l for l in body] + ["    }", "}"]
            return out, False
        # for c in s  (chars) / for k in d / d.keys() / d.values()
        seq = self._seq_iter(it)
        if seq is not None:
            setup, count, elem_code, et = seq
            k = self.fresh("k")
            d0 = set(self.defined) if self.defined is not ALL else ALL
            self.declare(s, tgt, et)
            self.loop_depth += 1
            body, _, _ = self.block(s.body)
            self.loop_depth -= 1
            self.defined = d0
            out = ["{ " + setup,
                   f"for {k} in 0..{count} {{",
                   f"    {tgt} = {elem_code(k)};"] \
                + ["    " + l for l in body] + ["}", "}"]
            return out, False
        ref = self._list_ref(it)
        if ref is not None:
            setup, refcode, lt = ref
            if isinstance(it, ast.Name) and it.id in self.mutated_lists \
                    and it.id not in self.arg_set:
                self.err(s, f"list '{it.id}' is mutated; iterating a list that changes is not supported")
            k, w = self.fresh("k"), self.fresh("w")
            d0 = set(self.defined) if self.defined is not ALL else ALL
            self.declare(s, tgt, ELEM[lt])
            self.loop_depth += 1
            body, _, _ = self.block(s.body)
            self.loop_depth -= 1
            self.defined = d0
            elem = (f"{w}[{k}].clone()" if ELEM[lt] == STR
                    else f"unsafe {{ *{w}.get_unchecked({k}) }}")
            out = ["{ " + setup + f"let {w} = {refcode};",
                   f"for {k} in 0..{w}.len() {{",
                   f"    {tgt} = {elem};"] \
                + ["    " + l for l in body] + ["}", "}"]
            return out, False
        # for x in tuple (variable or literal, one element type)
        try:
            vc, vt = self.ex(it)
        except Unsupported:
            vc, vt = None, None
        if vt is not None and _is_tuple(vt):
            elems = _tuple_elems(vt)
            if not elems:
                d0 = set(self.defined) if self.defined is not ALL else ALL
                return ["{ }"], False
            if len(set(elems)) != 1 or elems[0] not in (INT, FLOAT):
                self.err(s, "iterating a tuple needs one numeric element type")
            k, w = self.fresh("k"), self.fresh("w")
            d0 = set(self.defined) if self.defined is not ALL else ALL
            self.declare(s, tgt, elems[0])
            self.loop_depth += 1
            body, _, _ = self.block(s.body)
            self.loop_depth -= 1
            self.defined = d0
            arr = "[" + ", ".join(f"{w}.{i}" for i in range(len(elems))) + "]"
            out = [f"{{ let {w} = {vc};",
                   f"for {k} in {arr} {{",
                   f"    {tgt} = {k};"] + ["    " + l for l in body] + ["}", "}"]
            return out, False
        self.err(s, "for loops must iterate over range(...), a list, a slice, a tuple, a str or a dict")


    def _seq_iter(self, it):
        """(setup, count_code, elem_code_fn, elem_type) for iterating a str,
        a dict (keys), d.keys() or d.values(); None otherwise."""
        ref = self._str_ref(it)
        if ref is not None:
            setup, refcode = ref
            w = self.fresh("w")
            return (setup + f"let {w} = {refcode}; ", f"{w}.len()",
                    lambda k: f"unsafe {{ *{w}.get_unchecked({k}) }}", CHAR)
        node, what = it, "keys"
        if isinstance(it, ast.Call) and isinstance(it.func, ast.Attribute) \
                and it.func.attr in ("keys", "values") and not it.args and not it.keywords:
            node, what = it.func.value, it.func.attr
        nm = self._dict_name(node)
        if nm is None:
            return None
        kt, vt = _dict_kv(self.vars[nm])
        if what == "values":
            return ("", f"{nm}.v.len()",
                    lambda k: f"unsafe {{ *{nm}.v.get_unchecked({k}) }}", vt)
        if kt == INT:
            return ("", f"{nm}.k.len()",
                    lambda k: f"unsafe {{ *{nm}.k.get_unchecked({k}) }}", INT)
        return ("", f"{nm}.v.len()",
                lambda k: f"dict_key_str(&{nm}.kd, &{nm}.ko, {k}).to_vec()", STR)

    def _for_pair(self, s):
        """for i, x in enumerate(seq) / for x, y in zip(a, b) / for k, v in d.items()."""
        if len(s.target.elts) != 2 or not all(isinstance(e, ast.Name) for e in s.target.elts):
            self.err(s, "for-loop tuple target must be two names")
        t1, t2 = s.target.elts[0].id, s.target.elts[1].id
        it = s.iter
        # for k, v in d.items()
        if isinstance(it, ast.Call) and isinstance(it.func, ast.Attribute) \
                and it.func.attr == "items" and not it.args and not it.keywords:
            nm = self._dict_name(it.func.value)
            if nm is None:
                self.err(s, "items() is only supported on dict variables")
            kt, vt = _dict_kv(self.vars[nm])
            d0 = set(self.defined) if self.defined is not ALL else ALL
            self.declare(s, t1, kt)
            self.declare(s, t2, vt)
            self.loop_depth += 1
            body, _, _ = self.block(s.body)
            self.loop_depth -= 1
            self.defined = d0
            k = self.fresh("k")
            key_code = (f"unsafe {{ *{nm}.k.get_unchecked({k}) }}" if kt == INT
                        else f"dict_key_str(&{nm}.kd, &{nm}.ko, {k}).to_vec()")
            head = [f"{{ for {k} in 0..{nm}.v.len() {{",
                    f"    {t1} = {key_code};",
                    f"    {t2} = unsafe {{ *{nm}.v.get_unchecked({k}) }};"]
            return head + ["    " + l for l in body] + ["}", "}"], False
        if not (isinstance(it, ast.Call) and isinstance(it.func, ast.Name)
                and it.func.id in ("enumerate", "zip") and not it.keywords):
            self.err(s, "tuple for-loops must iterate over enumerate(...), zip(...) or d.items()")
        kind = it.func.id
        start_code = "0i64"
        if kind == "enumerate":
            if not 1 <= len(it.args) <= 2:
                self.err(s, "enumerate() takes a sequence and optional start")
            seq_nodes = [it.args[0]]
            if len(it.args) == 2:
                sc, st = self.ex(it.args[1])
                if st != INT:
                    self.err(s, "enumerate() start must be int")
                start_code = sc
        else:
            if len(it.args) != 2:
                self.err(s, "zip() takes exactly two sequences")
            seq_nodes = list(it.args)
        seqs = []
        for a in seq_nodes:
            if isinstance(a, ast.Name) and a.id in self.mutated_lists \
                    and a.id not in self.arg_set:
                self.err(s, f"list '{a.id}' is mutated; iterating a list that changes is not supported")
            seq = self._seq_iter(a)
            if seq is None:
                ref = self._list_ref(a)
                if ref is None:
                    self.err(s, f"{kind}() arguments must be lists, slices, strings or dicts")
                setup, refcode, lt = ref
                w = self.fresh("w")
                if ELEM[lt] == STR:
                    elem_fn = (lambda w: lambda k: f"{w}[{k}].clone()")(w)
                else:
                    elem_fn = (lambda w: lambda k: f"unsafe {{ *{w}.get_unchecked({k}) }}")(w)
                seq = (setup + f"let {w} = {refcode}; ", f"{w}.len()",
                       elem_fn, ELEM[lt])
            seqs.append(seq)
        d0 = set(self.defined) if self.defined is not ALL else ALL
        if kind == "enumerate":
            self.declare(s, t1, INT)
            self.declare(s, t2, seqs[0][3])
        else:
            self.declare(s, t1, seqs[0][3])
            self.declare(s, t2, seqs[1][3])
        self.loop_depth += 1
        body, _, _ = self.block(s.body)
        self.loop_depth -= 1
        self.defined = d0
        k, n = self.fresh("k"), self.fresh("n")
        setups = "".join(q[0] for q in seqs)
        if kind == "enumerate":
            head = ["{ " + setups + f"let mut {k}: usize = 0; let {n} = {seqs[0][1]};",
                    f"while {k} < {n} {{",
                    f"    {t1} = ck(({start_code}).checked_add({k} as i64))?;",
                    f"    {t2} = {seqs[0][2](k)};",
                    f"    {k} += 1;"]
        else:
            head = ["{ " + setups + f"let mut {k}: usize = 0;",
                    f"let {n} = std::cmp::min({seqs[0][1]}, {seqs[1][1]});",
                    f"while {k} < {n} {{",
                    f"    {t1} = {seqs[0][2](k)};",
                    f"    {t2} = {seqs[1][2](k)};",
                    f"    {k} += 1;"]
        return head + ["    " + l for l in body] + ["}", "}"], False

    # ---- expressions --------------------------------------------------------
    def truth(self, node) -> str:
        c, t = self.ex(node)
        if t == BOOL:
            return f"({c})"
        if t == INT:
            return f"({c} != 0)"
        if t == FLOAT:
            return f"({c} != 0.0)"
        if t in ELEM or t in (STR, BYTES):
            return f"({c}.len() != 0)"
        if t == NONE:
            return "false"
        if t == CHAR:
            return "true"
        if _is_dict(t):
            nm = node.id if isinstance(node, ast.Name) else None
            if nm is None:
                self.err(node, "dict truthiness needs a dict variable")
            return f"({nm}.v.len() != 0)"
        if _is_tuple(t):
            return "true" if _tuple_elems(t) else "false"
        self.err(node, "cannot use this value as a condition")

    def ex(self, node) -> Tuple[str, str]:
        m = getattr(self, "e_" + type(node).__name__, None)
        if m is None:
            self.err(node, f"unsupported expression '{type(node).__name__}'")
        return m(node)

    def e_Constant(self, n):
        v = n.value
        if v is True or v is False:
            return ("true" if v else "false"), BOOL
        if type(v) is int:
            if not (MIN_I64 <= v <= MAX_I64):
                self.err(n, "integer constant too large for i64")
            return (f"({v}i64)" if v >= 0 else f"({v}i64)"), INT
        if type(v) is float:
            return _fmt_float(v), FLOAT
        if type(v) is str:
            pts = ", ".join(f"{ord(ch)}u32" for ch in v)
            return f"vec![{pts}]", STR
        if type(v) is bytes:
            pts = ", ".join(f"{b}u8" for b in v)
            return f"vec![{pts}]", BYTES
        if v is None:
            return "()", NONE
        self.err(n, f"unsupported constant {v!r}")

    def e_Name(self, n):
        nm = n.id
        if nm in self.vars:
            self.need_defined(nm, n)
            return nm, self.vars[nm]
        ok, val = self.lookup_free(nm)
        if ok:
            if type(val) is bool:
                self.crate.guards.append((nm, val, self.jf._py))
                return ("true" if val else "false"), BOOL
            if type(val) is int and MIN_I64 <= val <= MAX_I64:
                self.crate.guards.append((nm, val, self.jf._py))
                return f"({val}i64)", INT
            if type(val) is float:
                self.crate.guards.append((nm, val, self.jf._py))
                return _fmt_float(val), FLOAT
            if type(val) is str:
                self.crate.guards.append((nm, val, self.jf._py))
                pts = ", ".join(f"{ord(ch)}u32" for ch in val)
                return f"vec![{pts}]", STR
        if nm in ("True", "False"):
            return nm.lower(), BOOL
        self.err(n, f"name '{nm}' is not a local variable or a numeric constant")

    def e_UnaryOp(self, n):
        c, t = self.ex(n.operand)
        if isinstance(n.op, ast.Not):
            return f"(!{self.truth(n.operand)})", BOOL
        if t == BOOL:
            self.err(n, "arithmetic on bool")
        if t not in (INT, FLOAT):
            self.err(n, "unary operator on non-number")
        if isinstance(n.op, ast.USub):
            return (f"ck({c}.checked_neg())?", INT) if t == INT else (f"(-{c})", FLOAT)
        if isinstance(n.op, ast.UAdd):
            return c, t
        if isinstance(n.op, ast.Invert) and t == INT:
            return f"(!{c})", INT
        self.err(n, "unsupported unary operator")

    def num_pair(self, n, lc, lt, rc, rt):
        for t in (lt, rt):
            if t not in (INT, FLOAT):
                self.err(n, f"operator not supported for {lt} and {rt}")
        if lt == rt:
            return lc, rc, lt
        lc = f"({lc} as f64)" if lt == INT else lc
        rc = f"({rc} as f64)" if rt == INT else rc
        return lc, rc, FLOAT

    def e_BinOp(self, n):
        # String concatenation / repetition (chars are 1-char strings).
        lt0 = self.vars.get(n.left.id) if isinstance(n.left, ast.Name) else None
        rt0 = self.vars.get(n.right.id) if isinstance(n.right, ast.Name) else None
        strish = (STR, CHAR)
        if isinstance(n.op, ast.Add) and (lt0 in strish or rt0 in strish
                or (isinstance(n.left, ast.Constant) and type(n.left.value) is str)
                or (isinstance(n.right, ast.Constant) and type(n.right.value) is str)
                or (isinstance(n.left, ast.Subscript) and isinstance(n.left.slice, ast.Slice))
                or (isinstance(n.right, ast.Subscript) and isinstance(n.right.slice, ast.Slice))):
            def as_vec(node):
                ref = self._str_ref(node)
                if ref is not None:
                    setup, refcode = ref
                    return setup, f"({refcode}).to_vec()"
                c, t = self.ex(node)
                if t == CHAR:
                    return "", f"vec![{c}]"
                if t == STR:
                    return "", f"({c}).to_vec()"
                self.err(n, f"cannot concatenate str and {t}")
            ls, lv = as_vec(n.left)
            rs, rv = as_vec(n.right)
            a, b = self.fresh("s"), self.fresh("s")
            return (f"{{ {ls}{rs}let mut {a} = {lv}; let {b} = {rv}; "
                    f"{a}.extend_from_slice(&{b}); {a} }}"), STR
        if isinstance(n.op, ast.Mult) and (lt0 in strish or rt0 in strish
                or (isinstance(n.left, ast.Constant) and type(n.left.value) is str)
                or (isinstance(n.right, ast.Constant) and type(n.right.value) is str)):
            s_node, n_node = (n.left, n.right) if (lt0 in strish or isinstance(n.left, ast.Constant)) \
                else (n.right, n.left)
            ref = self._str_ref(s_node)
            if ref is not None:
                setup, refcode = ref
                base = f"({refcode}).to_vec()"
            else:
                c, t = self.ex(s_node)
                if t != CHAR:
                    self.err(n, "string repetition needs a string")
                setup, base = "", f"vec![{c}]"
            cc, ct = self.ex(n_node)
            if ct == BOOL:
                cc = f"({cc} as i64)"
            elif ct != INT:
                self.err(n, "string repetition count must be int")
            a, o, i = self.fresh("s"), self.fresh("s"), self.fresh("i")
            return (f"{{ {setup}let {a} = {base}; let mut {o}: Vec<u32> = Vec::new(); "
                    f"let mut {i}: i64 = 0; while {i} < {cc} {{ "
                    f"if {o}.len() + {a}.len() > (1usize << 28) {{ return Err(1); }} "
                    f"{o}.extend_from_slice(&{a}); {i} += 1; }} {o} }}"), STR
        if isinstance(n.op, (ast.Add, ast.Mult)):
            lref = self._list_ref(n.left)
            rref = self._list_ref(n.right)
            if isinstance(n.op, ast.Add) and (lref or rref):
                if not (lref and rref) or lref[2] != rref[2]:
                    self.err(n, "list concatenation needs two lists of the same element type")
                a = self.fresh("v")
                return (f"{{ {lref[0]}{rref[0]}let mut {a} = ({lref[1]}).to_vec(); "
                        f"{a}.extend_from_slice({rref[1]}); {a} }}"), lref[2]
            if isinstance(n.op, ast.Mult) and (lref or rref):
                ref, other = (lref, n.right) if lref else (rref, n.left)
                cc, ct = self.ex(other)
                if ct == BOOL:
                    cc = f"({cc} as i64)"
                elif ct != INT:
                    self.err(n, "list repetition count must be int")
                a, o, i = self.fresh("v"), self.fresh("v"), self.fresh("i")
                return (f"{{ {ref[0]}let {a} = ({ref[1]}).to_vec(); "
                        f"let mut {o}: {_rs(ref[2])} = Vec::new(); let mut {i}: i64 = 0; "
                        f"while {i} < {cc} {{ if {o}.len() + {a}.len() > (1usize << 28) "
                        f"{{ return Err(1); }} {o}.extend_from_slice(&{a}); {i} += 1; }} {o} }}"), ref[2]
        if isinstance(n.left, ast.List) or isinstance(n.right, ast.List):
            self.err(n, "list literals are only supported in assignment or return")
        lc, lt = self.ex(n.left)
        rc, rt = self.ex(n.right)
        op = n.op
        if lt == BOOL and rt == BOOL and isinstance(op, (ast.BitAnd, ast.BitOr, ast.BitXor)):
            s = {ast.BitAnd: "&", ast.BitOr: "|", ast.BitXor: "^"}[type(op)]
            return f"({lc} {s} {rc})", BOOL
        if lt == BOOL or rt == BOOL:
            self.err(n, "arithmetic on bool")
        if isinstance(op, (ast.BitAnd, ast.BitOr, ast.BitXor, ast.LShift, ast.RShift)):
            if lt != INT or rt != INT:
                self.err(n, "bitwise operators need ints")
            if isinstance(op, ast.BitAnd):
                return f"({lc} & {rc})", INT
            if isinstance(op, ast.BitOr):
                return f"({lc} | {rc})", INT
            if isinstance(op, ast.BitXor):
                return f"({lc} ^ {rc})", INT
            if isinstance(op, ast.LShift):
                return (f"{{ let __a = {lc}; let __b = {rc}; if __b < 0 || __b > 62 {{ return Err(1); }} "
                        f"ck(__a.checked_mul(1i64 << __b))? }}"), INT
            return (f"{{ let __a = {lc}; let __b = {rc}; if __b < 0 {{ return Err(2); }} "
                    f"if __b > 63 {{ if __a < 0 {{ -1i64 }} else {{ 0i64 }} }} else {{ __a >> __b }} }}"), INT
        if isinstance(op, ast.Pow):
            if lt == INT and rt == INT:
                if isinstance(n.right, ast.Constant) and type(n.right.value) is int and 0 <= n.right.value < 2 ** 31:
                    return f"ck({lc}.checked_pow({n.right.value}u32))?", INT
                self.err(n, "int ** int needs a non-negative constant exponent (a negative exponent "
                            "would give a float); use float(x) ** y")
            a, b, _ = self.num_pair(n, lc, lt, rc, rt)
            return f"pow_f({a}, {b})?", FLOAT
        a, b, t = self.num_pair(n, lc, lt, rc, rt)
        if isinstance(op, (ast.Add, ast.Sub, ast.Mult)):
            s = {ast.Add: "+", ast.Sub: "-", ast.Mult: "*"}[type(op)]
            if t == INT:
                meth = {"+": "checked_add", "-": "checked_sub", "*": "checked_mul"}[s]
                return f"ck({a}.{meth}({b}))?", INT
            return f"({a} {s} {b})", FLOAT
        if isinstance(op, ast.Div):
            if lt == INT and rt == INT:
                return f"div_i({lc}, {rc})?", FLOAT
            return f"div_f(({a}) as f64, ({b}) as f64)?", FLOAT
        if isinstance(op, ast.FloorDiv):
            return (f"fdiv_i({a}, {b})?", INT) if t == INT else (f"fdiv_f({a}, {b})?", FLOAT)
        if isinstance(op, ast.Mod):
            return (f"mod_i({a}, {b})?", INT) if t == INT else (f"mod_f({a}, {b})?", FLOAT)
        self.err(n, f"unsupported operator {type(op).__name__}")

    def e_BoolOp(self, n):
        codes = []
        for v in n.values:
            c, t = self.ex(v)
            if t != BOOL:
                self.err(n, "`and`/`or` are only supported between bool expressions "
                            "(Python returns one of the operands otherwise)")
            codes.append(c)
        return "(" + (" && " if isinstance(n.op, ast.And) else " || ").join(f"({c})" for c in codes) + ")", BOOL

    @staticmethod
    def _small_lit(n) -> bool:
        if isinstance(n, ast.UnaryOp) and isinstance(n.op, (ast.USub, ast.UAdd)):
            n = n.operand
        return isinstance(n, ast.Constant) and type(n.value) is int and abs(n.value) < 2 ** 53

    def _contains(self, n, needle_node, hay_node, needle=None):
        """`needle in haystack` code (bool), exact CPython equality.
        needle: pre-evaluated (code, type) for chained comparisons."""
        # str haystack: substring / char membership
        sref = self._str_ref(hay_node)
        if sref is not None:
            setup, refcode = sref
            if needle is not None:
                nc, nt = needle
                if nt == CHAR:
                    part = f"{refcode}.contains(&{nc})"
                elif nt == STR:
                    part = f"str_contains({refcode}, &{nc}[..])"
                else:
                    self.err(n, f"'in <string>' requires string left operand, not {nt}")
            else:
                nref = self._str_ref(needle_node)
                if nref is not None:
                    nsetup, nrefcode = nref
                    setup = nsetup + setup
                    part = f"str_contains({refcode}, {nrefcode})"
                else:
                    nc, nt = self.ex(needle_node)
                    if nt != CHAR:
                        self.err(n, f"'in <string>' requires string left operand, not {nt}")
                    part = f"{refcode}.contains(&{nc})"
            return f"{{ {setup}{part} }}" if setup else part
        # dict haystack: key membership
        nm = self._dict_name(hay_node)
        if nm is not None:
            kt, vt = _dict_kv(self.vars[nm])
            if kt == INT:
                if needle is not None:
                    nc, nt = needle
                else:
                    nc, nt = self.ex(needle_node)
                if nt == BOOL:
                    return f"dict_contains_i(&{nm}.idx, &{nm}.k, {nc} as i64)"
                if nt == INT:
                    return f"dict_contains_i(&{nm}.idx, &{nm}.k, {nc})"
                if nt == FLOAT:
                    return f"dict_contains_f_in_i(&{nm}.idx, &{nm}.k, {nc})"
                if nt in (STR, CHAR):
                    return f"{{ let _ = {nc}; false }}"
                self.err(n, f"membership needle {nt} in dict")
            # str keys
            if needle is not None:
                nc, nt = needle
                if nt == CHAR:
                    return f"dict_contains_str(&{nm}.idx, &{nm}.kd, &{nm}.ko, &[{nc}])"
                if nt == STR:
                    return f"dict_contains_str(&{nm}.idx, &{nm}.kd, &{nm}.ko, &{nc}[..])"
                return f"{{ let _ = {nc}; false }}"
            nref = self._str_ref(needle_node)
            if nref is not None:
                nsetup, nrefcode = nref
                part = f"dict_contains_str(&{nm}.idx, &{nm}.kd, &{nm}.ko, {nrefcode})"
                return f"{{ {nsetup}{part} }}" if nsetup else part
            nc, nt = self.ex(needle_node)
            if nt == CHAR:
                return f"dict_contains_str(&{nm}.idx, &{nm}.kd, &{nm}.ko, &[{nc}])"
            return f"{{ let _ = {nc}; false }}"
        ref = self._list_ref(hay_node)
        if ref is None:
            self.err(n, "membership is only supported on lists, slices, strings and dicts")
        setup, refcode, lt = ref
        if needle is not None:
            nc, nt = needle
        else:
            nc, nt = self.ex(needle_node)
        et = ELEM[lt]
        if nt == BOOL:
            nc = f"({nc} as i64)" if et == INT else f"({nc} as i64 as f64)"
            nt = et
        if nt not in (INT, FLOAT):
            if nt in (STR, CHAR):
                return f"{{ {setup}let _ = {nc}; false }}" if setup else f"{{ let _ = {nc}; false }}"
            self.err(n, f"membership needle must be a number, not {nt}")
        fn = {(INT, INT): "contains_i", (FLOAT, FLOAT): "contains_f",
              (INT, FLOAT): "contains_i_in_f", (FLOAT, INT): "contains_f_in_i"}[(nt, et)]
        if setup:
            return f"{{ {setup}{fn}({refcode}, {nc})? }}"
        return f"{fn}({refcode}, {nc})?"

    def _cmp_pair(self, n, lnode, rnode, lc, lt, rc, rt, op):
        """One comparison (not membership) as Rust bool code."""
        sym = _CMP[type(op)]
        # str / char comparisons: code-point lexicographic == CPython.
        if lt in (STR, CHAR) or rt in (STR, CHAR):
            if lt in (STR, CHAR) and rt in (STR, CHAR):
                def as_slice(node, c, t):
                    if t == CHAR:
                        return "", f"&[{c}]"
                    ref = self._str_ref(node)
                    if ref is not None:
                        return ref
                    return "", f"&({c})[..]"
                ls, lcode = as_slice(lnode, lc, lt)
                rs, rcode = as_slice(rnode, rc, rt)
                part = f"({lcode} {sym} {rcode})"
                return f"{{ {ls}{rs}{part} }}" if (ls or rs) else part
            if isinstance(op, (ast.Eq, ast.NotEq)):
                other = rc if lt in (STR, CHAR) else lc
                return f"{{ let _ = {other}; {'false' if isinstance(op, ast.Eq) else 'true'} }}"
            self.err(n, f"ordering comparison between {lt} and {rt} (TypeError in Python)")
        if _is_dict(lt) or _is_dict(rt):
            self.err(n, "comparing dicts is not supported")
        if lt != rt:
            if {lt, rt} == {INT, FLOAT} and self._small_lit(lnode if lt == INT else rnode):
                lc = f"({lc} as f64)" if lt == INT else lc
                rc = f"({rc} as f64)" if rt == INT else rc
            elif isinstance(op, (ast.Eq, ast.NotEq)) and BOOL not in (lt, rt):
                # e.g. 1 == (1,2): False in CPython, exact.
                return "false" if isinstance(op, ast.Eq) else "true"
            else:
                self.err(n, f"comparing {lt} with {rt} is not supported exactly "
                            f"(compare values of the same type)")
        return f"({lc} {sym} {rc})"

    def e_Compare(self, n):
        nodes = [n.left] + n.comparators
        if any(isinstance(op, (ast.In, ast.NotIn)) for op in n.ops):
            parts = []
            temps = []
            codes = []
            for i, node in enumerate(nodes):
                if i > 0 and isinstance(n.ops[i - 1], (ast.In, ast.NotIn)):
                    codes.append(None)
                else:
                    codes.append(self.ex(node))
            names = []
            for i, item in enumerate(codes):
                if item is None:
                    names.append(None)
                    continue
                c, t = item
                if t in ELEM or _is_dict(t):
                    self.err(n, "comparing lists/dicts in a chained comparison")
                if len(n.ops) > 1:
                    nm = self.fresh("c")
                    temps.append(f"let {nm} = {c}.to_vec();" if t == STR else f"let {nm} = {c};")
                    names.append((nm, t))
                else:
                    names.append(item)
            for i, op in enumerate(n.ops):
                if isinstance(op, (ast.In, ast.NotIn)):
                    if len(n.ops) == 1:
                        part = self._contains(n, nodes[i], nodes[i + 1])
                    else:
                        part = self._contains(n, nodes[i], nodes[i + 1], needle=names[i])
                    parts.append(f"(!{part})" if isinstance(op, ast.NotIn) else part)
                elif type(op) in _CMP:
                    if names[i] is None or names[i + 1] is None:
                        self.err(n, "comparing a list in a chained comparison")
                    (lc, lt), (rc, rt) = names[i], names[i + 1]
                    parts.append(self._cmp_pair(n, nodes[i], nodes[i + 1], lc, lt, rc, rt, op))
                else:
                    self.err(n, "`is` comparisons are not supported")
            if temps:
                return "{ " + " ".join(temps) + " " + " && ".join(f"({x})" for x in parts) + " }", BOOL
            return parts[0], BOOL
        items = [self.ex(x) for x in nodes]
        for i, (c, t) in enumerate(items):
            if t in ELEM:
                self.err(n, "comparing lists")
            if _is_tuple(t):
                if len(n.ops) != 1 or not isinstance(n.ops[0], (ast.Eq, ast.NotEq)):
                    self.err(n, "only == and != are supported for tuples")
                other = items[1 - i][1] if len(items) == 2 else None
                if other != t or any(e == FLOAT for e in _tuple_elems(t)):
                    self.err(n, "tuple comparison needs matching int/bool element types")
        if len(n.ops) == 1:
            (lc, lt), (rc, rt) = items
            return self._cmp_pair(n, nodes[0], nodes[1], lc, lt, rc, rt, n.ops[0]), BOOL
        names = [self.fresh("c") for _ in items]
        lets = " ".join(f"let {nm} = {c}.to_vec();" if t == STR else f"let {nm} = {c};"
                        for nm, (c, t) in zip(names, items))
        conds = " && ".join(
            "(" + self._cmp_pair(n, nodes[i], nodes[i + 1], names[i], items[i][1],
                                 names[i + 1], items[i + 1][1], op) + ")"
            for i, op in enumerate(n.ops))
        return f"{{ {lets} {conds} }}", BOOL

    def e_IfExp(self, n):
        cond = self.truth(n.test)
        a, at = self.ex(n.body)
        b, bt = self.ex(n.orelse)
        if at != bt or (at not in SCALARS and at not in (STR, CHAR) and not _is_tuple(at)):
            self.err(n, "both branches of a conditional expression must have the same type")
        if at == STR:
            a, b = f"({a}).to_vec()", f"({b}).to_vec()"
        return f"(if {cond} {{ {a} }} else {{ {b} }})", at

    def e_Tuple(self, n):
        codes = []
        for e in n.elts:
            c, t = self.ex(e)
            if t == NONE or t == CHAR:
                if t == CHAR:
                    c, t = f"vec![{c}]", STR
                else:
                    self.err(n, "tuples containing None are not supported")
            if isinstance(e, ast.Name) and (t in ELEM or _is_dict(t)):
                c = f"{e.id}.clone()"
            codes.append((c, t))
        body = ", ".join(c for c, _ in codes) + ("," if len(codes) == 1 else "")
        return f"({body})", _tuple_type([t for _, t in codes])

    def e_List(self, n):
        return self.list_expr(n)

    def e_Dict(self, n):
        if not n.keys:
            self.err(n, "empty dict literal needs a type: write `d: dict[int, int] = {}`")
        pairs = []
        kt = vt = None
        for kn, vn in zip(n.keys, n.values):
            if kn is None:
                self.err(n, "dict unpacking {**d} is not supported")
            kc, kty = self.ex(kn)
            if kty == CHAR:
                kc, kty = f"vec![{kc}]", STR
            elif kty == STR:
                kc = f"({kc}).to_vec()"
            elif kty == BOOL:
                kc, kty = f"({kc} as i64)", INT
            vc, vty = self.ex(vn)
            if kty not in (INT, STR) or vty not in (INT, FLOAT):
                self.err(n, "dict literals need int/str keys and int/float values")
            if kt is None:
                kt, vt = kty, vty
            elif (kty, vty) != (kt, vt):
                if vt == FLOAT and vty == INT and kty == kt:
                    vc = f"({vc} as f64)"
                else:
                    self.err(n, "dict literal key/value types must be consistent")
            pairs.append((kc, vc))
        t = _dict_type(kt, vt)
        d = self.fresh("d")
        lines = [f"let mut {d} = {_rs(t)}::default();"]
        for kc, vc in pairs:
            if kt == INT:
                lines.append(f"{d}.set({kc}, {vc});")
            else:
                lines.append(f"{d}.set(&{kc}, {vc});")
        return "{ " + " ".join(lines) + f" {d} }}", t

    def _comprehension(self, n):
        """[expr for x in iter if cond] / (expr for ...) -> Vec code.
        Single generator clause; nested clauses via recursion on elt."""
        if len(n.generators) != 1:
            self.err(n, "comprehensions with multiple for clauses are not supported")
        gen = n.generators[0]
        if gen.is_async:
            self.err(n, "async comprehensions")
        # Build a synthetic for-loop body that pushes elt, reusing s_For
        # machinery by generating code manually for common iterables.
        out = self.fresh("v")
        # We need element type first: generate elt in a scope where the
        # target is declared with the iterable's element type. Determine
        # iterable element type without emitting body code twice by using
        # a probe: temporarily declare target as INT and let ex() fail
        # is fragile -- instead classify iterable syntactically.
        et = self._iter_elem_type(gen.iter, n)
        if not isinstance(gen.target, ast.Name):
            self.err(n, "comprehension target must be a simple name")
        tgt = gen.target.id
        saved = self.vars.get(tgt)
        saved_defined = None if self.defined is ALL else set(self.defined)
        self.vars[tgt] = et
        if self.defined is not ALL:
            self.defined.add(tgt)
        elt_c, elt_t = self.ex(n.elt)
        if elt_t == CHAR:
            elt_c, elt_t = f"vec![{elt_c}]", STR
        elif elt_t == STR:
            elt_c = f"({elt_c}).to_vec()"
        if elt_t not in LISTOF:
            self.err(n, "comprehension elements must be int, float or str")
        conds = [self.truth(c) for c in gen.ifs]
        if saved is None:
            del self.vars[tgt]
        else:
            self.vars[tgt] = saved
        self.defined = saved_defined
        push = f"{out}.push({elt_c});"
        for cond in reversed(conds):
            push = f"if {cond} {{ {push} }}"
        body = ast.For(target=gen.target, iter=gen.iter,
                       body=[ast.Expr(value=ast.Constant(value=1))], orelse=[])
        # Reuse s_For with a placeholder body, then swap placeholder line.
        # Simpler: generate loop via s_For on a copy whose body we replace
        # by monkey-patching block for one call.
        orig_block = self.block
        def patched(stmts):
            return [push], (ALL if self.defined is ALL else set(self.defined)), False
        self.block = patched
        try:
            lines, _ = self.s_For(body)
        finally:
            self.block = orig_block
        code = "{ let mut " + out + ": " + _rs(LISTOF[elt_t]) + " = Vec::new(); " \
            + " ".join(lines) + " " + out + " }"
        return code, LISTOF[elt_t]

    def _iter_elem_type(self, it, err_node):
        if isinstance(it, ast.Call) and isinstance(it.func, ast.Name) and it.func.id == "range":
            return INT
        ref = self._list_ref(it)
        if ref is not None:
            return ELEM[ref[2]]
        if self._str_ref(it) is not None:
            return CHAR
        nm = self._dict_name(it)
        if nm is not None:
            return _dict_kv(self.vars[nm])[0]
        if isinstance(it, ast.Name) and self.vars.get(it.id) == BYTES:
            return INT
        self.err(err_node, "unsupported comprehension iterable")

    def e_ListComp(self, n):
        return self._comprehension(n)

    def e_GeneratorExp(self, n):
        # Materialised: exact values; laziness documented in README.
        return self._comprehension(n)

    def e_DictComp(self, n):
        if len(n.generators) != 1:
            self.err(n, "dict comprehensions with multiple for clauses are not supported")
        gen = n.generators[0]
        if not isinstance(gen.target, ast.Name):
            self.err(n, "comprehension target must be a simple name")
        et = self._iter_elem_type(gen.iter, n)
        tgt = gen.target.id
        saved = self.vars.get(tgt)
        saved_defined = None if self.defined is ALL else set(self.defined)
        self.vars[tgt] = et
        if self.defined is not ALL:
            self.defined.add(tgt)
        kc, kt = self.ex(n.key)
        if kt == CHAR:
            kc, kt = f"vec![{kc}]", STR
        elif kt == STR:
            kc = f"({kc}).to_vec()"
        vc, vt = self.ex(n.value)
        if kt not in (INT, STR) or vt not in (INT, FLOAT):
            self.err(n, "dict comprehension needs int/str keys and int/float values")
        conds = [self.truth(c) for c in gen.ifs]
        if saved is None:
            del self.vars[tgt]
        else:
            self.vars[tgt] = saved
        self.defined = saved_defined
        t = _dict_type(kt, vt)
        out = self.fresh("d")
        push = f"{out}.set({kc}, {vc});" if kt == INT else f"{out}.set(&{kc}, {vc});"
        for cond in reversed(conds):
            push = f"if {cond} {{ {push} }}"
        body = ast.For(target=gen.target, iter=gen.iter,
                       body=[ast.Expr(value=ast.Constant(value=1))], orelse=[])
        orig_block = self.block
        def patched(stmts):
            return [push], (ALL if self.defined is ALL else set(self.defined)), False
        self.block = patched
        try:
            lines, _ = self.s_For(body)
        finally:
            self.block = orig_block
        code = "{ let mut " + out + " = " + _rs(t) + "::default(); " \
            + " ".join(lines) + " " + out + " }"
        return code, t

    def _slice_code(self, n, base_code, base_type):
        """xs[a:b:c] -> (Vec code, list type). base_code is a &[elem] expr."""
        sl = n.slice
        def bound(node):
            if node is None:
                return "None"
            if isinstance(node, ast.Constant) and node.value is None:
                return "None"
            c, t = self.ex(node)
            if t == BOOL:
                c = f"({c} as i64)"
            elif t != INT:
                self.err(n, "slice bounds must be int or None")
            return f"Some({c})"
        return (f"slice_vec({base_code}, {bound(sl.lower)}, {bound(sl.upper)}, "
                f"{bound(sl.step)})?"), base_type


    def _str_ref(self, node):
        """(setup lets, &[u32] code) for a str variable/literal/slice/concat;
        None if node is not a string expression."""
        if isinstance(node, ast.Name) and self.vars.get(node.id) == STR:
            self.need_defined(node.id, node)
            return "", f"&{node.id}[..]"
        if isinstance(node, ast.Constant) and type(node.value) is str:
            c, _ = self.ex(node)
            k = self.fresh("v")
            return f"let {k} = {c}; ", f"&{k}[..]"
        if isinstance(node, ast.Subscript) and isinstance(node.slice, ast.Slice):
            c, t = self.ex(node)
            if t != STR:
                return None
            k = self.fresh("v")
            return f"let {k} = {c}; ", f"&{k}[..]"
        if isinstance(node, (ast.BinOp, ast.Call, ast.IfExp, ast.JoinedStr)):
            try:
                c, t = self.ex(node)
            except Unsupported:
                return None
            if t not in (STR, CHAR):
                return None
            k = self.fresh("v")
            if t == CHAR:
                return f"let {k} = vec![{c}]; ", f"&{k}[..]"
            return f"let {k} = {c}; ", f"&{k}[..]"
        return None

    def _dict_name(self, node):
        """Dict variable name if node is a dict variable, else None."""
        if isinstance(node, ast.Name) and _is_dict(self.vars.get(node.id)):
            self.need_defined(node.id, node)
            return node.id
        return None

    def _list_ref(self, node):
        """(setup lets, &[elem] code, list type) for a list variable or a
        slice expression; None if node is neither. Setup lets must be
        emitted in the same block before the ref code is used."""
        if isinstance(node, ast.Name) and self.vars.get(node.id) in ELEM:
            self.need_defined(node.id, node)
            return "", f"&{node.id}[..]", self.vars[node.id]
        if isinstance(node, ast.Subscript) and isinstance(node.slice, ast.Slice):
            c, t = self.ex(node)
            k = self.fresh("v")
            return f"let {k} = {c}; ", f"&{k}[..]", t
        return None

    def e_Subscript(self, n):
        # Tuple indexing: constant index picks an element statically;
        # a runtime index needs all elements to share one type.
        if not isinstance(n.slice, ast.Slice):
            # Peek at the value type without emitting list errors first.
            vt = None
            if isinstance(n.value, ast.Name):
                vt = self.vars.get(n.value.id)
            if vt is not None and _is_tuple(vt) or isinstance(n.value, ast.Tuple):
                vc, vt = self.ex(n.value)
                elems = _tuple_elems(vt)
                idx = None
                sn = n.slice
                if isinstance(sn, ast.Constant) and type(sn.value) is int:
                    idx = sn.value
                elif isinstance(sn, ast.UnaryOp) and isinstance(sn.op, ast.USub) \
                        and isinstance(sn.operand, ast.Constant) \
                        and type(sn.operand.value) is int:
                    idx = -sn.operand.value
                if idx is not None:
                    j = idx + len(elems) if idx < 0 else idx
                    if not 0 <= j < len(elems):
                        return "{ return Err(4); }", INT
                    k = self.fresh("u")
                    return f"{{ let {k} = {vc}; {k}.{j} }}", elems[j]
                ic, it = self.ex(sn)
                if it == BOOL:
                    ic = f"({ic} as i64)"
                elif it != INT:
                    self.err(n, "tuple index must be int")
                if not elems or len(set(elems)) != 1:
                    self.err(n, "runtime tuple index needs all elements to share one type "
                                "(use a constant index for mixed tuples)")
                k, i = self.fresh("u"), self.fresh("i")
                arms = " ".join(f"{j} => {k}.{j}," for j in range(len(elems)))
                return (f"{{ let {k} = {vc}; let {i} = ix({ic}, {len(elems)})?; "
                        f"match {i} {{ {arms} _ => return Err(4) }} }}"), elems[0]
        # Dict lookup d[k] (missing key -> Err -> re-run -> genuine KeyError)
        dnm = self._dict_name(n.value)
        if dnm is not None:
            if isinstance(n.slice, ast.Slice):
                self.err(n, "dicts are not sliceable")
            kt, vt = _dict_kv(self.vars[dnm])
            if kt == INT:
                kc, kty = self.ex(n.slice)
                if kty == BOOL:
                    kc = f"({kc} as i64)"
                elif kty == FLOAT:
                    # 1.0 keys hit int key 1 in CPython; non-integral/NaN miss.
                    k = self.fresh("k")
                    return (f"{{ let {k} = {kc}; if {k}.fract() == 0.0 && {k} >= -9223372036854775808.0 "
                            f"&& {k} < 9223372036854775808.0 "
                            f"{{ dict_get_i(&{dnm}.idx, &{dnm}.k, &{dnm}.v, {k} as i64)? }} else {{ return Err(4); }} }}"), vt
                elif kty != INT:
                    self.err(n, f"dict key must be int, not {kty}")
                return f"dict_get_i(&{dnm}.idx, &{dnm}.k, &{dnm}.v, {kc})?", vt
            ref = self._str_ref(n.slice)
            if ref is not None:
                setup, refcode = ref
                part = f"dict_get_str(&{dnm}.idx, &{dnm}.kd, &{dnm}.ko, &{dnm}.v, {refcode})?"
                return (f"{{ {setup}{part} }}" if setup else part), vt
            kc, kty = self.ex(n.slice)
            if kty == CHAR:
                return f"dict_get_str(&{dnm}.idx, &{dnm}.kd, &{dnm}.ko, &{dnm}.v, &[{kc}])?", vt
            self.err(n, f"dict key must be str, not {kty}")
        # String index / slice
        sref = self._str_ref(n.value)
        if sref is not None:
            setup, refcode = sref
            if isinstance(n.slice, ast.Slice):
                code, _ = self._slice_code(n, refcode, STR)
                return (f"{{ {setup}{code} }}" if setup else code), STR
            ic, it = self.ex(n.slice)
            if it == BOOL:
                ic = f"({ic} as i64)"
            elif it != INT:
                self.err(n, "string index must be int")
            w = self.fresh("w")
            return (f"{{ {setup}let {w} = {refcode}; "
                    f"unsafe {{ *{w}.get_unchecked(ix({ic}, {w}.len())?) }} }}"), CHAR
        if isinstance(n.value, ast.Name) and self.vars.get(n.value.id) in ELEM:
            nm = n.value.id
            self.need_defined(nm, n)
            if isinstance(n.slice, ast.Slice):
                return self._slice_code(n, f"&{nm}[..]", self.vars[nm])
            ic, it = self.ex(n.slice)
            if it == BOOL:
                ic = f"({ic} as i64)"
            elif it != INT:
                self.err(n, "list index must be int")
            if ELEM[self.vars[nm]] == STR:
                return f"{nm}[ix({ic}, {nm}.len())?].clone()", STR
            return f"unsafe {{ *{nm}.get_unchecked(ix({ic}, {nm}.len())?) }}", ELEM[self.vars[nm]]
        if isinstance(n.value, ast.Subscript) and isinstance(n.value.slice, ast.Slice) \
                and not isinstance(n.slice, ast.Slice):
            vc, vt = self.ex(n.value)
            ic, it = self.ex(n.slice)
            if it == BOOL:
                ic = f"({ic} as i64)"
            elif it != INT:
                self.err(n, "list index must be int")
            k = self.fresh("v")
            return (f"{{ let {k} = {vc}; "
                    f"unsafe {{ *{k}.get_unchecked(ix({ic}, {k}.len())?) }} }}"), ELEM[vt]
        if isinstance(n.value, ast.Subscript) and isinstance(n.value.slice, ast.Slice) \
                and isinstance(n.slice, ast.Slice):
            vc, vt = self.ex(n.value)
            k = self.fresh("v")
            inner, _ = self._slice_code(n, f"&{k}[..]", vt)
            return f"{{ let {k} = {vc}; {inner} }}", vt
        if isinstance(n.slice, ast.Slice):
            self.err(n, "slicing is only supported on list and str variables")
        self.err(n, "subscripting is only supported on list, tuple, str and dict variables")

    def e_Attribute(self, n):
        if isinstance(n.value, ast.Name):
            ok, mod = self.lookup_free(n.value.id)
            if n.value.id not in self.vars and ok and mod is _math:
                if n.attr in _MATH_CONST:
                    return _fmt_float(_MATH_CONST[n.attr]), FLOAT
                if n.attr == "inf":
                    return _fmt_float(float("inf")), FLOAT
        self.err(n, "attribute access is not supported")

    def e_Call(self, n):
        if n.keywords and not (
                (isinstance(n.func, ast.Attribute)
                 and n.func.attr in ("sort", "format", "format_map", "encode",
                                     "decode", "split", "rsplit", "splitlines"))
                or (isinstance(n.func, ast.Name)
                    and n.func.id in ("sorted", "dict", "enumerate", "zip"))):
            self.err(n, "keyword arguments in calls")
        f = n.func
        if isinstance(f, ast.Name):
            nm = f.id
            if nm not in self.vars:
                ok, val = self.lookup_free(nm)
                callee = _as_jit(val) if ok else None
                if callee is not None:
                    return self.call_unit(n, callee)
                if ok and getattr(val, "__module__", None) == "math" and getattr(_math, nm, None) is val:
                    return self.math_call(n, nm)
                builtin = getattr(self, "b_" + nm, None)
                if builtin is not None and not ok:
                    return builtin(n)
                self.err(n, f"call to '{nm}' is not supported (only @cp.jit functions, math.* and a few builtins)")
        if isinstance(f, ast.Attribute) and isinstance(f.value, ast.Name) \
                and f.value.id == "str" and f.attr == "maketrans" \
                and "str" not in self.vars:
            return self._maketrans(n)
        if isinstance(f, ast.Attribute):
            m = self.method_call(n, f)
            if m is not None:
                return m
        if isinstance(f, ast.Attribute) and isinstance(f.value, ast.Name) and f.value.id not in self.vars:
            ok, mod = self.lookup_free(f.value.id)
            if ok and mod is _math:
                return self.math_call(n, f.attr)
        self.err(n, "unsupported call")


    def _need_unicode(self):
        if not getattr(self.crate, "extra_prelude", ""):
            self.crate.extra_prelude = _unicode_prelude()

    def _str_arg(self, node):
        """(setup, &[u32] code) for a str/char expression, else err."""
        ref = self._str_ref(node)
        if ref is not None:
            return ref
        c, t = self.ex(node)
        if t == CHAR:
            k = self.fresh("v")
            return f"let {k} = vec![{c}]; ", f"&{k}[..]"
        if t == STR:
            k = self.fresh("v")
            return f"let {k} = {c}; ", f"&{k}[..]"
        self.err(node, f"expected str, got {t}")

    def _int_arg(self, node, what="argument"):
        c, t = self.ex(node)
        if t == BOOL:
            return f"({c} as i64)"
        if t != INT:
            self.err(node, f"{what} must be int")
        return c

    def _opt_bound(self, node):
        if node is None or (isinstance(node, ast.Constant) and node.value is None):
            return "None"
        return f"Some({self._int_arg(node, 'bound')})"

    def method_call(self, n, f):
        """Methods on list/dict/str/bytes variables.
        Returns None if not a recognised method on such a variable."""
        # list methods
        if isinstance(f.value, ast.Name) and self.vars.get(f.value.id) in ELEM:
            return self._list_method(n, f)
        # dict methods
        nm = self._dict_name(f.value)
        if nm is not None:
            if f.attr in ("pop", "setdefault", "update", "clear", "copy", "popitem"):
                return self._dict_method(n, f, nm)
            if f.attr != "get":
                self.err(n, f"dict method '{f.attr}' is not supported")
            if len(n.args) != 2:
                self.err(n, "dict.get() needs a key and a default (one-arg get returns None)")
            kt, vt = _dict_kv(self.vars[nm])
            dc, dt = self.ex(n.args[1])
            if dt != vt:
                self.err(n, f"dict.get() default must be {vt} to match the value type")
            if kt == INT:
                kc, kty = self.ex(n.args[0])
                if kty == BOOL:
                    kc = f"({kc} as i64)"
                elif kty == FLOAT:
                    k = self.fresh("k")
                    return (f"{{ let {k} = {kc}; if {k}.fract() == 0.0 && {k} >= -9223372036854775808.0 "
                            f"&& {k} < 9223372036854775808.0 "
                            f"{{ dict_get_or_i(&{nm}.idx, &{nm}.k, &{nm}.v, {k} as i64, {dc}) }} else {{ {dc} }} }}"), vt
                elif kty != INT:
                    self.err(n, f"dict key must be int, not {kty}")
                return f"dict_get_or_i(&{nm}.idx, &{nm}.k, &{nm}.v, {kc}, {dc})", vt
            ref = self._str_ref(n.args[0])
            if ref is not None:
                setup, refcode = ref
                part = f"dict_get_or_str(&{nm}.idx, &{nm}.kd, &{nm}.ko, &{nm}.v, {refcode}, {dc})"
                return (f"{{ {setup}{part} }}" if setup else part), vt
            kc, kty = self.ex(n.args[0])
            if kty == CHAR:
                return f"dict_get_or_str(&{nm}.idx, &{nm}.kd, &{nm}.ko, &{nm}.v, &[{kc}], {dc})", vt
            self.err(n, f"dict key must be str, not {kty}")
        # str / bytes methods
        if isinstance(f.value, ast.Name) and self.vars.get(f.value.id) == BYTES:
            return self._bytes_method(n, f)
        ref = self._str_ref(f.value)
        if ref is None:
            # method on a str expression (call/slice/concat/char var)
            vt = self.vars.get(f.value.id) if isinstance(f.value, ast.Name) else None
            if vt == CHAR or isinstance(f.value, (ast.Call, ast.Subscript, ast.BinOp)):
                try:
                    ref = self._str_arg(f.value)
                except Unsupported:
                    return None
            else:
                return None
        return self._str_method(n, f, ref)

    def _str_method(self, n, f, ref):
        self._need_unicode()
        setup, r = ref
        attr = f.attr
        args = n.args
        kw = {k.arg: k.value for k in n.keywords}

        def wrap(code, t):
            return (f"{{ {setup}{code} }}" if setup else code), t

        def noargs():
            if args or kw:
                self.err(n, f"str.{attr}() takes no arguments")

        if attr in ("upper", "lower", "title", "capitalize", "swapcase", "casefold"):
            noargs()
            return wrap(f"str_{attr}({r})", STR)
        if attr in ("isalpha", "isdecimal", "isdigit", "isnumeric", "isspace",
                    "isalnum", "isascii", "isprintable", "isidentifier",
                    "islower", "isupper", "istitle"):
            noargs()
            return wrap(f"str_{attr}({r})", BOOL)
        if attr in ("split", "rsplit"):
            right = "true" if attr == "rsplit" else "false"
            sep_node = args[0] if args else kw.get("sep")
            ms_node = args[1] if len(args) > 1 else kw.get("maxsplit")
            ms = self._int_arg(ms_node, "maxsplit") if ms_node is not None else "-1"
            if sep_node is None or (isinstance(sep_node, ast.Constant)
                                    and sep_node.value is None):
                return wrap(f"str_split_ws({r}, {ms}, {right})", LSTR)
            s2, r2 = self._str_arg(sep_node)
            return wrap(f"{{ {s2}str_split_sep({r}, {r2}, {ms}, {right})? }}", LSTR)
        if attr == "splitlines":
            keep = args[0] if args else kw.get("keepends")
            kc = "false"
            if keep is not None:
                kc = f"({self.truth(keep)})"
            return wrap(f"str_splitlines({r}, {kc})", LSTR)
        if attr in ("strip", "lstrip", "rstrip"):
            left = "true" if attr != "rstrip" else "false"
            right = "true" if attr != "lstrip" else "false"
            if not args or (isinstance(args[0], ast.Constant) and args[0].value is None):
                return wrap(f"str_strip({r}, None, {left}, {right})", STR)
            s2, r2 = self._str_arg(args[0])
            return wrap(f"{{ {s2}str_strip({r}, Some({r2}), {left}, {right}) }}", STR)
        if attr == "replace":
            if len(args) < 2:
                self.err(n, "replace needs old and new")
            s2, r2 = self._str_arg(args[0])
            s3, r3 = self._str_arg(args[1])
            cnt = self._int_arg(args[2], "count") if len(args) > 2 else "-1"
            return wrap(f"{{ {s2}{s3}str_replace({r}, {r2}, {r3}, {cnt}) }}", STR)
        if attr in ("find", "rfind", "index", "rindex", "count",
                    "startswith", "endswith"):
            if not args:
                self.err(n, f"{attr} needs an argument")
            start = self._opt_bound(args[1] if len(args) > 1 else None)
            end = self._opt_bound(args[2] if len(args) > 2 else None)
            right = "true" if attr in ("rfind", "rindex") else "false"
            if attr in ("startswith", "endswith") and isinstance(args[0], ast.Tuple):
                parts = []
                fn = "str_startswith_b" if attr == "startswith" else "str_endswith_b"
                for el in args[0].elts:
                    s2, r2 = self._str_arg(el)
                    parts.append(f"{{ {s2}{fn}({r}, {r2}, {start}, {end}) }}")
                if not parts:
                    self.err(n, f"{attr}() with empty tuple")
                return wrap("(" + " || ".join(parts) + ")", BOOL)
            s2, r2 = self._str_arg(args[0])
            if attr in ("find", "rfind"):
                return wrap(f"{{ {s2}str_find_b({r}, {r2}, {start}, {end}, {right}) }}", INT)
            if attr in ("index", "rindex"):
                k = self.fresh("i")
                return wrap(f"{{ {s2}let {k} = str_find_b({r}, {r2}, {start}, {end}, {right}); "
                            f"if {k} < 0 {{ return Err(2); }} {k} }}", INT)
            if attr == "count":
                return wrap(f"{{ {s2}str_count_b({r}, {r2}, {start}, {end}) }}", INT)
            fn = "str_startswith_b" if attr == "startswith" else "str_endswith_b"
            return wrap(f"{{ {s2}{fn}({r}, {r2}, {start}, {end}) }}", BOOL)
        if attr in ("partition", "rpartition"):
            # Returns a 3-tuple of str; represented as list[str] internally
            # and unpacked by s_Assign. Direct use as a value falls back
            # at type-check points that expect a tuple.
            s2, r2 = self._str_arg(args[0])
            k = self.fresh("i")
            if attr == "partition":
                code = (f"{{ {s2}match find_sub({r}, {r2}, 0) {{ "
                        f"Some({k}) => vec![({r})[..{k}].to_vec(), ({r2}).to_vec(), "
                        f"({r})[{k} + ({r2}).len()..].to_vec()], "
                        f"None => vec![({r}).to_vec(), Vec::new(), Vec::new()] }} }}")
            else:
                code = (f"{{ {s2}match rfind_sub({r}, {r2}, ({r}).len()) {{ "
                        f"Some({k}) => vec![({r})[..{k}].to_vec(), ({r2}).to_vec(), "
                        f"({r})[{k} + ({r2}).len()..].to_vec()], "
                        f"None => vec![Vec::new(), Vec::new(), ({r}).to_vec()] }} }}")
            return wrap(code, LSTR)
        if attr in ("removeprefix", "removesuffix"):
            s2, r2 = self._str_arg(args[0])
            if attr == "removeprefix":
                code = f"{{ {s2}if ({r}).starts_with({r2}) {{ ({r})[({r2}).len()..].to_vec() }} else {{ ({r}).to_vec() }} }}"
            else:
                code = f"{{ {s2}if ({r}).ends_with({r2}) && !({r2}).is_empty() {{ ({r})[..({r}).len() - ({r2}).len()].to_vec() }} else {{ ({r}).to_vec() }} }}"
            return wrap(code, STR)
        if attr in ("center", "ljust", "rjust"):
            width = self._int_arg(args[0], "width")
            fill = "32u32"
            if len(args) > 1:
                s2, r2 = self._str_arg(args[1])
                k = self.fresh("v")
                side = {"center": 0, "ljust": -1, "rjust": 1}[attr]
                return wrap(f"{{ {s2}let {k} = {r2}; if {k}.len() != 1 {{ return Err(7); }} "
                            f"pad_str({r}, {width}, {k}[0], {side}) }}", STR)
            side = {"center": 0, "ljust": -1, "rjust": 1}[attr]
            return wrap(f"pad_str({r}, {width}, {fill}, {side})", STR)
        if attr == "zfill":
            width = self._int_arg(args[0], "width")
            return wrap(f"str_zfill({r}, {width})", STR)
        if attr == "expandtabs":
            ts = self._int_arg(args[0], "tabsize") if args else "8"
            return wrap(f"str_expandtabs({r}, {ts})", STR)
        if attr == "join":
            if len(args) != 1:
                self.err(n, "join takes one argument")
            parts = self._join_parts(args[0], n)
            return wrap(f"str_join({r}, &{parts})", STR)
        if attr == "format":
            return self._str_format(n, f, ref)
        if attr == "format_map":
            return self._str_format_map(n, f, ref)
        if attr == "encode":
            enc = "utf-8"
            errors = 0
            if args:
                if not (isinstance(args[0], ast.Constant) and isinstance(args[0].value, str)):
                    self.err(n, "encode() encoding must be a literal")
                enc = args[0].value.lower().replace("_", "-")
            if len(args) > 1:
                if not (isinstance(args[1], ast.Constant) and isinstance(args[1].value, str)):
                    self.err(n, "encode() errors must be a literal")
                errors = {"strict": 0, "replace": 1, "ignore": 2,
                          "backslashreplace": 3}.get(args[1].value)
                if errors is None:
                    self.err(n, f"encode() errors={args[1].value!r} is not supported")
            if enc in ("utf-8", "utf8"):
                return wrap(f"encode_utf8({r}, {errors})?", BYTES)
            if enc in ("ascii", "us-ascii"):
                return wrap(f"encode_ascii({r}, {errors}, false)?", BYTES)
            if enc in ("latin-1", "latin1", "iso-8859-1"):
                return wrap(f"encode_ascii({r}, {errors}, true)?", BYTES)
            self.err(n, f"encode({enc!r}) is not supported (utf-8/ascii/latin-1)")
        if attr == "translate":
            return self._str_translate(n, f, ref)
        self.err(n, f"str method '{attr}' is not supported")

    def _join_parts(self, node, n):
        """Code producing Vec<Vec<u32>> for join()."""
        if isinstance(node, ast.Name) and self.vars.get(node.id) == LSTR:
            self.need_defined(node.id, n)
            return f"{node.id}.clone()"
        if isinstance(node, (ast.List, ast.Tuple)):
            items = []
            for el in node.elts:
                s2, r2 = self._str_arg(el)
                items.append(f"{{ {s2}({r2}).to_vec() }}")
            return f"vec![{', '.join(items)}]"
        if isinstance(node, ast.GeneratorExp):
            code, lt = self._comprehension(node)
            if lt != LSTR:
                self.err(n, "join() generator must yield str")
            return code
        if isinstance(node, ast.Call):
            c, t = self.ex(node)
            if t == LSTR:
                return c
        ref = self._str_ref(node)
        if ref is not None:
            s2, r2 = ref
            return f"{{ {s2}({r2}).iter().map(|&c| vec![c]).collect::<Vec<_>>() }}"
        nm = self._dict_name(node)
        if nm is not None and _dict_kv(self.vars[nm])[0] == STR:
            k = self.fresh("i")
            return (f"(0..{nm}.ko.len() - 1).map(|{k}| "
                    f"{nm}.kd[{nm}.ko[{k}] as usize..{nm}.ko[{k} + 1] as usize].to_vec())"
                    f".collect::<Vec<_>>()")
        self.err(n, "join() argument must be list[str], a str, or dict[str, ...] keys")

    def _maketrans(self, n):
        # str.maketrans(x, y[, z]) / str.maketrans(dict) -> dict[int, int]
        # (deletions via z or None values need translate's literal table)
        if len(n.args) == 1 and isinstance(n.args[0], ast.Dict):
            pairs = []
            for kn, vn in zip(n.args[0].keys, n.args[0].values):
                if isinstance(kn, ast.Constant) and isinstance(kn.value, str) \
                        and len(kn.value) == 1 and isinstance(vn, ast.Constant) \
                        and isinstance(vn.value, str) and len(vn.value) == 1:
                    pairs.append((ord(kn.value), ord(vn.value)))
                elif isinstance(kn, ast.Constant) and isinstance(kn.value, int) \
                        and isinstance(vn, ast.Constant) and isinstance(vn.value, int):
                    pairs.append((kn.value, vn.value))
                else:
                    self.err(n, "str.maketrans() dict must map single chars/ints "
                                "to single chars/ints (use translate literal for more)")
        elif len(n.args) in (2, 3) and all(
                isinstance(a, ast.Constant) and isinstance(a.value, str)
                for a in n.args):
            if len(n.args) == 3 and n.args[2].value:
                self.err(n, "str.maketrans() deletions are not supported; "
                            "use a translate literal table with None")
            x, y = n.args[0].value, n.args[1].value
            if len(x) != len(y):
                self.err(n, "str.maketrans() arguments must have equal length")
            pairs = [(ord(a), ord(b)) for a, b in zip(x, y)]
        else:
            self.err(n, "str.maketrans() needs literal string/dict arguments")
        k = self.fresh("d")
        sets = " ".join(f"{k}.set({a}i64, {b}i64);" for a, b in pairs)
        return (f"{{ let mut {k} = DictII::default(); {sets} {k} }}",
                "dict[int,int]")

    def _str_translate(self, n, f, ref):
        setup, r = ref
        if len(n.args) != 1:
            self.err(n, "translate takes one argument")
        table = n.args[0]
        k = self.fresh("c")
        if isinstance(table, ast.Name) and self.vars.get(table.id) == "dict[int,int]":
            nm = table.id
            self.need_defined(nm, n)
            code = (f"({r}).iter().map(|&{k}| dict_get_or_i(&{nm}.idx, &{nm}.k, &{nm}.v, "
                    f"{k} as i64, {k} as i64) as u32).collect::<Vec<_>>()")
            return (f"{{ {setup}{code} }}" if setup else code), STR
        if isinstance(table, ast.Dict):
            arms = []
            for kn, vn in zip(table.keys, table.values):
                if not (isinstance(kn, ast.Constant) and isinstance(kn.value, int)):
                    self.err(n, "translate table keys must be int literals")
                if isinstance(vn, ast.Constant) and vn.value is None:
                    arms.append(f"{kn.value} => {{}}")
                elif isinstance(vn, ast.Constant) and isinstance(vn.value, int):
                    arms.append(f"{kn.value} => out.push({vn.value}u32),")
                elif isinstance(vn, ast.Constant) and isinstance(vn.value, str):
                    cps = ", ".join(f"{ord(c)}u32" for c in vn.value)
                    arms.append(f"{kn.value} => out.extend_from_slice(&[{cps}]),")
                else:
                    self.err(n, "translate table values must be int/str/None literals")
            body = " ".join(arms)
            code = (f"{{ let mut out: Vec<u32> = Vec::new(); "
                    f"for &{k} in ({r}).iter() {{ match {k} {{ {body} _ => out.push({k}), }} }} out }}")
            return (f"{{ {setup}{code} }}" if setup else code), STR
        self.err(n, "translate() table must be dict[int, int] or a literal dict")

    def _bytes_method(self, n, f):
        nm = f.value.id
        self.need_defined(nm, n)
        attr = f.attr
        args = n.args
        if attr == "decode":
            self._need_unicode()
            enc = "utf-8"
            errors = 0
            if args:
                if not (isinstance(args[0], ast.Constant) and isinstance(args[0].value, str)):
                    self.err(n, "decode() encoding must be a literal")
                enc = args[0].value.lower().replace("_", "-")
            if len(args) > 1:
                if not (isinstance(args[1], ast.Constant) and isinstance(args[1].value, str)):
                    self.err(n, "decode() errors must be a literal")
                errors = {"strict": 0, "replace": 1, "ignore": 2}.get(args[1].value)
                if errors is None:
                    self.err(n, f"decode() errors={args[1].value!r} is not supported")
            if enc in ("utf-8", "utf8"):
                return f"decode_utf8(&{nm}, {errors})?", STR
            if enc in ("ascii", "us-ascii"):
                k = self.fresh("b")
                if errors == 0:
                    return (f"{{ if {nm}.iter().any(|&{k}| {k} >= 128) {{ return Err(16); }} "
                            f"{nm}.iter().map(|&{k}| {k} as u32).collect::<Vec<_>>() }}"), STR
                rep = "0xFFFDu32" if errors == 1 else "0u32"
                if errors == 1:
                    return (f"{nm}.iter().map(|&{k}| if {k} < 128 {{ {k} as u32 }} "
                            f"else {{ {rep} }}).collect::<Vec<_>>()"), STR
                return (f"{nm}.iter().filter(|&&{k}| {k} < 128)"
                        f".map(|&{k}| {k} as u32).collect::<Vec<_>>()"), STR
            if enc in ("latin-1", "latin1", "iso-8859-1"):
                k = self.fresh("b")
                return f"{nm}.iter().map(|&{k}| {k} as u32).collect::<Vec<_>>()", STR
            self.err(n, f"decode({enc!r}) is not supported (utf-8/ascii/latin-1)")
        if attr == "hex":
            sep = None
            if args:
                if not (isinstance(args[0], ast.Constant) and isinstance(args[0].value, str)
                        and len(args[0].value) == 1):
                    self.err(n, "hex() separator must be a one-character literal")
                sep = ord(args[0].value)
            k = self.fresh("b")
            if sep is None:
                code = (f"{nm}.iter().flat_map(|&{k}| {{ let h = format!(\"{{:02x}}\", {k}); "
                        f"h.chars().map(|c| c as u32).collect::<Vec<_>>() }})"
                        f".collect::<Vec<_>>()")
            else:
                code = (f"{{ let mut out: Vec<u32> = Vec::new(); "
                        f"for (i, &{k}) in {nm}.iter().enumerate() {{ "
                        f"if i > 0 {{ out.push({sep}u32); }} "
                        f"out.extend(format!(\"{{:02x}}\", {k}).chars().map(|c| c as u32)); }} out }}")
            return code, STR
        if attr in ("upper", "lower", "title", "capitalize", "swapcase"):
            self._need_unicode()
            k = self.fresh("v")
            return (f"{{ let {k}: Vec<u32> = {nm}.iter().map(|&b| b as u32).collect(); "
                    f"str_{attr}(&{k}).iter().map(|&c| c as u8).collect::<Vec<_>>() }}"), BYTES
        self.err(n, f"bytes method '{attr}' is not supported")

    def _repr_code(self, node):
        """Code producing repr(node) as Vec<u32>."""
        c, t = self.ex(node)
        if t == INT:
            return f"str_of_i({c})"
        if t == FLOAT:
            return f"str_of_f({c})"
        if t == BOOL:
            return f"str_of_b({c})"
        if t == NONE:
            return "vec![78u32, 111u32, 110u32, 101u32]"
        if t in (STR, CHAR):
            self._need_unicode()
            ref = self._str_arg(node)
            return f"{{ {ref[0]}repr_str({ref[1]}, false) }}"
        if t in ELEM and isinstance(node, ast.Name):
            nm = node.id
            et = ELEM[t]
            k = self.fresh("i")
            if et == STR:
                self._need_unicode()
                elem = f"repr_str(&{nm}[{k}], false)"
            elif et == FLOAT:
                elem = f"str_of_f({nm}[{k}])"
            else:
                elem = f"str_of_i({nm}[{k}])"
            return (f"{{ let mut out: Vec<u32> = vec![91]; "
                    f"for {k} in 0..{nm}.len() {{ if {k} > 0 {{ out.extend_from_slice(&[44, 32]); }} "
                    f"out.extend({elem}); }} out.push(93); out }}")
        if _is_dict(t) and isinstance(node, ast.Name):
            nm = node.id
            kt, vt = _dict_kv(t)
            k = self.fresh("i")
            if kt == INT:
                key = f"str_of_i({nm}.k[{k}])"
                rng = f"0..{nm}.k.len()"
            else:
                self._need_unicode()
                key = f"repr_str(&{nm}.kd[{nm}.ko[{k}] as usize..{nm}.ko[{k} + 1] as usize], false)"
                rng = f"0..{nm}.ko.len() - 1"
            val = f"str_of_f({nm}.v[{k}])" if vt == FLOAT else f"str_of_i({nm}.v[{k}])"
            return (f"{{ let mut out: Vec<u32> = vec![123]; "
                    f"for {k} in {rng} {{ if {k} > 0 {{ out.extend_from_slice(&[44, 32]); }} "
                    f"out.extend({key}); out.extend_from_slice(&[58, 32]); "
                    f"out.extend({val}); }} out.push(125); out }}")
        self.err(node, f"repr() of {t} is not supported")

    def _format_value(self, node, conv, spec_code):
        """Code formatting node with conversion (-1/114/115/97) and a
        Vec<u32> spec expression."""
        if conv == 114:  # !r
            return f"fmt_str(&{self._repr_code(node)}, &{spec_code})?"
        if conv == 97:  # !a
            c, t = self.ex(node)
            if t in (STR, CHAR):
                self._need_unicode()
                ref = self._str_arg(node)
                base = f"{{ {ref[0]}repr_str({ref[1]}, true) }}"
            else:
                base = self._repr_code(node)
            return f"fmt_str(&{base}, &{spec_code})?"
        c, t = self.ex(node)
        if conv == 115 or t in (STR, CHAR):
            if t in (STR, CHAR):
                ref = self._str_arg(node)
                return f"{{ {ref[0]}fmt_str({ref[1]}, &{spec_code})? }}"
            if t == INT:
                return f"fmt_str(&str_of_i({c}), &{spec_code})?"
            if t == FLOAT:
                return f"fmt_str(&str_of_f({c}), &{spec_code})?"
            if t == BOOL:
                return f"fmt_str(&str_of_b({c}), &{spec_code})?"
            if t == NONE:
                return f"fmt_str(&[78u32, 111u32, 110u32, 101u32], &{spec_code})?"
            return f"fmt_str(&{self._repr_code(node)}, &{spec_code})?"
        if t == INT:
            return f"fmt_int({c}, &{spec_code})?"
        if t == FLOAT:
            return f"fmt_float({c}, &{spec_code})?"
        if t == BOOL:
            # format(True, '') == 'True'; format(True, 'd') == '1'
            k = self.fresh("v")
            return (f"{{ let {k} = {spec_code}; if {k}.is_empty() "
                    f"{{ str_of_b({c}) }} else {{ fmt_int({c} as i64, &{k})? }} }}")
        if t == NONE:
            return f"fmt_str(&[78u32, 111u32, 110u32, 101u32], &{spec_code})?"
        self.err(node, f"cannot format {t}")

    @staticmethod
    def _cps_code(text):
        return "vec![" + ", ".join(f"{ord(c)}u32" for c in text) + "]"

    def _parse_format_template(self, template, get_field, n):
        """Build Vec<u32> code for a format template. get_field(name, conv,
        spec_code) -> code. Handles {{ }} and nested spec fields."""
        parts = []
        i = 0
        auto = [0]

        def parse_spec(spec, depth=0):
            # spec may contain nested {field} replacements
            if "{" not in spec:
                return self._cps_code(spec)
            sub = []
            j = 0
            while j < len(spec):
                if spec[j] == "{":
                    k = spec.index("}", j)
                    name = spec[j + 1:k]
                    sub.append(get_field(name, -1, self._cps_code("")))
                    j = k + 1
                else:
                    k = spec.find("{", j)
                    if k < 0:
                        k = len(spec)
                    sub.append(self._cps_code(spec[j:k]))
                    j = k
            return self._join_cps(sub)

        while i < len(template):
            ch = template[i]
            if ch == "{":
                if i + 1 < len(template) and template[i + 1] == "{":
                    parts.append(self._cps_code("{"))
                    i += 2
                    continue
                # find matching close, tracking nested braces in spec
                depth = 1
                j = i + 1
                while j < len(template) and depth:
                    if template[j] == "{":
                        depth += 1
                    elif template[j] == "}":
                        depth -= 1
                    j += 1
                if depth:
                    self.err(n, "unbalanced braces in format string")
                field = template[i + 1:j - 1]
                i = j
                # split spec at first ':' not in nested braces
                spec = ""
                d = 0
                for pos, c2 in enumerate(field):
                    if c2 == "{":
                        d += 1
                    elif c2 == "}":
                        d -= 1
                    elif c2 == ":" and d == 0:
                        spec = field[pos + 1:]
                        field = field[:pos]
                        break
                conv = -1
                if "!" in field:
                    field, _, convs = field.partition("!")
                    conv = {"r": 114, "s": 115, "a": 97}.get(convs)
                    if conv is None:
                        self.err(n, f"unknown conversion !{convs}")
                if field == "":
                    field = str(auto[0])
                    auto[0] += 1
                parts.append(get_field(field, conv, parse_spec(spec)))
            elif ch == "}":
                if i + 1 < len(template) and template[i + 1] == "}":
                    parts.append(self._cps_code("}"))
                    i += 2
                else:
                    self.err(n, "single '}' in format string")
            else:
                j = i
                while j < len(template) and template[j] not in "{}":
                    j += 1
                parts.append(self._cps_code(template[i:j]))
                i = j
        if not parts:
            return "Vec::new()"
        return self._join_cps(parts)

    def _join_cps(self, parts):
        if len(parts) == 1:
            return parts[0]
        k = self.fresh("o")
        body = " ".join(f"{k}.extend({p});" for p in parts)
        return f"{{ let mut {k}: Vec<u32> = Vec::new(); {body} {k} }}"

    def _str_format(self, n, f, ref):
        if not (isinstance(f.value, ast.Constant) and isinstance(f.value.value, str)):
            self.err(n, "str.format() template must be a literal")
        template = f.value.value
        kw = {k.arg: k.value for k in n.keywords}

        def get_field(name, conv, spec_code):
            if name.isdigit():
                idx = int(name)
                if idx >= len(n.args):
                    self.err(n, f"format field {{{name}}} out of range")
                return self._format_value(n.args[idx], conv, spec_code)
            if name in kw:
                return self._format_value(kw[name], conv, spec_code)
            self.err(n, f"format field {{{name}}} is not supported "
                        "(positional/keyword only)")

        return self._parse_format_template(template, get_field, n), STR

    def _str_format_map(self, n, f, ref):
        if not (isinstance(f.value, ast.Constant) and isinstance(f.value.value, str)):
            self.err(n, "str.format_map() template must be a literal")
        if len(n.args) != 1:
            self.err(n, "format_map takes one argument")
        nm = self._dict_name(n.args[0])
        if nm is None or _dict_kv(self.vars[nm])[0] != STR:
            self.err(n, "format_map() needs a dict[str, ...] variable")
        vt = _dict_kv(self.vars[nm])[1]

        def get_field(name, conv, spec_code):
            if conv != -1:
                self.err(n, "format_map conversions are not supported")
            key = self._cps_code(name)
            lookup = (f"{{ let __k = {key}; "
                      f"dict_get_str(&{nm}.idx, &{nm}.kd, &{nm}.ko, &{nm}.v, &__k)? }}")
            if vt == FLOAT:
                return f"fmt_float({lookup}, &{spec_code})?"
            return f"fmt_int({lookup}, &{spec_code})?"

        return self._parse_format_template(f.value.value, get_field, n), STR

    def e_JoinedStr(self, n):
        parts = []
        for v in n.values:
            if isinstance(v, ast.Constant):
                if v.value:
                    parts.append(self._cps_code(v.value))
            elif isinstance(v, ast.FormattedValue):
                if v.format_spec is not None:
                    spec_parts = []
                    for sv in v.format_spec.values:
                        if isinstance(sv, ast.Constant):
                            if sv.value:
                                spec_parts.append(self._cps_code(sv.value))
                        elif isinstance(sv, ast.FormattedValue):
                            spec_parts.append(
                                self._format_value(sv.value, sv.conversion,
                                                   self._cps_code("")))
                    spec_code = self._join_cps(spec_parts) if spec_parts else "Vec::new()"
                else:
                    spec_code = "Vec::new()"
                parts.append(self._format_value(v.value, v.conversion, spec_code))
        if not parts:
            return "Vec::new()", STR
        return self._join_cps(parts), STR

    def _elem_code(self, node, elem_t, err_node):
        c, t = self.ex(node)
        if t == CHAR and elem_t == STR:
            return f"vec![{c}]"
        if t == STR and elem_t == STR:
            return f"({c}).to_vec()"
        if t != elem_t:
            if elem_t == FLOAT and t == INT:
                return f"({c} as f64)"
            self.err(err_node, f"expected {elem_t}, got {t}")
        return c

    def _list_method(self, n, f):
        nm = f.value.id
        t = self.vars[nm]
        et = ELEM[t]
        self.need_defined(nm, n)
        attr = f.attr
        if attr == "append":
            if len(n.args) != 1 or n.keywords:
                self.err(n, "append takes one argument")
            return f"{{ {nm}.push({self._elem_code(n.args[0], et, n)}); () }}", NONE
        if attr == "extend":
            if len(n.args) != 1 or n.keywords:
                self.err(n, "extend takes one argument")
            items = self._iterable_vec(n.args[0], et, n)
            k = self.fresh("v")
            return f"{{ let {k} = {items}; {nm}.extend({k}); () }}", NONE
        if attr == "insert":
            if len(n.args) != 2:
                self.err(n, "insert takes two arguments")
            ic, it = self.ex(n.args[0])
            if it == BOOL:
                ic = f"({ic} as i64)"
            elif it != INT:
                self.err(n, "insert index must be int")
            return f"{{ list_insert(&mut {nm}, {ic}, {self._elem_code(n.args[1], et, n)}); () }}", NONE
        if attr == "remove":
            if len(n.args) != 1:
                self.err(n, "remove takes one argument")
            x = self._elem_code(n.args[0], et, n)
            fn = {INT: "list_remove_i", FLOAT: "list_remove_f", STR: "list_remove_s"}[et]
            arg = f"&{x}" if et == STR else x
            if et == STR:
                k = self.fresh("x")
                return f"{{ let {k} = {x}; {fn}(&mut {nm}, &{k})?; () }}", NONE
            return f"{{ {fn}(&mut {nm}, {arg})?; () }}", NONE
        if attr == "pop":
            if len(n.args) > 1:
                self.err(n, "pop takes at most one argument")
            ic = "-1i64"
            if n.args:
                ic, it = self.ex(n.args[0])
                if it == BOOL:
                    ic = f"({ic} as i64)"
                elif it != INT:
                    self.err(n, "pop index must be int")
            return f"list_pop(&mut {nm}, {ic})?", et
        if attr == "clear":
            return f"{{ {nm}.clear(); () }}", NONE
        if attr == "reverse":
            return f"{{ {nm}.reverse(); () }}", NONE
        if attr == "copy":
            return f"{nm}.clone()", t
        if attr == "sort":
            rev = "false"
            if n.args:
                self.err(n, "sort() positional arguments (key= is not supported)")
            for kw in n.keywords:
                if kw.arg == "reverse":
                    rev = self.truth(kw.value)
                else:
                    self.err(n, "sort(key=...) is not supported")
            if et == INT:
                return f"{{ sort_i(&mut {nm}, {rev}); () }}", NONE
            if et == FLOAT:
                return f"{{ sort_f(&mut {nm}, {rev})?; () }}", NONE
            return f"{{ sort_s(&mut {nm}, {rev}); () }}", NONE
        if attr in ("index", "count"):
            if not 1 <= len(n.args) <= 3:
                self.err(n, f"{attr} takes 1-3 arguments")
            x = self._elem_code(n.args[0], et, n)
            lo, hi = "0i64", f"({nm}.len() as i64)"
            if len(n.args) >= 2:
                lo, lt = self.ex(n.args[1])
                if lt != INT:
                    self.err(n, "index bounds must be int")
            if len(n.args) == 3:
                hi, ht = self.ex(n.args[2])
                if ht != INT:
                    self.err(n, "index bounds must be int")
            k, i, cnt, w = self.fresh("x"), self.fresh("i"), self.fresh("c"), self.fresh("w")
            eq = f"{w}[{i} as usize] == {k}" if et != STR else f"{w}[{i} as usize].as_slice() == {k}.as_slice()"
            if et == FLOAT:
                eq = f"{w}[{i} as usize] == {k}"  # NaN never equals: exact
            body = (f"{{ let {k} = {x}; let {w} = &{nm}[..]; "
                    f"let __n = {w}.len() as i64; "
                    f"let mut __lo = {lo}; if __lo < 0 {{ __lo += __n; if __lo < 0 {{ __lo = 0; }} }} "
                    f"let mut __hi = {hi}; if __hi < 0 {{ __hi += __n; if __hi < 0 {{ __hi = 0; }} }} "
                    f"if __hi > __n {{ __hi = __n; }} ")
            if attr == "count":
                if len(n.args) != 1:
                    self.err(n, "count takes one argument")
                return (body + f"let mut {cnt}: i64 = 0; let mut {i} = __lo; "
                        f"while {i} < __hi {{ if {eq} {{ {cnt} += 1; }} {i} += 1; }} {cnt} }}"), INT
            return (body + f"let mut {i} = __lo; "
                    f"loop {{ if {i} >= __hi {{ break Err(2); }} "
                    f"if {eq} {{ break Ok({i}); }} {i} += 1; }}? }}"), INT
        self.err(n, f"list method '{attr}' is not supported")

    def _dict_method(self, n, f, nm):
        t = self.vars[nm]
        kt, vt = _dict_kv(t)
        attr = f.attr
        if attr == "clear":
            star = "*" if nm in self.arg_set else ""
            return f"{{ {star}{nm} = {_rs(t)}::default(); () }}", NONE
        if attr == "copy":
            return f"{nm}.clone()", t
        if attr == "update":
            lines = []
            if len(n.args) == 1:
                lines += self._dict_update(n, nm, n.args[0])
            elif len(n.args) > 1:
                self.err(n, "update takes at most one argument")
            for kw in n.keywords:
                if kt != STR:
                    self.err(n, "update kwargs need str keys")
                vc, vty = self.ex(kw.value)
                if vty != vt:
                    self.err(n, "update value type mismatch")
                pts = ", ".join(f"{ord(c)}u32" for c in kw.arg)
                lines.append(f"{nm}.set(&[{pts}], {vc});")
            return "{ " + " ".join(lines) + " () }", NONE
        if attr == "popitem":
            if n.args:
                self.err(n, "popitem takes no arguments")
            if kt != INT:
                self.err(n, "popitem on str-key dicts is not supported yet")
            k = self.fresh("k")
            return (f"{{ if {nm}.v.is_empty() {{ return Err(6); }} "
                    f"let {k} = {nm}.k[{nm}.k.len() - 1]; "
                    f"let __v = {nm}.pop({k})?; ({k}, __v) }}"), _tuple_type([INT, vt])
        # pop / setdefault need key (+ optional default)
        if attr == "pop" and not 1 <= len(n.args) <= 2:
            self.err(n, "pop takes 1-2 arguments")
        if attr == "setdefault" and not 1 <= len(n.args) <= 2:
            self.err(n, "setdefault takes 1-2 arguments")
        if len(n.args) == 2:
            dc, dt = self.ex(n.args[1])
            if dt != vt:
                if vt == FLOAT and dt == INT:
                    dc = f"({dc} as f64)"
                else:
                    self.err(n, f"default must be {vt}")
        elif attr == "setdefault":
            self.err(n, "setdefault without a default inserts None (not supported)")
        if kt == INT:
            kc, kty = self.ex(n.args[0])
            if kty == BOOL:
                kc = f"({kc} as i64)"
            elif kty != INT:
                self.err(n, "dict key must be int")
            k = self.fresh("k")
            if attr == "pop":
                if len(n.args) == 2:
                    return (f"{{ let {k} = {kc}; match {nm}.pop({k}) "
                            f"{{ Ok(v) => v, Err(_) => {dc} }} }}"), vt
                return f"{nm}.pop({kc})?", vt
            return (f"{{ let {k} = {kc}; "
                    f"match dict_find_i(&{nm}.idx, &{nm}.k, {k}) "
                    f"{{ Some(__i) => {nm}.v[__i], None => {{ {nm}.set({k}, {dc}); {dc} }} }} }}"), vt
        ref = self._str_ref(n.args[0])
        if ref is not None:
            setup, refcode = ref
            k = self.fresh("k")
            if attr == "pop":
                if len(n.args) == 2:
                    return (f"{{ {setup}let {k} = ({refcode}).to_vec(); "
                            f"match {nm}.pop(&{k}) {{ Ok(v) => v, Err(_) => {dc} }} }}"), vt
                return f"{{ {setup}{nm}.pop({refcode})? }}", vt
            return (f"{{ {setup}let {k} = ({refcode}).to_vec(); "
                    f"match dict_find_str(&{nm}.idx, &{nm}.kd, &{nm}.ko, {nm}.v.len(), &{k}) "
                    f"{{ Some(__i) => {nm}.v[__i], None => {{ {nm}.set(&{k}, {dc}); {dc} }} }} }}"), vt
        kc, kty = self.ex(n.args[0])
        if kty != CHAR:
            self.err(n, "dict key must be str")
        if attr == "pop":
            if len(n.args) == 2:
                return f"match {nm}.pop(&[{kc}]) {{ Ok(v) => v, Err(_) => {dc} }}", vt
            return f"{nm}.pop(&[{kc}])?", vt
        return (f"match dict_find_str(&{nm}.idx, &{nm}.kd, &{nm}.ko, {nm}.v.len(), &[{kc}]) "
                f"{{ Some(__i) => {nm}.v[__i], None => {{ {nm}.set(&[{kc}], {dc}); {dc} }} }}"), vt

    def call_unit(self, n, jf):
        if getattr(jf, "_is_generator", False):
            self.err(n, "calling a compiled generator from compiled code is not supported")
        argc, argt = [], []
        for a in n.args:
            at = self.vars.get(a.id) if isinstance(a, ast.Name) else None
            if at in ELEM:
                self.need_defined(a.id, a)
                argc.append(f"&mut {a.id}")
                argt.append(at)
            elif at == STR:
                self.need_defined(a.id, a)
                argc.append(f"({a.id}).to_vec()")
                argt.append(STR)
            elif _is_dict(at):
                self.need_defined(a.id, a)
                argc.append(f"&mut {a.id}")
                argt.append(at)
            else:
                c, t = self.ex(a)
                if t in ELEM or _is_dict(t):
                    self.err(n, "pass lists/dicts to compiled functions as plain variables")
                if t == STR:
                    argc.append(f"({c}).to_vec()")
                else:
                    argc.append(c)
                argt.append(t)
        argt = tuple(argt)
        if len(argt) != len(jf._params):
            self.err(n, "wrong number of arguments (defaults are not supported)")
        unit = self.crate.unit_for(jf, argt)
        self.unit.leaf = False
        return f"{unit.name}({', '.join(argc + ['__d + 1'])})?", unit.ret

    # builtins ---------------------------------------------------------------
    def b_abs(self, n):
        c, t = self.one(n)
        if t == INT:
            return f"ck({c}.checked_abs())?", INT
        if t == FLOAT:
            return f"({c}).abs()", FLOAT
        self.err(n, "abs() of non-number")

    def one(self, n):
        if len(n.args) != 1:
            self.err(n, "expected one argument")
        return self.ex(n.args[0])

    def _minmax(self, n, name):
        if len(n.args) == 1:
            sref = self._str_ref(n.args[0])
            if sref is not None:
                setup, refcode = sref
                cmp = "<" if name == "min" else ">"
                v, x, w = self.fresh("v"), self.fresh("x"), self.fresh("w")
                return (f"{{ {setup}let {w} = {refcode}; "
                        f"if {w}.is_empty() {{ return Err(2); }} "
                        f"let mut {v} = {w}[0]; "
                        f"for &{x} in &{w}[1..] {{ if {x} {cmp} {v} {{ {v} = {x}; }} }} "
                        f"{v} }}"), CHAR
            ref = self._list_ref(n.args[0])
            if ref is not None:
                setup, refcode, lt = ref
                et = ELEM[lt]
                cmp = "<" if name == "min" else ">"
                v, x, w = self.fresh("v"), self.fresh("x"), self.fresh("w")
                return (f"{{ {setup}let {w} = {refcode}; "
                        f"if {w}.is_empty() {{ return Err(2); }} "
                        f"let mut {v} = {w}[0]; "
                        f"for &{x} in &{w}[1..] {{ if {x} {cmp} {v} {{ {v} = {x}; }} }} "
                        f"{v} }}"), et
        if len(n.args) < 2:
            self.err(n, f"{name}() needs two or more arguments, or one list")
        items = [self.ex(a) for a in n.args]
        t = items[0][1]
        if t == CHAR and all(x[1] == CHAR for x in items):
            pass
        elif t not in (INT, FLOAT) or any(x[1] != t for x in items):
            self.err(n, f"{name}() needs arguments that are all int, all float or all chars")
        cur = items[0][0]
        cmp = "<" if name == "min" else ">"
        for c, _ in items[1:]:
            a, b = self.fresh("m"), self.fresh("m")
            cur = f"{{ let {a} = {cur}; let {b} = {c}; if {b} {cmp} {a} {{ {b} }} else {{ {a} }} }}"
        return cur, t

    def b_min(self, n):
        return self._minmax(n, "min")

    def b_max(self, n):
        return self._minmax(n, "max")

    def b_round(self, n):
        if len(n.args) != 1:
            self.err(n, "round() with ndigits uses decimal rounding and is not supported")
        c, t = self.ex(n.args[0])
        if t == INT:
            return c, INT
        if t == FLOAT:
            # Rust round_ties_even == Python round() half-to-even.
            return f"f2i(({c}).round_ties_even())?", INT
        self.err(n, "round() of non-number")

    def b_int(self, n):
        if len(n.args) == 2:
            ref = self._str_ref(n.args[0])
            bc, bt = self.ex(n.args[1])
            if ref is None or bt != INT:
                self.err(n, "int(x, base) needs a string and int base")
            setup, refcode = ref
            return f"{{ {setup}parse_int_str({refcode}, {bc})? }}", INT
        c, t = self.one(n)
        if t == INT:
            return c, INT
        if t == BOOL:
            return f"({c} as i64)", INT
        if t == FLOAT:
            return f"f2i(({c}).trunc())?", INT
        if t in (STR, CHAR):
            ref = self._str_ref(n.args[0])
            if ref is not None:
                setup, refcode = ref
                return f"{{ {setup}parse_int_str({refcode}, 10)? }}", INT
            return f"parse_int_str(&[{c}], 10)?", INT
        self.err(n, "int() argument")

    def b_float(self, n):
        c, t = self.one(n)
        if t == FLOAT:
            return c, FLOAT
        if t in (INT, BOOL):
            return f"({c} as f64)", FLOAT
        if t in (STR, CHAR):
            ref = self._str_ref(n.args[0])
            if ref is not None:
                setup, refcode = ref
                return f"{{ {setup}parse_float_str({refcode})? }}", FLOAT
            return f"parse_float_str(&[{c}])?", FLOAT
        self.err(n, "float() argument")

    def b_sorted(self, n):
        if len(n.args) != 1 or any(k.arg not in ("reverse",) for k in n.keywords):
            self.err(n, "sorted() with key= is not supported")
        rev = "false"
        for k in n.keywords:
            rev = f"({self.truth(k.value)})"
        node = n.args[0]
        if isinstance(node, ast.Name) and self.vars.get(node.id) in ELEM:
            nm, lt = node.id, self.vars[node.id]
            self.need_defined(nm, n)
            k = self.fresh("v")
            if lt == LINT:
                cmp_ = f"{k}.sort_unstable();"
            elif lt == LFLOAT:
                cmp_ = f"{k}.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));"
            else:
                cmp_ = f"{k}.sort();"
            return (f"{{ let mut {k} = {nm}.clone(); {cmp_} "
                    f"if {rev} {{ {k}.reverse(); }} {k} }}"), lt
        ref = self._str_ref(node)
        if ref is not None:
            setup, refcode = ref
            k = self.fresh("v")
            return (f"{{ {setup}let mut {k}: Vec<u32> = ({refcode}).to_vec(); "
                    f"{k}.sort_unstable(); if {rev} {{ {k}.reverse(); }} "
                    f"{k}.iter().map(|&c| vec![c]).collect::<Vec<_>>() }}"), LSTR
        self.err(n, "sorted() needs a list or str variable")

    def b_reversed(self, n):
        # reversed() returns an iterator in Python; materialising it as a
        # list value would change type semantics, so only list(reversed())
        # and iteration contexts (handled elsewhere) compile.
        self.err(n, "reversed() returns an iterator; use list(reversed(...)) "
                    "or iterate it in a for loop")
        node = n.args[0]
        if isinstance(node, ast.Name) and self.vars.get(node.id) in ELEM:
            nm, lt = node.id, self.vars[node.id]
            self.need_defined(nm, n)
            k = self.fresh("v")
            return f"{{ let mut {k} = {nm}.clone(); {k}.reverse(); {k} }}", lt
        ref = self._str_ref(node)
        if ref is not None:
            setup, refcode = ref
            k = self.fresh("v")
            return (f"{{ {setup}let mut {k}: Vec<u32> = {refcode}.to_vec(); "
                    f"{k}.reverse(); {k} }}"), STR
        self.err(n, "reversed() needs a list or str variable")

    def b_list(self, n):
        if len(n.args) != 1:
            self.err(n, "list() takes one argument here")
        node = n.args[0]
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) \
                and node.func.id == "reversed" and len(node.args) == 1:
            inner = node.args[0]
            if isinstance(inner, ast.Name) and self.vars.get(inner.id) in ELEM:
                self.need_defined(inner.id, n)
                k = self.fresh("v")
                return (f"{{ let mut {k} = {inner.id}.clone(); {k}.reverse(); {k} }}",
                        self.vars[inner.id])
            ref = self._str_ref(inner)
            if ref is not None:
                setup, refcode = ref
                k = self.fresh("v")
                return (f"{{ {setup}let mut {k}: Vec<u32> = ({refcode}).to_vec(); "
                        f"{k}.reverse(); "
                        f"{k}.iter().map(|&c| vec![c]).collect::<Vec<_>>() }}"), LSTR
            self.err(n, "list(reversed(...)) needs a list or str variable")
        if isinstance(node, ast.Name) and self.vars.get(node.id) in ELEM:
            self.need_defined(node.id, n)
            return f"{node.id}.clone()", self.vars[node.id]
        ref = self._str_ref(node)
        if ref is not None:
            setup, refcode = ref
            return (f"{{ {setup}({refcode}).iter().map(|&c| vec![c])"
                    f".collect::<Vec<_>>() }}"), LSTR
        nm = self._dict_name(node)
        if nm is not None:
            kt, _ = _dict_kv(self.vars[nm])
            if kt == INT:
                return f"{nm}.k.clone()", LINT
            k = self.fresh("i")
            return (f"(0..{nm}.ko.len() - 1).map(|{k}| "
                    f"dict_key_str(&{nm}.kd, &{nm}.ko, {k}).to_vec())"
                    f".collect::<Vec<_>>()"), LSTR
        c, t = self.ex(node)
        if t in ELEM:
            return c, t
        self.err(n, "list() argument is not supported")

    def b_dict(self, n):
        if n.args:
            self.err(n, "dict() with arguments is not supported; use a literal")
        if not n.keywords:
            self.err(n, "empty dict() needs an annotation: d: dict[int, int] = {}")
        # dict(a=1, b=2) -> dict[str, int|float]
        vals = []
        vt = None
        for k in n.keywords:
            c, t = self.ex(k.value)
            if vt is None:
                vt = t
            elif t != vt:
                self.err(n, "dict() values must share one type")
            vals.append((k.arg, c))
        if vt not in (INT, FLOAT):
            self.err(n, "dict() values must be int or float")
        dt = f"dict[str,{vt}]"
        rust_t = RUST_TYPE[dt]
        k = self.fresh("d")
        sets = " ".join(
            f"{k}.set(&{self._cps_code(name)}, {c});" for name, c in vals)
        return f"{{ let mut {k} = {rust_t}::default(); {sets} {k} }}", dt

    def b_repr(self, n):
        if len(n.args) != 1:
            self.err(n, "repr takes one argument")
        return self._repr_code(n.args[0]), STR

    def b_ascii(self, n):
        if len(n.args) != 1:
            self.err(n, "ascii takes one argument")
        c, t = self.ex(n.args[0])
        if t in (STR, CHAR):
            self._need_unicode()
            ref = self._str_arg(n.args[0])
            return f"{{ {ref[0]}repr_str({ref[1]}, true) }}", STR
        return self._repr_code(n.args[0]), STR

    def b_format(self, n):
        if len(n.args) not in (1, 2):
            self.err(n, "format takes one or two arguments")
        if len(n.args) == 2:
            ref = self._str_arg(n.args[1])
            spec_code = f"{{ {ref[0]}{ref[1]}.to_vec() }}"
        else:
            spec_code = "Vec::new()"
        return self._format_value(n.args[0], -1, spec_code), STR

    def b_str(self, n):
        if len(n.args) == 0:
            return "Vec::new()", STR
        if len(n.args) != 1:
            self.err(n, "str() with encoding arguments is not supported")
        a = n.args[0]
        if isinstance(a, ast.Name) and a.id in self.exc_vars:
            self._ensure_excmsg()
            return "__excmsg.clone()", STR
        c, t = self.ex(a)
        if t == STR:
            return f"({c}).to_vec()", STR
        if t == CHAR:
            return f"vec![{c}]", STR
        if t == INT:
            return f"str_of_i({c})", STR
        if t == FLOAT:
            return f"str_of_f({c})", STR
        if t == BOOL:
            return f"str_of_b({c})", STR
        if t == NONE:
            return 'vec![78u32, 111u32, 110u32, 101u32]', STR
        self.err(n, f"str() of {t} is not supported")

    def b_bool(self, n):
        if len(n.args) != 1:
            self.err(n, "bool() needs one argument")
        return self.truth(n.args[0]), BOOL

    def b_ord(self, n):
        c, t = self.one(n)
        if t == CHAR:
            return f"({c} as i64)", INT
        if t == STR:
            w = self.fresh("w")
            return (f"{{ let {w} = ({c}).to_vec(); "
                    f"if {w}.len() != 1 {{ return Err(2); }} {w}[0] as i64 }}"), INT
        self.err(n, "ord() needs a character")

    def b_chr(self, n):
        c, t = self.one(n)
        if t == BOOL:
            c = f"({c} as i64)"
        elif t != INT:
            self.err(n, "chr() needs an int")
        k = self.fresh("k")
        return (f"{{ let {k} = {c}; if {k} < 0 || {k} > 0x10FFFF {{ return Err(2); }} "
                f"{k} as u32 }}"), CHAR

    def b_len(self, n):
        a = n.args[0] if len(n.args) == 1 else None
        if a is not None:
            nm = self._dict_name(a)
            if nm is not None:
                return f"({nm}.v.len() as i64)", INT
            sref = self._str_ref(a)
            if sref is not None:
                setup, refcode = sref
                if setup:
                    return f"{{ {setup}(({refcode}).len() as i64) }}", INT
                return f"(({refcode}).len() as i64)", INT
            ref = self._list_ref(a)
            if ref is not None:
                setup, refcode, _ = ref
                if setup:
                    return f"{{ {setup}(({refcode}).len() as i64) }}", INT
                return f"(({refcode}).len() as i64)", INT
            c, t = self.ex(a)
            if _is_tuple(t):
                return f"({len(_tuple_elems(t))}i64)", INT
            if t in (BYTES, STR, LINT, LFLT, LSTR):
                return f"(({c}).len() as i64)", INT
        self.err(n, "len() is only supported on lists, slices, tuples, strings and dicts")

    def b_sum(self, n):
        a = n.args[0] if len(n.args) == 1 else None
        if a is not None:
            ref = self._list_ref(a)
            if ref is not None and ref[2] == LINT:
                setup, refcode, _ = ref
                if setup:
                    return f"{{ {setup}sum_i({refcode})? }}", INT
                return f"sum_i({refcode})?", INT
        self.err(n, "sum() is only supported on int lists (float sums use compensated "
                    "summation in CPython and would not match)")

    def math_call(self, n, fn):
        args = [self.ex(a) for a in n.args]

        def f64s():
            out = []
            for c, t in args:
                if t not in (INT, FLOAT):
                    self.err(n, f"math.{fn}() needs numbers")
                out.append(f"({c} as f64)" if t == INT else c)
            return out

        if fn in _MATH_FN1 and len(args) == 1:
            (x,) = f64s()
            v = self.fresh("x")
            return (f"{{ let {v}: f64 = {x}; mc({v}.{_MATH_FN1[fn]}(), {v}.is_nan(), {v}.is_finite())? }}"), FLOAT
        if fn == "log" and len(args) == 1:
            (x,) = f64s()
            v = self.fresh("x")
            return (f"{{ let {v}: f64 = {x}; if {v} <= 0.0 {{ return Err(2); }} "
                    f"mc({v}.ln(), {v}.is_nan(), {v}.is_finite())? }}"), FLOAT
        if fn == "fabs" and len(args) == 1:
            return f"({f64s()[0]}).abs()", FLOAT
        if fn in ("floor", "ceil") and len(args) == 1:
            if args[0][1] == INT:
                return args[0][0], INT
            return f"f2i(({f64s()[0]}).{fn}())?", INT
        if fn == "atan2" and len(args) == 2:
            a, b = f64s()
            return f"({a}).atan2({b})", FLOAT
        if fn == "hypot" and len(args) == 2:
            a, b = f64s()
            x, y = self.fresh("x"), self.fresh("y")
            return (f"{{ let {x}: f64 = {a}; let {y}: f64 = {b}; mc({x}.hypot({y}), {x}.is_nan() || {y}.is_nan(), "
                    f"{x}.is_finite() && {y}.is_finite())? }}"), FLOAT
        if fn == "isnan" and len(args) == 1:
            return f"({f64s()[0]}).is_nan()", BOOL
        if fn == "isinf" and len(args) == 1:
            return f"({f64s()[0]}).is_infinite()", BOOL
        self.err(n, f"math.{fn}() is not supported")


# ─────────────────────────────────────────────────────────────────────────────
# Build + load
# ─────────────────────────────────────────────────────────────────────────────
def cache_dir() -> str:
    d = os.environ.get("COPPERHEAD_CACHE")
    if not d:
        base = os.environ.get("LOCALAPPDATA") if os.name == "nt" else os.environ.get("XDG_CACHE_HOME")
        base = base or os.path.join(os.path.expanduser("~"), ".cache")
        d = os.path.join(base, "copperhead")
    os.makedirs(d, exist_ok=True)
    return d


def _find_rustc() -> Optional[str]:
    p = os.environ.get("RUSTC") or shutil.which("rustc")
    if p:
        return p
    cand = os.path.join(os.path.expanduser("~"), ".cargo", "bin", "rustc" + (".exe" if os.name == "nt" else ""))
    return cand if os.path.exists(cand) else None


def rust_available() -> bool:
    return _find_rustc() is not None


_RUSTC_VERSION: Optional[str] = None


def _rustc_version(rustc: str) -> str:
    global _RUSTC_VERSION
    if _RUSTC_VERSION is not None:
        return _RUSTC_VERSION
    # Disk-cache the version string (rustc -vV costs 30-78ms per process),
    # validated by the rustc binary's path/mtime/size.
    stamp = None
    cache_file = None
    try:
        st = os.stat(rustc)
        stamp = f"{rustc}|{st.st_mtime_ns}|{st.st_size}"
        cache_file = os.path.join(cache_dir(), "rustc-version.txt")
        with open(cache_file, encoding="utf-8") as f:
            head, _, body = f.read().partition("\n")
        if head == stamp and body:
            _RUSTC_VERSION = body
            return _RUSTC_VERSION
    except OSError:
        pass
    try:
        _RUSTC_VERSION = subprocess.run([rustc, "-vV"], capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=30).stdout
    except Exception:
        _RUSTC_VERSION = "unknown"
    if stamp and cache_file and _RUSTC_VERSION != "unknown":
        try:
            with open(cache_file, "w", encoding="utf-8") as f:
                f.write(stamp + "\n" + _RUSTC_VERSION)
        except OSError:
            pass
    return _RUSTC_VERSION


def _lib_ext() -> str:
    return ".dll" if sys.platform == "win32" else ".dylib" if sys.platform == "darwin" else ".so"


def clear_cache() -> None:
    d = cache_dir()
    for f in os.listdir(d):
        if f.startswith("cp_"):
            try:
                os.remove(os.path.join(d, f))
            except OSError:
                pass


def _prune_cache(d: str, keep: str) -> None:
    """Bound cache growth: delete oldest libs (LRU by mtime, touched on
    hit) until under COPPERHEAD_CACHE_MAX_MB (default 512; 0 = no cap)."""
    try:
        cap_mb = float(os.environ.get("COPPERHEAD_CACHE_MAX_MB", "512"))
    except ValueError:
        cap_mb = 512.0
    if cap_mb <= 0:
        return
    try:
        entries = []
        total = 0
        for f in os.listdir(d):
            if f.startswith("cp_") and not f.startswith("cp_tmp"):
                path = os.path.join(d, f)
                try:
                    st = os.stat(path)
                except OSError:
                    continue
                entries.append((st.st_mtime, st.st_size, path))
                total += st.st_size
        entries.sort()
        cap = cap_mb * 1024 * 1024
        for _, size, path in entries:
            if total <= cap:
                break
            if path == keep:
                continue
            try:
                os.remove(path)
                total -= size
            except OSError:
                pass
    except OSError:
        pass


def build_library(rust_src: str, key_extra: str = "") -> str:
    """Compile Rust source to a shared library (content-hash cached). Returns its path.

    Cache key covers source + rustc version + flags, so editing a function
    or upgrading rustc produces a new entry (old ones age out via pruning).
    Concurrent compiles of the same specialisation are serialised with a
    lock directory; the loser reuses the winner's library.
    """
    rustc = _find_rustc()
    if not rustc:
        raise BuildError("rustc not found - install Rust from https://rustup.rs to enable compilation")
    # strip=symbols: 4.45MB -> 0.31MB per lib on Linux, same runtime speed;
    # the cache was 1.8GB before this. codegen-units=1 kept (runtime win
    # measured earlier, compile cost small for these tiny crates).
    flags = ["-C", "opt-level=3", "-C", "panic=abort", "-C", "debuginfo=0",
             "-C", "codegen-units=1", "-C", "strip=symbols", "--edition", "2021"]
    # key_extra carries the optimizer version/settings for optimized
    # builds, so an optimizer change never reuses a stale library even
    # if two optimizer versions happen to emit identical source.
    h = hashlib.sha256((rust_src + _rustc_version(rustc) + " ".join(flags)
                        + key_extra).encode()).hexdigest()[:24]
    d = cache_dir()
    out = os.path.join(d, f"cp_{h}{_lib_ext()}")
    if os.path.exists(out):
        try:
            os.utime(out)  # LRU touch for pruning
        except OSError:
            pass
        return out
    lock = os.path.join(d, f"cp_{h}.lock")
    acquired = False
    deadline = time.time() + 180
    while time.time() < deadline:
        try:
            os.mkdir(lock)
            acquired = True
            break
        except FileExistsError:
            if os.path.exists(out):
                return out
            try:
                if time.time() - os.stat(lock).st_mtime > 180:
                    os.rmdir(lock)  # stale lock from a crashed compile
                    continue
            except OSError:
                pass
            time.sleep(0.05)
        except OSError:
            break
    try:
        if os.path.exists(out):
            return out
        src = os.path.join(d, f"cp_tmp{os.getpid()}_{threading.get_ident()}_{h}.rs")
        with open(src, "w", encoding="utf-8") as f:
            f.write(rust_src)
        tmp = os.path.join(d, f"cp_tmp{os.getpid()}_{threading.get_ident()}_{h}{_lib_ext()}")
        try:
            r = subprocess.run([rustc, "--crate-type", "cdylib", *flags, "-o", tmp, src],
                               capture_output=True, text=True, encoding="utf-8",
                               errors="replace", timeout=300)
        finally:
            try:
                os.remove(src)
            except OSError:
                pass
        if r.returncode != 0:
            raise BuildError("rustc failed:\n" + r.stderr[-3000:])
        try:
            os.replace(tmp, out)
        except OSError:
            if not os.path.exists(out):
                raise
        for extra in (tmp + ".lib", tmp + ".exp", tmp[:-len(_lib_ext())] + ".pdb", tmp + ".pdb"):
            try:
                os.remove(extra)
            except OSError:
                pass
    finally:
        if acquired:
            try:
                os.rmdir(lock)
            except OSError:
                pass
    _prune_cache(d, keep=out)
    return out


_CTYPE = {INT: ctypes.c_int64, FLOAT: ctypes.c_double, BOOL: ctypes.c_bool}


def _classify(v) -> Optional[str]:
    t = type(v)
    if t is bool:
        return BOOL
    if t is int:
        return INT if MIN_I64 <= v <= MAX_I64 else None
    if t is float:
        return FLOAT
    if t is str:
        return STR
    if t is bytes:
        return BYTES
    if t is dict:
        if not v:
            return None  # key/value types unknowable; runs in Python
        # Exact-type homogeneity via element type ids: C-speed,
        # unlike a per-element Python predicate -- classification
        # runs on every call, so a 200k-element container must not
        # cost milliseconds of guard overhead (it made dot product
        # slower than CPython).  The first key/value must already
        # be an exact builtin scalar type before the set scan, so
        # the common case never hashes a custom type object.
        k0 = type(next(iter(v)))
        if k0 is int:
            if not homogeneous_exact(v, int) or \
                    not (MIN_I64 <= min(v) and max(v) <= MAX_I64):
                return None
            kt = INT
        elif k0 is str:
            if not homogeneous_exact(v, str):
                return None
            kt = STR
        else:
            return None
        vals = v.values()
        v0 = type(next(iter(vals)))
        if v0 is int:
            if not homogeneous_exact(vals, int) or \
                    not (MIN_I64 <= min(vals)
                         and max(vals) <= MAX_I64):
                return None
            vt = INT
        elif v0 is float:
            if not homogeneous_exact(vals, float):
                return None
            vt = FLOAT
        else:
            return None
        return _dict_type(kt, vt)
    if t is tuple:
        elems = [_classify(x) for x in v]
        if elems and all(e in SCALARS or e in (STR, BYTES) for e in elems):
            return _tuple_type(elems)
        return None
    if t is list:
        if not v:
            return None
        # See dict branch: exact homogeneity at C speed.
        t0 = type(v[0])
        if t0 is int:
            return LINT if homogeneous_exact(v, int) else None
        if t0 is float:
            return LFLT if homogeneous_exact(v, float) else None
        if t0 is str:
            return LSTR if homogeneous_exact(v, str) else None
        return None
    if t is array.array:
        return LINT if v.typecode == "q" else LFLT if v.typecode == "d" else None
    # Trusted classification: exact ndarray identity before any
    # attribute access -- getattr(v, "dtype") on an arbitrary
    # object executes its properties/descriptors, and a fake
    # numpy.ndarray class must not be treated as an array.
    if _trust_is_ndarray(v):
        desc = _trust_classify(v)
        # desc: ndarray, dtype_str, kind, ndim, shape, layout,
        # writeable, hasobject.  Only plain 1-D int64/float64
        # C-contiguous arrays map to a Rust buffer.
        if desc[3] == 1 and desc[5] == "C" and not desc[7]:
            if desc[1] in ("<i8", "=i8", "|i8"):
                return LINT
            if desc[1] in ("<f8", "=f8", "|f8"):
                return LFLT
    return None


def _to_buffer(v, t):
    """Returns (pointer, length, keepalive)."""
    if type(v) is list:
        a = array.array("q" if t == LINT else "d", v)
        p, n = a.buffer_info()
        return p, n, a
    if type(v) is array.array:
        p, n = v.buffer_info()
        return p, n, v
    return v.ctypes.data, v.shape[0], v


def _str_buffer(v):
    a = array.array("I", (ord(ch) for ch in v))
    p, n = a.buffer_info()
    return p, n, a


def _arg_flat(v, t):
    """Flatten one argument to ctypes values; returns (flat, keepalives)."""
    if t in SCALARS:
        return [v], []
    if _is_tuple(t):
        flat, keep = [], []
        for x, e in zip(v, _tuple_elems(t)):
            f, k = _arg_flat(x, e)
            flat += f
            keep += k
        return flat, keep
    if t == STR:
        p, n, k = _str_buffer(v)
        return [p, n], [k]
    if t == BYTES:
        a = array.array("B", v)
        p, n = a.buffer_info()
        return [p, n], [a]
    if t == LSTR:
        flat_pts = []
        offsets = [0]
        for item in v:
            flat_pts.extend(ord(ch) for ch in item)
            offsets.append(len(flat_pts))
        kd = array.array("I", flat_pts)
        ko = array.array("q", offsets)
        kdp, kdn = kd.buffer_info()
        kop, kon = ko.buffer_info()
        return [kdp, kdn, kop, kon], [kd, ko]
    if _is_dict(t):
        kt, vt = _dict_kv(t)
        vals = array.array("q" if vt == INT else "d", v.values())
        vp, vn = vals.buffer_info()
        if kt == INT:
            keys = array.array("q", v.keys())
            kp, kn = keys.buffer_info()
            return [kp, kn, vp, vn], [keys, vals]
        flat_pts = []
        offsets = [0]
        for key in v.keys():
            flat_pts.extend(ord(ch) for ch in key)
            offsets.append(len(flat_pts))
        kd = array.array("I", flat_pts)
        ko = array.array("q", offsets)
        kdp, kdn = kd.buffer_info()
        kop, kon = ko.buffer_info()
        return [kdp, kdn, kop, kon, vp, vn], [kd, ko, vals]
    p, n, k = _to_buffer(v, t)
    return [p, n], [k]


def _out_buffers(t):
    """Buffer element kinds needed to return/copy-back a value of type t.
    None for scalar/tuple (handled separately)."""
    if t == STR or t == LSTR:
        return ["u32"] if t == STR else ["u32", "i64"]
    if t == LINT:
        return ["i64"]
    if t == LFLT:
        return ["f64"]
    if t == BYTES:
        return ["u8"]
    if _is_dict(t):
        k, v = _dict_kv(t)
        vk = "i64" if v == INT else "f64"
        return ["i64", vk] if k == INT else ["u32", "i64", vk]
    return None


def _decode_buffers(t, bufs):
    """bufs: list of python lists, one per _out_buffers(t) entry."""
    if t == STR:
        return "".join(chr(c) for c in bufs[0])
    if t in (LINT, LFLT):
        return list(bufs[0])
    if t == BYTES:
        return bytes(bufs[0])
    if t == LSTR:
        data, off = bufs
        return ["".join(chr(c) for c in data[off[i]:off[i + 1]])
                for i in range(len(off) - 1)]
    if _is_dict(t):
        k, v = _dict_kv(t)
        if k == INT:
            return dict(zip(bufs[0], bufs[1]))
        data, off, vals = bufs
        keys = ["".join(chr(c) for c in data[off[i]:off[i + 1]])
                for i in range(len(off) - 1)]
        return dict(zip(keys, vals))
    raise AssertionError(t)


_READONLY_CALLS = {"len", "min", "max", "sum", "abs", "enumerate",
                   "zip", "range", "sorted", "reversed", "bool",
                   "int", "float", "ord"}
_MUTATING_METHODS = {"append", "extend", "insert", "remove", "pop",
                     "clear", "sort", "reverse", "update", "add",
                     "discard", "setdefault", "popitem"}


def _work_profile(tree, params):
    """Static complexity profile for compilation admission.

    Returns (base_ops, loops, bulk, loop_bound_params) where
    ``loops`` is a tree: each entry is (trips_spec, body_profile)
    and body_profile has the same shape, so nested loops multiply
    recursively -- ``for i in range(n): for j in range(n): ...``
    is n*n body work, not n + n.  ``bulk`` is
    [(length_spec, weight)] for whole-container builtin calls
    (sum/min/max/sorted/...).

    Bounds are abstract-interpreted, not just recognised in
    ``range(...)`` directly: an environment maps each local name
    to a value spec -- ``("const", v)`` / ``("param", i)`` /
    ``("len", i)`` / ``("size", i)`` / ``("shape_dim", i, d)`` /
    ``("bin", op, l, r)`` / ``("maxof", specs)`` /
    ``("container", length_spec)`` / ``("unknown",)`` -- threaded
    through assignments, aug-assignments, branches (joined by
    max-of, the may-value that costs the most) and loops (joined
    with the pre-loop environment, since the body may run zero
    times).  So ``m = n * 2; range(m)``, ``m = len(a)``,
    ``n //= 2; range(n)`` and ``m = n + len(a)`` all estimate
    from the actual arguments.  A bound the analysis cannot
    resolve stays ``("unknown",)``; admission routes those to
    measured runtime admission instead of guessing.

    ``len`` and ``size`` are distinct specs: ``len(a)`` and
    iteration over an ndarray are ``shape[0]``, ``a.size`` is the
    total element count, and bulk ``sum(a)`` touches every
    element (``("sumlen", i)``) while ``min(a)`` / ``sorted(a)``
    iterate axis 0 only.  Range bounds are start/stop/step, not
    "the last argument": ``range(-100000)`` is zero trips,
    ``range(0, n, 1000)`` is n/1000, ``range(n, 0, -1)`` is n.
    An int argument's magnitude is work ONLY when it bounds a
    loop (directly or through a computed local): ``tiny(10**18)``
    for ``def tiny(n): return n + 1`` is one addition, not 10**18
    operations.
    """
    if tree is None:
        return (0, [], [], set())
    param_index = {name: i for i, name in enumerate(params)}
    loop_bound = set()
    UNKNOWN = ("unknown",)
    MATH_CALLS = ("exp", "log", "log2", "log10", "sin", "cos",
                  "tan", "sqrt", "pow", "atan2", "sinh", "cosh")
    BULK_CALLS = ("sum", "min", "max", "sorted", "reversed",
                  "list", "tuple", "set", "frozenset", "dict")
    CONTAINER_CALLS = ("list", "tuple", "set", "frozenset",
                       "sorted", "reversed", "dict", "enumerate",
                       "zip", "range", "prange")
    BIN_OPS = {ast.Add: "+", ast.Sub: "-", ast.Mult: "*",
               ast.FloorDiv: "//", ast.Div: "/", ast.Mod: "%",
               ast.Pow: "**", ast.LShift: "<<", ast.RShift: ">>",
               ast.BitOr: "|", ast.BitAnd: "&", ast.BitXor: "^"}

    def note_params(spec):
        """Int parameters referenced by a bound/length spec are
        loop-bound: their magnitude classes the size bucket."""
        if isinstance(spec, tuple) and spec:
            if spec[0] == "param":
                loop_bound.add(spec[1])
                return
            for part in spec[1:]:
                note_params(part)

    def merge_spec(a, b):
        if a == b:
            return a
        parts = []
        for s in (a, b):
            for p in (s[1] if s[0] == "maxof" else (s,)):
                if p not in parts:
                    parts.append(p)
        return ("maxof", tuple(parts))

    def merge_env(a, b):
        out = {}
        for k in a.keys() | b.keys():
            if k in a and k in b:
                out[k] = merge_spec(a[k], b[k])
            elif k in a:
                out[k] = merge_spec(a[k], UNKNOWN)
            else:
                out[k] = merge_spec(UNKNOWN, b[k])
        return out

    def len_of_spec(spec):
        """Length spec of a value with this spec (dual-use: a
        parameter spec is an int bound if the argument is an int
        and a container length if it is a container; the runtime
        argument decides, and the wrong case estimates zero)."""
        kind = spec[0]
        if kind == "param":
            return ("len", spec[1])
        if kind == "container":
            return spec[1]
        if kind == "maxof":
            return ("maxof", tuple(len_of_spec(s) for s in spec[1]))
        if kind == "bin":
            op, left, right = spec[1], spec[2], spec[3]
            if op == "+":
                return ("bin", "+", len_of_spec(left),
                        len_of_spec(right))
            if op == "*":
                if left[0] == "const" and right[0] in (
                        "param", "container", "maxof", "bin"):
                    return ("bin", "*", left, len_of_spec(right))
                return ("bin", "*", len_of_spec(left), right)
            return ("const", 0)
        if kind == "unknown":
            return UNKNOWN
        return ("const", 0)

    def slice_len_spec(node, env):
        length = container_len_spec(node.value, env)
        sl = node.slice
        if not isinstance(sl, ast.Slice):
            return UNKNOWN
        if sl.upper is not None:
            upper = expr_spec(sl.upper, env)
            if upper[0] == "const" and upper[1] < 0:
                length = ("bin", "+", length, upper)
            else:
                length = ("minof", (length, upper))
        if sl.lower is not None:
            lower = expr_spec(sl.lower, env)
            if lower[0] == "const" and lower[1] < 0:
                length = ("minof", (length, ("const", -lower[1])))
            elif lower != ("const", 0):
                length = merge_spec(
                    ("bin", "-", length, lower), ("const", 0))
        if sl.step is not None:
            step = expr_spec(sl.step, env)
            if step[0] == "const" and abs(step[1]) > 1:
                k = abs(step[1])
                length = ("bin", "//",
                          ("bin", "+", length, ("const", k - 1)),
                          ("const", k))
        return length

    def container_len_spec(node, env):
        """Length spec of a container expression; UNKNOWN when
        unknowable, ("const", 0) when provably not a container."""
        if isinstance(node, ast.Name):
            return len_of_spec(env.get(node.id, UNKNOWN))
        if isinstance(node, ast.Constant):
            if type(node.value) in (str, bytes):
                return ("const", len(node.value))
            return ("const", 0)
        if isinstance(node, (ast.List, ast.Tuple, ast.Set)):
            return ("const", len(node.elts))
        if isinstance(node, ast.Dict):
            return ("const", len(node.keys))
        if isinstance(node, (ast.ListComp, ast.SetComp,
                             ast.DictComp, ast.GeneratorExp)):
            if any(gen.ifs for gen in node.generators):
                return UNKNOWN
            length = None
            gen_env = dict(env)
            for gen in node.generators:
                trips = trips_of(gen.iter, gen_env)
                part = ("tripsval", trips)
                length = part if length is None else \
                    ("bin", "*", length, part)
                gen_env.update(loop_target_updates(
                    gen.target, gen.iter, trips, gen_env))
            return length if length is not None else ("const", 0)
        if isinstance(node, ast.Call):
            f = node.func
            if isinstance(f, ast.Name):
                if f.id in ("range", "prange"):
                    return ("tripsval", range_trips(node, env))
                if f.id in ("list", "tuple", "set", "frozenset",
                            "sorted", "reversed", "dict",
                            "enumerate"):
                    return container_len_spec(node.args[0], env) \
                        if node.args else ("const", 0)
                if f.id == "zip":
                    return ("minof", tuple(
                        container_len_spec(a, env)
                        for a in node.args)) if node.args \
                        else ("const", 0)
                if f.id in ("len", "int", "float", "bool", "abs"):
                    return ("const", 0)
                return UNKNOWN
            if isinstance(f, ast.Attribute) and f.attr in (
                    "keys", "values", "items"):
                return container_len_spec(f.value, env)
            return UNKNOWN
        if isinstance(node, ast.Subscript):
            return slice_len_spec(node, env)
        if isinstance(node, ast.BinOp):
            if isinstance(node.op, ast.Add):
                return ("bin", "+",
                        container_len_spec(node.left, env),
                        container_len_spec(node.right, env))
            if isinstance(node.op, ast.Mult):
                left_len = container_len_spec(node.left, env)
                right_len = container_len_spec(node.right, env)
                if left_len not in (UNKNOWN, ("const", 0)):
                    return ("bin", "*", left_len,
                            expr_spec(node.right, env))
                if right_len not in (UNKNOWN, ("const", 0)):
                    return ("bin", "*", expr_spec(node.left, env),
                            right_len)
                if left_len == ("const", 0) and \
                        right_len == ("const", 0):
                    return ("const", 0)
                return UNKNOWN
            return ("const", 0)
        if isinstance(node, ast.IfExp):
            return merge_spec(container_len_spec(node.body, env),
                              container_len_spec(node.orelse, env))
        if isinstance(node, ast.BoolOp):
            length = container_len_spec(node.values[0], env)
            for v in node.values[1:]:
                length = merge_spec(
                    length, container_len_spec(v, env))
            return length
        if isinstance(node, ast.NamedExpr):
            return container_len_spec(node.value, env)
        return UNKNOWN

    def expr_spec(node, env):
        """Int-value spec of an expression."""
        if isinstance(node, ast.Constant):
            if type(node.value) is int:
                return ("const", node.value)
            if type(node.value) is bool:
                return ("const", int(node.value))
            if type(node.value) is float:
                return ("const", node.value)
            return UNKNOWN
        if isinstance(node, ast.Name):
            spec = env.get(node.id, UNKNOWN)
            return UNKNOWN if spec[0] == "container" else spec
        if isinstance(node, ast.UnaryOp):
            if isinstance(node.op, ast.USub):
                return ("neg", expr_spec(node.operand, env))
            if isinstance(node.op, ast.UAdd):
                return expr_spec(node.operand, env)
            if isinstance(node.op, ast.Invert):
                return ("bin", "-", ("const", -1),
                        expr_spec(node.operand, env))
            if isinstance(node.op, ast.Not):
                return ("maxof", (("const", 0), ("const", 1)))
            return UNKNOWN
        if isinstance(node, ast.BinOp):
            op = BIN_OPS.get(type(node.op))
            if op is None:
                return UNKNOWN
            return ("bin", op, expr_spec(node.left, env),
                    expr_spec(node.right, env))
        if isinstance(node, ast.Call):
            f = node.func
            if isinstance(f, ast.Name) and node.args:
                if f.id == "len" and len(node.args) == 1:
                    return container_len_spec(node.args[0], env)
                if f.id == "int" and len(node.args) == 1:
                    return ("intof", expr_spec(node.args[0], env))
                if f.id == "float" and len(node.args) == 1:
                    return expr_spec(node.args[0], env)
                if f.id == "abs" and len(node.args) == 1:
                    return ("abs", expr_spec(node.args[0], env))
                if f.id == "round" and len(node.args) == 1:
                    return expr_spec(node.args[0], env)
                if f.id in ("min", "max") and len(node.args) > 1:
                    return ("call" + f.id, tuple(
                        expr_spec(a, env) for a in node.args))
                if f.id == "bool":
                    return ("maxof", (("const", 0), ("const", 1)))
            return UNKNOWN
        if isinstance(node, ast.Attribute):
            if isinstance(node.value, ast.Name):
                spec = env.get(node.value.id, UNKNOWN)
                if spec[0] == "param":
                    if node.attr == "size":
                        return ("size", spec[1])
                    if node.attr == "ndim":
                        return ("ndim", spec[1])
            return UNKNOWN
        if isinstance(node, ast.Subscript) and \
                isinstance(node.value, ast.Attribute) and \
                node.value.attr == "shape" and \
                isinstance(node.value.value, ast.Name):
            spec = env.get(node.value.value.id, UNKNOWN)
            dim = expr_spec(node.slice, env)
            if spec[0] == "param" and dim[0] == "const" and \
                    type(dim[1]) is int:
                return ("shape_dim", spec[1], dim[1])
            return UNKNOWN
        if isinstance(node, ast.IfExp):
            return merge_spec(expr_spec(node.body, env),
                              expr_spec(node.orelse, env))
        if isinstance(node, ast.BoolOp):
            spec = expr_spec(node.values[0], env)
            for v in node.values[1:]:
                spec = merge_spec(spec, expr_spec(v, env))
            return spec
        if isinstance(node, ast.NamedExpr):
            return expr_spec(node.value, env)
        if isinstance(node, ast.Compare):
            return ("maxof", (("const", 0), ("const", 1)))
        return UNKNOWN

    def is_container_form(node, env):
        if isinstance(node, (ast.List, ast.Tuple, ast.Set,
                             ast.Dict, ast.ListComp, ast.SetComp,
                             ast.DictComp, ast.GeneratorExp)):
            return True
        if isinstance(node, ast.Constant):
            return type(node.value) in (str, bytes)
        if isinstance(node, ast.Call):
            f = node.func
            if isinstance(f, ast.Name):
                return f.id in CONTAINER_CALLS
            return isinstance(f, ast.Attribute) and f.attr in (
                "keys", "values", "items")
        if isinstance(node, ast.Subscript):
            return isinstance(node.slice, ast.Slice)
        if isinstance(node, ast.BinOp) and isinstance(
                node.op, (ast.Add, ast.Mult)):
            return is_container_form(node.left, env) or \
                is_container_form(node.right, env) or \
                (isinstance(node.left, ast.Name) and
                 env.get(node.left.id, UNKNOWN)[0] == "container") \
                or (isinstance(node.right, ast.Name) and
                    env.get(node.right.id, UNKNOWN)[0]
                    == "container")
        if isinstance(node, ast.IfExp):
            return is_container_form(node.body, env) and \
                is_container_form(node.orelse, env)
        if isinstance(node, ast.BoolOp):
            return all(is_container_form(v, env)
                       for v in node.values)
        if isinstance(node, ast.NamedExpr):
            return is_container_form(node.value, env)
        return False

    def value_spec(node, env):
        """Spec stored for a name assigned this expression."""
        if isinstance(node, ast.Name):
            return env.get(node.id, UNKNOWN)
        if is_container_form(node, env):
            return ("container", container_len_spec(node, env))
        return expr_spec(node, env)

    def range_trips(node, env):
        specs = [expr_spec(a, env) for a in node.args]
        for s in specs:
            note_params(s)
        if len(specs) == 1:
            return ("range", ("const", 0), specs[0], ("const", 1))
        if len(specs) == 2:
            return ("range", specs[0], specs[1], ("const", 1))
        if len(specs) == 3:
            return ("range", specs[0], specs[1], specs[2])
        return UNKNOWN

    def trips_of(it, env):
        """Trips spec for a for-iterable."""
        if isinstance(it, ast.Call) and isinstance(it.func,
                                                   ast.Name):
            if it.func.id in ("range", "prange") and it.args \
                    and not it.keywords:
                return range_trips(it, env)
            if it.func.id in ("enumerate", "reversed", "sorted") \
                    and it.args:
                return trips_of(it.args[0], env)
            if it.func.id == "zip" and it.args:
                return ("min", tuple(trips_of(a, env)
                                     for a in it.args))
        length = container_len_spec(it, env)
        if length == UNKNOWN:
            return UNKNOWN
        note_params(length)
        if length[0] == "len":
            return length
        return ("length", length)

    def loop_target_updates(target, iter_node, trips, env):
        """Env updates for a loop target: a range loop variable
        takes values up to its trip count; elements of a
        container are data, hence unknown."""
        updates = {}

        def set_unknown(t):
            if isinstance(t, ast.Name):
                updates[t.id] = UNKNOWN
            elif isinstance(t, (ast.Tuple, ast.List)):
                for e in t.elts:
                    set_unknown(e)

        def is_range_call(n):
            return isinstance(n, ast.Call) and \
                isinstance(n.func, ast.Name) and \
                n.func.id in ("range", "prange")

        if isinstance(target, ast.Name):
            updates[target.id] = ("loopvar", trips) \
                if is_range_call(iter_node) else UNKNOWN
        elif isinstance(target, (ast.Tuple, ast.List)):
            set_unknown(target)
            if isinstance(iter_node, ast.Call) and \
                    isinstance(iter_node.func, ast.Name) and \
                    iter_node.args:
                if iter_node.func.id == "enumerate" and \
                        target.elts and \
                        isinstance(target.elts[0], ast.Name):
                    updates[target.elts[0].id] = (
                        "loopvar", trips_of(iter_node.args[0], env))
                elif iter_node.func.id == "zip":
                    for elt, comp in zip(target.elts,
                                         iter_node.args):
                        if isinstance(elt, ast.Name) and \
                                is_range_call(comp):
                            updates[elt.id] = (
                                "loopvar", trips_of(comp, env))
        return updates

    def combine(*profiles):
        base = sum(p[0] for p in profiles)
        loops = [l for p in profiles for l in p[1]]
        bulk = [b for p in profiles for b in p[2]]
        return (base, loops, bulk)

    def bulk_length(name, arg, env):
        # sum() over an ndarray touches every element (size);
        # min/max/sorted/reversed/list/... iterate axis 0 (len).
        if name == "sum" and isinstance(arg, ast.Name):
            spec = env.get(arg.id, UNKNOWN)
            if spec[0] == "param":
                return ("sumlen", spec[1])
        return container_len_spec(arg, env)

    def expr_profile(node, env):
        """(base, loops, bulk) for an expression; may update env
        for walrus targets and local-container mutation."""
        if node is None:
            return (0, [], [])
        if isinstance(node, (ast.ListComp, ast.SetComp,
                             ast.DictComp, ast.GeneratorExp)):
            gen_env = dict(env)
            gen_info = []
            for gen in node.generators:
                iter_prof = expr_profile(gen.iter, gen_env)
                trips = trips_of(gen.iter, gen_env)
                if_prof = combine(*[expr_profile(c, gen_env)
                                    for c in gen.ifs]) \
                    if gen.ifs else (0, [], [])
                gen_info.append((trips, iter_prof, if_prof))
                gen_env.update(loop_target_updates(
                    gen.target, gen.iter, trips, gen_env))
            if isinstance(node, ast.DictComp):
                inner = combine(expr_profile(node.key, gen_env),
                                expr_profile(node.value, gen_env))
            else:
                inner = expr_profile(node.elt, gen_env)
            inner = (inner[0] + 1, inner[1], inner[2])
            for trips, iter_prof, if_prof in reversed(gen_info):
                inner = combine(inner, if_prof)
                inner = (iter_prof[0],
                         [(trips, inner)] + iter_prof[1],
                         iter_prof[2])
            return inner
        if isinstance(node, ast.Lambda):
            return (0, [], [])
        if isinstance(node, ast.NamedExpr):
            prof = expr_profile(node.value, env)
            env[node.target.id] = value_spec(node.value, env)
            return prof
        if isinstance(node, ast.Call):
            parts = []
            if isinstance(node.func, ast.Attribute):
                parts.append(expr_profile(node.func.value, env))
            parts.extend(expr_profile(a, env) for a in node.args)
            parts.extend(expr_profile(k.value, env)
                         for k in node.keywords)
            prof = combine(*parts) if parts else (0, [], [])
            f = node.func
            name = f.id if isinstance(f, ast.Name) else \
                getattr(f, "attr", "")
            # Transcendentals / math calls cost far more than an
            # arithmetic op; weight them so a math-heavy loop-free
            # function can still justify compiling.
            base = prof[0] + (20 if name in MATH_CALLS else 4)
            bulk = list(prof[2])
            if isinstance(f, ast.Name) and name in BULK_CALLS \
                    and node.args:
                if len(node.args) == 1 or name in ("min", "max"):
                    length = bulk_length(name, node.args[0], env)
                    note_params(length)
                    bulk.append((length, 2))
            if isinstance(f, ast.Attribute) and \
                    f.attr in _MUTATING_METHODS and \
                    isinstance(f.value, ast.Name):
                spec = env.get(f.value.id, UNKNOWN)
                if spec[0] == "container" and f.attr not in (
                        "sort", "reverse"):
                    env[f.value.id] = ("container", UNKNOWN)
            return (base, prof[1], bulk)
        base = 1 if isinstance(node, (ast.BinOp, ast.UnaryOp,
                                      ast.Compare, ast.Subscript,
                                      ast.BoolOp)) else 0
        parts = [expr_profile(child, env)
                 for child in ast.iter_child_nodes(node)
                 if isinstance(child, ast.expr)]
        prof = combine(*parts) if parts else (0, [], [])
        return (base + prof[0], prof[1], prof[2])

    def assign_plan(target, value, env):
        """[(name, spec)] for an assignment, specs computed
        against the pre-assignment environment (swap-safe)."""
        if isinstance(target, ast.Name):
            return [(target.id, value_spec(value, env))]
        if isinstance(target, (ast.Tuple, ast.List)):
            if isinstance(value, (ast.Tuple, ast.List)) and \
                    len(target.elts) == len(value.elts):
                plan = []
                for t, v in zip(target.elts, value.elts):
                    plan.extend(assign_plan(t, v, env))
                return plan
            plan = []
            for t in target.elts:
                if isinstance(t, ast.Name):
                    plan.append((t.id, UNKNOWN))
                elif isinstance(t, (ast.Tuple, ast.List)):
                    plan.extend(assign_plan(t, value, env))
            return plan
        return []

    def target_profile(target, env):
        if isinstance(target, ast.Name):
            return (0, [], [])
        if isinstance(target, (ast.Tuple, ast.List)):
            parts = [target_profile(e, env) for e in target.elts]
            return combine(*parts) if parts else (0, [], [])
        return expr_profile(target, env)

    def profile_stmts(stmts, env):
        base, loops, bulk = 0, [], []
        cur = dict(env)
        for stmt in stmts:
            b, l, k, cur = profile_node(stmt, cur)
            base += b
            loops.extend(l)
            bulk.extend(k)
        return (base, loops, bulk, cur)

    def profile_node(node, env):
        if isinstance(node, ast.For):
            cur = dict(env)
            iter_prof = expr_profile(node.iter, cur)
            trips = trips_of(node.iter, cur)
            body_env = dict(cur)
            body_env.update(loop_target_updates(
                node.target, node.iter, trips, cur))
            bb, bl, bk, body_out = profile_stmts(node.body,
                                                 body_env)
            body = (bb + 1, bl, bk)
            after = merge_env(cur, body_out)
            eb, el, ek, else_out = profile_stmts(node.orelse,
                                                 after)
            return (iter_prof[0] + eb,
                    [(trips, body)] + iter_prof[1] + el,
                    iter_prof[2] + ek, merge_env(after, else_out))
        if isinstance(node, ast.While):
            cur = dict(env)
            test_prof = expr_profile(node.test, cur)
            bb, bl, bk, body_out = profile_stmts(node.body, cur)
            body = combine((bb + 1, bl, bk), test_prof)
            after = merge_env(cur, body_out)
            eb, el, ek, else_out = profile_stmts(node.orelse,
                                                 after)
            return (eb, [(UNKNOWN, body)] + el, ek,
                    merge_env(after, else_out))
        if isinstance(node, ast.If):
            cur = dict(env)
            test_prof = expr_profile(node.test, cur)
            bb, bl, bk, body_out = profile_stmts(node.body, cur)
            eb, el, ek, else_out = profile_stmts(node.orelse, cur)
            prof = combine(test_prof, (bb, bl, bk), (eb, el, ek))
            return prof + (merge_env(body_out, else_out),)
        if isinstance(node, ast.Assign):
            cur = dict(env)
            prof = expr_profile(node.value, cur)
            for target in node.targets:
                prof = combine(prof, target_profile(target, cur))
            plan = []
            for target in node.targets:
                plan.extend(assign_plan(target, node.value, cur))
            for name, spec in plan:
                cur[name] = spec
            return prof + (cur,)
        if isinstance(node, ast.AnnAssign):
            cur = dict(env)
            if node.value is None:
                return (0, [], [], cur)
            prof = combine(expr_profile(node.value, cur),
                           target_profile(node.target, cur))
            for name, spec in assign_plan(node.target, node.value,
                                          cur):
                cur[name] = spec
            return prof + (cur,)
        if isinstance(node, ast.AugAssign):
            cur = dict(env)
            prof = combine(expr_profile(node.value, cur),
                           target_profile(node.target, cur))
            if isinstance(node.target, ast.Name):
                name = node.target.id
                old = cur.get(name, UNKNOWN)
                op = BIN_OPS.get(type(node.op), "?")
                if old[0] == "container":
                    length = ("bin", "+", old[1],
                              container_len_spec(node.value, cur)) \
                        if op == "+" else UNKNOWN
                    cur[name] = ("container", length)
                elif op == "+" and is_container_form(node.value,
                                                     cur):
                    cur[name] = ("container", ("bin", "+",
                                               len_of_spec(old),
                                               container_len_spec(
                                                   node.value,
                                                   cur)))
                else:
                    cur[name] = ("bin", op, old,
                                 expr_spec(node.value, cur))
            return prof + (cur,)
        if isinstance(node, ast.Return):
            return expr_profile(node.value, env) + (dict(env),)
        if isinstance(node, ast.Expr):
            cur = dict(env)
            return expr_profile(node.value, cur) + (cur,)
        if isinstance(node, (ast.FunctionDef,
                             ast.AsyncFunctionDef, ast.ClassDef)):
            cur = dict(env)
            parts = [expr_profile(d, cur)
                     for d in node.decorator_list]
            if isinstance(node, (ast.FunctionDef,
                                 ast.AsyncFunctionDef)):
                parts.extend(expr_profile(d, cur) for d in
                             node.args.defaults)
                parts.extend(expr_profile(d, cur) for d in
                             node.args.kw_defaults if d is not None)
            cur[node.name] = UNKNOWN
            prof = combine(*parts) if parts else (0, [], [])
            return prof + (cur,)
        if isinstance(node, ast.Try) or \
                type(node).__name__ == "TryStar":
            bb, bl, bk, body_out = profile_stmts(node.body, env)
            prof = (bb, bl, bk)
            outs = [body_out]
            for handler in node.handlers:
                hb, hl, hk, h_out = profile_stmts(handler.body,
                                                  env)
                prof = combine(prof, (hb, hl, hk))
                outs.append(h_out)
            if node.orelse:
                ob, ol, ok, o_out = profile_stmts(node.orelse,
                                                  body_out)
                prof = combine(prof, (ob, ol, ok))
                outs.append(o_out)
            after = outs[0]
            for out in outs[1:]:
                after = merge_env(after, out)
            if node.finalbody:
                fb, fl, fk, f_out = profile_stmts(node.finalbody,
                                                  after)
                prof = combine(prof, (fb, fl, fk))
                after = merge_env(after, f_out)
            return prof + (after,)
        if isinstance(node, ast.With):
            cur = dict(env)
            prof = (0, [], [])
            for item in node.items:
                prof = combine(prof, expr_profile(
                    item.context_expr, cur))
                if item.optional_vars is not None:
                    for name, spec in assign_plan(
                            item.optional_vars, item.context_expr,
                            cur):
                        cur[name] = UNKNOWN
            bb, bl, bk, out = profile_stmts(node.body, cur)
            return combine(prof, (bb, bl, bk)) + (out,)
        if isinstance(node, ast.Delete):
            cur = dict(env)
            for target in node.targets:
                if isinstance(target, ast.Name):
                    cur[target.id] = UNKNOWN
                elif isinstance(target, ast.Subscript) and \
                        isinstance(target.value, ast.Name):
                    spec = cur.get(target.value.id, UNKNOWN)
                    if spec[0] == "container":
                        cur[target.value.id] = ("container",
                                                UNKNOWN)
            return (0, [], [], cur)
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            cur = dict(env)
            for alias in node.names:
                cur[(alias.asname or alias.name).split(".")[0]] = \
                    UNKNOWN
            return (0, [], [], cur)
        # Generic statement: thread the environment through child
        # statements in order, profile child expressions.
        cur = dict(env)
        prof = (0, [], [])
        for child in ast.iter_child_nodes(node):
            if isinstance(child, ast.stmt):
                b, l, k, cur = profile_node(child, cur)
                prof = combine(prof, (b, l, k))
            elif isinstance(child, ast.expr):
                prof = combine(prof, expr_profile(child, cur))
        return prof + (cur,)

    env = {name: ("param", i) for name, i in param_index.items()}
    base, loops, bulk, _out = profile_stmts(tree.body, env)
    return (base, loops, bulk, loop_bound)



def _readonly_params(tree, params):
    """Parameter indices proven never mutated by the function body.

    Conservative: subscript store/augassign/delete, name augassign,
    mutating method calls, passing the parameter (or an alias) to
    any non-read-only call, storing it into a container, or a
    nested function/global statement all count as mutation.  Used
    to skip copyback snapshot/decode/apply for read-only container
    parameters -- that decode dominated large-list call overhead.
    """
    if tree is None:
        return ()
    # Transitive ever-aliases from the shared analysis: mutation
    # through ``d`` after ``c = a; d = c`` (any source order, any
    # branch) marks ``a`` mutated.  The old walk-order direct map
    # could call such a parameter read-only and skip copy-back.
    _aliases, ever = _alias_analysis(tree, params)
    alias_of = {name: {i} for i, name in enumerate(params)}
    for name, idxs in ever.items():
        # Union, never replace: a rebound parameter (``a = b``)
        # may alias its own root and ``b``'s root.
        alias_of.setdefault(name, set()).update(idxs)
    mutated = set()

    def base_indices(node):
        while isinstance(node, ast.Subscript):
            node = node.value
        if isinstance(node, ast.Name):
            return alias_of.get(node.id, set())
        return set()

    for node in ast.walk(tree):
        if isinstance(node, (ast.Global, ast.Nonlocal,
                             ast.FunctionDef, ast.AsyncFunctionDef,
                             ast.Lambda)) and node is not tree:
            return ()
        if isinstance(node, ast.Subscript) and \
                isinstance(node.ctx, (ast.Store, ast.Del)):
            mutated.update(base_indices(node))
        elif isinstance(node, ast.AugAssign):
            mutated.update(base_indices(node.target))
        elif isinstance(node, ast.Call):
            f = node.func
            if isinstance(f, ast.Attribute) and \
                    f.attr in _MUTATING_METHODS:
                mutated.update(base_indices(f.value))
            pure = isinstance(f, ast.Name) and f.id in _READONLY_CALLS
            if not pure:
                for a in list(node.args) + [k.value for k in
                                            node.keywords]:
                    if isinstance(a, ast.Name):
                        mutated.update(alias_of.get(a.id, ()))
        elif isinstance(node, (ast.List, ast.Tuple, ast.Dict, ast.Set)):
            elts = node.elts if hasattr(node, "elts") else \
                list(node.keys) + list(node.values)
            for elt in elts:
                if isinstance(elt, ast.Name):
                    mutated.update(alias_of.get(elt.id, ()))
    return tuple(i for i in range(len(params)) if i not in mutated)


class _Spec:
    """A compiled specialisation ready to call."""

    def __init__(self, lib_path, argtypes, ret, guards, rust_src,
                 is_generator=False, yield_type=None,
                 readonly_containers=()):
        self.lib = ctypes.CDLL(lib_path)  # CDLL => GIL released while Rust runs
        self.argtypes = argtypes
        self.ret = ret
        self.guards = guards
        self.rust_src = rust_src
        self.is_generator = is_generator
        self.yield_type = yield_type
        # Container params proven read-only by the optimizer: their
        # copyback buffer is empty and must not be applied.
        self.readonly_containers = tuple(readonly_containers)
        self._yield_bufs = ({INT: ["i64"], NONE: ["i64"], BOOL: ["i64"],
                             FLOAT: ["f64"], STR: ["u32", "i64"]}
                            .get(yield_type, []) if is_generator else [])
        # Container params are copied back after the call (mutation support).
        self.container_params = [i for i, t in enumerate(argtypes)
                                 if t in ELEM or _is_dict(t)]
        fn = self.lib.cp_entry
        at = []
        for t in argtypes:
            if t in SCALARS:
                at.append(_CTYPE[t])
            elif _is_tuple(t):
                for e in _tuple_elems(t):
                    if e in SCALARS:
                        at.append(_CTYPE[e])
                    else:
                        at += [ctypes.c_void_p, ctypes.c_size_t]
            elif _is_dict(t):
                kt, _ = _dict_kv(t)
                at += [ctypes.c_void_p, ctypes.c_size_t] * (3 if kt == STR else 2)
            elif t == LSTR:
                at += [ctypes.c_void_p, ctypes.c_size_t] * 2
            else:
                at += [ctypes.c_void_p, ctypes.c_size_t]
        if _is_tuple(ret):
            self._ret_bufs = []
            for e in _tuple_elems(ret):
                self._ret_bufs += _out_buffers(e) or []
        else:
            self._ret_bufs = _out_buffers(ret) or []
        self._cb_bufs = []
        for i in self.container_params:
            self._cb_bufs.append(_out_buffers(argtypes[i]))
        # Entry signature order: [yielded bufs], return outs (tuple elems
        # interleaved scalar/buffer), copyback bufs, err.
        buf_triple = [ctypes.POINTER(ctypes.c_void_p),
                      ctypes.POINTER(ctypes.c_size_t),
                      ctypes.POINTER(ctypes.c_size_t)]
        if is_generator:
            at += buf_triple * len(self._yield_bufs)
        if _is_tuple(ret):
            for e in _tuple_elems(ret):
                if e in SCALARS:
                    at.append(ctypes.POINTER(_CTYPE[e]))
                else:
                    at += buf_triple * len(_out_buffers(e) or [])
        else:
            at += buf_triple * len(self._ret_bufs)
        at += buf_triple * sum(len(b) for b in self._cb_bufs)
        at.append(ctypes.POINTER(ctypes.c_int32))
        fn.argtypes = at
        fn.restype = ctypes.c_int64 if (_is_tuple(ret) or self._ret_bufs or ret == NONE) else _CTYPE[ret]
        self.fn = fn
        self._frees = {}
        for kind in ("i64", "f64", "u32", "u8"):
            # Optimized builds may omit cp_free_<kind> for buffer kinds
            # the entry point never hands out.
            free = getattr(self.lib, f"cp_free_{kind}", None)
            if free is not None:
                free.argtypes = [ctypes.c_void_p, ctypes.c_size_t,
                                 ctypes.c_size_t]
                free.restype = None
            self._frees[kind] = free

    def _free_buf(self, buf, kind):
        ptr, n, cap = buf[0].value, buf[1].value, buf[2].value
        if cap and self._frees.get(kind) is not None:
            self._frees[kind](ptr, n, cap)

    def _read_buf(self, buf, kind):
        ptr, n, cap = buf[0].value, buf[1].value, buf[2].value
        try:
            if n == 0:
                return []
            # Bulk-copy through array.array (C memcpy) instead of
            # iterating a ctypes array element by element in
            # Python -- copyback decode dominated dot-product
            # overhead at large n.
            code, size = {"u32": ("I", 4), "i64": ("q", 8),
                          "f64": ("d", 8), "u8": ("B", 1)}[kind]
            arr = array.array(code)
            arr.frombytes(ctypes.string_at(ptr, n * size))
            return list(arr)
        finally:
            if cap and self._frees.get(kind) is not None:
                self._frees[kind](ptr, n, cap)

    def call(self, args):
        """Returns (value, copybacks, err_code) or _FALLBACK (guard mismatch,
        nothing ran). copybacks: {param_index: decoded container}."""
        for name, val, pyfn in self.guards:
            found, cur = _free_lookup(pyfn, name)
            if not found or cur != val or type(cur) is not type(val):
                return _FALLBACK
        flat = []
        keep = []
        for a, t in zip(args, self.argtypes):
            f, k = _arg_flat(a, t)
            flat += f
            keep += k
        outs = []
        if _is_tuple(self.ret):
            outs = [_CTYPE[e]() for e in _tuple_elems(self.ret) if e in SCALARS]
        buf_groups = []
        if self.is_generator:
            buf_groups.append(list(self._yield_bufs))  # yielded
        buf_groups.append(list(self._ret_bufs))
        buf_groups += [list(b) for b in self._cb_bufs]
        for gi2, group in enumerate(buf_groups):
            g = []
            for kind in group:
                buf = (ctypes.c_void_p(0), ctypes.c_size_t(0), ctypes.c_size_t(0))
                g.append((buf, kind))
            buf_groups[gi2] = g
        # Flatten in entry-signature order.
        gi_flat = 0
        if self.is_generator:
            for buf, _kind in buf_groups[gi_flat]:
                flat += [ctypes.byref(b) for b in buf]
            gi_flat += 1
        if _is_tuple(self.ret):
            ret_bufs = buf_groups[gi_flat]
            bi = 0
            oi = 0
            for e in _tuple_elems(self.ret):
                if e in SCALARS:
                    flat.append(ctypes.byref(outs[oi]))
                    oi += 1
                else:
                    for _ in range(len(_out_buffers(e) or [])):
                        buf, _kind = ret_bufs[bi]
                        flat += [ctypes.byref(b) for b in buf]
                        bi += 1
            gi_flat += 1
        else:
            for buf, _kind in buf_groups[gi_flat]:
                flat += [ctypes.byref(b) for b in buf]
            gi_flat += 1
        for group in buf_groups[gi_flat:]:
            for buf, _kind in group:
                flat += [ctypes.byref(b) for b in buf]
        err = ctypes.c_int32(0)
        r = self.fn(*flat, ctypes.byref(err))
        # Decode every buffer exactly once (frees Rust memory).
        decoded = []
        cb_start = len(buf_groups) - len(self._cb_bufs)
        for gi2, group in enumerate(buf_groups):
            if gi2 >= cb_start and \
                    self.container_params[gi2 - cb_start] in \
                    self.readonly_containers:
                # Proven read-only parameter: copyback is never
                # applied, so free the buffer without decoding it
                # (decoding two 200k lists dominated dot overhead).
                for buf, kind in group:
                    self._free_buf(buf, kind)
                decoded.append([[] for _ in group])
            else:
                decoded.append([self._read_buf(buf, kind)
                                for buf, kind in group])
        gi = 0
        yielded = None
        if self.is_generator:
            yb = decoded[gi]
            if self.yield_type == STR:
                yielded = _decode_buffers(LSTR, yb)
            elif self.yield_type == BOOL:
                yielded = [bool(x) for x in yb[0]]
            elif self.yield_type == NONE:
                yielded = [None] * len(yb[0])
            else:
                yielded = yb[0]
            gi += 1
        if _is_tuple(self.ret):
            bufs = decoded[gi]
            value_items = []
            bi = 0
            oi = 0
            for e in _tuple_elems(self.ret):
                if e in SCALARS:
                    value_items.append(outs[oi].value)
                    oi += 1
                else:
                    nb = len(_out_buffers(e) or [])
                    value_items.append(_decode_buffers(e, bufs[bi:bi + nb]))
                    bi += nb
            value = tuple(value_items)
        elif self._ret_bufs:
            value = _decode_buffers(self.ret, decoded[gi])
        elif self.ret == NONE:
            value = None
        else:
            value = r
        gi += 1
        copybacks = {}
        for idx, i in enumerate(self.container_params):
            copybacks[i] = _decode_buffers(self.argtypes[i], decoded[gi + idx])
        if self.is_generator:
            return (yielded, value, copybacks, err.value)
        return (value, copybacks, err.value)


_FALLBACK = object()
_LOCK = threading.RLock()


def _rust_slice(name, elem):
    return (f"unsafe {{ std::slice::from_raw_parts(if n{name} == 0 "
            f"{{ std::ptr::NonNull::<{elem}>::dangling().as_ptr() }} else {{ p{name} }}, n{name}) }}")


def _write_bufs(var, t, prefix):
    """Rust statements leaking buffers for value `var` of type t into
    out-params named {prefix}0_ptr/len/cap, {prefix}1_*, ..."""
    lines = []
    if t == STR or t in (LINT, LFLT, BYTES):
        lines.append(f"{{ let mut b = {var}; unsafe {{ *{prefix}0_ptr = b.as_mut_ptr(); "
                     f"*{prefix}0_len = b.len(); *{prefix}0_cap = b.capacity(); }} std::mem::forget(b); }}")
    elif t == LSTR:
        lines.append(
            f"{{ let mut data: Vec<u32> = Vec::new(); let mut off: Vec<i64> = vec![0]; "
            f"for it in {var}.iter() {{ data.extend_from_slice(it); off.push(data.len() as i64); }} "
            f"unsafe {{ *{prefix}0_ptr = data.as_mut_ptr(); *{prefix}0_len = data.len(); "
            f"*{prefix}0_cap = data.capacity(); *{prefix}1_ptr = off.as_mut_ptr(); "
            f"*{prefix}1_len = off.len(); *{prefix}1_cap = off.capacity(); }} "
            f"std::mem::forget(data); std::mem::forget(off); }}")
    elif _is_dict(t):
        k, v = _dict_kv(t)
        if k == INT:
            lines.append(
                f"{{ let mut b0 = {var}.k.clone(); let mut b1 = {var}.v.clone(); "
                f"unsafe {{ *{prefix}0_ptr = b0.as_mut_ptr(); *{prefix}0_len = b0.len(); "
                f"*{prefix}0_cap = b0.capacity(); *{prefix}1_ptr = b1.as_mut_ptr(); "
                f"*{prefix}1_len = b1.len(); *{prefix}1_cap = b1.capacity(); }} "
                f"std::mem::forget(b0); std::mem::forget(b1); }}")
        else:
            lines.append(
                f"{{ let mut b0 = {var}.kd.clone(); let mut b1 = {var}.ko.clone(); "
                f"let mut b2 = {var}.v.clone(); "
                f"unsafe {{ *{prefix}0_ptr = b0.as_mut_ptr(); *{prefix}0_len = b0.len(); "
                f"*{prefix}0_cap = b0.capacity(); *{prefix}1_ptr = b1.as_mut_ptr(); "
                f"*{prefix}1_len = b1.len(); *{prefix}1_cap = b1.capacity(); "
                f"*{prefix}2_ptr = b2.as_mut_ptr(); *{prefix}2_len = b2.len(); "
                f"*{prefix}2_cap = b2.capacity(); }} "
                f"std::mem::forget(b0); std::mem::forget(b1); std::mem::forget(b2); }}")
    return lines


def _buf_sig(prefix, t):
    kinds = _out_buffers(t) or []
    out = []
    for j, kind in enumerate(kinds):
        out.append(f"{prefix}{j}_ptr: *mut *mut {kind}, {prefix}{j}_len: *mut usize, "
                   f"{prefix}{j}_cap: *mut usize")
    return out


def _build_rust(jf: "JitFunction", argtypes: Tuple[str, ...]):
    crate = _Crate()
    root = crate.unit_for(jf, argtypes)
    parts = [PRELUDE]
    if getattr(crate, "extra_prelude", ""):
        parts.append(crate.extra_prelude)
    for u in crate.units.values():
        parts.append(u.code)
    sig, call, setup = [], [], []
    containers = []  # (index, type, rust var)
    for i, t in enumerate(argtypes):
        if t in SCALARS:
            sig.append(f"a{i}: {RS[t]}")
            call.append(f"a{i}")
        elif _is_tuple(t):
            elems = _tuple_elems(t)
            elem_parts = []
            for j, e in enumerate(elems):
                if e in SCALARS:
                    sig.append(f"a{i}_{j}: {RS[e]}")
                    elem_parts.append(f"a{i}_{j}")
                elif e == STR:
                    sig.append(f"p{i}_{j}: *const u32, n{i}_{j}: usize")
                    elem_parts.append(_rust_slice(f"{i}_{j}", "u32") + ".to_vec()")
                elif e == BYTES:
                    sig.append(f"p{i}_{j}: *const u8, n{i}_{j}: usize")
                    elem_parts.append(_rust_slice(f"{i}_{j}", "u8") + ".to_vec()")
                else:
                    raise Unsupported(f"tuple argument element {e}")
            body = ", ".join(elem_parts)
            call.append(f"({body}{',' if len(elems) == 1 else ''})")
        elif t == STR:
            sig.append(f"p{i}: *const u32, n{i}: usize")
            call.append(_rust_slice(str(i), "u32") + ".to_vec()")
        elif t == BYTES:
            sig.append(f"p{i}: *const u8, n{i}: usize")
            call.append(_rust_slice(str(i), "u8") + ".to_vec()")
        elif t == LSTR:
            sig.append(f"p{i}kd: *const u32, n{i}kd: usize, p{i}ko: *const i64, n{i}ko: usize")
            setup.append(
                f"let mut c{i}: Vec<Vec<u32>> = {{ let kd = {_rust_slice(f'{i}kd', 'u32')}; "
                f"let ko = {_rust_slice(f'{i}ko', 'i64')}; "
                f"(0..ko.len().saturating_sub(1)).map(|j| kd[ko[j] as usize..ko[j+1] as usize].to_vec()).collect() }};")
            call.append(f"&mut c{i}")
            containers.append((i, t, f"c{i}"))
        elif _is_dict(t):
            kt, vt = _dict_kv(t)
            if kt == INT:
                sig.append(f"p{i}k: *const i64, n{i}k: usize, p{i}v: *const {RS[vt]}, n{i}v: usize")
                setup.append(
                    f"let mut c{i} = {_rs(t)} {{ k: {_rust_slice(f'{i}k', 'i64')}.to_vec(), "
                    f"v: {_rust_slice(f'{i}v', RS[vt])}.to_vec(), idx: Vec::new() }}; "
                    f"c{i}.idx = dict_index_i(&c{i}.k);")
            else:
                sig.append(f"p{i}kd: *const u32, n{i}kd: usize, p{i}ko: *const i64, n{i}ko: usize, "
                           f"p{i}v: *const {RS[vt]}, n{i}v: usize")
                setup.append(
                    f"let mut c{i} = {_rs(t)} {{ kd: {_rust_slice(f'{i}kd', 'u32')}.to_vec(), "
                    f"ko: {_rust_slice(f'{i}ko', 'i64')}.to_vec(), "
                    f"v: {_rust_slice(f'{i}v', RS[vt])}.to_vec(), idx: Vec::new() }}; "
                    f"c{i}.idx = dict_index_str(&c{i}.kd, &c{i}.ko, c{i}.v.len());")
            call.append(f"&mut c{i}")
            containers.append((i, t, f"c{i}"))
        else:  # list[int] / list[float]
            e = RS[ELEM[t]]
            sig.append(f"p{i}: *const {e}, n{i}: usize")
            setup.append(f"let mut c{i}: {_rs(t)} = {_rust_slice(str(i), e)}.to_vec();")
            call.append(f"&mut c{i}")
            containers.append((i, t, f"c{i}"))
    is_gen = getattr(jf, "_is_generator", False)
    if is_gen:
        yt = root.yield_type or NONE
        y_list = {INT: LINT, NONE: LINT, BOOL: LINT, FLOAT: LFLT, STR: LSTR}[yt]
        sig += _buf_sig("y", y_list)
        y_rs = {INT: "i64", FLOAT: "f64", BOOL: "bool", STR: "Vec<u32>",
                NONE: "i64"}[yt]
        setup.append(f"let mut __yielded: Vec<{y_rs}> = Vec::new();")
        call.append("&mut __yielded")
    if _is_tuple(root.ret):
        elems = _tuple_elems(root.ret)
        for j, e in enumerate(elems):
            if e in SCALARS:
                sig.append(f"o{j}: *mut {RS[e]}")
            else:
                sig += _buf_sig(f"o{j}_", e)
    else:
        sig += _buf_sig("o", root.ret)
    for i, t, var in containers:
        sig += _buf_sig(f"m{i}_", t)
    sig.append("err: *mut i32")
    cb_writes = []
    for i, t, var in containers:
        cb_writes += _write_bufs(f"{var}.clone()", t, f"m{i}_")
    if is_gen:
        yt = root.yield_type or NONE
        if yt == BOOL:
            gen_writes = _write_bufs(
                "__yielded.iter().map(|&b| b as i64).collect::<Vec<_>>()", LINT, "y")
        else:
            y_list = {INT: LINT, NONE: LINT, FLOAT: LFLT, STR: LSTR}[yt]
            gen_writes = _write_bufs("__yielded", y_list, "y")
    else:
        gen_writes = []
    if _is_tuple(root.ret):
        elems = _tuple_elems(root.ret)
        write_list = []
        for j, e in enumerate(elems):
            if e in SCALARS:
                write_list.append(f"unsafe {{ *o{j} = v.{j}; }}")
            else:
                write_list += _write_bufs(f"v.{j}", e, f"o{j}_")
        writes = " ".join(write_list)
        ok_body = " ".join(gen_writes + [writes] + cb_writes) + " 0"
        err_body = " ".join(gen_writes + cb_writes) + " unsafe { *err = e; } 0"
        ret_rs = "i64"
    elif _out_buffers(root.ret):
        ok_body = " ".join(gen_writes + _write_bufs("v", root.ret, "o") + cb_writes) + " 0"
        err_body = " ".join(gen_writes + cb_writes) + " unsafe { *err = e; } 0"
        ret_rs = "i64"
    elif root.ret == NONE:
        ok_body = " ".join(gen_writes + cb_writes) + " 0"
        err_body = " ".join(gen_writes + cb_writes) + " unsafe { *err = e; } 0"
        ret_rs = "i64"
    else:
        ok_body = " ".join(gen_writes + cb_writes) + " v"
        err_body = " ".join(gen_writes + cb_writes) + " unsafe { *err = e; } Default::default()"
        ret_rs = RS[root.ret]
    setup_s = ("\n    " + "\n    ".join(setup)) if setup else ""
    nl = chr(10)
    parts.append(
        '#[no_mangle]' + nl +
        'pub extern "C" fn cp_entry(' + ', '.join(sig) + ') -> ' + ret_rs + ' {' + setup_s + nl +
        '    match ' + root.name + '(' + ', '.join(call + ['0']) + ') {' + nl +
        '        Ok(v) => { ' + ok_body + ' },' + nl +
        '        Err(e) => { ' + err_body + ' }' + nl +
        '    }' + nl + '}' + nl)
    return chr(10).join(parts), root, crate


# ─────────────────────────────────────────────────────────────────────────────
# Public decorator
# ─────────────────────────────────────────────────────────────────────────────
def _verbose() -> bool:
    return os.environ.get("COPPERHEAD_VERBOSE", "") not in ("", "0")


_REGISTRY: Dict[int, "JitFunction"] = {}


def _as_jit(val) -> Optional["JitFunction"]:
    """Map a callee object to its JitFunction: a decorated function, the plain function behind one
    (e.g. a recursive name when written ``jit(f)``), or any other plain Python function (compiled
    automatically as part of the same crate)."""
    if isinstance(val, JitFunction):
        return val
    if isinstance(val, types.FunctionType):
        jf = _REGISTRY.get(id(val))
        if jf is None:
            jf = JitFunction(val, warn=False)
        return jf
    return None


class JitFunction:
    """Callable wrapper: native Rust when possible, original Python otherwise."""

    def __init__(self, func: Callable, strict: bool = False, no_gil: bool = False,
                 warn: bool = True, eager: bool = False, optimize=None,
                 allow_float_reassoc: bool = False,
                 allow_approx_math: bool = False, sample_args=None,
                 engine: str = "rust", parallel: bool = False,
                 backend=None, autotune: bool = False, verify: bool = True,
                 simd: bool = False, numba_options=None):
        functools.update_wrapper(self, func)
        self._py = func
        _REGISTRY[id(func)] = self
        self._strict = strict
        self._warn = warn
        # Forward optimizer (opt-in): None/False/0 = plain generated
        # Rust (default, unchanged); True/"forward" = level 4 (all
        # strict transforms incl. algorithm substitution); int 1-5 =
        # that level.  Level 5 float reassociation / approximate math
        # additionally require the explicit permission flags.
        self._optimize_level = _parse_optimize(optimize)
        self._allow_float_reassoc = allow_float_reassoc
        self._allow_approx_math = allow_approx_math
        self._optimizer_report = None
        self._optimizer_reports: Dict[Tuple[str, ...], Any] = {}
        self._no_gil = no_gil
        # Engine: "rust" (default, unchanged), "numba" (optional
        # Numba njit backend), or "auto" (measure Rust vs Numba on
        # the first call's arguments and keep the faster verified
        # engine per specialisation).  See copperhead.numba_backend.
        # Advanced aliases: backend= ("rust"|"forward"|"numba"|
        # "hybrid"|"auto"), autotune=True == engine="auto",
        # simd=True requests parallel/vectorised execution where the
        # engine supports it, numba_options dict overrides njit flags.
        if backend is not None:
            if backend == "forward":
                engine = "rust"
                if not self._optimize_level:
                    self._optimize_level = 4
            elif backend == "hybrid":
                engine = "auto"
                if not self._optimize_level:
                    self._optimize_level = 4
            else:
                engine = backend
        if autotune:
            engine = "auto"
        if engine not in ("rust", "numba", "auto"):
            raise ValueError(
                f"engine must be 'rust', 'numba' or 'auto', got {engine!r}")
        self._engine = engine
        self._verify = verify
        self._simd = simd
        self._numba_options = dict(numba_options or {})
        self._parallel = parallel or simd or bool(
            self._numba_options.get("parallel"))
        self._numba_engine = None
        self._numba_unavailable = False
        self._engine_choice = {}   # (types, size bucket) -> engine
        self._engine_notes = {}    # (types, size bucket) -> note
        self._auto_fast = {}       # cheap descriptor -> choice
        # Adaptive compilation admission (engine="auto"): a small,
        # unfamiliar specialisation runs in Python first -- compiling
        # two native engines + a tournament for a one-off tiny call
        # costs seconds to save microseconds.  Calls are counted and
        # timed per validated descriptor; admission (tournament +
        # compile) happens when the work is large, repeated, or has
        # already cost enough Python time to justify it.
        self._admission = {}       # descriptor -> [count, seconds]
        # Backend demotion: a native engine that keeps declining
        # (guard rejects, tournament disqualification, post-choice
        # decline) is removed from future tournaments after 3
        # declines instead of paying its guard/compile cost on
        # every new specialisation.
        self._backend_declines = {}
        self._demoted_backends = set()
        self._admitted = set()     # descriptors past admission
        self._descriptor_cache = {}  # validated descriptor -> types
        self.numba_calls = 0
        self._tournament_table = {}
        self._specs: Dict[Tuple[str, ...], Any] = {}
        self._reasons: Dict[Tuple[str, ...], str] = {}
        self._warned = False
        self._tree = None
        self._return_provenance = frozenset()
        self._readonly_params = ()
        self._work = (0, [], [], set())
        self._source_unavailable = False
        self._bytecode_constants = []
        self._bytecode_param_constants = {}
        self._line_offset = 0
        self._is_generator = False
        self._params: List[str] = []
        self._disabled = os.environ.get("COPPERHEAD_DISABLE", "") not in ("", "0")
        self._copperhead_compile = True
        self._copperhead_no_gil = no_gil
        self.native_calls = 0
        self.python_calls = 0
        try:
            src = textwrap.dedent(inspect.getsource(func))
            mod = ast.parse(src)
            fd = next(n for n in ast.walk(mod) if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)))
            if isinstance(fd, ast.AsyncFunctionDef):
                raise Unsupported("async functions")
            self._is_generator = any(
                isinstance(n, (ast.Yield, ast.YieldFrom)) for n in ast.walk(fd))
            if self._is_generator:
                for n in ast.walk(fd):
                    if isinstance(n, ast.Yield) and not isinstance(
                            getattr(n, "_parent", None), ast.Expr):
                        pass  # checked structurally below
                # yield used as a value (x = yield) needs send() semantics
                for parent in ast.walk(fd):
                    for child in ast.iter_child_nodes(parent):
                        if isinstance(child, ast.Yield) and not isinstance(parent, ast.Expr):
                            raise Unsupported(
                                "yield used as a value (send() semantics) is not supported")
                        if isinstance(child, ast.YieldFrom) and not isinstance(parent, ast.Expr):
                            raise Unsupported(
                                "yield from used as a value is not supported")
                # Infinite generators cannot materialise.
                for n in ast.walk(fd):
                    if isinstance(n, ast.While) and isinstance(n.test, ast.Constant) \
                            and n.test.value is True and any(
                                isinstance(x, (ast.Yield, ast.YieldFrom))
                                for x in ast.walk(n)):
                        raise Unsupported(
                            "infinite generator (while True with yield) cannot materialise")
            self._tree = fd
            self._line_offset = func.__code__.co_firstlineno - 1
            self._params = [a.arg for a in fd.args.posonlyargs + fd.args.args]
            self._readonly_params = _readonly_params(fd, self._params)
            try:
                self._work = _work_profile(fd, self._params)
            except Exception:
                # Admission profiling must never break decoration;
                # unknown complexity admits like large work.
                self._work = (10 ** 6, [], [], set())
            # Identity: every return returns the same parameter and the
            # body ends in a return -> native result maps back to the
            # caller's original object (copy-back already applied).
            _rets = [n.value for n in ast.walk(fd)
                     if isinstance(n, ast.Return)]
            _rebound = {n.id for n in ast.walk(fd)
                        if isinstance(n, ast.Name)
                        and isinstance(n.ctx, ast.Store)}
            self._returns_param = None
            if _rets and fd.body and isinstance(fd.body[-1], ast.Return) \
                    and all(isinstance(v, ast.Name) and v.id in self._params
                            and v.id not in _rebound
                            for v in _rets) \
                    and len({v.id for v in _rets}) == 1:
                self._returns_param = self._params.index(_rets[0].id)
            try:
                self._return_provenance = _return_provenance(
                    fd, self._params)
            except Exception:
                self._return_provenance = frozenset({("unknown",)})
        except Unsupported as e:
            self._reasons[()] = str(e)
            self._tree = None
        except (OSError, TypeError, StopIteration, SyntaxError) as e:
            self._reasons[()] = f"source code not available ({type(e).__name__})"
            self._tree = None
            self._source_unavailable = True
            # Bytecode can reveal parameter names and comparison
            # constants, which explain() reports -- but the translator
            # needs source AST, so this never makes the function
            # compilable and it runs as plain Python.
            code = getattr(func, "__code__", None)
            if code is not None:
                count = code.co_argcount + getattr(
                    code, "co_posonlyargcount", 0)
                self._params = list(code.co_varnames[:count])
                try:
                    from .optimizer import (bytecode_constants,
                                            extract_bytecode_constants)
                    self._bytecode_constants = bytecode_constants(code)
                    self._bytecode_param_constants = \
                        extract_bytecode_constants(code, self._params)
                except Exception:
                    pass
        self._sample_args = None
        if sample_args is not None:
            # Providing sample arguments implies eager compilation:
            # the specialisation is built now and, for the forward
            # optimizer, accepted only after the same branch-aware
            # differential verification the first-call path runs
            # (sample + optimizer.probe_inputs variants vs the plain
            # build), with per-transform rollback on failure.
            self._sample_args = self._validate_sample_args(sample_args)
            if self._tree is not None:
                at = self._types_of(self._sample_args)
                self._get_spec(at, sample=self._sample_args)
        elif eager and self._tree is not None:
            # Annotations/defaults synthesize sample arguments, so
            # eager compilation runs the same branch-aware
            # differential verification as sample_args=/first call.
            # If a parameter can be neither annotated nor defaulted
            # into a sample, that is loud, never a silently
            # unverified optimized compile.
            sample = self._synthesize_sample_args()
            self._sample_args = sample
            at = self._types_of(sample)
            self._get_spec(at, sample=sample)

    def _validate_sample_args(self, sample_args) -> Tuple:
        """Validate eager-compile sample arguments, loudly.

        Must be a tuple with exactly one value per parameter, each of
        a type Copperhead can specialise on.  Raises TypeError on a
        wrong shape/arity and Unsupported on an unclassifiable type,
        so a bad sample can never silently compile the wrong thing.
        """
        if type(sample_args) is not tuple:
            raise TypeError(
                "sample_args must be a tuple of example arguments, "
                "e.g. sample_args=(1, 2.0)")
        if self._tree is None:
            # No source (REPL/-c): parameter names come from bytecode
            # when available, so arity can still be validated; the
            # function runs as plain Python regardless (see explain()).
            if self._params and len(sample_args) != len(self._params):
                raise TypeError(
                    f"sample_args for '{self.__name__}' must have "
                    f"{len(self._params)} value(s) for parameters "
                    f"({', '.join(self._params)}), got {len(sample_args)}")
            return tuple(sample_args)
        if len(sample_args) != len(self._params):
            raise TypeError(
                f"sample_args for '{self.__name__}' must have "
                f"{len(self._params)} value(s) for parameters "
                f"({', '.join(self._params)}), got {len(sample_args)}")
        if self._types_of(sample_args) is None:
            raise Unsupported(
                "sample_args contain a type Copperhead cannot "
                "specialise on (supported: int/float/bool/str/"
                "non-empty list[int|float]/non-empty "
                "dict[int|str, int|float]/tuple-of-scalars)")
        # Deep-copy so later mutation of the caller's containers
        # cannot change the stored sample.
        import copy as _copy
        return tuple(_copy.deepcopy(list(sample_args)))

    def _synthesize_sample_args(self) -> Tuple:
        """Sample arguments synthesized from annotations/defaults.

        Per parameter, in order: a classifiable default value whose
        type matches the annotation (or any classifiable default when
        unannotated), else a representative value for the annotated
        type.  Raises Unsupported naming every parameter that can be
        neither defaulted nor annotated into a sample, so eager
        compilation is never silently unverified."""
        import copy as _copy
        defaults = {}
        try:
            sig = inspect.signature(self._py)
            defaults = {name: p.default for name, p in sig.parameters.items()
                        if p.default is not inspect.Parameter.empty}
        except (TypeError, ValueError):
            defaults = {}
        annotations = getattr(self._py, "__annotations__", {}) or {}
        sample, missing = [], []
        for name in self._params:
            ann_type = _ann_to_type(annotations.get(name))
            value = None
            if name in defaults:
                # Classify before copying: deepcopy of an
                # unclassifiable default would execute its
                # __deepcopy__ during validation.
                default_type = _classify(defaults[name])
                if default_type is not None and (
                        ann_type is None or default_type == ann_type):
                    value = _copy.deepcopy(defaults[name])
            if value is None and ann_type is not None:
                value = _sample_for_type(ann_type)
            if value is None:
                missing.append(name)
            sample.append(value)
        if missing:
            example = "(" + ", ".join(
                repr(v) if v is not None else "1" for v in sample) + (
                    "," if len(sample) == 1 else "") + ")"
            raise Unsupported(
                "cannot synthesize sample arguments for parameter(s) "
                + ", ".join(missing)
                + f" of '{self.__name__}': eager compilation is never "
                "silently unverified, so either annotate them "
                "(e.g. "
                + ", ".join(f"{name}: int" for name in missing)
                + "; xs: list[int], d: dict[str, int] also work) "
                "or pass example values in parameter order "
                f"({', '.join(self._params)}), e.g. "
                f"compile(sample_args={example}) or "
                f"@cp.jit(sample_args={example})")
        return tuple(sample)

    def compile(self, sample_args=None):
        """Eagerly compile this function now; returns ``self``.

        ``sample_args`` is a tuple of example arguments.  With the
        forward optimizer the candidate is accepted only after
        branch-aware differential verification against the plain
        build (the sample plus probe variants: magic constants,
        bool flips, shrunk ints, truncated containers), exactly as
        on first call; a failing transform is rolled back and named
        by :meth:`explain`.  Without ``sample_args``, falls back to
        the decorator's ``sample_args=`` if given, else synthesizes
        sample arguments from parameter annotations/defaults and
        verifies against those.  A parameter that can be neither
        annotated nor defaulted into a sample raises Unsupported
        naming it -- eager compilation is never silently unverified.
        (A function with no source at all runs as plain Python;
        there is nothing to compile or verify.)
        """
        if sample_args is None:
            sample_args = self._sample_args
        if sample_args is not None:
            sample_args = self._validate_sample_args(sample_args)
            self._sample_args = sample_args
            if self._tree is not None:
                at = self._types_of(sample_args)
                self._get_spec(at, sample=sample_args)
            return self
        if self._tree is not None:
            sample = self._synthesize_sample_args()
            self._sample_args = sample
            at = self._types_of(sample)
            self._get_spec(at, sample=sample)
        return self

    def _probe_env(self):
        """Globals/closure snapshot for magic-boundary extraction:
        runtime constants (LIMIT = BASE + 1, threshold()) are folded
        from these at compile time."""
        closure = {}
        code = getattr(self._py, "__code__", None)
        cells = getattr(self._py, "__closure__", None) or ()
        if code is not None:
            for name, cell in zip(code.co_freevars, cells):
                try:
                    closure[name] = cell.cell_contents
                except ValueError:
                    pass
        return dict(getattr(self._py, "__globals__", {}) or {}), closure

    def _no_source_explain(self) -> str:
        reason = self._reasons.get((), "source code not available")
        msg = (f"runs in Python: {reason}; Copperhead translates from "
               "source AST, so a function defined in a REPL, via -c, "
               "or exec() with no retrievable source cannot be "
               "compiled or optimizer-verified and is never silently "
               "compiled from bytecode")
        if self._bytecode_param_constants:
            parts = []
            for idx, values in sorted(
                    self._bytecode_param_constants.items()):
                name = self._params[idx] if idx < len(self._params) \
                    else f"arg{idx}"
                parts.append(f"{name} compared against {values!r}")
            msg += ("; bytecode comparison constants found ("
                    + "; ".join(parts) + ")")
        elif self._bytecode_constants:
            msg += (f"; bytecode constants found: "
                    f"{self._bytecode_constants!r}")
        msg += ("; define the function in a .py file to compile it")
        return msg

    # -- introspection --
    def __repr__(self):
        return f"<cp.jit {self.__name__}: {len(self._specs)} specialisation(s)>"

    def __get__(self, obj, objtype=None):
        return self if obj is None else functools.partial(self.__call__, obj)

    @property
    def py_func(self):
        """The original, uncompiled Python function."""
        return self._py

    def rust_source(self, *args) -> str:
        """The Rust that would be generated for these example arguments."""
        at = self._types_of(args)
        if at is None:
            raise Unsupported("unsupported argument types")
        if self._tree is None:
            raise Unsupported(self._reasons.get((), "no source"))
        src, _, _ = _build_rust(self, at)
        if self._optimize_level:
            from .optimizer import OptimizerSettings, optimize_source
            result = optimize_source(src, OptimizerSettings(
                level=self._optimize_level,
                allow_float_reassoc=self._allow_float_reassoc,
                allow_approx_math=self._allow_approx_math))
            return result.source
        return src

    def explain(self, *args) -> str:
        """Why is this (not) compiled for these arguments?"""
        if self._tree is None:
            if self._source_unavailable:
                return self._no_source_explain()
            return "runs in Python: " + self._reasons.get(
                (), "source not available")
        at = self._types_of(args)
        if at is None:
            return ("arguments are not int/float/bool/str/non-empty list[int|float]/"
                    "non-empty dict[int|str, int|float]/tuple-of-scalars: runs in Python")
        sample = args if args else tuple(
            _sample_for_type(t) for t in at)
        if any(s is None for s in sample):
            sample = None
        spec = self._get_spec(at, sample=sample)
        if spec is not None:
            msg = f"compiled to Rust ({', '.join(at)})"
            if self._engine != "rust":
                msg += "; engine=" + self._engine_notes.get(
                    self._auto_key(args, at), self._engine)
            report = self._optimizer_reports.get(at)
            if report is not None:
                msg += f"; {report.summary()}"
                if report.verified is not None:
                    msg += f"; differential check vs plain build: " \
                           f"{'passed' if report.verified else 'FAILED (plain build used)'}"
                if getattr(report, "dropped", None):
                    msg += ("; rolled back transforms: "
                            + ", ".join(report.dropped))
            return msg
        return "runs in Python: " + self._reasons.get(at, self._reasons.get((), "unknown"))

    # -- machinery --
    def _validated_descriptor(self, args):
        """(descriptor key, classification) from trusted identity.

        The descriptor captures everything _classify depends on --
        exact types, element-type homogeneity (pointer-identity
        scan, no user code), lengths, dtype, range facts -- and the
        classification is derived from those same facts, so repeat
        calls reuse the validated descriptor instead of re-walking
        classification.  A descriptor differing in any fact is a
        different descriptor and revalidates.
        """
        parts = []
        types = []
        for a in args:
            desc = _trust_classify(a)
            kind = desc[0]
            t = None
            if kind == "bool":
                t = BOOL
            elif kind == "int":
                t = INT if MIN_I64 <= a <= MAX_I64 else None
                desc = (desc, t is not None)
            elif kind == "float":
                t = FLOAT
            elif kind == "str":
                t = STR
            elif kind == "bytes":
                t = BYTES
            elif kind == "list":
                if a:
                    t0 = type(a[0])
                    if homogeneous_exact(a, t0):
                        t = {id(int): LINT, id(float): LFLT,
                             id(str): LSTR}.get(id(t0))
                        desc = (desc, id(t0))
                    else:
                        desc = (desc,
                                frozenset(element_type_ids(a)))
            elif kind == "tuple":
                elem_desc = tuple(
                    (id(type(x)),
                     MIN_I64 <= x <= MAX_I64
                     if type(x) is int else None) for x in a)
                desc = (desc, elem_desc)
                scalar_map = {id(bool): BOOL, id(float): FLOAT,
                              id(str): STR, id(bytes): BYTES}
                elems = []
                for x, (tid, in_range) in zip(a, elem_desc):
                    et = INT if tid == id(int) and in_range else \
                        scalar_map.get(tid)
                    elems.append(et)
                if elems and all(e in SCALARS or e in (STR, BYTES)
                                 for e in elems):
                    t = _tuple_type(elems)
            elif kind == "dict":
                if a:
                    k0 = type(next(iter(a)))
                    v0 = type(next(iter(a.values())))
                    k_homog = homogeneous_exact(a, k0)
                    v_homog = homogeneous_exact(a.values(), v0)
                    k_range = (MIN_I64 <= min(a) and
                               max(a) <= MAX_I64) \
                        if k_homog and k0 is int else None
                    v_range = (MIN_I64 <= min(a.values()) and
                               max(a.values()) <= MAX_I64) \
                        if v_homog and v0 is int else None
                    desc = (desc, id(k0) if k_homog else
                            frozenset(element_type_ids(a)),
                            id(v0) if v_homog else
                            frozenset(element_type_ids(a.values())),
                            k_range, v_range)
                    kt = INT if k_homog and k0 is int and k_range \
                        else STR if k_homog and k0 is str else None
                    vt = INT if v_homog and v0 is int and v_range \
                        else FLOAT if v_homog and v0 is float \
                        else None
                    if kt is not None and vt is not None:
                        t = _dict_type(kt, vt)
            elif kind == "ndarray":
                if desc[3] == 1 and desc[5] == "C" and not desc[7]:
                    if desc[1] in ("<i8", "=i8", "|i8"):
                        t = LINT
                    elif desc[1] in ("<f8", "=f8", "|f8"):
                        t = LFLT
            elif type(a) is array.array:
                desc = (desc, a.typecode)
                t = LINT if a.typecode == "q" else \
                    LFLT if a.typecode == "d" else None
            parts.append(desc)
            types.append(t)
        result = tuple(types) if all(t is not None for t in types) \
            and types else (tuple(types) if not types else None)
        return tuple(parts), result

    def _types_of(self, args) -> Optional[Tuple[str, ...]]:
        cache = getattr(self, "_descriptor_cache", None)
        if cache is not None:
            try:
                key, result = self._validated_descriptor(args)
            except Exception:
                key, result = None, None
            if key is not None:
                if key in cache:
                    return cache[key]
                if len(cache) > 512:
                    cache.clear()
                cache[key] = result
                return result
        out = []
        for a in args:
            t = _classify(a)
            if t is None:
                return None
            out.append(t)
        return tuple(out)

    def _build_spec(self, src, root, crate, at, sample):
        """Build the plain spec, or the forward-optimized spec when
        opted in.  The optimized candidate is accepted only after a
        differential check against the plain build on the first call's
        arguments plus branch-aware probe variants (bool flips, shrunk
        ints, truncated containers, magic constants extracted
        from the AST -- see optimizer.probe_inputs), so
        an alternate-path bug cannot pass on the sample alone.  If the
        full candidate fails to compile or verify, transforms are
        rolled back one at a time (greedy re-acceptance in level order)
        so one bad transform does not discard the rest; the dropped
        transforms are recorded on the report.  Any residual mismatch
        uses the plain build.  Level-5 permission transforms are exempt
        from exact comparison by definition."""
        def plain_spec():
            lib = build_library(src)
            return _Spec(lib, at, root.ret, list(crate.guards), src,
                         is_generator=getattr(self, "_is_generator", False),
                         yield_type=getattr(root, "yield_type", None),
                         readonly_containers=getattr(
                             self, "_readonly_params", ()))

        if not self._optimize_level:
            return plain_spec()
        from .optimizer import (LEVEL_TRANSFORMS, OPTIMIZER_VERSION,
                                OptimizerSettings, optimize_source,
                                probe_inputs, readonly_containers,
                                _values_equal)
        permissioned = self._optimize_level >= 5 and (
            self._allow_float_reassoc or self._allow_approx_math)

        def make_settings(enabled=None):
            return OptimizerSettings(
                level=self._optimize_level,
                allow_float_reassoc=self._allow_float_reassoc,
                allow_approx_math=self._allow_approx_math,
                enabled=enabled)

        def build_candidate(settings):
            """(result, spec) or (result, None) on build failure."""
            try:
                result = optimize_source(src, settings)
            except Exception:
                return None, None
            if not result.changed:
                return result, None
            key_extra = (f"optimizer:{OPTIMIZER_VERSION}:"
                         f"{settings.fingerprint()}")
            try:
                lib = build_library(result.source, key_extra=key_extra)
            except (BuildError, OSError):
                return result, None
            spec = _Spec(lib, at, root.ret, list(crate.guards),
                         result.source,
                         is_generator=getattr(self, "_is_generator", False),
                         yield_type=getattr(root, "yield_type", None),
                         readonly_containers=tuple(sorted(set(
                             readonly_containers(result.source))
                             | set(getattr(self, "_readonly_params",
                                           ())))))
            return result, spec

        def verify(plain, opt_spec, readonly):
            """Differential check on sample + probes.  Runs in a daemon
            thread with a timeout: a probe that does not terminate is a
            verification failure, never a hang."""
            import copy as _copy
            import threading
            probe_globals, probe_closure = self._probe_env()
            cases = [tuple(sample)] + probe_inputs(
                sample, tree=self._tree, params=self._params,
                globals=probe_globals, closure=probe_closure)
            outcome = {}

            def run():
                try:
                    for args in cases:
                        expected = plain.call(_copy.deepcopy(list(args)))
                        got = opt_spec.call(_copy.deepcopy(list(args)))
                        if expected is _FALLBACK or got is _FALLBACK:
                            if expected is not got:
                                outcome["ok"] = False
                                return
                            continue
                        if getattr(self, "_is_generator", False):
                            e_y, e_val, e_cb, e_err = expected
                            g_y, g_val, g_cb, g_err = got
                            ok = (_values_equal(e_y, g_y)
                                  and _values_equal(e_val, g_val)
                                  and e_err == g_err)
                        else:
                            e_val, e_cb, e_err = expected
                            g_val, g_cb, g_err = got
                            ok = (_values_equal(e_val, g_val)
                                  and e_err == g_err)
                        if ok:
                            for idx, data in e_cb.items():
                                if idx in plain.readonly_containers:
                                    # Proven read-only in Python:
                                    # plain copyback is a placeholder,
                                    # never applied.
                                    continue
                                if idx in readonly:
                                    if not _values_equal(data, args[idx]):
                                        ok = False
                                        break
                                elif not _values_equal(data,
                                                       g_cb.get(idx)):
                                    ok = False
                                    break
                        if not ok:
                            outcome["ok"] = False
                            return
                    outcome["ok"] = True
                except Exception:
                    outcome["ok"] = False

            thread = threading.Thread(target=run, daemon=True)
            thread.start()
            thread.join(timeout=30.0)
            return bool(outcome.get("ok"))

        settings = make_settings()
        result, opt_spec = build_candidate(settings)
        if result is None:
            return plain_spec()
        self._optimizer_report = result
        self._optimizer_reports[at] = result
        if not result.changed:
            return plain_spec()
        if sample is None or permissioned:
            if opt_spec is not None:
                return opt_spec
            # Compile failure with nothing to verify against: fall
            # through to rollback using compile success as the test.
            sample = None
        plain = plain_spec()
        if opt_spec is not None and (sample is None or verify(
                plain, opt_spec, opt_spec.readonly_containers)):
            result.verified = True
            return opt_spec
        # Per-transform rollback: greedily re-accept transforms in
        # level order, keeping each only if the cumulative candidate
        # still compiles and verifies.  This isolates the responsible
        # transform instead of discarding the whole optimization.
        level_names = [n for n in LEVEL_TRANSFORMS.get(
            self._optimize_level, []) if n != "readable_names"]
        applied = {r.name for r in result.transforms}
        kept, dropped = [], []
        best_result, best_spec = None, None
        for name in level_names:
            if name not in applied:
                continue
            trial = kept + [name]
            t_settings = make_settings(enabled=frozenset(
                trial + ["readable_names"]))
            t_result, t_spec = build_candidate(t_settings)
            if t_spec is not None and (sample is None or verify(
                    plain, t_spec, t_spec.readonly_containers)):
                kept = trial
                best_result, best_spec = t_result, t_spec
            else:
                dropped.append(name)
        if best_spec is None:
            result.verified = False
            result.dropped = dropped
            return plain
        best_result.verified = True
        best_result.dropped = dropped
        self._optimizer_report = best_result
        self._optimizer_reports[at] = best_result
        return best_spec

    def _get_spec(self, at: Tuple[str, ...], sample=None):
        if at in self._specs:
            return self._specs[at]
        with _LOCK:
            if at in self._specs:
                return self._specs[at]
            spec = None
            try:
                if self._tree is None:
                    raise Unsupported(self._reasons.get((), "source not available"))
                src, root, crate = _build_rust(self, at)
                spec = self._build_spec(src, root, crate, at, sample)
            except (Unsupported, BuildError, OSError) as e:
                self._reasons[at] = str(e)
                if self._strict:
                    raise
                if self._warn and not self._warned:
                    self._warned = True
                    warnings.warn(f"copperhead: '{self.__name__}' runs as plain Python: {e}",
                                  CopperheadWarning, stacklevel=4)
            self._specs[at] = spec
            return spec

    def _generator_call(self, spec, args, on_decline=None):
        """Generator semantics: nothing runs until first next() (like
        Python). On first next() the native code materialises all yields
        in one run — values/order/return value/exceptions are exact, but
        side-effect timing is at first next(), not interleaved. Partial
        yields before an exception are delivered, then the genuine
        Python exception is raised via a Python re-run.

        ``on_decline(reason)`` (auto engine, Rust chosen) is told
        when production Rust declines -- missing spec, container
        mismatch, guard fallback, native error -- so the decline
        is recorded and the cached choice evicted, exactly as on
        the non-generator path."""
        py = self._py
        if spec is None:
            if on_decline is not None:
                on_decline("no production spec")
            self.python_calls += 1
            return py(*args)
        containers = [args[i] for i in spec.container_params]
        if len({id(c) for c in containers}) != len(containers) or \
                any(not is_exact(type(c), (list, dict)) for c in containers):
            if on_decline is not None:
                on_decline("container mismatch")
            self.python_calls += 1
            return py(*args)

        def gen():
            snapshot = {}
            for i in spec.container_params:
                if i in spec.readonly_containers:
                    continue
                a = args[i]
                snapshot[i] = list(a) if type(a) is list else dict(a)
            try:
                r = spec.call(args)
            except (OverflowError, TypeError, ValueError, ctypes.ArgumentError):
                r = _FALLBACK
            if r is _FALLBACK:
                if on_decline is not None:
                    on_decline("guard fallback")
                self.python_calls += 1
                yield from py(*args)
                return
            yielded, value, copybacks, err = r
            if err:
                if on_decline is not None:
                    on_decline(f"native error {err}")
                for item in yielded:
                    yield item
                for i, snap in snapshot.items():
                    a = args[i]
                    if type(a) is list:
                        a[:] = snap
                    else:
                        a.clear()
                        a.update(snap)
                self.python_calls += 1
                it = py(*args)
                for _ in range(len(yielded)):
                    next(it)
                yield from it
                return
            for i, data in copybacks.items():
                if i in spec.readonly_containers:
                    continue
                a = args[i]
                if type(a) is list:
                    a[:] = data
                else:
                    a.clear()
                    a.update(data)
            self.native_calls += 1
            for item in yielded:
                yield item
            if getattr(self, "_returns_param", None) is not None:
                return args[self._returns_param]
            return value

        return gen()

    # -- Reports ------------------------------------------------------
    def optimization_report(self, *args):
        """Dict: engine, optimizer, unified IR + Numba typed-IR facts."""
        from .unified_ir import from_ast
        ir = from_ast(self._tree, self.__name__)
        try:
            from .numba_bridge import analyze
            ir.numba = analyze(self._py, args or self._sample_args)
        except Exception as e:
            ir.numba = {"available": False, "reason": str(e)}
        at = self._types_of(args) if args else None
        report = self._optimizer_reports.get(at) if at else None
        return {
            "function": self.__name__, "engine": self._engine,
            "optimize_level": self._optimize_level,
            "choice": self._engine_notes.get(
                self._auto_key(args, at), None) if args else
            (next(reversed(self._engine_notes.values()), None)
             if self._engine_notes else None),
            "optimizer": report.summary() if report else None,
            "ir": ir.summary(),
            "calls": {"native": self.native_calls,
                      "numba": self.numba_calls,
                      "python": self.python_calls},
        }

    def backend_comparison(self, *args):
        """Dict of measured tournament timings (seconds) + choice."""
        if args and self._engine == "auto":
            self._auto_choice(args)
        return {"choice": dict(self._engine_notes),
                "timings_s": dict(self._tournament_table)}

    def export_rust(self, *args):
        """Generated Rust source for these arguments (readable export)."""
        return self.rust_source(*args)

    # -- Numba engine -------------------------------------------------
    def _warn_once(self, msg):
        if self._warn and not self._warned:
            self._warned = True
            warnings.warn(f"{self.__name__}: {msg}; running in Python",
                          CopperheadWarning, stacklevel=3)

    def _get_numba_engine(self):
        if self._numba_engine is None and not self._numba_unavailable:
            try:
                from .numba_backend import NumbaEngine
                self._numba_engine = NumbaEngine(
                    self._py, tree=self._tree, params=self._params,
                    fastmath=bool(self._numba_options.get(
                        "fastmath",
                        self._allow_float_reassoc
                        or self._allow_approx_math)),
                    parallel=self._parallel)
            except Exception:
                self._numba_unavailable = True
        return self._numba_engine

    def _probe_variants(self, args):
        if self._tree is None:
            return ()
        try:
            from .optimizer import probe_inputs
            return probe_inputs(args, self._tree, self._params,
                                globals=getattr(self._py, "__globals__", None))
        except Exception:
            return ()

    def _numba_call(self, args):
        eng = self._get_numba_engine()
        if eng is None:
            return False, "numba engine requested but numba is not installed"
        pre = eng.precheck(args)
        probes = (self._probe_variants(args)
                  if pre["needs_verification"] else ())
        ok, value = eng.try_call(args, self._py,
                                 probe_variants=probes, precheck=pre)
        if ok:
            self.numba_calls += 1
            self.native_calls += 1
        return ok, value

    def _size_bucket(self, args):
        """Size class: container length, or loop-bound magnitude.

        A non-loop-bound int contributes nothing: ``n + 1`` costs
        the same for n=1 and n=10**18.  An ndarray contributes
        ``shape[0]`` (its ``len`` / iteration count), not ``size``:
        the physical descriptor in the auto key already carries
        the exact shape, so a (3, 100000) array must not bucket
        like a 300000-element 1-D array.
        """
        size = 0
        loop_bound = self._work[3]
        for i, a in enumerate(args):
            t = type(a)
            if is_exact(t, (list, dict, str, tuple, bytes, set,
                            frozenset)) or t is array.array:
                size = max(size, len(a))
            elif t is int and i in loop_bound:
                size = max(size, abs(a))
            elif t is float and i in loop_bound:
                if a == a and abs(a) != float("inf"):
                    size = max(size, int(abs(a)))
            elif _trust_is_ndarray(a):
                size = max(size, int(a.shape[0]) if a.ndim else 0)
            elif i in loop_bound:
                desc = _trust_classify(a)
                if desc[0] == "numpy_scalar" and desc[2] in "iu":
                    size = max(size, abs(int(a)))
        return size.bit_length()

    def _work_estimate_info(self, args):
        """(work, unknown, known_work) for this call.

        ``work`` estimates operations with unknown trip counts /
        bulk lengths at a 128 placeholder; ``known_work`` is the
        provable lower bound with unknowns at zero; ``unknown``
        flags that some executed loop bound or bulk length could
        not be resolved statically (while loops, data-dependent
        bounds).  Admission uses all three: known-large admits
        immediately, known-trivial never compiles, and anything
        unknown routes to measured admission rather than being
        trivial-rejected forever on a placeholder guess.

        Recursive over the loop tree: nested loops multiply.
        Range trips are exact start/stop/step arithmetic over
        abstract-interpreted bound specs, so a negative bound is
        zero work and a stepped range divides.
        """
        cap = 1e12
        clamp = 10 ** 12

        def arg_at(i):
            return args[i] if 0 <= i < len(args) else None

        def arg_len(i):
            """len(arg): shape[0] for ndarray, never size."""
            a = arg_at(i)
            if a is None:
                return 0
            if is_exact(type(a), (list, dict, str, tuple, bytes,
                                  set, frozenset)) or \
                    type(a) is array.array:
                return len(a)
            if _trust_is_ndarray(a):
                return int(a.shape[0]) if a.ndim else None
            return 0

        def arg_size(i):
            """arg.size: total elements; only ndarray (and NumPy
            scalars, size 1) have one."""
            a = arg_at(i)
            if a is None:
                return None
            if _trust_is_ndarray(a):
                return int(a.size)
            desc = _trust_classify(a)
            if desc[0] == "numpy_scalar":
                return 1
            return None

        def arg_sumlen(i):
            """Elements builtin sum(arg) touches: size for an
            ndarray (row-wise adds still touch every element),
            len for plain containers."""
            a = arg_at(i)
            if a is not None and _trust_is_ndarray(a):
                return int(a.size)
            return arg_len(i)

        def spec_value(spec):
            kind = spec[0]
            if kind == "const":
                return spec[1]
            if kind == "param":
                a = arg_at(spec[1])
                if type(a) is int or type(a) is bool:
                    return int(a)
                if type(a) is float:
                    return a
                if a is not None:
                    desc = _trust_classify(a)
                    if desc[0] == "numpy_scalar" and \
                            desc[2] in "iufb":
                        return float(a) if desc[2] == "f" \
                            else int(a)
                return None
            if kind == "len":
                return arg_len(spec[1])
            if kind == "size":
                return arg_size(spec[1])
            if kind == "sumlen":
                return arg_sumlen(spec[1])
            if kind == "ndim":
                a = arg_at(spec[1])
                return int(a.ndim) if a is not None and \
                    _trust_is_ndarray(a) else None
            if kind == "shape_dim":
                a = arg_at(spec[1])
                if a is None or not _trust_is_ndarray(a):
                    return None
                try:
                    return int(a.shape[spec[2]])
                except IndexError:
                    return None
            if kind == "neg":
                v = spec_value(spec[1])
                return None if v is None else -v
            if kind == "abs":
                v = spec_value(spec[1])
                return None if v is None else abs(v)
            if kind == "intof":
                v = spec_value(spec[1])
                if v is None:
                    return None
                try:
                    return int(v)
                except (OverflowError, ValueError):
                    return None
            if kind in ("maxof", "callmax"):
                values = [spec_value(s) for s in spec[1]]
                return None if any(v is None for v in values) \
                    else max(values, default=None)
            if kind in ("minof", "callmin"):
                values = [spec_value(s) for s in spec[1]]
                return None if any(v is None for v in values) \
                    else min(values, default=None)
            if kind == "tripsval":
                value, unknown = trips(spec[1], 128)
                return None if unknown else value
            if kind == "loopvar":
                value, unknown = trips(spec[1], 128)
                return None if unknown else max(value - 1, 0)
            if kind == "bin":
                op = spec[1]
                left = spec_value(spec[2])
                right = spec_value(spec[3])
                if left is None or right is None:
                    return None
                try:
                    if op == "+":
                        v = left + right
                    elif op == "-":
                        v = left - right
                    elif op == "*":
                        v = left * right
                    elif op == "//":
                        if right == 0:
                            return None
                        v = left // right
                    elif op == "/":
                        if right == 0:
                            return None
                        v = left / right
                    elif op == "%":
                        if right == 0:
                            return None
                        v = left % right
                    elif op == "**":
                        if abs(left) > 1 and right > 60:
                            return clamp if left > 0 or \
                                right % 2 == 0 else -clamp
                        if right < 0:
                            return 0
                        v = left ** right
                    elif op == "<<":
                        if right < 0:
                            return None
                        if right > 60:
                            return clamp if left > 0 else \
                                -clamp if left < 0 else 0
                        v = int(left) << int(right)
                    elif op == ">>":
                        if right < 0:
                            return None
                        v = int(left) >> int(right) \
                            if right <= 10 ** 6 else \
                            (-1 if left < 0 else 0)
                    elif op == "|":
                        v = int(left) | int(right)
                    elif op == "&":
                        v = int(left) & int(right)
                    elif op == "^":
                        v = int(left) ^ int(right)
                    else:
                        return None
                except (OverflowError, ValueError, ZeroDivisionError):
                    return None
                if type(v) is float and v != v:
                    return None
                return max(-clamp, min(clamp, v))
            return None

        def trips(spec, placeholder):
            """(trip count, unknown?) for a trips spec."""
            kind = spec[0]
            if kind == "range":
                start = spec_value(spec[1])
                stop = spec_value(spec[2])
                step = spec_value(spec[3])
                if start is None or stop is None or step is None:
                    return placeholder, True
                start, stop, step = int(start), int(stop), \
                    int(step)
                if step == 0:
                    return 0, False
                if step > 0:
                    span = stop - start
                    if span <= 0:
                        return 0, False
                    return min((span + step - 1) // step,
                               10 ** 9), False
                span = start - stop
                if span <= 0:
                    return 0, False
                step = -step
                return min((span + step - 1) // step, 10 ** 9), \
                    False
            if kind == "len":
                value = arg_len(spec[1])
                return (placeholder, True) if value is None \
                    else (value, False)
            if kind == "length":
                value = spec_value(spec[1])
                return (placeholder, True) if value is None \
                    else (max(int(value), 0), False)
            if kind == "min":
                parts = [trips(s, placeholder) for s in spec[1]]
                if not parts:
                    return placeholder, True
                known = [v for v, u in parts if not u]
                unknown = any(u for _v, u in parts)
                value = min(v for v, _u in parts)
                # zip is bounded by its shortest input: a known
                # component at or under the placeholder makes the
                # estimate a sound upper bound, not a guess.
                if known and min(known) <= 128:
                    return min(known), False
                return value, unknown
            return placeholder, True

        def estimate(profile, placeholder):
            base, loops, bulk = profile
            work = float(base)
            unknown = False
            for length_spec, weight in bulk:
                value = spec_value(length_spec)
                if value is None:
                    unknown = True
                    work += weight * placeholder
                else:
                    work += weight * max(int(value), 0)
                if work > cap:
                    return cap, unknown
            for spec, body in loops:
                count, spec_unknown = trips(spec, placeholder)
                if count:
                    body_work, body_unknown = estimate(
                        body, placeholder)
                    work += count * body_work
                    unknown = unknown or body_unknown
                unknown = unknown or spec_unknown
                if work > cap:
                    return cap, unknown
            return min(work, cap), unknown

        base, loops, bulk, _bound = self._work
        work, _unknown = estimate((base, loops, bulk), 128)
        known_work, unknown = estimate((base, loops, bulk), 0)
        return work, unknown, known_work

    def _work_estimate(self, args):
        """Estimated operations for this call (admission/payback)."""
        return self._work_estimate_info(args)[0]

    def _physical_descriptor(self, args):
        """Exact physical shape of the arguments for auto keys.

        The Copperhead type alone conflates physically different
        inputs with different dispatch costs and eligibility:
        ``list[int]`` and a 1-D int64 ndarray both classify as
        ``list[int]``, but Rust copy-back declines the ndarray,
        Numba handles it natively, and conversion costs differ.
        Sharing one cached tournament choice between them is
        wrong.  The descriptor carries, per argument, the exact
        container kind, ndarray dtype/shape/layout/writeable,
        ``array.array`` typecode, and the exact scalar kind --
        from the trusted classifier (exact type identity first,
        no attribute access on untrusted objects), so it is
        cheap: no element scan.
        """
        parts = []
        for a in args:
            if type(a) is array.array:
                parts.append(("array", a.typecode))
                continue
            desc = _trust_classify(a)
            kind = desc[0]
            if kind == "ndarray":
                # Strides + full base chain + root shape/
                # writeability/offset: a warmed choice for a
                # contiguous owning array must not be reused
                # for a strided view over a readonly root with
                # hidden contents, or vice versa.
                chain = []
                node = a
                while _trust_is_ndarray(node):
                    chain.append((
                        node.dtype.str, tuple(node.shape),
                        tuple(node.strides),
                        bool(node.flags["WRITEABLE"]),
                        node.ctypes.data -
                        node.base.ctypes.data
                        if _trust_is_ndarray(node.base) else 0))
                    node = node.base
                parts.append(("ndarray", desc[1], desc[4],
                              desc[5], desc[6], desc[7],
                              tuple(chain)))
            elif kind == "numpy_scalar":
                parts.append(("numpy_scalar", desc[1], desc[3]))
            elif kind in ("list", "tuple"):
                parts.append((kind, desc[1]))
            elif kind == "dict":
                value_tag = _type_tag(type(next(iter(a.values())))) \
                    if a else None
                parts.append(("dict", desc[1], value_tag))
            else:
                parts.append((kind,))
        # Argument sharing pattern: a choice warmed with
        # distinct containers must not be reused when the same
        # object is passed twice (aliasing semantics differ).
        sharing = tuple(
            next(j for j in range(len(args)) if args[j] is args[i])
            for i in range(len(args)))
        return (tuple(parts), sharing)

    def _identity_decline(self, args):
        """Reason Rust reconstruction would lose return identity.

        A sole direct parameter return is reconstructed exactly
        (the caller's object, after copy-back); nested mutable
        returns, stored-element returns and shared locals decline
        to CPython instead of returning equal-but-distinct objects.
        """
        return _identity_risk(
            getattr(self, "_return_provenance", frozenset()), args,
            allow_direct_param=getattr(
                self, "_returns_param", None) is not None)

    def _auto_key(self, args, at):
        """Specialisation + physical descriptor + size bucket.

        The fastest engine depends on input size (CPython wins a
        3-element dot product, native wins at 200k), so the choice
        is cached per size bucket -- largest container length /
        loop-bound magnitude, by bit length -- and per physical
        descriptor, so a ``list[int]`` choice is never reused for
        an int64 ndarray (or a read-only / Fortran-order one)
        that merely shares its Copperhead type.
        """
        return (at or (), self._physical_descriptor(args),
                self._size_bucket(args))

    def _auto_fast_key(self, args):
        """Cheap descriptor for the auto-python fast path.

        Full classification scans every container element; when a
        previous tournament at this physical shape + size bucket
        chose CPython, running CPython is exact regardless of
        element homogeneity, so the scan can be skipped entirely.
        The descriptor is the same physical descriptor the
        tournament key uses, from the trusted classifier (exact
        type identity first): ``type(a) in (list, tuple)`` /
        ``getattr(a, "dtype")`` on an untrusted object would run
        metaclass/property hooks.
        """
        return (self._physical_descriptor(args),
                self._size_bucket(args))


    def _demotion_scope(self, args, at=None):
        """Specialisation scope for backend demotion.

        Demotion is per specialisation (Copperhead types +
        physical descriptor), not global: Rust declining an
        ndarray specialisation must not demote it for the
        list specialisation it handles well, and vice versa.
        Size bucket is excluded -- decline causes are type/shape
        properties, not size properties.
        """
        return (at or (), self._physical_descriptor(args))

    def _is_demoted(self, name, scope):
        return (name, scope) in self._demoted_backends

    def _decline_count(self, name, scope):
        return self._backend_declines.get((name, scope), 0)

    def _record_backend_decline(self, name, scope=None):
        if scope is None:
            scope = ((), ())
        key = (name, scope)
        count = self._backend_declines.get(key, 0) + 1
        self._backend_declines[key] = count
        if count >= 3 and key not in self._demoted_backends:
            self._demoted_backends.add(key)
            # Evict only this specialisation's cached choices.
            self._engine_choice = {
                k: v for k, v in self._engine_choice.items()
                if not (v == name and k[:2] == scope)}
            self._auto_fast = {
                k: v for k, v in self._auto_fast.items()
                if not (v == name and k[0] == scope[1])}
        return count

    def _rust_production_decline(self, args, at, reason):
        """Auto chose Rust but production cannot run it.

        Record the decline (three demote Rust from future
        tournaments) and evict the cached Rust choice for this
        physical shape, so the next call re-selects instead of
        paying the same fallback -- missing spec, guard fallback,
        native error, container mismatch -- forever under a
        cached ``rust`` choice that production never honours.
        """
        scope = self._demotion_scope(args, at)
        count = self._record_backend_decline("rust", scope)
        key = self._auto_key(args, at)
        if self._engine_choice.get(key) == "rust":
            del self._engine_choice[key]
        fast_key = self._auto_fast_key(args)
        if self._auto_fast.get(fast_key) == "rust":
            del self._auto_fast[fast_key]
        demoted = self._is_demoted("rust", scope)
        self._engine_notes[key] = (
            f"auto: python (rust declined in production: {reason}; "
            f"cached rust choice evicted, decline {count}/3"
            + ("; rust demoted" if demoted else "") + ")")

    def _auto_choice(self, args, at=None):
        """Pick rust vs numba vs CPython per specialisation+size.

        Native engines must first produce the CPython-verified
        result (Numba via try_call verification, Rust via its own
        build); CPython itself is a tournament candidate, because
        conversion/guard overhead can make native slower than
        plain Python (dot product: native was 2-8x slower).
        Timing uses deep-copied arguments so container mutation
        cannot leak between repetitions, and native candidate
        timings include their full per-call conversion/guard cost.
        Any selection failure fails closed to CPython and records
        a Rust decline: defaulting to Rust cached a choice
        production might never honour, with no demotion signal.
        """
        # Eligibility before copying: deep-copying an unsupported
        # object would execute its __deepcopy__ -- user code the
        # real call may never run.  Unsupported arguments run the
        # original function exactly once, with no tournament.
        from .autotuner import args_eligible, safe_deepcopy_args
        if not args_eligible(args):
            self._engine_notes[self._auto_key(args, at)] = \
                "auto: python (unsupported argument type)"
            return "python"
        if at is None:
            at = self._types_of(args)
        key = self._auto_key(args, at)
        scope = key[:2]
        identity_decline = self._identity_decline(args)
        if identity_decline:
            # Per-call revalidation: a choice warmed on
            # identity-safe values (small ints, unequal stored
            # assignment, abs of a negative) must not bless this
            # call.  Python for this call only; the cached
            # choice stays valid for identity-safe calls.
            self._engine_notes[key] = (
                "auto: python (identity revalidation: "
                f"{identity_decline})")
            return "python"
        if key in self._engine_choice:
            return self._engine_choice[key]
        # Fast-path key from the ORIGINAL arguments: deepcopy of a
        # read-only ndarray comes back writeable, so keying the
        # fast path off the copy would never match the real call.
        fast_key = self._auto_fast_key(args)
        # Verification/tournament run on copies: a mutating function
        # must apply its effects exactly once, on the real call.
        args = tuple(safe_deepcopy_args(args))
        choice, note = "python", "auto: python (fail-closed default)"
        try:
            from .autotuner import tournament

            def run_tournament(candidates):
                # Read-only parameters (proven on the AST, so the
                # Python body itself cannot mutate them) are shared
                # across repetitions instead of deep-copied: copying
                # a 200k-element read-only list per rep was pure
                # tournament overhead.  Only flat scalar containers
                # / ndarrays / scalars are shared -- a read-only
                # container holding mutable subobjects could be
                # mutated through a nested alias the proof cannot
                # see, so those still copy.  ``args`` here is
                # already a copy of the caller's arguments.
                from .trust import element_types_subset as _ets
                readonly = []
                for i in getattr(self, "_readonly_params", ()):
                    if i >= len(args):
                        continue
                    a = args[i]
                    t = type(a)
                    if t in (int, float, bool, str, bytes,
                             type(None)) or _trust_is_ndarray(a):
                        readonly.append(i)
                    elif t in (list, tuple) and _ets(
                            a, (int, float, bool, str, bytes,
                                type(None))):
                        readonly.append(i)
                    elif t is dict and _ets(
                            a, (int, float, bool, str, bytes,
                                type(None))) and _ets(
                            a.values(),
                            (int, float, bool, str, bytes,
                             type(None))):
                        readonly.append(i)
                winner, table = tournament(
                    candidates, args, reps=7,
                    readonly_indices=tuple(readonly))
                self._tournament_table = table
                if all(v is None for v in table.values()):
                    # Reference (CPython) itself failed: tournament
                    # fails closed, no candidate was verified, and
                    # natives must not be demoted for a Python
                    # exception.
                    return "python", (
                        "auto: python (reference call failed; "
                        "tournament fail-closed, no candidate "
                        "verified)")
                parts = " vs ".join(
                    f"{name} {table[name]*1e3:.3f}ms"
                    if table.get(name) is not None else f"{name} n/a"
                    for name in candidates)
                # Margin + startup policy: native must beat CPython
                # by a clear margin on median full-dispatch time,
                # and for tiny workloads (Python median under
                # 20us, where compile/startup dominates) native
                # must be at least twice as fast.  Otherwise the
                # honest choice is CPython.
                py_t = table.get("python")
                if winner != "python" and py_t is not None:
                    win_t = table[winner]
                    margin_ok = win_t <= 0.85 * py_t
                    startup_ok = py_t >= 20e-6 or win_t <= 0.5 * py_t
                    if not (margin_ok and startup_ok):
                        return "python", (
                            f"auto: python ({parts}, median of 7 "
                            "interleaved; native margin/startup "
                            "threshold not met)")
                return winner, (f"auto: {winner} ({parts}, median "
                                "of 7 interleaved)")

            def python_candidate(a):
                return self._py(*a)

            eng = self._get_numba_engine()
            numba_ok = False
            if eng is not None and self._is_demoted("numba", scope):
                eng = None
            if eng is not None:
                probes = (self._probe_variants(args)
                          if eng.needs_verification(args) else ())
                numba_ok, _ = eng.try_call(
                    args, self._py, probe_variants=probes)
                if not numba_ok:
                    self._record_backend_decline("numba", scope)
            spec = self._get_spec(at, sample=args) if at else None
            if self._is_demoted("rust", scope) or identity_decline:
                spec = None
            candidates = {}
            if spec is not None:
                def rust_candidate(a, spec=spec):
                    # Full production dispatch: classification,
                    # native call, copy-back.  No container
                    # snapshot: tournament repetitions run on
                    # fresh deep copies that are discarded
                    # after the rep, and a guard fallback /
                    # native error disqualifies the candidate
                    # instead of restoring -- the snapshot copy
                    # was pure per-rep overhead.  Copy-back is
                    # still applied so post-state verification
                    # sees the mutation.
                    if self._types_of(a) is None:
                        raise RuntimeError("rust candidate failed")
                    r = spec.call(a)
                    if r is _FALLBACK or r[2]:
                        raise RuntimeError("rust candidate failed")
                    value, copybacks, _err = r
                    for i, data in copybacks.items():
                        if i in spec.readonly_containers:
                            continue
                        c = a[i]
                        if type(c) is list:
                            c[:] = data
                        else:
                            c.clear()
                            c.update(data)
                    if getattr(self, "_returns_param", None) \
                            is not None:
                        return a[self._returns_param]
                    return value
                candidates["rust"] = rust_candidate
            if numba_ok:
                def numba_candidate(a):
                    # Full production dispatch: verification
                    # check + guarded transactional try_call.
                    if eng.needs_verification(a):
                        self._probe_variants(a)
                    ok, val = eng.try_call(a, self._py)
                    if not ok:
                        raise RuntimeError(val)
                    return val
                candidates["numba"] = numba_candidate
            candidates["python"] = python_candidate
            if len(candidates) == 1:
                choice = "python"
                note = "auto: python (native engines declined)"
            else:
                choice, note = run_tournament(candidates)
                # All-None table = reference failed, fail
                # closed: natives were never verified and must
                # not collect declines for a Python exception.
                if any(v is not None for v in
                       self._tournament_table.values()):
                    for _name in candidates:
                        if _name != "python" and \
                                self._tournament_table.get(
                                    _name) is None:
                            self._record_backend_decline(_name, scope)
                if self._is_demoted(choice, scope):
                    choice = "python"
                    note += " (winner demoted after repeated declines)"
                elif choice != "python" and \
                        self._tournament_table.get(choice) is None:
                    # Every candidate failed (e.g. the call
                    # itself raises): the tournament's nominal
                    # winner never produced a verified result,
                    # so caching it would cache a failure.
                    choice = "python"
                    note += " (winner failed; fail closed)"
        except Exception as e:
            self._record_backend_decline("rust", scope)
            choice, note = "python", (
                "auto: python (selection failed: "
                f"{type(e).__name__}; fail closed, rust decline "
                "recorded)")
        self._engine_choice[key] = choice
        self._engine_notes[key] = note
        self._auto_fast[fast_key] = choice
        return choice

    def __call__(self, *args, **kwargs):
        if kwargs or self._disabled or len(args) != len(self._params):
            self.python_calls += 1
            return self._py(*args, **kwargs)
        if self._engine == "numba":
            ok, value = self._numba_call(args)
            if ok:
                return value
            if self._strict:
                raise Unsupported(value)
            self._warn_once(value)
            self.python_calls += 1
            return self._py(*args)
        at = None
        auto_rust = False
        if self._engine == "auto":
            desc_key = self._auto_fast_key(args)
            if self._auto_fast.get(desc_key) == "python":
                self.python_calls += 1
                return self._py(*args)
            # Complexity-aware admission.  Estimated work for
            # THIS call (static ops + loop body ops x trip count,
            # int magnitude counting only as a loop bound, bounds
            # abstract-interpreted through locals) decides
            # whether compilation can ever pay back:
            #   known work < 256 ops: trivial -- native dispatch
            #     alone costs more than the Python body; never
            #     compile, however often it repeats (``n + 1``).
            #   known work >= 8192: admit immediately.
            #   otherwise -- including unknown bounds (while
            #     loops, data-dependent trips), whose placeholder
            #     estimate must not trivial-reject them forever:
            #     measured admission after >=8 calls or >=10ms of
            #     accumulated Python time (payback estimate in
            #     the note: compile ~150ms vs per-call saving).
            work, unknown, known_work = \
                self._work_estimate_info(args)
            if not unknown and work < 256:
                self.python_calls += 1
                self._engine_notes[self._auto_key(args, None)] = (
                    "auto: python (complexity-aware admission: "
                    f"~{work:.0f} estimated ops/call is trivial; "
                    "compilation cannot pay back)")
                return self._py(*args)
            adm_work = known_work if unknown else work
            adm_key = (desc_key[0],
                       0 if adm_work < 8192
                       else int(adm_work).bit_length())
            if adm_key not in self._admitted:
                state = self._admission.setdefault(adm_key,
                                                   [0, 0.0])
                if known_work >= 8192 or state[0] >= 8 or \
                        state[1] >= 0.010:
                    self._admitted.add(adm_key)
                else:
                    self.python_calls += 1
                    t0 = time.perf_counter()
                    try:
                        return self._py(*args)
                    finally:
                        state[0] += 1
                        state[1] += time.perf_counter() - t0
                        per_call = state[1] / state[0]
                        saving = max(per_call * 0.8, work * 25e-9)
                        payback = int(0.150 / saving) + 1 \
                            if saving > 0 else 0
                        self._engine_notes[
                            self._auto_key(args, None)] = (
                            "auto: python (adaptive admission: "
                            f"~{work:.0f} ops/call"
                            + (" (unknown bounds; measured "
                               "admission)" if unknown else "")
                            + f", {state[0]} call(s), "
                            f"{state[1]*1e3:.2f}ms Python time, "
                            f"payback ~{payback} calls; "
                            "compilation deferred until justified)")
            at = self._types_of(args)
            choice = self._auto_choice(args, at)
            if choice == "python":
                self.python_calls += 1
                return self._py(*args)
            if choice == "numba":
                ok, value = self._numba_call(args)
                if ok:
                    return value
                scope = self._demotion_scope(args, at)
                self._record_backend_decline("numba", scope)
                # Numba declined after being chosen: fall through
                # to Rust, unless identity cannot be reconstructed
                # or Rust is demoted for this specialisation.  The
                # Rust choice is tentative: production failure
                # below evicts it and records a Rust decline
                # instead of caching it forever.
                if self._identity_decline(args) \
                        or self._is_demoted("rust", scope):
                    self._engine_choice[
                        self._auto_key(args, at)] = "python"
                    self._auto_fast[desc_key] = "python"
                    self.python_calls += 1
                    return self._py(*args)
                self._engine_choice[self._auto_key(args, at)] = "rust"
                self._auto_fast[desc_key] = "rust"
            auto_rust = True
        if at is None:
            at = self._types_of(args)
        identity_decline = self._identity_decline(args)
        if identity_decline and self._strict and not auto_rust:
            raise Unsupported(identity_decline)
        spec = None if identity_decline else (
            self._get_spec(at, sample=args) if at is not None else None)
        if identity_decline and not auto_rust:
            self._warn_once(identity_decline)
        container_mismatch = False
        if spec is not None:
            # Mutation safety: the same container passed twice, or a
            # container that is not a plain list/dict (array/numpy), runs
            # in Python so aliasing/identity semantics stay exact.
            containers = [args[i] for i in spec.container_params]
            if len({id(c) for c in containers}) != len(containers) or \
                    any(not is_exact(type(c), (list, dict)) for c in containers):
                spec = None
                container_mismatch = True
        if auto_rust and spec is None:
            # Auto chose Rust but production has no spec to run
            # (unsupported/build-declined specialisation) or the
            # containers cannot take copy-back: record the
            # decline and evict the cached choice.
            self._rust_production_decline(
                args, at,
                identity_decline or
                ("container mismatch" if container_mismatch
                 else "no production spec"))
        if getattr(self, "_is_generator", False):
            on_decline = None
            if auto_rust and spec is not None:
                def on_decline(reason, _args=args, _at=at):
                    self._rust_production_decline(_args, _at, reason)
            return self._generator_call(spec, args,
                                        on_decline=on_decline)
        if spec is not None:
            snapshot = {}
            for i in spec.container_params:
                if i in spec.readonly_containers:
                    continue
                a = args[i]
                snapshot[i] = list(a) if type(a) is list else dict(a)
            try:
                r = spec.call(args)
            except (OverflowError, TypeError, ValueError, ctypes.ArgumentError):
                r = _FALLBACK
            if r is _FALLBACK:
                if auto_rust:
                    self._rust_production_decline(
                        args, at, "guard fallback")
            else:
                value, copybacks, err = r
                if err:
                    # Restore containers, then re-run in Python for the
                    # genuine result/exception (partial native mutations
                    # must not double-apply).
                    for i, snap in snapshot.items():
                        a = args[i]
                        if type(a) is list:
                            a[:] = snap
                        else:
                            a.clear()
                            a.update(snap)
                    if auto_rust:
                        self._rust_production_decline(
                            args, at, f"native error {err}")
                else:
                    for i, data in copybacks.items():
                        if i in spec.readonly_containers:
                            continue
                        a = args[i]
                        if type(a) is list:
                            a[:] = data
                        else:
                            a.clear()
                            a.update(data)
                    self.native_calls += 1
                    if getattr(self, "_returns_param", None) \
                            is not None:
                        # Provenance reconstruction: every path
                        # returns this parameter, so hand back the
                        # caller's object (copy-back applied),
                        # not the by-value reconstruction.
                        return args[self._returns_param]
                    return value
        self.python_calls += 1
        return self._py(*args)


def _parse_optimize(optimize) -> int:
    """Normalise the optimize= option to a level 0-5 (0 = off)."""
    if optimize is None or optimize is False:
        return 0
    if optimize is True or optimize == "forward":
        return 4
    if isinstance(optimize, int) and 0 <= optimize <= 5:
        return optimize
    if isinstance(optimize, str):
        text = optimize.strip().lower().removeprefix("level")
        if text.isdigit() and 0 <= int(text) <= 5:
            return int(text)
    raise ValueError(
        f"optimize must be None, 'forward', or a level 0-5, got {optimize!r}")


def jit(func=None, *, strict: bool = False, no_gil: bool = False, warn: bool = True,
        eager: bool = False, optimize=None, allow_float_reassoc: bool = False,
        allow_approx_math: bool = False, sample_args=None,
        engine: str = "rust", parallel: bool = False,
        backend=None, autotune: bool = False, verify: bool = True,
        simd: bool = False, numba_options=None):
    """Compile a Python function to native Rust on first call.

    Usage: ``@cp.jit``  or  ``@cp.jit(strict=True)``.
      strict  raise instead of silently falling back to Python
      warn    emit one CopperheadWarning explaining a fallback (default True)
      eager   compile at decoration time; sample arguments are
              synthesized from annotations/defaults so the
              differential verification still runs
      optimize  forward optimizer: "forward" (level 4, all strict
              transforms incl. algorithm substitution) or a level 0-5.
              Default off: generated Rust is unchanged.  See
              docs/OPTIMIZER.md.
      allow_float_reassoc / allow_approx_math
              level-5 permissions for transforms that change float
              rounding / use approximate math.  Without them level 5
              is strict like level 4.
      sample_args
              tuple of example arguments; implies eager compilation
              at decoration time.  With optimize=, the candidate is
              accepted only after branch-aware differential
              verification (sample + probe variants) against the
              plain build, with per-transform rollback on failure --
              the same check the first-call path runs.  Also
              available later as ``fn.compile(sample_args)``.
      engine  "rust" (default), "numba" (optional Numba njit backend,
              differentially verified vs CPython, fastmath only with
              the level-5 permission flags), or "auto" (measure both
              verified engines on the first call and keep the faster
              per specialisation).  Numba absence degrades to
              Rust/Python with a warning, never an import error.
      parallel  Numba engine only: enable njit(parallel=True) so
              numba.prange loops run multicore.
    """
    def wrap(f):
        return JitFunction(f, strict=strict, no_gil=no_gil, warn=warn,
                           eager=eager, optimize=optimize,
                           allow_float_reassoc=allow_float_reassoc,
                           allow_approx_math=allow_approx_math,
                           sample_args=sample_args, engine=engine,
                           parallel=parallel, backend=backend,
                           autotune=autotune, verify=verify, simd=simd,
                           numba_options=numba_options)
    return wrap(func) if callable(func) else wrap
