//! Hand-written Rust equivalents of the Copperhead showcase cases.
//!
//! Written the way a Rust developer would write them from scratch:
//! unsigned types where values cannot be negative, iterators and slices
//! instead of index arithmetic, a struct for the n-body state, `bool`
//! flags for the sieve, wrapping arithmetic for the LCG. No
//! Python-semantics helpers: no floor-division shim, no overflow checks
//! returning error codes, no negative-index handling.
//!
//! Fairness rule: the *algorithm* and (for floats) the operation order
//! are the same as the Python showcase versions, so the gap measured
//! against Copperhead-generated code is codegen/semantics overhead, not
//! algorithmic cleverness. No memoised Collatz, no bitset sieve, no
//! blocked/SIMD matmul, no fast inverse square root.
//!
//! Compiled by bench.py with exactly Copperhead's rustc flags:
//!   -C opt-level=3 -C panic=abort -C debuginfo=0 -C codegen-units=1
//!   -C strip=symbols --edition 2021
//! once as a binary (pure in-process timing) and once as a cdylib
//! (same functions behind a ctypes boundary, to isolate FFI cost).

use std::hint::black_box;

use std::time::Instant;

// ------------------------------------------------------------------ fib

fn fib(n: u64) -> u64 {
    if n < 2 {
        n
    } else {
        fib(n - 1) + fib(n - 2)
    }
}

// -------------------------------------------------------------- collatz

fn collatz(limit: u64) -> u64 {
    (1..limit)
        .map(|start| {
            let mut n = start;
            let mut steps = 0u64;
            while n != 1 {
                n = if n % 2 == 0 { n / 2 } else { 3 * n + 1 };
                steps += 1;
            }
            steps
        })
        .max()
        .unwrap_or(0)
}

// ---------------------------------------------------------------- sieve

fn sieve(n: usize) -> usize {
    let mut flags = vec![true; n];
    for i in 2..n {
        if flags[i] {
            for j in (i * i..n).step_by(i) {
                flags[j] = false;
            }
        }
    }
    flags[2..].iter().filter(|&&is_prime| is_prime).count()
}

// ----------------------------------------------------------- mandelbrot

fn mandelbrot(width: usize) -> u64 {
    let w = width as f64;
    (0..width)
        .map(|py| {
            let ci = py as f64 / w * 2.4 - 1.2;
            (0..width)
                .map(|px| {
                    let cr = px as f64 / w * 3.0 - 2.1;
                    let (mut zr, mut zi, mut it) = (0.0f64, 0.0f64, 0u64);
                    while zr * zr + zi * zi <= 4.0 && it < 200 {
                        let tmp = zr * zr - zi * zi + cr;
                        zi = 2.0 * zr * zi + ci;
                        zr = tmp;
                        it += 1;
                    }
                    it
                })
                .sum::<u64>()
        })
        .sum()
}

// --------------------------------------------------------------- matmul

fn matmul(n: usize) -> f64 {
    let a: Vec<f64> = (0..n * n)
        .map(|idx| {
            let (i, j) = (idx / n, idx % n);
            ((i * 31 + j * 17) % 97) as f64 / 97.0
        })
        .collect();
    let b: Vec<f64> = (0..n * n)
        .map(|idx| {
            let (i, j) = (idx / n, idx % n);
            ((i * 13 + j * 41) % 89) as f64 / 89.0
        })
        .collect();

    let mut total = 0.0f64;
    for a_row in a.chunks_exact(n) {
        for (k, &aik) in a_row.iter().enumerate() {
            let b_row = &b[k * n..(k + 1) * n];
            total += b_row.iter().map(|&bkj| aik * bkj).sum::<f64>();
        }
    }
    total
}

// ---------------------------------------------------------- monte carlo

fn monte_carlo_pi(samples: u64) -> f64 {
    // Classic LCG; the modulus is 2^31, so a mask replaces the modulo
    // and wrapping arithmetic states the overflow behaviour explicitly.
    let mut state: u32 = 123456789;
    let mut next = move || {
        state = state.wrapping_mul(1103515245).wrapping_add(12345) & 0x7fff_ffff;
        state as f64 / 2147483648.0
    };
    let inside = (0..samples)
        .filter(|_| {
            let (x, y) = (next(), next());
            x * x + y * y <= 1.0
        })
        .count();
    4.0 * inside as f64 / samples as f64
}

// --------------------------------------------------------------- n-body

#[derive(Clone, Copy)]
struct Body {
    x: f64,
    y: f64,
    vx: f64,
    vy: f64,
    m: f64,
}

fn nbody(steps: usize) -> f64 {
    let mut bodies = [
        Body { x: 0.0, y: 0.0, vx: 0.0, vy: 0.0, m: 39.48 },
        Body { x: 4.84, y: -1.16, vx: 0.02, vy: 0.01, m: 0.06 },
        Body { x: -2.35, y: 4.12, vx: -0.01, vy: 0.02, m: 0.03 },
        Body { x: -1.16, y: -2.42, vx: 0.03, vy: -0.01, m: 0.02 },
        Body { x: 2.44, y: -1.66, vx: -0.02, vy: 0.01, m: 0.01 },
    ];
    let dt = 0.01f64;
    let mut energy = 0.0f64;
    for _ in 0..steps {
        for i in 0..bodies.len() {
            for j in 0..bodies.len() {
                if i != j {
                    let dx = bodies[j].x - bodies[i].x;
                    let dy = bodies[j].y - bodies[i].y;
                    let d2 = dx * dx + dy * dy + 0.001;
                    let inv = 1.0 / (d2 * d2.sqrt());
                    bodies[i].vx += dt * dx * bodies[j].m * inv;
                    bodies[i].vy += dt * dy * bodies[j].m * inv;
                }
            }
        }
        for body in &mut bodies {
            body.x += dt * body.vx;
            body.y += dt * body.vy;
            energy += 0.5 * body.m * (body.vx * body.vx + body.vy * body.vy);
        }
    }
    energy
}


// ------------------------------------------------------- extended cases
// Same algorithms/arguments as benchmarks/extended_workloads.py.

fn branch_classifier(n: i64) -> i64 {
    let mut total = 0i64;
    let mut state = 12345i64;
    for i in 0..n {
        state = (1103515245 * state + 12345) % 2147483648;
        let x = state % 1000;
        if x < 250 {
            total += x;
        } else if x < 500 {
            total += x * 2;
        } else if x < 750 {
            total -= x / 3;
        } else {
            total += (x % 97) * 5;
        }
        if i % 1000 == 999 {
            total %= 1000000007;
        }
    }
    total
}

fn string_checksum(n: usize) -> i64 {
    let s = b"the quick brown fox jumps over the lazy dog 0123456789; ";
    let mut total = 0i64;
    for i in 0..n {
        let c = s[i % s.len()];
        if matches!(c, b'a' | b'e' | b'i' | b'o' | b'u') {
            total += 10;
        } else if c.is_ascii_digit() {
            total += (c - b'0') as i64;
        } else if c == b' ' {
            total += 1;
        } else {
            total += (c % 7) as i64;
        }
    }
    total
}

fn dict_counter(n: i64) -> i64 {
    use std::collections::HashMap;
    let mut counts: HashMap<i64, i64> = HashMap::new();
    for i in 0..n {
        *counts.entry((i * 37) % 997).or_insert(0) += 1;
    }
    counts.iter().map(|(k, v)| k * v).sum()
}

fn nested_stencil(n: usize) -> f64 {
    let grid: Vec<f64> = (0..n * n)
        .map(|idx| {
            let (i, j) = (idx / n, idx % n);
            ((i * 31 + j * 17) % 89) as f64 / 89.0
        })
        .collect();
    let mut total = 0.0f64;
    for i in 1..n - 1 {
        for j in 1..n - 1 {
            let idx = i * n + j;
            total += (grid[idx - n] + grid[idx + n] + grid[idx - 1]
                + grid[idx + 1] + 4.0 * grid[idx]) / 8.0;
        }
    }
    total
}

fn tree_walk(n: i64, seed: i64) -> i64 {
    if n == 0 {
        seed % 97
    } else {
        tree_walk(n - 1, (seed * 2 + 1) % 1000003)
            + tree_walk(n - 1, (seed * 2 + 2) % 1000003)
            + n
    }
}

fn tree_recursion(n: i64) -> i64 {
    tree_walk(n, 1)
}

fn insertion_sort_search(n: usize) -> i64 {
    let mut xs = vec![0i64; n];
    let mut state = 987654321i64;
    for x in xs.iter_mut() {
        state = (1103515245 * state + 12345) % 2147483648;
        *x = state % 100000;
    }
    for i in 1..n {
        let key = xs[i];
        let mut j = i;
        while j > 0 && xs[j - 1] > key {
            xs[j] = xs[j - 1];
            j -= 1;
        }
        xs[j] = key;
    }
    let mut total = 0i64;
    for probe in 0..100i64 {
        let target = (probe * 997) % 100000;
        let (mut lo, mut hi, mut found) = (0isize, n as isize - 1, -1i64);
        while lo <= hi {
            let mid = (lo + hi) / 2;
            if xs[mid as usize] == target {
                found = mid as i64;
                break;
            } else if xs[mid as usize] < target {
                lo = mid + 1;
            } else {
                hi = mid - 1;
            }
        }
        total += found + xs[(probe as usize) % n];
    }
    total
}

fn matrix_stats(n: usize) -> f64 {
    let a: Vec<f64> = (0..n * n)
        .map(|idx| {
            let (i, j) = (idx / n, idx % n);
            ((i * 17 + j * 29) % 83) as f64 / 83.0
        })
        .collect();
    let mut total = 0.0f64;
    for i in 0..n {
        let row_sum: f64 = a[i * n..(i + 1) * n].iter().sum();
        let col_sum: f64 = (0..n).map(|j| a[j * n + i]).sum();
        total += row_sum * col_sum;
    }
    total
}

fn parse_ints(n: usize) -> i64 {
    let mut s = String::new();
    for i in 0..200 {
        s.push_str(&((i * 37) % 1000 - 500).to_string());
        s.push(',');
    }
    let bytes = s.as_bytes();
    let mut total = 0i64;
    for _ in 0..n {
        let (mut value, mut sign, mut in_number) = (0i64, 1i64, false);
        for &c in bytes {
            if c == b'-' {
                sign = -1;
            } else if c.is_ascii_digit() {
                value = value * 10 + (c - b'0') as i64;
                in_number = true;
            } else if c == b',' && in_number {
                total += sign * value;
                value = 0;
                sign = 1;
                in_number = false;
            }
        }
    }
    total
}

fn dot_generated(n: usize) -> f64 {
    let a: Vec<f64> = (0..n).map(|i| (i % 97) as f64 / 97.0).collect();
    let b: Vec<f64> = (0..n).map(|i| (i % 89) as f64 / 89.0).collect();
    a.iter().zip(b.iter()).map(|(x, y)| x * y).sum()
}

fn series_sum(n: i64) -> i64 {
    (1..=n).sum()
}

// ------------------------------------------------- ctypes shim (cdylib)
//
// Thin C-ABI wrappers so bench.py can also call the hand-written code
// through the same ctypes boundary Copperhead uses. That decomposes
// the gap: handwritten-pure vs handwritten-ctypes is the FFI cost;
// handwritten-ctypes vs Copperhead is pure codegen/semantics cost.

#[no_mangle]
pub extern "C" fn hw_noop(x: i64) -> i64 {
    x + 1
}

#[no_mangle]
pub extern "C" fn hw_fib(n: i64) -> i64 {
    fib(n as u64) as i64
}

#[no_mangle]
pub extern "C" fn hw_collatz(limit: i64) -> i64 {
    collatz(limit as u64) as i64
}

#[no_mangle]
pub extern "C" fn hw_sieve(n: i64) -> i64 {
    sieve(n as usize) as i64
}

#[no_mangle]
pub extern "C" fn hw_mandelbrot(width: i64) -> i64 {
    mandelbrot(width as usize) as i64
}

#[no_mangle]
pub extern "C" fn hw_matmul(n: i64) -> f64 {
    matmul(n as usize)
}

#[no_mangle]
pub extern "C" fn hw_monte_carlo_pi(samples: i64) -> f64 {
    monte_carlo_pi(samples as u64)
}

#[no_mangle]
pub extern "C" fn hw_nbody(steps: i64) -> f64 {
    nbody(steps as usize)
}


#[no_mangle]
pub extern "C" fn hw_branch_classifier(n: i64) -> i64 { branch_classifier(n) }
#[no_mangle]
pub extern "C" fn hw_string_checksum(n: i64) -> i64 { string_checksum(n as usize) }
#[no_mangle]
pub extern "C" fn hw_dict_counter(n: i64) -> i64 { dict_counter(n) }
#[no_mangle]
pub extern "C" fn hw_nested_stencil(n: i64) -> f64 { nested_stencil(n as usize) }
#[no_mangle]
pub extern "C" fn hw_tree_recursion(n: i64) -> i64 { tree_recursion(n) }
#[no_mangle]
pub extern "C" fn hw_insertion_sort_search(n: i64) -> i64 { insertion_sort_search(n as usize) }
#[no_mangle]
pub extern "C" fn hw_matrix_stats(n: i64) -> f64 { matrix_stats(n as usize) }
#[no_mangle]
pub extern "C" fn hw_parse_ints(n: i64) -> i64 { parse_ints(n as usize) }
#[no_mangle]
pub extern "C" fn hw_dot_generated(n: i64) -> f64 { dot_generated(n as usize) }
#[no_mangle]
pub extern "C" fn hw_series_sum(n: i64) -> i64 { series_sum(n) }

// ------------------------------------------------------------- binary
//
// Usage: handwritten [reps]   (default 9)
// Prints one JSON object per line: case, best/median ns, result.
// One untimed warm-up run per case, then `reps` timed runs, best kept.

#[allow(dead_code)] // unused in the cdylib build
fn bench<T: std::fmt::Display>(name: &str, reps: usize, mut f: impl FnMut() -> T) {
    let mut result = f(); // warm-up
    let mut times: Vec<u128> = Vec::with_capacity(reps);
    for _ in 0..reps {
        let t0 = Instant::now();
        result = black_box(f());
        times.push(t0.elapsed().as_nanos());
    }
    times.sort_unstable();
    println!(
        "{{\"case\": \"{}\", \"best_ns\": {}, \"median_ns\": {}, \"result\": \"{}\"}}",
        name,
        times[0],
        times[times.len() / 2],
        result
    );
}

#[allow(dead_code)] // unused in the cdylib build
fn main() {
    let reps: usize = std::env::args()
        .nth(1)
        .and_then(|s| s.parse().ok())
        .unwrap_or(9);
    let only = std::env::args().nth(2);
    let want = |name: &str| only.as_deref().map_or(true, |o| o == name);
    // Same order and arguments as benchmarks/showcase.py CASES.
    if want("nbody") {
        bench("nbody", reps, || nbody(black_box(20_000)));
    }
    if want("matmul") {
        bench("matmul", reps, || matmul(black_box(90)));
    }
    if want("monte_carlo_pi") {
        bench("monte_carlo_pi", reps, || monte_carlo_pi(black_box(2_000_000)));
    }
    if want("mandelbrot") {
        bench("mandelbrot", reps, || mandelbrot(black_box(400)));
    }
    if want("collatz") {
        bench("collatz", reps, || collatz(black_box(300_000)));
    }
    if want("sieve") {
        bench("sieve", reps, || sieve(black_box(5_000_000)));
    }
    if want("fib") {
        bench("fib", reps, || fib(black_box(30)));
    }
    if want("branch_classifier") {
        bench("branch_classifier", reps, || branch_classifier(black_box(2_000_000)));
    }
    if want("string_checksum") {
        bench("string_checksum", reps, || string_checksum(black_box(2_000_000)));
    }
    if want("dict_counter") {
        bench("dict_counter", reps, || dict_counter(black_box(500_000)));
    }
    if want("nested_stencil") {
        bench("nested_stencil", reps, || nested_stencil(black_box(220)));
    }
    if want("tree_recursion") {
        bench("tree_recursion", reps, || tree_recursion(black_box(22)));
    }
    if want("insertion_sort_search") {
        bench("insertion_sort_search", reps, || insertion_sort_search(black_box(4_000)));
    }
    if want("matrix_stats") {
        bench("matrix_stats", reps, || matrix_stats(black_box(260)));
    }
    if want("parse_ints") {
        bench("parse_ints", reps, || parse_ints(black_box(3_000)));
    }
    if want("dot_generated") {
        bench("dot_generated", reps, || dot_generated(black_box(200_000)));
    }
    if want("series_sum") {
        bench("series_sum", reps, || series_sum(black_box(10_000_000)));
    }
}
