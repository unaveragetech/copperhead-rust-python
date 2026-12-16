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
}
