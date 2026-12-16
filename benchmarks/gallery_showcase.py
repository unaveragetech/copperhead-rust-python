"""Copperhead comparison gallery: four heavy animations, CPython vs @cp.jit.

Each animation is ONE Python function `fn(state, t)` returning a flat
list[float]: the next simulation state followed by W*H shade values in
[0, 1]. The exact same function runs in CPython and under `@cp.jit`;
sampled frames are verified equal. Animations:

  galaxy      650-body pairwise gravity swirl with decaying trails
  raytrace    5 spheres, moving light + orbiting camera, shadows, reflection
  plasma      domain-warped wave interference field, per pixel
  grayscott   Gray-Scott reaction-diffusion, 14 solver steps per frame

Run:  python benchmarks/gallery_showcase.py
Outputs:
  docs/gallery.html               index of all comparisons (+ Mandelbrot)
  docs/compare-<name>.html        race viewer with code-execution trace
  docs/assets/<name>-race.gif     side-by-side race at true relative rates
  benchmarks/gallery-results.json measured fps for both sides
  SHOWCASE.md gallery section between GALLERY markers; gallery links
  ensured in README.md, docs/viewer.html, docs/realtime.html

Code-trace honesty note: the viewer highlight is NOT a live debugger.
Frame progress on each side comes from the measured ms/frame; the split
of a frame into phases (setup / inner loop / shading) is proportional to
each phase's analytic work-unit count, shown on the page. Highlight
position within a phase interpolates across that phase's source lines.
"""
import base64
import html as htmlmod
import inspect
import io
import json
import math
import os
import platform
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import copperhead as cp
from PIL import Image, ImageDraw, ImageFont

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ANIM_FRAMES = 72


# ============================================================ 1. galaxy
GAL_N, GAL_W, GAL_H = 1100, 176, 132


def galaxy_frame(state, t):
    """1100-body pairwise gravity. state = [x,y,vx,vy]*N + trail[W*H]."""
    n = 1100
    w = 176
    h = 132
    xs = [0.0] * n
    ys = [0.0] * n
    vxs = [0.0] * n
    vys = [0.0] * n
    for i in range(n):
        xs[i] = state[i * 4]
        ys[i] = state[i * 4 + 1]
        vxs[i] = state[i * 4 + 2]
        vys[i] = state[i * 4 + 3]
    trail = [0.0] * (w * h)
    for i in range(w * h):
        trail[i] = state[n * 4 + i] * 0.88
    dt = 0.55
    for i in range(n):
        ax = 0.0
        ay = 0.0
        xi = xs[i]
        yi = ys[i]
        for j in range(n):
            dx = xs[j] - xi
            dy = ys[j] - yi
            d2 = dx * dx + dy * dy + 9.0
            inv = 1.0 / (d2 * math.sqrt(d2))
            ax += dx * inv
            ay += dy * inv
        # central mass keeps the disc bound and swirling
        dc2 = xi * xi + yi * yi + 60.0
        invc = 480.0 / (dc2 * math.sqrt(dc2))
        ax -= xi * invc
        ay -= yi * invc
        vxs[i] += ax * dt * 0.5
        vys[i] += ay * dt * 0.5
    for i in range(n):
        xs[i] += vxs[i] * dt
        ys[i] += vys[i] * dt
        px = int(xs[i] + w * 0.5)
        py = int(ys[i] + h * 0.5)
        for oy in range(-1, 2):
            for ox in range(-1, 2):
                qx = px + ox
                qy = py + oy
                if qx >= 0 and qx < w and qy >= 0 and qy < h:
                    add = 0.28
                    if ox != 0 or oy != 0:
                        add = 0.10
                    v = trail[qy * w + qx] + add
                    if v > 1.0:
                        v = 1.0
                    trail[qy * w + qx] = v
    out = [0.0] * (n * 4 + w * h + w * h)
    for i in range(n):
        out[i * 4] = xs[i]
        out[i * 4 + 1] = ys[i]
        out[i * 4 + 2] = vxs[i]
        out[i * 4 + 3] = vys[i]
    for i in range(w * h):
        out[n * 4 + i] = trail[i]
        s = trail[i] / (trail[i] + 0.30)
        if s > 1.0:
            s = 1.0
        out[n * 4 + w * h + i] = s
    return out


def galaxy_init():
    state = []
    seed = 1234567
    for i in range(GAL_N):
        seed = (seed * 1103515245 + 12345) % 2147483648
        r1 = seed / 2147483648.0
        seed = (seed * 1103515245 + 12345) % 2147483648
        r2 = seed / 2147483648.0
        ang = r1 * 6.283185307
        rad = 6.0 + 40.0 * math.sqrt(r2)
        x = math.cos(ang) * rad * 1.35
        y = math.sin(ang) * rad * 0.72
        speed = 17.0 / math.sqrt(rad + 6.0)
        state += [x, y, -math.sin(ang) * speed * 1.35, math.cos(ang) * speed * 0.72]
    return state + [0.0] * (GAL_W * GAL_H)


# ============================================================ 2. raytrace
RAY_W, RAY_H = 224, 168


def raytrace_frame(state, t):
    """5 spheres, orbiting camera + light, shadows, one reflection bounce.
    state is a dummy [0.0]; returns [0.0] + shades."""
    w = 224
    h = 168
    out = [0.0] * (1 + w * h)
    # sphere centres / radii / albedos (fixed scene, camera+light move)
    sx = [-1.35, 0.0, 1.35, -0.65, 0.75]
    sy = [-0.25, 0.15, -0.2, 0.75, 0.85]
    sz = [0.0, -0.7, 0.1, -1.6, -1.9]
    sr = [0.72, 0.85, 0.66, 0.5, 0.55]
    sa = [0.95, 0.75, 0.85, 0.65, 0.9]
    cam_a = t * 0.22
    cam_x = math.sin(cam_a) * 1.1
    cam_y = 0.55 + 0.3 * math.sin(t * 0.31)
    cam_z = 4.6
    lx = math.sin(t * 0.53) * 3.2
    ly = 2.4 + math.sin(t * 0.41) * 0.8
    lz = 2.6
    for py in range(h):
        v = (py / h - 0.5) * 1.5
        for px in range(w):
            u = (px / w - 0.5) * 2.0
            dx = u
            dy = -v
            dz = -1.7
            dl = math.sqrt(dx * dx + dy * dy + dz * dz)
            dx /= dl
            dy /= dl
            dz /= dl
            ox = cam_x
            oy = cam_y
            oz = cam_z
            shade = 0.04 + 0.10 * (1.0 - py / h)
            gain = 1.0
            bounce = 0
            while bounce < 3:
                best_t = 1e9
                best = -1
                for s in range(5):
                    cx = sx[s] - ox
                    cy = sy[s] - oy
                    cz = sz[s] - oz
                    b = cx * dx + cy * dy + cz * dz
                    c = cx * cx + cy * cy + cz * cz - sr[s] * sr[s]
                    disc = b * b - c
                    if disc > 0.0:
                        tt = b - math.sqrt(disc)
                        if tt > 0.001 and tt < best_t:
                            best_t = tt
                            best = s
                if best < 0:
                    shade += gain * (0.05 + 0.16 * max(0.0, dy))
                    bounce = 3
                else:
                    hx = ox + dx * best_t
                    hy = oy + dy * best_t
                    hz = oz + dz * best_t
                    nx = (hx - sx[best]) / sr[best]
                    ny = (hy - sy[best]) / sr[best]
                    nz = (hz - sz[best]) / sr[best]
                    tx = lx - hx
                    ty = ly - hy
                    tz = lz - hz
                    tl = math.sqrt(tx * tx + ty * ty + tz * tz)
                    tx /= tl
                    ty /= tl
                    tz /= tl
                    diff = nx * tx + ny * ty + nz * tz
                    if diff < 0.0:
                        diff = 0.0
                    # shadow ray toward the light
                    shadow = 1.0
                    for s in range(5):
                        if s != best:
                            cx = sx[s] - hx
                            cy = sy[s] - hy
                            cz = sz[s] - hz
                            b = cx * tx + cy * ty + cz * tz
                            c = cx * cx + cy * cy + cz * cz - sr[s] * sr[s]
                            if b > 0.0 and b * b - c > 0.0:
                                if b - math.sqrt(b * b - c) < tl:
                                    shadow = 0.22
                    spec = diff * diff * diff * diff * diff * diff
                    shade += gain * sa[best] * (0.10 + 0.72 * diff * shadow + 0.55 * spec)
                    # reflect for the next bounce
                    dn = dx * nx + dy * ny + dz * nz
                    dx = dx - 2.0 * dn * nx
                    dy = dy - 2.0 * dn * ny
                    dz = dz - 2.0 * dn * nz
                    ox = hx + nx * 0.002
                    oy = hy + ny * 0.002
                    oz = hz + nz * 0.002
                    gain *= 0.38
                    bounce += 1
            if shade > 1.0:
                shade = 1.0
            out[1 + py * w + px] = shade
    return out


# ============================================================ 3. plasma
PLA_W, PLA_H = 208, 156


def plasma_frame(state, t):
    """Caustics fold field: iterated domain folding + wave interference.
    state is a dummy [0.0]; returns [0.0] + shades."""
    w = 208
    h = 156
    out = [0.0] * (1 + w * h)
    for py in range(h):
        y0 = (py / h - 0.5) * 6.0
        for px in range(w):
            x0 = (px / w - 0.5) * 8.0
            x = x0 + 0.4 * math.sin(y0 * 1.2 + t * 0.8)
            y = y0 + 0.4 * math.cos(x0 * 1.1 - t * 0.6)
            acc = 0.0
            k = 0
            while k < 9:
                # kaleidoscope fold: reflect, invert, shift (caustics)
                if x < 0.0:
                    x = -x
                if y < 0.0:
                    y = -y
                d = x * x + y * y + 0.35
                x = x / d - 0.82 + 0.06 * math.sin(t * 0.7 + k * 0.9)
                y = y / d - 0.64 + 0.06 * math.cos(t * 0.5 + k * 1.1)
                acc += 1.0 / (1.0 + 26.0 * (x * x + y * y))
                k += 1
            wave = math.sin(x0 * 2.3 + t * 1.7) + math.sin(y0 * 2.9 - t * 1.3)
            wave += math.sin((x0 + y0) * 1.7 + t * 1.1)
            shade = acc * 0.23 + 0.14 + 0.07 * wave
            if shade > 1.0:
                shade = 1.0
            if shade < 0.0:
                shade = 0.0
            out[1 + py * w + px] = shade
    return out


# ============================================================ 4. Gray-Scott
GS_W, GS_H, GS_STEPS = 144, 108, 14


def grayscott_step(uv, feed, kill):
    """One Gray-Scott solver step. uv = u[W*H] + v[W*H]."""
    w = 144
    h = 108
    n = w * h
    out = [0.0] * (n + n)
    for y in range(h):
        ym = y - 1
        if ym < 0:
            ym = h - 1
        yp = y + 1
        if yp >= h:
            yp = 0
        for x in range(w):
            xm = x - 1
            if xm < 0:
                xm = w - 1
            xp = x + 1
            if xp >= w:
                xp = 0
            i = y * w + x
            lap_u = uv[ym * w + x] + uv[yp * w + x] + uv[y * w + xm] + uv[y * w + xp] - 4.0 * uv[i]
            lap_v = uv[n + ym * w + x] + uv[n + yp * w + x] + uv[n + y * w + xm] + uv[n + y * w + xp] - 4.0 * uv[n + i]
            react = uv[i] * uv[n + i] * uv[n + i]
            out[i] = uv[i] + 0.16 * lap_u - react + feed * (1.0 - uv[i])
            out[n + i] = uv[n + i] + 0.08 * lap_v + react - (feed + kill) * uv[n + i]
    return out


def grayscott_frame(state, t):
    """Gray-Scott reaction-diffusion, 14 solver steps per frame.
    state = u[W*H] + v[W*H]; returns state + shades."""
    n = 144 * 108
    uv = [0.0] * (n + n)
    for i in range(n + n):
        uv[i] = state[i]
    for step in range(14):
        uv = grayscott_step(uv, 0.0545, 0.062)
    out = [0.0] * (n + n + n)
    for i in range(n):
        out[i] = uv[i]
        out[n + i] = uv[n + i]
        s = uv[n + i] * 2.6
        if s > 1.0:
            s = 1.0
        if s < 0.0:
            s = 0.0
        out[n + n + i] = s
    return out


def grayscott_init():
    n = GS_W * GS_H
    u = [1.0] * n
    v = [0.0] * n
    seed = 987654321
    for blob in range(26):
        seed = (seed * 1103515245 + 12345) % 2147483648
        cx = seed % GS_W
        seed = (seed * 1103515245 + 12345) % 2147483648
        cy = seed % GS_H
        seed = (seed * 1103515245 + 12345) % 2147483648
        r = 3 + seed % 6
        for y in range(cy - r, cy + r + 1):
            for x in range(cx - r, cx + r + 1):
                if (x - cx) * (x - cx) + (y - cy) * (y - cy) <= r * r:
                    i = (y % GS_H) * GS_W + (x % GS_W)
                    u[i] = 0.5
                    v[i] = 0.5
    return u + v

# ============================================================ palettes
PALETTES = {
    "galaxy": [(0.0, (3, 4, 14)), (0.25, (16, 24, 64)), (0.5, (90, 52, 110)),
               (0.72, (184, 96, 44)), (0.9, (240, 170, 80)), (1.0, (255, 248, 225))],
    "raytrace": [(0.0, (4, 8, 18)), (0.3, (8, 52, 74)), (0.55, (10, 120, 130)),
                 (0.75, (70, 180, 150)), (0.9, (240, 156, 72)), (1.0, (255, 244, 214))],
    "plasma": [(0.0, (8, 2, 24)), (0.3, (52, 12, 96)), (0.55, (150, 40, 130)),
               (0.75, (230, 110, 60)), (0.9, (250, 200, 90)), (1.0, (255, 250, 230))],
    "grayscott": [(0.0, (4, 14, 8)), (0.3, (8, 60, 44)), (0.55, (20, 140, 90)),
                  (0.75, (140, 200, 90)), (0.9, (240, 180, 70)), (1.0, (255, 248, 220))],
}


def make_lut(stops):
    lut = []
    for i in range(1024):
        v = (i / 1023) ** 1.25
        rgb = stops[-1][1]
        for (p0, c0), (p1, c1) in zip(stops, stops[1:]):
            if v <= p1:
                f = 0.0 if p1 == p0 else (v - p0) / (p1 - p0)
                rgb = tuple(int(c0[k] + (c1[k] - c0[k]) * f) for k in range(3))
                break
        lut.append(rgb)
    return lut


def font(size, bold=False):
    name = ("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf" if bold
            else "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf")
    return ImageFont.truetype(name, size) if os.path.exists(name) else ImageFont.load_default()


# ============================================================ config
# phases: (label, first-line marker, last-line marker, analytic work units)
ANIMS = [
    {
        "name": "galaxy", "title": "Galaxy — 1,100-body gravity",
        "blurb": "Every star pulls on every other star: 1.21M pairwise gravity "
                 "interactions per frame, plus decaying light trails.",
        "fn": galaxy_frame, "init": galaxy_init, "w": GAL_W, "h": GAL_H,
        "dt": 0.05, "warmup": 40, "unit": "gravity interactions",
        "units": GAL_N * GAL_N,
        "vars": [["t", "t.toFixed(2)"], ["bodies", "1100"],
                 ["pairs / frame", "'1,210,000'"]],
        "phases": [
            ("unpack state", "for i in range(n):", "vys[i] = state[i * 4 + 3]", GAL_N),
            ("decay trails", "trail = [0.0]", "trail[i] = state[n * 4 + i] * 0.88", GAL_W * GAL_H),
            ("pairwise gravity O(N²)", "for i in range(n):\n        ax", "vys[i] += ay * dt * 0.5", GAL_N * GAL_N),
            ("integrate + splat", "xs[i] += vxs[i] * dt", "trail[qy * w + qx] = v", GAL_N),
            ("pack state + shades", "out = [0.0]", "return out", GAL_N * 4 + 2 * GAL_W * GAL_H),
        ],
    },
    {
        "name": "raytrace", "title": "Raytracer — spheres, shadows, reflections",
        "blurb": "224×168 rays per frame, 5 spheres, shadow ray per hit, up to "
                 "3 reflection bounces, orbiting camera and light.",
        "fn": raytrace_frame, "init": lambda: [0.0], "w": RAY_W, "h": RAY_H,
        "dt": 0.05, "warmup": 5, "unit": "rays traced",
        "units": RAY_W * RAY_H * 4,
        "vars": [["t", "t.toFixed(2)"], ["camera angle", "(t*0.22).toFixed(2)+' rad'"],
                 ["light x", "(Math.sin(t*0.53)*3.2).toFixed(2)"]],
        "phases": [
            ("scene + camera setup", "sx = [", "lz = 2.6", 40),
            ("ray generation", "for py in range(h):", "oz = cam_z", RAY_W * RAY_H),
            ("sphere intersection ×3 bounces", "best_t = 1e9", "best = s", RAY_W * RAY_H * 15),
            ("shading + shadow ray", "hx = ox + dx * best_t", "spec = diff", RAY_W * RAY_H * 8),
            ("reflect + pack pixel", "dn = dx * nx", "out[1 + py * w + px] = shade", RAY_W * RAY_H * 2),
        ],
    },
    {
        "name": "plasma", "title": "Caustics — iterated domain folding",
        "blurb": "208×156 pixels, each folded through a kaleidoscope caustics "
                 "iteration 9 times, plus travelling wave interference.",
        "fn": plasma_frame, "init": lambda: [0.0], "w": PLA_W, "h": PLA_H,
        "dt": 0.05, "warmup": 5, "unit": "fold iterations",
        "units": PLA_W * PLA_H * 9,
        "vars": [["t", "t.toFixed(2)"], ["pixels", "'32,448'"],
                 ["folds / pixel", "9"]],
        "phases": [
            ("warp coordinates", "for py in range(h):", "acc = 0.0", PLA_W * PLA_H * 2),
            ("caustics fold ×9", "while k < 9:", "k += 1", PLA_W * PLA_H * 9),
            ("waves + shade", "wave = math.sin", "out[1 + py * w + px] = shade", PLA_W * PLA_H * 3),
        ],
    },
    {
        "name": "grayscott", "title": "Reaction–diffusion — Gray–Scott",
        "blurb": "144×108 chemical grid, 14 solver steps per frame: two "
                 "diffusing species reacting into living coral patterns.",
        "fn": grayscott_frame, "init": grayscott_init, "w": GS_W, "h": GS_H,
        "dt": 0.05, "warmup": 220, "unit": "cell updates",
        "units": GS_W * GS_H * GS_STEPS,
        "extra_src": "grayscott_step",
        "vars": [["solver steps / frame", "14"], ["feed", "0.0545"], ["kill", "0.062"]],
        "phases": [
            ("copy state", "uv = [0.0]", "uv[i] = state[i]", GS_W * GS_H * 2),
            ("14 solver steps (Laplacian + reaction)", "for step in range(14):",
             "out[n + i] = uv[n + i]", GS_W * GS_H * GS_STEPS),
            ("pack state + shades", "out = [0.0] * (n + n + n)", "return out", GS_W * GS_H * 3),
        ],
    },
]


def source_of(cfg):
    parts = []
    if cfg.get("extra_src"):
        parts.append(inspect.getsource(globals()[cfg["extra_src"]]).rstrip())
    parts.append(inspect.getsource(cfg["fn"]).rstrip())
    return "\n\n\n".join(parts)


def resolve_phases(cfg, src):
    lines = src.split("\n")
    phases = []
    for label, start_marker, end_marker, units in cfg["phases"]:
        start = next(i for i, ln in enumerate(lines) if start_marker.split("\n")[0] in ln)
        if "\n" in start_marker:  # disambiguate repeated markers by next line
            nxt = start_marker.split("\n")[1].strip()
            start = next(i for i, ln in enumerate(lines)
                         if start_marker.split("\n")[0] in ln
                         and i + 1 < len(lines) and nxt in lines[i + 1])
        end = next(i for i in range(start, len(lines)) if end_marker in lines[i])
        phases.append({"label": label, "start": start, "end": end, "units": units})
    total = sum(p["units"] for p in phases)
    acc = 0.0
    for p in phases:
        p["from"] = acc
        acc += p["units"] / total
        p["to"] = acc
    return phases


# ============================================================ measure
def run_anim(cfg):
    fn, shades_n = cfg["fn"], cfg["w"] * cfg["h"]
    jitted = cp.jit(fn)
    state = cfg["init"]()
    t0 = time.perf_counter()
    out = jitted(state, 0.0)
    compile_s = time.perf_counter() - t0
    state = out[:-shades_n]
    for i in range(cfg["warmup"]):
        out = jitted(state, (i + 1) * cfg["dt"])
        state = out[:-shades_n]
    base = cfg["warmup"]
    # Copperhead timing: 90 sequential frames
    st, jit_ms = list(state), []
    for i in range(90):
        t0 = time.perf_counter()
        out = jitted(st, (base + i) * cfg["dt"])
        jit_ms.append((time.perf_counter() - t0) * 1000)
        st = out[:-shades_n]
    # CPython timing: 20 sequential frames from the same state
    stp, py_ms = list(state), []
    for i in range(20):
        t0 = time.perf_counter()
        outp = fn(stp, (base + i) * cfg["dt"])
        py_ms.append((time.perf_counter() - t0) * 1000)
        stp = outp[:-shades_n]
    # exact-equality check on sampled frames from identical state
    exact = True
    for i in (0, 3, 7):
        exact = exact and (jitted(list(state), (base + i) * cfg["dt"])
                           == fn(list(state), (base + i) * cfg["dt"]))
    assert exact, f"{cfg['name']}: frame mismatch CPython vs JIT"
    py_avg = sum(py_ms) / len(py_ms)
    jit_avg = sum(jit_ms) / len(jit_ms)
    stats = {
        "name": cfg["name"], "title": cfg["title"], "blurb": cfg["blurb"],
        "width": cfg["w"], "height": cfg["h"], "dt": cfg["dt"],
        "py_ms": py_avg, "jit_ms": jit_avg,
        "py_fps": 1000.0 / py_avg, "jit_fps": 1000.0 / jit_avg,
        "speedup": py_avg / jit_avg, "compile_s": compile_s,
        "py_frames_measured": len(py_ms), "jit_frames_measured": len(jit_ms),
        "unit": cfg["unit"], "units_per_frame": cfg["units"],
        "python": platform.python_version(), "exact": exact,
    }
    # animation frames via JIT from the warmed state
    lut = make_lut(PALETTES[cfg["name"]])
    frames, st = [], list(state)
    for i in range(ANIM_FRAMES):
        out = jitted(st, (base + i) * cfg["dt"])
        st = out[:-shades_n]
        img = Image.new("RGB", (cfg["w"], cfg["h"]))
        img.putdata([lut[min(1023, max(0, int(v * 1024)))] for v in out[-shades_n:]])
        frames.append(img)
    return stats, frames


# ============================================================ outputs
def make_gif(cfg, frames, stats, path):
    seconds, gif_fps = 6, 10
    panel_w = 308
    panel_h = int(panel_w * cfg["h"] / cfg["w"])
    head, foot = 64, 46
    canvas_w, canvas_h = panel_w * 2 + 24, head + panel_h + foot
    bg, copper, cream, dim = (10, 10, 16), (240, 156, 72), (255, 244, 214), (150, 150, 165)
    scaled = [f.resize((panel_w, panel_h), Image.NEAREST) for f in frames]
    out = []
    for i in range(seconds * gif_fps):
        elapsed = i / gif_fps
        py_done = int(elapsed * stats["py_fps"])
        jit_done = int(elapsed * stats["jit_fps"])
        img = Image.new("RGB", (canvas_w, canvas_h), bg)
        d = ImageDraw.Draw(img)
        d.text((16, 10), "Same Python function, computed live.",
               font=font(21, True), fill=cream)
        d.text((16, 38), cfg["title"], font=font(15), fill=dim)
        for x, label, done, fps, col in [
            (8, "CPython", py_done, stats["py_fps"], dim),
            (panel_w + 16, "Copperhead  @cp.jit", jit_done, stats["jit_fps"], copper),
        ]:
            img.paste(scaled[done % len(scaled)], (x, head))
            d.rectangle([x, head, x + panel_w - 1, head + panel_h - 1], outline=col, width=2)
            d.rectangle([x, head, x + 300, head + 30], fill=(0, 0, 0))
            d.text((x + 8, head + 5), f"{label}   {fps:.1f} fps", font=font(17, True), fill=col)
            d.text((x + 8, head + panel_h + 10),
                   f"frame {done}   ·   {elapsed:.1f}s elapsed",
                   font=font(17, True), fill=cream)
        label = f"{stats['speedup']:.0f}x faster"
        tw = d.textlength(label, font=font(24, True))
        d.text((canvas_w - tw - 14, 30), label, font=font(24, True), fill=copper)
        out.append(img.quantize(colors=96, method=Image.MEDIANCUT))
    out[0].save(path, save_all=True, append_images=out[1:],
                duration=int(1000 / gif_fps), loop=0, optimize=True)
    return os.path.getsize(path)


VIEWER_TEMPLATE = """<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Copperhead — __TITLE__</title>
<style>
 body{background:#0a0a10;color:#fff4d6;font-family:system-ui,sans-serif;margin:0;padding:24px;text-align:center}
 h1{margin:.2em 0}.sub{color:#9696a5;max-width:820px;margin:0 auto 18px;line-height:1.5}
 .race{display:flex;gap:16px;justify-content:center;flex-wrap:wrap}
 .panel{background:#12121c;border:1px solid #2a2a3a;border-radius:12px;padding:12px}
 .panel h2{margin:4px 0 8px;font-size:18px}.copper{color:#f09c48}.dim{color:#9696a5}
 canvas{width:min(44vw,480px);height:auto;image-rendering:pixelated;border-radius:6px;background:#000}
 .count{font-variant-numeric:tabular-nums;font-weight:700;margin-top:8px;line-height:1.55}
 .phase{font-weight:400;color:#9696a5;font-size:13px}
 button{background:#f09c48;border:0;border-radius:8px;padding:10px 18px;font-weight:700;cursor:pointer;margin:14px 6px}
 button.ghost{background:#22222f;color:#fff4d6}
 .code{text-align:left;max-width:920px;margin:18px auto;background:#12121c;border:1px solid #2a2a3a;
     border-radius:12px;padding:14px 0;overflow:auto;font:13px/1.5 ui-monospace,monospace;color:#e8e4d8}
 .code div{padding:0 18px;white-space:pre}
 .code div.py{background:rgba(122,162,247,.20)}
 .code div.jit{background:rgba(240,156,72,.22)}
 .code div.both{background:linear-gradient(90deg,rgba(122,162,247,.25),rgba(240,156,72,.30))}
 .legend span{padding:2px 10px;border-radius:6px;margin:0 4px}
 a{color:#f09c48}
</style></head><body>
<h1>🐍 __TITLE__</h1>
<p class="sub">__BLURB__ One Python function, run unchanged in CPython (left) and
under <code>@cp.jit</code> (right). Frames were computed by that function and verified
exactly equal on both sides; playback advances each panel at its measured rate.</p>
<div class="race">
 <div class="panel"><h2 class="dim">CPython · <span id="pyfps"></span> fps</h2>
  <canvas id="py" width="__CW__" height="__CH__"></canvas><div class="count" id="pyc"></div></div>
 <div class="panel"><h2 class="copper">Copperhead @cp.jit · <span id="jitfps"></span> fps</h2>
  <canvas id="jit" width="__CW__" height="__CH__"></canvas><div class="count" id="jitc"></div></div>
</div>
<button id="play">⏸ Pause</button>
<button id="mode" class="ghost">Mode: true proportion</button>
<p class="sub" id="verdict"></p>
<h2>Code execution trace</h2>
<p class="sub legend"><span style="background:rgba(122,162,247,.25)">CPython is here</span>
<span style="background:rgba(240,156,72,.30)">Copperhead is here</span></p>
<p class="sub">Honest mechanics: this is not a live debugger. Each side's position in the
frame comes from its measured ms/frame; the frame is split into phases in proportion to
each phase's analytic work-unit count (listed under the code), and the highlight
interpolates across that phase's lines. CPython crawls through the inner loop;
Copperhead cycles the whole program many times per second.</p>
<div class="code" id="code"></div>
<p class="sub" id="phases"></p>
<p class="sub"><a href="gallery.html">← Comparison gallery</a> ·
<a href="realtime.html">Mandelbrot race</a> · <a href="viewer.html">Execution viewer</a> ·
<a href="https://github.com/unaveragetech/copperhead-rust-python/blob/main/SHOWCASE.md">Showcase</a> ·
<a href="https://pypi.org/project/copperhead-rust-python/">PyPI</a></p>
<script>
const S=__STATS__, PHASES=__PHASES__, VARS=__VARS__, COLS=__COLS__, N=__N__;
const FW=S.width, FH=S.height;
const sheet=new Image(); sheet.src="data:image/jpeg;base64,__B64__";
const codeEl=document.getElementById('code');
__CODE_LINES__.forEach(ln=>{const d=document.createElement('div');
 d.textContent=ln||' ';codeEl.appendChild(d);});
const lineEls=[...codeEl.children];
document.getElementById('pyfps').textContent=S.py_fps.toFixed(1);
document.getElementById('jitfps').textContent=S.jit_fps.toFixed(0);
document.getElementById('verdict').innerHTML=
 `<b style="color:#f09c48">${S.speedup.toFixed(0)}× faster</b> — CPython ${S.py_ms.toFixed(0)} ms/frame vs `+
 `Copperhead ${S.jit_ms.toFixed(1)} ms/frame, measured over ${S.py_frames_measured} / ${S.jit_frames_measured} frames `+
 `(Python ${S.python}). Sampled frames verified exactly equal.`;
document.getElementById('phases').textContent='Phases by work units: '+
 PHASES.map(p=>`${p.label} (${p.units.toLocaleString()})`).join(' · ');
let playing=true, synced=false, start=performance.now(), pausedAt=0;
const py=document.getElementById('py').getContext('2d'),
      jit=document.getElementById('jit').getContext('2d');
function draw(ctx,frame){const i=((frame%N)+N)%N;
 ctx.imageSmoothingEnabled=false;
 ctx.drawImage(sheet,(i%COLS)*FW,Math.floor(i/COLS)*FH,FW,FH,0,0,__CW__,__CH__);}
function phaseAt(frac){for(const p of PHASES){if(frac<p.to)return p;}return PHASES[PHASES.length-1];}
function lineAt(frac){const p=phaseAt(frac);
 const sub=(frac-p.from)/Math.max(1e-9,(p.to-p.from));
 return {line:Math.min(p.end,p.start+Math.floor(sub*(p.end-p.start+1))),phase:p};}
function fmt(n){return Math.floor(n).toLocaleString();}
function readout(el,framesFloat,el_s){
 const frame=Math.floor(framesFloat), frac=framesFloat-frame;
 const {phase}=lineAt(frac), t=frame*S.dt;
 const vars=VARS.map(([k,expr])=>`${k}=${eval(expr)}`).join(' · ');
 el.innerHTML=`frame ${frame} · ${el_s.toFixed(1)}s · ${fmt(framesFloat*S.units_per_frame)} ${S.unit}<br>`+
  `<span class="phase">▶ ${phase.label} · ${vars}</span>`;
 return frac;}
function tick(now){
 const el=(playing?now-pausedAt:start)/1000;
 const pyF=el*(synced?S.jit_fps:S.py_fps), jitF=el*S.jit_fps;
 if(sheet.complete){draw(py,Math.floor(pyF));draw(jit,Math.floor(jitF));}
 const pyFrac=readout(document.getElementById('pyc'),pyF,el);
 const jitFrac=readout(document.getElementById('jitc'),jitF,el);
 const pyLine=lineAt(pyFrac).line, jitLine=lineAt(jitFrac).line;
 lineEls.forEach((d,i)=>{d.className=i===pyLine&&i===jitLine?'both':
   i===pyLine?'py':i===jitLine?'jit':'';});
 requestAnimationFrame(tick);}
requestAnimationFrame(tick);
document.getElementById('play').onclick=e=>{playing=!playing;
 if(playing){pausedAt+=performance.now()-start;}else{start=performance.now()-pausedAt;}
 e.target.textContent=playing?'⏸ Pause':'▶ Play';};
document.getElementById('mode').onclick=e=>{synced=!synced;
 e.target.textContent='Mode: '+(synced?'synced (both at JIT rate)':'true proportion');};
</script></body></html>
"""


def make_viewer(cfg, frames, stats, path):
    cols = 9
    rows = (len(frames) + cols - 1) // cols
    sheet = Image.new("RGB", (cols * cfg["w"], rows * cfg["h"]))
    for i, f in enumerate(frames):
        sheet.paste(f, ((i % cols) * cfg["w"], (i // cols) * cfg["h"]))
    buf = io.BytesIO()
    sheet.save(buf, "JPEG", quality=84)
    src = source_of(cfg)
    phases = resolve_phases(cfg, src)
    cw = 440
    ch = int(cw * cfg["h"] / cfg["w"])
    html = (VIEWER_TEMPLATE
            .replace("__TITLE__", htmlmod.escape(cfg["title"]))
            .replace("__BLURB__", htmlmod.escape(cfg["blurb"]))
            .replace("__B64__", base64.b64encode(buf.getvalue()).decode())
            .replace("__STATS__", json.dumps(stats))
            .replace("__PHASES__", json.dumps(phases))
            .replace("__VARS__", json.dumps(cfg["vars"]))
            .replace("__CODE_LINES__", json.dumps(src.split("\n")))
            .replace("__COLS__", str(cols)).replace("__N__", str(len(frames)))
            .replace("__CW__", str(cw)).replace("__CH__", str(ch)))
    with open(path, "w") as fh:
        fh.write(html)
    return os.path.getsize(path)


GALLERY_TEMPLATE = """<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Copperhead — comparison gallery</title>
<style>
 body{background:#0a0a10;color:#fff4d6;font-family:system-ui,sans-serif;margin:0;padding:24px;text-align:center}
 h1{margin:.2em 0}.sub{color:#9696a5;max-width:820px;margin:0 auto 22px;line-height:1.5}
 .grid{display:flex;gap:18px;justify-content:center;flex-wrap:wrap;max-width:1180px;margin:0 auto}
 .card{background:#12121c;border:1px solid #2a2a3a;border-radius:14px;padding:14px;width:520px;text-align:left}
 .card img{width:100%;border-radius:8px}
 .card h2{margin:10px 0 4px;font-size:19px}
 .card p{color:#9696a5;line-height:1.45;margin:4px 0 10px}
 .badge{display:inline-block;background:#22222f;border-radius:999px;padding:3px 12px;margin-right:6px;
   font-variant-numeric:tabular-nums;font-size:13px}
 .badge.hot{background:#f09c48;color:#1a1005;font-weight:800}
 a{color:#f09c48;text-decoration:none}.card a:hover{text-decoration:underline}
</style></head><body>
<h1>🐍 Copperhead — comparison gallery</h1>
<p class="sub">Five heavy animations, each one Python function computed frame by frame —
unchanged in CPython and under <code>@cp.jit</code>, sampled frames verified exactly equal.
Open one to watch both sides race with a live code-execution trace.</p>
<div class="grid">__CARDS__</div>
<p class="sub" style="margin-top:26px"><a href="viewer.html">Side-by-side execution viewer</a> ·
<a href="https://github.com/unaveragetech/copperhead-rust-python/blob/main/SHOWCASE.md">Showcase</a> ·
<a href="https://pypi.org/project/copperhead-rust-python/">PyPI</a></p>
</body></html>
"""


def make_gallery(all_stats, mandel, path):
    cards = []
    entries = [(s, f"compare-{s['name']}.html", f"assets/{s['name']}-race.gif")
               for s in all_stats]
    entries.append((mandel, "realtime.html", "assets/realtime-race.gif"))
    for s, page, gif in entries:
        cards.append(
            f'<div class="card"><a href="{page}"><img src="{gif}" alt="{htmlmod.escape(s["title"])} race"></a>'
            f'<h2><a href="{page}">{htmlmod.escape(s["title"])}</a></h2>'
            f'<p>{htmlmod.escape(s["blurb"])}</p>'
            f'<span class="badge">CPython {s["py_fps"]:.1f} fps</span>'
            f'<span class="badge">Copperhead {s["jit_fps"]:.0f} fps</span>'
            f'<span class="badge hot">{s["speedup"]:.0f}× faster</span></div>')
    with open(path, "w") as fh:
        fh.write(GALLERY_TEMPLATE.replace("__CARDS__", "\n".join(cards)))
    return os.path.getsize(path)


def update_docs(all_stats, mandel):
    rows = "\n".join(
        f"| [{s['title']}](https://unaveragetech.github.io/copperhead-rust-python/compare-{s['name']}.html) "
        f"| {s['py_ms']:.0f} ms ({s['py_fps']:.1f} fps) | {s['jit_ms']:.1f} ms ({s['jit_fps']:.0f} fps) "
        f"| **{s['speedup']:.0f}×** |"
        for s in all_stats)
    gifs = "\n\n".join(
        f"### {s['title']}\n\n{s['blurb']} "
        f"[▶ Watch with code trace](https://unaveragetech.github.io/copperhead-rust-python/compare-{s['name']}.html)\n\n"
        f"![{s['title']} race](docs/assets/{s['name']}-race.gif)"
        for s in all_stats)
    section = f"""<!-- GALLERY:START -->
## Comparison gallery — five animations, one function each

**[▶ Open the gallery](https://unaveragetech.github.io/copperhead-rust-python/gallery.html)**
— every animation below races CPython against the same function under `@cp.jit`,
with a live code-execution trace showing where each side is in the program.
Sampled frames verified exactly equal; fps measured over
{all_stats[0]['py_frames_measured']} CPython / {all_stats[0]['jit_frames_measured']} Copperhead frames each
(Python {all_stats[0]['python']}).

| Animation | CPython | Copperhead | Speed-up |
|---|---|---|---|
{rows}
| [Mandelbrot zoom](https://unaveragetech.github.io/copperhead-rust-python/realtime.html) | {mandel['py_ms']:.0f} ms ({mandel['py_fps']:.1f} fps) | {mandel['jit_ms']:.1f} ms ({mandel['jit_fps']:.0f} fps) | **{mandel['speedup']:.0f}×** |

{gifs}

Regenerate everything with `python benchmarks/gallery_showcase.py`.
<!-- GALLERY:END -->"""
    showcase = os.path.join(ROOT, "SHOWCASE.md")
    text = open(showcase).read()
    if "<!-- GALLERY:START -->" in text:
        pre, rest = text.split("<!-- GALLERY:START -->", 1)
        _, post = rest.split("<!-- GALLERY:END -->", 1)
        text = pre + section + post
    else:
        text = text.rstrip() + "\n\n" + section + "\n"
    open(showcase, "w").write(text)

    def ensure(path, needle, insert_after, addition):
        t = open(path).read()
        if needle not in t and insert_after in t:
            open(path, "w").write(t.replace(insert_after, insert_after + addition, 1))

    ensure(os.path.join(ROOT, "README.md"), "gallery.html",
           "**[▶ Watch the animation live](https://unaveragetech.github.io/copperhead-rust-python/realtime.html)**",
           " · **[▶ Comparison gallery](https://unaveragetech.github.io/copperhead-rust-python/gallery.html)**")
    ensure(os.path.join(ROOT, "docs/viewer.html"), "gallery.html",
           '<a href="realtime.html">🎬 Real-time animation race</a>',
           ' · <a href="gallery.html">🖼 Comparison gallery</a>')
    ensure(os.path.join(ROOT, "docs/realtime.html"), "gallery.html",
           '<a href="viewer.html">← Side-by-side execution viewer</a>',
           ' · <a href="gallery.html">🖼 Comparison gallery</a>')


def main():
    only = sys.argv[1] if len(sys.argv) > 1 else None
    all_stats = []
    for cfg in ANIMS:
        if only and cfg["name"] != only:
            continue
        stats, frames = run_anim(cfg)
        gif = os.path.join(ROOT, f"docs/assets/{cfg['name']}-race.gif")
        page = os.path.join(ROOT, f"docs/compare-{cfg['name']}.html")
        stats["gif_bytes"] = make_gif(cfg, frames, stats, gif)
        stats["page_bytes"] = make_viewer(cfg, frames, stats, page)
        all_stats.append(stats)
        print(f"{cfg['name']}: CPython {stats['py_ms']:.0f}ms ({stats['py_fps']:.1f}fps) "
              f"Copperhead {stats['jit_ms']:.1f}ms ({stats['jit_fps']:.0f}fps) "
              f"{stats['speedup']:.0f}x exact={stats['exact']} "
              f"gif={stats['gif_bytes']} page={stats['page_bytes']}", flush=True)
    if only:
        return
    mandel = json.load(open(os.path.join(ROOT, "benchmarks/realtime-results.json")))
    mandel.setdefault("title", "Mandelbrot zoom — orbit trap + waves")
    mandel.setdefault("blurb", "Morphing Mandelbrot zoom through Seahorse Valley, "
                               "up to 220 iterations per pixel per frame.")
    print("gallery bytes", make_gallery(all_stats, mandel,
                                        os.path.join(ROOT, "docs/gallery.html")))
    update_docs(all_stats, mandel)
    with open(os.path.join(ROOT, "benchmarks/gallery-results.json"), "w") as fh:
        json.dump(all_stats, fh, indent=2)


if __name__ == "__main__":
    main()
