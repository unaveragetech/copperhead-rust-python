"""Copperhead real-time showcase: a math animation computed frame by frame.

One function, `render_frame`, draws a morphing Mandelbrot zoom (Seahorse
Valley) with orbit-trap glow and a travelling wave field — up to 220
iterations for every one of 176x132 pixels, every frame. It runs unchanged
in CPython and under `@cp.jit`; sampled frames are verified exactly equal.

Run:  python benchmarks/realtime_showcase.py
Outputs:
  docs/assets/realtime-race.gif  side-by-side race at true relative rates
  docs/realtime.html             self-contained viewer (sprite sheet embedded)
  prints measured fps for both sides
"""
import base64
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

W, H = 176, 132          # pixels per frame
MAX_ITER = 220
ANIM_FRAMES = 90         # distinct animation frames generated
DT = 0.045               # animation time step per frame
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def render_frame(w, h, t):
    """Morphing Mandelbrot zoom + orbit-trap glow + wave field.

    Returns a flat list[float] of shade values in [0, 1], row-major.
    This exact function is what runs in CPython and under @cp.jit.
    """
    out = [0.0] * (w * h)
    zoom = 0.38 + 0.20 * math.sin(t * 0.30)
    cx = -0.745 + 0.05 * math.sin(t * 0.17)
    cy = 0.113 + 0.035 * math.cos(t * 0.13)
    for py in range(h):
        ci = cy + (py / h - 0.5) * 2.0 * zoom
        for px in range(w):
            cr = cx + (px / w - 0.5) * 2.0 * zoom * w / h
            zr = 0.0
            zi = 0.0
            it = 0
            trap = 1e9
            while zr * zr + zi * zi <= 16.0 and it < 220:
                tmp = zr * zr - zi * zi + cr
                zi = 2.0 * zr * zi + ci
                zr = tmp
                it += 1
                d = zr * zr + zi * zi
                if d < trap:
                    trap = d
            mag = math.sqrt(zr * zr + zi * zi)
            if mag > 1.0:
                smooth = it + 1.0 - math.log(math.log(mag) / math.log(2.0)) / math.log(2.0)
            else:
                smooth = float(it)
            band = 0.5 + 0.5 * math.sin(smooth * 0.30 - t * 1.6)
            glow = 1.0 / (1.0 + 14.0 * trap)
            wave = 0.5 + 0.5 * math.sin(16.0 * cr + 12.0 * ci - t * 2.0)
            out[py * w + px] = band * 0.60 + glow * 0.30 + wave * 0.10
    return out


# ------------------------------------------------------------------ palette
STOPS = [
    (0.00, (4, 6, 24)),
    (0.18, (10, 38, 74)),
    (0.38, (8, 110, 120)),
    (0.55, (16, 160, 140)),
    (0.70, (184, 96, 44)),    # copper
    (0.86, (240, 156, 72)),
    (1.00, (255, 244, 214)),
]


def shade_to_rgb(v):
    v = max(0.0, min(1.0, v)) ** 1.35
    for (p0, c0), (p1, c1) in zip(STOPS, STOPS[1:]):
        if v <= p1:
            f = 0.0 if p1 == p0 else (v - p0) / (p1 - p0)
            return tuple(int(c0[i] + (c1[i] - c0[i]) * f) for i in range(3))
    return STOPS[-1][1]


LUT = [shade_to_rgb(i / 1023) for i in range(1024)]


def frame_image(shades):
    img = Image.new("RGB", (W, H))
    img.putdata([LUT[min(1023, int(v * 1024))] for v in shades])
    return img


def font(size, bold=False):
    names = [
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf" if bold
        else "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    ]
    for n in names:
        if os.path.exists(n):
            return ImageFont.truetype(n, size)
    return ImageFont.load_default()


# ------------------------------------------------------------------ measure
def measure():
    jitted = cp.jit(render_frame)
    t0 = time.perf_counter()
    first = jitted(W, H, 0.0)
    compile_s = time.perf_counter() - t0

    # Copperhead: 120 consecutive frames
    jit_ms = []
    for i in range(120):
        t0 = time.perf_counter()
        jitted(W, H, i * DT)
        jit_ms.append((time.perf_counter() - t0) * 1000)

    # CPython: 48 frames sampled across the same animation
    py_ms = []
    sampled = {}
    for i in range(48):
        t = i * 2.5 * DT
        t0 = time.perf_counter()
        shades = render_frame(W, H, t)
        py_ms.append((time.perf_counter() - t0) * 1000)
        if i % 12 == 0:
            sampled[t] = shades

    # Exact-equality check on sampled frames
    for t, shades in sampled.items():
        assert jitted(W, H, t) == shades, f"frame mismatch at t={t}"
    assert first == render_frame(W, H, 0.0)

    py_avg = sum(py_ms) / len(py_ms)
    jit_avg = sum(jit_ms) / len(jit_ms)
    stats = {
        "width": W, "height": H, "max_iter": MAX_ITER,
        "py_ms": py_avg, "jit_ms": jit_avg,
        "py_fps": 1000.0 / py_avg, "jit_fps": 1000.0 / jit_avg,
        "speedup": py_avg / jit_avg,
        "compile_s": compile_s,
        "py_frames_measured": len(py_ms), "jit_frames_measured": len(jit_ms),
        "python": platform.python_version(), "platform": platform.platform(),
    }
    return jitted, stats


# ------------------------------------------------------------------ outputs
def make_gif(frames, stats, path):
    """Side-by-side race. The GIF represents SECONDS of real time: each panel
    advances at its measured rate, so CPython crawls while Copperhead loops
    smoothly. Counters show completed frames."""
    seconds, gif_fps = 8, 10
    panel_w, panel_h = 308, 231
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
        d.text((16, 38), f"Mandelbrot zoom + orbit trap + waves",
               font=font(15), fill=dim)
        for x, label, done, fps, col in [
            (8, "CPython", py_done, stats["py_fps"], dim),
            (panel_w + 16, "Copperhead  @cp.jit", jit_done, stats["jit_fps"], copper),
        ]:
            img.paste(scaled[done % len(scaled)], (x, head))
            d.rectangle([x, head, x + panel_w - 1, head + panel_h - 1], outline=col, width=2)
            d.rectangle([x, head, x + 252, head + 30], fill=(0, 0, 0))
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


def make_viewer(frames, stats, path):
    cols = 9
    rows = (len(frames) + cols - 1) // cols
    sheet = Image.new("RGB", (cols * W, rows * H))
    for i, f in enumerate(frames):
        sheet.paste(f, ((i % cols) * W, (i // cols) * H))
    buf = io.BytesIO()
    sheet.save(buf, "JPEG", quality=84)
    b64 = base64.b64encode(buf.getvalue()).decode()
    src = open(__file__).read()
    fn_src = src[src.index("def render_frame"):src.index("# ------------------------------------------------------------------ palette")].strip()
    html = VIEWER_TEMPLATE.replace("__B64__", b64) \
        .replace("__STATS__", json.dumps(stats)) \
        .replace("__CODE__", fn_src.replace("&", "&amp;").replace("<", "&lt;")) \
        .replace("__COLS__", str(cols)).replace("__N__", str(len(frames)))
    with open(path, "w") as fh:
        fh.write(html)
    return os.path.getsize(path)


VIEWER_TEMPLATE = """<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Copperhead — real-time animation race</title>
<style>
 body{background:#0a0a10;color:#fff4d6;font-family:system-ui,sans-serif;margin:0;padding:24px;text-align:center}
 h1{margin:.2em 0}.sub{color:#9696a5;max-width:760px;margin:0 auto 18px;line-height:1.5}
 .race{display:flex;gap:16px;justify-content:center;flex-wrap:wrap}
 .panel{background:#12121c;border:1px solid #2a2a3a;border-radius:12px;padding:12px}
 .panel h2{margin:4px 0 8px;font-size:18px}.copper{color:#f09c48}.dim{color:#9696a5}
 canvas{width:min(44vw,480px);height:auto;image-rendering:pixelated;border-radius:6px;background:#000}
 .count{font-variant-numeric:tabular-nums;font-weight:700;margin-top:8px}
 button{background:#f09c48;border:0;border-radius:8px;padding:10px 18px;font-weight:700;cursor:pointer;margin:14px 6px}
 button.ghost{background:#22222f;color:#fff4d6}
 pre{text-align:left;max-width:860px;margin:22px auto;background:#12121c;border:1px solid #2a2a3a;
     border-radius:12px;padding:18px;overflow:auto;font-size:13px;line-height:1.45;color:#e8e4d8}
 a{color:#f09c48}
</style></head><body>
<h1>🐍 Copperhead — real-time animation race</h1>
<p class="sub">One Python function draws a morphing Mandelbrot zoom with orbit-trap glow and a
wave field — up to 220 iterations for every one of 176×132 pixels, every frame.
Left: CPython. Right: the <em>same function</em> under <code>@cp.jit</code>.
Frames below were computed by that function and verified exactly equal on both sides;
playback advances each panel at its measured rate.</p>
<div class="race">
 <div class="panel"><h2 class="dim">CPython · <span id="pyfps"></span> fps</h2>
  <canvas id="py" width="352" height="264"></canvas><div class="count" id="pyc"></div></div>
 <div class="panel"><h2 class="copper">Copperhead @cp.jit · <span id="jitfps"></span> fps</h2>
  <canvas id="jit" width="352" height="264"></canvas><div class="count" id="jitc"></div></div>
</div>
<button id="play">⏸ Pause</button>
<button id="mode" class="ghost">Mode: true proportion</button>
<p class="sub" id="verdict"></p>
<h2>The whole program</h2>
<pre>__CODE__

jitted = cp.jit(render_frame)   # that's it</pre>
<p class="sub"><a href="viewer.html">← Side-by-side execution viewer</a> ·
<a href="https://github.com/unaveragetech/copperhead-rust-python/blob/main/SHOWCASE.md">Showcase</a> ·
<a href="https://pypi.org/project/copperhead-rust-python/">PyPI</a></p>
<script>
const S=__STATS__, COLS=__COLS__, N=__N__, FW=176, FH=132;
const sheet=new Image(); sheet.src="data:image/jpeg;base64,__B64__";
document.getElementById('pyfps').textContent=S.py_fps.toFixed(1);
document.getElementById('jitfps').textContent=S.jit_fps.toFixed(0);
document.getElementById('verdict').innerHTML=
 `<b style="color:#f09c48">${S.speedup.toFixed(0)}× faster</b> — CPython ${S.py_ms.toFixed(0)} ms/frame vs `+
 `Copperhead ${S.jit_ms.toFixed(1)} ms/frame, measured over ${S.py_frames_measured} / ${S.jit_frames_measured} frames `+
 `(Python ${S.python}). First call ${S.compile_s.toFixed(2)}s (compile or cache load), then native.`;
let playing=true, synced=false, start=performance.now(), pausedAt=0;
const py=document.getElementById('py').getContext('2d'),
      jit=document.getElementById('jit').getContext('2d');
function draw(ctx,frame){const i=((frame%N)+N)%N;
 ctx.imageSmoothingEnabled=false;
 ctx.drawImage(sheet,(i%COLS)*FW,Math.floor(i/COLS)*FH,FW,FH,0,0,352,264);}
function tick(now){
 const el=(playing?now-pausedAt:start)/1000;
 const pyF=Math.floor(el*(synced?S.jit_fps:S.py_fps)), jitF=Math.floor(el*S.jit_fps);
 if(sheet.complete){draw(py,pyF);draw(jit,jitF);}
 document.getElementById('pyc').textContent=`frame ${pyF} · ${el.toFixed(1)}s`;
 document.getElementById('jitc').textContent=`frame ${jitF} · ${el.toFixed(1)}s`;
 requestAnimationFrame(tick);}
requestAnimationFrame(tick);
document.getElementById('play').onclick=e=>{playing=!playing;
 if(playing){pausedAt+=performance.now()-start;}else{start=performance.now()-pausedAt;}
 e.target.textContent=playing?'⏸ Pause':'▶ Play';};
document.getElementById('mode').onclick=e=>{synced=!synced;
 e.target.textContent='Mode: '+(synced?'synced (both at JIT rate)':'true proportion');};
</script></body></html>
"""


def main():
    if "--from-results" in sys.argv:
        stats = json.load(open(os.path.join(ROOT, "benchmarks/realtime-results.json")))
        jitted = cp.jit(render_frame)
        jitted(W, H, 0.0)
    else:
        jitted, stats = measure()
    print(json.dumps(stats, indent=2))
    frames = [frame_image(jitted(W, H, i * DT)) for i in range(ANIM_FRAMES)]
    gif = os.path.join(ROOT, "docs/assets/realtime-race.gif")
    viewer = os.path.join(ROOT, "docs/realtime.html")
    print("gif bytes", make_gif(frames, stats, gif))
    print("viewer bytes", make_viewer(frames, stats, viewer))
    with open(os.path.join(ROOT, "benchmarks/realtime-results.json"), "w") as fh:
        json.dump(stats, fh, indent=2)


if __name__ == "__main__":
    main()
