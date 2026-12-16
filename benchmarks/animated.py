"""Animated charts + side-by-side execution viewer for Copperhead.

Run:  python benchmarks/animated.py

Measures every showcase case fresh (results verified equal), then writes:
  docs/assets/race.gif               Python vs @cp.jit progress race
  docs/assets/speedup-animated.gif   bars growing to measured speed-ups
  docs/viewer.html                   self-contained side-by-side viewer
                                     (measured timings + real generated Rust
                                     captured via f.rust_source(*args))
"""
import html
import inspect
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import copperhead as cp
from benchmarks.showcase import CASES, run_cases

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ASSETS = os.path.join(ROOT, "docs", "assets")
BG, FG, MUTED = "#14100d", "#f2e8dc", "#cbbfa9"
COPPER, TEAL, GREY = "#e8833a", "#2ec4a6", "#8a7a63"
WORK_UNITS = {  # human work counter per case, for the race/viewer
    "N-body gravity (20k steps)": (20000, "steps"),
    "Raytrace grid 400x400": (160000, "pixels"),
    "Matrix multiply 90x90x90": (729000, "multiply-adds"),
    "Monte Carlo pi (2M samples)": (2000000, "samples"),
    "Mandelbrot 400x400": (160000, "pixels"),
    "Collatz up to 300,000": (300000, "starting values"),
    "Sieve n=5,000,000": (5000000, "candidates"),
    "fib(30) recursion": (2692537, "calls"),
}


def style():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"figure.facecolor": BG, "axes.facecolor": BG,
                         "text.color": FG, "axes.labelcolor": FG,
                         "xtick.color": MUTED, "ytick.color": MUTED,
                         "axes.edgecolor": "#5a4a38", "font.size": 12})
    return plt


def race_gif(row):
    """Progress bars racing in real proportion: Python's bar takes the
    full animation; the JIT bar finishes speedup-times sooner, then waits
    while Python crawls. That wait IS the chart."""
    plt = style()
    from matplotlib.animation import FuncAnimation, PillowWriter
    units, unit = WORK_UNITS[row["case"]]
    fps, secs = 20, 5.0
    frames = int(fps * secs) + 30          # + 1.5s hold on the finish
    jit_frac = row["jit_s"] / row["python_s"]
    fig, ax = plt.subplots(figsize=(9, 3.6))
    fig.patch.set_facecolor(BG)

    def draw(f):
        ax.clear()
        ax.set_facecolor(BG)
        t = min(f / (fps * secs), 1.0)
        py = t
        jt = min(t / jit_frac, 1.0)
        ax.barh([1], [py], height=0.45, color=GREY)
        ax.barh([0], [jt], height=0.45, color=TEAL)
        ax.set_xlim(0, 1.02)
        ax.set_ylim(-0.6, 1.9)
        ax.set_yticks([0, 1])
        ax.set_yticklabels(["@cp.jit", "CPython"])
        ax.set_xticks([])
        for s in ax.spines.values():
            s.set_visible(False)
        ax.set_title(f"{row['case']} — same code, one decorator",
                     color=FG, fontsize=14, loc="left")
        ax.text(py + 0.01, 1, f"{int(py * units):,} / {units:,} {unit}"
                f"   {py * row['python_s'] * 1000:,.0f} ms", va="center", color=MUTED)
        label = (f"{int(jt * units):,} / {units:,} {unit}"
                 f"   {jt * row['jit_s'] * 1000:,.0f} ms"
                 + ("  ✓ done" if jt >= 1.0 else ""))
        if jt > 0.55:   # inside the bar, right-aligned: never clips
            ax.text(0.99, 0, label, va="center", ha="right",
                    color="#0d2b24", fontweight="bold")
        else:
            ax.text(jt + 0.01, 0, label, va="center",
                    color=TEAL, fontweight="bold")
        if jt >= 1.0 and py < 1.0:
            ax.text(0.5, 1.72, f"Copperhead finished {row['speedup']:.0f}× sooner — "
                    "Python is still going…", ha="center", color=COPPER,
                    fontsize=13, fontweight="bold")
        if py >= 1.0:
            ax.text(0.5, 1.72, f"Verified equal results · {row['speedup']:.1f}× speed-up",
                    ha="center", color=COPPER, fontsize=13, fontweight="bold")
        fig.tight_layout()
        return []

    anim = FuncAnimation(fig, draw, frames=frames, interval=1000 / fps)
    path = os.path.join(ASSETS, "race.gif")
    anim.save(path, writer=PillowWriter(fps=fps))
    plt.close(fig)
    return path


def speedup_gif(rows):
    plt = style()
    from matplotlib.animation import FuncAnimation, PillowWriter
    rows = sorted(rows, key=lambda r: r["speedup"])
    fps, secs = 20, 2.5
    frames = int(fps * secs) + 30
    fig, ax = plt.subplots(figsize=(9, 5.0))
    fig.patch.set_facecolor(BG)

    def draw(f):
        ax.clear()
        ax.set_facecolor(BG)
        t = min(f / (fps * secs), 1.0)
        ease = 1 - (1 - t) ** 3
        vals = [1 + (r["speedup"] - 1) * ease for r in rows]
        ax.barh([r["case"] for r in rows], vals, color=COPPER)
        ax.set_xscale("log")
        ax.set_xlim(1, max(r["speedup"] for r in rows) * 1.6)
        ax.set_xlabel("speed-up vs CPython (log scale)")
        ax.set_title("Copperhead speed-up by workload", color=FG, loc="left")
        for i, (r, v) in enumerate(zip(rows, vals)):
            ax.text(v * 1.05, i, f"{v:.1f}×", va="center", color=FG)
        fig.tight_layout()
        return []

    anim = FuncAnimation(fig, draw, frames=frames, interval=1000 / fps)
    path = os.path.join(ASSETS, "speedup-animated.gif")
    anim.save(path, writer=PillowWriter(fps=fps))
    plt.close(fig)
    return path


def rust_body(fn, args):
    """Actual generated Rust for this specialisation, prelude summarised."""
    src = cp.jit(fn).rust_source(*args)
    i = src.find("\nfn cp_")
    head = src[:i]
    body = src[i + 1:]
    return head, body


def viewer_html(rows):
    cases = []
    for (name, fn, args), row in zip(CASES, rows):
        head, body = rust_body(fn, args)
        units, unit = WORK_UNITS[name]
        cases.append({
            "name": name, "python_ms": row["python_s"] * 1000,
            "jit_ms": row["jit_s"] * 1000, "speedup": row["speedup"],
            "units": units, "unit": unit, "result": row["result"],
            "py": inspect.getsource(fn).rstrip(),
            "rust": body.rstrip(),
            "prelude_lines": len(head.splitlines()),
            "rust_lines": len(body.splitlines()),
        })
    data = json.dumps(cases)
    page = """<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Copperhead — side-by-side execution viewer</title>
<style>
 body{background:#14100d;color:#f2e8dc;font-family:system-ui,sans-serif;margin:0;padding:24px}
 h1{font-size:26px;margin:0 0 4px} .sub{color:#cbbfa9;margin-bottom:18px}
 select,button{background:#241a12;color:#f2e8dc;border:1px solid #5a4a38;
  border-radius:8px;padding:10px 14px;font-size:15px}
 button{background:#e8833a;color:#14100d;font-weight:700;cursor:pointer;border:none}
 .panels{display:grid;grid-template-columns:1fr 1fr;gap:16px;margin:18px 0}
 @media(max-width:760px){.panels{grid-template-columns:1fr}}
 .panel{background:#1d150f;border:1px solid #5a4a38;border-radius:12px;padding:16px}
 .panel h2{margin:0 0 10px;font-size:18px}
 .bar{height:26px;background:#0d0a08;border-radius:6px;overflow:hidden}
 .fill{height:100%;width:0%}
 #pyfill{background:#8a7a63} #jitfill{background:#2ec4a6}
 .stats{font-variant-numeric:tabular-nums;color:#cbbfa9;margin-top:10px;line-height:1.6}
 .done{color:#2ec4a6;font-weight:700}
 #banner{font-size:20px;font-weight:800;color:#e8833a;min-height:28px;text-align:center}
 pre{background:#0d0a08;border:1px solid #3a2d20;border-radius:10px;padding:14px;
  overflow:auto;font-size:12.5px;line-height:1.45;max-height:560px}
 .note{color:#cbbfa9;font-size:13px}
 a{color:#e8833a}
</style></head><body>
<h1>🐍 Copperhead — side-by-side execution viewer</h1>
<div class="sub">Same Python source, with and without <code>@cp.jit</code>.
Timings measured on Python 3.12.3, Linux x86_64, best of 3, results verified
equal. Animation is scaled so CPython takes ~6 seconds; the JIT panel runs
in true proportion. <a href="https://github.com/unaveragetech/copperhead-rust-python">Repo</a> ·
<a href="https://pypi.org/project/copperhead-rust-python/">PyPI</a></div>
<select id="case"></select> <button id="run">▶ Run race</button>
<div class="panels">
 <div class="panel"><h2>CPython</h2><div class="bar"><div class="fill" id="pyfill"></div></div>
  <div class="stats" id="pystats"></div></div>
 <div class="panel"><h2>@cp.jit → Rust</h2><div class="bar"><div class="fill" id="jitfill"></div></div>
  <div class="stats" id="jitstats"></div></div>
</div>
<div id="banner"></div>
<div class="panels">
 <div class="panel"><h2>Python you write</h2><pre id="pycode"></pre></div>
 <div class="panel"><h2>Rust Copperhead generates</h2><pre id="rustcode"></pre>
  <div class="note" id="rustnote"></div></div>
</div>
<script>
const CASES = __DATA__;
const sel = document.getElementById('case');
CASES.forEach((c,i)=>{const o=document.createElement('option');o.value=i;o.textContent=c.name;sel.appendChild(o);});
let raf=null;
function fmt(n){return Math.round(n).toLocaleString('en-US');}
function show(){
 const c=CASES[sel.value];
 document.getElementById('pycode').textContent=c.py;
 document.getElementById('rustcode').textContent=c.rust;
 document.getElementById('rustnote').textContent=
  'Actual generated code for this specialisation (f.rust_source(...)), '+
  c.rust_lines+' lines shown; the shared '+c.prelude_lines+
  '-line prelude of checked-arithmetic helpers is omitted here.';
 document.getElementById('banner').textContent='';
 for(const id of ['pyfill','jitfill'])document.getElementById(id).style.width='0%';
 document.getElementById('pystats').textContent='measured: '+c.python_ms.toFixed(1)+' ms';
 document.getElementById('jitstats').textContent='measured: '+c.jit_ms.toFixed(1)+' ms · '+c.speedup.toFixed(1)+'× faster';
}
sel.onchange=()=>{cancelAnimationFrame(raf);show();};
document.getElementById('run').onclick=()=>{
 cancelAnimationFrame(raf);
 const c=CASES[sel.value], t0=performance.now(), scale=6000/c.python_ms;
 const step=now=>{
  const el=(now-t0)/scale;               // elapsed in measured ms
  const py=Math.min(el/c.python_ms,1), jt=Math.min(el/c.jit_ms,1);
  document.getElementById('pyfill').style.width=(py*100)+'%';
  document.getElementById('jitfill').style.width=(jt*100)+'%';
  document.getElementById('pystats').innerHTML=
   fmt(py*c.units)+' / '+fmt(c.units)+' '+c.unit+'<br>'+fmt(py*c.python_ms)+' ms'+
   (py>=1?' <span class="done">✓ done — result '+c.result+'</span>':'');
  document.getElementById('jitstats').innerHTML=
   fmt(jt*c.units)+' / '+fmt(c.units)+' '+c.unit+'<br>'+fmt(jt*c.jit_ms)+' ms'+
   (jt>=1?' <span class="done">✓ done — result '+c.result+'</span>':'');
  if(jt>=1&&py<1)document.getElementById('banner').textContent=
   'Copperhead finished '+c.speedup.toFixed(0)+'× sooner — Python is still going…';
  if(py<1)raf=requestAnimationFrame(step);
  else document.getElementById('banner').textContent=
   'Verified equal results · '+c.speedup.toFixed(1)+'× speed-up';
 };
 raf=requestAnimationFrame(step);
};
show();
</script></body></html>
"""
    path = os.path.join(ROOT, "docs", "viewer.html")
    with open(path, "w", encoding="utf-8") as f:
        f.write(page.replace("__DATA__", data))
    return path, cases


def main():
    os.makedirs(ASSETS, exist_ok=True)
    rows = run_cases()
    assert all(r["equal"] for r in rows), "result mismatch!"
    race = max(rows, key=lambda r: r["python_s"])   # Collatz: longest crawl
    for p in (race_gif(race), speedup_gif(rows)):
        print(p, f"{os.path.getsize(p)/1e6:.2f} MB")
    path, cases = viewer_html(rows)
    print(path, f"{os.path.getsize(path)/1024:.0f} KB")
    with open("/tmp/animated-results.json", "w") as f:
        json.dump({"rows": rows,
                   "rust_lines": {c["name"]: c["rust_lines"] for c in cases},
                   "prelude_lines": cases[0]["prelude_lines"]}, f, indent=1)


if __name__ == "__main__":
    main()
