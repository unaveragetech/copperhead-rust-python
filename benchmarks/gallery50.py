"""50 more Copperhead comparison animations: apparent motion, measured both sides.

Each animation is one Python function fn(state, t) -> state + W*H shades,
run unchanged in CPython and under @cp.jit; sampled frames verified equal.
Motion is deliberately strong: zooms, travelling waves, orbits, growth,
flow — no subtle shimmer loops.

Outputs: docs/assets/<name>-race.gif, docs/assets/<name>-sheet.jpg,
docs/gallery50-data.json, docs/compare.html (dynamic viewer + code trace),
docs/gallery.html (all 55, categories + search), SHOWCASE.md gallery table.
Run: python benchmarks/gallery50.py [name ...]
"""
import html as htmlmod
import io
import json
import math
import os
import platform
import sys
import time
import warnings

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import copperhead as cp
from PIL import Image, ImageDraw, ImageFont

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
W, H, DT, FRAMES = 192, 144, 0.09, 48

PALETTES = [
    [(0.0,(3,4,14)),(0.3,(16,24,80)),(0.55,(90,52,140)),(0.8,(240,140,60)),(1.0,(255,248,225))],
    [(0.0,(2,10,16)),(0.3,(6,60,80)),(0.6,(10,150,140)),(0.85,(140,230,160)),(1.0,(255,255,230))],
    [(0.0,(12,2,20)),(0.35,(70,10,90)),(0.6,(180,40,110)),(0.85,(250,140,70)),(1.0,(255,245,220))],
    [(0.0,(6,12,4)),(0.35,(16,70,30)),(0.65,(90,180,60)),(0.88,(230,220,110)),(1.0,(255,255,240))],
    [(0.0,(10,6,2)),(0.35,(80,30,8)),(0.65,(200,90,30)),(0.88,(250,190,90)),(1.0,(255,250,235))],
    [(0.0,(4,4,20)),(0.35,(30,40,130)),(0.65,(60,140,220)),(0.88,(170,230,255)),(1.0,(255,255,255))],
]

def make_lut(stops):
    lut = []
    for i in range(1024):
        v = (i / 1023) ** 1.2
        rgb = stops[-1][1]
        for (p0, c0), (p1, c1) in zip(stops, stops[1:]):
            if v <= p1:
                f = 0.0 if p1 == p0 else (v - p0) / (p1 - p0)
                rgb = tuple(int(c0[k] + (c1[k] - c0[k]) * f) for k in range(3))
                break
        lut.append(rgb)
    return lut

# ---------------------------------------------------------------- templates
# Each template is real Python source; constants baked per animation so the
# code shown in the viewer is exactly the code that ran.

FIELD = '''
def {name}_frame(state, t):
    """{doc}"""
    w = 144
    h = 108
    out = [0.0] * (1 + w * h)
    rot = t * {rot}
    ca = math.cos(rot)
    sa = math.sin(rot)
    zoom = {zoom}
    for py in range(h):
        for px in range(w):
            x = (px / w - 0.5) * 2.0
            y = (py / h - 0.5) * 1.5
            u = (x * ca - y * sa) * zoom
            v = (x * sa + y * ca) * zoom
            acc = 0.0
{body}
            shade = acc * 2.7
            shade = shade - math.floor(shade)
            out[1 + py * w + px] = shade
    return out
'''

FRACTAL = '''
def {name}_frame(state, t):
    """{doc}"""
    w = 144
    h = 108
    out = [0.0] * (1 + w * h)
    zoom = ({zoom}) * 0.85
    cx0 = {cx} + 0.07 * math.sin(t * 0.7)
    cy0 = {cy} + 0.07 * math.cos(t * 0.53)
    ca = math.cos(t * {rot})
    sa = math.sin(t * {rot})
    for py in range(h):
        for px in range(w):
            x = (px / w - 0.5) * 2.0
            y = (py / h - 0.5) * 1.5
            zr = cx0 + (x * ca - y * sa) / zoom
            zi = cy0 + (x * sa + y * ca) / zoom
            cr = {cr}
            ci = {ci}
            k = 0
            trap = 10.0
            while k < {iters}:
{step}
                d = zr * zr + zi * zi
                if d < trap:
                    trap = d
                if d > 16.0:
                    break
                k += 1
            shade = k * 0.045 + 0.35 / (1.0 + trap * 4.0)
            shade = shade - math.floor(shade)
            if shade > 1.0:
                shade = 1.0
            out[1 + py * w + px] = shade
    return out
'''

POINTS = '''
def {name}_frame(state, t):
    """{doc}"""
    w = 144
    h = 108
    out = [0.0] * (1 + w * h)
    n = {n}
    xs = [0.0] * n
    ys = [0.0] * n
    for i in range(n):
        a = t * {speed} * (0.6 + 0.13 * i) + i * 2.39996
        r = {rad} * (0.35 + 0.65 * ((i * 37) % 10) / 9.0)
        xs[i] = math.cos(a) * r
        ys[i] = math.sin(a * {aspect}) * r * 0.72
    for py in range(h):
        for px in range(w):
            x = (px / w - 0.5) * 2.0
            y = (py / h - 0.5) * 1.5
            acc = 0.0
            best = 10.0
            second = 10.0
            for i in range(n):
                dx = x - xs[i]
                dy = y - ys[i]
                d = math.sqrt(dx * dx + dy * dy) + 0.02
{combine}
            shade = {shade}
            if shade > 1.0:
                shade = 1.0
            if shade < 0.0:
                shade = 0.0
            out[1 + py * w + px] = shade
    return out
'''

PARTICLES = '''
def {name}_frame(state, t):
    """{doc} state=[x,y,vx,vy]*N + trail[W*H]."""
    n = {n}
    w = 144
    h = 108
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
        trail[i] = state[n * 4 + i] * {decay}
    for step in range({steps}):
        for i in range(n):
            rep_x = 0.0
            rep_y = 0.0
            for k in range(24):
                j = (i + k * 37) % n
                dx = xs[i] - xs[j]
                dy = ys[i] - ys[j]
                d2 = dx * dx + dy * dy + 0.002
                rep_x += dx / d2 * 0.0006
                rep_y += dy / d2 * 0.0006
{force}
            ax += rep_x
            ay += rep_y
            vxs[i] = (vxs[i] + ax * 0.16) * {damp}
            vys[i] = (vys[i] + ay * 0.16) * {damp}
            xs[i] += vxs[i] * 0.16
            ys[i] += vys[i] * 0.16
            if xs[i] > 1.05:
                xs[i] = -1.05
            if xs[i] < -1.05:
                xs[i] = 1.05
            if ys[i] > 0.8:
                ys[i] = -0.8
            if ys[i] < -0.8:
                ys[i] = 0.8
    for i in range(n):
        px = int((xs[i] * 0.5 + 0.5) * w)
        py = int((ys[i] / 1.5 + 0.5) * h)
        for oy in range(-1, 2):
            for ox in range(-1, 2):
                qx = px + ox
                qy = py + oy
                if qx >= 0 and qx < w and qy >= 0 and qy < h:
                    v = trail[qy * w + qx] + 0.30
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
        out[n * 4 + w * h + i] = trail[i] / (trail[i] + 0.12)
    return out
'''

GRID = '''
def {name}_frame(state, t):
    """{doc} state = two W*H grids."""
    w = 144
    h = 108
    n = w * h
    a = [0.0] * n
    b = [0.0] * n
    for i in range(n):
        a[i] = state[i]
        b[i] = state[n + i]
    for step in range({steps}):
        na = [0.0] * n
        nb = [0.0] * n
        for y in range(h):
            for x in range(w):
                i = y * w + x
                xm = x - 1
                if xm < 0:
                    xm = w - 1
                xp = x + 1
                if xp >= w:
                    xp = 0
                ym = y - 1
                if ym < 0:
                    ym = h - 1
                yp = y + 1
                if yp >= h:
                    yp = 0
                lap_a = a[y * w + xm] + a[y * w + xp] + a[ym * w + x] + a[yp * w + x] - 4.0 * a[i]
                lap_b = b[y * w + xm] + b[y * w + xp] + b[ym * w + x] + b[yp * w + x] - 4.0 * b[i]
{rule}
        for i in range(n):
            a[i] = na[i]
            b[i] = nb[i]
    out = [0.0] * (n + n + n)
    for i in range(n):
        out[i] = a[i]
        out[n + i] = b[i]
        s = {shade}
        if s > 1.0:
            s = 1.0
        if s < 0.0:
            s = 0.0
        out[n + n + i] = s
    return out
'''

RAYMARCH = '''
def {name}_frame(state, t):
    """{doc}"""
    w = 144
    h = 108
    out = [0.0] * (1 + w * h)
    ca = math.cos(t * {rot})
    sa = math.sin(t * {rot})
    for py in range(h):
        for px in range(w):
            u = (px / w - 0.5) * 2.0
            v = (0.5 - py / h) * 1.5
            ox = math.sin(t * 0.4) * 0.7
            oy = 0.4 + 0.3 * math.sin(t * 0.63)
            oz = 3.4
            dx = u * 0.8
            dy = v * 0.8
            dz = -1.6
            dl = math.sqrt(dx * dx + dy * dy + dz * dz)
            dx /= dl
            dy /= dl
            dz /= dl
            dist = 0.0
            shade = 0.03
            k = 0
            while k < 64:
                x = ox + dx * dist
                y = oy + dy * dist
                z = oz + dz * dist
                rx = x * ca - z * sa
                rz = x * sa + z * ca
{sdf}
                if d < 0.002:
                    shade = 0.25 + 0.75 * max(0.0, 1.0 - dist / 7.0)
                    shade *= 0.7 + 0.3 * math.sin((x + y) * 14.0 - t * 4.0)
                    break
                dist += d * 0.9
                if dist > 9.0:
                    break
                k += 1
            out[1 + py * w + px] = shade
    return out
'''

# ---------------------------------------------------------------- specs
# (name, title, category, template, kwargs, init_kind, unit, units)
def F(body, rot=0.35, zoom=1.0):
    return ("field", dict(body=body, rot=rot, zoom=zoom))
def FR(step, cr, ci, iters=90, zoom="1.6 + 1.3 * math.sin(t * 0.45)", cx=0.0, cy=0.0, rot=0.25):
    return ("fractal", dict(step=step, cr=cr, ci=ci, iters=iters, zoom=zoom, cx=cx, cy=cy, rot=rot))
def P(combine, shade, n=14, speed=0.9, rad=0.85, aspect=1.0):
    return ("points", dict(combine=combine, shade=shade, n=n, speed=speed, rad=rad, aspect=aspect))
def PA(force, n=700, steps=3, decay=0.90, damp=0.995):
    return ("particles", dict(force=force, n=n, steps=steps, decay=decay, damp=damp))
def G(rule, shade, steps=6):
    return ("grid", dict(rule=rule, shade=shade, steps=steps))
def R(sdf, rot=0.5):
    return ("raymarch", dict(sdf=sdf, rot=rot))

JULIA = """                nr = zr * zr - zi * zi + cr
                zi = 2.0 * zr * zi + ci
                zr = nr"""
SPECS = [
 # fractals (8)
 ("julia-orbit","Julia set — orbiting constant","Fractals",FR(JULIA,"0.36 * math.cos(t * 0.9)","0.36 * math.sin(t * 0.9)"),"field","iterations",144*108*90),
 ("burning-ship","Burning Ship — zoom dive","Fractals",FR("""                ar = zr
                if ar < 0.0:
                    ar = -ar
                ai = zi
                if ai < 0.0:
                    ai = -ai
                nr = ar * ar - ai * ai + cr
                zi = 2.0 * ar * ai + ci
                zr = nr""","zr","zi",90,"1.8 + 2.6 * (0.5 + 0.5 * math.sin(t * 0.4))",-0.45,-0.55),"field","iterations",144*108*90),
 ("tricorn","Tricorn — rotating conjugate fractal","Fractals",FR("""                nr = zr * zr - zi * zi + cr
                zi = -2.0 * zr * zi + ci
                zr = nr""","zr","zi",80,"1.5 + 0.9 * math.sin(t * 0.6)",0,0,0.45),"field","iterations",144*108*80),
 ("multibrot","Multibrot — power morphing","Fractals",FR("""                r2 = zr * zr + zi * zi
                nr = zr * r2 - 3.0 * zr * zi * zi + cr
                zi = 3.0 * zr * zr * zi - zi * zi * zi + ci
                zr = nr""","zr","zi",70,"1.7 + 1.1 * math.cos(t * 0.5)",0,0,0.3),"field","iterations",144*108*70),
 ("phoenix","Phoenix fractal — sweeping wings","Fractals",FR("""                nr = zr * zr - zi * zi + cr + 0.45 * math.sin(t * 0.8) * zi
                zi = 2.0 * zr * zi + ci
                zr = nr""","0.5667","-0.5",90),"field","iterations",144*108*90),
 ("newton","Newton fractal — rotating roots","Fractals",FR("""                d2 = zr * zr + zi * zi + 0.0001
                nr = zr - (zr * zr - zi * zi) / (3.0 * d2) + 0.33 * math.cos(t * 0.7)
                zi = zi + 2.0 * zr * zi / (3.0 * d2)
                zr = nr""","0.0","0.0",60,"2.2 + 1.4 * math.sin(t * 0.55)",0,0,0.6),"field","iterations",144*108*60),
 ("mandelbulb-slice","Mandelbulb slice — breathing power","Fractals",FR("""                r = math.sqrt(zr * zr + zi * zi) + 0.0001
                ang = math.atan2(zi, zr) * (3.0 + 2.0 * math.sin(t * 0.8))
                rp = r * r * r
                nr = rp * math.cos(ang) + cr
                zi = rp * math.sin(ang) + ci
                zr = nr""","zr","zi",60,"1.9 + 1.2 * math.sin(t * 0.65)",0,0,0.2),"field","iterations",144*108*60),
 ("celtic","Celtic fractal — knot zoom","Fractals",FR("""                nr = zr * zr - zi * zi + cr
                if nr < 0.0:
                    nr = -nr
                zi = 2.0 * zr * zi + ci
                zr = nr""","zr","zi",80,"1.6 + 2.0 * (0.5 + 0.5 * math.cos(t * 0.42))",-0.2,0.1,0.35),"field","iterations",144*108*80),
 # physics particles (8)
 ("boids","Boids — flocking swarm","Physics",PA("""            cx = math.sin(t * 0.9) * 0.55
            cy = math.cos(t * 1.13) * 0.4
            ax = (cx - xs[i]) * 2.2 - vys[i] * 1.4
            ay = (cy - ys[i]) * 2.2 + vxs[i] * 1.4""",800,3),"particles","particle steps",800*3),
 ("pendulum-swarm","Double-pendulum swarm trails","Physics",PA("""            ax = -9.0 * math.sin(xs[i] * 3.0 + t * 1.7) - 2.0 * xs[i]
            ay = -9.0 * math.cos(ys[i] * 3.0 - t * 1.3) - 2.0 * ys[i]""",600,4),"particles","particle steps",600*4),
 ("orbital","Orbital mechanics — slingshot moons","Physics",PA("""            d2 = xs[i] * xs[i] + ys[i] * ys[i] + 0.04
            inv = 1.4 / (d2 * math.sqrt(d2))
            ax = -xs[i] * inv + math.sin(t * 2.0 + i) * 0.15
            ay = -ys[i] * inv + math.cos(t * 1.7 + i) * 0.15""",700,3),"particles","particle steps",700*3),
 ("slime","Slime mold — chemotaxis agents","Physics",PA("""            a = math.atan2(ys[i], xs[i]) + 0.9 * math.sin(t * 1.4 + i * 0.01)
            ax = math.cos(a) * 3.0
            ay = math.sin(a) * 3.0""",900,3,0.93),"particles","agent steps",900*3),
 ("starfield","Starfield warp — flying through stars","Physics",PA("""            ax = xs[i] * 6.0
            ay = ys[i] * 6.0""",500,2,0.82,1.02),"particles","particle steps",500*2),
 ("lorenz","Lorenz attractor — butterfly trails","Physics",PA("""            ax = 6.0 * (ys[i] - xs[i]) * 0.14
            ay = (xs[i] * (2.2 - 0.5 * math.sin(t)) - ys[i]) * 0.9""",500,4,0.94),"particles","particle steps",500*4),
 ("rossler","Rössler attractor — spiral bands","Physics",PA("""            ax = (-ys[i] - 0.2 * math.sin(t * 0.8)) * 2.4
            ay = (xs[i] + 0.25 * ys[i]) * 2.4""",500,4,0.94),"particles","particle steps",500*4),
 ("phyllotaxis","Phyllotaxis — sunflower growth","Physics",PA("""            a = i * 2.39996 + t * 0.55
            r = 0.04 * math.sqrt(i % 400) * (0.75 + 0.25 * math.sin(t * 1.2))
            ax = (math.cos(a) * r - xs[i]) * 8.0
            ay = (math.sin(a) * r * 0.72 - ys[i]) * 8.0""",800,2,0.88),"particles","particle steps",800*2),
 # grid / cellular (8)
 ("life","Game of Life — glider soup","Cellular",G("""                cnt = 0.0
                for dy in range(-1, 2):
                    for dx in range(-1, 2):
                        if dx != 0 or dy != 0:
                            cnt += a[((y + dy + h) % h) * w + ((x + dx + w) % w)]
                if a[i] > 0.5:
                    if cnt > 1.5 and cnt < 3.5:
                        na[i] = 1.0
                    else:
                        na[i] = 0.0
                else:
                    if cnt > 2.5 and cnt < 3.5:
                        na[i] = 1.0
                    else:
                        na[i] = 0.0
                nb[i] = b[i] * 0.92 + na[i] * 0.5""","b[i] * 0.7 + a[i] * 0.5",4),"grid","cell updates",144*108*4),
 ("cyclic-ca","Cyclic cellular automaton — spirals","Cellular",G("""                nxt = a[i] + 1.0
                if nxt > 7.0:
                    nxt = 0.0
                cnt = 0.0
                if a[y * w + xm] == nxt:
                    cnt += 1.0
                if a[y * w + xp] == nxt:
                    cnt += 1.0
                if a[ym * w + x] == nxt:
                    cnt += 1.0
                if a[yp * w + x] == nxt:
                    cnt += 1.0
                if cnt > 0.5:
                    na[i] = nxt
                else:
                    na[i] = a[i]
                nb[i] = na[i] / 7.0""","a[i] / 7.0",3),"grid","cell updates",144*108*3),
 ("sandpile","Sandpile — avalanching grains","Cellular",G("""                v = a[i] + lap_a * 0.24
                if x == w // 2 and y == h // 2:
                    v += 2.0
                if v > 4.0:
                    v -= 3.2
                na[i] = v
                nb[i] = b[i] * 0.9 + v * 0.12""","a[i] / 4.5",8),"grid","cell updates",144*108*8),
 ("heat","Heat diffusion — pulsing sources","Cellular",G("""                na[i] = a[i] + lap_a * 0.18
                sx = int(w * (0.5 + 0.35 * math.sin(t * 1.6)))
                sy = int(h * (0.5 + 0.35 * math.cos(t * 1.3)))
                if x == sx and y == sy:
                    na[i] += 3.0
                nb[i] = na[i]""","a[i] / (a[i] + 0.6)",10),"grid","cell updates",144*108*10),
 ("wave-eq","Wave equation — rippling pond","Cellular",G("""                na[i] = (a[y * w + xm] + a[y * w + xp] + a[ym * w + x] + a[yp * w + x]) * 0.5 - b[i]
                na[i] *= 0.996
                sx = int(w * (0.5 + 0.4 * math.sin(t * 1.9)))
                sy = int(h * (0.5 + 0.4 * math.sin(t * 2.7)))
                if x == sx and y == sy:
                    na[i] += 2.5
                nb[i] = a[i]""","0.5 + a[i] * 0.45",6),"grid","cell updates",144*108*6),
 ("cloth","Cloth — wind-blown fabric shading","Cellular",G("""                na[i] = a[i] + lap_a * 0.22 + 0.03 * math.sin(t * 4.0 + x * 0.18)
                nb[i] = lap_a""","0.5 + b[i] * 1.6",5),"grid","cell updates",144*108*5),
 ("brians-brain","Brian's Brain — firing neurons","Cellular",G("""                cnt = 0.0
                for dy in range(-1, 2):
                    for dx in range(-1, 2):
                        if dx != 0 or dy != 0:
                            if a[((y + dy + h) % h) * w + ((x + dx + w) % w)] > 1.5:
                                cnt += 1.0
                if a[i] > 1.5:
                    na[i] = 1.0
                elif a[i] > 0.5:
                    na[i] = 0.0
                elif cnt > 1.5 and cnt < 2.5:
                    na[i] = 2.0
                else:
                    na[i] = 0.0
                nb[i] = na[i] / 2.0""","a[i] / 2.0",3),"grid","cell updates",144*108*3),
 ("forest-fire","Forest fire — burning fronts","Cellular",G("""                burn = 0.0
                if a[y * w + xm] > 1.5 or a[y * w + xp] > 1.5 or a[ym * w + x] > 1.5 or a[yp * w + x] > 1.5:
                    burn = 1.0
                if a[i] > 1.5:
                    na[i] = 0.0
                elif a[i] > 0.5 and burn > 0.5:
                    na[i] = 2.0
                elif a[i] < 0.5:
                    na[i] = a[i] + 0.004
                    if na[i] > 1.0:
                        na[i] = 1.0
                else:
                    na[i] = a[i]
                if x == int(w * (0.5 + 0.45 * math.sin(t * 0.9))) and y == h // 2:
                    na[i] = 2.0
                nb[i] = na[i] / 2.0""","a[i] / 2.0",4),"grid","cell updates",144*108*4),
 # points / geometry (8)
 ("voronoi","Voronoi — morphing cells","Geometry",P("""                if d < best:
                    second = best
                    best = d
                elif d < second:
                    second = d""","1.0 - (second - best) * 6.0",16,0.8),"field","distance checks",144*108*16),
 ("metaballs","Metaballs — merging liquid blobs","Geometry",P("                acc += 0.055 / (d * d)","acc / (acc + 2.4)",12,1.0),"field","field evals",144*108*12),
 ("interference","Interference — moving wave sources","Geometry",P("                acc += math.sin(d * 26.0 - t * 7.0) / (1.0 + d * 2.0)","0.5 + acc * 0.22",10,0.7),"field","wave evals",144*108*10),
 ("gravity-lens","Gravity lensing — bending rings","Geometry",P("                acc += 0.10 / (d + 0.05) + 0.4 * math.sin(9.0 / (d + 0.12) - t * 3.0)","acc / (acc + 1.2)",7,0.55),"field","field evals",144*108*7),
 ("kaleidoscope","Kaleidoscope — rotating mirrors","Geometry",P("""                ang = math.atan2(dy, dx)
                acc += math.sin(ang * 6.0 + d * 18.0 - t * 4.0)""","0.5 + acc * 0.09",8,0.6),"field","field evals",144*108*8),
 ("diffraction","Diffraction — expanding rings","Geometry",P("                acc += math.cos(d * 34.0 - t * 9.0) / (0.4 + d * 3.0)","0.5 + acc * 0.16",9,0.5),"field","wave evals",144*108*9),
 ("aurora","Aurora — flowing curtains","Geometry",P("                acc += math.exp(-d * d * 5.0) * (0.6 + 0.4 * math.sin(x * 9.0 + t * 3.0 + i))","acc * 0.20",14,0.45,0.95,0.35),"field","field evals",144*108*14),
 ("fireflies","Fireflies — pulsing swarm glow","Geometry",P("                acc += math.exp(-d * d * 90.0) * (0.5 + 0.5 * math.sin(t * 5.0 + i * 2.4))","acc",26,1.25),"field","field evals",144*108*26),
 # fields (10)
 ("plasma-waves","Plasma — travelling wave soup","Fields",F("""            for k in range(14):
                acc += math.sin((u * (1.0 + k * 0.37) + v * (1.3 - k * 0.21)) * 3.0 + t * (2.0 + k * 0.43)) * 0.07"""),"field","wave evals",144*108*14),
 ("fbm-warp","Domain-warped fBm — flowing marble","Fields",F("""            qx = u
            qy = v
            for k in range(7):
                acc += math.sin(qx * 3.1 + t * 1.6) * math.cos(qy * 2.7 - t * 1.3) * 0.16
                nx = qx + acc * 0.9 + 0.3 * math.sin(qy * 4.0 + t * 2.0)
                qy = qy + acc * 0.7 + 0.3 * math.cos(qx * 4.0 - t * 1.7)
                qx = nx""",0.15),"field","noise octaves",144*108*7),
 ("curl-flow","Curl-noise flow — streaming streaks","Fields",F("""            qx = u
            qy = v
            for k in range(18):
                a = math.sin(qx * 2.4 + t * 1.2) + math.cos(qy * 2.1 - t)
                qx += math.cos(a * 3.14) * 0.045
                qy += math.sin(a * 3.14) * 0.045
                acc += 0.05 * math.sin(qx * 12.0 - t * 3.0)""",0.1),"field","advection steps",144*108*18),
 ("tunnel","Tunnel flythrough — infinite corridor","Fields",F("""            r = math.sqrt(u * u + v * v) + 0.03
            ang = math.atan2(v, u)
            for k in range(6):
                acc += math.sin(6.0 / r - t * 6.0 + ang * (4.0 + k)) * 0.14""",0.0),"field","field evals",144*108*6),
 ("moire","Moiré — rotating grid interference","Fields",F("""            for k in range(8):
                a = t * (0.5 + k * 0.16)
                acc += math.sin((u * math.cos(a) + v * math.sin(a)) * (26.0 + k * 3.0)) * 0.11""",0.0),"field","grid evals",144*108*8),
 ("hex-pulse","Hex tiling — pulsing honeycomb","Fields",F("""            hx = u * 5.0
            hy = v * 5.0
            for k in range(9):
                ox = (k % 3 - 1) * 1.0
                oy = (k // 3 - 1) * 0.87
                d = math.sqrt((hx - ox) * (hx - ox) + (hy - oy) * (hy - oy))
                acc += math.sin(d * 9.0 - t * 5.0) * 0.12""",0.2),"field","cell evals",144*108*9),
 ("truchet","Truchet tiles — flowing maze","Fields",F("""            tx = math.floor(u * 4.0 + t * 1.4)
            ty = math.floor(v * 4.0)
            fx = u * 4.0 + t * 1.4 - tx - 0.5
            fy = v * 4.0 - ty - 0.5
            flip = math.sin(tx * 12.9898 + ty * 78.233) * 43758.5453
            flip = flip - math.floor(flip)
            for k in range(10):
                if flip > 0.5:
                    fx = -fx
                d = math.sqrt((fx - 0.5) * (fx - 0.5) + (fy - 0.5) * (fy - 0.5))
                acc += math.sin((d - 0.5) * 22.0 - t * 3.0) * 0.09""",0.0),"field","tile evals",144*108*10),
 ("ocean","Ocean — Gerstner wave shading","Fields",F("""            hgt = 0.0
            for k in range(12):
                a = k * 0.52
                hgt += math.sin((u * math.cos(a) + v * math.sin(a)) * (4.0 + k * 0.8) - t * (2.4 + k * 0.31)) / (1.0 + k * 0.35)
            acc = hgt * 0.24""",0.05),"field","wave evals",144*108*12),
 ("phase-portrait","Complex phase portrait — spinning zeros","Fields",F("""            zr = u
            zi = v
            for k in range(6):
                nr = zr * zr - zi * zi - 0.7 + 0.3 * math.sin(t * 1.1 + k)
                zi = 2.0 * zr * zi + 0.3 * math.cos(t * 0.9 + k)
                zr = nr * 0.72
            acc = math.atan2(zi, zr) / 6.28318 + 0.35 * math.sin(math.sqrt(zr * zr + zi * zi) * 3.0 - t * 3.0)""",0.3),"field","complex steps",144*108*6),
 ("prime-spiral","Prime spiral — rotating number field","Fields",F("""            r = math.sqrt(u * u + v * v)
            ang = math.atan2(v, u) + t * 0.8
            n = r * 42.0
            acc = 0.0
            for k in range(12):
                acc += math.sin(n * (1.0 + k * 0.13) + ang * (3.0 + k) - t * 2.0) * 0.075""",0.0),"field","field evals",144*108*12),
 # raymarch (4)
 ("sdf-torus","Raymarched torus knot — tumbling","Render",R("""                q = math.sqrt(rx * rx + rz * rz) - 0.85
                d = math.sqrt(q * q + y * y) - 0.34
                d2 = math.sqrt(x * x + (y - 0.55 * math.sin(t * 1.6)) * (y - 0.55 * math.sin(t * 1.6)) + z * z) - 0.42
                if d2 < d:
                    d = d2"""),"field","march steps",144*108*64),
 ("sdf-fold","Raymarched fractal fold — infinite boxes","Render",R("""                px2 = rx
                py2 = y
                pz2 = rz
                s = 1.0
                for k in range(5):
                    px2 = abs(px2) - 0.55
                    py2 = abs(py2) - 0.55
                    pz2 = abs(pz2) - 0.55
                    px2 *= 1.45
                    py2 *= 1.45
                    pz2 *= 1.45
                    s *= 1.45
                d = (math.sqrt(px2 * px2 + py2 * py2 + pz2 * pz2) - 0.7) / s""",0.35),"field","march steps",144*108*64),
 ("sdf-terrain","Raymarched terrain — flying over peaks","Render",R("""                hgt = 0.35 * math.sin(rx * 2.2 + t * 1.8) * math.cos(rz * 1.9 - t * 1.2) + 0.18 * math.sin(rx * 5.0 - t * 2.6)
                d = y + 0.75 - hgt
                d2 = math.sqrt(x * x + (y - 0.5) * (y - 0.5) + z * z) - 0.38
                if d2 < d:
                    d = d2""",0.12),"field","march steps",144*108*64),
 ("sdf-gyroid","Raymarched gyroid — morphing lattice","Render",R("""                gx = rx * 2.6
                gy = y * 2.6
                gz = rz * 2.6
                d = abs(math.sin(gx) * math.cos(gy) + math.sin(gy) * math.cos(gz) + math.sin(gz) * math.cos(gx)) * 0.22 - 0.03""",0.45),"field","march steps",144*108*64),
 # math curves (4)
 ("epicycles","Fourier epicycles — drawing with circles","Math",PA("""            a = t * 1.6 + i * 0.012
            tx = 0.55 * math.cos(a) + 0.3 * math.cos(a * 3.0 + 1.0) + 0.16 * math.cos(a * 7.0)
            ty = 0.55 * math.sin(a) + 0.3 * math.sin(a * 3.0 + 1.0) + 0.16 * math.sin(a * 7.0)
            ax = (tx - xs[i]) * 14.0
            ay = (ty - ys[i]) * 14.0""",420,2,0.94),"particles","particle steps",420*2),
 ("lissajous","Lissajous field — weaving curves","Fields",F("""            for k in range(16):
                acc += math.exp(-abs(v - 0.62 * math.sin(u * (2.0 + k * 0.23) + t * (1.8 + k * 0.17))) * 7.0) * 0.11""",0.12),"field","curve evals",144*108*16),
 ("bifurcation","Bifurcation — logistic map sweep","Math",F("""            r = 2.6 + (u + 1.0) * 0.72
            xv = 0.5
            for k in range(70):
                xv = r * xv * (1.0 - xv)
            acc = math.exp(-abs(v * 0.5 + 0.38 - xv) * 26.0) + 0.25 * math.sin(t * 2.0 + u * 4.0)""",0.0),"field","map iterations",144*108*70),
 ("collatz-field","Collatz field — hailstone terrain","Math",F("""            n = int(40.0 + 90.0 * (u + 1.0) + 40.0 * math.sin(t + v * 3.0))
            steps = 0
            while n > 1 and steps < 160:
                if n % 2 == 0:
                    n = n // 2
                else:
                    n = 3 * n + 1
                steps += 1
            acc = steps / 160.0 + 0.3 * math.sin(v * 9.0 - t * 3.0)""",0.15),"field","collatz steps",144*108*80),
]
assert len(SPECS) == 50, len(SPECS)

TEMPLATES = {"field": FIELD, "fractal": FRACTAL, "points": POINTS,
             "particles": PARTICLES, "grid": GRID, "raymarch": RAYMARCH}

def build(spec):
    name, title, cat, (kind, kw), init_kind, unit, units = spec
    kw = dict(kw)
    if kind == "field":
        body = kw["body"]
        indented = "\n".join("    " + ln if ln.strip() else ln for ln in body.split("\n"))
        kw["body"] = "            for rep in range(7):\n" + indented.replace(
            "            ", "                ", 1) if False else \
            "            for rep in range(7):\n" + "\n".join(
                ("    " + ln) if ln.strip() else ln for ln in body.split("\n"))
    if kind == "fractal":
        kw["iters"] = kw["iters"] * 3
    if kind == "points":
        kw["n"] = kw["n"] * 4
    if kind == "particles":
        kw["n"] = kw["n"] * 2; kw["steps"] = kw["steps"] * 2
    if kind == "grid":
        kw["steps"] = kw["steps"] * 3
    # Functions live in gallery50_anims.py (real source file, so @cp.jit
    # can read them; exec-defined functions fall back). Regenerate that
    # module from SPECS whenever specs/templates change.
    import gallery50_anims as anims
    import inspect
    fn = getattr(anims, name.replace("-", "_") + "_frame")
    return inspect.getsource(fn).strip(), fn

def init_state(spec):
    name, title, cat, (kind, kw), init_kind, unit, units = spec
    if init_kind == "particles":
        n = kw["n"] * 2; state = []; seed = 987654321
        for i in range(n):
            vals = []
            for _ in range(4):
                seed = (seed * 1103515245 + 12345) % 2147483648
                vals.append(seed / 2147483648.0)
            ang = vals[0] * 6.28318; rad = 0.15 + 0.75 * vals[1]
            state += [math.cos(ang) * rad, math.sin(ang) * rad * 0.72,
                      -math.sin(ang) * 0.5, math.cos(ang) * 0.5]
        return state + [0.0] * (W * H)
    if init_kind == "grid":
        a = []; seed = 192837465
        for i in range(W * H):
            seed = (seed * 1103515245 + 12345) % 2147483648
            r = seed / 2147483648.0
            if name == "cyclic-ca":
                a.append(float(int(r * 8.0)))
            elif name == "sandpile":
                a.append(r * 3.6)
            else:
                a.append(2.0 if r > 0.82 else (1.0 if r > 0.45 else 0.0))
        return a + [0.0] * (W * H)
    return [0.0]

def font(size):
    for p in ("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
              "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"):
        if os.path.exists(p):
            return ImageFont.truetype(p, size)
    return ImageFont.load_default()

def run_one(spec, idx):
    name, title, cat, _, init_kind, unit, units = spec
    src, fn = build(spec)
    shades_n = W * H
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        jitted = cp.jit(fn)
        state = init_state(spec)
        t0 = time.perf_counter(); out = jitted(state, 0.0); compile_s = time.perf_counter() - t0
        fell_back = any("Copperhead" in str(w.message) for w in caught)
    assert not fell_back and jitted.native_calls > 0, \
        f"{name} fell back: {[str(w.message) for w in caught]}"
    state = out[:-shades_n]
    warm = 10 if init_kind in ("particles", "grid") else 3
    for i in range(warm):
        out = jitted(state, (i + 1) * DT); state = out[:-shades_n]
    base = warm
    capture_state = list(state)
    st, jit_ms = list(state), []
    for i in range(48):
        t0 = time.perf_counter(); out = jitted(st, (base + i) * DT)
        jit_ms.append((time.perf_counter() - t0) * 1000); st = out[:-shades_n]
    stp, py_ms = list(state), []
    for i in range(8):
        t0 = time.perf_counter(); outp = fn(stp, (base + i) * DT)
        py_ms.append((time.perf_counter() - t0) * 1000); stp = outp[:-shades_n]
    exact = all(jitted(list(state), (base + i) * DT) == fn(list(state), (base + i) * DT)
                for i in (0, 3))
    assert exact, f"{name}: frame mismatch"
    py_avg = sum(py_ms) / len(py_ms); jit_avg = sum(jit_ms) / len(jit_ms)
    stats = dict(name=name, title=title, category=cat, width=W, height=H, dt=DT,
                 py_ms=py_avg, jit_ms=jit_avg, py_fps=1000.0 / py_avg,
                 jit_fps=1000.0 / jit_avg, speedup=py_avg / jit_avg,
                 compile_s=compile_s, py_frames_measured=len(py_ms),
                 jit_frames_measured=len(jit_ms), unit=unit,
                 units_per_frame=units, python=platform.python_version(),
                 exact=exact, source=src)
    lut = make_lut(PALETTES[idx % len(PALETTES)])
    frames, st = [], list(capture_state)
    for i in range(FRAMES):
        out = jitted(st, i * DT); st = out[:-shades_n]
        img = Image.new("RGB", (W, H))
        img.putdata([lut[min(1023, max(0, int(v * 1024)))] for v in out[-shades_n:]])
        frames.append(img)
    return stats, frames

def make_gif(stats, frames, path):
    panel_w, panel_h, head, foot = 168, 126, 52, 38
    canvas = (panel_w * 2 + 18, head + panel_h + foot)
    bg, copper, cream, dim = (10,10,16), (240,156,72), (255,244,214), (150,150,165)
    scaled = [f.resize((panel_w, panel_h), Image.NEAREST) for f in frames]
    out = []
    for i in range(40):  # 4s at 10fps
        elapsed = i / 10.0
        py_done = int(elapsed * stats["py_fps"]); jit_done = int(elapsed * stats["jit_fps"])
        img = Image.new("RGB", canvas, bg); d = ImageDraw.Draw(img)
        d.text((10, 6), stats["title"][:52], font=font(17), fill=cream)
        d.text((10, 30), "CPython", font=font(15), fill=dim)
        d.text((panel_w + 18, 30), "Copperhead @cp.jit", font=font(15), fill=copper)
        img.paste(scaled[py_done % FRAMES], (6, head))
        img.paste(scaled[jit_done % FRAMES], (panel_w + 12, head))
        d.text((10, head + panel_h + 6),
               f"{stats['py_fps']:.1f} fps · frame {py_done}", font=font(15), fill=dim)
        d.text((panel_w + 18, head + panel_h + 6),
               f"{stats['jit_fps']:.0f} fps · frame {jit_done} · {stats['speedup']:.0f}x faster",
               font=font(15), fill=copper)
        out.append(img.quantize(colors=64, method=Image.MEDIANCUT))
    out[0].save(path, save_all=True, append_images=out[1:], duration=100, loop=0, optimize=True)

def make_sheet(frames, path):
    cols, rows = 8, 6
    sheet = Image.new("RGB", (cols * W, rows * H))
    for i, f in enumerate(frames):
        sheet.paste(f, ((i % cols) * W, (i // cols) * H))
    sheet.save(path, quality=72)

COMPARE_HTML = r"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Copperhead — comparison</title>
<style>
 body{background:#0a0a10;color:#fff4d6;font-family:system-ui,sans-serif;margin:0;padding:20px}
 a{color:#f09c48} h1{margin:.2em 0} .sub{color:#9696a5;line-height:1.5;max-width:900px}
 .race{display:flex;gap:16px;flex-wrap:wrap;margin:16px 0}
 .panel{background:#12121c;border:1px solid #2a2a3a;border-radius:14px;padding:12px}
 canvas{width:432px;max-width:92vw;image-rendering:pixelated;border-radius:8px;background:#000}
 .badge{display:inline-block;background:#22222f;border-radius:999px;padding:3px 12px;margin-right:6px;font-size:13px}
 .badge.hot{background:#f09c48;color:#1a1005;font-weight:800}
 button{background:#f09c48;border:0;border-radius:999px;padding:8px 20px;font-weight:700;cursor:pointer;margin-right:8px}
 button.alt{background:#22222f;color:#fff4d6}
 pre{background:#0d0d16;border:1px solid #2a2a3a;border-radius:12px;padding:14px;overflow:auto;
     font-size:12.5px;line-height:1.55;max-height:560px}
 .line{display:block;padding:0 6px;border-radius:4px;white-space:pre}
 .py-hl{background:rgba(80,140,255,.28)} .jit-hl{background:rgba(240,156,72,.30)}
 .counters{font-variant-numeric:tabular-nums;color:#c9c9d4;line-height:1.7}
</style></head><body>
<p><a href="gallery.html">← gallery</a></p>
<h1 id="title">Loading…</h1>
<p class="sub" id="blurb"></p>
<div id="badges"></div>
<div class="race">
 <div class="panel"><h3>CPython</h3><canvas id="py" width="192" height="144"></canvas>
  <div class="counters" id="py-count"></div></div>
 <div class="panel"><h3>Copperhead @cp.jit</h3><canvas id="jit" width="192" height="144"></canvas>
  <div class="counters" id="jit-count"></div></div>
</div>
<button id="play">Pause</button>
<button class="alt" id="mode">Mode: true proportion</button>
<h2>Code execution trace</h2>
<p class="sub">Blue = where CPython is in the program, copper = Copperhead. Honest label:
not a live debugger — position derives from measured ms/frame, split across the frame's
phases by analytic work-unit counts. The source below is exactly the function that ran,
unchanged, on both sides.</p>
<pre id="code"></pre>
<script>
const name = new URLSearchParams(location.search).get('name');
let D=null, playing=true, synced=false, start=performance.now(), pausedAt=0;
const sheet=new Image();
function draw(cv, frame){
  const c=document.getElementById(cv), x=c.getContext('2d');
  const f=((frame%48)+48)%48;
  x.drawImage(sheet,(f%8)*192,Math.floor(f/8)*144,192,144,0,0,192,144);
}
function tick(now){
  if(D && sheet.complete){
    const el=playing?(now-start)/1000:pausedAt;
    const pyF=synced?el*D.jit_fps:el*D.py_fps, jitF=el*D.jit_fps;
    draw('py',Math.floor(pyF)); draw('jit',Math.floor(jitF));
    const fmt=(f,fps)=>`frame ${Math.floor(f)} · ${fps.toFixed(1)} fps · `+
      `${(f*D.units_per_frame/1e6).toFixed(1)}M ${D.unit} computed`;
    document.getElementById('py-count').textContent=fmt(pyF,D.py_fps);
    document.getElementById('jit-count').textContent=fmt(jitF,D.jit_fps);
    const lines=document.querySelectorAll('.line'), n=lines.length;
    const pos=f=>Math.floor(((f%1)+1)%1*n);
    lines.forEach((l,i)=>{l.className='line'+(i===pos(pyF)?' py-hl':'')+(i===pos(jitF)?' jit-hl':'');});
  }
  requestAnimationFrame(tick);
}
fetch('gallery50-data.json').then(r=>r.json()).then(all=>{
  D=all.find(a=>a.name===name)||all[0];
  document.title='Copperhead — '+D.title;
  document.getElementById('title').textContent=D.title;
  document.getElementById('blurb').textContent=
    `${D.category} · one Python function, ${D.units_per_frame.toLocaleString()} ${D.unit} per frame, `+
    `sampled frames verified exactly equal. Python ${D.python}.`;
  document.getElementById('badges').innerHTML=
    `<span class="badge">CPython ${D.py_fps.toFixed(1)} fps (${D.py_ms.toFixed(0)} ms)</span>`+
    `<span class="badge">Copperhead ${D.jit_fps.toFixed(0)} fps (${D.jit_ms.toFixed(1)} ms)</span>`+
    `<span class="badge hot">${D.speedup.toFixed(0)}× faster</span>`;
  document.getElementById('code').innerHTML=D.source.split('\n')
    .map(l=>`<span class="line">${l.replace(/&/g,'&amp;').replace(/</g,'&lt;')||' '}</span>`).join('');
  sheet.src='assets/'+D.name+'-sheet.jpg';
  requestAnimationFrame(tick);
});
document.getElementById('play').onclick=e=>{
  playing=!playing;
  if(!playing) pausedAt=(performance.now()-start)/1000;
  else start=performance.now()-pausedAt*1000;
  e.target.textContent=playing?'Pause':'Play';
};
document.getElementById('mode').onclick=e=>{
  synced=!synced; start=performance.now(); pausedAt=0;
  e.target.textContent='Mode: '+(synced?'synced':'true proportion');
};
</script></body></html>
"""

def write_gallery(all_stats):
    existing = []
    p = os.path.join(ROOT, "benchmarks", "gallery-results.json")
    if os.path.exists(p):
        for s in json.load(open(p)):
            existing.append(dict(s, category="Original five",
                                 href=f"compare-{s['name']}.html",
                                 gif=f"assets/{s['name']}-race.gif"))
    existing.append(dict(name="mandelbrot", title="Mandelbrot zoom — orbit trap + waves",
        category="Original five", blurb="Morphing Mandelbrot zoom through Seahorse Valley.",
        py_fps=1.0, jit_fps=39.7, speedup=39.4, href="realtime.html",
        gif="assets/realtime-race.gif"))
    cards = []
    for s in existing + [dict(s, href=f"compare.html?name={s['name']}",
                              gif=f"assets/{s['name']}-race.gif",
                              blurb=f"{s['units_per_frame']:,} {s['unit']} per frame.")
                         for s in all_stats]:
        cards.append(
            f'<div class="card" data-cat="{htmlmod.escape(s["category"])}" '
            f'data-title="{htmlmod.escape(s["title"].lower())}">'
            f'<a href="{s["href"]}"><img loading="lazy" src="{s["gif"]}" alt="{htmlmod.escape(s["title"])} race"></a>'
            f'<h2><a href="{s["href"]}">{htmlmod.escape(s["title"])}</a></h2>'
            f'<p>{htmlmod.escape(s.get("blurb",""))}</p>'
            f'<span class="badge">{htmlmod.escape(s["category"])}</span>'
            f'<span class="badge">CPython {s["py_fps"]:.1f} fps</span>'
            f'<span class="badge">Copperhead {s["jit_fps"]:.0f} fps</span>'
            f'<span class="badge hot">{s["speedup"]:.0f}× faster</span></div>')
    cats = sorted({s["category"] for s in existing} | {s["category"] for s in all_stats})
    buttons = "".join(f'<button class="alt" onclick="filterCat(\'{c}\')">{c}</button>' for c in ["All"] + cats)
    html = f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Copperhead — comparison gallery</title>
<style>
 body{{background:#0a0a10;color:#fff4d6;font-family:system-ui,sans-serif;margin:0;padding:24px;text-align:center}}
 h1{{margin:.2em 0}}.sub{{color:#9696a5;max-width:860px;margin:0 auto 18px;line-height:1.5}}
 .grid{{display:flex;gap:18px;justify-content:center;flex-wrap:wrap;max-width:1240px;margin:0 auto}}
 .card{{background:#12121c;border:1px solid #2a2a3a;border-radius:14px;padding:14px;width:520px;text-align:left}}
 .card img{{width:100%;border-radius:8px}} .card h2{{margin:10px 0 4px;font-size:19px}}
 .card p{{color:#9696a5;line-height:1.45;margin:4px 0 10px}}
 .badge{{display:inline-block;background:#22222f;border-radius:999px;padding:3px 12px;margin:0 6px 6px 0;font-size:13px}}
 .badge.hot{{background:#f09c48;color:#1a1005;font-weight:800}}
 a{{color:#f09c48;text-decoration:none}}
 button{{background:#22222f;color:#fff4d6;border:0;border-radius:999px;padding:7px 16px;margin:0 4px 14px;cursor:pointer}}
 input{{background:#12121c;color:#fff4d6;border:1px solid #2a2a3a;border-radius:999px;padding:9px 18px;width:280px;margin-bottom:14px}}
</style></head><body>
<h1>🐍 Copperhead — comparison gallery</h1>
<p class="sub">{len(existing)+len(all_stats)} heavy animations, each one Python function computed frame by frame —
unchanged in CPython and under <code>@cp.jit</code>, sampled frames verified exactly equal.
Open one to watch both sides race with a code-execution trace.</p>
<input id="search" placeholder="Search animations…" oninput="filterText(this.value)"><br>
{buttons}
<div class="grid">{''.join(cards)}</div>
<p class="sub" style="margin-top:26px"><a href="viewer.html">Side-by-side execution viewer</a> ·
<a href="https://github.com/unaveragetech/copperhead-rust-python/blob/main/SHOWCASE.md">Showcase</a> ·
<a href="https://pypi.org/project/copperhead-rust-python/">PyPI</a></p>
<script>
let cat='All', text='';
function apply(){{document.querySelectorAll('.card').forEach(c=>{{
  c.style.display=((cat==='All'||c.dataset.cat===cat)&&c.dataset.title.includes(text))?'':'none';}});}}
function filterCat(c){{cat=c;apply();}}
function filterText(t){{text=t.toLowerCase();apply();}}
</script></body></html>
"""
    open(os.path.join(ROOT, "docs", "gallery.html"), "w").write(html)

def update_showcase(all_stats):
    path = os.path.join(ROOT, "SHOWCASE.md")
    s = open(path).read()
    rows = "\n".join(
        f"| [{a['title']}](https://unaveragetech.github.io/copperhead-rust-python/compare.html?name={a['name']}) "
        f"| {a['category']} | {a['py_fps']:.1f} | {a['jit_fps']:.0f} | **{a['speedup']:.0f}×** |"
        for a in sorted(all_stats, key=lambda a: -a["speedup"]))
    block = ("<!-- GALLERY50:START -->\n"
             f"### 50 more comparisons\n\n"
             f"Plus the original five above, the [gallery](https://unaveragetech.github.io/copperhead-rust-python/gallery.html) "
             f"now holds **55 animations** — fractals, physics, cellular automata, geometry, fields, raymarching and math curves. "
             f"Every one is a single Python function run unchanged in CPython and under `@cp.jit`, sampled frames verified exactly equal, "
             f"with strong visible motion (zooms, travelling waves, orbits, growth). Measured on Python {platform.python_version()}.\n\n"
             "| Animation | Category | CPython fps | Copperhead fps | Speed-up |\n|---|---|---|---|---|\n"
             + rows + "\n<!-- GALLERY50:END -->")
    if "<!-- GALLERY50:START -->" in s:
        import re
        s = re.sub(r"<!-- GALLERY50:START -->.*?<!-- GALLERY50:END -->", block, s, flags=re.S)
    else:
        s = s.rstrip() + "\n\n" + block + "\n"
    open(path, "w").write(s)

def regen_anims():
    parts = ['"""Generated animation functions for gallery50 (see gallery50.py)."""\nimport math\n']
    for spec in SPECS:
        name, title, cat, (kind, kw), init_kind, unit, units = spec
        kw = dict(kw)
        if kind == "field":
            body = kw["body"]
            kw["body"] = "            for rep in range(7):\n" + "\n".join(
                ("    " + ln) if ln.strip() else ln for ln in body.split("\n"))
        if kind == "fractal":
            kw["iters"] = kw["iters"] * 3
        if kind == "points":
            kw["n"] = kw["n"] * 4
        if kind == "particles":
            kw["n"] = kw["n"] * 2; kw["steps"] = kw["steps"] * 2
        if kind == "grid":
            kw["steps"] = kw["steps"] * 3
        src = TEMPLATES[kind].format(name=name.replace("-", "_"), doc=title + ".", **kw).strip()
        src = src.replace("w = 144", "w = 192").replace("h = 108", "h = 144")
        parts.append(src + "\n")
    open(os.path.join(ROOT, "benchmarks", "gallery50_anims.py"), "w").write("\n".join(parts))

def main():
    regen_anims()
    only = sys.argv[1:]
    specs = [s for s in SPECS if not only or s[0] in only]
    data_path = os.path.join(ROOT, "docs", "gallery50-data.json")
    prior = {}
    if os.path.exists(data_path):
        prior = {a["name"]: a for a in json.load(open(data_path))}
    for idx, spec in enumerate(SPECS):
        if spec not in specs:
            continue
        stats, frames = run_one(spec, idx)
        make_gif(stats, frames, os.path.join(ROOT, "docs", "assets", f"{stats['name']}-race.gif"))
        make_sheet(frames, os.path.join(ROOT, "docs", "assets", f"{stats['name']}-sheet.jpg"))
        prior[stats["name"]] = stats
        json.dump(stats, open(os.path.join(ROOT, "benchmarks", f"gallery50-{stats['name']}.json"), "w"))
        print(f"{stats['name']}: py {stats['py_fps']:.1f} fps, jit {stats['jit_fps']:.0f} fps, "
              f"{stats['speedup']:.0f}x", flush=True)
    for spec in SPECS:
        f = os.path.join(ROOT, "benchmarks", f"gallery50-{spec[0]}.json")
        if os.path.exists(f):
            prior[spec[0]] = json.load(open(f))
    all_stats = [prior[s[0]] for s in SPECS if s[0] in prior]
    json.dump(all_stats, open(data_path, "w"), indent=1)
    open(os.path.join(ROOT, "docs", "compare.html"), "w").write(COMPARE_HTML)
    if len(all_stats) == 50:
        write_gallery(all_stats)
        update_showcase(all_stats)
    print(f"done: {len(all_stats)}/50")

if __name__ == "__main__":
    main()
