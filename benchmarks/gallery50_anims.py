"""Generated animation functions for gallery50 (see gallery50.py)."""
import math

def julia_orbit_frame(state, t):
    """Julia set — orbiting constant."""
    w = 192
    h = 144
    out = [0.0] * (1 + w * h)
    zoom = (1.6 + 1.3 * math.sin(t * 0.45)) * 0.85
    cx0 = 0.0 + 0.07 * math.sin(t * 0.7)
    cy0 = 0.0 + 0.07 * math.cos(t * 0.53)
    ca = math.cos(t * 0.25)
    sa = math.sin(t * 0.25)
    for py in range(h):
        for px in range(w):
            x = (px / w - 0.5) * 2.0
            y = (py / h - 0.5) * 1.5
            zr = cx0 + (x * ca - y * sa) / zoom
            zi = cy0 + (x * sa + y * ca) / zoom
            cr = 0.36 * math.cos(t * 0.9)
            ci = 0.36 * math.sin(t * 0.9)
            k = 0
            trap = 10.0
            while k < 270:
                nr = zr * zr - zi * zi + cr
                zi = 2.0 * zr * zi + ci
                zr = nr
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

def burning_ship_frame(state, t):
    """Burning Ship — zoom dive."""
    w = 192
    h = 144
    out = [0.0] * (1 + w * h)
    zoom = (1.8 + 2.6 * (0.5 + 0.5 * math.sin(t * 0.4))) * 0.85
    cx0 = -0.45 + 0.07 * math.sin(t * 0.7)
    cy0 = -0.55 + 0.07 * math.cos(t * 0.53)
    ca = math.cos(t * 0.25)
    sa = math.sin(t * 0.25)
    for py in range(h):
        for px in range(w):
            x = (px / w - 0.5) * 2.0
            y = (py / h - 0.5) * 1.5
            zr = cx0 + (x * ca - y * sa) / zoom
            zi = cy0 + (x * sa + y * ca) / zoom
            cr = zr
            ci = zi
            k = 0
            trap = 10.0
            while k < 270:
                ar = zr
                if ar < 0.0:
                    ar = -ar
                ai = zi
                if ai < 0.0:
                    ai = -ai
                nr = ar * ar - ai * ai + cr
                zi = 2.0 * ar * ai + ci
                zr = nr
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

def tricorn_frame(state, t):
    """Tricorn — rotating conjugate fractal."""
    w = 192
    h = 144
    out = [0.0] * (1 + w * h)
    zoom = (1.5 + 0.9 * math.sin(t * 0.6)) * 0.85
    cx0 = 0 + 0.07 * math.sin(t * 0.7)
    cy0 = 0 + 0.07 * math.cos(t * 0.53)
    ca = math.cos(t * 0.45)
    sa = math.sin(t * 0.45)
    for py in range(h):
        for px in range(w):
            x = (px / w - 0.5) * 2.0
            y = (py / h - 0.5) * 1.5
            zr = cx0 + (x * ca - y * sa) / zoom
            zi = cy0 + (x * sa + y * ca) / zoom
            cr = zr
            ci = zi
            k = 0
            trap = 10.0
            while k < 240:
                nr = zr * zr - zi * zi + cr
                zi = -2.0 * zr * zi + ci
                zr = nr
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

def multibrot_frame(state, t):
    """Multibrot — power morphing."""
    w = 192
    h = 144
    out = [0.0] * (1 + w * h)
    zoom = (1.7 + 1.1 * math.cos(t * 0.5)) * 0.85
    cx0 = 0 + 0.07 * math.sin(t * 0.7)
    cy0 = 0 + 0.07 * math.cos(t * 0.53)
    ca = math.cos(t * 0.3)
    sa = math.sin(t * 0.3)
    for py in range(h):
        for px in range(w):
            x = (px / w - 0.5) * 2.0
            y = (py / h - 0.5) * 1.5
            zr = cx0 + (x * ca - y * sa) / zoom
            zi = cy0 + (x * sa + y * ca) / zoom
            cr = zr
            ci = zi
            k = 0
            trap = 10.0
            while k < 210:
                r2 = zr * zr + zi * zi
                nr = zr * r2 - 3.0 * zr * zi * zi + cr
                zi = 3.0 * zr * zr * zi - zi * zi * zi + ci
                zr = nr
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

def phoenix_frame(state, t):
    """Phoenix fractal — sweeping wings."""
    w = 192
    h = 144
    out = [0.0] * (1 + w * h)
    zoom = (1.6 + 1.3 * math.sin(t * 0.45)) * 0.85
    cx0 = 0.0 + 0.07 * math.sin(t * 0.7)
    cy0 = 0.0 + 0.07 * math.cos(t * 0.53)
    ca = math.cos(t * 0.25)
    sa = math.sin(t * 0.25)
    for py in range(h):
        for px in range(w):
            x = (px / w - 0.5) * 2.0
            y = (py / h - 0.5) * 1.5
            zr = cx0 + (x * ca - y * sa) / zoom
            zi = cy0 + (x * sa + y * ca) / zoom
            cr = 0.5667
            ci = -0.5
            k = 0
            trap = 10.0
            while k < 270:
                nr = zr * zr - zi * zi + cr + 0.45 * math.sin(t * 0.8) * zi
                zi = 2.0 * zr * zi + ci
                zr = nr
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

def newton_frame(state, t):
    """Newton fractal — rotating roots."""
    w = 192
    h = 144
    out = [0.0] * (1 + w * h)
    zoom = (2.2 + 1.4 * math.sin(t * 0.55)) * 0.85
    cx0 = 0 + 0.07 * math.sin(t * 0.7)
    cy0 = 0 + 0.07 * math.cos(t * 0.53)
    ca = math.cos(t * 0.6)
    sa = math.sin(t * 0.6)
    for py in range(h):
        for px in range(w):
            x = (px / w - 0.5) * 2.0
            y = (py / h - 0.5) * 1.5
            zr = cx0 + (x * ca - y * sa) / zoom
            zi = cy0 + (x * sa + y * ca) / zoom
            cr = 0.0
            ci = 0.0
            k = 0
            trap = 10.0
            while k < 180:
                d2 = zr * zr + zi * zi + 0.0001
                nr = zr - (zr * zr - zi * zi) / (3.0 * d2) + 0.33 * math.cos(t * 0.7)
                zi = zi + 2.0 * zr * zi / (3.0 * d2)
                zr = nr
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

def mandelbulb_slice_frame(state, t):
    """Mandelbulb slice — breathing power."""
    w = 192
    h = 144
    out = [0.0] * (1 + w * h)
    zoom = (1.9 + 1.2 * math.sin(t * 0.65)) * 0.85
    cx0 = 0 + 0.07 * math.sin(t * 0.7)
    cy0 = 0 + 0.07 * math.cos(t * 0.53)
    ca = math.cos(t * 0.2)
    sa = math.sin(t * 0.2)
    for py in range(h):
        for px in range(w):
            x = (px / w - 0.5) * 2.0
            y = (py / h - 0.5) * 1.5
            zr = cx0 + (x * ca - y * sa) / zoom
            zi = cy0 + (x * sa + y * ca) / zoom
            cr = zr
            ci = zi
            k = 0
            trap = 10.0
            while k < 180:
                r = math.sqrt(zr * zr + zi * zi) + 0.0001
                ang = math.atan2(zi, zr) * (3.0 + 2.0 * math.sin(t * 0.8))
                rp = r * r * r
                nr = rp * math.cos(ang) + cr
                zi = rp * math.sin(ang) + ci
                zr = nr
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

def celtic_frame(state, t):
    """Celtic fractal — knot zoom."""
    w = 192
    h = 144
    out = [0.0] * (1 + w * h)
    zoom = (1.6 + 2.0 * (0.5 + 0.5 * math.cos(t * 0.42))) * 0.85
    cx0 = -0.2 + 0.07 * math.sin(t * 0.7)
    cy0 = 0.1 + 0.07 * math.cos(t * 0.53)
    ca = math.cos(t * 0.35)
    sa = math.sin(t * 0.35)
    for py in range(h):
        for px in range(w):
            x = (px / w - 0.5) * 2.0
            y = (py / h - 0.5) * 1.5
            zr = cx0 + (x * ca - y * sa) / zoom
            zi = cy0 + (x * sa + y * ca) / zoom
            cr = zr
            ci = zi
            k = 0
            trap = 10.0
            while k < 240:
                nr = zr * zr - zi * zi + cr
                if nr < 0.0:
                    nr = -nr
                zi = 2.0 * zr * zi + ci
                zr = nr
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

def boids_frame(state, t):
    """Boids — flocking swarm. state=[x,y,vx,vy]*N + trail[W*H]."""
    n = 1600
    w = 192
    h = 144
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
        trail[i] = state[n * 4 + i] * 0.9
    for step in range(6):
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
            cx = math.sin(t * 0.9) * 0.55
            cy = math.cos(t * 1.13) * 0.4
            ax = (cx - xs[i]) * 2.2 - vys[i] * 1.4
            ay = (cy - ys[i]) * 2.2 + vxs[i] * 1.4
            ax += rep_x
            ay += rep_y
            vxs[i] = (vxs[i] + ax * 0.16) * 0.995
            vys[i] = (vys[i] + ay * 0.16) * 0.995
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

def pendulum_swarm_frame(state, t):
    """Double-pendulum swarm trails. state=[x,y,vx,vy]*N + trail[W*H]."""
    n = 1200
    w = 192
    h = 144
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
        trail[i] = state[n * 4 + i] * 0.9
    for step in range(8):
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
            ax = -9.0 * math.sin(xs[i] * 3.0 + t * 1.7) - 2.0 * xs[i]
            ay = -9.0 * math.cos(ys[i] * 3.0 - t * 1.3) - 2.0 * ys[i]
            ax += rep_x
            ay += rep_y
            vxs[i] = (vxs[i] + ax * 0.16) * 0.995
            vys[i] = (vys[i] + ay * 0.16) * 0.995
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

def orbital_frame(state, t):
    """Orbital mechanics — slingshot moons. state=[x,y,vx,vy]*N + trail[W*H]."""
    n = 1400
    w = 192
    h = 144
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
        trail[i] = state[n * 4 + i] * 0.9
    for step in range(6):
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
            d2 = xs[i] * xs[i] + ys[i] * ys[i] + 0.04
            inv = 1.4 / (d2 * math.sqrt(d2))
            ax = -xs[i] * inv + math.sin(t * 2.0 + i) * 0.15
            ay = -ys[i] * inv + math.cos(t * 1.7 + i) * 0.15
            ax += rep_x
            ay += rep_y
            vxs[i] = (vxs[i] + ax * 0.16) * 0.995
            vys[i] = (vys[i] + ay * 0.16) * 0.995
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

def slime_frame(state, t):
    """Slime mold — chemotaxis agents. state=[x,y,vx,vy]*N + trail[W*H]."""
    n = 1800
    w = 192
    h = 144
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
        trail[i] = state[n * 4 + i] * 0.93
    for step in range(6):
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
            a = math.atan2(ys[i], xs[i]) + 0.9 * math.sin(t * 1.4 + i * 0.01)
            ax = math.cos(a) * 3.0
            ay = math.sin(a) * 3.0
            ax += rep_x
            ay += rep_y
            vxs[i] = (vxs[i] + ax * 0.16) * 0.995
            vys[i] = (vys[i] + ay * 0.16) * 0.995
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

def starfield_frame(state, t):
    """Starfield warp — flying through stars. state=[x,y,vx,vy]*N + trail[W*H]."""
    n = 1000
    w = 192
    h = 144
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
        trail[i] = state[n * 4 + i] * 0.82
    for step in range(4):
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
            ax = xs[i] * 6.0
            ay = ys[i] * 6.0
            ax += rep_x
            ay += rep_y
            vxs[i] = (vxs[i] + ax * 0.16) * 1.02
            vys[i] = (vys[i] + ay * 0.16) * 1.02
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

def lorenz_frame(state, t):
    """Lorenz attractor — butterfly trails. state=[x,y,vx,vy]*N + trail[W*H]."""
    n = 1000
    w = 192
    h = 144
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
        trail[i] = state[n * 4 + i] * 0.94
    for step in range(8):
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
            ax = 6.0 * (ys[i] - xs[i]) * 0.14
            ay = (xs[i] * (2.2 - 0.5 * math.sin(t)) - ys[i]) * 0.9
            ax += rep_x
            ay += rep_y
            vxs[i] = (vxs[i] + ax * 0.16) * 0.995
            vys[i] = (vys[i] + ay * 0.16) * 0.995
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

def rossler_frame(state, t):
    """Rössler attractor — spiral bands. state=[x,y,vx,vy]*N + trail[W*H]."""
    n = 1000
    w = 192
    h = 144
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
        trail[i] = state[n * 4 + i] * 0.94
    for step in range(8):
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
            ax = (-ys[i] - 0.2 * math.sin(t * 0.8)) * 2.4
            ay = (xs[i] + 0.25 * ys[i]) * 2.4
            ax += rep_x
            ay += rep_y
            vxs[i] = (vxs[i] + ax * 0.16) * 0.995
            vys[i] = (vys[i] + ay * 0.16) * 0.995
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

def phyllotaxis_frame(state, t):
    """Phyllotaxis — sunflower growth. state=[x,y,vx,vy]*N + trail[W*H]."""
    n = 1600
    w = 192
    h = 144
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
    for step in range(4):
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
            a = i * 2.39996 + t * 0.55
            r = 0.04 * math.sqrt(i % 400) * (0.75 + 0.25 * math.sin(t * 1.2))
            ax = (math.cos(a) * r - xs[i]) * 8.0
            ay = (math.sin(a) * r * 0.72 - ys[i]) * 8.0
            ax += rep_x
            ay += rep_y
            vxs[i] = (vxs[i] + ax * 0.16) * 0.995
            vys[i] = (vys[i] + ay * 0.16) * 0.995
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

def life_frame(state, t):
    """Game of Life — glider soup. state = two W*H grids."""
    w = 192
    h = 144
    n = w * h
    a = [0.0] * n
    b = [0.0] * n
    for i in range(n):
        a[i] = state[i]
        b[i] = state[n + i]
    for step in range(12):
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
                cnt = 0.0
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
                nb[i] = b[i] * 0.92 + na[i] * 0.5
        for i in range(n):
            a[i] = na[i]
            b[i] = nb[i]
    out = [0.0] * (n + n + n)
    for i in range(n):
        out[i] = a[i]
        out[n + i] = b[i]
        s = b[i] * 0.7 + a[i] * 0.5
        if s > 1.0:
            s = 1.0
        if s < 0.0:
            s = 0.0
        out[n + n + i] = s
    return out

def cyclic_ca_frame(state, t):
    """Cyclic cellular automaton — spirals. state = two W*H grids."""
    w = 192
    h = 144
    n = w * h
    a = [0.0] * n
    b = [0.0] * n
    for i in range(n):
        a[i] = state[i]
        b[i] = state[n + i]
    for step in range(9):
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
                nxt = a[i] + 1.0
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
                nb[i] = na[i] / 7.0
        for i in range(n):
            a[i] = na[i]
            b[i] = nb[i]
    out = [0.0] * (n + n + n)
    for i in range(n):
        out[i] = a[i]
        out[n + i] = b[i]
        s = a[i] / 7.0
        if s > 1.0:
            s = 1.0
        if s < 0.0:
            s = 0.0
        out[n + n + i] = s
    return out

def sandpile_frame(state, t):
    """Sandpile — avalanching grains. state = two W*H grids."""
    w = 192
    h = 144
    n = w * h
    a = [0.0] * n
    b = [0.0] * n
    for i in range(n):
        a[i] = state[i]
        b[i] = state[n + i]
    for step in range(24):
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
                v = a[i] + lap_a * 0.24
                if x == w // 2 and y == h // 2:
                    v += 2.0
                if v > 4.0:
                    v -= 3.2
                na[i] = v
                nb[i] = b[i] * 0.9 + v * 0.12
        for i in range(n):
            a[i] = na[i]
            b[i] = nb[i]
    out = [0.0] * (n + n + n)
    for i in range(n):
        out[i] = a[i]
        out[n + i] = b[i]
        s = a[i] / 4.5
        if s > 1.0:
            s = 1.0
        if s < 0.0:
            s = 0.0
        out[n + n + i] = s
    return out

def heat_frame(state, t):
    """Heat diffusion — pulsing sources. state = two W*H grids."""
    w = 192
    h = 144
    n = w * h
    a = [0.0] * n
    b = [0.0] * n
    for i in range(n):
        a[i] = state[i]
        b[i] = state[n + i]
    for step in range(30):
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
                na[i] = a[i] + lap_a * 0.18
                sx = int(w * (0.5 + 0.35 * math.sin(t * 1.6)))
                sy = int(h * (0.5 + 0.35 * math.cos(t * 1.3)))
                if x == sx and y == sy:
                    na[i] += 3.0
                nb[i] = na[i]
        for i in range(n):
            a[i] = na[i]
            b[i] = nb[i]
    out = [0.0] * (n + n + n)
    for i in range(n):
        out[i] = a[i]
        out[n + i] = b[i]
        s = a[i] / (a[i] + 0.6)
        if s > 1.0:
            s = 1.0
        if s < 0.0:
            s = 0.0
        out[n + n + i] = s
    return out

def wave_eq_frame(state, t):
    """Wave equation — rippling pond. state = two W*H grids."""
    w = 192
    h = 144
    n = w * h
    a = [0.0] * n
    b = [0.0] * n
    for i in range(n):
        a[i] = state[i]
        b[i] = state[n + i]
    for step in range(18):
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
                na[i] = (a[y * w + xm] + a[y * w + xp] + a[ym * w + x] + a[yp * w + x]) * 0.5 - b[i]
                na[i] *= 0.996
                sx = int(w * (0.5 + 0.4 * math.sin(t * 1.9)))
                sy = int(h * (0.5 + 0.4 * math.sin(t * 2.7)))
                if x == sx and y == sy:
                    na[i] += 2.5
                nb[i] = a[i]
        for i in range(n):
            a[i] = na[i]
            b[i] = nb[i]
    out = [0.0] * (n + n + n)
    for i in range(n):
        out[i] = a[i]
        out[n + i] = b[i]
        s = 0.5 + a[i] * 0.45
        if s > 1.0:
            s = 1.0
        if s < 0.0:
            s = 0.0
        out[n + n + i] = s
    return out

def cloth_frame(state, t):
    """Cloth — wind-blown fabric shading. state = two W*H grids."""
    w = 192
    h = 144
    n = w * h
    a = [0.0] * n
    b = [0.0] * n
    for i in range(n):
        a[i] = state[i]
        b[i] = state[n + i]
    for step in range(15):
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
                na[i] = a[i] + lap_a * 0.22 + 0.03 * math.sin(t * 4.0 + x * 0.18)
                nb[i] = lap_a
        for i in range(n):
            a[i] = na[i]
            b[i] = nb[i]
    out = [0.0] * (n + n + n)
    for i in range(n):
        out[i] = a[i]
        out[n + i] = b[i]
        s = 0.5 + b[i] * 1.6
        if s > 1.0:
            s = 1.0
        if s < 0.0:
            s = 0.0
        out[n + n + i] = s
    return out

def brians_brain_frame(state, t):
    """Brian's Brain — firing neurons. state = two W*H grids."""
    w = 192
    h = 144
    n = w * h
    a = [0.0] * n
    b = [0.0] * n
    for i in range(n):
        a[i] = state[i]
        b[i] = state[n + i]
    for step in range(9):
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
                cnt = 0.0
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
                nb[i] = na[i] / 2.0
        for i in range(n):
            a[i] = na[i]
            b[i] = nb[i]
    out = [0.0] * (n + n + n)
    for i in range(n):
        out[i] = a[i]
        out[n + i] = b[i]
        s = a[i] / 2.0
        if s > 1.0:
            s = 1.0
        if s < 0.0:
            s = 0.0
        out[n + n + i] = s
    return out

def forest_fire_frame(state, t):
    """Forest fire — burning fronts. state = two W*H grids."""
    w = 192
    h = 144
    n = w * h
    a = [0.0] * n
    b = [0.0] * n
    for i in range(n):
        a[i] = state[i]
        b[i] = state[n + i]
    for step in range(12):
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
                burn = 0.0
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
                nb[i] = na[i] / 2.0
        for i in range(n):
            a[i] = na[i]
            b[i] = nb[i]
    out = [0.0] * (n + n + n)
    for i in range(n):
        out[i] = a[i]
        out[n + i] = b[i]
        s = a[i] / 2.0
        if s > 1.0:
            s = 1.0
        if s < 0.0:
            s = 0.0
        out[n + n + i] = s
    return out

def voronoi_frame(state, t):
    """Voronoi — morphing cells."""
    w = 192
    h = 144
    out = [0.0] * (1 + w * h)
    n = 64
    xs = [0.0] * n
    ys = [0.0] * n
    for i in range(n):
        a = t * 0.8 * (0.6 + 0.13 * i) + i * 2.39996
        r = 0.85 * (0.35 + 0.65 * ((i * 37) % 10) / 9.0)
        xs[i] = math.cos(a) * r
        ys[i] = math.sin(a * 1.0) * r * 0.72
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
                if d < best:
                    second = best
                    best = d
                elif d < second:
                    second = d
            shade = 1.0 - (second - best) * 6.0
            if shade > 1.0:
                shade = 1.0
            if shade < 0.0:
                shade = 0.0
            out[1 + py * w + px] = shade
    return out

def metaballs_frame(state, t):
    """Metaballs — merging liquid blobs."""
    w = 192
    h = 144
    out = [0.0] * (1 + w * h)
    n = 48
    xs = [0.0] * n
    ys = [0.0] * n
    for i in range(n):
        a = t * 1.0 * (0.6 + 0.13 * i) + i * 2.39996
        r = 0.85 * (0.35 + 0.65 * ((i * 37) % 10) / 9.0)
        xs[i] = math.cos(a) * r
        ys[i] = math.sin(a * 1.0) * r * 0.72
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
                acc += 0.055 / (d * d)
            shade = acc / (acc + 2.4)
            if shade > 1.0:
                shade = 1.0
            if shade < 0.0:
                shade = 0.0
            out[1 + py * w + px] = shade
    return out

def interference_frame(state, t):
    """Interference — moving wave sources."""
    w = 192
    h = 144
    out = [0.0] * (1 + w * h)
    n = 40
    xs = [0.0] * n
    ys = [0.0] * n
    for i in range(n):
        a = t * 0.7 * (0.6 + 0.13 * i) + i * 2.39996
        r = 0.85 * (0.35 + 0.65 * ((i * 37) % 10) / 9.0)
        xs[i] = math.cos(a) * r
        ys[i] = math.sin(a * 1.0) * r * 0.72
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
                acc += math.sin(d * 26.0 - t * 7.0) / (1.0 + d * 2.0)
            shade = 0.5 + acc * 0.22
            if shade > 1.0:
                shade = 1.0
            if shade < 0.0:
                shade = 0.0
            out[1 + py * w + px] = shade
    return out

def gravity_lens_frame(state, t):
    """Gravity lensing — bending rings."""
    w = 192
    h = 144
    out = [0.0] * (1 + w * h)
    n = 28
    xs = [0.0] * n
    ys = [0.0] * n
    for i in range(n):
        a = t * 0.55 * (0.6 + 0.13 * i) + i * 2.39996
        r = 0.85 * (0.35 + 0.65 * ((i * 37) % 10) / 9.0)
        xs[i] = math.cos(a) * r
        ys[i] = math.sin(a * 1.0) * r * 0.72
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
                acc += 0.10 / (d + 0.05) + 0.4 * math.sin(9.0 / (d + 0.12) - t * 3.0)
            shade = acc / (acc + 1.2)
            if shade > 1.0:
                shade = 1.0
            if shade < 0.0:
                shade = 0.0
            out[1 + py * w + px] = shade
    return out

def kaleidoscope_frame(state, t):
    """Kaleidoscope — rotating mirrors."""
    w = 192
    h = 144
    out = [0.0] * (1 + w * h)
    n = 32
    xs = [0.0] * n
    ys = [0.0] * n
    for i in range(n):
        a = t * 0.6 * (0.6 + 0.13 * i) + i * 2.39996
        r = 0.85 * (0.35 + 0.65 * ((i * 37) % 10) / 9.0)
        xs[i] = math.cos(a) * r
        ys[i] = math.sin(a * 1.0) * r * 0.72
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
                ang = math.atan2(dy, dx)
                acc += math.sin(ang * 6.0 + d * 18.0 - t * 4.0)
            shade = 0.5 + acc * 0.09
            if shade > 1.0:
                shade = 1.0
            if shade < 0.0:
                shade = 0.0
            out[1 + py * w + px] = shade
    return out

def diffraction_frame(state, t):
    """Diffraction — expanding rings."""
    w = 192
    h = 144
    out = [0.0] * (1 + w * h)
    n = 36
    xs = [0.0] * n
    ys = [0.0] * n
    for i in range(n):
        a = t * 0.5 * (0.6 + 0.13 * i) + i * 2.39996
        r = 0.85 * (0.35 + 0.65 * ((i * 37) % 10) / 9.0)
        xs[i] = math.cos(a) * r
        ys[i] = math.sin(a * 1.0) * r * 0.72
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
                acc += math.cos(d * 34.0 - t * 9.0) / (0.4 + d * 3.0)
            shade = 0.5 + acc * 0.16
            if shade > 1.0:
                shade = 1.0
            if shade < 0.0:
                shade = 0.0
            out[1 + py * w + px] = shade
    return out

def aurora_frame(state, t):
    """Aurora — flowing curtains."""
    w = 192
    h = 144
    out = [0.0] * (1 + w * h)
    n = 56
    xs = [0.0] * n
    ys = [0.0] * n
    for i in range(n):
        a = t * 0.45 * (0.6 + 0.13 * i) + i * 2.39996
        r = 0.95 * (0.35 + 0.65 * ((i * 37) % 10) / 9.0)
        xs[i] = math.cos(a) * r
        ys[i] = math.sin(a * 0.35) * r * 0.72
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
                acc += math.exp(-d * d * 5.0) * (0.6 + 0.4 * math.sin(x * 9.0 + t * 3.0 + i))
            shade = acc * 0.20
            if shade > 1.0:
                shade = 1.0
            if shade < 0.0:
                shade = 0.0
            out[1 + py * w + px] = shade
    return out

def fireflies_frame(state, t):
    """Fireflies — pulsing swarm glow."""
    w = 192
    h = 144
    out = [0.0] * (1 + w * h)
    n = 104
    xs = [0.0] * n
    ys = [0.0] * n
    for i in range(n):
        a = t * 1.25 * (0.6 + 0.13 * i) + i * 2.39996
        r = 0.85 * (0.35 + 0.65 * ((i * 37) % 10) / 9.0)
        xs[i] = math.cos(a) * r
        ys[i] = math.sin(a * 1.0) * r * 0.72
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
                acc += math.exp(-d * d * 90.0) * (0.5 + 0.5 * math.sin(t * 5.0 + i * 2.4))
            shade = acc
            if shade > 1.0:
                shade = 1.0
            if shade < 0.0:
                shade = 0.0
            out[1 + py * w + px] = shade
    return out

def plasma_waves_frame(state, t):
    """Plasma — travelling wave soup."""
    w = 192
    h = 144
    out = [0.0] * (1 + w * h)
    rot = t * 0.35
    ca = math.cos(rot)
    sa = math.sin(rot)
    zoom = 1.0
    for py in range(h):
        for px in range(w):
            x = (px / w - 0.5) * 2.0
            y = (py / h - 0.5) * 1.5
            u = (x * ca - y * sa) * zoom
            v = (x * sa + y * ca) * zoom
            acc = 0.0
            for rep in range(7):
                for k in range(14):
                    acc += math.sin((u * (1.0 + k * 0.37) + v * (1.3 - k * 0.21)) * 3.0 + t * (2.0 + k * 0.43)) * 0.07
            shade = acc * 2.7
            shade = shade - math.floor(shade)
            out[1 + py * w + px] = shade
    return out

def fbm_warp_frame(state, t):
    """Domain-warped fBm — flowing marble."""
    w = 192
    h = 144
    out = [0.0] * (1 + w * h)
    rot = t * 0.15
    ca = math.cos(rot)
    sa = math.sin(rot)
    zoom = 1.0
    for py in range(h):
        for px in range(w):
            x = (px / w - 0.5) * 2.0
            y = (py / h - 0.5) * 1.5
            u = (x * ca - y * sa) * zoom
            v = (x * sa + y * ca) * zoom
            acc = 0.0
            for rep in range(7):
                qx = u
                qy = v
                for k in range(7):
                    acc += math.sin(qx * 3.1 + t * 1.6) * math.cos(qy * 2.7 - t * 1.3) * 0.16
                    nx = qx + acc * 0.9 + 0.3 * math.sin(qy * 4.0 + t * 2.0)
                    qy = qy + acc * 0.7 + 0.3 * math.cos(qx * 4.0 - t * 1.7)
                    qx = nx
            shade = acc * 2.7
            shade = shade - math.floor(shade)
            out[1 + py * w + px] = shade
    return out

def curl_flow_frame(state, t):
    """Curl-noise flow — streaming streaks."""
    w = 192
    h = 144
    out = [0.0] * (1 + w * h)
    rot = t * 0.1
    ca = math.cos(rot)
    sa = math.sin(rot)
    zoom = 1.0
    for py in range(h):
        for px in range(w):
            x = (px / w - 0.5) * 2.0
            y = (py / h - 0.5) * 1.5
            u = (x * ca - y * sa) * zoom
            v = (x * sa + y * ca) * zoom
            acc = 0.0
            for rep in range(7):
                qx = u
                qy = v
                for k in range(18):
                    a = math.sin(qx * 2.4 + t * 1.2) + math.cos(qy * 2.1 - t)
                    qx += math.cos(a * 3.14) * 0.045
                    qy += math.sin(a * 3.14) * 0.045
                    acc += 0.05 * math.sin(qx * 12.0 - t * 3.0)
            shade = acc * 2.7
            shade = shade - math.floor(shade)
            out[1 + py * w + px] = shade
    return out

def tunnel_frame(state, t):
    """Tunnel flythrough — infinite corridor."""
    w = 192
    h = 144
    out = [0.0] * (1 + w * h)
    rot = t * 0.0
    ca = math.cos(rot)
    sa = math.sin(rot)
    zoom = 1.0
    for py in range(h):
        for px in range(w):
            x = (px / w - 0.5) * 2.0
            y = (py / h - 0.5) * 1.5
            u = (x * ca - y * sa) * zoom
            v = (x * sa + y * ca) * zoom
            acc = 0.0
            for rep in range(7):
                r = math.sqrt(u * u + v * v) + 0.03
                ang = math.atan2(v, u)
                for k in range(6):
                    acc += math.sin(6.0 / r - t * 6.0 + ang * (4.0 + k)) * 0.14
            shade = acc * 2.7
            shade = shade - math.floor(shade)
            out[1 + py * w + px] = shade
    return out

def moire_frame(state, t):
    """Moiré — rotating grid interference."""
    w = 192
    h = 144
    out = [0.0] * (1 + w * h)
    rot = t * 0.0
    ca = math.cos(rot)
    sa = math.sin(rot)
    zoom = 1.0
    for py in range(h):
        for px in range(w):
            x = (px / w - 0.5) * 2.0
            y = (py / h - 0.5) * 1.5
            u = (x * ca - y * sa) * zoom
            v = (x * sa + y * ca) * zoom
            acc = 0.0
            for rep in range(7):
                for k in range(8):
                    a = t * (0.5 + k * 0.16)
                    acc += math.sin((u * math.cos(a) + v * math.sin(a)) * (26.0 + k * 3.0)) * 0.11
            shade = acc * 2.7
            shade = shade - math.floor(shade)
            out[1 + py * w + px] = shade
    return out

def hex_pulse_frame(state, t):
    """Hex tiling — pulsing honeycomb."""
    w = 192
    h = 144
    out = [0.0] * (1 + w * h)
    rot = t * 0.2
    ca = math.cos(rot)
    sa = math.sin(rot)
    zoom = 1.0
    for py in range(h):
        for px in range(w):
            x = (px / w - 0.5) * 2.0
            y = (py / h - 0.5) * 1.5
            u = (x * ca - y * sa) * zoom
            v = (x * sa + y * ca) * zoom
            acc = 0.0
            for rep in range(7):
                hx = u * 5.0
                hy = v * 5.0
                for k in range(9):
                    ox = (k % 3 - 1) * 1.0
                    oy = (k // 3 - 1) * 0.87
                    d = math.sqrt((hx - ox) * (hx - ox) + (hy - oy) * (hy - oy))
                    acc += math.sin(d * 9.0 - t * 5.0) * 0.12
            shade = acc * 2.7
            shade = shade - math.floor(shade)
            out[1 + py * w + px] = shade
    return out

def truchet_frame(state, t):
    """Truchet tiles — flowing maze."""
    w = 192
    h = 144
    out = [0.0] * (1 + w * h)
    rot = t * 0.0
    ca = math.cos(rot)
    sa = math.sin(rot)
    zoom = 1.0
    for py in range(h):
        for px in range(w):
            x = (px / w - 0.5) * 2.0
            y = (py / h - 0.5) * 1.5
            u = (x * ca - y * sa) * zoom
            v = (x * sa + y * ca) * zoom
            acc = 0.0
            for rep in range(7):
                tx = math.floor(u * 4.0 + t * 1.4)
                ty = math.floor(v * 4.0)
                fx = u * 4.0 + t * 1.4 - tx - 0.5
                fy = v * 4.0 - ty - 0.5
                flip = math.sin(tx * 12.9898 + ty * 78.233) * 43758.5453
                flip = flip - math.floor(flip)
                for k in range(10):
                    if flip > 0.5:
                        fx = -fx
                    d = math.sqrt((fx - 0.5) * (fx - 0.5) + (fy - 0.5) * (fy - 0.5))
                    acc += math.sin((d - 0.5) * 22.0 - t * 3.0) * 0.09
            shade = acc * 2.7
            shade = shade - math.floor(shade)
            out[1 + py * w + px] = shade
    return out

def ocean_frame(state, t):
    """Ocean — Gerstner wave shading."""
    w = 192
    h = 144
    out = [0.0] * (1 + w * h)
    rot = t * 0.05
    ca = math.cos(rot)
    sa = math.sin(rot)
    zoom = 1.0
    for py in range(h):
        for px in range(w):
            x = (px / w - 0.5) * 2.0
            y = (py / h - 0.5) * 1.5
            u = (x * ca - y * sa) * zoom
            v = (x * sa + y * ca) * zoom
            acc = 0.0
            for rep in range(7):
                hgt = 0.0
                for k in range(12):
                    a = k * 0.52
                    hgt += math.sin((u * math.cos(a) + v * math.sin(a)) * (4.0 + k * 0.8) - t * (2.4 + k * 0.31)) / (1.0 + k * 0.35)
                acc = hgt * 0.24
            shade = acc * 2.7
            shade = shade - math.floor(shade)
            out[1 + py * w + px] = shade
    return out

def phase_portrait_frame(state, t):
    """Complex phase portrait — spinning zeros."""
    w = 192
    h = 144
    out = [0.0] * (1 + w * h)
    rot = t * 0.3
    ca = math.cos(rot)
    sa = math.sin(rot)
    zoom = 1.0
    for py in range(h):
        for px in range(w):
            x = (px / w - 0.5) * 2.0
            y = (py / h - 0.5) * 1.5
            u = (x * ca - y * sa) * zoom
            v = (x * sa + y * ca) * zoom
            acc = 0.0
            for rep in range(7):
                zr = u
                zi = v
                for k in range(6):
                    nr = zr * zr - zi * zi - 0.7 + 0.3 * math.sin(t * 1.1 + k)
                    zi = 2.0 * zr * zi + 0.3 * math.cos(t * 0.9 + k)
                    zr = nr * 0.72
                acc = math.atan2(zi, zr) / 6.28318 + 0.35 * math.sin(math.sqrt(zr * zr + zi * zi) * 3.0 - t * 3.0)
            shade = acc * 2.7
            shade = shade - math.floor(shade)
            out[1 + py * w + px] = shade
    return out

def prime_spiral_frame(state, t):
    """Prime spiral — rotating number field."""
    w = 192
    h = 144
    out = [0.0] * (1 + w * h)
    rot = t * 0.0
    ca = math.cos(rot)
    sa = math.sin(rot)
    zoom = 1.0
    for py in range(h):
        for px in range(w):
            x = (px / w - 0.5) * 2.0
            y = (py / h - 0.5) * 1.5
            u = (x * ca - y * sa) * zoom
            v = (x * sa + y * ca) * zoom
            acc = 0.0
            for rep in range(7):
                r = math.sqrt(u * u + v * v)
                ang = math.atan2(v, u) + t * 0.8
                n = r * 42.0
                acc = 0.0
                for k in range(12):
                    acc += math.sin(n * (1.0 + k * 0.13) + ang * (3.0 + k) - t * 2.0) * 0.075
            shade = acc * 2.7
            shade = shade - math.floor(shade)
            out[1 + py * w + px] = shade
    return out

def sdf_torus_frame(state, t):
    """Raymarched torus knot — tumbling."""
    w = 192
    h = 144
    out = [0.0] * (1 + w * h)
    ca = math.cos(t * 0.5)
    sa = math.sin(t * 0.5)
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
                q = math.sqrt(rx * rx + rz * rz) - 0.85
                d = math.sqrt(q * q + y * y) - 0.34
                d2 = math.sqrt(x * x + (y - 0.55 * math.sin(t * 1.6)) * (y - 0.55 * math.sin(t * 1.6)) + z * z) - 0.42
                if d2 < d:
                    d = d2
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

def sdf_fold_frame(state, t):
    """Raymarched fractal fold — infinite boxes."""
    w = 192
    h = 144
    out = [0.0] * (1 + w * h)
    ca = math.cos(t * 0.35)
    sa = math.sin(t * 0.35)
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
                px2 = rx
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
                d = (math.sqrt(px2 * px2 + py2 * py2 + pz2 * pz2) - 0.7) / s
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

def sdf_terrain_frame(state, t):
    """Raymarched terrain — flying over peaks."""
    w = 192
    h = 144
    out = [0.0] * (1 + w * h)
    ca = math.cos(t * 0.12)
    sa = math.sin(t * 0.12)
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
                hgt = 0.35 * math.sin(rx * 2.2 + t * 1.8) * math.cos(rz * 1.9 - t * 1.2) + 0.18 * math.sin(rx * 5.0 - t * 2.6)
                d = y + 0.75 - hgt
                d2 = math.sqrt(x * x + (y - 0.5) * (y - 0.5) + z * z) - 0.38
                if d2 < d:
                    d = d2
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

def sdf_gyroid_frame(state, t):
    """Raymarched gyroid — morphing lattice."""
    w = 192
    h = 144
    out = [0.0] * (1 + w * h)
    ca = math.cos(t * 0.45)
    sa = math.sin(t * 0.45)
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
                gx = rx * 2.6
                gy = y * 2.6
                gz = rz * 2.6
                d = abs(math.sin(gx) * math.cos(gy) + math.sin(gy) * math.cos(gz) + math.sin(gz) * math.cos(gx)) * 0.22 - 0.03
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

def epicycles_frame(state, t):
    """Fourier epicycles — drawing with circles. state=[x,y,vx,vy]*N + trail[W*H]."""
    n = 840
    w = 192
    h = 144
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
        trail[i] = state[n * 4 + i] * 0.94
    for step in range(4):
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
            a = t * 1.6 + i * 0.012
            tx = 0.55 * math.cos(a) + 0.3 * math.cos(a * 3.0 + 1.0) + 0.16 * math.cos(a * 7.0)
            ty = 0.55 * math.sin(a) + 0.3 * math.sin(a * 3.0 + 1.0) + 0.16 * math.sin(a * 7.0)
            ax = (tx - xs[i]) * 14.0
            ay = (ty - ys[i]) * 14.0
            ax += rep_x
            ay += rep_y
            vxs[i] = (vxs[i] + ax * 0.16) * 0.995
            vys[i] = (vys[i] + ay * 0.16) * 0.995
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

def lissajous_frame(state, t):
    """Lissajous field — weaving curves."""
    w = 192
    h = 144
    out = [0.0] * (1 + w * h)
    rot = t * 0.12
    ca = math.cos(rot)
    sa = math.sin(rot)
    zoom = 1.0
    for py in range(h):
        for px in range(w):
            x = (px / w - 0.5) * 2.0
            y = (py / h - 0.5) * 1.5
            u = (x * ca - y * sa) * zoom
            v = (x * sa + y * ca) * zoom
            acc = 0.0
            for rep in range(7):
                for k in range(16):
                    acc += math.exp(-abs(v - 0.62 * math.sin(u * (2.0 + k * 0.23) + t * (1.8 + k * 0.17))) * 7.0) * 0.11
            shade = acc * 2.7
            shade = shade - math.floor(shade)
            out[1 + py * w + px] = shade
    return out

def bifurcation_frame(state, t):
    """Bifurcation — logistic map sweep."""
    w = 192
    h = 144
    out = [0.0] * (1 + w * h)
    rot = t * 0.0
    ca = math.cos(rot)
    sa = math.sin(rot)
    zoom = 1.0
    for py in range(h):
        for px in range(w):
            x = (px / w - 0.5) * 2.0
            y = (py / h - 0.5) * 1.5
            u = (x * ca - y * sa) * zoom
            v = (x * sa + y * ca) * zoom
            acc = 0.0
            for rep in range(7):
                r = 2.6 + (u + 1.0) * 0.72
                xv = 0.5
                for k in range(70):
                    xv = r * xv * (1.0 - xv)
                acc = math.exp(-abs(v * 0.5 + 0.38 - xv) * 26.0) + 0.25 * math.sin(t * 2.0 + u * 4.0)
            shade = acc * 2.7
            shade = shade - math.floor(shade)
            out[1 + py * w + px] = shade
    return out

def collatz_field_frame(state, t):
    """Collatz field — hailstone terrain."""
    w = 192
    h = 144
    out = [0.0] * (1 + w * h)
    rot = t * 0.15
    ca = math.cos(rot)
    sa = math.sin(rot)
    zoom = 1.0
    for py in range(h):
        for px in range(w):
            x = (px / w - 0.5) * 2.0
            y = (py / h - 0.5) * 1.5
            u = (x * ca - y * sa) * zoom
            v = (x * sa + y * ca) * zoom
            acc = 0.0
            for rep in range(7):
                n = int(40.0 + 90.0 * (u + 1.0) + 40.0 * math.sin(t + v * 3.0))
                steps = 0
                while n > 1 and steps < 160:
                    if n % 2 == 0:
                        n = n // 2
                    else:
                        n = 3 * n + 1
                    steps += 1
                acc = steps / 160.0 + 0.3 * math.sin(v * 9.0 - t * 3.0)
            shade = acc * 2.7
            shade = shade - math.floor(shade)
            out[1 + py * w + px] = shade
    return out
