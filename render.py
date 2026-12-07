#!/usr/bin/env python3
"""Render 'Astral Age' — 60s vertical 80s New Age space-magic video.
Pure numpy renderer at 540x960, upscaled to 1080x1920 by ffmpeg.
8 shots x 7.5s; sampled stills land at each shot's centre.
"""
import math
import subprocess
import sys

import numpy as np

W, H = 540, 960
FPS = 24
DUR = 60.0
NFRAMES = int(FPS * DUR)

rng = np.random.default_rng(7)

# Aspect-corrected display coords: x in [0,9], y in [0,16]
yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
X = xx / W          # 0..1
Y = yy / H          # 0..1, 0 = top
XD = X * 9.0
YD = Y * 16.0


def smooth(a, b, x):
    t = np.clip((x - a) / (b - a), 0.0, 1.0)
    return t * t * (3 - 2 * t)


def nebula(xd, yd, t, c1, c2, c3, freq=1.0):
    """Dreamy layered nebula field. Returns RGB float array (H,W,3) 0..1."""
    n = (0.45 * np.sin(1.15 * freq * xd + 0.9 * freq * yd + 0.21 * t)
         + 0.35 * np.sin(2.3 * freq * xd - 1.7 * freq * yd - 0.13 * t + 1.3)
         + 0.28 * np.sin(4.1 * freq * xd + 3.3 * freq * yd + 0.31 * t + 2.1)
         + 0.18 * np.sin(7.9 * freq * xd - 6.2 * freq * yd - 0.17 * t + 4.0)
         + 0.22 * np.sin(3.7 * freq * xd + 5.1 * freq * yd
                         + 1.3 * freq * xd * yd * 0.6 + 0.4 * t + 0.7))
    n = 0.5 + 0.5 * n
    # vertical falloff: brighter band in upper-mid sky
    band = np.exp(-((yd - 6.5) ** 2) / 26.0)
    m = np.clip(n * (0.55 + 0.65 * band), 0, 1)
    r = c1[0] * (1 - m) + c2[0] * m + c3[0] * m * m * 0.35
    g = c1[1] * (1 - m) + c2[1] * m + c3[1] * m * m * 0.35
    b = c1[2] * (1 - m) + c2[2] * m + c3[2] * m * m * 0.35
    return np.stack([r, g, b], axis=-1)


def make_star_layer(count, size, bright):
    layer = np.zeros((H, W), dtype=np.float32)
    xs = rng.integers(0, W, count)
    ys = rng.integers(0, H, count)
    for x, y in zip(xs, ys):
        s = rng.uniform(0.5, 1.0) * bright
        x0, x1 = max(0, x - size), min(W, x + size + 1)
        y0, y1 = max(0, y - size), min(H, y + size + 1)
        gy, gx = np.mgrid[y0 - y:y1 - y, x0 - x:x1 - x]
        layer[y0:y1, x0:x1] += s * np.exp(-(gx ** 2 + gy ** 2) / 1.2)
    return np.clip(layer, 0, 1.5)


STAR_LAYERS = [make_star_layer(260, 1, 0.9), make_star_layer(90, 2, 1.2),
               make_star_layer(26, 3, 1.5)]


def add_stars(img, t):
    for i, layer in enumerate(STAR_LAYERS):
        tw = 0.55 + 0.45 * np.sin(t * (0.7 + 0.5 * i) + i * 2.1)
        img += layer[..., None] * tw
    return img


def glow_spot(img, cx, cy, radius, color, strength):
    """Radial glow centred at display coords (cx, cy)."""
    d2 = ((XD - cx) ** 2 + (YD - cy) ** 2) / (radius ** 2)
    g = np.exp(-d2 * 2.2) * strength
    return img + g[..., None] * np.array(color, dtype=np.float32)


def ring(img, cx, cy, R, width, color, t, runes=0, rot_speed=0.0, alpha=1.0):
    r = np.sqrt((XD - cx) ** 2 + (YD - cy) ** 2)
    band = np.exp(-((r - R) ** 2) / (width ** 2))
    if runes:
        ang = np.arctan2(YD - cy, XD - cx)
        rune = 0.55 + 0.45 * np.sin(runes * ang + t * rot_speed)
        band = band * (0.35 + 0.65 * rune)
    # chrome sheen: brighter on upper-left arc
    sheen = 0.6 + 0.4 * np.sin(np.arctan2(YD - cy, XD - cx) + 0.9)
    return img + (band * sheen * alpha)[..., None] * np.array(color, dtype=np.float32)


def sigil_circle(img, cx, cy, R, t, color=(0.85, 0.95, 1.0)):
    img = ring(img, cx, cy, R, 0.10, color, t, runes=24, rot_speed=0.35)
    img = ring(img, cx, cy, R * 0.72, 0.07, color, t, runes=12, rot_speed=-0.5)
    img = ring(img, cx, cy, R * 0.45, 0.06, color, t, runes=8, rot_speed=0.7)
    # rune ticks
    ang = np.arctan2(YD - cy, XD - cx)
    r = np.sqrt((XD - cx) ** 2 + (YD - cy) ** 2)
    ticks = ((np.abs(np.sin(12 * ang + t * 0.3)) > 0.93)
             & (np.abs(r - R * 0.86) < 0.09)).astype(np.float32)
    return img + ticks[..., None] * np.array(color, dtype=np.float32) * 0.8


def ground(img, horizon_y, col_top, col_bot):
    """Dark reflective floor below horizon_y (display units)."""
    m = smooth(horizon_y, horizon_y + 0.6, YD)
    grad = np.clip((YD - horizon_y) / 5.0, 0, 1)[..., None]
    floor = (np.array(col_top) * (1 - grad) + np.array(col_bot) * grad)
    img = img * (1 - m[..., None]) + floor * m[..., None]
    # horizon glow line
    line = np.exp(-((YD - horizon_y) ** 2) / 0.02)
    img += line[..., None] * np.array([0.45, 0.55, 0.9], dtype=np.float32)
    return img


def traveller(img, fx, fy, hh, t, facing=0, staff=False, reach=False):
    """Hooded traveller silhouette. (fx, fy) = feet pos in display units,
    hh = height in display units. facing: 0 = back to camera, 1 = front."""
    # cloak: tapered, flaring to the ground
    shoulder_y = fy - hh * 0.78
    cloak_len = fy - shoulder_y
    rel = np.clip((YD - shoulder_y) / max(cloak_len, 1e-6), 0, 1)
    half_w = hh * (0.20 + 0.16 * rel)
    cloak = (np.abs(XD - fx) < half_w) & (YD >= shoulder_y) & (YD <= fy)
    # hood: circle
    hy = fy - hh * 0.86
    hood_r = hh * 0.15
    hood = ((XD - fx) ** 2 + (YD - hy) ** 2) < hood_r ** 2
    body = cloak | hood
    # silhouette colour: near-black violet
    sil = np.array([0.03, 0.02, 0.07], dtype=np.float32)
    img = np.where(body[..., None], sil, img)
    # face shadow + glowing eyes (front facing)
    if facing:
        face = ((XD - fx) ** 2 / (hood_r * 0.62) ** 2
                + (YD - (hy + hood_r * 0.08)) ** 2 / (hood_r * 0.7) ** 2) < 1
        img = np.where(face[..., None], np.array([0.0, 0.0, 0.02]), img)
        for sgn in (-1, 1):
            ex, ey = fx + sgn * hood_r * 0.28, hy + hood_r * 0.05
            img = glow_spot(img, ex, ey, hood_r * 0.22,
                            (0.7, 0.95, 1.0), 1.4)
        # forehead sigil
        img = glow_spot(img, fx, hy - hood_r * 0.28, hood_r * 0.18,
                        (1.0, 0.8, 0.4), 1.1)
    # rim light on the left edge
    rim = body & ~np.roll(body, 2, axis=1)
    img = np.where(rim[..., None],
                   np.array([0.55, 0.75, 1.0], dtype=np.float32), img)
    # staff with glowing orb
    if staff:
        sx = fx + hh * 0.42
        staff_m = (np.abs(XD - sx) < 0.035) & (YD >= fy - hh * 1.05) & (YD <= fy)
        img = np.where(staff_m[..., None],
                       np.array([0.35, 0.3, 0.45], dtype=np.float32), img)
        img = glow_spot(img, sx, fy - hh * 1.08, 0.35, (0.65, 0.9, 1.0), 0.9)
    # reaching arm toward the portal (last shot)
    if reach:
        ax0, ay0 = fx + hh * 0.10, fy - hh * 0.62
        ax1, ay1 = fx + hh * 0.62, fy - hh * 0.86
        d = np.abs((ay1 - ay0) * XD - (ax1 - ax0) * YD
                   + ax1 * ay0 - ay1 * ax0) / math.hypot(ax1 - ax0, ay1 - ay0)
        seg = (np.minimum(XD, np.maximum(XD, 0)) >= min(ax0, ax1))  # dummy keep
        arm = (d < 0.09) & (XD >= ax0 - 0.05) & (XD <= ax1 + 0.05) \
            & (YD >= min(ay0, ay1) - 0.05) & (YD <= max(ay0, ay1) + 0.05)
        img = np.where(arm[..., None], sil, img)
        img = glow_spot(img, ax1, ay1, 0.3, (1.0, 0.9, 0.6), 1.2)
    return img


def pyramid(img, cx, cy, size, t):
    """Floating chrome pyramid (triangle) with moving sheen."""
    # triangle vertices: apex top, base corners
    apex = (cx, cy - size)
    bl = (cx - size * 0.85, cy + size * 0.55)
    br = (cx + size * 0.85, cy + size * 0.55)
    # barycentric-ish: inside if below apex edges and above base
    left = (YD - apex[1]) / (bl[1] - apex[1]) >= np.abs(XD - cx) / (size * 0.85 + 1e-9)
    inside = left & (YD <= bl[1]) & (YD >= apex[1])
    # chrome gradient: bright band sweeping with time
    sheen = 0.25 + 0.75 * np.clip(
        1 - np.abs((XD - cx) * 0.8 + (YD - cy) * 0.4 - math.sin(t * 0.4) * 1.2), 0, 1)
    face = np.stack([0.55 * sheen + 0.15, 0.6 * sheen + 0.18,
                     0.85 * sheen + 0.25], axis=-1)
    img = np.where(inside[..., None], face, img)
    # edge glow
    edge = inside & ~np.roll(inside, 1, axis=0)
    img = np.where(edge[..., None], np.array([0.9, 0.95, 1.0]), img)
    return img


def crystals(img, t):
    """Cluster of glowing crystal shards rising from the bottom."""
    base_y = 16.0
    for (cx, hgt, wdt, hue) in [(2.2, 5.2, 0.9, (0.75, 0.4, 1.0)),
                                (4.5, 7.0, 1.2, (0.4, 0.85, 1.0)),
                                (6.8, 4.4, 0.8, (1.0, 0.55, 0.85)),
                                (3.4, 3.4, 0.6, (0.6, 0.9, 0.7))]:
        # diamond shard: |x-cx|/w + |y-(base-h/2)|/(h/2) < 1, bottom half
        cy = base_y - hgt / 2
        d = np.abs(XD - cx) / wdt + np.abs(YD - cy) / (hgt / 2)
        inside = d < 1
        grad = np.clip(1 - d, 0, 1)
        pulse = 0.75 + 0.25 * math.sin(t * 0.8 + cx)
        col = (0.35 + 0.65 * grad)[..., None] * np.array(hue, dtype=np.float32) * pulse
        img = np.where(inside[..., None], col + img * 0.25, img)
        # facet line (dim, tinted)
        facet = (np.abs(XD - cx) < 0.03) & (YD > cy - hgt / 2) & (YD < base_y)
        img = np.where(facet[..., None],
                       np.array([0.55, 0.6, 0.7], dtype=np.float32), img)
    return img


def planet(img, cx, cy, R, t):
    d = np.sqrt((XD - cx) ** 2 + (YD - cy) ** 2)
    inside = d < R
    bands = 0.5 + 0.5 * np.sin(YD * 4.5 + 0.8 * np.sin(XD * 2.0 + t * 0.1))
    col = np.stack([0.45 + 0.35 * bands, 0.30 + 0.30 * bands,
                    0.55 + 0.25 * bands], axis=-1)
    # night side
    shade = smooth(-0.4, 0.9, (XD - cx) / R)
    col = col * (0.25 + 0.75 * shade)[..., None]
    img = np.where(inside[..., None], col, img)
    # ring: tilted ellipse band
    ex = (XD - cx) / (R * 1.9)
    ey = (YD - cy + 0.35) / (R * 0.45)
    er = np.sqrt(ex ** 2 + ey ** 2)
    ringb = np.exp(-((er - 1.0) ** 2) / 0.004) * (YD > cy - 0.2)
    img = img + ringb[..., None] * np.array([0.9, 0.85, 0.7], dtype=np.float32) * 0.8
    # terminator glow
    img = glow_spot(img, cx - R * 0.7, cy - R * 0.5, R * 0.8,
                    (0.8, 0.6, 1.0), 0.5)
    return img


def spire(img, cx, base_y, hgt, t):
    wdt = 0.55
    inside = (np.abs(XD - cx) < wdt * (1 - (base_y - YD) / hgt * 0.7)) \
        & (YD <= base_y) & (YD >= base_y - hgt)
    sheen = 0.3 + 0.7 * np.clip(1 - np.abs(XD - cx) * 2.0, 0, 1)
    col = np.stack([0.6 * sheen + 0.1, 0.65 * sheen + 0.12,
                    0.9 * sheen + 0.2], axis=-1)
    img = np.where(inside[..., None], col, img)
    img = glow_spot(img, cx, base_y - hgt - 0.2, 0.7, (0.7, 0.9, 1.0), 1.0)
    return img


# ---- 5x7 bitmap font for the title (letters needed) ----
FONT = {
    'A': ["01110", "10001", "10001", "11111", "10001", "10001", "10001"],
    'S': ["01111", "10000", "10000", "01110", "00001", "00001", "11110"],
    'T': ["11111", "00100", "00100", "00100", "00100", "00100", "00100"],
    'R': ["11110", "10001", "10001", "11110", "10100", "10010", "10001"],
    'L': ["10000", "10000", "10000", "10000", "10000", "10000", "11111"],
    'G': ["01110", "10001", "10000", "10111", "10001", "10001", "01111"],
    'E': ["11111", "10000", "10000", "11110", "10000", "10000", "11111"],
    ' ': ["00000"] * 7,
}


def draw_text(img, text, cx, top_y, scale, color):
    """Draw bitmap text centred at display x=cx, top at y=top_y (display units).
    scale = display units per pixel."""
    total_w = sum(len(FONT.get(c, FONT[' '])[0]) + 1 for c in text) - 1
    x0 = cx - total_w * scale / 2
    for ci, ch in enumerate(text):
        glyph = FONT.get(ch, FONT[' '])
        gx = x0 + sum(len(FONT.get(c, FONT[' '])[0]) + 1 for c in text[:ci]) * scale
        for r, row in enumerate(glyph):
            for cc, bit in enumerate(row):
                if bit == '1':
                    px = gx + cc * scale
                    py = top_y + r * scale
                    m = (np.abs(XD - px - scale / 2) < scale / 2) & \
                        (np.abs(YD - py - scale / 2) < scale / 2)
                    img = np.where(m[..., None],
                                   np.array(color, dtype=np.float32), img)
    return img


def vignette(img):
    d2 = ((XD - 4.5) / 5.2) ** 2 + ((YD - 8.0) / 9.5) ** 2
    return img * (1 - 0.32 * np.clip(d2 - 0.55, 0, 1))[..., None]


def frame(t):
    shot = min(int(t // 7.5), 7)
    st = t - shot * 7.5          # time inside shot
    p = st / 7.5                 # 0..1 progress
    zoom = 1.0 + 0.05 * p
    # slow drift per shot
    drift = (shot % 2) * 0.3 - 0.15
    # apply zoom/drift by remapping coords used by nebula only (cheap)
    xd = (XD - 4.5) / zoom + 4.5 + drift * p
    yd = (YD - 8.0) / zoom + 8.0
    img = np.zeros((H, W, 3), dtype=np.float32)

    if shot == 0:
        img = nebula(xd, yd, t, (0.05, 0.02, 0.12), (0.45, 0.15, 0.55),
                     (0.95, 0.45, 0.75))
        img = add_stars(img, t)
        img = sigil_circle(img, 4.5, 6.2, 3.4, t)
        img = glow_spot(img, 4.5, 6.2, 3.0, (0.55, 0.35, 0.9), 0.55)
        img = ground(img, 11.5, (0.10, 0.06, 0.20), (0.02, 0.01, 0.05))
        img = traveller(img, 4.5, 12.6, 4.6, t, facing=0, staff=True)
        img = glow_spot(img, 4.5, 8.2, 1.6, (0.7, 0.85, 1.0), 0.35)
        # title
        glow = 0.75 + 0.25 * math.sin(t * 1.2)
        img = draw_text(img, "ASTRAL AGE", 4.5, 14.3, 0.13,
                        (1.0 * glow, 0.9 * glow, 0.75 * glow))
    elif shot == 1:
        img = nebula(xd, yd, t, (0.02, 0.05, 0.14), (0.10, 0.35, 0.60),
                     (0.85, 0.55, 0.95))
        img = add_stars(img, t)
        img = pyramid(img, 4.5, 6.8, 2.6, t)
        img = ring(img, 4.5, 6.8, 3.6, 0.08, (0.7, 0.95, 1.0), t,
                   runes=16, rot_speed=0.4)
        img = ring(img, 4.5, 6.8, 4.3, 0.06, (0.95, 0.7, 1.0), t,
                   runes=0, rot_speed=0.0, alpha=0.7)
        img = glow_spot(img, 4.5, 6.8, 2.5, (0.5, 0.8, 1.0), 0.6)
        img = ground(img, 12.0, (0.06, 0.10, 0.22), (0.01, 0.02, 0.06))
        img = glow_spot(img, 4.5, 13.6, 1.6, (0.5, 0.75, 1.0), 0.35)
        # shooting star
        sx = 1.5 + p * 6.0
        sy = 2.5 + p * 2.2
        d = np.abs((YD - sy) - 0.35 * (XD - sx))
        streak = np.exp(-(d ** 2) / 0.01) * np.exp(-((XD - sx) ** 2) / 1.2)
        img += streak[..., None] * np.array([1.0, 1.0, 0.9], dtype=np.float32)
    elif shot == 2:
        img = nebula(xd, yd, t, (0.10, 0.02, 0.14), (0.65, 0.15, 0.55),
                     (0.30, 0.85, 0.90))
        img = add_stars(img, t)
        img = crystals(img, t)
        img = sigil_circle(img, 4.5, 5.0, 2.6, t, color=(1.0, 0.75, 0.9))
        img = glow_spot(img, 4.5, 5.0, 2.2, (0.9, 0.5, 0.8), 0.5)
        img = ground(img, 13.2, (0.12, 0.05, 0.18), (0.03, 0.01, 0.06))
    elif shot == 3:
        img = nebula(xd, yd, t, (0.04, 0.03, 0.14), (0.35, 0.20, 0.65),
                     (0.95, 0.60, 0.45))
        img = add_stars(img, t)
        # chrome bridge: perspective band converging to portal
        bridge = (np.abs(XD - 4.5) < (0.9 + (YD - 9.0) * 0.28)) & (YD >= 9.0)
        sheen = 0.35 + 0.4 * np.clip(np.sin(YD * 2.2 - t * 2.0), 0, 1)
        col = np.stack([0.55 * sheen + 0.1, 0.6 * sheen + 0.12,
                        0.9 * sheen + 0.2], axis=-1)
        img = np.where(bridge[..., None], col, img)
        # portal glow at the far end
        img = glow_spot(img, 4.5, 8.6, 1.8, (1.0, 0.75, 0.45), 0.8)
        img = ring(img, 4.5, 8.6, 1.1, 0.10, (1.0, 0.85, 0.55), t,
                   runes=12, rot_speed=0.6)
        # small traveller walking mid-bridge, grows slightly as he nears
        fx = 4.5
        fy = 10.2 + p * 0.9
        hh = 1.5 + p * 0.5
        img = traveller(img, fx, fy, hh, t, facing=0, staff=True)
        img = ground(img, 13.8, (0.08, 0.05, 0.18), (0.02, 0.01, 0.05))
    elif shot == 4:
        img = nebula(xd, yd, t, (0.06, 0.02, 0.16), (0.55, 0.25, 0.70),
                     (1.0, 0.65, 0.35))
        img = add_stars(img, t)
        img = glow_spot(img, 4.5, 7.6, 3.4, (1.0, 0.7, 0.4), 0.5)
        img = ring(img, 4.5, 7.6, 2.9, 0.16, (1.0, 0.85, 0.55), t,
                   runes=20, rot_speed=0.5)
        img = ring(img, 4.5, 7.6, 2.2, 0.10, (1.0, 0.95, 0.8), t,
                   runes=12, rot_speed=-0.7)
        # swirling core
        core = np.exp(-(((XD - 4.5) ** 2 + (YD - 7.6) ** 2)) / 1.6)
        img += core[..., None] * np.array([1.0, 0.9, 0.7], dtype=np.float32) * 0.45
        img = ground(img, 12.4, (0.10, 0.06, 0.20), (0.02, 0.01, 0.05))
        img = traveller(img, 4.5, 13.4, 3.4, t, facing=0, staff=False)
    elif shot == 5:
        img = nebula(xd, yd, t, (0.10, 0.02, 0.16), (0.70, 0.20, 0.55),
                     (0.35, 0.80, 0.95))
        img = add_stars(img, t)
        # soft bokeh orbs
        for (bx, by, br, bc) in [(1.8, 4.0, 0.9, (0.8, 0.5, 1.0)),
                                 (7.2, 3.2, 1.1, (0.5, 0.8, 1.0)),
                                 (7.6, 9.5, 0.8, (1.0, 0.7, 0.6)),
                                 (1.4, 10.5, 0.7, (0.6, 0.9, 1.0))]:
            img = glow_spot(img, bx, by, br, bc, 0.28)
        img = sigil_circle(img, 4.5, 7.0, 3.8, t, color=(0.9, 0.8, 1.0))
        img = traveller(img, 4.5, 13.8, 7.2, t, facing=1, staff=False)
        img = ground(img, 14.2, (0.10, 0.05, 0.18), (0.02, 0.01, 0.05))
    elif shot == 6:
        img = nebula(xd, yd, t, (0.02, 0.04, 0.15), (0.15, 0.30, 0.60),
                     (0.90, 0.50, 0.85))
        img = add_stars(img, t)
        img = planet(img, 4.5, 4.6, 2.6, t)
        img = spire(img, 4.5, 13.6, 6.2, t)
        img = traveller(img, 4.5, 13.6, 1.6, t, facing=0, staff=True)
        img = ground(img, 13.6, (0.08, 0.06, 0.20), (0.01, 0.01, 0.04))
    else:  # shot 7: the traveller returns, turning to camera, portal light
        img = nebula(xd, yd, t, (0.08, 0.02, 0.14), (0.60, 0.25, 0.60),
                     (1.0, 0.75, 0.40))
        img = add_stars(img, t)
        burst = 0.8 + 0.4 * p
        img = glow_spot(img, 6.6, 7.0, 3.2 * burst, (1.0, 0.8, 0.45), 0.6)
        img = ring(img, 6.6, 7.0, 2.4, 0.14, (1.0, 0.85, 0.55), t,
                   runes=20, rot_speed=0.6)
        img = ring(img, 6.6, 7.0, 1.8, 0.09, (1.0, 0.95, 0.8), t,
                   runes=12, rot_speed=-0.8)
        img = ground(img, 12.2, (0.12, 0.07, 0.20), (0.02, 0.01, 0.05))
        img = traveller(img, 3.6, 13.4, 5.2, t, facing=1, staff=False,
                        reach=True)
        img = glow_spot(img, 3.6, 8.6, 1.4, (1.0, 0.9, 0.6), 0.3)

    img = vignette(img)
    # gentle grain
    img += rng.normal(0, 0.012, (H, W, 1)).astype(np.float32)
    return np.clip(img * 255, 0, 255).astype(np.uint8)


def render_test(times, outdir):
    import os
    os.makedirs(outdir, exist_ok=True)
    for i, t in enumerate(times):
        fr = frame(t)
        p = subprocess.run(
            ['ffmpeg', '-v', 'error', '-y', '-f', 'rawvideo', '-pix_fmt',
             'rgb24', '-s', f'{W}x{H}', '-i', '-',
             '-frames:v', '1', f'{outdir}/frame-{i}.png'],
            input=fr.tobytes())
        print(f't={t}s -> {outdir}/frame-{i}.png rc={p.returncode}')


def render_video():
    cmd = ['ffmpeg', '-v', 'error', '-y', '-f', 'rawvideo', '-pix_fmt',
           'rgb24', '-s', f'{W}x{H}', '-r', str(FPS), '-i', '-',
           '-i', 'pad.wav',
           '-vf', 'scale=1080:1920:flags=lanczos',
           '-c:v', 'libx264', '-preset', 'medium', '-crf', '20',
           '-pix_fmt', 'yuv420p', '-c:a', 'aac', '-b:a', '128k',
           '-movflags', '+faststart', '-shortest', 'video.mp4']
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    for i in range(NFRAMES):
        t = i / FPS
        proc.stdin.write(frame(t).tobytes())
        if i % 240 == 0:
            print(f'frame {i}/{NFRAMES} ({t:.1f}s)', flush=True)
    proc.stdin.close()
    proc.wait()
    print('ffmpeg rc =', proc.returncode)


if __name__ == '__main__':
    if len(sys.argv) > 1 and sys.argv[1] == 'test':
        render_test([3.75, 11.25, 18.75, 26.25, 33.75, 41.25, 48.75, 56.25],
                    '/tmp/astral-test2')
    else:
        render_video()
