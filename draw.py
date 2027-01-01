"""Drawing: dust with motion blur, tracking boxes, wires, readouts and the code panel. The thing is white; free dust can have a color (see colors in scene.py).

You should not need to edit this for a new video. Camera, sound and beats are in scene.py.
"""
import os
from functools import lru_cache
import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import engine as sim
import kit, scene
from kit import F, rot, unit
from subject import THING

W, H, PIC = 1080, 1920, 1320                     # PIC = where the picture ends and the code begins
D, HALF, MID = 4.0, 500., 745.                   # camera distance, pixels per unit, middle of the picture
HUB = (596, PIC)                                 # every wire goes through here
PANEL, NJ, SIDE = True, len(THING.joints), (26, 846, 17, 13)      # SIDE = where the readouts start, line height, type size
HANDLE = "@ericsamuel.dev"                       # on every frame, so a copied video still says whose it is. See signature
FONTS = ["/System/Library/Fonts/Menlo.ttc", "C:/Windows/Fonts/consola.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf"]
FONT = next((f for f in FONTS if os.path.exists(f)), None)
LABELS = THING.joints + [f"frag_{i}" for i in range(NJ, sim.TRACKED)]
SHOCKS = [sim.BEATS[k] for k in scene.HITS]


def wide():
    """A 16:10 picture without the code panel, for a web page."""
    global W, H, PIC, HALF, MID, HUB, PANEL, SIDE; scene.WIDE = True             # so a scene can frame itself differently
    W, H, PIC, HALF, MID, HUB, PANEL, SIDE = 1280, 800, 800, 372., 392., (640, 800), False, (30, 34, 21, 15)


@lru_cache(maxsize=16)
def font(px):
    return ImageFont.truetype(FONT, px) if FONT else ImageFont.load_default(px)


# ---------------------------------------------------------------- camera

def camera(t):
    yaw, pitch, roll, zoom = scene.camera(t)
    k = sum(np.exp(-(t - s) / .13) * (t >= s) for s in SHOCKS) + .25 * (sim.beat_at(t)[0] in scene.RUMBLE)
    rng = np.random.default_rng(int(t * 60) + 9)
    sx, sy = rng.normal(0, 26, 2) * k * (HALF / 540)
    return rot(yaw, pitch, roll), zoom, sx, sy


def project(p, cam):
    R, zoom, sx, sy = cam
    q = p @ R.T.astype(F)
    f = HALF * zoom * D / np.maximum(D - q[:, 2], .12)
    return W / 2 + sx + q[:, 0] * f, MID + sy - q[:, 1] * f, q[:, 2]


# ---------------------------------------------------------------- dust

class Light:
    """Collects points of light, then adds them all at once, each spread over its four nearest pixels."""

    def __init__(self, w, h):
        self.w, self.h, self.x, self.y, self.b = w, h, [], [], []

    def add(self, x, y, b):
        ok = (x > 1) & (x < self.w - 2) & (y > 1) & (y < self.h - 2)
        self.x.append(x[ok]); self.y.append(y[ok]); self.b.append(b[ok])

    def develop(self):
        n = self.w * self.h
        if not self.x:
            return np.zeros((self.h, self.w), F)
        x, y, b = np.concatenate(self.x) - .5, np.concatenate(self.y) - .5, np.concatenate(self.b)
        ix, iy = x.astype(np.int32), y.astype(np.int32)
        ax, ay, at = x - ix, y - iy, iy * self.w + ix
        out = np.zeros(n)
        for o, m in ((0, (1 - ax) * (1 - ay)), (1, ax * (1 - ay)), (self.w, (1 - ax) * ay), (self.w + 1, ax * ay)):
            out += np.bincount(at + o, b * m, n)[:n]
        return out.reshape(self.h, self.w).astype(F)


def pour(img, x, y, b):
    img.add(x, y, b)


def streaks(img, x0, y0, x1, y1, b):
    """Every speck as the line it covered while the shutter was open."""
    far = np.hypot(x1 - x0, y1 - y0)
    cut = np.minimum(1, 240 / np.maximum(far, 1e-3))
    x0, y0, far = x1 + (x0 - x1) * cut, y1 + (y0 - y1) * cut, far * cut
    for lo, hi, n in ((-1, 1.5, 1), (1.5, 4, 3), (4, 10, 6), (10, 24, 13), (24, 60, 30), (60, 120, 60), (120, 1e9, 110)):
        at = np.flatnonzero((far > lo) & (far <= hi))
        if len(at):
            u = ((np.arange(n) + .5) / n).astype(F)
            X, Y = x0[at, None] + (x1 - x0)[at, None] * u, y0[at, None] + (y1 - y0)[at, None] * u
            glow = (.35 + .65 * u) * (b[at] * (1 + far[at]) ** np.where(b[at] > .3, .62, .20) / n)[:, None]
            pour(img, X.ravel(), Y.ravel(), glow.ravel().astype(F))


def dust(img, soft, sc, f, cam, cam0):
    p, p0 = np.asarray(sc.P[f], F), np.asarray(sc.P[f - 1], F)
    if hasattr(sc, "marks") and sc.marks[f][1]:                         # w.dot puts dust in place at once, so there is no path to draw
        p0 = p
    p0 = np.where(np.linalg.norm(p - p0, axis=1, keepdims=True) > .8, p, p0)      # too fast to be real: it was put there, so no streak
    s = np.asarray(sc.S[f])
    x1, y1, z = project(p, cam)
    x0, y0, _ = project(p0, cam0)
    x0, y0 = x1 + (x0 - x1) * .8, y1 + (y0 - y1) * .8
    held = np.abs(s[:, 3].astype(F)) / 127
    depth = np.clip(D / np.maximum(D - z, .3), .5, 3.2)
    b = (.075 + .55 * sc.sparkle) * depth ** 1.5 * (z < D - .3)          # most specks are faint, a few are white-hot
    if held.mean() > .02:                                                # lit, and hidden behind what is in front
        n = s[:, :3].astype(F) / 127 @ cam[0].T.astype(F)
        key = np.clip(n @ unit(np.array([-.62, .55, .55], F)), 0, 1) ** 1.4
        rim = np.clip(1 - n[:, 2], 0, 1) ** 2.6 * np.clip(.55 + n[:, 0], 0, 1.4)
        lit = np.minimum(sc.seen, 5) * (.10 + 2.0 * key + 1.4 * rim + .75 * np.clip(n[:, 2], 0, 1) ** 1.3) * depth ** .7
        c = 7
        gw, gh = W // c + 4, H // c + 4
        at = np.clip(y1 / c + 1, 0, gh - 1).astype(int) * gw + np.clip(x1 / c + 1, 0, gw - 1).astype(int)
        front = np.full(gw * gh, -99., F)
        solid = held > .6
        np.maximum.at(front, at[solid], z[solid])
        front = cv2.dilate(front.reshape(gh, gw), np.ones((3, 3), np.uint8)).ravel()
        lit *= (n[:, 2] > .02) * (z > front[at] - .085)
        b = b * (1 - held) * np.where(z < front[at] - .05, .12, 1) + lit * held
    near = z > 1.5
    hue = np.where(((held > .5) | (s[:, 3] < 0)) & ~sc.loose, 0, 1 + sc.team)               # the thing itself is white, free dust has its team's color
    for k in range(3):
        a, c = (hue == k) & ~near, (hue == k) & near
        streaks(img[k], x0[a], y0[a], x1[a], y1[a], b[a])
        if c.any():                                                      # close to the lens: out of focus
            streaks(soft[k], x0[c] / 4, y0[c] / 4, x1[c] / 4, y1[c] / 4, b[c] * .55)


def floor(img, t, cam):
    """The rings a spinning laser scanner leaves on the ground. Every hit sends a wave through them."""
    r = np.repeat(np.arange(.35, 4.2, .13), 620)
    a = np.tile(np.linspace(0, 2 * np.pi, 620, endpoint=False), len(r) // 620) + r * 7
    y, b = np.full(len(r), -1.02), .26 * np.exp(-r * .30)
    for s in SHOCKS:
        if s <= t < s + 1.3:
            wave = np.exp(-((r - 4.2 * (t - s)) / .20) ** 2) * np.exp(-(t - s) * 2)
            y, b = y + .30 * wave, b + .75 * wave
    sweep = np.mod(a - 2 * np.pi * t / sim.T * 7, 2 * np.pi) / (2 * np.pi)
    b = b * (.55 + 2.2 * sweep ** 9)
    x, yy, z = project(np.stack([r * np.cos(a), y, r * np.sin(a) - .3], 1).astype(F), cam)
    ok = (z < 2.6) & (yy < PIC)
    pour(img, x[ok], yy[ok], (b * np.clip(D / (D - z), 0, 2))[ok].astype(F))


def trails(img, sc, f, cam):
    """The bright strokes behind the tracked points: a white-hot head and a thin tail."""
    i, tail = f * sim.SUB, 34
    path = sc.C[np.arange(i - tail, i + 1) % len(sc.C)] if i >= tail else np.concatenate([np.repeat(sc.C[:1], tail - i, 0), sc.C[:i + 1]])
    speed = np.linalg.norm(path[1:] - path[:-1], axis=2) / sim.DT
    n = 24                                                             # enough points that a fast stroke stays solid
    u = (np.arange(n) / n)[None, :, None, None]
    q = (path[:-1, None] * (1 - u) + path[1:, None] * u).reshape(-1, 3).astype(F)
    age = np.repeat(np.arange(tail * n)[::-1] / (tail * n), sim.TRACKED)
    hot = np.repeat(np.clip(speed / 5, 0, 1), n, 0).reshape(-1)
    x, y, z = project(q, cam)
    size = np.clip(D / np.maximum(D - z, .3), .5, 3)
    b = hot * (1 - age) ** 1.6 * (z < D - .5) * size
    rng = np.random.default_rng(3)
    hue = np.tile(np.where(np.arange(sim.TRACKED) < NJ, 0, 1 + sc.lead), tail * n)
    for k in range(5):
        wide = (.6 + 4.2 * (1 - age) ** 4) * size
        r, a = np.sqrt(rng.random(len(x))) * wide, rng.random(len(x)) * 6.283
        px, py, pb = (x + r * np.cos(a)).astype(F), (y + r * np.sin(a)).astype(F), (b * .28 * (1 + 3.2 * (1 - age) ** 6)).astype(F)
        for h in range(3):
            pour(img[h], px[hue == h], py[hue == h], pb[hue == h])


# ---------------------------------------------------------------- tracking

class Ink:
    """Thin lines and small type, drawn on top of the picture."""

    def __init__(self):
        self.im = Image.new("L", (W, H))
        self.d = ImageDraw.Draw(self.im)
        self.lines, self.tints, self.blank, self.shade = np.zeros((H, W), np.uint8), [], None, []

    def tinted(self, color, draw):
        """Draws some lines in a color instead of white."""
        plain, self.lines = self.lines, np.zeros((H, W), np.uint8)
        draw()
        self.tints.append((np.array(color, F) / max(color), self.lines)); self.lines = plain

    def line(self, x0, y0, x1, y1, b, wide=1):
        if max(abs(v) for v in (x0, y0, x1, y1)) < 6000:
            tmp = [int(round(v * 16)) for v in (x0, y0, x1, y1)]
            cv2.line(self.lines, tuple(tmp[:2]), tuple(tmp[2:]), int(255 * min(b, 1)), wide, cv2.LINE_AA, 4)

    def text(self, x, y, s, b=1., px=17, anchor="lm"):
        self.d.text((x, y), s, font=font(px), fill=int(255 * min(max(b, 0), 1)), anchor=anchor)

    def chip(self, x, y, s, b=1., px=19):
        """Black type on a white block."""
        w = font(px).getlength(s)
        self.d.rectangle((x - 4, y - px * .68, x + w + 4, y + px * .68), fill=int(235 * b))
        self.d.text((x, y), s, font=font(px), fill=0, anchor="lm")

    def corners(self, x0, y0, x1, y1, b, wide=2, k=.22):
        lx, ly = min((x1 - x0) * k, 44), min((y1 - y0) * k, 44)
        for x, dx in ((x0, lx), (x1, -lx)):
            for y, dy in ((y0, ly), (y1, -ly)):
                self.line(x, y, x + dx, y, b, wide); self.line(x, y, x, y + dy, b, wide)

    def box(self, x, y, r, b, wide=1):
        for a in ((-r, -r, r, -r), (r, -r, r, r), (r, r, -r, r), (-r, r, -r, -r)):
            self.line(x + a[0], y + a[1], x + a[2], y + a[3], b, wide)

    def flat(self):
        return np.maximum(np.asarray(self.im), self.lines).astype(F) / 255


def cuboid(ink, c, ahead, size, cam, b):
    """A 3D box pointing where its target is heading, the way a car's screen draws other cars."""
    f = unit(ahead)
    s = unit(np.cross(f, [0, 1, .01]))
    m = np.stack([f, np.cross(s, f), s]) * np.array(size)[:, None]
    q = np.array([[i, j, k] for i in (-1, 1) for j in (-1, 1) for k in (-1, 1)]) @ m + c
    x, y, z = project(q.astype(F), cam)
    if z.max() > D - .8:
        return
    for i in range(8):
        for bit in (1, 2, 4):
            if not i & bit:
                ink.line(x[i], y[i], x[i | bit], y[i | bit], b * (1 if i & 4 and (i | bit) & 4 else .55))


def lock(ink, i, x, y, z, b, size, label):
    """Keeps a box on target i."""
    ink.box(x, y, size, b)
    if label:
        ink.text(x + size + 6, y - 7, f"{LABELS[i]}", b, 15)
        ink.text(x + size + 6, y + 9, f"{z:.2f}m", b * .6, 13)


def around(jx, jy, pad=58):
    """The box around the whole thing, kept inside the picture."""
    return max(jx.min() - pad, 14), max(jy.min() - pad, 14), min(jx.max() + pad, W - 14), min(jy.max() + pad, PIC - 14)


def track(ink, sc, f, cam):
    """Boxes, cuboids, predicted paths and wires for everything being followed. Returns where the targets are on screen."""
    t, i = f / sim.FPS, f * sim.SUB
    name, u = sim.beat_at(t)
    c = sc.C[i]
    v = (c - sc.C[max(i - 4, 0)]) * sim.FPS
    solid, dark, half, named = sc.marks[f]
    if solid:
        v = v * 0
    x, y, z = project(c.astype(F), cam)
    far = D - z
    on = (x > 8) & (x < W - 8) & (y > 8) & (y < PIC - 8) & (far > .5)
    speed = np.linalg.norm(v, axis=1)
    held = float(sc.info[f, 7])
    order = np.argsort(far)
    if dark:
        two = np.abs(x - x[0]) > 30                                      # one point, or two when scene.py gives w.core a place per speck
        for k in [0] + ([int(np.argmax(two))] if two.any() else []):
            ink.corners(x[k] - 46, y[k] - 46, x[k] + 46, y[k] + 46, .9, 1)
            lock(ink, k, x[k], y[k], far[k], 1., 9, False)
            if x[k] >= x.max() - 1:
                ink.text(x[k] + 58, y[k] - 9, "core", .9, 16); ink.text(x[k] + 58, y[k] + 11, f"{far[k]:.2f}m", .45, 14)
            if not two.any():
                ink.line(x[k], y[k], *HUB, .55)
        return x, y, on
    # wires: every target hangs on the code
    rng = np.random.default_rng(f // 2)
    for k in np.flatnonzero(on):
        live = sc.fresh[f, k]
        if held < .3 or k < NJ:
            ink.line(x[k], y[k], *HUB, (.10 if live < .5 or k % 4 else .75 * live) + .10 * live + .05 * rng.random())
    # what the tracker thinks happens next
    for k in order[:40]:
        if on[k] and speed[k] > 1.2:
            nxt = sc.C[np.minimum(i + np.arange(2, 26, 3), len(sc.C) - 1), k]
            nx, ny, nz = project(nxt, cam)
            for m in range(len(nx)):
                if 0 < nx[m] < W and 0 < ny[m] < PIC:
                    ink.d.ellipse((nx[m] - 1.6, ny[m] - 1.6, nx[m] + 1.6, ny[m] + 1.6), fill=int(200 * (1 - m / 9)))
    shown = 0
    for k in order:
        if not on[k]:
            continue
        near = np.clip(3.4 / far[k], .6, 2.6)
        if speed[k] > 2.0 and shown < 15 and k % 2 == 0:
            cuboid(ink, c[k], v[k], (.15, .05, .05), cam, .85)
            shown += 1
        calm = held > .3 and not half
        if calm and k >= NJ and k % 9:                                   # a whole thing needs its joints, not every fragment
            continue
        lock(ink, k, x[k], y[k], far[k], .95 if k % 3 else .7, 7 * near, (k % 2 == 0 if NJ < 16 else k % 4 == 0) if calm else k % 3 == 0)
    if held < .25 and named:                                             # a part is still that part, even in pieces
        for label, row in THING.groups.items():
            ids = [k for k in row if on[k]]
            if len(ids) > 1:
                x0, y0, x1, y1 = x[ids].min() - 22, y[ids].min() - 22, x[ids].max() + 22, y[ids].max() + 22
                ink.corners(x0, y0, x1, y1, .8, 2, .16)
                ink.chip(x0 + 5, y0 - 13, label, .8, 14)
    joint = lambda *k: np.mean([sc.J[f][THING.joints.index(q)] for q in k], 0)
    taken = []
    for label, c0, r, color in getattr(scene, "things", lambda *_: [])(t, joint):   # anything else worth a box of its own
        a, b, d = project(np.array([c0], F), cam)
        r = r * HALF * cam[1] * D / max(D - d[0], .3)
        taken.append((a[0], b[0], r))
        ink.tinted(color, lambda: ink.corners(a[0] - r, b[0] - r, a[0] + r, b[0] + r, 1., 4, .2))
        ink.chip(a[0] - r + 5, b[0] - r - 16, f"{label} {.99 - .04 * abs(np.sin(f)):.2f}", .95, 18)
        ink.text(a[0] + r, b[0] + r + 14, f"{D - d[0]:.2f}m", .6, 14, "rm")
        ink.line(a[0], b[0] + r, *HUB, .5)
    if held > .25:                                                       # the thing itself
        j = sc.J[f]
        jx, jy, _ = project(j.astype(F), cam)
        for row in THING.groups.values():
            a, b = j[row[0]], j[row[-1]]
            cuboid(ink, (a + b) / 2, b - a + 1e-4, (np.linalg.norm(b - a) / 2 + .09, .13, .13), cam, .42 * held)
        for a, b in THING.bones:
            ink.line(jx[a], jy[a], jx[b], jy[b], .42)
        x0, y0, x1, y1 = around(jx, jy)
        if solid:                                                        # some parts stick out past the joints
            y0 = max(min(y0, project(np.asarray(sc.P[f][::40], F), cam)[1].min() - 20), 40)
        ink.corners(x0, y0, x1, y1, .95 * min(1, held * 1.4), 3)
        crowded = any(abs(x0 + 90 - q[0]) < q[2] + 90 and abs(y0 - 16 - q[1]) < q[2] for q in taken)      # its label moves down when something is behind it
        last = PIC - 30                                                  # labels under the box stay above the handle
        ink.chip(x0 + 5, min(y1 + 18, last - 30) if crowded else y0 - 16 if y0 > 40 else y0 + 18, f"{THING.name} {min(held + .03, .99):.2f}  {sc.poses[f]}", .95, 18)
        c = j.mean(0)
        ink.text(x1, min(y1 + (44 if crowded else 14), last), f"x {c[0]:+.2f}  y {c[1]:+.2f}  z {D - c[2]:.2f}", .6, 14, "rm")
    return x, y, on


# ---------------------------------------------------------------- readouts

def readouts(ink, sc, f, on, cam):
    t = f / sim.FPS
    name, dark = sim.beat_at(t)[0], sc.marks[f][1]
    q = sc.info[f]
    dim = .35 if dark else 1.
    left, y, step, px = SIDE
    def row(k, v, b=1.):
        nonlocal y
        ink.text(left, y, k, .62 * b * dim, px); ink.text(left + px * 5.4, y, v, b * dim, px)
        y += step
    row("time", f"{t:05.2f}"); row("frame", f"{f:03d}"); y += step * .5
    row("seen", f"{1 if dark else int(on.sum())}"); row("lost", f"{0 if dark else int((~on).sum())}", .7)
    row("speed", f"{q[6]:.2f}"); row("solid", f"{q[7]:.2f}", .7); y += step * .5
    for k, i, scale in (("grip", 0, 1), ("pull", 8, 1), ("weave", 1, 1), ("drag", 2, 1), ("noise", 3, 1), ("orbit", 4, 1)):
        row(k, f"{q[i]:.2f}", 1. if abs(q[i] - sc.info[f - 1][i]) > 1e-3 else .55)
    y += step * .5
    R = cam[0]
    row("yaw", f"{np.degrees(np.arctan2(R[0, 2], R[0, 0])):+.1f}"); row("pitch", f"{np.degrees(np.arcsin(np.clip(R[2, 1], -1, 1))):+.1f}"); row("roll", f"{np.degrees(np.arctan2(R[1, 0], R[1, 1])):+.1f}")
    y += step * .5
    for b, at in sim.BEATS.items():
        me = b == name
        ink.text(left, y, f"{at:.2f}", (1. if me else .30) * dim, px); ink.text(left + px * 5.4, y, b, (1. if me else .30) * dim, px)
        if me:
            ink.d.rectangle((left - 14, y - 7, left - 10, y + 7), fill=int(255 * dim))
        y += step


def radar(ink, sc, f, x0=868, y0=1408, r=66):
    """The same scene from above. The small triangle is the camera."""
    for k in (.34, .67, 1):
        ink.d.ellipse((x0 - r * k, y0 - r * k, x0 + r * k, y0 + r * k), outline=70)
    ink.d.line((x0 - r, y0, x0 + r, y0), fill=45); ink.d.line((x0, y0 - r, x0, y0 + r), fill=45)
    a = 2 * np.pi * f / sim.N * 7
    ink.line(x0, y0, x0 + r * np.cos(a), y0 + r * np.sin(a), .6)
    ink.d.polygon((x0, y0 + r - 12, x0 - 5, y0 + r, x0 + 5, y0 + r), fill=255)
    c, c0 = sc.C[f * sim.SUB], sc.C[max(f * sim.SUB - 6, 0)]
    for k in range(1 if sc.marks[f][1] else sim.TRACKED):
        q = c[k, [0, 2]] / 2.1
        if np.hypot(*q) < 1:
            px, py = x0 + q[0] * r, y0 + q[1] * r
            v = (c[k] - c0[k])[[0, 2]] / 2.1 * r
            ink.d.rectangle((px - 1.5, py - 1.5, px + 1.5, py + 1.5), fill=255)
            ink.line(px, py, px + v[0], py + v[1], .55)


def meters(ink, sc, f, x0=802, x1=934):
    y = 1500
    for label, col, top in (("v", 6, 9), ("s", 7, 1), ("w", 1, 1)):
        vals = np.maximum(sc.info[:, col], sc.info[:, 8] if col == 1 else 0) / top
        n = 60
        at = (np.arange(f - n, f + 1)) % sim.N
        pts = [(x0 + (x1 - x0) * k / n, y + 24 - 26 * float(np.clip(vals[a], 0, 1.15))) for k, a in enumerate(at)]
        ink.d.line(pts, fill=170); ink.text(x0, y - 12, label, .5, 13); ink.text(x1, y - 12, f"{sc.info[f, col]:.2f}", .9, 13, "rm")
        ink.d.rectangle((pts[-1][0] - 3, pts[-1][1] - 3, pts[-1][0] + 3, pts[-1][1] + 3), outline=255)
        y += 46
    bars = sc.depths[f]
    for k, b in enumerate(bars):
        ink.d.line((x0, y + k * 5, x0 + (x1 - x0) * b, y + k * 5), fill=150 if k % 4 else 235)


# ---------------------------------------------------------------- code panel

BLOCKS = 5, 2, 4, 3                               # lines of code per block
ROWS, ROW0, STEP, LEFT = sum(BLOCKS), PIC + 34, 27, 76


class Script:
    """Decides which real lines of code are on screen at every frame."""

    def __init__(self, marks):
        self.fns = {}
        for file in (kit.__file__, sim.__file__, scene.__file__):
            name = None
            for n, l in enumerate(open(file).read().split("\n"), 1):
                if l.startswith("def "):
                    name = l[4:l.index("(")]
                    self.fns[name] = []
                elif l and not l.startswith((" ", ")")):
                    name = None
                if name and l.strip() and '"""' not in l and len(l.split("  #")[0].rstrip()) < 52:
                    self.fns[name].append((n, l.split("  #")[0].rstrip()))
        mine = open(__file__).read().split("\n")
        loop = next((n, l.strip(), "code", None) for n, l in enumerate(mine, 1) if l.strip() == "for k in order:")
        rng = np.random.default_rng(8)
        blocks, at = [], 0
        for size in BLOCKS:
            blocks.append(dict(row=at, size=size, end=0, lines=[], born=0)); at += size
        self.frames, self.calls = [], [[] for _ in range(sim.N)]
        for f in range(sim.N):
            name, u = sim.beat_at(f / sim.FPS)
            first = f > 0 and sim.beat_at((f - 1) / sim.FPS)[0] != name
            solid, dark = marks[f][:2]
            for b in blocks:
                if dark and not first:
                    continue
                if f >= b["end"] or (first and b["row"] in (0, 7)):
                    kind = rng.random()
                    if b["row"] == 0 or (first and b["row"] == 7 and not dark):
                        pool = self.fns[name]
                        s = 0 if b["row"] == 0 else int(rng.integers(0, max(1, len(pool) - b["size"] + 1)))
                        b["lines"] = [(n, l, "code", None) for n, l in pool[s:s + b["size"]]]
                    elif kind < .55:
                        ids = rng.choice(NJ if solid and NJ >= b["size"] else sim.TRACKED, b["size"] - 1, replace=False)
                        b["lines"] = [loop] + [(None, "    lock({}, {}, {})", "call", int(k)) for k in ids]
                    else:
                        fn = str(rng.choice(["fly_dust", "fly_tracked", "flow", "burst", "stand", "fly_dust"]))
                        pool = self.fns[fn]
                        s = int(rng.integers(0, max(1, len(pool) - b["size"])))
                        b["lines"] = [(n, l, "code", None) for n, l in pool[s:s + b["size"]]]
                    b["born"] = f if f else -20
                    calm = solid or dark
                    b["end"] = f + (int(rng.integers(4, 14)) if f == 0 else 0) + int(rng.integers(9, 18) if calm else rng.integers(4, 10)) + (6 if b["row"] == 0 else 0)
            rows = [None] * ROWS
            for b in blocks:
                for k, l in enumerate(b["lines"][:b["size"]]):
                    rows[b["row"] + k] = (*l, f - b["born"], k)
                    if l[2] == "call":
                        self.calls[f].append((l[3], b["row"] + k, f - b["born"]))
            self.frames.append(rows)


KNOBS = {**{k: i for i, k in enumerate(sim.KNOBS)}, "pull": 8}


def signs(ink, x, y, text, hide, b, px, dark=False):
    """Writes text with some of its letters still in an alphabet nobody knows. hide = one yes or no per letter."""
    cw, ink_ = font(px).getlength("0"), 0 if dark else int(255 * min(max(b, 0), 1))
    ink.text(x, y, "".join(" " if h else c for c, h in zip(text, hide)), 0. if dark else b, px)
    for k, (c, h) in enumerate(zip(text, hide)):
        if h and c != " ":
            r = np.random.default_rng(ord(c))                            # the same letter always gets the same sign
            at = lambda q: (x + (k + .12 + .32 * (q % 3)) * cw, y + (q // 3 - 1) * px * .36)
            spots = r.permutation(9)[:4]
            ink.d.line([at(q) for q in spots[:3]], fill=ink_, width=2)
            if ord(c) % 2:
                ink.d.line([at(spots[3]), at(4)], fill=ink_, width=2)
            else:
                ex, ey = at(spots[3])
                ink.d.ellipse((ex - 1.5, ey - 1.5, ex + 1.5, ey + 1.5), fill=ink_)


def panel(ink, sc, f, x, y, on):
    name, u = sim.beat_at(f / sim.FPS)
    dark = sc.marks[f][1]
    cw, wired = font(17).getlength("0"), 0
    for r, row in enumerate(sc.script.frames[f]):
        if row is None:
            continue
        n, l, kind, who, age, k = row
        yy = ROW0 + r * STEP
        body = l.strip()
        if kind == "call":
            body = f"lock({who}, {int(np.clip(x[who], 0, W))}, {int(np.clip(y[who], 0, PIC))})"
        pad = len(l) - len(l.lstrip())
        xx = LEFT + pad * cw * .8
        typed = max(0, (age + 1) * 16 - k * 9)
        cur = typed < len(body)
        body = body[:typed]
        b = .92 if age < 9 else .66
        if dark:
            b = .95 if "w.dot" in body else .16
        ink.text(52, yy, str(n) if n else f"#{who}", .34 if not dark else .12, 13, "rm")
        for g in range(4, pad + 1, 4):
            ink.d.line((LEFT + (g - 4) * cw * .8 + 3, yy - STEP / 2, LEFT + (g - 4) * cw * .8 + 3, yy + STEP / 2), fill=38)
        end = xx + font(17).getlength(body)
        hot = (kind == "call" and age < 7) or (dark and "w.dot" in body)
        if hot and body:
            ink.chip(xx, yy, body, 1. - .09 * age if not dark else 1., 17)
        else:
            share = getattr(scene, "cipher", lambda t: 0.)(f / sim.FPS)
            luck = np.random.default_rng(r * 97 + (n or 0)).random(len(l) + 40)[:len(body)]
            signs(ink, xx, yy, body, luck < share, b, 17)
        if cur:
            ink.d.rectangle((end + 2, yy - 10, end + 11, yy + 10), fill=255)
        elif kind == "code" and not dark:
            for knob, col in KNOBS.items():
                if body.startswith("w.") and f"w.{knob}" in body.split("=")[0] and end < 500:
                    ink.chip(end + 14, yy, f"{sc.info[f, col]:.2f}", .75, 15)
                    end += 14 + font(15).getlength("0.00") + 6
                    break
        if (hot or (kind == "call" and wired < 5 and not dark)) and not cur and (kind == "call" or dark):
            bx = HUB[0] - 14 + 7 * (wired % 5)
            g = .85 if hot else .35
            ink.line(end + 10, yy, bx, yy, g); ink.line(bx, yy, bx, PIC, g)
            wired += 1
    # the log: every lock, newest on top
    for r in range(ROWS):
        ev = sc.log[f][r] if r < len(sc.log[f]) else None
        if ev:
            k, ex, ey, age = ev
            ink.text(634, ROW0 + r * STEP, f"{k:02d}", (.9 if age < 3 else .38) * (.25 if dark else 1), 14)
            ink.text(664, ROW0 + r * STEP, f"{ex:4d} {ey:4d}", (.9 if age < 3 else .38) * (.25 if dark else 1), 14)


# ---------------------------------------------------------------- signature

def signature(ink, dark):
    """The handle, the way the glowing-letter reels show it: plain type that never moves, centered just above the code."""
    x, y, w = W // 2, PIC + 2 if PANEL else H - 26, font(24).getlength(HANDLE) / 2 + 12
    spot = ink.blank = np.s_[int(y - 10):int(y + 17), int(x - w):int(x + w)]      # wires and dust stop here, so the letters stay clean
    for a in [ink.lines] + [q for _, q in ink.tints]:
        a[spot] = 0
    ink.d.rectangle((x - w, y - 10, x + w, y + 16), fill=0)
    ink.text(x, y, HANDLE, .30 if dark else .60, 24, "mm")


# ---------------------------------------------------------------- one frame

class Scene:
    def __init__(self, path):
        self.P, self.S = np.load(path + "-p.npy", mmap_mode="r"), np.load(path + "-s.npy", mmap_mode="r")
        d = np.load(path + "-c.npz")
        self.C, self.J, self.info, self.seen = d["C"], d["J"], d["info"], d["seen"].astype(F)
        self.sparkle = (np.random.default_rng(2).random(self.P.shape[1]) ** 22 * 3).astype(F)
        self.marks, self.poses, self.team, self.lead = d["marks"], d["poses"], d["team"].astype(int), d["lead"].astype(int)
        self.loose = getattr(THING, "loose", np.zeros(len(self.team), bool))
        self.script = Script(self.marks)
        self.fresh = np.zeros((sim.N, sim.TRACKED))
        rng = np.random.default_rng(6)
        log, self.log, self.depths = [], [], []
        for f in range(sim.N):
            for who, _, age in self.script.calls[f]:
                self.fresh[f, who] = max(self.fresh[f, who], np.exp(-age / 3))
            name, u = sim.beat_at(f / sim.FPS)
            cam = camera(f / sim.FPS)
            x, y, z = project(self.C[f * sim.SUB].astype(F), cam)
            solid, dark = self.marks[f][:2]
            busy = 0 if dark else 1 if solid else 4
            if name in scene.HITS and u < .2:
                self.fresh[f] = 1
            log = [(int(k), int(np.clip(x[k], 0, 1080)), int(np.clip(y[k], 0, PIC)), 0) for k in rng.choice(sim.TRACKED, busy, replace=False)] + [(a, b, c, d + 1) for a, b, c, d in log][:ROWS]
            self.log.append(log[:ROWS])
            h = np.histogram(D - z, 40, (1.5, 6.5))[0].astype(float)
            self.depths.append(np.clip(np.convolve(h, [.25, .5, .25], "same") / 9, .02, 1))
        self.log[0] = (self.log[0] + self.log[-1])[:ROWS]


def finish(img, soft, ink, t, seed):
    """Glow, exposure, grain."""
    full = lambda a: cv2.resize(a, (W, PIC), interpolation=cv2.INTER_LINEAR)
    img = img + full(cv2.GaussianBlur(soft, (0, 0), 2.2)) * .9
    small = cv2.resize(np.minimum(img, 4), (W // 4, PIC // 4), interpolation=cv2.INTER_AREA)
    glow = sum(a * full(cv2.GaussianBlur(small, (0, 0), s)) for s, a in ((1.4, .40), (5, .32), (18, .30), (52, .26)))
    flash = sum(np.exp(-(t - s) / .055) * (t >= s - 1e-6) for s in SHOCKS)
    img = 1 - np.exp(-(img * 1.25 + glow * (1 + 1.2 * flash)) * (1.22 + 1.5 * flash))
    img = (img + .10 * flash) * np.clip((PIC - np.arange(PIC)) / 46, 0, 1)[:, None, None].astype(F)
    k = sum(np.exp(-(t - s) / .07) * (t >= s - 1e-6) for s in SHOCKS)
    rng = np.random.default_rng(seed)
    if k > .12:                                                          # a quick tear on the hits
        for _ in range(int(14 * k)):
            a = int(rng.random() * PIC)
            b = min(a + int(4 + 70 * rng.random() ** 2), PIC)
            img[a:b] = np.roll(img[a:b], int(rng.normal() * 70 * k), 1)
    img = np.concatenate([img, np.zeros((H - PIC, W, 3), F)]).astype(F)
    if ink.blank:
        img[ink.blank] = 0
    for x0, y0, x1, y1 in ink.shade:                                     # a dark plate behind a scene's own graphics
        img[y0:y1, x0:x1] *= .12
    lines = ink.flat()
    for color, on in ink.tints:
        on = on[..., None].astype(F) / 255
        img = img * (1 - .7 * on) + on * (.25 + .75 * color)
    img = np.maximum(img * (1 - .55 * lines[..., None]), 0) + lines[..., None] * .93
    img += cv2.GaussianBlur(lines, (0, 0), 5)[..., None] * .16
    if ink.blank:                                                        # the same soft glow the glowing-letter reels have
        a, b = ink.blank
        near = np.s_[a.start - 50:min(a.stop + 50, H), b.start - 50:b.stop + 50]
        halo = np.zeros_like(lines); halo[ink.blank] = lines[ink.blank]
        img[near] += (cv2.GaussianBlur(halo[near], (0, 0), 5) * .45 + cv2.GaussianBlur(halo[near], (0, 0), 14) * .70)[..., None]
    grain = cv2.resize(rng.normal(0, 1, (H // 2, W // 2)).astype(F), (W, H), interpolation=cv2.INTER_LINEAR)[..., None]
    img = img + grain * (.010 + .035 * np.sqrt(np.clip(img, 0, 1)) * (1 - np.clip(img, 0, 1)))
    return (np.clip(img, 0, 1) * 255).astype(np.uint8)


def color(layers, t):
    """White light, plus the light of each team in that team's color. Where two colors meet, they add up like real light."""
    paint = getattr(scene, "colors", lambda t: ((1, 1, 1), (1, 1, 1)))(t)
    white, a, b = (l.develop()[..., None] for l in layers)
    return white + a * np.array(paint[0], F) + b * np.array(paint[1], F)


def frame(sc, f):
    t = f / sim.FPS
    cam, cam0 = camera(t), camera(((f - 1) % sim.N) / sim.FPS)
    img, soft, ink = [Light(W, PIC) for _ in range(3)], [Light(W // 4, PIC // 4) for _ in range(3)], Ink()
    dark = sc.marks[f][1]
    if not dark:
        floor(img[0], t, cam)
        trails(img, sc, f, cam)
    dust(img, soft, sc, f, cam, cam0)
    img, soft = color(img, t), color(soft, t)
    if dark:
        img = np.minimum(img, 5) * .5
    k = getattr(scene, "exposure", lambda t: 1.)(t)
    img, soft = img * k, soft * k
    x, y, on = track(ink, sc, f, cam)
    readouts(ink, sc, f, on, cam)
    if PANEL:
        radar(ink, sc, f); meters(ink, sc, f); panel(ink, sc, f, x, y, on)
    else:
        radar(ink, sc, f, 1170, 112, 84)
    if hasattr(scene, "graphics"):                                       # a scene's own lines and type, such as a scoreboard
        scene.graphics(ink, t, lambda p: project(np.atleast_2d(np.array(p, F)), cam))
    signature(ink, dark)                                                 # last, so nothing covers it
    return finish(img, soft, ink, t, f)


def cover(sc):
    """One frame, moved down if needed so the profile grid (the middle 1080x1440) does not cut off the top."""
    f = round(scene.COVER * sim.FPS) % sim.N
    img = frame(sc, f)
    jx, jy, _ = project(sc.J[f].astype(F), camera(f / sim.FPS))
    down = int(np.clip(330 - min([around(jx, jy)[1], *(project(np.array([q[1]], F), camera(f / sim.FPS))[1][0] - q[2] * HALF for q in getattr(scene, "things", lambda *_: [])(f / sim.FPS, lambda *k: 0))]), 0, 300))
    out = np.zeros_like(img)
    out[down:] = img[:H - down]
    return out


class Look:
    """One pose standing still, so the subject can be checked without any physics."""

    def __init__(self, pose):
        p, up, self.seen, self.j = THING.place(pose, pose, 0.)
        self.P, self.S = [p, p], [np.c_[np.clip(up * 127, -127, 127), np.full(len(p), 127)].astype(np.int8)] * 2
        self.sparkle = np.zeros(len(p), F)
        self.loose = getattr(THING, "loose", np.zeros(len(p), bool))
        self.team = np.maximum(getattr(THING, "team", np.zeros(len(p), int)), 0)

    def draw(self, yaw, pitch):
        cam = rot(yaw, pitch), 1., 0., 0.
        img, soft, ink = [Light(W, PIC) for _ in range(3)], [Light(W // 4, PIC // 4) for _ in range(3)], Ink()
        dust(img, soft, self, 0, cam, cam)
        x, y, _ = project(self.j.astype(F), cam)
        for a, b in THING.bones:
            ink.line(x[a], y[a], x[b], y[b], .5)
        for k, name in enumerate(THING.joints):
            ink.box(x[k], y[k], 6, .9); ink.text(x[k] + 12, y[k], name, .8, 20)
        return finish(color(img, 0.), color(soft, 0.), ink, -9., 0)[:PIC]
