"""Small tools shared by every file: movement helpers, solid shapes, and the scan-ring skin that covers them.

One unit is about half the height of the picture. Things should be about 1.8 units tall and centered on 0, 0, 0.
"""
import numpy as np

F = np.float32
SEED = [0]


# ---------------------------------------------------------------- movement

def unit(v):
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-9)


def rot(yaw=0., pitch=0., roll=0.):
    """Degrees. yaw turns left and right, pitch nods, roll tilts."""
    y, p, r = np.radians([yaw, pitch, roll])
    Y = np.array([[np.cos(y), 0, np.sin(y)], [0, 1, 0], [-np.sin(y), 0, np.cos(y)]])
    P = np.array([[1, 0, 0], [0, np.cos(p), -np.sin(p)], [0, np.sin(p), np.cos(p)]])
    R = np.array([[np.cos(r), -np.sin(r), 0], [np.sin(r), np.cos(r), 0], [0, 0, 1]])
    return R @ P @ Y


def smooth(t):
    t = np.clip(t, 0, 1)
    return t * t * (3 - 2 * t)


def mix(a, b, t):
    """Part of the way from one pose to another."""
    return a, b, float(smooth(t))


def keys(t, *pts):
    """A value that eases from point to point: keys(t, (0, 5), (1.2, 40))."""
    for (a, x), (b, y) in zip(pts, pts[1:]):
        if t <= b:
            return x + (y - x) * smooth((t - a) / (b - a))
    return pts[-1][1]


def burst(p, at, speed):
    """Away from a point, faster for what is close to it, never quite even."""
    d = p - at
    r = np.linalg.norm(d, axis=1, keepdims=True)
    rng = np.random.default_rng(SEED[0] + len(p))
    kick = d / (r + .05) + rng.normal(0, .42, p.shape)
    uneven = .35 + .9 * rng.random((len(p), 1))
    return (kick * speed * uneven * np.exp(-r * .45)).astype(F)


def flow(p, t, k):
    """Swirling air (an ABC flow, so nothing piles up)."""
    q = p * k + np.array([t * .9, -t * 1.3, t * .7], F)
    s, c = np.sin(q), np.cos(q)
    return np.stack([s[:, 2] + c[:, 1], s[:, 0] + c[:, 2], s[:, 1] + c[:, 0]], 1)


# ---------------------------------------------------------------- planned shapes
# Set w.goal to one of these and every speck gets its own place in the shape, instead of drifting.
# a and b are two random numbers per speck, usually w.r[:, 2] and w.r[:, 3]. All of them return positions around 0, 0, 0.

def steps(x, n):
    """Rounds to n levels, so a cloud becomes clean rings."""
    return (np.floor(x * n) + .5) / n


def planet(a, b, size, turn):
    """A ball with flat rings, all circling the same way, the inner ones faster. Returns radius, angle and height."""
    ring = a > .45
    up = steps(a / .45, 15) * 2 - 1
    r = np.where(ring, .62 + .52 * steps((a - .45) / .55, 6), .40 * np.sqrt(np.maximum(1 - up ** 2, 0)))
    return size * r, 2 * np.pi * b + turn * (.5 / np.maximum(r, .22)) ** 1.5, size * np.where(ring, 0, .40 * up)


def circle(r, angle, height, tilt):
    """Radius, angle and height as positions, with the whole disc tilted."""
    return np.stack([r * np.cos(angle), height, r * np.sin(angle)], 1) @ tilt.T


def drag_in(w, at, tilt, r, angle, height, u, long=.45, late=.32, winds=2):
    """From wherever each speck is to its place on a disc, along a spiral with three arms."""
    if w.first:
        q = (w.here() - at) @ tilt
        w.start = np.hypot(q[:, 0], q[:, 2]), np.arctan2(q[:, 2], q[:, 0]), q[:, 1]
    r0, a0, h0 = w.start
    arm = np.mod(a0 * 3 / (2 * np.pi) + r0 * 1.4, 1)
    s = smooth((u - late * arm) / long)
    gap = np.mod(angle - a0, 2 * np.pi) + 2 * np.pi * (winds - 1)
    return at + circle(r0 + (r - r0) * s, a0 + gap * s, h0 + (height - h0) * s, tilt)


def spread(n):
    """n directions, evenly spaced over a ball."""
    k = np.arange(n) + .5
    up, a = 1 - 2 * k / n, k * 2.39996
    return np.stack([np.sqrt(1 - up ** 2) * np.cos(a), up, np.sqrt(1 - up ** 2) * np.sin(a)], 1)


def spikes(a, b, size, n=34):
    """A ball that pushes: a hard shell with straight spikes standing out of it."""
    up, turn = steps(np.minimum(a / .4, .9999), 13) * 2 - 1, 2 * np.pi * b
    flat = np.sqrt(1 - up ** 2)
    shell = np.stack([flat * np.cos(turn), up, flat * np.sin(turn)], 1) * .40
    spike = spread(n)[np.minimum((b * n).astype(int), n - 1)] * (.40 + .75 * np.clip((a - .4) / .6, 0, 1))[:, None]
    return size * np.where((a > .4)[:, None], spike, shell)


def halo(a, b, size, turn):
    """A thin ring with bright knots, a small ring inside it, straight rays, and a hot middle. Faces the camera."""
    ray = steps(b, 16)
    knot = np.where(b < .22, steps(b / .22, 6), (b - .22) / .78)
    r = np.select([a < .42, a < .56, a < .82], [1 + .018 * (np.mod(a * 9973, 1) - .5), .34 + .010 * (np.mod(a * 9973, 1) - .5), .08 + 1.3 * ((a - .56) / .26) ** 2], .20 * (a - .82))
    angle = 2 * np.pi * np.select([a < .42, a < .56, a < .82], [knot + turn, b - 2 * turn, ray], b)
    return size * np.stack([r * np.cos(angle), r * np.sin(angle), 0 * r], 1)


def tunnel(a, b, u, start, eye, wide, speed=8.5, long=.86):
    """A hollow beam from start to the eye: rings leave one after another and race past the camera."""
    far = speed * np.maximum(u - long * steps(a, 26), 0)
    angle = 2 * np.pi * steps(b, 44) + .9 * far
    r = .012 + wide * smooth(far / .7)
    way = unit(np.asarray(eye, float) - start)
    side = unit(np.cross([0, 1, 0], way))
    return start + far[:, None] * way + (r * np.cos(angle))[:, None] * side + (r * np.sin(angle))[:, None] * np.cross(way, side)


def coil(w, s, turns=.9):
    """Home along a rising coil: wide and spinning at s = 0, exactly on the thing at s = 1."""
    a, out = 2 * np.pi * turns * (1 - s[:, 0]), 1 - s[:, 0]
    q, c, d = w.skin, np.cos(a), np.sin(a)
    x, z = q[:, 0], q[:, 2]
    r = np.hypot(x, z) + 1e-4
    wide = 1 + (1.1 + .25 * steps(w.r[:, 2], 4)) * out / r
    q = np.stack([(x * c + z * d) * wide, q[:, 1] - .10 * out, (z * c - x * d) * wide], 1)
    if w.first:                                                        # nothing is on screen now, so start there at once
        (w.cp if w.lead else w.p)[:], (w.cv if w.lead else w.v)[:] = q, 0
    return q


def hole(w, at, r):
    """A perfect round hole that grows and sweeps everything in its way along with its edge."""
    if w.first:
        w.start = w.here()
    d = w.start[:, :2] - at[:2]
    far = np.hypot(d[:, 0], d[:, 1])
    q = w.start.copy()
    q[:, :2] = at[:2] + d / (far[:, None] + 1e-4) * np.maximum(far, r * (1 + .05 * w.r[:, 2] ** 3))[:, None]
    return q


def whirl(w, at, begin, land, leave=.26, enter=.50, spin=10.5, reach=.52):
    """From a blast back to the thing in one unbroken move. A tunnel pointing at the camera slows down, stands up, and tightens
    into the thing from the first speck to the last. What still holds together unravels into it, nearest to `at` first.
    land = the moment each speck is home. Returns who is loose (0 or 1) and where everything should be."""
    n, t, land = len(w.home), w.t, land[:, 0]
    up = .5 * np.pi * smooth((t - begin - .06) / .60)                   # 0 = pointing at us, a quarter turn = upright
    c, d, mid = np.cos(up), np.sin(up), np.asarray(at, float) * (1 - smooth((t - begin) / .55))
    out = 1 - smooth(1 - (land - t) / .46)
    left = np.maximum(land - t, 0)
    home = np.arctan2(-w.home[:, 2], w.home[:, 0]) - spin * left ** 2 / (left + .15)       # it keeps turning until it lands
    r = np.hypot(w.home[:, 0], w.home[:, 2]) + (reach + .34 * steps(w.r[:, 2], 4)) * out
    h = w.home[:, 1] - .10 * out
    p, v = w.here() - mid, (w.cv if w.lead else w.v)
    if not hasattr(w, "leave"):
        w.leave = begin + leave * np.clip(np.hypot(p[:, 0], p[:, 1]) / .9, 0, 1) * (w.r[:, 0] < .40)
        w.start, gone = np.zeros((n, 6)), p[:, 2] > 3.1                # already behind the camera: wait just outside the picture
        p[gone] = p[gone] * [1, 1, 0] * np.maximum(1, 1.1 / (np.hypot(p[gone, 0], p[gone, 1])[:, None] + 1e-4)) + [0, 0, 3.1]
        v[gone] = 0
        w.slow = np.where(gone, .62 + .75 * w.r[:, 3], 1)              # those come back in a stream, not all at once
        (w.cp if w.lead else w.p)[gone] = p[gone] + mid
    new = (t <= w.leave) | (w.start[:, 5] == 0)
    x, y, z = p[new, 0], p[new, 1] * c - p[new, 2] * d, p[new, 1] * d + p[new, 2] * c
    far, angle = np.hypot(x, y), np.arctan2(y, x)
    push = (v[new, 0] * x + (v[new, 1] * c - v[new, 2] * d) * y) / (far + .05)
    w.start[new] = np.stack([far, (home[new] - angle + np.pi) % (2 * np.pi) - np.pi, z, push, v[new, 1] * d + v[new, 2] * c, 1 + 0 * x], 1)
    u = np.maximum(t - w.leave, 0)
    e, (far, twist, deep, push, rush) = smooth(u / (enter * w.slow)), w.start.T[:5]
    r = (far + push * u) * (1 - e) + r * e                             # it carries on the way it was going, then gives in
    h = (deep + rush * u) * (1 - e) + h * e
    a = home - twist * (1 - e)
    x, y = r * np.cos(a), r * np.sin(a)
    return (t >= w.leave).astype(F)[:, None], (mid + np.stack([x, y * c + h * d, h * c - y * d], 1)).astype(F)


# ---------------------------------------------------------------- solid shapes
# Each one takes points and returns how far they are from its surface (negative = inside).

def _v(*c):
    return np.array(c, F)


def ball(p, at, r):
    return np.linalg.norm(p - _v(*at), axis=1) - r


def box(p, at, half, soft=.04):
    """A box with rounded edges. half = half its width, height and depth."""
    q = np.abs(p - _v(*at)) - (_v(*half) - soft)
    return np.linalg.norm(np.maximum(q, 0), axis=1) + np.minimum(q.max(1), 0) - soft


def rod(p, a, b, ra, rb=None):
    """A limb from a to b with round ends, thick ra at one end and rb at the other."""
    a, b, rb = _v(*a), _v(*b), ra if rb is None else rb
    t = np.clip((p - a) @ (b - a) / float((b - a) @ (b - a)), 0, 1)
    return np.linalg.norm(p - a - t[:, None] * (b - a), axis=1) - (ra + (rb - ra) * t)


def disc(p, at, r, half, axis=1, soft=.02):
    """A coin, wheel or cylinder. axis = the direction it points: 0 x, 1 y, 2 z."""
    q = p - _v(*at)
    d = np.stack([np.linalg.norm(np.delete(q, axis, 1), axis=1) - r + soft, np.abs(q[:, axis]) - half + soft], 1)
    return np.linalg.norm(np.maximum(d, 0), axis=1) + np.minimum(d.max(1), 0) - soft


def ring(p, at, R, r, axis=2):
    """A donut. axis = the direction its hole points."""
    q = p - _v(*at)
    return np.hypot(np.linalg.norm(np.delete(q, axis, 1), axis=1) - R, q[:, axis]) - r


def spun(p, outline):
    """Anything made on a lathe (bottle, bulb, vase, chess piece): a list of (height, radius)."""
    h, r = np.array(outline, F).T
    slope = np.gradient(np.interp(np.linspace(h[0], h[-1], 200), h, r), (h[-1] - h[0]) / 199)
    lean = np.sqrt(1 + np.interp(p[:, 1], np.linspace(h[0], h[-1], 200), slope) ** 2)
    side = (np.hypot(p[:, 0], p[:, 2]) - np.interp(p[:, 1], h, r)) / lean
    return np.maximum(side, np.maximum(h[0] - p[:, 1], p[:, 1] - h[-1]))


def join(*ds, k=.05):
    """Melts shapes into one. A bigger k gives a softer seam."""
    ds = np.stack(ds)
    m = ds.min(0)
    return m - k * np.log(np.exp(-(ds - m) / k).sum(0))


def cut(d, hole):
    """Takes one shape out of another."""
    return np.maximum(d, -hole)


# ---------------------------------------------------------------- skin

def slope(fn, p, h=.004):
    e = np.eye(3, dtype=F) * h
    return np.stack([fn(p + e[c]) - fn(p - e[c]) for c in range(3)], 1) / (2 * h)


def cells(fn, room, n=72):
    """The little cubes of space that a shape's surface passes through."""
    g = (np.stack(np.meshgrid(*[np.arange(n)] * 3, indexing="ij"), -1).reshape(-1, 3) + .5) / n * 2 * room - room
    near = g[np.abs(fn(g.astype(F))) < room / n * 1.74]
    if not len(near):
        raise SystemExit("One of the parts in subject.py has no surface inside the picture. Check its size and position.")
    return near, 2 * room / n


def cover(fn, near, cell, count, rng, gap, loose=.22):
    """Points on a shape's surface, in rings, so it looks like something a scanner is sweeping over."""
    p = (near[rng.integers(0, len(near), count)] + (rng.random((count, 3)) - .5) * cell).astype(F)
    for _ in range(3):
        p -= unit(slope(fn, p)) * fn(p)[:, None]
    up = np.abs(unit(slope(fn, p))[:, 1]) > .86                      # flat tops get their lines the other way
    tight = rng.random(count) > loose
    keep = np.ones((count, 3), F)
    for ax, at in ((1, tight & ~up), (0, tight & up)):
        p[at, ax] = np.round(p[at, ax] / gap) * gap + rng.normal(0, gap * .05, at.sum())
        keep[at, ax] = 0
    for _ in range(6):                                                # slide along the line until it touches
        s = slope(fn, p) * keep
        p -= s * (np.clip(fn(p), -.05, .05) / np.maximum((s * s).sum(1), .08))[:, None]
    ok = np.abs(fn(p)) < .004
    p, tight = p[ok], tight[ok]
    h = .03
    bend = sum(fn(p + e) + fn(p - e) for e in np.eye(3, dtype=F) * h) - 6 * fn(p)
    edge = 1 + 1.5 * np.clip(bend / h / 1.6, 0, 1)                    # edges catch the light
    return p, unit(slope(fn, p)).astype(F), (np.where(tight, 1., .45) * edge).astype(F)


class Thing:
    """What the video is about: solid parts that can move, and named points worth tracking.

    parts   name -> shape function            poses   name -> {part: dict(turn=(yaw, pitch, roll), move=(x, y, z), size=1)}
    joints  name -> (part, (x, y, z))         pivots  part -> the point it turns around
    groups  label -> joint names in a row     bones   pairs of joint names to connect with a line
    bright  part -> how much light it gets, 1 is normal. Raise small parts that sink into what is behind them
    """

    def __init__(self, name, parts, poses, joints, groups=None, bones=(), pivots=None, bright=None, points=140_000, gap=.0137, room=1.25, seed=5):
        self.name, self.poses, self.parts = name, poses, list(parts)
        self.first = next(iter(poses))
        self.joints = list(joints)
        self.groups = {k: [self.joints.index(j) for j in v] for k, v in (groups or {}).items()}
        self.bones = [(self.joints.index(a), self.joints.index(b)) for a, b in bones]
        self.pivots = {k: _v(*(pivots or {}).get(k, (0, 0, 0))) for k in parts}
        self._jpart = [joints[j][0] for j in self.joints]
        self._jat = np.array([joints[j][1] for j in self.joints], F)
        rng = np.random.default_rng(seed)
        near = [cells(fn, room) for fn in parts.values()]
        dense = points * 1.25 / sum(len(c) for c, _ in near)
        got = [cover(fn, c, size, int(len(c) * dense), rng, gap) for fn, (c, size) in zip(parts.values(), near)]
        share = min(1., points / sum(len(p) for p, _, _ in got))
        for i, (p, u, s) in enumerate(got):
            at = rng.random(len(p)) < share
            got[i] = p[at], u[at], np.minimum(s[at], 1.6) * F((bright or {}).get(self.parts[i], 1.))
        self._own = np.repeat(np.arange(len(got)), [len(p) for p, _, _ in got])
        self._p, self._up, self._seen = (np.concatenate([g[k] for g in got]) for k in range(3))
        self.n = len(self._p)
        lo, hi = np.percentile(self._p[:, 1], (1, 99))
        self.order = np.clip((self._p[:, 1] - lo) / (hi - lo), 0, 1) * .75       # who comes back first: bottom to top

    def place(self, a, b, t):
        """Skin points, their outward directions, how bright each may be, and the joints."""
        p, up, j = self._p.copy(), self._up.copy(), self._jat.copy()
        for i, part in enumerate(self.parts):
            A, B = (dict(dict(turn=(0, 0, 0), move=(0, 0, 0), size=1.), **self.poses[k].get(part, {})) for k in (a, b))
            turn, move, size = (np.array(A[k], float) * (1 - t) + np.array(B[k], float) * t for k in ("turn", "move", "size"))
            R, c = rot(*turn).T.astype(F), self.pivots[part]
            at, js = self._own == i, [k for k, q in enumerate(self._jpart) if q == part]
            p[at] = (p[at] - c) @ R * F(size) + c + move.astype(F)
            up[at] = up[at] @ R
            j[js] = (j[js] - c) @ R * F(size) + c + move.astype(F)
        return p, up, self._seen, j
