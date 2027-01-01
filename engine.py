"""Moves the dust: 140,000 specks and 84 tracked points, pushed around by the beats in scene.py.

Results are cached. Only a change to the beats, the subject or this file works them out again.
"""
import hashlib, os, re, sys
os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")             # the work is already split across processes
from multiprocessing import Pool
import numpy as np
import kit, scene
from kit import F, flow, rot, smooth, unit
from scene import BEATS, FPS, T
from subject import THING

SUB = 4                                      # steps per frame
N, DT = round(T * FPS), 1 / (FPS * SUB)
TRACKED, STRANDS, NJ = 84, 8, len(THING.joints)
HERE = os.path.dirname(os.path.abspath(__file__))
KNOBS = ["grip", "weave", "drag", "noise", "orbit", "tail"]


def beat_at(t):
    name = [b for b in BEATS if BEATS[b] <= t + 1e-6][-1]
    return name, t - BEATS[name]


class World:
    def __init__(self, part=slice(None), lead=None):
        n, rng = THING.n, np.random.default_rng(11)
        self.along = (THING.order[:, None] + rng.random((n, 1)) * .12).astype(F)
        self.core, self.speck = np.array([.02, .10, .35], F), rng.normal(0, .006, (n, 3)).astype(F)
        self.speck[rng.random(n) < .012] *= 90
        self.shell = unit(rng.normal(0, 1, (n, 3))).astype(F) * (rng.random((n, 1)) ** .45).astype(F)
        self.cshell = unit(rng.normal(0, 1, (TRACKED, 3))) * (.55 + .6 * rng.random((TRACKED, 1)))
        self.axis = unit(rng.normal(0, 1, (TRACKED, 3)) + [0, .8, .6])
        # every speck rides behind one tracked point, on one strand of its braid
        self.boss = rng.integers(0, TRACKED, n)
        self.lag = (rng.random(n) ** 1.25).astype(F)
        self.strand = rng.integers(0, STRANDS, n)
        self.stray = rng.random((n, 1)) < .20
        self.rate = (.7 + .6 * rng.random((n, 1))).astype(F)
        self.r = rng.random((n, 4)).astype(F)                          # four numbers per speck, to deal out planned shapes
        if hasattr(THING, "loose"):                                    # parts that leave first, whatever share stays
            self.r[THING.loose, 0] = 1
        if hasattr(THING, "team"):                                     # the second number says which of two shapes a speck belongs to
            self.r[:, 1] = np.where(THING.team < 0, self.r[:, 1], (self.r[:, 1] + THING.team) / 2)
        for k in ("along", "speck", "shell", "boss", "lag", "strand", "stray", "rate", "r"):
            setattr(self, k, getattr(self, k)[part])
        if lead is not None:                                          # the tracked points: joints first, then specks of skin
            self.along = np.r_[np.linspace(.27, 1.1, NJ), self.along[lead, 0]][:, None]
            self.speck, self.shell, self.r = self.speck[:TRACKED], self.shell[:TRACKED], self.r[:TRACKED].copy()
            self.r[:, 0] = np.where(np.arange(TRACKED) < NJ, 0, .99)      # joints stay on the thing, the others lead the dust
        self.p, self.v = np.zeros((len(self.along), 3), F), np.zeros((len(self.along), 3), F)
        self.lead = lead is not None
        self.cp, self.cv = np.zeros((TRACKED, 3)), np.zeros((TRACKED, 3))
        self.first, self.joints = False, np.zeros((NJ, 3))

    def knobs(self):
        self.grip, self.weave, self.suck, self.settle, self.orbit, self.spin, self.fall = 0., 0., 0., 0., 0., 0., 0.
        self.drag, self.noise, self.tail, self.brake, self.wind, self.pose = 2., 1., .3, .35, (0, 0, 0), THING.first
        self.hold, self.dot, self.half, self.named = False, False, False, True
        self.goal, self.pull = None, 1.

    def here(self):
        """Where every speck is right now."""
        return (self.cp if self.lead else self.p).astype(F)

    def stay(self, share, only=None):
        """This share of the dust holds the thing together. The rest (or only team 0 or 1 of it) follows a planned shape."""
        free = self.r[:, :1] >= share
        if only is not None:
            free = free & ((self.r[:, 1:2] >= .5) == only)
        self.grip = 1 - free.astype(F)
        self.pull = 1 - self.grip

    def chase(self, p, v):
        """The push that takes every speck to its planned place, moving along with that place."""
        now, was = self.goal, self.was
        way = (now - was) / DT if was is not None and not self.first else 0 * v
        k = self.pull * 1500 * self.rate[:len(p)]
        return (now - p) * k - (v - np.clip(way, -24, 24)) * np.sqrt(k) * 1.8

    def at(self, *names):
        """Where a joint is right now (or the middle of several)."""
        return np.mean([self.joints[THING.joints.index(k)] for k in names], 0)


def steps(key):
    """A pose is worked out at twelve points on the way, and blended in between."""
    a, b, t = key
    lo = min(int(t * 12), 11) if a != b else 0
    return (a, b, lo / 12), (a, b, (lo + 1) / 12), t * 12 - lo if a != b else 0.


def between(shapes, key):
    lo, hi, u = steps(key)
    if u < 1e-6:
        return shapes[lo]
    A, B = shapes[lo], shapes[hi]
    return A[0] * F(1 - u) + B[0] * F(u), A[1] if u < .5 else B[1], A[2], A[3] * F(1 - u) + B[3] * F(u)


def timeline(w, shapes, order):
    """Steps through the video. At every step: this beat's knobs, and where the skin is."""
    last = None
    for i in range(N * SUB):
        t = i * DT
        name, u = beat_at(t)
        w.was = w.goal if i else None
        w.knobs(); w.first = name != last; last = name; w.t = t
        p, up, seen, j = between(shapes, order[i])
        R, off, size = scene.stand(name, u)
        put = lambda q: ((q @ R.T) * size + off).astype(F)
        w.joints, w.skin = put(j), put(p)
        if w.lead:
            w.skin = np.concatenate([w.joints, w.skin]).astype(F)
        if not i:
            w.home = w.skin.copy()                                     # where everything has to end up again
        if i:
            getattr(scene, name)(w, u)
        else:
            w.hold = True
        yield i, t, put(p), up @ R.T, seen


def blow(w, p, v):
    """Wind and whirlwind."""
    a = np.array(w.wind, F)
    if w.spin:
        r = np.hypot(p[:, 0], p[:, 2])[:, None] + .15
        way = np.stack([p[:, 2], 0 * p[:, 0], -p[:, 0]], 1) / r
        a = a + (way * w.spin * np.minimum(r, .9) - v * [1, 0, 1]) * 5 - p * [1, 0, 1] * w.spin ** 2 * 1.1
    return a


def fly_tracked(shapes, order, pick):
    """The 84 tracked points. They lead, the dust follows."""
    w = World(lead=pick)
    C, J = np.zeros((N * SUB, TRACKED, 3), F), np.zeros((N, NJ, 3), F)
    joint = (np.arange(TRACKED) < NJ)[:, None]
    for i, t, q, _, _ in timeline(w, shapes, order):
        spot = np.concatenate([w.joints, q])
        if w.hold:
            w.cv, w.cp = np.clip((spot - w.cp) / DT, -8, 8) * (i > 0), spot.astype(float)
        elif w.dot:
            w.cp[:], w.cv[:] = w.core, 0
        else:
            g = np.where(joint, np.minimum(1, w.grip * 1.6), 0) if w.half else w.grip
            fly = 1 - g
            a = (-w.orbit ** 2 * (w.cp - [0, .06, 0]) + w.orbit * 1.1 * np.cross(w.axis, w.cp)) * fly
            a = a + (w.noise * 1.6 * flow(w.cp.astype(F), t, 2.1) - w.cv * w.drag * w.brake) * fly
            a = a + blow(w, w.cp, w.cv) * fly + w.suck * 1.4 * (w.core - w.cp) - w.cv * (14 if w.suck else 0)
            a[:, 1] -= w.fall
            if w.goal is not None:
                a = a * (1 - w.pull) + w.chase(w.cp, w.cv)
            a = a + g * (900 * (spot - w.cp) - 46 * w.cv)
            w.cv = w.cv + a * DT
            w.cp = w.cp + w.cv * DT + (spot - w.cp) * w.settle
        C[i] = w.cp
        if i % SUB == 0:
            J[i // SUB] = w.joints
    return C, J


def fly_dust(job):
    """One share of the dust, start to finish."""
    path, lo_n, hi_n, shapes, order, C = job
    w = World(slice(lo_n, hi_n))
    kit.SEED[0] = lo_n
    past = np.concatenate([np.repeat(C[:1], 400, 0), C])             # where the tracked points have been
    P, S = (np.load(path + e, mmap_mode="r+") for e in ("-p.npy", "-s.npy"))
    turns = w.strand * (2 * np.pi / (STRANDS / 2))
    way, axis = np.where(w.strand % 2, 1, -1), w.axis[w.boss].astype(F)
    wide, tied = (.006 + .085 * w.lag ** .8)[:, None], np.where(w.stray, 0, 1).astype(F)
    info = []
    for i, t, q, up, seen in timeline(w, shapes, order):
        if w.hold:
            w.v[:], w.p = 0, q.copy()
        elif w.dot:
            w.v[:], w.p[:] = 0, w.core + w.speck
        else:
            a = flow(w.p, t, 2.4) * (w.noise * 2.2) + flow(w.p, -t, 6.1) * (w.noise * .9) - w.v * w.drag
            a[:, 1] -= w.fall
            if np.max(w.weave) > 0:                                   # ride the path of a tracked point, a little later
                back = i + 400 - w.lag * (w.tail / DT)
                lo = np.floor(back).astype(int)
                fr = (back - lo)[:, None].astype(F)
                A, B = past[lo, w.boss], past[np.minimum(lo + 1, len(past) - 1), w.boss]
                d = unit(B - A + 1e-7)
                n1 = unit(np.cross(d, axis))
                ang = (turns + way * back * (DT * 34)).astype(F)[:, None]
                spot = A * (1 - fr) + B * fr + (np.cos(ang) * n1 + np.sin(ang) * np.cross(d, n1)) * wide
                a += (spot - w.p) * ((4 + 696 * tied) * w.rate * w.weave) - w.v * (tied * 34 * w.weave)
            if np.max(w.weave) < 1 and (w.spin or any(w.wind)):
                a += blow(w, w.p, w.v) * (1 - w.weave) * (1 - w.grip)
            if w.goal is not None:
                a = a * (1 - w.pull) + w.chase(w.p, w.v)
            if np.max(w.grip) > 0:
                k = w.grip * (1300 * w.rate)
                if w.half:                                            # the rest of the dust keeps storming around it
                    k = k * (w.lag[:, None] > .22)
                    a = np.where(k > 0, 0, a)
                a += (q - w.p) * k - w.v * (np.sqrt(k) * 1.7)
            if w.suck:
                a += (w.core + w.speck - w.p) * (w.suck * 2.2 * w.rate) - w.v * 14
            w.v += (a * DT).astype(F)
            w.v *= np.minimum(1, 22 / np.maximum(np.linalg.norm(w.v, axis=1, keepdims=True), 1e-6))
            w.p = (w.p + w.v * DT).astype(F)
            if w.settle:
                w.p += (q - w.p) * w.settle
        if i % SUB == 0:
            f, held = i // SUB, w.hold or np.max(w.grip) > 0
            near = np.clip(1 - (np.linalg.norm(w.p - q, axis=1) - .012) / .05, 0, 1) * (seen > 0) if held else np.zeros(len(q))
            own = (near <= .5) & (np.broadcast_to(w.grip, (len(q), 1))[:, 0] > .5)
            mine = np.where(own, -np.maximum(near, .009), near)       # below zero: part of the thing, but not back on it yet
            P[f, lo_n:hi_n], S[f, lo_n:hi_n, :3], S[f, lo_n:hi_n, 3] = w.p, np.clip(up * 127, -127, 127), mine * 127
            info.append([1. if w.hold else np.max(w.grip)] + [np.mean(getattr(w, k)) for k in KNOBS[1:]] + [np.linalg.norm(w.v, axis=1).mean(), near.mean(), np.mean(w.pull) if w.goal is not None else 0.])
    P.flush(); S.flush()
    return info


def stamp():
    """Changes whenever the movement does. The LOOKS half of scene.py does not count."""
    src = [open(os.path.join(HERE, f), "rb").read() for f in ("engine.py", "kit.py", "subject.py", "hand.py") if os.path.exists(os.path.join(HERE, f))]
    return hashlib.md5(b"".join(src) + open(os.path.join(HERE, "scene.py"), "rb").read().split(b"# ====")[0]).hexdigest()[:10]


def _place(key):
    """One pose, kept on disk until the subject itself changes, because working out skin is the slow part."""
    src = b"".join(open(os.path.join(HERE, f), "rb").read() for f in ("subject.py", "hand.py") if os.path.exists(os.path.join(HERE, f)))
    src = re.sub(rb"(?ms)^POSES = \{.*?^\}\n", b"", src)              # changing the angles of one pose only redoes that pose
    table = getattr(sys.modules.get(type(THING).__module__), "POSES", {})
    path = os.path.join(HERE, "cache", "poses", hashlib.md5(src + repr((key, [table.get(k) for k in key[:2]])).encode()).hexdigest()[:16] + ".npz")
    if os.path.exists(path):
        d = np.load(path)
        return tuple(d[k] for k in ("p", "up", "seen", "j"))
    got = THING.place(*key)
    np.savez(path[:-4] + f"-{os.getpid()}.npz", **dict(zip(("p", "up", "seen", "j"), got)))
    os.replace(path[:-4] + f"-{os.getpid()}.npz", path)
    return got


def plan():
    """The pose at every step, and what each frame is: solid, a single point, half built, named."""
    w, order, marks, poses = World(slice(0, 8)), [], [], []
    for i in range(N * SUB):
        w.knobs(); w.joints, w.skin, w.home = np.zeros((NJ, 3)), np.zeros((8, 3), F), np.zeros((8, 3), F)
        name, u = beat_at(i * DT)
        w.first = i == 0 or beat_at((i - 1) * DT)[0] != name; w.t = i * DT
        getattr(scene, name)(w, u)
        key = w.pose if isinstance(w.pose, tuple) else (w.pose, w.pose, 0.)
        order.append(key)
        if i % SUB == 0:
            marks.append([w.hold or w.settle > 0, w.dot, w.half, w.named]); poses.append(key[1] if key[2] > .5 else key[0])
    return order, np.array(marks, bool), poses


def run(cache=os.path.join(HERE, "cache")):
    """Works out every frame once and stores it, so the pictures can be drawn in parallel."""
    path = os.path.join(cache, stamp())
    if os.path.exists(path + "-done"):
        return path
    os.makedirs(os.path.join(HERE, "cache", "poses"), exist_ok=True)
    for f in os.listdir(cache):
        if f != "poses":
            os.remove(os.path.join(cache, f))
    order, marks, poses = plan()
    n, todo, cores = THING.n, sorted({s for k in order for s in steps(k)[:2 if steps(k)[2] > 1e-6 else 1]}), max(1, (os.cpu_count() or 2) - 1)
    with Pool(cores) as pool:
        shapes = dict(zip(todo, pool.map(_place, todo, chunksize=1)))
        first, _, seen, _ = between(shapes, order[0])
        pick = np.random.default_rng(4).choice(np.flatnonzero((seen > 0) & (np.abs(first).max(1) < 1.1)), TRACKED - NJ, replace=False)
        some = lambda at: {k: (p[at], up[at], s[at], j) for k, (p, up, s, j) in shapes.items()}
        C, J = fly_tracked(some(pick), order, pick)
        np.lib.format.open_memmap(path + "-p.npy", "w+", np.float16, (N, n, 3)).flush()
        np.lib.format.open_memmap(path + "-s.npy", "w+", np.int8, (N, n, 4)).flush()
        cuts = np.linspace(0, n, cores * 2 + 1).astype(int)
        info = pool.map(fly_dust, [(path, a, b, some(slice(a, b)), order, C) for a, b in zip(cuts, cuts[1:])], chunksize=1)
    np.savez(path + "-c.npz", C=C, J=J, info=np.mean(info, 0), seen=seen, marks=marks, poses=poses,
             team=World().r[:, 1] >= .5, lead=World(lead=pick).r[:, 1] >= .5)
    open(path + "-done", "w").close()
    return path
