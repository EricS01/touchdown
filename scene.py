"""Everybody has thrown themselves the game winner. Each beat is one short function, and the video shows these exact lines while they run.

    alone    a player in the dark with a ball. Crickets
    draw     they look up, and the play runs out of them onto the grass: X's, O's, routes
    rush     the X's get up and come. The pocket closes in
    throw    the arm goes, right before they get there
    fly      we ride along with the ball
    hang     everything slows down. Someone jumps for it: the same player
    hush     fingertips. No sound at all
    score    a stadium stands up around them
    spike    they slam the ball into the grass
    lights   which knocks the lights out, bank by bank. It was the backyard all along
    home     the ball has bounced back into both hands

w.goal is a planned place for every speck. carry(w, .5) keeps the ball and half of the player solid.
"""
import os
from functools import lru_cache
import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from kit import keys, mix, rot, smooth, steps, unit
from subject import AIR, CATCH, DONE, FLOOR, GRASS, RIDE, STEP, TALL, THROWN, WAIST, flight

T, FPS = 7.6, 30
BEATS = {"alone": 0., "draw": .45, "rush": 1.40, "throw": 2.22, "fly": 2.35, "hang": 3.35, "hush": 4.25, "score": 4.60, "spike": 5.60, "lights": 5.93, "home": 7.25}
HITS = ("rush", "fly", "score", "lights")


def alone(w, u):
    w.hold = True


def draw(w, u):
    carry(w, .48)
    w.pose = mix("alone", "ready", u / .16)
    w.goal = pour(w, chalk(w, u), u)


def rush(w, u):
    carry(w, .48)
    w.pose = mix("ready", "drop", u / .26)
    if u > .44:
        w.pose = mix("drop", "cocked", (u - .44) / .30)
    w.goal = blitz(w, w.t)


def throw(w, u):
    carry(w, .48)
    w.pose = mix("cocked", "whip", u / .13)
    w.goal = blitz(w, w.t)


def fly(w, u):
    w.pose = spiral(u)
    carry(w, 0.)
    w.goal = leave(w, wake(w, u), u)
    restart(w)


def hang(w, u):
    w.pose = spiral(u + RIDE)
    carry(w, smooth((u - .05 - .62 * w.along) / .16) * .84)
    w.goal = wake(w, u + RIDE)
    restart(w)


def hush(w, u):
    w.pose = spiral(AIR)
    carry(w, .84)
    w.goal = wake(w, AIR)


def score(w, u):
    w.pose = mix(spiral(AIR)[0], "score", u / .13)
    if u > .50:
        w.pose = mix("score", "roar", (u - .50) / .22)
    carry(w, .42)
    w.goal = stadium(w, u)


def spike(w, u):
    w.pose = slam(u)
    carry(w, .42)
    w.goal = stadium(w, u + BEATS["spike"] - BEATS["score"])


def lights(w, u):
    w.pose = slam(u + FLOOR)
    w.grip, w.goal = blackout(w, u)
    w.pull = 1 - w.grip
    pin(w)


def home(w, u):
    w.grip = 1.0
    w.settle = smooth(u / .25)


# ---------------------------------------------------------------- who holds on, and who is free

def leather(w):
    """The specks that are the ball."""
    it = w.r[:, 0] == 1
    if w.lead:
        it = np.arange(len(it)) // 3 == 5                          # the last three joints
    return it


def carry(w, share):
    """Keeps the ball whole, and this share of the player. Everything else follows w.goal."""
    w.grip = (w.r[:, :1] < share).astype(np.float32)
    w.grip[leather(w)] = 1
    w.pull = 1 - w.grip
    pin(w)


def pin(w):
    """What is held moves with the body instead of trailing behind it. The ball sits exactly in its place."""
    p, v = (w.cp, w.cv) if w.lead else (w.p, w.v)
    tight = np.where(w.grip >= 1, .22, 0) * (w.skin - p)
    p += tight
    it = leather(w)
    p[it], v[it] = w.skin[it], 0


def spiral(s):
    """The ball in the air, s seconds after the throw."""
    i = min(int(s / STEP + 1e-6), round(AIR / STEP) - 1)
    return f"spiral_{i:02d}", f"spiral_{i + 1:02d}", float(np.clip(s / STEP - i, 0, 1))


def slam(s):
    """The spike and the bounce, s seconds in."""
    i = min(int(s / STEP + 1e-6), round(DONE / STEP) - 1)
    return f"spike_{i:02d}", f"spike_{i + 1:02d}", float(np.clip(s / STEP - i, 0, 1))


def restart(w):
    """A speck that has reached the end of its path starts again at the front, without flying back through the picture."""
    if getattr(w, "was", None) is not None and not w.first and not w.lead:
        far = np.linalg.norm(w.goal - w.was, axis=1) > .8
        w.p[far], w.v[far], w.was[far] = w.goal[far], 0, w.goal[far]


def gold(w):
    """Half of the dust is gold (our side, and the ball). The other half is whatever stands against it."""
    return w.r[:, 1] < .5


# ---------------------------------------------------------------- the play, drawn on the grass

DEEP = .010
LINE = np.array([[-.44, -.30], [-.22, -.30], [0, -.30], [.22, -.30], [.44, -.30]])
ROUTES = {"X": [(-1.04, -.30), (-1.04, .34), (-.42, .92)], "Y": [(.74, -.38), (.74, .16), (.26, .40)], "A": [(-.16, -.58), (-.62, -.50), (-.80, .02)], "B": [(1.08, -.30), (1.08, .96)]}
THEM = np.array([[-.48, -.06], [-.16, -.06], [.16, -.06], [.48, -.06], [-.58, .24], [.04, .26], [.56, .22], [-1.04, .12], [1.08, .16], [.02, .74]])


def walk(line, k):
    """The point a share k of the way along a line of straight pieces."""
    line = np.array(line, float)
    d = np.r_[0, np.cumsum(np.linalg.norm(np.diff(line, axis=0), axis=1))]
    return np.stack([np.interp(k * d[-1], d, line[:, i]) for i in (0, 1)], -1)


def grass(xz, up=0.):
    return np.stack([xz[:, 0], GRASS + .012 + np.broadcast_to(up, len(xz)), xz[:, 1]], 1)


def drawn(u):
    """How much of each route is drawn, one after another."""
    return [float(smooth((u - .26 - .12 * i) / .28)) for i in range(4)]


def chalk(w, u):
    """Gold: our O's and their routes, drawn by four pens. Red: everybody else."""
    a, k, wide = w.r[:, 3], w.r[:, 2], (w.r[:, 1] * 997 % 1 - .5) * 2
    q = np.zeros((len(a), 2))
    ring = np.stack([np.cos(2 * np.pi * a), np.sin(2 * np.pi * a)], 1)
    men = np.r_[LINE, [r[0] for r in ROUTES.values()]]
    o = gold(w) & (k < .42)
    q[o] = (men[(k / .42 * 8.999).astype(int) % 9] + ring * (.072 + .008 * wide[:, None]))[o]
    for i, (line, far) in enumerate(zip(ROUTES.values(), drawn(u))):
        on = gold(w) & (k >= .42) & (((k - .42) / .58 * 3.9999).astype(int) == i)
        at = walk(line, .10 + .90 * np.minimum(a, far) * (1 if far > 0 else 0))
        way = unit(np.diff(np.array(line, float)[-2:], axis=0))
        side = np.array([[-way[0, 1], way[0, 0]]])
        head = (w.r[:, 0] * 89 % 1 < .22) & (far > .96)              # the arrow at the end
        s = np.where(wide > 0, 1, -1)[:, None]
        at = np.where(head[:, None], walk(line, np.ones(len(a))) + (side * s * .7 - way) * (a * .13)[:, None], at + side * (wide * DEEP)[:, None])
        q[on] = at[on]
    x, who = cross(w)
    q[~gold(w)] = (THEM[who] + x * .070)[~gold(w)]
    return grass(q)


def cross(w):
    """Two strokes that make an X, and whose X it is."""
    a, s = w.r[:, 3] * 2 - 1, np.where(w.r[:, 1] * 499 % 1 < .5, 1, -1)
    wide = (w.r[:, 1] * 997 % 1 - .5) * .20
    return np.stack([a + wide, s * a - s * wide], 1), (w.r[:, 2] * 9.999).astype(int)


def pour(w, to, u):
    """It runs down the player onto the grass, and spreads out into the drawing from there."""
    if w.first:
        w.start = w.here().astype(float)
    down = smooth((u - .16 * (w.start[:, 1:2] - GRASS) / 1.8) / .14)
    foot = np.c_[w.start[:, 0] * .8, np.full(len(to), GRASS + .012), w.start[:, 2]]
    away = np.linalg.norm(to - foot, axis=1, keepdims=True)
    out = smooth((u - .16 - .14 * away) / .22)
    return (w.start * (1 - down) + foot * down) * (1 - out) + to * out


# ---------------------------------------------------------------- the rush

def spot(t):
    """Where the player stands on the grass: back into the pocket, a step aside, and up into the throw."""
    D, R, F = BEATS["draw"], BEATS["rush"], BEATS["fly"] - .03
    return np.array([keys(t, (D, 0), (R, 0), (R + .35, -.14), (R + .61, .08), (F, 0)), 0, keys(t, (D, 0), (D + .40, -.72), (R, -.72), (R + .55, -.50), (F, 0))])


FACING = np.array([.86, -.50])                  # the X's turn their flat side to the camera, or nobody could read them


LEAP = np.array([.42, .10, .74, .30, .58, .95, .18, .50, .36, .82])        # how high each of them jumps at the end


def blitz(w, t):
    """Red: every X gets up off the grass, runs at the player and leaps. Gold: the pocket, a ring that keeps shrinking."""
    u, B = t - BEATS["rush"], BEATS["fly"] - BEATS["rush"]
    x, who = cross(w)
    go = np.array([.10, 0, .04, .12, .18, .10, .20, .24, .26, .16])[who]
    v = np.clip((u - go) / (B + .03 - go), 0, 1)
    at = spot(t)[[0, 2]]
    way = unit(at - THEM[who] + 1e-6)
    near = THEM[who] + (at - way * .30 - THEM[who]) * (v ** 1.6)[:, None]
    stand_, big = smooth((u - go) / .14), .070 + .060 * smooth(v / .35)
    flat = near + (FACING * x[:, :1] + [0, 1] * x[:, 1:] * (1 - stand_)[:, None]) * big[:, None]
    hop = .05 * np.abs(np.sin(13 * u + who * 1.9)) * (1 - v) + LEAP[who] * smooth((v - .45) / .55)
    q = grass(flat, stand_ * (big * (1 + x[:, 1]) + hop))
    g = gold(w)
    a, k = 2 * np.pi * w.r[:, 3] + 1.5 * u, w.r[:, 2]
    r = keys(u, (0, .58), (.30, .50), (B, .26)) + .010 * np.round(w.r[:, 0] * 89 % 1 * 2)
    ring = np.stack([at[0] + r * np.cos(a), at[1] + r * np.sin(a)], 1)
    still = chalk(w, 9.)
    turn = smooth((u - .02) / .20)
    q[g] = np.where((k < .42 * 5 / 9)[:, None], still * (1 - turn) + grass(ring) * turn, still)[g]
    run = g & (k >= .42)                                             # the receivers take off: each route pulls together into a runner
    for i, line in enumerate(ROUTES.values()):
        on = run & (((k - .42) / .58 * 3.9999).astype(int) == i)
        far = np.clip(1.25 * u / B - .55 * w.r[:, 3], 0, 1)
        q[on] = grass(walk(line, far) + .016 * (w.r[:, 1:3] * 997 % 1 - .5), .0)[on]
    return q


# ---------------------------------------------------------------- the ball in the air

def leave(w, to, u):
    """The player comes apart into the throw: what is close to the arm goes first."""
    if w.first:
        w.start = w.here().astype(float)
    far = np.linalg.norm(w.start - flight(0)[0], axis=1, keepdims=True)
    s = smooth((u - .10 * far) / .24)
    return w.start * (1 - s) + to * s


def ground(s):
    """How much grass has gone by. It slows down and stops with everything else."""
    s = min(s, 1.715)
    return keys(s, (0, 0.), (.20, .7)) if s < .2 else .7 + 6.8 * (s - .2) - 4.44 * max(s - .95, 0) ** 2


def wake(w, s):
    """Gold: three strands that the spin leaves behind the ball. Green: yard lines going by underneath."""
    at, axis, spin, size = flight(s)
    back = (w.r[:, 2] + 1.1 * ground(s) / 5.8) % 1
    calm = smooth((s - RIDE - .05) / .6)
    long, far = 2.5 - .9 * calm, size * .34 + back * (2.5 - .9 * calm)
    strand = np.floor(w.r[:, 3] * 3)
    a = 2 * np.pi * strand / 3 + np.radians(spin) - 8.5 * back
    wide = size * .25 + (.24 * back + .05) * (1 - .8 * calm)
    d = np.array(axis)
    s1 = unit(np.cross([0, 1, 0], d)); s2 = np.cross(d, s1)
    thin = (.006 + .022 * back)[:, None] * (w.r[:, [0, 1, 3]] * 997 % 1 - .5) * 2
    sag = np.stack([0 * back, -.16 * (far / long) ** 2 * (1 + calm), 0 * back], 1)
    q = np.array(at) - far[:, None] * d + (np.cos(a) * wide)[:, None] * s1 + (np.sin(a) * wide)[:, None] * s2 + thin + sag
    b = ~gold(w)
    gap, k = .62, w.r[:, 2]
    n = np.floor(w.r[:, 3] * 9)
    x = (n * gap - ground(s)) % (9 * gap) - 4.5 * gap
    z = -2.6 + 3.9 * (k / .72)
    hash_ = k > .72                                                   # the little marks between the lines
    x = np.where(hash_, (np.floor(w.r[:, 3] * 45) * gap / 5 - ground(s)) % (9 * gap) - 4.5 * gap, x)
    z = np.where(hash_, np.where(w.r[:, 0] * 89 % 1 < .5, -.95, .45) + .10 * ((k - .72) / .28 - .5), z)
    q[b] = np.stack([x + .016 * (w.r[:, 1] * 997 % 1 - .5), 0 * x + GRASS + .01, z], 1)[b]
    return q


# ---------------------------------------------------------------- the stadium

BANKS = 4


def seat(w):
    """Everybody has a seat: tier, and where around the field. The side toward the camera stays open."""
    tier = np.floor(w.r[:, 2] * 10)
    around = np.radians(-205 + 230 * steps(w.r[:, 3], 210))
    return tier, around


def bank(w):
    """Which of the four banks of lights a speck goes dark with, from the sides to the middle."""
    return np.floor(np.abs(w.r[:, 3] * 2 - 1) * 3.999)


def stadium(w, u):
    """White: the stands come up tier by tier, and a wave runs around them. Gold: goalposts, and confetti from the ball."""
    if w.first:
        w.start = w.here().astype(float)
        w.pop = np.array(flight(AIR)[0])
    tier, a = seat(w)
    out, up = smooth(u / .22)[()], smooth((u - .08 - .030 * tier) / .22)
    r = (1.35 + .17 * tier) * (.15 + .85 * out)
    wave = np.exp(-(((a - np.radians(-250 + 300 * (u - .30))) / .24) ** 2)) + np.exp(-(((a - np.radians(-250 + 300 * (u - .30) - 150)) / .24) ** 2))
    y = GRASS + (.18 + .150 * tier + .035 * (w.r[:, 0] * 89 % 1) + .11 * wave * (.5 + w.r[:, 1] * 499 % 1)) * up
    q = np.stack([r * np.cos(a) * 1.05, y, r * np.sin(a) * .92 - .25], 1)
    lamp = w.r[:, 2] * 977 % 1 < .24                                  # four towers with lights on top
    k = np.floor(w.r[:, 3] * 4)
    grid = np.stack([(np.floor(w.r[:, 0] * 89 % 1 * 5) - 2) * .085, 1.34 + np.floor(w.r[:, 1] * 499 % 1 * 3) * .085 + 0 * k], 1)
    pole = w.r[:, 1] * 331 % 1 < .22
    tx, tz = np.array([-1.95, -.86, .86, 1.95])[k.astype(int)], np.array([-1.7, -2.5, -2.5, -1.7])[k.astype(int)]
    rise = smooth((u - .05 - .05 * k) / .22)
    tower = np.stack([tx + np.where(pole, 0, grid[:, 0]), GRASS + np.where(pole, 2.3 * (w.r[:, 0] * 89 % 1), grid[:, 1] - GRASS) * rise, tz], 1)
    q = np.where(lamp[:, None], tower + w.speck * .8, q)
    g = gold(w)
    q[g] = np.where((w.r[:, 2] < .50)[:, None], posts(w, u), confetti(w, u))[g]
    return q


def posts(w, u):
    """Goalposts, pulled up out of the grass right behind the player."""
    k, a = w.r[:, 2] / .50, w.r[:, 3]
    line = np.where((k < .16)[:, None], np.stack([0 * a, -1 + 1.12 * a], 1), np.where((k < .46)[:, None], np.stack([(a * 2 - 1) * .66, 0 * a + .12], 1),
                    np.stack([np.where(k < .73, -.66, .66), .12 + 1.42 * a], 1)))
    t = 2 * np.pi * (w.r[:, 0] * 89 % 1)
    up = smooth((u - .04) / .26)
    return np.stack([line[:, 0] + .020 * np.cos(t), GRASS + (line[:, 1] - GRASS) * up, -1.05 + .020 * np.sin(t)], 1)


def confetti(w, u):
    """Shot out of the ball, slowed by the air, and then it just comes down."""
    a, lift = 2 * np.pi * w.r[:, 3], w.r[:, 2] * 977 % 1
    way = np.stack([np.cos(a) * (.35 + .75 * (w.r[:, 1] * 499 % 1)), -.35 + 1.1 * lift, np.sin(a) * (.3 + .7 * (w.r[:, 1] * 499 % 1)) - .1], 1)
    drift = np.stack([.06 * np.sin(5 * u + 40 * lift), -.34 * u * (.7 + .6 * (w.r[:, 0] * 89 % 1)) * smooth(u / .5), .06 * np.cos(4 * u + 30 * lift)], 1)
    q = w.pop + [0, -.1, 0] + way * 1.25 * (1 - np.exp(-u / .13)) + drift
    return np.maximum(q, [-9, GRASS + .01, -9])


def blackout(w, u):
    """Bank by bank it all drops to the grass, runs back in, and climbs the player from the feet up. Returns who is home, and where the rest goes."""
    if w.first:
        w.start, w.stayed = w.here().astype(float), np.where(leather(w), True, w.r[:, 0] < .42)[:, None]
    go = np.where(gold(w), .04 + .36 * (w.r[:, 2] * 977 % 1), .02 + .13 * bank(w))[:, None]
    high = np.clip((w.skin[:, 1:2] - GRASS) / 1.8, 0, 1)
    fall, run = smooth((u - go) / .18), smooth((u - go - .10) / .40)
    climb = smooth((u - .56 - .42 * high - .12 * go) / .22)
    a, r = np.arctan2(w.start[:, 2], w.start[:, 0])[:, None], np.hypot(w.start[:, 0], w.start[:, 2])[:, None]
    a, r = a + (1.2 + 3.4 * w.r[:, 2:3]) * run, r * (1 - run) + .26 * run
    floor = np.concatenate([r * np.cos(a), 0 * a + GRASS + .012, r * np.sin(a)], 1)
    low = np.concatenate([floor[:, :1], w.start[:, 1:2] * (1 - fall) + (GRASS + .012) * fall, floor[:, 2:]], 1)
    feet = w.skin * [1, 0, 1] + [0, GRASS, 0] + (w.skin * [0, 1, 0] - [0, GRASS, 0]) * climb
    near = smooth((u - .42 - .28 * high) / .20)
    done = np.where(w.stayed, 1., smooth((climb - .8) / .2))
    return done, low * (1 - near) + feet * near


def stand(name, u):
    """Where the player is: how they are turned, their position, their size. The first and last beat must match."""
    t, B = BEATS[name] + u if name != "home" else T, BEATS
    if name in ("fly", "hang", "hush"):
        size, at, turn = THROWN, np.zeros(3), 0.
    elif t >= B["score"]:
        size, at, turn = keys(t, (B["score"], THROWN), (B["score"] + .16, 1.0), (B["lights"] + .5, 1.0), (B["home"] - .1, TALL)), np.zeros(3), 0.
    else:
        size, at, turn = TALL, spot(t), keys(t, (B["rush"], 0), (B["rush"] + .35, 16), (B["rush"] + .59, -14), (B["fly"] - .04, 0))
    hop = .10 * np.sin(np.pi * np.clip((t - B["score"] - .50) / .30, 0, 1)) + .05 * np.sin(np.pi * np.clip((t - B["spike"]) / .30, 0, 1))
    return rot(turn), at + [0, GRASS + WAIST * size + hop, 0], size


# ================ LOOKS: nothing below this line reruns the physics, so camera and sound changes are quick ================

RUMBLE = ("rush", "throw")                     # the camera trembles
WIDE = False                                   # draw.py turns this on for the web clip
COVER = BEATS["score"] + .72                                  # second to use for the cover
AMBER, RED, GREEN, WHITE = (1.75, .74, .14), (2.6, .15, .12), (.30, 1.45, .52), (.85, 1.0, 1.25)


def colors(t):
    """Gold is ours, and so is the ball. The other side is red, then it is grass, then a crowd, and then grass again."""
    B = BEATS
    now = [keys(t, (B["fly"], a), (B["fly"] + .22, b), (B["hang"] + .3, b), (B["hush"], 2.6 * b), (B["score"], 2.6 * b), (B["score"] + .05, 2 * c), (B["score"] + .5, 6.5 * c), (B["lights"] + .1, 6.5 * c),
                (B["lights"] + .5, b), (B["home"], b), (T, a)) for a, b, c in zip(RED, GREEN, WHITE)]
    ours = keys(t, (0, 1.5), (B["throw"], 1.5), (B["fly"] + .1, 1.), (B["hang"] + .3, 1.), (B["hush"], 1.9), (B["score"], 1.9), (B["lights"], 1.9), (B["lights"] + .4, 1.5), (T, 1.5))
    return [np.array(AMBER) * ours, np.array(now)]


def camera(t):
    """Yaw, pitch and roll in degrees, and zoom. Everything has to end where it began."""
    D, R, F, H, S, K, L = (BEATS[k] for k in ("draw", "rush", "fly", "hush", "score", "spike", "lights"))
    yaw = keys(t, (D, 0), (D + .45, -16), (R, 14), (R + .50, -34), (F, -10), (F + .42, 26), (F + .84, 62), (F + 1.30, 24), (H, 12), (S, 12), (S + .07, -16), (K, 18), (L + .45, -18), (T - .1, 0))
    pitch = keys(t, (D, 0), (D + .45, 33), (R - .03, 33), (R + .40, 9), (F, 3), (F + .42, 6), (F + .84, 17), (F + 1.30, 2), (H, -10), (S, -10), (S + .15, 4), (K, 8), (L + .40, 21), (T - .1, 0))
    roll = keys(t, (D, 0), (R, 0), (R + .40, -6), (F - .13, 5), (F, -4), (F + .42, 7), (F + .90, -7), (H, -3), (S, -3), (S + .10, 3), (K, 0), (L, -3), (L + .12, 2), (T - .1, 0))
    zoom = keys(t, (0, 1.), (D, 1.05), (D + .42, .74), (R - .05, .78), (R + .45, .98), (F - .13, .90), (F - .02, 1.0), (F + .06, .94), (F + .84, 1.20), (F + 1.35, .98), (H, .96), (S, 1.0), (S + .07, 1.06), (S + .30, .78), (K, .84),
                (L, .94), (L + .10, .84), (L + .75, .90), (T, 1.))
    return yaw, pitch, roll, zoom * (.90 if WIDE else 1.)            # the wide picture is less tall


def exposure(t):
    """How bright the picture is. Fast white things would burn out, so it is turned down while the player runs."""
    B = BEATS
    return keys(t, (B["draw"], 1.), (B["draw"] + .12, .7), (B["draw"] + .5, .9), (B["rush"] - .04, .8), (B["rush"], .42), (B["rush"] + .10, .46), (B["rush"] + .5, .62), (B["fly"], .62), (B["fly"] + .15, .95), (B["hang"] + .2, .9), (B["hush"] + .05, .78),
                (B["score"] - .01, .72), (B["score"] + .03, .50), (B["score"] + .25, .85), (B["score"] + .5, 1.), (B["spike"] + .15, .9), (B["lights"] - .03, .34), (B["lights"] + .07, .36), (B["lights"] + .28, .85), (B["lights"] + .65, .62), (B["home"] - .1, .62), (B["home"] + .2, 1.), (T, 1.))


# ---------------------------------------------------------------- the game's own graphics: scoreboard, pass icons, yards

CONDENSED = ["/System/Library/Fonts/Supplemental/DIN Condensed Bold.ttf", "C:/Windows/Fonts/impact.ttf"]


@lru_cache(maxsize=12)
def type_(px):
    path = next((f for f in CONDENSED if os.path.exists(f)), None)
    return ImageFont.truetype(path, px) if path else ImageFont.load_default(px)


@lru_cache(maxsize=64)
def board(home, down, clock):
    """The scoreboard, leaning forward like the ones on television."""
    im = Image.new("L", (800, 64))
    d, x = ImageDraw.Draw(im), 26
    for word, wide, full in (("HOME", 118, 0), (home, 74, 1), ("AWAY", 118, 0), ("24", 74, 1), (down, 164, 0), (clock, 112, 1)):
        d.rectangle((x, 4, x + wide - 6, 59), fill=238 if full else 46)
        d.text((x + wide / 2 - 3, 35), word, font=type_(50 if full else 40), fill=0 if full else 245, anchor="mm")
        x += wide
    return im.transform(im.size, Image.AFFINE, (1, .20, -6, 0, 1, 0), Image.BICUBIC)


def say(ink, x, y, text, px, b=1.):
    """Leaning type."""
    wide = int(type_(px).getlength(text)) + px
    im = Image.new("L", (wide, int(px * 1.3)))
    ImageDraw.Draw(im).text((px * .3, px * .68), text, font=type_(px), fill=int(255 * b), anchor="lm")
    im = im.transform(im.size, Image.AFFINE, (1, .20, -px * .12, 0, 1, 0), Image.BICUBIC)
    ink.im.paste(255, (int(x), int(y - px * .65)), im)


def graphics(ink, t, spot):
    """They only exist while the player imagines the game: they switch on with the play and die with the stadium lights."""
    B = BEATS
    W_, FOOT, yards_at = (1280, 690, (800, 104)) if WIDE else (1080, 1226, (690, 300))      # width of the picture, where the scoreboard sits, and the yards
    on = B["draw"] + .30 < t < B["lights"] + .30 and not (B["lights"] + .07 < t < B["lights"] + .13 or B["lights"] + .20 < t < B["lights"] + .24)
    if on:
        left = 3 - int(np.clip((t - B["draw"]) / (B["hang"] + .35 - B["draw"]) * 3, 0, 3))
        x, y = W_ // 2 - 372, FOOT
        for layer in [ink.lines] + [q for _, q in ink.tints]:
            layer[y - 2:y + 66, x + 20:x + 690] = 0
        ink.shade.append((x + 20, y, x + 690, y + 64))
        slide = int(62 * (1 - smooth((t - B["draw"] - .30) / .16)))
        won = t >= B["score"]
        ink.im.paste(board("26" if won and (t > B["score"] + .5 or int(t * 15) % 2) else "20", "FINAL" if won else "4TH & 10", f"0:0{left}").crop((0, 0, 800, 64 - slide)), (x, y + slide))
    def line(x0, y0, x1, y1, b, wide=2):                             # stops above the scoreboard
        inside, a, z = cv2.clipLine((0, 0, W_, FOOT - 4), (int(x0), int(y0)), (int(x1), int(y1)))
        if inside:
            ink.line(*a, *z, b, wide)
    if B["draw"] + .15 < t < B["fly"] + .1:                          # the field, as thin lines on the grass
        b = .30 * smooth((t - B["draw"] - .15) / .3) * (1 - smooth((t - B["throw"]) / .2))
        for z in np.arange(-.9, 1.06, .32):
            (x0, x1), (y0, y1), _ = spot([[-1.35, GRASS, z], [1.35, GRASS, z]])
            line(x0, y0, x1, y1, b)
        for x in (-1.35, 1.35):
            (x0, x1), (y0, y1), _ = spot([[x, GRASS, -.9], [x, GRASS, 1.02]])
            line(x0, y0, x1, y1, b)
    if B["draw"] + .45 < t < B["throw"]:                             # every receiver gets a button
        for i, (name, line) in enumerate(ROUTES.items()):
            u = t - B["draw"] - .50 - .12 * i
            if u > 0:
                at = walk(line, 1. if t < B["rush"] else min(1.25 * (t - B["rush"]) / (B["fly"] - B["rush"]), 1.))
                (x,), (y,), _ = spot([at[0], GRASS + .17, at[1]])
                r = 25 * (1 + .6 * np.exp(-u / .06))
                if 40 < x < W_ - 40 and y < FOOT - 20:
                    ink.d.ellipse((x - r, y - r, x + r, y + r), fill=240)
                    ink.d.text((x, y + 3), name, font=type_(38), fill=0, anchor="mm")
    if B["fly"] + .12 < t < B["score"]:
        s = t - B["fly"]
        yards = int(61 * min(ground(s) / ground(AIR), 1))
        x, y = yards_at[0] + 56 * smooth((s - RIDE) / .5), yards_at[1]
        say(ink, x, y, f"{yards} YDS", 92)
        say(ink, x + 4, y + 66, f"CATCH CHANCE {max(1, round(9 - 8 * smooth(s / 1.5)))}%", 36, .85)
    if B["hang"] + .05 < t < B["score"]:                             # where it comes down
        u = smooth((t - B["hang"]) / .8)
        a = np.linspace(0, 2 * np.pi, 49)
        for r in (.62 - .36 * u, .67 - .36 * u):
            x, y, _ = spot(np.stack([.05 + r * np.cos(a), 0 * a + GRASS + .02, r * np.sin(a) - .25], 1))
            ink.tinted(AMBER, lambda: [line(x[k], y[k], x[k + 1], y[k + 1], .9) for k in range(0, 48, 1 if r < .64 - .36 * u else 2)])


SILENCE = ("hush", "score")                    # nothing at all plays between these two, so the last hit lands


def sound(s):
    """Every sound and when it plays. s = sound.py. Use the times in BEATS, never typed seconds."""
    import voices as v
    B, at = BEATS, lambda *pairs: np.interp(s.t, *zip(*pairs))
    caught, count = B["lights"] + CATCH - FLOOR, .145
    night = at((0, 1.), (B["draw"], 1.), (B["draw"] + .5, .25), (B["rush"], 0.), (B["lights"] + .45, 0.), (B["home"] - .2, 1.), (T, 1.))
    people = at((B["draw"] + .2, 0.), (B["rush"], .035), (B["rush"] + .1, .07), (B["fly"], .13), (B["fly"] + .3, .15), (B["hang"], .12), (B["hush"], .05), (B["score"] - .01, .0), (B["score"] + .01, .24), (B["score"] + .30, .34),
                (B["score"] + .8, .28), (B["spike"] + .15, .18), (B["lights"], .26), (B["lights"] + .10, .17), (B["lights"] + .25, .10), (B["lights"] + .55, .0))
    wall = at((B["hang"] - .2, 0.), (B["hang"] + .3, 1.), (B["hush"], 1.), (B["score"] - .01, 0.))
    return [
        v.crickets(night) * 2.4, v.slap(B["draw"] + .05) * .55, v.pens([B["draw"] + .26 + .12 * i for i in range(4)], .28), v.sticks([B["rush"] - count * k for k in (4, 3, 2, 1)]),
        v.crowd(people, wall), v.hut(B["rush"] - .06), v.pads(B["rush"] + .03, 300, .80), v.feet(B["rush"] + .05, B["fly"]) * 1.3, v.drumline(B["rush"] + .08, B["fly"] - .02, .083) * 1.7,
        v.pads(B["fly"] + .045, 320, .42), v.launch(B["fly"]) * .55, v.spiral(B["fly"] + .05, B["hush"], B["hang"] - .1) * .62, v.hope(B["fly"] + .35, B["hush"]), *[v.heart(B["hang"] + x, g) for x, g in ((.02, .42), (.36, .52), (.71, .64))],
        s.hit(B["score"], 1.35, 300) * 1.05, v.slap(B["score"], 1.5), v.crash(B["score"], .75, 340) * 1.5,
        v.horns(B["score"] + .01, ("D2", "A2", "D3", "A3", "D4", "Fs4"), .46, 350) * .72, v.horns(B["score"] + .50, ("D2", "G3", "B3", "D4", "G4"), .20, 360) * .50, v.horns(B["score"] + .73, ("A2", "A3", "E4", "A4"), .20, 370) * .50,
        v.horns(B["score"] + .96, ("D2", "D3", "A3", "D4", "Fs4", "A4", "D5"), B["lights"] - B["score"] - .96, 380) * .56, v.sing(B["score"], B["score"] + .50, ("D4", "Fs4", "A4"), 400, .13), v.sing(B["score"] + .50, B["score"] + .96, ("D4", "G4", "B4"), 430, .11),
        v.sing(B["score"] + .96, B["lights"], ("D4", "Fs4", "A4", "D5"), 460, .12), v.drumline(B["score"] + .50, B["lights"] - .03, .0575) * .55,
        v.spiked(B["lights"]), v.dying(B["lights"] + .01, .62), v.clunks([B["lights"] + .04 + .13 * k for k in range(4)]), s.regroup(B["lights"] + .45, B["home"] - .10) * .65, v.slap(caught, .55), v.alone(B["lights"] + .55, B["home"] + .25),
    ]
