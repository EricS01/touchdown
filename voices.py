"""The voices of this video, made from math alone. Nothing here is a recording.

Real:       crickets, a hand on leather, one held note at the very end
Imagined:   pens on a board, a count-in on drumsticks, a drumline, running feet, a crowd, a choir, brass
Everything imagined goes dark with the stadium lights. Only the catch gets the floor-shaking boom.
"""
import numpy as np
from sound import HZ, N, SR, T, between, burst, drop, noise, since, smooth, sweep, t, tone

after = lambda at: np.maximum(since(at), 0)
on = lambda at: since(at) >= 0
saw = lambda f, start=0.: 2 * ((np.cumsum(np.broadcast_to(f, N)) / SR + start) % 1) - 1
share = lambda a, b: np.clip((t - a) / (b - a), 0, 1)
peak = lambda x: x / np.abs(x).max()
side = lambda x, p: np.array([x * np.sqrt((1 - p) / 2), x * np.sqrt((1 + p) / 2)]) * 1.4
MOUTH = {"oo": [(300, 1., .35), (870, .30, .30), (2240, .05, .25)], "ah": [(730, 1., .42), (1090, .75, .30), (2440, .30, .30), (3400, .16, .30)]}
NOTE = dict(D2=73.42, A2=110., D3=146.83, G3=196., A3=220., B3=246.94, D4=293.66, E4=329.63, Fs4=369.99, G4=392., A4=440., B4=493.88, D5=587.33, Fs5=739.99)


def shape(x, curve):
    """Keeps more or less of each pitch."""
    return np.fft.irfft(np.fft.rfft(x) * curve, N)


def below(f):
    return 1 / (1 + (HZ / f) ** 4)


def band(f, wide):
    return np.exp(-(np.log2(np.maximum(HZ, 1) / f) / wide) ** 2)


def room(x, long, wet, seed=90):
    """The space around a sound."""
    x = np.broadcast_to(x, (2, N))
    ring = np.random.default_rng(seed).normal(size=(2, N)) * np.exp(-3 * np.arange(N) / SR / long)
    ring /= np.sqrt((ring ** 2).sum(1, keepdims=True))
    return x + wet * np.fft.irfft(np.fft.rfft(x) * np.fft.rfft(ring) * below(5200), N)


def bits(long):
    return np.arange(int(long * SR)) / SR


# ---------------------------------------------------------------- the backyard

def crickets(level):
    """Two of them, answering each other. A whole number of chirps fits the video, so it loops."""
    out, s = np.zeros((2, N)), bits(.15)
    for who, (f, many, off, pan) in enumerate(((4150, 15, .05, -.6), (4620, 11, .31, .7))):
        chirp = np.sin(2 * np.pi * f * s) * np.maximum(np.sin(2 * np.pi * 27 * s), 0) ** 1.5 * np.minimum(s / .03, 1) * np.exp(-np.maximum(s - .08, 0) / .02)
        for k in range(many):
            drop(out, (off + k * T / many) % T, chirp, pan, .8 if who else 1.)
    return (out * .085 + np.array([noise(180, 700, 20 + i) for i in range(2)]) * .010) * level


def slap(at, hard=1.):
    """A palm on leather."""
    s = after(at)
    return (burst(at, 500, 4200, .014, 30) * .50 + np.sin(2 * np.pi * (165 * s + 2.2 * (1 - np.exp(-s / .012)))) * np.exp(-s / .045) * on(at) * .75) * hard


# ---------------------------------------------------------------- the play

def pens(starts, long):
    """A marker on a board, one stroke per route, and quick little crosses in between."""
    out, r = np.zeros((2, N)), np.random.default_rng(41)
    for k, at in enumerate(starts):
        u = share(at, at + long)
        grain = .55 + .45 * np.sin(2 * np.pi * (58 + 9 * k) * t + 3 * np.sin(2 * np.pi * 7 * t))
        out += side(sweep(2300 * (1 + .5 * u + .12 * k), 42 + 5 * k, .30) * np.sin(np.pi * u) ** .7 * grain * .20, (-.7, .5, -.4, .8)[k])
    for k in range(10):
        for m in (0, .038):
            s = bits(.03)
            drop(out, starts[0] - .12 + k * .052 + m, r.normal(size=len(s)) * np.exp(-s / .007) * np.sin(2 * np.pi * (2600 + 500 * m * 26) * s), r.uniform(-.8, .8), .16)
    return out


def sticks(times):
    """The drummer counts everybody in."""
    out, s = np.zeros((2, N)), bits(.09)
    for k, at in enumerate(times):
        x = sum(np.sin(2 * np.pi * f * s) * np.exp(-s / d) * a for f, d, a in ((1180, .014, 1), (2370, .009, .7), (3650, .005, .5)))
        drop(out, at, x, (-.25, .25)[k % 2], .30 + .05 * k)
    return room(out, .5, .35, 60)


def hut(at):
    """One short word."""
    s = after(at)
    x = saw(118 * 2 ** (-.35 * np.minimum(s / .16, 1))) + .5 * noise(900, 5000, 50) * np.exp(-s / .02)
    v = peak(shape(x, band(640, .42) + .7 * band(1180, .30) + .25 * band(2500, .3)))
    return room(v * smooth(s / .010) * np.exp(-np.maximum(s - .07, 0) / .030) * on(at), .8, .5, 51) * .55


def pads(at, seed, size=1.):
    """Helmets and shoulder pads: a hard, hollow plastic crack."""
    s = after(at)
    shell = sum(np.sin(2 * np.pi * f * s + k) * np.exp(-s / d) * a for k, (f, d, a) in enumerate(((410, .030, 1), (655, .024, .9), (1130, .016, .7), (1890, .010, .5))))
    return np.array([(shell * on(at) * .42 + burst(at, 900, 7000, .022, seed + i) * .42 + burst(at + .012, 250, 1400, .07, seed + 4 + i) * .24) * size for i in range(2)])


def feet(a, b, seed=70):
    """Ten people running at you: more and more steps, louder, and from the sides to the middle."""
    out, r, s = np.zeros((2, N)), np.random.default_rng(seed), bits(.10)
    at = a
    while at < b:
        u = (at - a) / (b - a)
        x = np.sin(2 * np.pi * (r.uniform(105, 150) * s + .9 * (1 - np.exp(-s / .01)))) * np.exp(-s / .026) + .35 * r.normal(size=len(s)) * np.exp(-s / .010)
        drop(out, at, x, r.choice([-1, 1]) * (1 - u) * .9, .16 + .34 * u ** 1.3)
        at += r.uniform(.6, 1.3) * (.085 - .050 * u)
    return out


def drumline(a, b, step):
    """Snares in sixteenths with the accents moving around, tenors answering, and a roll into the end."""
    out, r = np.zeros((2, N)), np.random.default_rng(80)
    s = bits(.16)
    rattle = shape(np.r_[r.normal(size=len(s)), np.zeros(N - len(s))], band(4200, 1.3))[:len(s)]
    snare = peak(rattle) * np.exp(-s / .034) + .7 * np.sin(2 * np.pi * (215 * s + .8 * (1 - np.exp(-s / .008)))) * np.exp(-s / .030)
    n = round((b - a) / step)
    for k in range(n):
        u, loud = k / n, (1., .30, .34, .85, .28, .36, .95, .40)[k % 8]
        drop(out, a + k * step, snare, -.15, (.15 + .20 * u) * loud)
        if k % 8 in (2, 5, 7):
            f = (150, 190, 235)[(k // 2) % 3]
            drop(out, a + k * step, np.sin(2 * np.pi * (f * s + 1.1 * (1 - np.exp(-s / .012)))) * np.exp(-s / .070), (-.6, .1, .6)[k % 3], .26)
    for k in range(int(.26 / .024)):                                 # the roll
        drop(out, b - .26 + k * .024, snare, .12, .07 + .20 * (k / 11) ** 1.5)
    return room(out, .9, .40, 81)


# ---------------------------------------------------------------- the ball

def launch(at):
    """An arm, and then air being cut."""
    u = np.clip((t - at + .10) / .30, 0, 1)
    x = np.array([sweep(260 * 11 ** np.sin(np.pi * np.clip(u * .9, 0, 1)), 95 + 20 * i, .5) for i in range(2)]) * np.sin(np.pi * u) ** 1.6
    return x * .62 + burst(at, 1400, 9000, .018, 97) * .45 + np.tanh(2 * np.sin(2 * np.pi * (96 * after(at) + 4 * (1 - np.exp(-after(at) / .03))))) * np.exp(-after(at) / .09) * on(at) * .42


def spiral(a, b, slow):
    """The laces beating the air. When time slows down, so does the beat, and the pitch sinks."""
    down = smooth((t - slow) / .5)
    beat = .5 + .5 * np.sin(2 * np.pi * np.cumsum(21 * (1 - .78 * down)) / SR)
    x = np.array([sweep(1150 * 2 ** (-1.7 * down) * (1 + .25 * beat), 120 + 15 * i, .42) for i in range(2)])
    hum = tone(174 * 2 ** (-1. * down)) * .10
    return (x * (.25 + .75 * beat ** 2) * .30 + hum * beat) * between(a, b, .10, .25)


def heart(at, size):
    """Two thumps. Some grit on top, so a phone can play it too."""
    def thump(s0, f, g):
        s = after(s0)
        return np.tanh(2.6 * np.sin(2 * np.pi * (f * s + 1.3 * (1 - np.exp(-s / .016))))) * np.exp(-s / .060) * smooth(s / .004) * on(s0) * g + burst(s0, 260, 800, .028, 130) * .16 * g
    return (thump(at, 62, 1.) + thump(at + .135, 54, .70)) * size


# ---------------------------------------------------------------- the crowd, the choir and the band

def crowd(level, far):
    """Thousands of mouths, all slightly different. far = 1 puts them behind a wall."""
    out, r = np.zeros((2, N)), np.random.default_rng(140)
    for k in range(12):
        f = 430 * 2 ** (k / 12 * 2.1)
        sway = 1 + .55 * np.interp(t, np.linspace(0, T, 60), r.normal(size=60))
        out[k % 2] += noise(f / 1.12, f * 1.12, 150 + k) * np.maximum(sway, .1) / (1 + k * .09)
        out[1 - k % 2] += .4 * noise(f / 1.12, f * 1.12, 170 + k) * np.maximum(sway, .1) / (1 + k * .09)
    out += np.array([noise(2200, 6500, 190 + i) for i in range(2)]) * .9
    out /= out.std()
    return (out * (1 - far) + shape(out, below(420)) * 1.7 * far) * level


def choir(freq, open_, seed, people=8):
    """People singing one note, none of them perfectly. open_ goes from oo (0) to ah (1)."""
    r, x = np.random.default_rng(seed), np.zeros((2, N))
    for k in range(people):
        sway = 1 + .007 * np.sin(2 * np.pi * (4.6 + r.random()) * t + 6.3 * r.random())
        one = saw(freq * sway * 2 ** (r.normal(0, 9) / 1200), r.random())
        x[k % 2] += one; x[1 - k % 2] += .3 * one
    oo, ah = (peak(shape(x + noise(1500, 9000, seed + 1) * .5, sum(g * band(f, w) for f, g, w in MOUTH[m]))) for m in ("oo", "ah"))
    return oo * (1 - open_) + ah * open_


def hope(a, b):
    """The chord that will not settle: D, E and A, climbing until it is cut off."""
    u = share(a, b)
    return sum(choir(NOTE[n], .5 * u, 200 + 7 * k) * g for k, (n, g) in enumerate((("A2", .30), ("D3", .30), ("A3", .28), ("E4", .26), ("A4", .14)))) * u ** 1.5 * between(a, b, .2, .01) * 1.1


def horns(at, notes, long, seed, hard=1.):
    """A marching band, all at once."""
    s, r = after(at), np.random.default_rng(seed)
    x = sum(saw(np.full(N, NOTE[n] * 2 ** (c / 1200)), r.random()) for n in notes for c in (-11, -4, 5, 12))
    x = np.tanh(3.2 * x / np.abs(x).max())
    soft, mid, open_ = (shape(x, below(f)) for f in (650, 1900, 6500))
    return (soft * .45 + mid * .55 * (.35 + .65 * np.exp(-s / .35)) + open_ * .50 * hard * np.exp(-s / .10)) * smooth(s / .012) * (1 - smooth((s - long) / .10)) * on(at)


def sing(a, b, notes, seed, gain):
    return sum(choir(NOTE[n], .95, seed + 9 * k) * gain for k, n in enumerate(notes)) * between(a, b, .03, .12)


def crash(at, long, seed):
    """Cymbals."""
    return np.array([burst(at, 3200, 13000, long, seed + i) * .30 for i in range(2)])


# ---------------------------------------------------------------- lights out

def spiked(at):
    """Leather on grass, as hard as it goes, and the rubbery note inside the ball."""
    s = after(at)
    note = np.sin(2 * np.pi * (172 * s + 3.4 * (1 - np.exp(-s / .016)))) * np.exp(-s / .11) + .5 * np.sin(2 * np.pi * 447 * s) * np.exp(-s / .05)
    return np.array([note * on(at) * .72 + burst(at, 300, 3000, .030, 230 + i) * .55 + burst(at + .01, 120, 600, .10, 236 + i) * .20 for i in range(2)])


def clunks(times):
    """Four big switches, each one a little lower."""
    out = np.zeros((2, N))
    for k, at in enumerate(times):
        s, low = after(at), 2 ** (-k * 2.2 / 12)
        x = sum(np.sin(2 * np.pi * f * low * s + f) * np.exp(-s / d) * a for f, d, a in ((196, .09, 1), (317, .07, .8), (842, .035, .6), (1510, .018, .5), (2790, .010, .4)))
        out += side((x * on(at) * .24 + burst(at, 1200, 6000, .009, 250 + k) * .34), (-.1, .45, -.6, .8)[k])
    return room(out, 1.6, .75, 255)


def dying(at, long):
    """The power goes: the last chord and the hum of the lamps sink and stop."""
    s = after(at)
    fall = 2 ** (-2.4 * np.minimum(s / long, 1) ** 1.3)
    x = sum(saw(NOTE[n] * fall, .3 * k) for k, n in enumerate(("D3", "A3", "D4", "Fs4"))) + 1.2 * np.tanh(3 * tone(120 * fall))
    return shape(x, below(1500)) * (1 - smooth(s / long)) * smooth(s / .01) * on(at) * .085


def alone(a, b):
    """One voice, still on the note the whole stadium was singing."""
    return choir(np.full(N, NOTE["D4"]), .05, 270, 3) * between(a, b, .45, .55) * .15
