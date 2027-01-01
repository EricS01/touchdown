"""The sound, made from math alone. Nothing here is a recording. Which sound plays when is decided in scene.py.

    python sound.py out/draft.mp4 [storm, song or steel]      puts new sound on a finished video in seconds (reel.py already does this by itself)

It wraps around the end of the video, so it loops as cleanly as the picture does.
"""
import os, subprocess, sys, tempfile, wave
import numpy as np
import scene
from engine import BEATS as B, FPS, NJ, T, TRACKED

SR = 48000
N = round(T * SR)
t = np.arange(N) / SR
HZ = np.fft.rfftfreq(N, 1 / SR)
smooth = lambda x: np.clip(x, 0, 1) ** 2 * (3 - 2 * np.clip(x, 0, 1))
since = lambda at: (t - at + T / 2) % T - T / 2                  # seconds from a moment, around the loop


def noise(lo, hi, seed):
    """Hiss between two pitches, with no start or end."""
    r = np.random.default_rng(seed)
    edge = np.exp(-np.maximum(np.log2(np.maximum(lo / np.maximum(HZ, 1), HZ / hi)), 0) ** 2 * 6)
    x = np.fft.irfft(edge * (r.normal(size=len(HZ)) + 1j * r.normal(size=len(HZ))) / np.sqrt(np.maximum(HZ, 20)), N)
    return x / x.std()


def sweep(center, seed, width=.7):
    """Hiss whose pitch follows a curve."""
    mids = 90 * 2 ** np.arange(0, 7, .7)
    return sum(noise(f / 1.25, f * 1.25, seed + i) * np.exp(-.5 * (np.log2(f / center) / width) ** 2) for i, f in enumerate(mids))


def between(a, b, rise, fall):
    return smooth((t - a) / rise) * (1 - smooth((t - b + fall) / fall))


def tone(freq):
    return np.sin(2 * np.pi * np.cumsum(freq) / SR)


def boom(at, low, fall, ring, dirt=2.4):
    """A hit you feel: a low note that starts high and drops fast."""
    d = since(at)
    s = np.maximum(d, 0)
    return np.tanh(dirt * np.sin(2 * np.pi * (low * s + fall * .045 * (1 - np.exp(-s / .045))))) * np.exp(-s / ring) * (d >= 0)


def burst(at, lo, hi, ring, seed):
    d = since(at)
    return noise(lo, hi, seed) * np.exp(-np.maximum(d, 0) / ring) * (d >= 0)


def suck(at, long, lo, hi, seed, gain):
    """Air rushing in, getting louder and higher until it stops dead."""
    u = np.clip((t - at + long) / long, 0, 1) * (t < at)
    return np.array([sweep(lo * (hi / lo) ** u, seed + 9 * i) for i in range(2)]) * u ** 3 * gain


def thud(at, low, fall, ring, gain):
    """A short, soft landing."""
    return boom(at, low, fall, ring) * gain


def drop(out, at, x, pan, gain):
    """Adds one short sound at a moment. pan runs from -1 (left) to 1 (right)."""
    i, pan = (round(at * SR) + np.arange(len(x))) % N, float(np.clip(pan, -1, 1))
    out[0, i] += x * gain * np.sqrt((1 - pan) / 2)
    out[1, i] += x * gain * np.sqrt((1 + pan) / 2)


def click(at):
    """A dry click with a short slip before it: a snap, a latch, a switch."""
    body = sum(a * np.sin(2 * np.pi * f * np.maximum(since(at), 0)) * np.exp(-np.maximum(since(at), 0) / r) for f, a, r in ((1450, .8, .010), (2300, .6, .007), (780, .5, .014))) * (since(at) >= 0)
    slip = noise(2500, 9000, 3) * between(at - .055, at, .03, .01) * .10
    return np.array([slip + body * 1.1 + burst(at, 1500, 9000, .008, 5 + i) * .55 for i in range(2)])


def hit(at, size, seed):
    """Glass, metal and a floor-shaking low end, all at once."""
    out = np.array([boom(at, 38, 170, .34 * size) * .62 + burst(at, 700, 9000, .05 * size, seed + i) * .34 + burst(at, 150, 2500, .24 * size, seed + 10 + i) * .20
                    + burst(at + .02, 2500, 12000, .32 * size, seed + 20 + i) * .07 for i in range(2)])
    s = np.maximum(since(at), 0)
    metal = sum(np.sin(2 * np.pi * f * s + f) * np.exp(-s / r) for f, r in ((311, .30), (497, .24), (853, .16), (1371, .10), (2210, .06))) * (since(at) >= 0)
    return (out + metal * .055 * size) * size


def flight(a, b):
    """What the pieces sound like while they fly: wide, restless air that keeps turning."""
    on = between(a, b, .2, .25)
    speed = 380 * 2 ** (1.1 * np.sin(2 * np.pi * t * 1.6) + .7 * np.sin(2 * np.pi * t * 2.9 + 1)) * (1 + 1.2 * smooth((t - a) / (b - a)))
    turn = .5 + .45 * np.sin(2 * np.pi * t * 1.6)
    x = sweep(speed, 40) * on * .085
    low = (tone(np.full(N, 47.)) + .6 * tone(np.full(N, 70.6))) * on * .10 * (1 + .5 * np.sign(np.sin(2 * np.pi * 15 * t)))
    return np.array([x * np.sqrt(1 - turn) * 1.4 + low, x * np.sqrt(turn) * 1.4 + low])


def rise(a, b, f0, f1, gain):
    """A tone that climbs until something happens."""
    u = np.clip((t - a) / (b - a), 0, 1)
    x = np.tanh(2 * (tone(f0 * (f1 / f0) ** u) + .5 * tone(f0 * 1.007 * (f1 / f0) ** u)))
    return x * u ** 2 * (t < b) * (t > a) * gain * (.6 + .4 * np.sign(np.sin(2 * np.pi * np.cumsum(8 + 30 * u) / SR)))


def pan(x, side):
    """Puts a sound to the left (-1) or right (1)."""
    x = np.broadcast_to(x, (2, N))
    return np.array([x[0] * np.sqrt((1 - side) / 2), x[1] * np.sqrt((1 + side) / 2)]) * 1.4


def pull(a, b):
    """Something heavy drags everything in: a note that sinks and tightens, throbbing faster as it goes."""
    u = np.clip((t - a) / (b - a), 0, 1)
    low = np.tanh(3 * tone(150 * (42 / 150) ** u)) + .5 * tone(300 * (84 / 300) ** u)
    return low * between(a, b, .12, .02) * (.35 + .65 * u) * .24 * (.65 + .35 * np.sin(2 * np.pi * np.cumsum(6 + 20 * u) / SR))


def shimmer(a, b):
    """Glassy tones that hang in the air and close in on one note."""
    u = np.clip((t - a) / (b - a), 0, 1)
    on = between(a, b, .05, .02) * (.45 + .55 * u ** 2)
    return np.array([sum(tone(1320 * (r + (1 - r) * u ** 2)) * g for r, g in tones) for tones in (((.75, .5), (1.26, .35), (1.5, .2)), ((.8, .5), (1.19, .35), (1.6, .2)))]) * on * .07


def roar(a, b, fade=.10):
    """The beam: a wall of sound with a torn edge that keeps coming, then is gone."""
    u = np.clip((t - a) / (b - a), 0, 1)
    on = between(a, b, .015, fade) * (1 - .35 * u)
    low = np.tanh(5 * (tone(58 - 16 * u) + .7 * tone(87.5 - 24 * u) + .4 * np.sin(2 * np.pi * 31 * t)))
    buzz = np.sign(tone(116 - 32 * u)) * (.6 + .4 * np.sign(np.sin(2 * np.pi * 26 * t)))          # 26 rings a second go past
    return np.array([low * .30 + buzz * .10 + sweep(2600 * (.25 ** u), 400 + 20 * i, 1.0) * .20 for i in range(2)]) * on


def ticks(calls, x, marks):
    """One tick for every box that locks on, placed left or right where the box is."""
    out, r = np.zeros((2, N)), np.random.default_rng(7)
    s = np.arange(int(.05 * SR)) / SR
    for f, now in enumerate(calls):
        for who, _, age in now:
            if age == 0:
                hz = 1500 * 2 ** (who / TRACKED * 1.8)
                blip = np.sign(np.sin(2 * np.pi * hz * s)) * np.exp(-s / .006) * .5 + np.sin(2 * np.pi * hz * 1.5 * s) * np.exp(-s / .012)
                quiet = .5 if marks[f][0] else 1
                drop(out, (f + r.random()) / FPS, blip, float(np.clip(x[f, who] / 540 - 1, -.9, .9)), .055 * quiet)
    return out


def regroup(a, home):
    """Everything comes back: air rushing in, one soft click per joint, then it locks."""
    out = suck(home - .06, min(.8, home - a), 160, 3400, 60, .15)
    s = np.arange(int(.09 * SR)) / SR
    for k in range(NJ):
        at = a + .30 + .40 * k / max(NJ - 1, 1)
        drop(out, at, np.sin(2 * np.pi * 420 * 2 ** (k * 20 / NJ / 12) * s) * np.exp(-s / .018) * np.minimum(1, s * 2000), (-1) ** k * .5, .13)
    return out + boom(home - .05, 52, 90, .10, 1.6) * .34


def build(calls, x, marks):
    import sound
    hum = (tone(np.full(N, round(55 * T) / T)) + .5 * tone(np.full(N, round(110.3 * T) / T))) * .035
    out = ticks(calls, x, marks) + hum + sum(np.broadcast_to(layer, (2, N)) for layer in scene.sound(sound))
    if scene.SILENCE:
        for pair in [scene.SILENCE] if isinstance(scene.SILENCE[0], str) else scene.SILENCE:      # one pair of beats, or a list of them
            a, b = (B[k] for k in pair)
            out = out * np.where((t >= a) & (t < b), np.exp(-np.maximum(t - a, 0) / .010), 1.)
    out = np.tanh(out * 1.25)
    return out / np.abs(out).max() * .59


def add(video, calls, x, marks):
    y = (build(calls, x, marks).T * 32767).astype("<i2")
    with tempfile.TemporaryDirectory() as d:
        wav, done = os.path.join(d, "a.wav"), os.path.join(d, "v.mp4")
        with wave.open(wav, "wb") as f:
            f.setnchannels(2); f.setsampwidth(2); f.setframerate(SR); f.writeframes(y.tobytes())
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", video, "-i", wav, "-map", "0:v", "-map", "1:a", "-c:v", "copy", "-c:a", "aac", "-b:a", "256k", "-shortest", "-movflags", "+faststart", done], check=True)
        os.replace(done, video)


def for_scene(video, sc):
    """Reads which boxes lock, and where, from the same scene that draws the picture."""
    import draw
    x = np.array([draw.project(sc.C[f * 4].astype(np.float32), draw.camera(f / FPS))[0] for f in range(round(T * FPS))])
    add(video, sc.script.calls, x, sc.marks)


if __name__ == "__main__":
    import draw, engine
    scene.VOICE = sys.argv[2] if len(sys.argv) > 2 else scene.VOICE
    for_scene(sys.argv[1], draw.Scene(engine.run()))
