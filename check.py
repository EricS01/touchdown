"""Measures a finished video and says what is wrong with it.

    python check.py out/reel.mp4          pace, loop, slow stretches, sound, format
    python check.py someone-elses.mp4     the same for a reel you want to match
"""
import subprocess, sys
import cv2
import numpy as np

PACE = 22                                    # typical change per tenth of a second in the reel this style came from (its peaks: 34)


def measure(path):
    c, f = cv2.VideoCapture(path), []
    fps = c.get(cv2.CAP_PROP_FPS)
    while True:
        ok, x = c.read()
        if not ok:
            break
        f.append(cv2.resize(x, (108, 192), interpolation=cv2.INTER_AREA)[:115, :, 0].astype(float))      # the picture, not the code
    f, k = np.array(f), max(1, round(fps / 10))
    g = f[::k]
    e = np.abs(np.diff(g, axis=0)).mean((1, 2))
    step = lambda a, b: np.abs(f[a] - f[b]).mean()
    print(f"Pace: median {np.median(e):.0f}, peaks {np.percentile(e, 90):.0f}  ({'good' if np.median(e) >= PACE * .9 else f'TOO CALM, aim for {PACE}'})")
    low, runs, a = e < PACE * .35, [], None
    for i, v in enumerate(np.r_[low, False]):
        if v and a is None:
            a = i
        elif not v and a is not None:
            if i - a >= 5:
                runs.append(f"{a / 10:.1f}-{i / 10:.1f}s")
            a = None
    print("Slow stretches:", ", ".join(runs) or "none", " (the calm start and one silence before the last hit are fine)")
    end, near = step(-1, 0), max(step(-2, -1), step(0, 1))
    print(f"Loop: {'good' if end < near * 1.4 + .4 else 'VISIBLE SEAM'} (last to first {end:.1f}, neighbours up to {near:.1f})")
    m = f.mean((1, 2))
    jump = m[2:] - m[:-2] > 28
    at = (np.flatnonzero(jump & ~np.r_[False, jump[:-1]]) + 2) / fps
    crowd = max([int(((at >= s) & (at < s + 1)).sum()) for s in at], default=0)
    print(f"White flashes at: {', '.join(f'{s:.1f}s' for s in at) or 'none'}  ({'good' if crowd < 3 else 'TOO MANY in one second, which can trigger seizures'})")
    out = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "stream=codec_name,width,height,r_frame_rate,duration", "-of", "csv=p=0", path], capture_output=True, text=True).stdout.split()
    print("Format:", "; ".join(out))
    if any("aac" in o for o in out):
        log = subprocess.run(["ffmpeg", "-i", path, "-af", "ebur128=peak=true", "-f", "null", "-"], capture_output=True, text=True).stderr.split("Summary:")[-1].split()
        loud, peak = float(log[log.index("I:") + 1]), float(log[log.index("Peak:") + 1])
        print(f"Sound: {loud:.1f} LUFS, peak {peak:.1f} dBFS  ({'good' if -17 < loud < -12 and peak < -1 else 'OFF, aim for -14 and a peak under -1'})")


if __name__ == "__main__":
    measure(sys.argv[1])
