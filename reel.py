"""Makes the video.

    python reel.py --look               the subject alone, every pose from three sides (seconds, no physics)
    python reel.py --still 0 .7 3.3     pictures at those seconds, side by side
    python reel.py --draft              half size, with sound, an overview sheet and the checks
    python reel.py                      full 1080x1920 video, upload copy and cover
    python reel.py --page               a wide clip and poster for a web page, and the README preview

Everything lands in out/. The name of the folder becomes the name of the files.
"""
import argparse, os, subprocess, time
from multiprocessing import Pool
import cv2
import numpy as np
import check, draw, engine, scene, sound
from subject import THING

HERE = os.path.dirname(os.path.abspath(__file__))
SLUG, CORES = os.path.basename(HERE), max(1, (os.cpu_count() or 2) - 1)
BT709 = ["-pix_fmt", "yuv420p", "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709", "-movflags", "+faststart"]
FFMPEG = ["ffmpeg", "-y", "-loglevel", "error"]
_job = {}


def _init(path, small, wide):
    cv2.setNumThreads(1)
    if wide:
        draw.wide()
    _job.update(sc=draw.Scene(path) if path else None, small=small)


def _frame(f):
    img = draw.frame(_job["sc"], f)
    return cv2.resize(img, (draw.W // 2, draw.H // 2), interpolation=cv2.INTER_AREA) if _job["small"] else img


def _bytes(f):
    return _frame(f).tobytes()


def _view(job):
    pose, yaw, pitch = job
    img = cv2.resize(draw.Look(pose).draw(yaw, pitch), (540, 590), interpolation=cv2.INTER_AREA)
    cv2.putText(img, f"{pose}  {yaw:+d}", (14, 28), cv2.FONT_HERSHEY_SIMPLEX, .7, (255,) * 3, 1, cv2.LINE_AA)
    return img


def video(path, out, small, wide=False, crf="15"):
    w, h = (1280, 800) if wide else (540, 960) if small else (1080, 1920)
    ff = subprocess.Popen(FFMPEG + ["-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}", "-r", str(engine.FPS), "-i", "-", "-vf", "scale=out_color_matrix=bt709:out_range=tv",
                                    "-c:v", "libx264", "-crf", crf, "-preset", "fast" if small else "slow"] + BT709 + [out], stdin=subprocess.PIPE)
    with Pool(CORES, _init, (path, small, wide)) as pool:
        for b in pool.imap(_bytes, range(engine.N), chunksize=1):
            ff.stdin.write(b)
    ff.stdin.close()
    if ff.wait():
        raise SystemExit("ffmpeg could not write the video.")


def sheet(path, cover=None):
    """Twelve moments with Instagram's own buttons shaded in, and the cover the way the profile grid crops it."""
    c, tiles = cv2.VideoCapture(path), []
    n = int(c.get(cv2.CAP_PROP_FRAME_COUNT))
    hits = [round((scene.BEATS[b] + .07) * engine.FPS) for b in scene.HITS]
    pick = hits + [f for f in np.linspace(0, n - 1, 13 - len(hits)).astype(int) if min(abs(f - h) for h in hits) > 4]
    for f in range(n):
        ok, x = c.read()
        if ok and f in pick:
            x = cv2.resize(x, (270, 480), interpolation=cv2.INTER_AREA)
            for x0, y0, x1, y1 in ((0, 0, 270, 60), (0, 384, 240, 480), (240, 250, 270, 480)):
                x[y0:y1, x0:x1] = x[y0:y1, x0:x1] * .55 + np.array([60, 60, 160]) * .45
            cv2.putText(x, f"{f / engine.FPS:.1f}s", (100, 20), cv2.FONT_HERSHEY_SIMPLEX, .5, (255,) * 3, 1, cv2.LINE_AA)
            tiles.append(x)
    if cover is not None:
        tiles.append(cv2.copyMakeBorder(cv2.resize(cover[240:1680], (270, 360), interpolation=cv2.INTER_AREA), 60, 60, 0, 0, cv2.BORDER_CONSTANT, value=(90,) * 3))
    tiles += [np.zeros((480, 270, 3), np.uint8)] * (-len(tiles) % 7)
    cv2.imwrite(path[:-4] + "-sheet.png", np.concatenate([np.concatenate(tiles[i:i + 7], 1) for i in range(0, len(tiles), 7)]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--look", action="store_true"); ap.add_argument("--still", type=float, nargs="+")
    ap.add_argument("--draft", action="store_true"); ap.add_argument("--page", action="store_true")
    a, t0 = ap.parse_args(), time.time()
    os.chdir(HERE); os.makedirs("out", exist_ok=True)
    done = lambda what: print(f"saved {what}, {time.time() - t0:.0f}s")
    if a.look:
        views = [(p, y, x) for p in THING.poses for y, x in ((0, 0), (45, 15), (90, 0))]
        with Pool(min(CORES, len(views)), _init, (None, False, False)) as pool:
            got = pool.map(_view, views, chunksize=1)
        rows = [np.concatenate(got[i:i + 3], 1) for i in range(0, len(got), 3)]
        cv2.imwrite("out/look.png", np.concatenate(rows)[..., ::-1])
        return done(f"out/look.png ({THING.n:,} specks)")
    path = engine.run()
    print(f"movement ready, {time.time() - t0:.0f}s")
    if a.still:
        with Pool(min(CORES, len(a.still)), _init, (path, len(a.still) > 2, False)) as pool:
            cv2.imwrite("out/still.png", np.concatenate(pool.map(_frame, [round(t * engine.FPS) % engine.N for t in a.still], chunksize=1), 1)[..., ::-1])
        return done("out/still.png")
    if a.page:
        os.makedirs("out/page", exist_ok=True)
        video(path, "out/page/wide.mp4", False, True, "12")
        for size, crf in (("960:600", 30), ("960:600", 33), ("800:500", 33)):              # sharp and light enough for a phone
            subprocess.run(FFMPEG + ["-i", "out/page/wide.mp4", "-an", "-vf", f"scale={size}", "-c:v", "libx264", "-crf", str(crf), "-preset", "slow"] + BT709 + ["out/page/loop.mp4"], check=True)
            if os.path.getsize("out/page/loop.mp4") < 4.5e6:
                break
        subprocess.run(FFMPEG + ["-i", "out/page/wide.mp4", "-frames:v", "1", "-q:v", "4", "out/page/poster.jpg"], check=True)
        os.makedirs("docs", exist_ok=True)
        subprocess.run(FFMPEG + ["-i", "out/page/wide.mp4", "-vf", "fps=12,scale=440:-1,split[a][b];[a]palettegen=max_colors=64[p];[b][p]paletteuse=dither=none", "docs/preview.gif"], check=True)
        os.remove("out/page/wide.mp4")
        size = lambda p: f"{p} ({os.path.getsize(p) / 1e6:.1f} MB)"
        return done(f"{size('out/page/loop.mp4')}, poster.jpg and {size('docs/preview.gif')}")
    out = "out/draft.mp4" if a.draft else f"out/{SLUG}.mp4"
    video(path, out, a.draft, crf="20" if a.draft else "15")
    sc, cover = draw.Scene(path), None
    sound.for_scene(out, sc)
    if not a.draft:
        subprocess.run(FFMPEG + ["-i", out, "-c:v", "libx264", "-crf", "19", "-preset", "medium"] + BT709 + ["-c:a", "copy", f"out/{SLUG}-instagram.mp4"], check=True)
        cover = draw.cover(sc)[..., ::-1]
        cv2.imwrite(f"out/{SLUG}-cover.png", cover)
    sheet(out, cover)
    done(f"{out} and {out[:-4]}-sheet.png")
    check.measure(out)


if __name__ == "__main__":
    main()
