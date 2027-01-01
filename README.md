# Touchdown

A football player alone in the dark draws up one last play, throws it, and catches it themselves. A stadium stands up around them, they spike the ball, and the lights go out. It is made of about 200,000 specks of dust. A 7.6 second video that loops, with sound, in plain Python.

![A football player made of dots throws a glowing ball, jumps to catch it, and a stadium rises around them](docs/preview.gif)

**[See it on my site](https://ericsamuel.dev/touchdown)**

## Run it

You need Python 3.10 or newer and [ffmpeg](https://ffmpeg.org).

```bash
python3 -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python reel.py --draft           # half size, about a minute
python reel.py                   # full 1080x1920 video with sound, plus a cover
python reel.py --look            # just the player, from three sides
```

Everything lands in `out/`.

## How it works

- **The player** is sixteen solid parts on a skeleton, covered in points. The points sit in rings, so it looks like a laser scanner is sweeping over it. A pose only says where the bones point, and the lowest foot always stands on the grass.
- **The movement** is a list of short functions in `scene.py`, one per beat. They run in order, and each one says where the dust should go.
- **The dust** never flies at random. Every speck has a planned place in each shape: an X on the grass, a yard line, a strand of the trail behind the ball, a seat in the stadium. It chases that place like it is on a spring.
- **The ball** follows one path from hand to hand. Its spin slows down with everything else when time does.
- **The scoreboard**, the yards and the catch chance are drawn on top, and go dark with the stadium.
- **The boxes** are the real positions of 84 tracked points, with their distance from the camera. The dotted lines show where each one goes next.
- **The code on screen** is the real source with real line numbers. The function running right now is always at the top.
- **The sound** is math too. The crickets are real life. The drumline, the crowd, the choir and the brass only exist while the player imagines them.

| File | What it does |
|---|---|
| `subject.py` | The player and the ball: parts, skeleton, poses, the throw and the spike |
| `scene.py` | What happens, the camera, the scoreboard and the sound cues |
| `engine.py` | The physics |
| `draw.py` | Dust, boxes, wires, radar and the code panel |
| `sound.py`, `voices.py` | The sounds, and the ones made just for this video |
| `kit.py` | Shapes and small helpers |
| `reel.py`, `check.py` | Runs it all, writes the video and measures it |

To make it yours, change the times in `BEATS` in `scene.py`, or draw your own play in `ROUTES`.

---

Made by [Eric Samuel](https://ericsamuel.dev). If you like it, a star would make my day.

The graphics are a nod to football video games, and are not connected to any of them. The code-wired-to-the-picture look is inspired by [@terneinchernaja](https://www.instagram.com/reel/DhksokquSJ3/). All code here is original and under the MIT License.
