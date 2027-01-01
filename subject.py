"""The thing in the video: one football player with a ball. Helmet, pads, a 1 on the chest, and a real skeleton underneath.

    python reel.py --look        shows every pose from three sides in a few seconds, before any physics

A pose says where the bones point. Arms are written as seen from the chest, legs as seen from the hips, x = the player's left.
"""
import numpy as np
from kit import F, ball, box, cells, cover, cut, disc, join, keys, ring, rod, unit

UP_ARM, LOW_ARM, THIGH, SHIN, SPINE = .265, .245, .41, .40, .40
SIZE = .31                                                          # length of the ball in the hand
HERO = 1.02                                                         # and of the ball in the air, when the camera rides along
STEP = .05                                                          # seconds between two poses of the flight


# ---------------------------------------------------------------- the parts, each built around its own joint

def egg(p, at, size):
    size = np.array(size, F)
    return (np.linalg.norm((p - np.array(at, F)) / size, axis=1) - 1) * size.min()


def helmet(p):
    m = (np.abs(p) * [1, 0, 0] + p * [0, 1, 1]).astype(F)
    shell = join(egg(p, (0, .165, -.012), (.124, .136, .156)), egg(m, (.062, .085, .030), (.056, .082, .092)), k=.03)
    shell = cut(shell, join(box(p, (0, .088, .165), (.088, .082, .125), .035), box(p, (0, .00, .165), (.070, .09, .11), .03), k=.03))       # the face opening
    shell = cut(shell, egg(p, (0, .145, .00), (.100, .115, .132)))
    shell = cut(shell, disc(m, (.125, .105, .010), .014, .03, 0, .004))                                                       # ear holes
    bars = np.minimum.reduce([np.maximum(ring(p, (0, y, z), r, .0088, 1), back - p[:, 2]) for y, z, r, back in ((.118, .062, .116, .075), (.072, .070, .116, .070), (.026, .066, .104, .060))])
    posts = np.minimum(rod(m, (.030, .120, .172), (.030, .026, .164), .0082), rod(m, (.098, .125, .120), (.090, .022, .112), .0088))
    return np.minimum(shell, np.minimum(bars, posts))


def chest(p):
    m = (np.abs(p) * [1, 0, 0] + p * [0, 1, 1]).astype(F)
    trunk = join(rod(p, (0, -.01, 0), (0, .24, .005), .112, .135), egg(m, (.070, .235, .018), (.112, .125, .118)), k=.05)
    pads = join(egg(m, (.190, .345, -.005), (.118, .074, .118)), egg(p, (0, .335, -.01), (.215, .078, .112)), k=.04)
    d = join(trunk, pads, k=.035)
    return np.minimum(cut(d, ball(p, (0, .445, .02), .070)), ring(p, (0, .395, .005), .078, .015, 1))


def hips(p):
    m = (np.abs(p) * [1, 0, 0] + p * [0, 1, 1]).astype(F)
    d = join(egg(p, (0, -.005, -.006), (.136, .092, .104)), egg(m, (.070, -.05, -.02), (.080, .085, .100)), k=.03)
    return np.minimum(d, np.maximum(egg(p, (0, .048, 0), (.140, .100, .110)), np.abs(p[:, 1] - .052) - .013))                     # belt


def upper_arm(p):
    sleeve = np.maximum(rod(p, (0, .02, 0), (0, -.15, 0), .078, .070), -.135 - p[:, 1])
    return np.minimum(join(rod(p, (0, 0, 0), (0, -UP_ARM, 0), .054, .043), ball(p, (0, -.15, .012), .050), k=.02), sleeve)


def lower_arm(p):
    band = np.maximum(rod(p, (0, -.15, 0), (0, -.24, 0), .042, .040), np.abs(p[:, 1] + .195) - .026)
    return np.minimum(join(rod(p, (0, 0, 0), (0, -LOW_ARM, 0), .043, .029), ball(p, (0, -.060, 0), .046), k=.03), band)


def hand(p):
    d = egg(p, (0, -.050, 0), (.040, .056, .019))
    for x, long in ((-.029, .060), (-.010, .072), (.010, .070), (.028, .056)):
        knee = (x * 1.25, -.095 - long * .45, .012)
        d = join(d, rod(p, (x, -.088, 0), knee, .0120, .0110), rod(p, knee, (x * 1.35, -.095 - long * .9, .036), .0110, .0090), k=.006)
    return d


def thumb(side):
    def fn(p):
        q = (p * [side, 1, 1]).astype(F)
        return np.minimum(hand(p), rod(q, (.030, -.030, .004), (.072, -.082, .030), .0135, .0100))
    return fn


def thigh(p):
    return join(rod(p, (0, 0, 0), (0, -THIGH, 0), .088, .058), egg(p, (0, -.19, .030), (.064, .125, .062)), k=.03)


def shin(p):
    pants = np.maximum(rod(p, (0, .02, 0), (0, -.13, 0), .066, .060), -.115 - p[:, 1])
    return np.minimum(join(rod(p, (0, 0, 0), (0, -SHIN, 0), .050, .034), egg(p, (0, -.15, -.022), (.046, .105, .046)), k=.03), join(pants, egg(p, (0, .004, .034), (.046, .060, .040)), k=.02))


def foot(p):
    d = join(rod(p, (0, -.018, -.045), (0, -.028, .060), .038, .037), rod(p, (0, -.028, .060), (0, -.038, .140), .038, .027), rod(p, (0, .03, -.012), (0, -.01, -.02), .040, .042), k=.02)
    d = np.maximum(d, -.056 - p[:, 1])
    for x, z in ((.020, .12), (-.020, .12), (.022, .06), (-.022, .06), (.018, -.05), (-.018, -.05)):
        d = np.minimum(d, rod(p, (x, -.05, z), (x, -.068, z), .0075, .006))
    return d


def football(p):
    """One unit long, lying along z, with the laces on top."""
    z, r = p[:, 2], np.hypot(p[:, 0], p[:, 1])
    d = (r - .292 * np.maximum(1 - (z / .5) ** 2, 1e-4) ** .80) * .72
    return np.maximum(d, np.abs(z) - .497)


PARTS = {"helmet": helmet, "chest": chest, "hips": hips, "upper_r": upper_arm, "upper_l": upper_arm, "lower_r": lower_arm, "lower_l": lower_arm, "hand_r": thumb(1), "hand_l": thumb(-1),
         "thigh_r": thigh, "thigh_l": thigh, "shin_r": shin, "shin_l": shin, "foot_r": foot, "foot_l": foot, "ball": football}
ROOM = dict(helmet=.34, chest=.48, hips=.20, upper_r=.36, upper_l=.36, lower_r=.32, lower_l=.32, hand_r=.18, hand_l=.18, thigh_r=.54, thigh_l=.54, shin_r=.48, shin_l=.48, foot_r=.22, foot_l=.22, ball=.56)
SPECKS = dict(helmet=34, chest=31, hips=7, upper_r=8, upper_l=8, lower_r=7, lower_l=7, hand_r=6, hand_l=6, thigh_r=11, thigh_l=11, shin_r=9, shin_l=9, foot_r=4, foot_l=4, ball=44)      # thousands
GAP = dict(helmet=.0100, hand_r=.0075, hand_l=.0075, ball=.0155, foot_r=.009, foot_l=.009)


def paint(name, p):
    """What is printed on a part: how bright each speck may be."""
    x, y, z = p.T
    b = np.ones(len(p))
    if name == "helmet":
        b[np.linalg.norm((p - [0, .145, 0]) / [.108, .123, .140], axis=1) < 1] = .015                # nobody is home: the inside stays black
        b[(np.abs(x) < .020) & (y > .15) & (b > .5)] = 2.4                                           # the stripe
        b[(z > .135) & (y < .135)] = 2.6                                                             # the facemask
    if name == "chest":
        one = ((np.abs(x) < .021) & (y > .085) & (y < .265)) | ((np.abs(x) < .052) & (y > .085) & (y < .111)) | ((x > -.056) & (x < 0) & (np.abs(y - .235 - .55 * (x + .02)) < .016))
        rim = ((np.abs(x) < .034) & (y > .072) & (y < .278)) | ((np.abs(x) < .065) & (y > .072) & (y < .124)) | ((x > -.070) & (x < .01) & (np.abs(y - .235 - .55 * (x + .02)) < .030))
        b = np.where((z > 0) & rim, .10, .62)
        b[(z > 0) & one] = 4.2
        b[(np.abs(y - .395) < .03) & (np.abs(x) < .1)] = 1.5
    if name.startswith("upper"):
        b[(np.abs(y + .118) < .008) | (np.abs(y + .094) < .006)] = 3.
    if name.startswith("lower"):
        b[np.abs(y + .195) < .026] = 2.2
    if name.startswith("hand"):
        b[:] = 1.5
    if name.startswith("thigh") or name == "hips":
        b = np.where(np.abs(x) > (.050 if name != "hips" else .5), 1.3, .85)
    if name.startswith("shin"):
        b[np.abs(y + .115) < .008] = 2.5
    if name == "ball":
        r = np.hypot(x, y)
        way = np.arctan2(x, y)
        b = .40 + .25 * np.random.default_rng(8).random(len(p)) ** 3
        seam = np.abs(np.mod(way + np.pi / 4, np.pi / 2) - np.pi / 4) * r < .0075
        b[seam] = .12
        b[(np.abs(np.abs(z) - .315) < .022) & (np.abs(way) < 1.45)] = 3.2                            # college stripes
        on = (y > 0) & (np.abs(z) < .135)
        b[on & (np.abs(x) < .046)] = .10
        b[on & (np.abs(x) < .010)] = 4.                                                              # the laces
        b[on & (np.abs(x) < .040) & (np.abs(np.mod(z + .135, .0386) - .0193) < .0075)] = 4.
    return b


# ---------------------------------------------------------------- the poses

def man(hips, chest, head, arm_r, arm_l, leg_r, leg_l, ball, root=(0, 0), lift=0.):
    """Angles are (turn, lean, tilt). An arm is (upper, lower, palm), a leg is (thigh, shin, toes), and the ball is (share in the right hand, share in the left, axis, spin)."""
    return dict(hips=hips, chest=chest, head=head, arm_r=arm_r, arm_l=arm_l, leg_r=leg_r, leg_l=leg_l, ball=(ball[0], ball[1], (0, 0, 0), ball[2], ball[3], SIZE), root=root, lift=lift)


POSES = {
    "alone": man((-16, 3, 0), (-16, 9, 0), (-14, 25, 0), ((-.42, -.86, .22), (.58, -.12, .80), (1, .1, .2)), ((.42, -.86, .22), (-.58, -.12, .80), (-1, .1, .2)),
                 ((-.20, -1, .10), (-.04, -1, -.10), (-.35, 0, 1)), ((.20, -1, .16), (.05, -1, -.18), (.35, 0, 1)), (.5, .5, (1, .22, .10), 62)),
    "ready": man((-12, 5, 0), (-12, 13, 0), (-4, -3, 0), ((-.48, -.80, .30), (.62, .06, .80), (1, .1, .2)), ((.48, -.80, .30), (-.62, .06, .80), (-1, .1, .2)),
                 ((-.30, -1, .28), (-.06, -1, -.28), (-.35, 0, 1)), ((.30, -1, .34), (.07, -1, -.36), (.35, 0, 1)), (.5, .5, (1, .22, .10), 62)),
    "drop": man((-34, 4, 0), (-38, 2, 3), (18, 0, 0), ((-.62, -.55, .10), (.25, .55, .80), (.8, .2, .5)), ((.55, -.60, .50), (-.70, .30, .62), (-1, .1, .2)),
                ((-.42, -.92, .06), (-.05, -.96, -.30), (-.5, 0, .9)), ((.26, -.94, .32), (-.10, -.98, -.30), (.5, 0, .9)), (.6, .4, (.8, .45, .2), 40)),
    "cocked": man((-28, -2, 0), (-44, -7, 7), (42, -5, 4), ((-.90, .16, -.30), (-.24, .95, .06), (.75, .1, .6)), ((.74, -.42, .52), (.42, -.02, .90), (-.2, -1, .2)),
                  ((-.40, -.92, .10), (-.18, -.93, -.24), (-.7, 0, .7)), ((.62, -.78, .22), (.16, -.99, -.04), (.8, 0, .6)), (1, 0, (.85, .32, .42), 30)),
    "whip": man((22, 4, 0), (34, 10, -12), (46, 2, -8), ((-.52, .62, .58), (.10, .84, .54), (.1, -.35, .9)), ((.45, -.70, -.35), (.10, -.25, .95), (-1, 0, .2)),
                ((-.34, -.92, -.24), (-.14, -.78, -.60), (.1, -.5, .85)), ((.46, -.84, .34), (.04, -1, -.10), (.4, 0, .9)), (1, 0, (.80, .30, .52), 200)),
    "leap": man((8, -6, -8), (16, -15, -13), (4, -40, -14), ((-.66, .40, .30), (-.10, .86, .50), (.3, .1, .9)), ((.16, .98, .02), (.02, .99, .14), (-.35, .25, .9)),
                ((-.24, -.62, .74), (-.04, -.84, -.55), (-.1, -.7, .7)), ((.12, -.98, -.18), (.02, -.86, -.52), (.1, -.9, .4)), (0, 1, (.78, -.52, .34), 62), (-.14, 0), .22),
    "score": man((0, -4, 0), (0, -12, 0), (0, -20, 0), ((-.50, .86, .04), (-.16, .98, .10), (.3, .1, .9)), ((.50, .86, .04), (.16, .98, .10), (-.3, .1, .9)),
                 ((-.44, -.88, .12), (-.20, -.97, -.12), (-.5, 0, .9)), ((.44, -.88, .12), (.20, -.97, -.12), (.5, 0, .9)), (0, 1, (.35, .90, .25), 62)),
    "roar": man((0, -6, 0), (0, -19, 0), (0, -33, 0), ((-.66, .74, -.06), (-.30, .94, .12), (.3, .1, .9)), ((.66, .74, -.06), (.30, .94, .12), (-.3, .1, .9)),
                ((-.46, -.86, .20), (-.20, -.96, -.20), (-.5, 0, .9)), ((.46, -.86, .20), (.20, -.96, -.20), (.5, 0, .9)), (0, 1, (.55, .80, .25), 62)),
    "wound": man((-10, -6, 0), (-22, -16, -6), (4, -8, 0), ((-.80, .30, .40), (-.50, .60, .62), (.3, -.5, .8)), ((.50, .84, -.20), (-.10, .92, -.38), (-.2, .1, .97)),
                 ((-.44, -.88, .18), (-.20, -.96, -.20), (-.5, 0, .9)), ((.46, -.86, .16), (.20, -.96, -.20), (.5, 0, .9)), (0, 1, (.2, .95, -.2), 62)),
    "slam": man((10, 16, 0), (22, 44, 0), (6, 30, 0), ((-.80, -.20, -.55), (-.60, -.60, -.30), (.3, -.5, .8)), ((.30, -.50, .82), (.08, -.92, .38), (0, -.3, -.95)),
                ((-.42, -.82, .40), (-.16, -.93, -.34), (-.5, 0, .9)), ((.42, -.80, .44), (.16, -.93, -.36), (.5, 0, .9)), (0, 1, (.3, -.85, .42), 62)),
    "wait": man((-8, 6, 0), (-8, 15, 0), (-4, 12, 0), ((-.46, -.74, .44), (.34, .02, .94), (.9, .5, 0)), ((.46, -.74, .44), (-.34, .02, .94), (-.9, .5, 0)),
                ((-.30, -1, .32), (-.06, -1, -.32), (-.35, 0, 1)), ((.30, -1, .36), (.07, -1, -.38), (.35, 0, 1)), (.5, .5, (1, .22, .10), 62)),
}


def body_turn(yaw, lean, tilt):
    y, p, r = np.radians([yaw, lean, tilt])
    Y = np.array([[np.cos(y), 0, np.sin(y)], [0, 1, 0], [-np.sin(y), 0, np.cos(y)]])
    P = np.array([[1, 0, 0], [0, np.cos(p), -np.sin(p)], [0, np.sin(p), np.cos(p)]])
    return Y @ P @ np.array([[np.cos(r), -np.sin(r), 0], [np.sin(r), np.cos(r), 0], [0, 0, 1]])


def aim(way, front):
    """A turn that points a bone (drawn hanging down) along a direction, with its front kept facing front."""
    y = -unit(np.array(way, float))
    z = np.array(front, float)
    z = unit(z - y * (z @ y))
    return np.stack([np.cross(y, z), y, z], 1)


def blend(a, b, t):
    if isinstance(a, dict):
        return {k: blend(a[k], b[k], t) for k in a}
    if isinstance(a[0] if isinstance(a, tuple) else a, tuple):
        return tuple(blend(x, y, t) for x, y in zip(a, b))
    if isinstance(a, tuple):
        return tuple(blend(x, y, t) if isinstance(x, tuple) else x * (1 - t) + y * t for x, y in zip(a, b))
    return a * (1 - t) + b * t


def skeleton(pose):
    """Every part's turn, place and size. The lowest foot always stands on the grass, unless the pose lifts it."""
    hip, trunk, out = body_turn(*pose["hips"]), body_turn(*pose["chest"]), {}
    flat = lambda R: body_turn(np.degrees(np.arctan2(R[0, 2], R[2, 2])), 0, 0)
    root = np.zeros(3)
    out["hips"] = hip, root, 1.
    waist = root + hip @ [0, .07, 0]
    out["chest"] = trunk, waist, 1.
    out["helmet"] = body_turn(*pose["head"]), waist + trunk @ [0, SPINE + .005, .004], 1.
    for s, side in ((-1, "r"), (1, "l")):
        up, low, palm = ([flat(trunk) @ v for v in pose["arm_" + side]])
        at = waist + trunk @ [s * .208, .328, 0]
        out["upper_" + side] = aim(up, trunk[:, 2]), at, 1.
        at = at + unit(up) * UP_ARM
        out["lower_" + side] = aim(low, palm), at, 1.
        at = at + unit(low) * LOW_ARM
        out["hand_" + side] = aim(unit(low) + .15 * unit(palm), palm), at, 1.
        th, sh, toe = ([flat(hip) @ v for v in pose["leg_" + side]])
        at = root + hip @ [s * .082, -.055, 0]
        out["thigh_" + side] = aim(th, flat(hip)[:, 2]), at, 1.
        at = at + unit(th) * THIGH
        out["shin_" + side] = aim(sh, flat(hip)[:, 2] + .4 * toe), at, 1.
        at = at + unit(sh) * SHIN
        z = unit(toe)
        x = unit(np.cross([0, 1, 0], z))
        out["foot_" + side] = np.stack([x, np.cross(z, x), z], 1), at, 1.
    down = min((at + R @ np.array([0, -.068, z]))[1] for R, at, _ in (out["foot_r"], out["foot_l"]) for z in (-.05, .13))
    off = np.array([pose["root"][0], pose["lift"] - down, pose["root"][1]])
    out = {k: (R, at + off, s) for k, (R, at, s) in out.items()}
    wr, wl, free, axis, spin, size = pose["ball"]
    held = lambda k: out[k][1] + out[k][0] @ [0, -.080, .012 + .29 * SIZE]
    at = wr * held("hand_r") + wl * held("hand_l") + (1 - wr - wl) * np.array(free)
    z = unit(np.array(axis, float))
    x = unit(np.cross([0, 1, 0], z)); y = np.cross(z, x); a = np.radians(spin)
    out["ball"] = np.stack([np.cos(a) * x - np.sin(a) * y, np.sin(a) * x + np.cos(a) * y, z], 1), at, size
    return out


# The flight. The places are in the video's own space; TALL and THROWN are how big the player stands while throwing and catching (see stand in scene.py).
TALL, THROWN, GRASS, WAIST = 1.10, .90, -1.0, .80                     # WAIST = the height that counts as 0, so the player sits in the middle
RIDE, AIR = 1.0, 1.90                                                 # seconds at full speed, and seconds from the hand to the other hand
OUT_OF = skeleton(POSES["whip"])["ball"][1] * TALL + [0, GRASS, 0]
INTO = skeleton(POSES["leap"])["ball"][1] * THROWN + [0, GRASS, 0]


def flight(s):
    """Where the ball is s seconds after it left the hand, which way it points, how far it has turned, and its size."""
    k = lambda *v: keys(s, *zip((0, .24, RIDE, RIDE + .42, AIR), v))
    at = [k(OUT_OF[0], -.02, .06, .16, INTO[0]), k(OUT_OF[1], .20, .30, .74, INTO[1]), k(OUT_OF[2], .35, .35, .12, INTO[2])]
    nose, side = np.radians(k(20, 15, -4, -24, -36)), np.radians(k(33, 24, 22, 23, 23.5))
    turned = .690 * s if s < RIDE else 1 - .310 * max(1 - (s - RIDE) / .9, 0) ** 2      # an even spiral that slows down with everything else
    spin = 200 + 942 * turned
    return tuple(at), (float(np.cos(nose) * np.cos(side)), float(np.sin(nose)), float(np.cos(nose) * np.sin(side))), float(spin), k(SIZE * TALL, HERO, HERO * .97, .50, SIZE * THROWN)


for i in range(round(AIR / STEP) + 1):
    (_x, _y, _z), _axis, _spin, _size = flight(i * STEP)
    POSES[f"spiral_{i:02d}"] = dict(POSES["leap"], ball=(0., 0., (_x / THROWN, (_y - GRASS) / THROWN, _z / THROWN), _axis, _spin, _size / THROWN))


# The spike: wind up, slam it into the grass, and it comes back up into both hands. Seconds are counted from the start of the wind-up.
LET_GO, FLOOR, CATCH, DONE = .27, .33, 1.02, 1.62
MOVES = [(0., "roar"), (.15, "wound"), (.30, "slam"), (.46, "slam"), (.90, "wait"), (1.10, "wait"), (DONE, "alone")]


def spike(s):
    """The whole player, s seconds into the spike."""
    i = max(k for k, (at, _) in enumerate(MOVES[:-1]) if at <= s + 1e-6)
    (a, p), (b, q) = MOVES[i:i + 2]
    u = np.clip((s - a) / (b - a), 0, 1)
    now = blend(POSES[p], POSES[q], float(u * u if q == "slam" else u * u * (3 - 2 * u)))
    if LET_GO < s < CATCH:
        gone, back = skeleton(spike(LET_GO))["ball"][1], skeleton(spike(CATCH))["ball"][1]
        spot = np.array([.20, .11, .52])
        if s < FLOOR:
            at = gone + (spot - gone) * (s - LET_GO) / (FLOOR - LET_GO)
        else:
            v = (s - FLOOR) / (CATCH - FLOOR)
            at = spot + (back - spot) * v + [0, 2.35 * v * (1 - v), 0]
        flip = np.radians(-70 - 2 * 360 * np.clip((s - FLOOR) / (CATCH - FLOOR), 0, 1) + 82.4 * np.clip((s - FLOOR) / (CATCH - FLOOR), 0, 1))      # end over end
        now["ball"] = (0., 0., tuple(at), (float(np.cos(flip)), float(np.sin(flip)), .10), 62., SIZE)
    return now


for i in range(round(DONE / STEP) + 1):
    POSES[f"spike_{i:02d}"] = spike(i * STEP)


# ---------------------------------------------------------------- putting it together

class Player:
    name, first, poses = "player", "alone", {k: v for k, v in POSES.items() if not k.startswith("sp") or k in ("spiral_12", "spike_07", "spike_13")}
    joints = ["helmet", "throat", "belt", "shoulder_r", "elbow_r", "hand_r", "shoulder_l", "elbow_l", "hand_l", "hip_r", "knee_r", "foot_r", "hip_l", "knee_l", "foot_l", "ball", "tip", "tail"]
    _on = [("helmet", (0, .165, .09)), ("chest", (0, .36, .08)), ("hips", (0, .05, .10)), ("upper_r", (0, 0, .05)), ("lower_r", (0, 0, .03)), ("hand_r", (0, -.07, 0)), ("upper_l", (0, 0, .05)), ("lower_l", (0, 0, .03)), ("hand_l", (0, -.07, 0)),
           ("thigh_r", (0, 0, .06)), ("shin_r", (0, 0, .06)), ("foot_r", (0, -.02, .08)), ("thigh_l", (0, 0, .06)), ("shin_l", (0, 0, .06)), ("foot_l", (0, -.02, .08)), ("ball", (0, 0, 0)), ("ball", (0, 0, .49)), ("ball", (0, 0, -.49))]
    groups = {"arm_r": [3, 4, 5], "arm_l": [6, 7, 8], "leg_r": [9, 10, 11], "leg_l": [12, 13, 14], "ball": [16, 15, 17]}
    bones = [(0, 1), (1, 3), (3, 4), (4, 5), (1, 6), (6, 7), (7, 8), (1, 2), (2, 9), (9, 10), (10, 11), (2, 12), (12, 13), (13, 14), (16, 17)]

    def __init__(self, seed=5):
        rng, got = np.random.default_rng(seed), []
        for k, fn in PARTS.items():
            near, cell = cells(fn, ROOM[k], 64)
            p, up, seen = cover(fn, near, cell, int(SPECKS[k] * 1500), rng, GAP.get(k, .0125))
            keep = rng.permutation(len(p))[:SPECKS[k] * 1000]
            got.append((p[keep], up[keep], np.minimum(seen[keep], 1.6) * paint(k, p[keep]).astype(F)))
        self.parts = list(PARTS)
        self._own = np.repeat(np.arange(len(got)), [len(g[0]) for g in got])
        self._p, self._up, self._seen = (np.concatenate([g[i] for g in got]).astype(F) for i in range(3))
        self.n = len(self._p)
        self._deal = rng.random(self.n)
        self.loose = self._own == self.parts.index("ball")           # the ball glows in the color of the dust
        self.team = np.where(self.loose, 0, -1)
        y = self.place("alone", "alone", 0.)[0][:, 1]
        self.order = np.clip((y + WAIST) / 1.62, 0, 1) * .75                   # who comes back first: from the grass up
        self.order[self.loose] = .55

    def place(self, a, b, t):
        """Skin points, their outward directions, how bright each may be, and the joints."""
        bones_ = skeleton(blend(POSES[a], POSES[b], t))
        p, up = np.zeros_like(self._p), np.zeros_like(self._up)
        for i, k in enumerate(self.parts):
            R, at, size = bones_[k]
            on = self._own == i
            p[on], up[on] = (self._p[on] * size) @ R.T.astype(F) + at.astype(F), self._up[on] @ R.T.astype(F)
            if k == "ball":                                          # a small ball needs fewer specks, or it turns into a lamp
                up[on] *= (self._deal[on] < np.clip((size / HERO) ** 2 * 1.9, .17, 1))[:, None]
        j = np.array([bones_[k][1] + bones_[k][0] @ (np.array(q) * bones_[k][2]) for k, q in self._on], F)
        p[:, 1] -= WAIST; j[:, 1] -= WAIST
        return p, up, self._seen, j


THING = Player()
