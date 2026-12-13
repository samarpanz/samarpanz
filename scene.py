"""The room, built from boxes, and a small numpy ray caster that draws it."""
import math

import numpy as np

W, H = 240, 268                       # scene size in "dots"
EYE = np.array([0.2, 6.0, -2.4])
TARGET = np.array([0.0, 2.6, 10.0])
FOV = math.radians(52)

_f = (TARGET - EYE) / np.linalg.norm(TARGET - EYE)
_r = np.cross([0, 1, 0], _f)
_r /= np.linalg.norm(_r)
_u = np.cross(_f, _r)
FOCAL = (H / 2) / math.tan(FOV / 2)
_ys, _xs = np.mgrid[0:H, 0:W]
RAYS = (_f * FOCAL + _r * (_xs.reshape(-1, 1) - W / 2 + .5) - _u * (_ys.reshape(-1, 1) - H / 2 + .5))
RAYS /= np.linalg.norm(RAYS, axis=1, keepdims=True)

TREE = np.array([-2.9, 0.0, 10.8])
STAR = TREE + (0, 6.45, 0)
FIREBOX = np.array([3.75, 0.9, 12.45])


def project(p):
    """World points -> screen x, y and distance from the eye."""
    d = np.atleast_2d(p) - EYE
    z = d @ _f
    return (W / 2 + FOCAL * (d @ _r) / z, H / 2 - FOCAL * (d @ _u) / z, np.linalg.norm(d, axis=1))


def box(x0, y0, z0, x1, y1, z1, color, glow=0.0):
    return (np.array([x0, y0, z0], float), np.array([x1, y1, z1], float), color, glow)


def slab(lo, hi, origin, inv):
    """Ray/box test. Returns entry and exit distance for every ray."""
    a = (lo - origin) * inv
    b = (hi - origin) * inv
    near = np.minimum(a, b).max(axis=1)
    far = np.maximum(a, b).min(axis=1)
    return near, far


def screen_rect(lo, hi):
    """Indices of the pixels a box can possibly cover."""
    corners = np.array([[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])])
    if ((corners - EYE) @ _f).min() < 0.3:
        return np.arange(W * H)
    px, py, _ = project(corners)
    x0, x1 = max(int(px.min()) - 1, 0), min(int(px.max()) + 2, W)
    y0, y1 = max(int(py.min()) - 1, 0), min(int(py.max()) + 2, H)
    if x0 >= x1 or y0 >= y1:
        return np.empty(0, int)
    return (np.arange(y0, y1)[:, None] * W + np.arange(x0, x1)).ravel()


def cast(boxes, depth, normal, color, glow):
    """Draw boxes into the buffers, keeping whatever is nearest."""
    inv = 1 / np.where(np.abs(RAYS) < 1e-9, 1e-9, RAYS)
    for lo, hi, col, em in boxes:
        i = screen_rect(lo, hi)
        if not len(i):
            continue
        near, far = slab(lo, hi, EYE, inv[i])
        hit = (near < far) & (near > 0) & (near < depth[i])
        j, t = i[hit], near[hit]
        if not len(j):
            continue
        depth[j] = t
        p = EYE + RAYS[j] * t[:, None]
        rel = (p - (lo + hi) / 2) / ((hi - lo) / 2)
        axis = np.abs(rel).argmax(axis=1)
        nm = np.zeros((len(j), 3))
        nm[np.arange(len(j)), axis] = np.sign(rel[np.arange(len(j)), axis])
        normal[j] = nm
        color[j] = col
        glow[j] = em


def light(points, normals, pos, color, power, blockers=(), reach=4.2):
    """Point light with distance falloff and hard shadows."""
    d = pos - points
    dist = np.linalg.norm(d, axis=1)
    d /= dist[:, None]
    lam = np.clip((normals * d).sum(axis=1) * 0.8 + 0.2, 0, 1)
    lit = np.ones(len(points))
    inv = 1 / np.where(np.abs(d) < 1e-9, 1e-9, d)
    start = points + normals * 0.02
    for lo, hi, _, em in blockers:
        if em or np.all((pos > lo) & (pos < hi)):
            continue
        near, far = slab(lo, hi, start, inv)
        lit[(near < far) & (far > 0) & (near < dist - 0.1)] = 0.3
    return (lam * lit * power / (1 + (dist / reach) ** 2))[:, None] * np.array(color)


def shade_noise(p):
    """A repeatable per-block brightness wobble, which gives the hand-placed look."""
    k = np.floor(p * 3.0 + 0.001)
    return 0.9 + 0.2 * np.mod(np.sin(k @ [12.9898, 78.233, 37.719]) * 43758.5453, 1)


def room():
    """Every box that never moves."""
    rng = np.random.default_rng(11)
    b = []
    # floor boards
    for i in range(22):
        x = -6.6 + i * 0.6
        z = -1.0 - rng.random() * 3
        while z < 14:
            n = 2 + rng.random() * 3
            c = np.array([.50, .29, .14]) * rng.uniform(.8, 1.15)
            b.append(box(x, -.3, z, x + .57, 0, min(z + n - .04, 14), c))
            z += n
    # walls, leaving a hole for the window
    wall, trim, wood = (.66, .55, .40), (.82, .76, .64), (.30, .17, .08)
    wx0, wx1, wy0, wy1 = -1.5, 1.7, 2.3, 6.2
    b += [box(-6.9, 0, 14, wx0, 9, 14.4, wall), box(wx1, 0, 14, 6.9, 9, 14.4, wall),
          box(wx0, 0, 14, wx1, wy0, 14.4, wall), box(wx0, wy1, 14, wx1, 9, 14.4, wall),
          box(-6.9, 0, -1, -6.5, 9, 14, wall), box(6.5, 0, -1, 6.9, 9, 14, wall)]
    for x0, y0, x1, y1 in ((wx0 - .2, wy0 - .25, wx1 + .2, wy0), (wx0 - .2, wy1, wx1 + .2, wy1 + .2),
                           (wx0 - .2, wy0, wx0, wy1), (wx1, wy0, wx1 + .2, wy1),
                           (.04, wy0, .16, wy1), (wx0, 4.2, wx1, 4.32)):
        b.append(box(x0, y0, 13.82, x1, y1, 14.05, trim))
    # curtains in deep blue
    for side in (wx0 - .85, wx1 + .15):
        for i in range(4):
            x = side + i * .18
            b.append(box(x, 1.5, 13.55 + .1 * (i % 2), x + .18, 6.6, 13.8, (.13, .22, .44)))
    b.append(box(-2.6, 6.6, 13.5, 2.8, 6.75, 13.8, wood))
    # ceiling beams
    for z in (7.5, 11.0, 13.6):
        b.append(box(-6.6, 7.55, z, 6.6, 8.0, z + .4, wood))
    # brick fireplace on the right
    for row in range(17):
        y = row * .3
        x = 2.15 + (row % 2) * .25
        while x < 5.4:
            x1 = min(x + .5, 5.4)
            mid = (x + x1) / 2
            if not (2.85 < mid < 4.7 and y < 2.0):
                c = np.array([.55, .22, .15]) * rng.uniform(.75, 1.2)
                z = 13.0 if y < 2.7 else 13.3
                b.append(box(x, y, z, x1 - .04, y + .26, 14, c))
            x = x1
    b += [box(2.8, 0, 13.7, 4.75, 2.05, 14, (.04, .02, .02)), box(1.95, 2.65, 12.6, 5.6, 2.95, 14, wood),
          box(2.2, 0, 12.2, 5.35, .16, 13.0, (.35, .32, .30))]
    for x in (3.0, 3.55, 4.1):                               # logs
        b.append(box(x, .16, 12.7, x + .42, .46, 13.5, (.22, .11, .05)))
    for x, c in ((2.3, (.70, .06, .07)), (3.5, (.10, .42, .18)), (4.75, (.70, .06, .07))):  # stockings
        b += [box(x, 1.75, 12.5, x + .36, 2.5, 12.62, c), box(x, 1.55, 12.5, x + .58, 1.8, 12.62, c),
              box(x - .04, 2.45, 12.48, x + .4, 2.65, 12.62, (.92, .90, .85))]
    for x, hgt in ((2.3, .5), (2.6, .34), (5.0, .55)):        # candles
        b += [box(x, 2.95, 13.0, x + .14, 2.95 + hgt, 13.14, (.90, .86, .74)),
              box(x + .03, 2.98 + hgt, 13.03, x + .11, 3.14 + hgt, 13.11, (1.0, .72, .25), 1.0)]
    # clock above the mantel
    b += [box(3.35, 4.0, 13.15, 4.25, 4.9, 13.3, wood), box(3.45, 4.1, 13.1, 4.15, 4.8, 13.16, trim),
          box(3.77, 4.45, 13.05, 3.83, 4.75, 13.1, (.05, .05, .05)),
          box(3.8, 4.42, 13.05, 4.02, 4.48, 13.1, (.05, .05, .05))]
    # tree: trunk, tiers of little cubes, and a star
    b += [box(-3.15, 0, 10.55, -2.65, 1.0, 11.05, wood)]
    y, s = .85, .27
    while y < 6.0:
        radius = 1.75 * (1 - (y - .85) / 5.45) * (1.0 + .18 * (((y - .85) % 1.0) < .45))
        for gx in np.arange(-2, 2, s):
            for gz in np.arange(-2, 2, s):
                r = math.hypot(gx + s / 2, gz + s / 2)
                if radius - .5 < r <= radius + .1 and rng.random() < .9:
                    c = np.array([.07, .36, .16]) * rng.uniform(.65, 1.35)
                    j = rng.uniform(-.04, .04, 3)
                    lo = TREE + (gx, y, gz) + j
                    b.append(box(*lo, *(lo + s), c))
        y += s
    b += [box(-3.0, 5.9, 10.7, -2.8, 6.3, 10.9, (.07, .36, .16))]
    gold = (1.0, .78, .22)
    b += [box(*(STAR + (-.36, -.09, -.1)), *(STAR + (.36, .09, .1)), gold),
          box(*(STAR + (-.09, -.36, -.1)), *(STAR + (.09, .36, .1)), gold),
          box(*(STAR + (-.2, -.2, -.12)), *(STAR + (.2, .2, .12)), gold)]
    # presents under the tree
    for dx, dz, w, hgt, c, ribbon in ((-1.45, -.7, .75, .65, (.80, .09, .1), (.98, .82, .3)),
                                      (.45, -1.3, .65, .5, (.16, .35, .72), (.95, .95, .95)),
                                      (-.55, -1.45, .5, .8, (.95, .9, .8), (.80, .09, .1))):
        x, z = TREE[0] + dx, TREE[2] + dz
        b += [box(x, 0, z, x + w, hgt, z + w, c),
              box(x + w * .42, 0, z - .02, x + w * .58, hgt + .03, z + w + .02, ribbon),
              box(x + w * .25, hgt, z + w * .3, x + w * .75, hgt + .16, z + w * .7, ribbon)]
    # round rug
    for gx in np.arange(-3.2, 3.2, .25):
        for gz in np.arange(-3.0, 3.0, .25):
            r = math.hypot(gx + .125, (gz + .125) * 1.1)
            if r < 3.0:
                c = [(.50, .06, .09), (.66, .60, .50), (.08, .27, .22)][int(r / .55) % 3]
                b.append(box(.9 + gx, 0, 6.4 + gz, 1.15 + gx, .05, 6.65 + gz, c))
    # side table with a gingerbread house
    start = len(b)
    b += [box(-4.6, 1.45, 5.9, -3.0, 1.62, 7.3, wood), box(-3.95, 0, 6.45, -3.65, 1.45, 6.75, wood),
          box(-4.3, 1.62, 6.3, -3.4, 2.25, 7.0, (.55, .29, .10))]
    for i in range(4):
        b.append(box(-4.4 + i * .13, 2.25 + i * .14, 6.22, -3.3 - i * .13, 2.39 + i * .14, 7.08, (.93, .93, .96)))
    b += [box(-3.95, 1.62, 6.27, -3.73, 2.0, 6.31, (.3, .1, .05)),
          box(-4.22, 1.85, 6.27, -4.04, 2.05, 6.31, (1.0, .75, .3), .9),
          box(-3.65, 1.85, 6.27, -3.47, 2.05, 6.31, (1.0, .75, .3), .9)]
    b[start:] = [(lo + (.95, 0, -1.3), hi + (.95, 0, -1.3), c, g) for lo, hi, c, g in b[start:]]
    # red reading chair
    start = len(b)
    red = (.55, .08, .10)
    b += [box(3.6, .35, 8.2, 5.7, 1.3, 10.0, red), box(3.6, 1.3, 9.5, 5.7, 3.4, 10.1, red),
          box(3.3, .35, 8.1, 3.75, 2.0, 10.0, red), box(5.55, .35, 8.1, 6.0, 2.0, 10.0, red),
          box(4.1, 1.3, 9.2, 5.1, 2.2, 9.5, (.90, .84, .70))]
    for x in (3.4, 5.7):
        b.append(box(x, 0, 8.2, x + .2, .35, 8.4, wood))
    b[start:] = [(lo + (-.2, 0, -2.0), hi + (-.2, 0, -2.0), c, g) for lo, hi, c, g in b[start:]]
    # bookshelf on the left wall
    for y in (3.0, 4.3, 5.6):
        b.append(box(-6.5, y, 8.6, -5.7, y + .12, 12.6, wood))
        z = 8.7
        while z < 12.4:
            t = rng.uniform(.16, .32)
            c = rng.choice([(.6, .1, .1), (.1, .3, .5), (.15, .4, .2), (.75, .6, .2), (.5, .3, .5)])
            b.append(box(-6.4, y + .12, z, -5.85, y + .12 + rng.uniform(.6, 1.0), z + t - .04, c))
            z += t
    # outside: snowy ground, pines and a neighbour's cottage
    snow = (.42, .50, .70)
    b.append(box(-9, 0, 17, 9, 2.7, 21, snow, .45))
    for x, hgt in ((-1.8, 2.2), (1.9, 1.7), (.9, 1.2)):
        for i in range(5):
            w = .55 * (1 - i / 5.5)
            y = 2.7 + i * hgt / 5
            b.append(box(x - w, y, 18, x + w, y + hgt / 5, 18.5, (.05, .14, .17), .5))
    b.append(box(-.9, 2.7, 19, .5, 3.5, 19.5, (.22, .12, .12), .6))
    for i in range(4):
        b.append(box(-1.05 + i * .2, 3.5 + i * .16, 18.9, .65 - i * .2, 3.66 + i * .16, 19.5, snow, .55))
    b.append(box(-.45, 2.95, 18.95, -.15, 3.25, 19.0, (1.0, .72, .28), 1.0))
    b.append(box(-12, -1, 22, 12, 12, 23, (.04, .07, .18), 1.0))     # night sky
    return b
