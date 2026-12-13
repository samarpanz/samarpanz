"""Cozy Christmas, rendered in pure Python.

    python main.py                 render cozy_christmas.mp4
    python main.py --still 16      save the frame at 16 seconds as still.png
    python main.py --gif           also write preview.gif
"""
import argparse
import math
import subprocess

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

import scene
import timing
from scene import H, TREE, W, box, cast, light, project

FPS, LOOP, CELL = 30, timing.LOOP, 3
OUT_W, OUT_H = W * CELL, H * CELL
N_BULBS = 90
T_FIRST, T_STAR, T_OFF = timing.T0, timing.T0 + 16 * timing.BEAT, 24.6


def smooth(a, b, x):
    """0 before a, 1 after b, eased in between."""
    x = np.clip((x - a) / (b - a), 0, 1)
    return x * x * (3 - 2 * x)


def story(t):
    """What is happening in the room at time t."""
    night = 1 - smooth(27.6, 29.4, t)
    fire = smooth(T_STAR + .2, T_STAR + 1.2, t) * (1 - smooth(25.0, 28.6, t))
    fire *= 1 + .5 * math.exp(-max(t - T_STAR - 1.0, 0) / .8)
    warm = smooth(T_STAR, T_STAR + 1.6, t) * (1 - smooth(25.4, 29.0, t))
    star = smooth(T_STAR, T_STAR + .2, t) * night
    stage = ("snow falling" if t < T_FIRST else "the spark" if t < T_STAR else
             "the fire roars" if t < T_STAR + 3 else "the train runs" if t < T_OFF else "goodnight")
    return dict(t=t, fire=float(fire), warm=float(warm), star=float(star), night=float(night), stage=stage)


def spiral(k):
    """Position k (0..1) along the string of lights, bottom to top."""
    k = np.asarray(k, float)
    y = 1.15 + 4.6 * k
    r = 1.85 * (1 - (y - .85) / 5.45) + .12
    a = k * 6.5 * 2 * math.pi
    return TREE + np.stack([r * np.sin(a), y, -r * np.cos(a)], axis=-1)


def levels(t):
    """Brightness of every bulb: off until the spark passes, then a gentle twinkle."""
    i = np.arange(N_BULBS)
    on_at = T_FIRST + (T_STAR - T_FIRST) * i / N_BULBS
    off_at = T_OFF + 4.0 * (1 - i / N_BULBS)
    on = smooth(0, .08, t - on_at) * (1 - smooth(0, .3, t - off_at))
    flash = 1 + 1.2 * np.exp(-np.maximum(t - on_at, 0) / .25)
    twinkle = .8 + .2 * np.sin(t * (2 + np.mod(i * .618, 1) * 3) + i)
    beat = np.searchsorted(timing.BEATS, t, "right") - 1
    if beat >= 0 and t > T_STAR:                       # each beat of the rhythm winks a quarter of them
        twinkle = twinkle + np.where(i % 4 == beat % 4, .7, 0) * math.exp(-(t - timing.BEATS[beat]) / .2)
    return on * flash * twinkle


class Room:
    """Ray-casts the still room once, then relights it for every frame."""

    def __init__(self):
        boxes = scene.room()
        n = W * H
        self.depth, self.normal = np.full(n, 1e9), np.zeros((n, 3))
        self.color, self.glow = np.zeros((n, 3)), np.zeros(n)
        cast(boxes, self.depth, self.normal, self.color, self.glow)
        p = scene.EYE + scene.RAYS * self.depth[:, None]
        self.color *= np.where(self.glow[:, None] > 0, 1, scene.shade_noise(p - self.normal * .01)[:, None])
        inside = p[:, 2] < 14.5
        self.lamps = {}
        for name, pos, col, power, reach in (
                ("fire", (3.75, 1.4, 11.2), (1.0, .52, .20), 1.5, 3.8),
                ("warm", (.8, 6.9, 2.5), (1.0, .84, .62), 1.35, 9.0),
                ("tree", (-1.8, 3.6, 7.6), (.80, .90, .55), 1.0, 4.0),
                ("moon", (.2, 5.2, 13.2), (.30, .42, .80), .55, 4.2)):
            lm = light(p, self.normal, np.array(pos), col, power, boxes, reach)
            self.lamps[name] = lm * inside[:, None]
        self.sky = (self.depth > 0) & (p[:, 2] > 21.5)
        self.glass = p[:, 2] > 14.5
        self.stars = np.random.default_rng(3).choice(np.flatnonzero(self.sky), 40)
        self.star_px = (self.color == np.array((1.0, .78, .22))).all(axis=1)

    def base(self, s):
        """The still room, lit for this moment."""
        flicker = 1 + .08 * math.sin(s["t"] * 13) + .05 * math.sin(s["t"] * 23 + 1)
        lit = self.lamps["moon"] + .045 + .10 * s["warm"]
        lit = lit + self.lamps["fire"] * s["fire"] * flicker
        lit = lit + self.lamps["warm"] * s["warm"]
        lit = lit + self.lamps["tree"] * levels(s["t"]).clip(0, 1).mean()
        img = self.color * lit
        em = self.glow > 0
        img[em] = self.color[em] * self.glow[em, None]
        img[self.star_px] = self.color[self.star_px] * (.12 + 1.15 * s["star"])
        img[self.stars] += .5
        return img


def dog(t):
    """A golden puppy asleep on the rug. Its back rises and its tail thumps now and then."""
    breath = .08 * (1 + math.sin(2 * math.pi * t * 10 / LOOP))
    wag = math.sin(t * 9) * max(math.sin(2 * math.pi * t * 4 / LOOP), 0) ** 4
    gold, pale, dark, nose = (.90, .58, .20), (1.0, .86, .58), (.42, .20, .07), (.05, .03, .03)
    b = [box(.15, .05, -.05, 1.85, .80 + breath, 1.05, gold),                   # body
         box(.35, .75 + breath, .1, 1.65, 1.02 + breath, .9, gold),
         box(1.25, .05, -.2, 1.95, .62 + breath, 1.15, gold),                   # haunch
         box(-.75, .12, -.55, .25, 1.05, .45, gold),                            # head
         box(-.55, .12, -1.0, .05, .52, -.5, pale),                             # muzzle
         box(-.37, .36, -1.06, -.13, .54, -.98, nose),
         box(-.62, .70, -.58, -.38, .76, -.54, nose),                           # closed eyes
         box(-.12, .70, -.58, .12, .76, -.54, nose),
         box(-.98, .28, -.4, -.72, 1.08, .15, dark),                            # ears
         box(.22, .28, -.4, .48, 1.08, .15, dark),
         box(-.9, .05, -.9, -.55, .28, -.3, pale),                              # paws
         box(.1, .05, -.9, .45, .28, -.2, pale)]
    for i in range(4):
        x, dz = 1.85 + i * .2, wag * .14 * i
        b.append(box(x, .08 + i * .03, .2 - i * .2 + dz, x + .26, .34, .55 - i * .2 + dz, gold if i < 3 else pale))
    offset = np.array((.45, 0, 6.2))
    return [(lo + offset, hi + offset, c, g) for lo, hi, c, g in b]


def train(t):
    """A toy train circling the tree."""
    run = max(min(t, 26.5) - T_STAR - 1, 0)
    out = []
    for car, colour in enumerate(((.75, .08, .08), (.12, .35, .72), (.10, .52, .24), (.90, .66, .12))):
        a = run * 1.2 - car * .34 - .3
        c = TREE + (2.25 * math.sin(a), 0, -2.25 * math.cos(a))
        out.append(box(*(c + (-.27, .14, -.2)), *(c + (.27, .5, .2)), colour))
        out.append(box(*(c + (-.16, .5, -.14)), *(c + (.05, .76 if car == 0 else .6, .14)), colour))
        for dx in (-.2, .12):
            out.append(box(*(c + (dx, 0, -.22)), *(c + (dx + .12, .14, .22)), (.06, .06, .06)))
    return out


def movers(room, img, depth, s):
    """Draw the dog and the train in front of the still room."""
    n = W * H
    d, nm, col, glow = depth.copy(), np.zeros((n, 3)), np.zeros((n, 3)), np.zeros(n)
    cast(dog(s["t"]) + train(s["t"]), d, nm, col, glow)
    i = np.flatnonzero(d < depth)
    p = scene.EYE + scene.RAYS[i] * d[i, None]
    lit = .06 + light(p, nm[i], np.array((0.0, 5.0, 12.0)), (.3, .4, .8), .5)
    lit += light(p, nm[i], np.array((3.75, 1.3, 11.9)), (1.0, .55, .2), 1.4 * s["fire"])
    lit += light(p, nm[i], np.array((.8, 6.9, 2.5)), (1.0, .84, .62), 1.35 * s["warm"], reach=9.0)
    img[i] = col[i] * lit * scene.shade_noise(p * 1.3)[:, None]
    depth[i] = d[i]


def splat(img, depth, points, colors, halo=.3, core=1.0):
    """Small glowing lights: a bright dot with a soft cross, hidden behind nearer things."""
    px, py, dist = project(points)
    colors = np.broadcast_to(colors, (len(px), 3))
    for dx, dy, k in ((0, 0, core), (1, 0, halo), (-1, 0, halo), (0, 1, halo), (0, -1, halo)):
        x, y = np.round(px).astype(int) + dx, np.round(py).astype(int) + dy
        ok = (x >= 0) & (x < W) & (y >= 0) & (y < H)
        j = y[ok] * W + x[ok]
        seen = dist[ok] < depth[j] + .25
        np.add.at(img, j[seen], colors[ok][seen] * k)


def fairy_lights(room, img, depth, s):
    """The bulbs and the baubles on the tree."""
    hues = np.array([(1.0, .18, .15), (1.0, .72, .2), (.25, .65, 1.0), (.95, .95, .85)])
    bulbs = spiral(np.arange(N_BULBS) / N_BULBS)
    lv = levels(s["t"])
    cols = hues[np.arange(N_BULBS) % 4]
    splat(img, depth, bulbs, cols * (lv[:, None] + .06), halo=.6, core=1.25)
    baubles = spiral((np.arange(24) + .5) / 24 * .93) + (0, -.28, -.06)
    splat(img, depth, baubles, hues[(np.arange(24) + 1) % 4] * (.15 + .55 * s["warm"]), halo=.7)


def flames(room, img, depth, s):
    """Fire: hundreds of rising embers, yellow at the base and red at the tips."""
    t, power = s["t"], s["fire"]
    if power < .02:
        return
    rng = np.random.default_rng(8)
    n = 520
    x, phase, speed = rng.normal(0, .36, n).clip(-.8, .8), rng.random(n), rng.integers(30, 75, n)
    age = np.mod(phase + t * speed / LOOP, 1)
    y = .4 + age * (1.45 * power) * (1 - np.abs(x) * .7)
    x = x * (1 - age * .55) + .07 * np.sin(t * 7 + phase * 30) * age
    pts = np.stack([scene.FIREBOX[0] + x, y, np.full(n, 12.7) + rng.random(n) * .5], axis=1)
    cols = np.stack([1 - .25 * age, np.clip(.85 - age, .08, 1), np.clip(.35 - age, 0, 1)], axis=1)
    splat(img, depth, pts, cols * (.55 * min(power, 1.2)), halo=.6)


def snow(room, img, depth, s):
    """Flakes drifting past the window. Periodic, so the loop has no jump."""
    rng = np.random.default_rng(17)
    n = 700
    base = rng.random((n, 3)) * (13, 9, 6.5) + (-6.5, 0, 14.6)
    turns, phase = rng.integers(3, 7, n), rng.random(n) * 6.283
    p = base.copy()
    p[:, 1] = np.mod(base[:, 1] - turns * s["t"] / LOOP * 9, 9)
    p[:, 0] += .25 * np.sin(2 * math.pi * 5 * s["t"] / LOOP + phase)
    px, py, dist = project(p)
    x, y = px.astype(int), py.astype(int)
    ok = (x >= 0) & (x < W) & (y >= 0) & (y < H)
    j = y[ok] * W + x[ok]
    j = j[room.glass[j] & (dist[ok] < depth[j])]
    img[j] = img[j] * .2 + np.array((.78, .84, .95)) * .8
    return len(j)


def spark(room, img, depth, s):
    """The little light that flies in, winds up the tree and lights the star."""
    t = s["t"]

    def at(u):
        if u < T_FIRST:                                   # fly in from the window
            k = smooth(.5, T_FIRST, u)
            a, b = np.array((1.4, 5.8, 13.4)), spiral(0)
            return a + (b - a) * k + (0, math.sin(k * math.pi) * 1.2, -math.sin(k * math.pi) * 2)
        k = min((u - T_FIRST) / (T_STAR - T_FIRST), 1)
        return spiral(k) + (scene.STAR - spiral(1)) * smooth(.94, 1, k)

    if not .5 < t < T_STAR + .5:
        return
    fade = 1 - smooth(T_STAR, T_STAR + .5, t)
    tail = np.array([at(t - i * .012) for i in range(40)])
    ghost = np.full(W * H, 1e9)                           # the spark is never hidden
    splat(img, ghost, tail, np.array((1.0, .7, .25)) * (np.linspace(.8, 0, 40)[:, None] * fade), halo=.2)
    px, py, _ = project(at(t))
    cx, cy = int(px[0]), int(py[0])
    for r in range(-6, 7):
        v = fade * math.exp(-abs(r) / 2.2) * (1.1 + .2 * math.sin(t * 40))
        for x, y in ((cx + r, cy), (cx, cy + r)):
            if 0 <= x < W and 0 <= y < H:
                img[y * W + x] += v


def dots(img):
    """Turn every scene pixel into one round dot, then add a soft glow."""
    small = img.reshape(H, W, 3)
    small = small / (1 + .25 * small) * 1.18
    rgb = (np.clip(small, 0, 1) ** .92 * 255).astype(np.uint8)
    big = rgb.repeat(CELL, 0).repeat(CELL, 1).astype(np.float32)
    mask = np.array([[.72, .96, .72], [.96, 1.12, .96], [.72, .96, .72]], np.float32)
    big *= np.tile(mask, (H, W))[..., None]
    bright = Image.fromarray(np.clip(rgb.astype(int) - 150, 0, 255).astype(np.uint8))
    bloom = bright.filter(ImageFilter.GaussianBlur(3)).resize((W * CELL, H * CELL), Image.BILINEAR)
    return Image.fromarray(np.clip(big + np.asarray(bloom) * 1.3, 0, 255).astype(np.uint8))


# ---------------------------------------------------------------- output

def font(size):
    for name in ("DejaVuSansMono.ttf", "consola.ttf", "Menlo.ttc", "cour.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            pass
    return ImageFont.load_default(size)


BIG = font(17)


def render(room, t):
    """One finished frame."""
    s = story(t)
    img, depth = room.base(s), room.depth.copy()
    flakes = snow(room, img, depth, s)
    flames(room, img, depth, s)
    movers(room, img, depth, s)
    fairy_lights(room, img, depth, s)
    spark(room, img, depth, s)
    canvas = Image.new("RGB", (OUT_W, OUT_H))
    canvas.paste(dots(img * (.3 + .7 * max(s["night"], 0))), (0, 0))
    d = ImageDraw.Draw(canvas)
    on = int((levels(t) > .1).sum())
    text = f"bulbs {on}/{N_BULBS} · fire {s['fire']:.1f} · snow {flakes}"
    d.text((15, 13), text, font=BIG, fill="#000000")
    d.text((14, 12), text, font=BIG, fill="#f0d9a8")
    return canvas


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--still", type=float, help="render a single frame at this time")
    ap.add_argument("--gif", action="store_true", help="also write preview.gif")
    ap.add_argument("-o", "--out", default="cozy_christmas.mp4")
    args = ap.parse_args()
    room = Room()
    if args.still is not None:
        render(room, args.still).save("still.png")
        return
    import imageio_ffmpeg
    ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
    enc = subprocess.Popen(
        [ffmpeg, "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
         "-s", f"{OUT_W}x{OUT_H}", "-r", str(FPS), "-i", "-", "-an",
         "-c:v", "libx264", "-preset", "medium", "-crf", "23", "-pix_fmt", "yuv420p",
         "-movflags", "+faststart", args.out],
        stdin=subprocess.PIPE)
    total = int(FPS * LOOP)
    for i in range(total):
        enc.stdin.write(render(room, i / FPS).tobytes())
        if i % FPS == 0:
            print(f"\rrendering {i}/{total}", end="", flush=True)
    enc.stdin.close()
    if enc.wait():
        raise SystemExit("ffmpeg failed")
    print(f"\rwrote {args.out}          ")
    if args.gif:
        subprocess.run([ffmpeg, "-y", "-loglevel", "error", "-i", args.out, "-vf",
                        "fps=8,scale=360:-1:flags=lanczos,split[a][b];[a]palettegen=max_colors=128[p];"
                        "[b][p]paletteuse=dither=bayer", "preview.gif"], check=True)


if __name__ == "__main__":
    main()
