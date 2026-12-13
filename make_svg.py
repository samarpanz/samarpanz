"""Write cozy_christmas.svg: the whole loop as an animated SVG for a GitHub README.

    python make_svg.py

The frames are stored inside the SVG as JPEGs and switched with CSS.
"""
import base64
import io

from PIL import Image

import main

FPS, WIDTH, HEIGHT = 6, 480, 536


def build(path="cozy_christmas.svg"):
    room = main.Room()
    total = int(main.LOOP * FPS)
    css = (f".f{{visibility:hidden;animation:show {main.LOOP}s step-end infinite}}"
           f"@keyframes show{{0%{{visibility:visible}}{100 / total:.4f}%,100%{{visibility:hidden}}}}")
    frames = []
    for i in range(total):
        im = main.render(room, i / FPS).resize((WIDTH, HEIGHT), Image.LANCZOS)
        buf = io.BytesIO()
        im.save(buf, "JPEG", quality=62, optimize=True)
        data = base64.b64encode(buf.getvalue()).decode()
        frames.append(f'<image class="f" style="animation-delay:{i / FPS:.3f}s" width="{WIDTH}" '
                      f'height="{HEIGHT}" href="data:image/jpeg;base64,{data}"/>')
    with open(path, "w", encoding="utf-8") as f:
        f.write(f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {WIDTH} {HEIGHT}" '
                f'width="{WIDTH}" height="{HEIGHT}"><style>{css}</style>' + "".join(frames) + "</svg>")


if __name__ == "__main__":
    build()
