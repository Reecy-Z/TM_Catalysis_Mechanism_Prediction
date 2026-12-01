"""Render the ferrocene AlphaTMC XYZ trajectory using the paper's ball-and-stick style."""

import argparse
from functools import lru_cache
from pathlib import Path
import json

import numpy as np
from PIL import Image, ImageColor, ImageDraw, ImageFont

SIZE = (720, 576)
AA = 2
COLORS = {"C": "#222", "H": "#aaa", "Fe": "#993311"}
RADII = {"C": .235, "H": .118, "Fe": .49}


def unit(v):
    return v / np.linalg.norm(v)


def load_frames(path, symbols):
    frames = []
    with path.open() as source:
        for count in source:
            if int(count) != len(symbols):
                raise ValueError("XYZ atom count differs from TMC-BE")
            next(source)
            frame = []
            for expected in symbols:
                symbol, *xyz = next(source).split()
                if symbol != expected or len(xyz) != 3:
                    raise ValueError("XYZ atom order differs from TMC-BE")
                frame.append([float(v) for v in xyz])
            frames.append(frame)
    coords = np.array(frames)
    if len(frames) < 2 or not np.isfinite(coords).all():
        raise ValueError("Expected at least two finite coordinate frames")
    return coords


def project(coords):
    # Use the endpoint to orient both Cp rings once. The camera and magnification
    # stay fixed during playback. The XYZ/Gaussian exports retain the model frame.
    end = coords[-1]
    c1, c2 = end[:5].mean(0), end[11:16].mean(0)
    axis = unit(c1 - c2)
    radial = end[0] - c1
    x = unit(radial - (radial @ axis) * axis)
    rotation = np.column_stack([x, np.cross(axis, x), axis])
    eye = unit(np.array([1.35, 1.75, .65]))
    right = unit(np.cross([0., 0., 1.], eye))
    view = np.column_stack([right, -np.cross(eye, right), eye])
    points = coords @ rotation @ view
    low, high = points[:, :, :2].min(axis=(0, 1)), points[:, :, :2].max(axis=(0, 1))
    scale = min((SIZE[0] - 100) / (high[0] - low[0] + .9),
                (SIZE[1] - 87) / (high[1] - low[1] + .9)) * AA
    points[:, :, :2] = (points[:, :, :2] - .5 * (high + low)) * scale
    points[:, :, :2] += np.array([SIZE[0] / 2, (SIZE[1] - 40) / 2]) * AA
    return points, scale


def depth_opacity(z, low, high):
    t = np.clip((z - low) / max(high - low, 1e-6), 0., 1.)
    return .20 + .79 * t * t * (3. - 2. * t)


def tint(color, alpha):
    return tuple(np.rint(255 + alpha * (np.array(ImageColor.getrgb(color)) - 255)).astype(int))


@lru_cache(maxsize=24)
def sphere(symbol, radius):
    y, x = np.mgrid[-radius:radius+1, -radius:radius+1] / radius
    r = np.hypot(x, y)
    g = np.clip(np.hypot(x + .36, y + .48) / 1.58, 0, 1)[..., None]
    base = np.array(ImageColor.getrgb(COLORS[symbol]))
    stops = [.41 * base + 150, base, .72 * base]
    rgb = np.where(g < .45, stops[0] + (stops[1] - stops[0]) * g / .45,
                   stops[1] + (stops[2] - stops[1]) * (g - .45) / .55)
    rgb[r > 1 - 1.2 / radius] = .72 * base
    alpha = np.clip((1 - r) * radius + .5, 0, 1) * 255
    return Image.fromarray(np.uint8(np.dstack([np.clip(rgb, 0, 255), alpha])))


def draw_frame(points, scale, symbols, bonds, pi_pairs, step, steps):
    canvas = Image.new("RGB", tuple(s * AA for s in SIZE), "white")
    draw = ImageDraw.Draw(canvas)
    radius = [max(2, round(.85 * RADII[s] * scale)) for s in symbols]
    low, high = np.quantile(points[:, 2], [.09, .91])
    events = []
    # Introduce the fixed input connectivity gradually so the initial noise is visible.
    bond_opacity = min(1., 4 * step / steps)

    def stroke(p, q, rp, rq, offset, width, color, arrow=False):
        delta = q[:2] - p[:2]
        length = np.linalg.norm(delta)
        if length < 1e-5:
            return
        direction = delta / length
        normal = np.array([-direction[1], direction[0]])
        start = p[:2] + direction * np.sqrt(max(0., rp**2 - offset**2)) + normal * offset
        tip = q[:2] - direction * np.sqrt(max(0., rq**2 - offset**2)) + normal * offset
        if (tip - start) @ direction <= 0:
            return
        mid = (start + tip) / 2
        for a, b, t in [(start, mid, .25), (mid, tip, .75)]:
            events.append((p[2] + t * (q[2] - p[2]) - .01, "line", (a, b, width, color, arrow)))
        if arrow:
            base = tip - direction * min(.4 * np.linalg.norm(tip - start), 9 * AA)
            for sign in (-1, 1):
                events.append((q[2] - .005, "line", (base + sign * normal * 3 * AA, tip, width, color, True)))

    if step:
        for i, j, order in bonds:
            offsets = [0.] if order == 1 else [-.085 * scale, .085 * scale]
            width = 1.9 if "H" in (symbols[i], symbols[j]) else 2.4 if order == 2 else 3.5
            for offset in offsets:
                stroke(points[i], points[j], radius[i], radius[j], offset, width,
                       "#111" if order == 1 else "#333366")
        fe = symbols.index("Fe")
        for i, j in pi_pairs:
            stroke((points[i] + points[j]) / 2, points[fe], 0, radius[fe], 0, 2.3, "#FF9500", True)
    for i, point in enumerate(points):
        events.append((point[2], "atom", i))
    for z, kind, data in sorted(events, key=lambda event: event[0]):
        alpha = depth_opacity(z, low, high)
        if kind == "line":
            a, b, width, color, arrow = data
            alpha = max(alpha, .73) if arrow else alpha
            draw.line([tuple(a), tuple(b)], fill=tint(color, alpha * bond_opacity), width=round(width * AA))
        else:
            i = data
            ball = sphere(symbols[i], radius[i])
            alpha = max(alpha, .94) if symbols[i] == "Fe" else alpha
            location = tuple(np.rint(points[i, :2]).astype(int) - radius[i])
            canvas.paste(ball, location, ball.getchannel("A").point(lambda v: round(v * alpha)))

    label = "Gaussian noise" if step == 0 else "Generated geometry" if step == steps else "Flow matching"
    font = ImageFont.load_default(size=18 * AA)
    y = (SIZE[1] - 35) * AA
    draw.text((30 * AA, y), label, fill="#273c49", font=font, anchor="lm")
    draw.text(((SIZE[0] - 30) * AA, y), f"Step {step} / {steps}", fill="#415763", font=font, anchor="rm")
    return canvas.resize(SIZE, Image.Resampling.LANCZOS)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--xyz", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    be = json.loads(Path(__file__).with_name("tmc_be.json").read_text())
    elements = be["E"]
    b = np.array(be["B"])
    count = np.array(be["electron_count_mask"], dtype=bool)
    bonds = [(i, j, b[i, j]) for i, j in zip(*np.where(np.triu(count & (b > 0), 1)))]
    fe = elements.index("Fe")
    pi_pairs = [(i, j) for i, j, order in bonds
                if order == 2 and all(b[k, fe] == 1 and not count[k, fe] for k in (i, j))]
    coords, scale = project(load_frames(args.xyz, elements))
    steps = len(coords) - 1
    frames = [draw_frame(p, scale, elements, bonds, pi_pairs, i, steps) for i, p in enumerate(coords)]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    frames[0].save(args.out, save_all=True, append_images=frames[1:],
                   duration=[850] + [110] * (steps - 1) + [2000], loop=0, disposal=1)


if __name__ == "__main__":
    main()
