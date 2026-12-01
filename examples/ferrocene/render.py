"""Render the ferrocene AlphaTMC XYZ trajectory using the paper's ball-and-stick style."""

import argparse
from pathlib import Path
import json

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from examples.ball_and_stick import AA, draw_molecule

SIZE = (720, 576)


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


def draw_frame(points, scale, symbols, bonds, pi_pairs, step, steps):
    fe = symbols.index("Fe")
    donations = [([i, j], fe) for i, j in pi_pairs]
    canvas = draw_molecule(points, scale, symbols, bonds, donations, fe, SIZE, min(1., 4 * step / steps))
    draw = ImageDraw.Draw(canvas)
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
