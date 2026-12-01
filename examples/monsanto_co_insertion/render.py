"""Animate Lewis structures, the greedy connectivity edits and the sampled acetyl geometry."""

import argparse
from functools import lru_cache
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from examples.ball_and_stick import AA, COLORS, draw_molecule

HERE = Path(__file__).resolve().parent
SIZE = (720, 576)
INK, MUTED, SOFT = "#182d38", "#516670", "#75878c"
ADD, REMOVE = "#087673", "#a0522d"
ORIGIN = np.array([345, 304])
# Schematic positions in reactant atom order. The methyl carbon stays in place.
XY = ORIGIN + np.array([
    (0, 0), (-133, -44), (-29, -107), (104, -31), (162, -48),
    (-77, 65), (-134, 113), (103, 62), (157, 66), (105, 121), (56, 92), (-7, 118),
])
METHYL_H = {8, 9, 10}


def graph(be):
    b = np.asarray(be["B"])
    a = (b != 0) | (b.T != 0)
    np.fill_diagonal(a, False)
    return a


@lru_cache
def typeface(size):
    for name in ("DejaVuSans.ttf", "LiberationSans-Regular.ttf", "Arial.ttf"):
        try:
            return ImageFont.truetype(name, size), True
        except OSError:
            continue
    return ImageFont.load_default(size=size), False


def text(draw, xy, label, size, color=INK, anchor="mm"):
    font, unicode_font = typeface(size * AA)
    if not unicode_font:
        label = label.translate(str.maketrans("₃−–≡", "3--#"))
    draw.text(tuple(AA * a for a in xy), label, fill=color, font=font, anchor=anchor)


def line(draw, a, b, color, width):
    draw.line([tuple(v * AA for v in p) for p in (a, b)], fill=color, width=round(width * AA))


def circle(draw, point, radius, fill, outline=None, width=1):
    x, y = point
    draw.ellipse(tuple(AA * a for a in (x-radius, y-radius, x+radius, y+radius)),
                 fill=fill, outline=outline, width=round(width * AA))


def lewis_stroke(draw, p, q, radii, order, donation):
    v = q - p
    v = v / np.linalg.norm(v)
    normal = np.array([-v[1], v[0]])
    a, b = p + v * radii[0], q - v * radii[1]
    offsets = {1: [0], 2: [-3, 3], 3: [-4.5, 0, 4.5]}[order]
    color = "#886024" if donation else INK
    for offset in offsets:
        line(draw, a + offset*normal, b + offset*normal, color, 2.4)
    if donation:
        for side in (-1, 1):
            line(draw, b - 10*v + side*3.8*normal, b, color, 2.4)


def lewis(draw, be):
    symbols = be["E"]
    b = np.array(be["B"])
    counted = np.array(be["electron_count_mask"], bool)
    xy = XY.copy()
    if b[3, 7]:
        xy[4] = xy[3] + (40, -60)  # Open the acyl C=O angle in the product drawing.
    for i, j in np.argwhere(np.triu(graph(be), 1)):
        if i in METHYL_H or j in METHYL_H:
            continue
        directed = not (counted[i, j] and counted[j, i])
        if directed and not b[i, j]:
            i, j = j, i
        if directed and not (b[i, j] == 2 and b[j, i] == 0):
            raise ValueError("Expected a two-electron carbonyl donation")
        pads = [29 if k == 7 else 25 if k == 0 else 14 for k in (i, j)]
        lewis_stroke(draw, xy[i], xy[j], pads, 1 if directed else int(b[i, j]), directed)

    for i, sym in enumerate(symbols):
        if i in METHYL_H:
            continue
        pos = xy[i]
        text(draw, pos, "CH₃" if i == 7 else sym, 32 if i == 0 else 26, COLORS.get(sym, INK))
        # Draw nonbonding pairs on I/O. The C-to-Rh arrow represents the donated CO pair.
        if sym in ("I", "O"):
            neighbor, = np.flatnonzero(graph(be)[i])
            away = pos - xy[neighbor]
            angle = np.arctan2(away[1], away[0])
            pairs = b[i, i] // 2
            spread = {1: [0], 2: [-.78, .78], 3: [-1.48, 0, 1.48]}[pairs]
            for offset in spread:
                normal = np.array([np.cos(angle+offset), np.sin(angle+offset)])
                tangent = np.array([-normal[1], normal[0]])
                for sign in (-1, 1):
                    circle(draw, pos + 19*normal + sign*2.5*tangent, 1.45, INK)
        # Neutral terminal CO is represented in its charge-separated triple-bond form.
        if sym in ("C", "O") and 3 in b[i]:
            partner, = np.flatnonzero(b[i] == 3)
            axis = xy[partner] - pos
            normal = np.array([axis[1], -axis[0]], dtype=float)
            normal *= (1 if normal[1] < 0 else -1) / np.linalg.norm(normal)
            text(draw, pos + 18 * normal, "−" if sym == "C" else "+", 13)

    for x, side in ((153, 1), (546, -1)):
        for a, end in [((x+8*side, 169), (x, 169)), ((x, 169), (x, 455)),
                       ((x, 455), (x+8*side, 455))]:
            line(draw, a, end, MUTED, 1.4)
    text(draw, (559, 168), "−", 23)


def connectivity(draw, symbols, state, edit=None):
    active = set(edit["atoms"]) if edit else set()
    color = ADD if edit and edit["verb"] == "ADD" else REMOVE
    for i, j in np.argwhere(np.triu(state, 1)):
        changed = active == {i, j}
        line(draw, XY[i], XY[j], color if changed else SOFT, 4 if changed else 2.5)
    for i, sym in enumerate(symbols):
        radius = 20 if sym == "Rh" else 12 if sym == "H" else 15
        circle(draw, XY[i], radius, "white", color if i in active else SOFT, 2.4 if i in active else 1.2)
        text(draw, XY[i], sym, 20 if sym == "Rh" else 14 if sym == "H" else 17,
             color if i in active else INK)


def product_view(xyz, be, angle):
    # Put the acyl group on the same side as the 2D drawing and rotate about the vertical.
    xyz = xyz - xyz[0]
    right = xyz[3] / np.linalg.norm(xyz[3])
    down = xyz[7] - xyz[3]
    down -= (right @ down) * right
    down /= np.linalg.norm(down)
    eye = np.cross(down, right)
    yaw = np.deg2rad(angle)
    tilt = np.deg2rad(33)
    side = np.cos(yaw)*right - np.sin(yaw)*eye
    front = np.sin(yaw)*right + np.cos(yaw)*eye
    view = np.column_stack([side, np.cos(tilt)*down - np.sin(tilt)*front,
                            np.sin(tilt)*down + np.cos(tilt)*front])
    points = xyz @ view
    scale = 59 * AA
    points[:, :2] = points[:, :2] * scale + np.array([346, 301]) * AA
    b = np.array(be["B"])
    count = np.array(be["electron_count_mask"], dtype=bool)
    bonds = [(i, j, int(b[i, j])) for i, j in np.argwhere(np.triu(count & (b > 0), 1))]
    donations = [([i], j) for i, j in np.argwhere(~count & (b > 0))]
    return draw_molecule(points, scale, be["E"], bonds, donations, 0, SIZE, focus=(0, 3, 4, 7))


def frame(index, title, note, image=None):
    if image is None:
        image = Image.new("RGB", tuple(v * AA for v in SIZE), "white")
    draw = ImageDraw.Draw(image)
    text(draw, (37, 31), "Monsanto carbonylation   /   CO migratory insertion", 17, MUTED, "lm")
    text(draw, (37, 77), title, 31, INK, "lm")
    text(draw, (680, 77), f"{index} / 7", 18, MUTED, "rm")
    for i in range(7):
        x = 37 + 93*i
        line(draw, (x, 116), (x+84, 116), ADD if i+1 == index else "#d7dfe1", 3)
    line(draw, (37, 497), (683, 497), "#d7dfe1", 1)
    text(draw, (360, 532), note, 17)
    return image


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prediction", type=Path, default=HERE / "prediction.json")
    parser.add_argument("--product-dir", type=Path, default=HERE)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    r = json.loads((HERE / "reactant_be.json").read_text())
    p = json.loads((args.product_dir / "assigned_product.json").read_text())
    pred = json.loads(args.prediction.read_text())
    raw = (args.product_dir / "product.xyz").read_text().splitlines()
    symbols = r["E"]
    if int(raw[0]) != len(symbols) or [v.split()[0] for v in raw[2:]] != symbols:
        raise ValueError("Product XYZ atom order differs from the input")
    xyz = np.array([[float(v) for v in line.split()[1:]] for line in raw[2:]])
    if xyz.shape != (len(symbols), 3) or not np.isfinite(xyz).all():
        raise ValueError("Invalid product coordinates")
    top = pred["candidates"][0]
    if (symbols != pred["symbols"] or symbols != p["E"] or r["atom_order"] != p["atom_order"]
            or top["rank"] != 1 or top["error"]):
        raise ValueError("Expected an assigned greedy prediction on the input atom order")

    initial = frame(1, "Reactant Lewis structure", "The methyl complex has two CO ligands. Both donate through carbon.")
    lewis(ImageDraw.Draw(initial), r)
    second = frame(2, "Reactant connectivity graph", "Each edge marks a connection. All three methyl hydrogens are explicit.")
    state = graph(r)
    connectivity(ImageDraw.Draw(second), symbols, state)
    frames = [initial, second]
    durations = [2600, 2200]
    labels = ["The methyl carbon loses its direct connection to Rh.",
              "The methyl carbon now connects to the carbonyl carbon."]
    expected = [("REMOVE", "ordinary", [0, 7]), ("ADD", "ordinary", [3, 7]), ("STOP", "global", [])]
    if [(a["verb"], a["kind"], a["atoms"]) for a in top["actions"]] != expected:
        raise ValueError("The illustrated trajectory is specific to this atom-mapped Top-1 prediction")
    for index, action in enumerate(top["actions"][:2]):
        i, j = action["atoms"]
        state[i, j] = state[j, i] = action["verb"] == "ADD"
        title = ["Remove the Rh–C connection", "Add the C–C connection"][index]
        page = frame(index + 3, title, labels[index])
        connectivity(ImageDraw.Draw(page), symbols, state, action)
        frames.append(page)
        durations.append(2200)
    if np.argwhere(np.triu(state, 1)).tolist() != top["edges"] or not np.array_equal(state, graph(p)):
        raise ValueError("Replayed edits, greedy endpoint and assigned product must agree")

    stopped = frame(5, "Final connectivity graph", "EditTMC selects STOP. This graph is the first-ranked product.")
    connectivity(ImageDraw.Draw(stopped), symbols, state)
    assigned = frame(6, "Product Lewis structure", "TMC-LewisGen assigns the acetyl C=O bond and the remaining CO donor.")
    lewis(ImageDraw.Draw(assigned), p)
    frames.extend([stopped, assigned])
    durations.extend([2100, 3000])
    for i, angle in enumerate(np.linspace(-32, -14, 22)):
        page = frame(7, "Generated product geometry", "AlphaTMC samples a 3D structure from the assigned product TMC-BE.",
                     product_view(xyz, p, angle))
        frames.append(page)
        durations.append(550 if i == 0 else 1700 if i == 21 else 90)
    frames = [f.resize(SIZE, Image.Resampling.LANCZOS) for f in frames]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    frames[0].save(args.out, save_all=True, append_images=frames[1:], loop=0,
                   duration=durations, disposal=1)


if __name__ == "__main__":
    main()
