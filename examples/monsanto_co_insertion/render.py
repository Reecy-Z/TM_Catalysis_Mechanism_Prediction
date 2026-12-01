"""Animate the greedy connectivity edits for the Monsanto CO insertion example."""

import argparse
from functools import lru_cache
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from EditTMC.model.runtime.connectivity_exact_graph import binary_connectivity_equivalent

HERE = Path(__file__).resolve().parent
SIZE = (900, 480)
SCALE = 2
INK, MUTED, SOFT = "#182d38", "#516670", "#78868c"
ADDITION, REMOVAL = "#087673", "#a0522d"
XY = {
    0: (0, 0), 1: (-69, -67), 2: (-104, -3), 3: (78, -23), 4: (106, -76),
    5: (-60, 59), 6: (-98, 99), 7: (83, 56), 11: (9, 101),
}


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


def text(draw, xy, label, size, color, anchor="mm"):
    font, unicode_chemistry = typeface(size * SCALE)
    if not unicode_chemistry:
        label = label.replace("₃", "3").replace("−", "-").replace("–", "-")
    draw.text(tuple(SCALE * a for a in xy), label, fill=color, font=font, anchor=anchor)


def line(draw, a, b, color, width):
    draw.line([tuple(v * SCALE for v in p) for p in (a, b)], fill=color, width=round(width * SCALE))


def draw_graph(draw, origin, symbols, adjacency, accent=None, color=None):
    coords = {i: np.array(pos) + origin for i, pos in XY.items()}
    for i, j in zip(*np.where(np.triu(adjacency, 1))):
        if i not in coords or j not in coords:  # Display the three methyl hydrogens as CH3.
            continue
        bond = (i, j)
        p, q = coords[i], coords[j]
        direction = (q - p) / np.linalg.norm(q - p)
        start = p + direction * (23 if i == 0 else 13)
        label_pad = 1 / np.hypot(direction[0] / 28, direction[1] / 14) if j == 7 else 13
        end = q - direction * label_pad
        line(draw, start, end, color if bond == accent else SOFT, 4 if bond == accent else 2.4)
    for i, p in coords.items():
        label = "CH₃" if i == 7 else symbols[i]
        hue = {"Rh": "#005577", "I": "#635569", "O": "#ad3630"}.get(label, INK)
        text(draw, p, label, 30 if i == 0 else 25, hue)
    x, y = origin
    for side in (-1, 1):
        outer = x + side * 145
        for a, b in [((outer - 8 * side, y - 102), (outer, y - 102)),
                     ((outer, y - 102), (outer, y + 116)),
                     ((outer, y + 116), (outer - 8 * side, y + 116))]:
            line(draw, a, b, "#bbc5c8", 1.1)
    text(draw, (x + 154, y - 103), "−", 18, MUTED)


def draw_frame(symbols, initial, state, action, number, match):
    image = Image.new("RGB", tuple(s * SCALE for s in SIZE), "white")
    draw = ImageDraw.Draw(image)
    text(draw, (38, 39), "CO migratory insertion", 34, INK, "lm")
    text(draw, (38, 77), "Monsanto carbonylation", 19, MUTED, "lm")
    line(draw, (38, 103), (862, 103), "#d1dadd", 1)
    text(draw, (227, 132), "Starting connectivity", 20, INK)
    right_title = "Current connectivity" if action != "STOP" else "Greedy product  ·  Rank 1"
    text(draw, (673, 132), right_title, 20, INK)
    edit = None if action in (None, "STOP") else tuple(sorted(action["atoms"]))
    verb = action["verb"] if edit else ""
    draw_graph(draw, np.array([227, 259]), symbols, initial, edit if verb == "REMOVE" else None, REMOVAL)
    draw_graph(draw, np.array([673, 259]), symbols, state, edit if verb == "ADD" else None, ADDITION)
    line(draw, (423, 262), (472, 262), MUTED, 2)
    for dy in (-6, 6):
        line(draw, (464, 262 + dy), (472, 262), MUTED, 2)
    if action is None:
        caption = "Input   ·   Rhodium methyl dicarbonyl complex"
    elif action == "STOP":
        caption = "STOP   ·   Reference acetyl connectivity recovered" if match else "STOP   ·   Predicted connectivity"
    else:
        labels = ["CH₃" if i == 7 else symbols[i] for i in edit]
        caption = f"Edit {number}   ·   {verb.capitalize()} the {'–'.join(labels)} connection"
    text(draw, (450, 413), caption, 21, ADDITION if match or verb == "ADD" else REMOVAL if verb else INK)
    text(draw, (450, 452), "Lines show atom connectivity. Methyl hydrogens are grouped as CH₃.", 15, MUTED)
    return image.resize(SIZE, Image.Resampling.LANCZOS)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prediction", type=Path, default=HERE / "prediction.json")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    r = json.loads((HERE / "reactant_be.json").read_text())
    p = json.loads((HERE / "reference_product.json").read_text())
    pred = json.loads(args.prediction.read_text())
    symbols = r["E"]
    top = pred["candidates"][0]
    if symbols != pred["symbols"] or symbols != p["E"] or top["rank"] != 1 or top["error"]:
        raise ValueError("Expected a decoded greedy candidate for the example reactant")
    initial = graph(r)
    state = initial.copy()
    frames = [draw_frame(symbols, initial, state, None, 0, False)]
    for number, action in enumerate(top["actions"], 1):
        if action["verb"] == "STOP":
            break
        if action["kind"] != "ordinary" or action["verb"] not in ("ADD", "REMOVE"):
            raise ValueError("This example draws ordinary connectivity edits")
        i, j = action["atoms"]
        state[i, j] = state[j, i] = action["verb"] == "ADD"
        frames.append(draw_frame(symbols, initial, state, action, number, False))
    if top["actions"][-1]["verb"] != "STOP":
        raise ValueError("This example expects an explicit STOP")
    edges = np.transpose(np.nonzero(np.triu(state, 1))).tolist()
    if edges != top["edges"]:
        raise ValueError("Replayed edits differ from the saved prediction")
    match = binary_connectivity_equivalent(symbols, state, graph(p))
    frames.append(draw_frame(symbols, initial, state, "STOP", 0, match))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    frames[0].save(args.out, save_all=True, append_images=frames[1:], loop=0,
                   duration=[1400] + [1900] * (len(frames) - 2) + [2800], disposal=1)


if __name__ == "__main__":
    main()
