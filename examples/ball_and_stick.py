"""Dark/Print molecular rendering for the paper examples. The input graph sets all bonds."""
from functools import lru_cache

import numpy as np
from PIL import Image, ImageColor, ImageDraw

AA = 2
COLORS = {"C": "#222", "H": "#aaa", "Fe": "#993311", "Rh": "#005577", "O": "#cc0000", "I": "#550055"}
RADII = {"C": .235, "H": .118, "Fe": .49, "Rh": .49, "O": .28, "I": .38}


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


def draw_molecule(points, scale, symbols, bonds, donations, metal, size, bond_opacity=1., focus=()):
    """Draw projected pixel x/y and angstrom z, with depth-sorted bonds and spheres."""
    canvas = Image.new("RGB", tuple(s * AA for s in size), "white")
    draw = ImageDraw.Draw(canvas)
    radius = [max(2, round(.85 * RADII[s] * scale)) for s in symbols]
    low, high = np.quantile(points[:, 2], [.09, .91])
    events = []
    def stroke(p, q, rp, rq, offset, width, color, arrow=False, foreground=False):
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
            events.append((p[2] + t * (q[2] - p[2]) - .01, "line", (a, b, width, color, arrow, foreground)))
        if arrow:
            base = tip - direction * min(.4 * np.linalg.norm(tip - start), 9 * AA)
            for sign in (-1, 1):
                events.append((q[2] - .005, "line", (base + sign * normal * 3 * AA, tip, width, color, True, foreground)))

    if bond_opacity:
        for i, j, order in bonds:
            offsets = {1: [0.], 2: [-.085, .085], 3: [-.105, 0., .105]}[order]
            width = 1.9 if "H" in (symbols[i], symbols[j]) else 2.4 if order == 2 else 3.5
            for offset in offsets:
                stroke(points[i], points[j], radius[i], radius[j], offset * scale, width,
                       {1: "#111", 2: "#333366", 3: "#553300"}[order], foreground=i in focus and j in focus)
        for donors, acceptor in donations:
            start = points[donors].mean(axis=0)
            r = radius[donors[0]] if len(donors) == 1 else 0
            stroke(start, points[acceptor], r, radius[acceptor], 0, 2.3, "#FF9500", True)
    for i, point in enumerate(points):
        events.append((point[2], "atom", i))
    for z, kind, data in sorted(events, key=lambda event: event[0]):
        alpha = depth_opacity(z, low, high)
        if kind == "line":
            a, b, width, color, arrow, foreground = data
            alpha = max(alpha, .73) if arrow or foreground else alpha
            draw.line([tuple(a), tuple(b)], fill=tint(color, alpha * bond_opacity), width=round(width * AA))
        else:
            i = data
            ball = sphere(symbols[i], radius[i])
            alpha = max(alpha, .94) if i == metal or i in focus else alpha
            location = tuple(np.rint(points[i, :2]).astype(int) - radius[i])
            canvas.paste(ball, location, ball.getchannel("A").point(lambda v: round(v * alpha)))
    return canvas
