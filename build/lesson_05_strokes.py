"""Packs three of AcerolaFX's hatch textures into imgs/5/hatch_strokes.png and .npz, each made to repeat.

    python build/lesson_05_strokes.py ~/AcerolaFX/Textures

The textures are Garrett Gunnell's, from https://github.com/GarrettGunnell/AcerolaFX
(MIT, see imgs/5/SOURCES.md). Red is `hatch.png`, green `hatch 3.png` and blue
`hatch 4.png`, each turned grey. `hatch 2.png` is left out, since it is already
cross-hatched and the lesson crosses its layers itself.

The textures do not repeat cleanly: tiled, their edges leave a line of breaks
across the strokes. Each is mended as in image quilting: the middle of the tile
is kept, the edges come from a copy rolled half a tile, which is whole across
the wrap, and the two meet along the cheapest cut through the gaps between
strokes that both share. That is done across x and then across y.

The .npz holds the same bytes as the .png, under the name strokes, for the NumPy cells and the Krita
plugin, which has NumPy but nothing that reads a PNG. The script prints the
direction of each texture's strokes, which the notebook's BASE holds.
"""
import sys
from pathlib import Path

import numpy as np
from PIL import Image

OUT = Path(__file__).resolve().parent.parent / "imgs" / "5"
FILES = ("hatch.png", "hatch 3.png", "hatch 4.png")
SIDE, REACH = 128, 40   # the cuts lie SIDE pixels either side of the middle, each within REACH of that line


def periodic_cut(cost):
    """The cheapest path down *cost*, (rows, cols), one column a row and at most one column of change
    from row to row, among the paths that end within a column of where they start."""
    rows, cols = cost.shape
    best, best_path = np.inf, None
    for start in range(cols):
        total = np.full(cols, np.inf)
        total[start] = cost[0, start]
        back = np.zeros((rows, cols), int)
        for r in range(1, rows):
            steps = np.vstack([np.r_[np.inf, total[:-1]], total, np.r_[total[1:], np.inf]])
            k = steps.argmin(0)
            back[r] = np.arange(cols) + k - 1
            total = steps[k, np.arange(cols)] + cost[r]
        for end in range(max(0, start - 1), min(cols, start + 2)):
            if total[end] < best:
                path = [end]
                for r in range(rows - 1, 0, -1):
                    path.append(back[r, path[-1]])
                best, best_path = total[end], path[::-1]
    return np.array(best_path)


def seamless_x(a):
    """*a*, (n, n) grey bytes, made to repeat across x: *a* itself between two cuts, the copy rolled
    half a tile outside them. Every pixel is one of *a*'s own."""
    n = a.shape[1]
    h = n // 2
    b = np.roll(a, h, axis=1)
    fa, fb = a / 255.0, b / 255.0
    cost = np.maximum(1 - fa, 1 - fb) + np.abs(fa - fb)   # cheap where both are paper and alike
    lo = periodic_cut(cost[:, h - SIDE - REACH:h - SIDE + REACH]) + h - SIDE - REACH
    hi = periodic_cut(cost[:, h + SIDE - REACH:h + SIDE + REACH]) + h + SIDE - REACH
    cols = np.arange(n)
    keep = (cols[None, :] > lo[:, None]) & (cols[None, :] <= hi[:, None])
    return np.where(keep, a, b)


def seamless(a):
    return seamless_x(seamless_x(a).T).T


def stroke_angle(a):
    """The direction of the strokes in *a*, in degrees from +x towards +y (y down), from the structure tensor."""
    gy, gx = np.gradient(a.astype(float))
    xx, xy, yy = (gx * gx).mean(), (gx * gy).mean(), (gy * gy).mean()
    across = 0.5 * np.degrees(np.arctan2(2 * xy, xx - yy))   # the direction the lightness changes fastest
    return (across + 90.0) % 180.0


def main():
    if len(sys.argv) != 2:
        sys.exit(__doc__.split("\n\n")[1])
    folder = Path(sys.argv[1]).expanduser()
    grey = [np.asarray(Image.open(folder / name).convert("L")) for name in FILES]
    made = np.dstack([seamless(g) for g in grey])
    Image.fromarray(made, "RGB").save(OUT / "hatch_strokes.png", optimize=True)
    np.savez_compressed(OUT / "hatch_strokes.npz", strokes=made)
    for name, channel in zip(FILES, np.moveaxis(made, -1, 0)):
        print(f"{name}: strokes at {stroke_angle(channel):.1f} degrees, ink {1 - channel.mean() / 255:.3f}")


if __name__ == "__main__":
    main()
