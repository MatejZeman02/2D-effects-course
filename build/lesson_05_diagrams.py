"""Draws the lesson 5 diagrams into imgs/5 of the lecture folder, and the test photo.

chelsea.png is scikit-image's cat photo (CC0) enlarged twice with Lanczos.
The arithmetic is the notebook's own: the colour conversions, blur, xdog and
toon, hatch and halftone come from the NumPy cells of lesson_05_notebook.py, so a
picture shows what the cells compute. The flow is a kernel in the lesson, so the
structure tensor and the kernels Across and FDoG have their own NumPy copies here.
"""
import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, Ellipse, FancyArrowPatch, FancyBboxPatch, Rectangle
from PIL import Image

HERE = Path(__file__).resolve().parent
OUT = HERE.parent / "imgs" / "5"
sys.path.insert(0, str(HERE))
import lesson_05_notebook as nb  # noqa: E402

ORANGE = "#F58518"
BLUE = "#4C78A8"
GREY = "#6B6B6B"

space = {"np": np, "__file__": str(OUT / "effect.py")}   # beside imgs/5, so STROKES loads as in Krita
for source in (nb.CONSTANTS_NP, nb.HELPERS_NP, nb.STYLES_NP):
    exec(source, space)
srgb_to_linear, linear_to_srgb, lightness = space["srgb_to_linear"], space["linear_to_srgb"], space["lightness"]
xdog, toon, blur, hatch = space["xdog"], space["toon"], space["blur"], space["hatch"]
layer_ink, pixel_grid, ink_of, coverage_of = space["layer_ink"], space["pixel_grid"], space["ink"], space["coverage_of"]
DEFAULT = (nb.SIGMA, nb.P, nb.EPSILON, nb.PHI)


def make_photo():
    """chelsea.png: scikit-image's cat, 451 x 300, enlarged to the lesson's canvas."""
    import skimage.data
    small = Image.fromarray(skimage.data.chelsea())
    small.resize((nb.WIDTH, nb.HEIGHT), Image.LANCZOS).save(OUT / "chelsea.png", optimize=True)


def load(name):
    """A picture of imgs/5 as (h, w, 4) floats from 0 to 1, as Sara's import reads it."""
    rgb = np.asarray(Image.open(OUT / name).convert("RGB"), np.float32) / 255
    return np.dstack([rgb, np.ones(rgb.shape[:2], np.float32)])


def save(fig, name):
    fig.savefig(OUT / name, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def bare(ax):
    ax.set_xticks([])
    ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)


def plain(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)


def dog_profile():
    """Two Gaussians, their difference, and what the difference makes of a step."""
    x = np.linspace(-8, 8, 801)
    s, k = 1.5, nb.K
    g1 = np.exp(-x ** 2 / (2 * s ** 2)) / (s * np.sqrt(2 * np.pi))
    g2 = np.exp(-x ** 2 / (2 * (k * s) ** 2)) / (k * s * np.sqrt(2 * np.pi))
    fig, axes = plt.subplots(1, 2, figsize=(12, 3.8), gridspec_kw={"wspace": 0.25})
    ax = axes[0]
    ax.plot(x, g1, color=BLUE, lw=2, label="$G_\\sigma$")
    ax.plot(x, g2, color=GREY, lw=2, label="$G_{k\\sigma}$")
    ax.plot(x, g1 - g2, color=ORANGE, lw=2.6, label="$G_\\sigma - G_{k\\sigma}$")
    ax.axhline(0, color="#bbbbbb", lw=1, zorder=0)
    ax.set_title("jádro: rozdíl dvou Gaussů", fontsize=12)
    ax.legend(frameon=False, fontsize=11)
    plain(ax)
    ax = axes[1]
    step = np.where(x < 0, 0.2, 0.8)
    # a blurred step is the step times the Gaussian's integral, so D is a difference of two erfs
    from math import erf
    cdf = np.vectorize(lambda t: 0.5 * (1 + erf(t / np.sqrt(2))))
    dog = 0.6 * (cdf(x / s) - cdf(x / (k * s)))
    ax.plot(x, step, color=GREY, lw=2, label="světlost $L$ (hrana)")
    ax.plot(x, 0.5 + 4 * dog, color=ORANGE, lw=2.6, label="$0.5 + 4D$")
    ax.axhline(0.5, color="#bbbbbb", lw=1, zorder=0)
    ax.set_title("odezva na hranu", fontsize=12)
    ax.legend(frameon=False, fontsize=11, loc="upper left")
    ax.set_xlabel("pozice (pixely)", fontsize=11)
    plain(ax)
    save(fig, "dog_profile.png")


def dog_spectrum():
    """A schematic spectrum drawn as an equaliser's bars, what each blur keeps of every bar,
    and what their difference keeps, a band in the middle."""
    rng = np.random.default_rng(3)
    bars = 40
    f = (np.arange(bars) + 0.5) / bars                     # frequency from 0 to 1, no units on purpose
    spectrum = (0.12 + 0.88 / (1 + 5 * f)) * rng.uniform(0.72, 1.12, bars)
    wide, narrow = 0.26, 0.26 / nb.K                       # the wider blur is the narrower low pass
    h1 = np.exp(-f ** 2 / (2 * wide ** 2))
    h2 = np.exp(-f ** 2 / (2 * narrow ** 2))
    fine = np.linspace(0, 1, 400)
    panels = [(spectrum * h1, BLUE, "rozmazání $G_\\sigma$ nechá", [(np.exp(-fine ** 2 / (2 * wide ** 2)), BLUE)]),
              (spectrum * h2, GREY, "rozmazání $G_{k\\sigma}$ nechá", [(np.exp(-fine ** 2 / (2 * narrow ** 2)), GREY)]),
              (spectrum * (h1 - h2), ORANGE, "rozdíl nechá jen pásmo",
               [(np.exp(-fine ** 2 / (2 * wide ** 2)) - np.exp(-fine ** 2 / (2 * narrow ** 2)), ORANGE)])]
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 3.9), sharey=True, gridspec_kw={"wspace": 0.32})
    width = 0.72 / bars
    for ax, (kept, colour, title, curves) in zip(axes, panels):
        ax.bar(f, spectrum, width=width, color="#e4e4e4", lw=0)
        ax.bar(f, kept, width=width, color=colour, lw=0)
        for curve, c in curves:
            ax.plot(fine, curve * 1.08, color=c, lw=1.6, ls="--")
        ax.set_title(title, fontsize=12)
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1.15)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_xlabel("frekvence  →", fontsize=11)
        plain(ax)
    axes[0].set_ylabel("amplituda", fontsize=11)
    axes[0].text(0.5, 0.86, "dolní propust", color=BLUE, fontsize=10)
    axes[1].text(0.3, 0.62, "dolní propust,\nužší", color=GREY, fontsize=10)
    axes[2].text(0.01, 1.08, "velké tvary:\nnechají je obě,\nodečtou se", fontsize=9, color="#999999", va="top")
    axes[2].text(0.44, 0.42, "pásmová propust", color=ORANGE, fontsize=10)
    axes[2].text(0.99, 0.5, "šum:\nutlumí ho obě", fontsize=9, color="#999999", ha="right", va="bottom")
    for left, right, mark in [(axes[0], axes[1], "−"), (axes[1], axes[2], "=")]:
        a, b = left.get_position(), right.get_position()
        fig.text((a.x1 + b.x0) / 2, (a.y0 + a.y1) / 2, mark, fontsize=26, ha="center", va="center")
    save(fig, "dog_spectrum.png")


def dog_photo_spectrum(L):
    """The DoG on the photo by the convolution theorem of lesson 4, and the photo's mean
    amplitude by frequency before and after the two blurs and their difference."""
    h, w = L.shape
    n = min(h, w)
    L = L[(h - n) // 2:(h + n) // 2, (w - n) // 2:(w + n) // 2]      # square, so the spectrum is round
    f = np.fft.fftfreq(n)
    radius = np.sqrt(f[None, :] ** 2 + f[:, None] ** 2)
    s, k = nb.SIGMA, nb.K
    H1 = np.exp(-2 * np.pi ** 2 * s ** 2 * radius ** 2)
    H2 = np.exp(-2 * np.pi ** 2 * (k * s) ** 2 * radius ** 2)
    H = H1 - H2
    F = np.fft.fft2(L)
    D = np.fft.ifft2(F * H).real
    kernel = np.fft.fftshift(np.fft.ifft2(H).real)[n // 2 - 12:n // 2 + 13, n // 2 - 12:n // 2 + 13]
    peak = np.sqrt(np.log(k ** 2) / (2 * np.pi ** 2 * s ** 2 * (k ** 2 - 1)))

    def stretch(S):
        m = np.log1p(np.abs(np.fft.fftshift(S)))
        lo, hi = np.percentile(m, [1, 99.9])
        return np.clip((m - lo) / (hi - lo), 0, 1)

    fig = plt.figure(figsize=(15.5, 7.4))
    grid = fig.add_gridspec(2, 4, width_ratios=[1, 1, 1, 1.55], hspace=0.16, wspace=0.34)
    ax = [[fig.add_subplot(grid[r, c]) for c in range(3)] for r in range(2)]
    ext = (-0.5, 0.5, 0.5, -0.5)
    grey = {"cmap": "gray", "vmin": 0, "vmax": 1}
    ax[0][0].imshow(L, **grey)
    m = np.abs(kernel).max() * 0.4
    ax[0][1].imshow(kernel, cmap="RdBu_r", vmin=-m, vmax=m, interpolation="nearest")
    ax[0][2].imshow(np.clip(0.5 + 10 * D, 0, 1), **grey)
    ax[1][0].imshow(stretch(F), extent=ext, **grey)
    ax[1][1].imshow(np.fft.fftshift(H) / H.max(), extent=ext, **grey)
    ax[1][1].add_patch(Circle((0, 0), peak, fill=False, ec=ORANGE, lw=1.4, ls="--"))
    ax[1][2].imshow(stretch(F * H), extent=ext, **grey)
    titles = [["světlost $L$", "jádro DoG (zvětšené)", "$D$, ukázané jako $0.5 + 10D$"],
              ["spektrum $F$", "spektrum jádra $H_\\sigma - H_{k\\sigma}$", "$F \\cdot (H_\\sigma - H_{k\\sigma})$"]]
    for r in range(2):
        for c in range(3):
            bare(ax[r][c])
            ax[r][c].set_title(titles[r][c], fontsize=12)
    for r, sign in enumerate(["∗", "×"]):
        boxes = [a.get_position() for a in ax[r]]
        y = (boxes[0].y0 + boxes[0].y1) / 2
        for left, right, mark in [(boxes[0], boxes[1], sign), (boxes[1], boxes[2], "=")]:
            fig.text((left.x1 + right.x0) / 2, y, mark, fontsize=26, ha="center", va="center")
        fig.text(boxes[0].x0 - 0.012, y, ["konvoluce", "násobení"][r], rotation=90, fontsize=12,
                 ha="right", va="center")

    # The mean amplitude in rings of equal frequency, the photo's spectrum as one curve.
    bins = np.linspace(0, 0.5, 101)
    which = np.digitize(radius, bins)
    mid = (bins[1:] + bins[:-1]) / 2

    def ring_mean(a):
        return np.array([a[which == i].mean() for i in range(1, len(bins))])

    amp = np.abs(F)
    curves = [(amp, "#222222", "fotka $|F|$", 2),
              (amp * H1, BLUE, "$|F| \\cdot H_\\sigma$", 2),
              (amp * H2, GREY, "$|F| \\cdot H_{k\\sigma}$", 2),
              (amp * H, ORANGE, "$|F| \\cdot (H_\\sigma - H_{k\\sigma})$", 2.6)]
    side = fig.add_subplot(grid[:, 3])
    for a, colour, label, lw in curves:
        side.plot(mid, ring_mean(a), color=colour, lw=lw, label=label)
    band = ring_mean(amp * H)
    kept = mid[band >= band.max() / 2]           # where at least half of the strongest ring stays
    side.axvspan(kept.min(), kept.max(), color=ORANGE, alpha=0.12, lw=0)
    side.text(kept.max() + 0.01, band.max() * 4, f"zůstane pásmo\nperiod asi {1 / kept.max():.0f}\naž {1 / kept.min():.0f} pixelů",
              fontsize=10, color=GREY, va="bottom")
    side.set_yscale("log")
    side.set_xlim(0, 0.5)
    side.set_ylim(band.max() / 300, ring_mean(amp)[0] * 1.5)
    side.set_xlabel("frekvence (periody na pixel)", fontsize=11)
    side.set_ylabel("průměrná amplituda", fontsize=11)
    side.set_title("spektrum fotky podle frekvence", fontsize=12)
    side.legend(frameon=False, fontsize=10, loc="upper right")
    plain(side)
    save(fig, "dog_photo_spectrum.png")


def xdog_curve():
    """The soft threshold T(S) for a few phi, with epsilon marked."""
    s = np.linspace(0, 1, 600)
    eps = nb.EPSILON
    fig, ax = plt.subplots(figsize=(8, 4))
    for phi, colour in ((2, "#9ecae1"), (10, BLUE), (50, ORANGE), (500, "black")):
        t = np.where(s >= eps, 1.0, 1 + np.tanh(phi * (s - eps)))
        ax.plot(s, t, lw=2.2, color=colour, label=f"$\\varphi = {phi}$")
    ax.axvline(eps, color="#bbbbbb", lw=1, ls="--")
    ax.text(eps + 0.01, 0.05, "$\\varepsilon$", fontsize=13, color=GREY)
    ax.set_xlabel("$S$", fontsize=12)
    ax.set_ylabel("$T(S)$: 0 tuš, 1 papír", fontsize=11)
    ax.legend(frameon=False, fontsize=10, loc="lower right")
    plain(ax)
    save(fig, "xdog_curve.png")


def xdog_params(L):
    """Six settings of the line art on the cat, the first the lesson's defaults."""
    settings = [DEFAULT, (1.5, 20, 0.6, 10), (2.0, 20, 0.5, 10),
                (1.5, 20, 0.5, 100), (1.5, 60, 0.3, 10), (1.0, 0, 0.55, 10)]
    fig, axes = plt.subplots(2, 3, figsize=(13.5, 6.4), gridspec_kw={"wspace": 0.03, "hspace": 0.14})
    for ax, (s, p, eps, phi) in zip(axes.ravel(), settings):
        ax.imshow(np.clip(xdog(L, s, p, eps, phi), 0, 1), cmap="gray", vmin=0, vmax=1)
        ax.set_title(f"σ {s:g}, p {p:g}, ε {eps:g}, φ {phi:g}", fontsize=11)
        bare(ax)
    axes[0, 0].set_title(axes[0, 0].get_title() + " (výchozí)", fontsize=11, color=ORANGE)
    save(fig, "xdog_params.png")


def posterised(img, levels):
    return toon(img, np.ones(img.shape[:2]), levels)


def toon_steps(img, L):
    crop = (slice(80, 520), slice(150, 810))
    ink = xdog(L, *DEFAULT)
    panels = [(img[..., :3], "fotka"), (posterised(img, nb.LEVELS), f"posterizace, {nb.LEVELS} úrovní"),
              (np.dstack([ink] * 3), "čáry XDoG"), (toon(img, ink, nb.LEVELS), "toon: obojí")]
    fig, axes = plt.subplots(1, 4, figsize=(15, 2.9), gridspec_kw={"wspace": 0.04})
    for ax, (picture, title) in zip(axes, panels):
        ax.imshow(np.clip(picture[crop], 0, 1))
        ax.set_title(title, fontsize=12)
        bare(ax)
    save(fig, "toon_steps.png")


def kuwahara_numpy(img, r):
    """The notebook's check cell, as a function."""
    lin = srgb_to_linear(img[..., :3])
    lum = lightness(img)                     # OKLab L, the lightness the notebook's quadrant reads
    h, w = lum.shape
    P = np.pad(lin, ((r, r), (r, r), (0, 0)), mode="edge")
    Q = np.pad(lum, r, mode="edge")
    best, best_var = np.zeros_like(lin), np.full((h, w), np.inf)
    for sx, sy in ((-1, -1), (1, -1), (-1, 1), (1, 1)):
        total, s1, s2 = np.zeros_like(lin), np.zeros((h, w)), np.zeros((h, w))
        for dy in range(r + 1):
            for dx in range(r + 1):
                y, x = r + sy * dy, r + sx * dx
                total += P[y:y + h, x:x + w]
                s1 += Q[y:y + h, x:x + w]
                s2 += Q[y:y + h, x:x + w] ** 2
        n = (r + 1) ** 2
        var = s2 / n - (s1 / n) ** 2
        calmer = var < best_var
        best[calmer], best_var[calmer] = total[calmer] / n, var[calmer]
    return linear_to_srgb(best)


def kuwahara(img):
    """The four squares on a diagonal edge, the calmest one marked, and the filter on a crop of the photo."""
    n = 11
    y, x = np.mgrid[0:n, 0:n]
    edge = np.where(x + 0.6 * y > 8.5, 0.85, 0.25) + np.random.default_rng(5).normal(0, 0.04, (n, n))
    cy, cx, r = 5, 5, 3
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.4), gridspec_kw={"width_ratios": [1, 1.4, 1.4], "wspace": 0.06})
    ax = axes[0]
    ax.imshow(np.clip(edge, 0, 1), cmap="gray", vmin=0, vmax=1)
    variances = {}
    for sx, sy in ((-1, -1), (1, -1), (-1, 1), (1, 1)):
        xs = sorted((cx, cx + sx * r))
        ys = sorted((cy, cy + sy * r))
        block = edge[ys[0]:ys[1] + 1, xs[0]:xs[1] + 1]
        variances[(sx, sy)] = (block.var(), xs, ys)
    calmest = min(variances, key=lambda q: variances[q][0])
    for q, (var, xs, ys) in variances.items():
        chosen = q == calmest
        ax.add_patch(Rectangle((xs[0] - 0.5, ys[0] - 0.5), r + 1, r + 1, fill=False,
                               ec=ORANGE if chosen else BLUE, lw=3.2 if chosen else 1.4,
                               ls="-" if chosen else "--"))
    ax.add_patch(Rectangle((cx - 0.5, cy - 0.5), 1, 1, fc="none", ec="red", lw=2))
    ax.set_title("čtyři čtverce, nejklidnější oranžově", fontsize=11)
    bare(ax)
    crop = (slice(150, 330), slice(330, 600))
    piece = img[crop[0].start - 8:crop[0].stop + 8, crop[1].start - 8:crop[1].stop + 8]
    out = kuwahara_numpy(piece, nb.RADIUS)[8:-8, 8:-8]
    axes[1].imshow(img[crop][..., :3])
    axes[1].set_title("fotka", fontsize=12)
    axes[2].imshow(np.clip(out, 0, 1))
    axes[2].set_title(f"Kuwahara, poloměr {nb.RADIUS}", fontsize=12)
    for ax in axes[1:]:
        bare(ax)
    save(fig, "kuwahara.png")


AXES = np.array([[np.cos(k * np.pi / 4), np.sin(k * np.pi / 4)] for k in range(8)])   # the sectors' axes, as AXIS in the kernels
NORMALS = np.stack([-AXES[:, 1], AXES[:, 0]], axis=1)


def sector_weights(v):
    """The eight sectors' weights at the points v, (..., 2) in the unit disc, as the kernels' loop gives
    them: the parabola of each sector squared, shared out among the eight and fading to the rim, (8, ...)."""
    along, across = v @ AXES.T, v @ NORMALS.T
    w = np.maximum(along + nb.ZETA - nb.ETA * across ** 2, 0) ** 2
    w = w / np.maximum(w.sum(axis=-1, keepdims=True), 1e-12) * np.exp(-(v ** 2).sum(axis=-1, keepdims=True))
    return np.moveaxis(w, -1, 0)


def flow_of(L):
    """The layer Flow as its kernel writes it: the tangent, (h, w, 2), and how clear it is, (h, w)."""
    gx, gy = sobel(L)
    jxx, jyy, jxy = (blur(a[..., None], nb.FLOW_SIGMA)[..., 0] for a in (gx * gx, gy * gy, gx * gy))
    angle = 0.5 * np.arctan2(2 * jxy, jxx - jyy)
    clear = np.hypot(jxx - jyy, 2 * jxy) / np.maximum(jxx + jyy, 1e-9)
    return np.dstack([-np.sin(angle), np.cos(angle)]), clear


def flow_point(t, q):
    """The value of the layer t at the pixel the point q = (x, y) lies in, the nearest edge pixel past the canvas.

    q may hold many points, (..., 2), and the answer has their shape with t's last axis."""
    h, w = t.shape[:2]
    return t[np.clip(np.floor(q[..., 1]).astype(int), 0, h - 1), np.clip(np.floor(q[..., 0]).astype(int), 0, w - 1)]


def across(L, t, sigma=nb.SIGMA, k=nb.K):
    """The kernel Across: both blurs of the lightness along the line across the flow, (h, w, 2)."""
    h, w = L.shape
    n = np.stack([-t[..., 1], t[..., 0]], axis=-1)
    wide = k * sigma
    r1, r2 = int(np.ceil(3 * sigma)), int(np.ceil(3 * wide))
    centre = np.stack(np.mgrid[0:h, 0:w][::-1], axis=-1) + 0.5     # (x, y) of every pixel's centre
    total, weight = np.zeros((h, w, 2)), np.zeros(2)
    for i in range(-r2, r2 + 1):
        g = np.exp(-i * i / (2 * np.array([sigma, wide]) ** 2))
        if abs(i) > r1:
            g[0] = 0.0
        total += g * flow_point(L[..., None], centre + i * n)
        weight += g
    return total / weight


def flow_steps(t, start, steps):
    """The points the kernel FDoG steps through from the pixel centre start, steps each way along the flow."""
    ways = []
    for way in (1.0, -1.0):
        q = np.asarray(start, float)
        before = flow_point(t, q) * way
        points = []
        for _ in range(steps):
            step = flow_point(t, q).copy()
            turned = (step * before).sum(-1) < 0          # t and -t lie along the same edge
            step[turned] *= -1
            q = q + step
            before = step
            points.append(q)
        ways.append(points)
    return ways


def flow_dog(L, t, reach=nb.REACH, p=nb.P, eps=nb.EPSILON, phi=nb.PHI):
    """The kernels Across and FDoG: the blurs across the flow, averaged along it, then XDoG's soft threshold."""
    h, w = L.shape
    g = across(L, t)
    total, weight = g.copy(), 1.0
    steps = int(np.ceil(2 * reach))
    centre = np.stack(np.mgrid[0:h, 0:w][::-1], axis=-1) + 0.5
    for points in flow_steps(t, centre, steps):
        for i, q in enumerate(points, 1):
            a = np.exp(-i * i / (2 * reach * reach + 0.0001))
            total += a * flow_point(g, q)
            weight += a
    g = total / weight
    s = (1 + p) * g[..., 0] - p * g[..., 1]
    return np.where(s < eps, 1 + np.tanh(phi * (s - eps)), 1.0)


def sectors_kuwahara(img, r, q=nb.SHARPNESS, flow=None, stretch=nb.STRETCH):
    """The kernel Generalized, or with flow the kernel Anisotropic and its solved to_disc, in NumPy."""
    lin = srgb_to_linear(img[..., :3])
    lum = lightness(img)
    h, w = lum.shape
    reach = r if flow is None else int(np.ceil(r * (1 + stretch)))
    P = np.pad(lin, ((reach, reach), (reach, reach), (0, 0)), mode="edge")
    Q = np.pad(lum, reach, mode="edge")
    m, s1, s2, total = np.zeros((8, h, w, 3)), np.zeros((8, h, w)), np.zeros((8, h, w)), np.zeros((8, h, w))
    if flow is not None:
        t, clear = flow
        n = np.dstack([-t[..., 1], t[..., 0]])
        a, b = r * (1 + stretch * clear), r / (1 + stretch * clear)
    for dy in range(-reach, reach + 1):
        for dx in range(-reach, reach + 1):
            if flow is None:
                v = np.array([dx, dy]) / r
                if v @ v > 1:
                    continue
                wk = sector_weights(v)[:, None, None]
            else:
                v = np.dstack([(dx * t[..., 0] + dy * t[..., 1]) / a, (dx * n[..., 0] + dy * n[..., 1]) / b])
                inside = (v ** 2).sum(axis=-1) <= 1
                if not inside.any():
                    continue
                wk = sector_weights(v) * inside
            c = P[reach + dy:reach + dy + h, reach + dx:reach + dx + w]
            l = Q[reach + dy:reach + dy + h, reach + dx:reach + dx + w]
            m += wk[..., None] * c
            s1 += wk * l
            s2 += wk * l * l
            total += wk * np.ones((h, w))
    mean = s1 / total
    say = 1 / (1 + (nb.HARDNESS * np.maximum(s2 / total - mean ** 2, 0)) ** (q / 2))
    out = (say[..., None] * m / total[..., None]).sum(axis=0) / say.sum(axis=0)[..., None]
    return linear_to_srgb(out)


def kuwahara_sectors():
    """The four squares of the classic filter, one soft sector's weight, and all eight sectors in their disc."""
    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.9), gridspec_kw={"wspace": 0.1})
    ax = axes[0]
    r = 4
    for sx, sy, colour in ((-1, -1, BLUE), (1, -1, ORANGE), (-1, 1, GREY), (1, 1, "#54A24B")):
        x0, y0 = min(0, sx * r), min(0, sy * r)
        ax.add_patch(Rectangle((x0 - 0.5, y0 - 0.5), r + 1, r + 1, fc=colour, ec=colour, alpha=0.28, lw=2))
    for i in range(-r, r + 1):
        for j in range(-r, r + 1):
            ax.add_patch(Rectangle((i - 0.5, j - 0.5), 1, 1, fill=False, ec="#BBBBBB", lw=0.5))
    ax.add_patch(Rectangle((-0.5, -0.5), 1, 1, fc="red", ec="red"))
    ax.set_xlim(-r - 0.8, r + 0.8)
    ax.set_ylim(r + 0.8, -r - 0.8)
    ax.set_aspect("equal")
    ax.set_title("Kuwahara: čtyři čtverce, ostré hranice", fontsize=11)
    bare(ax)
    n = 321
    y, x = np.mgrid[-1:1:n * 1j, -1:1:n * 1j]
    inside = x * x + y * y <= 1
    w = sector_weights(np.dstack([x, y])) * inside
    ax = axes[1]
    ax.imshow(np.where(inside, w[0] / w[0].max(), np.nan), cmap="Oranges", vmin=0, vmax=1, extent=(-1, 1, 1, -1))
    ax.add_patch(Circle((0, 0), 1, fill=False, ec=GREY, lw=1))
    ax.annotate("", xy=(0.95, 0), xytext=(0, 0), arrowprops=dict(arrowstyle="->", color="black", lw=1.4))
    for side in (1, -1):
        g = side * 3 * np.pi / 16
        ax.plot([0, np.cos(g)], [0, np.sin(g)], color=GREY, lw=1, ls="--")
    ax.text(0.5, -0.08, "osa $a_0$", fontsize=10, ha="center", va="bottom")
    ax.text(0.18, 0.72, "konec váhy 33.75° od osy", fontsize=9, color=GREY, ha="left")
    ax.set_title("váha výseče 0, měkké okraje", fontsize=11)
    bare(ax)
    ax = axes[2]
    colours = np.array([matplotlib.colors.to_rgb(c) for c in plt.get_cmap("tab10").colors[:8]])
    share = w / np.maximum(w.sum(axis=0), 1e-12)
    picture = np.einsum("kyx,kc->yxc", share, colours)
    fade = w.sum(axis=0) / w.sum(axis=0).max()
    picture = 1 - (1 - picture) * fade[..., None] ** 0.5
    picture[~inside] = 1
    ax.imshow(picture, extent=(-1, 1, 1, -1))
    for k in range(8):
        ax.annotate("", xy=tuple(0.9 * AXES[k]), xytext=(0, 0), arrowprops=dict(arrowstyle="->", color="black", lw=0.8))
    ax.add_patch(Circle((0, 0), 1, fill=False, ec=GREY, lw=1))
    ax.set_title("osm výsečí, sousední se překrývají", fontsize=11)
    bare(ax)
    save(fig, "kuwahara_sectors.png")


def kuwahara_say():
    """A sector's say in the mix against its variance, for several sharpnesses q."""
    var = np.linspace(0, 0.004, 400)
    fig, ax = plt.subplots(figsize=(8, 4))
    for q, colour in zip((1, 2, 4, 8, 16), ("#9ECAE9", "#6BAED6", BLUE, ORANGE, "#B5531A")):
        ax.plot(var, 1 / (1 + (nb.HARDNESS * var) ** (q / 2)), color=colour, lw=2.2 if q == nb.SHARPNESS else 1.5,
                label=f"q = {q}" + (", výchozí" if q == nb.SHARPNESS else ""))
    ax.axvline(1 / nb.HARDNESS, color=GREY, lw=0.8, ls="--")
    ax.text(1 / nb.HARDNESS + 0.00005, 0.92, "$h\\,\\sigma^2 = 1$: vliv 0.5", fontsize=9, color=GREY)
    ax.set_xlabel("rozptyl světlosti ve výseči $\\sigma_k^2$")
    ax.set_ylabel("vliv výseče $\\alpha_k$")
    ax.set_xlim(0, 0.004)
    ax.set_ylim(0, 1.05)
    ax.legend(frameon=False, fontsize=9)
    plain(ax)
    save(fig, "kuwahara_say.png")


def kuwahara_ellipses(L):
    """The anisotropic filter's ellipses over the cat's eye: long along the fur and the eye's rim."""
    t, clear = flow_of(L)
    crop = (slice(150, 330), slice(250, 520))
    r, s = nb.GEN_RADIUS, nb.STRETCH
    fig, ax = plt.subplots(figsize=(11, 7.4))
    ax.imshow(L[crop], cmap="gray", vmin=0, vmax=1, alpha=0.6)
    for y in range(10, 180, 20):
        for x in range(10, 270, 20):
            c = clear[crop][y, x]
            tx, ty = t[crop][y, x]
            ax.add_patch(Ellipse((x, y), 2 * r * (1 + s * c), 2 * r / (1 + s * c), angle=np.degrees(np.arctan2(ty, tx)),
                                 fill=False, ec=ORANGE if c > 0.5 else BLUE, lw=1.6))
    ax.set_xlim(0, 270)
    ax.set_ylim(180, 0)
    bare(ax)
    save(fig, "kuwahara_ellipses.png")


def kuwahara_compare(img, L):
    """A crop of the eye through the classic, the generalized and the anisotropic filter."""
    crop = (slice(80, 380), slice(180, 620))
    margin = 2 * nb.GEN_RADIUS + 2
    big = (slice(crop[0].start - margin, crop[0].stop + margin), slice(crop[1].start - margin, crop[1].stop + margin))
    piece = img[big]
    t, clear = flow_of(L)
    inner = (slice(margin, -margin), slice(margin, -margin))
    panels = [("fotka", img[crop][..., :3]),
              (f"Kuwahara, poloměr {nb.RADIUS}", kuwahara_numpy(piece, nb.RADIUS)[inner]),
              (f"Generalized, poloměr {nb.GEN_RADIUS}", sectors_kuwahara(piece, nb.GEN_RADIUS)[inner]),
              (f"anizotropní, poloměr {nb.GEN_RADIUS}", sectors_kuwahara(piece, nb.GEN_RADIUS, flow=(t[big], clear[big]))[inner])]
    fig, axes = plt.subplots(2, 2, figsize=(13, 9.2), gridspec_kw={"wspace": 0.03, "hspace": 0.1})
    for ax, (title, picture) in zip(axes.ravel(), panels):
        ax.imshow(np.clip(picture, 0, 1))
        ax.set_title(title, fontsize=12)
        bare(ax)
    save(fig, "kuwahara_compare.png")


def idea(name, panels, crop=None):
    """One row of (title, picture) panels, a grey picture in 0..1 or a colour one."""
    fig, axes = plt.subplots(1, len(panels), figsize=(4.6 * len(panels), 3.3), gridspec_kw={"wspace": 0.04})
    for ax, (title, picture) in zip(np.atleast_1d(axes), panels):
        picture = np.clip(picture if crop is None else picture[crop], 0, 1)
        ax.imshow(picture, cmap="gray" if picture.ndim == 2 else None, vmin=0, vmax=1)
        ax.set_title(title, fontsize=11)
        bare(ax)
    save(fig, name)


def sobel(a):
    """Sobel's gradient of an (h, w) array as (gx, gy), edges clamped."""
    p = np.pad(a, 1, mode="edge")
    gx = (p[:-2, 2:] + 2 * p[1:-1, 2:] + p[2:, 2:] - p[:-2, :-2] - 2 * p[1:-1, :-2] - p[2:, :-2]) / 8
    gy = (p[2:, :-2] + 2 * p[2:, 1:-1] + p[2:, 2:] - p[:-2, :-2] - 2 * p[:-2, 1:-1] - p[:-2, 2:]) / 8
    return gx, gy


def ideas(img, L):
    """The small pictures of the brainstorms: what the first idea of each step would give."""
    crop = (slice(60, 540), slice(60, 840))
    idea("idea_threshold.png", [("práh světlosti 0.35", L > 0.35), ("práh světlosti 0.6", L > 0.6)], crop)
    edges = lambda a, t: np.hypot(*sobel(a)) < t
    idea("idea_sobel.png", [("Sobel, práh 0.04", edges(L, 0.04)),
                            ("Sobel po rozmazání, práh 0.02", edges(blur(L[..., None], 2.0)[..., 0], 0.02))], crop)
    idea("idea_posterise.png", [("posterizace fotky", posterised(img, nb.LEVELS)),
                                ("posterizace po rozmazání", posterised(np.dstack([blur(img[..., :3], 2.5), img[..., 3:]]), nb.LEVELS))],
         crop)
    bayer = np.array([[0, 8, 2, 10], [12, 4, 14, 6], [3, 11, 1, 9], [15, 7, 13, 5]]) / 16 + 1 / 32
    threshold = np.tile(bayer, (img.shape[0] // 4 + 1, img.shape[1] // 4 + 1))[:img.shape[0], :img.shape[1]]
    idea("idea_dither.png", [("Bayerův rozptyl, tečky o jednom pixelu", L > threshold)], (slice(150, 330), slice(330, 600)))


def hatch_layers(L):
    """The naive single layer, then each layer of the hatching added on top of the last."""
    crop = (slice(130, 380), slice(280, 600))
    pen, scale, angle = 0, nb.SCALE, nb.ANGLE
    tone = blur(L[..., None], 2.0)[..., 0]
    x, y = pixel_grid(L)
    naive = 1 - layer_ink(x, y, pen, scale, angle, nb.PRESSURE) * (tone < 0.5)
    panels = [("jedna vrstva, tmavší než 0.5", naive)]
    paper = np.ones_like(L)
    for i, turn in enumerate(space["TURN"]):
        s = np.clip((nb.LIGHTEST - nb.BAND * i - tone) / nb.BAND, 0, 1)
        paper = paper * (1 - layer_ink(x, y, pen, scale, angle + turn, nb.PRESSURE * s))
        panels.append((f"{i + 1}. vrstva přidána, {angle + turn:g}°" if i else f"1. vrstva, {angle:g}°", paper))
    panels.append(("a obrysy z XDoG navrch", paper * xdog(L, *DEFAULT)))
    fig, axes = plt.subplots(2, 3, figsize=(13.5, 7.0), gridspec_kw={"wspace": 0.03, "hspace": 0.14})
    for ax, (title, picture) in zip(axes.ravel(), panels):
        ax.imshow(np.clip(picture[crop], 0, 1), cmap="gray", vmin=0, vmax=1, interpolation="nearest")
        ax.set_title(title, fontsize=11)
        bare(ax)
    save(fig, "hatch_layers.png")


def halftone_inks(img):
    """The four inks of a CMYK print on a crop, then all four screens at 0 degrees and then turned."""
    crop = (slice(180, 330), slice(300, 520))
    cell = nb.CELL
    soft = blur(srgb_to_linear(img[..., :3]), 0.25 * cell)
    inks = [ink_of(soft, deg, ch, cell) for ch, deg in enumerate(space["SCREEN"])]
    tints = ([0, 1, 1], [1, 0, 1], [1, 1, 0], [0.12, 0.12, 0.12])
    names = ("azurová, 15°", "purpurová, 75°", "žlutá, 0°", "černá, 45°")

    def printed(dots):
        paper = (1 - np.dstack(dots[:3])) * (1 - dots[3])[..., None]
        return linear_to_srgb(paper)

    straight = printed([ink_of(soft, 0, ch, cell) for ch in range(4)])
    turned = printed(inks)
    panels = [(n, 1 - i[..., None] * (1 - np.array(t))) for n, i, t in zip(names, inks, tints)]
    panels += [("všechny čtyři rastry v 0°", straight), ("natočené: 15°, 75°, 0°, 45°", turned)]
    fig, axes = plt.subplots(2, 3, figsize=(13.5, 6.2), gridspec_kw={"wspace": 0.03, "hspace": 0.12})
    for ax, (title, picture) in zip(axes.ravel(), panels):
        ax.imshow(np.clip(picture[crop], 0, 1), interpolation="nearest")
        ax.set_title(title, fontsize=11)
        bare(ax)
    save(fig, "halftone_inks.png")


def flow_field(L):
    """Ticks along the edge tangent flow over a crop: the structure tensor of the Sobel gradient, averaged by a Gaussian."""
    t, clear = flow_of(L)
    tx, ty = t[..., 0], t[..., 1]
    crop = (slice(150, 330), slice(250, 520))
    fig, ax = plt.subplots(figsize=(11, 7.4))
    ax.imshow(L[crop], cmap="gray", vmin=0, vmax=1, alpha=0.55)
    for y in range(8, 180, 11):
        for x in range(8, 270, 11):
            c = clear[crop][y, x]
            dx, dy = tx[crop][y, x] * 4.6, ty[crop][y, x] * 4.6
            ax.plot([x - dx, x + dx], [y - dy, y + dy], color=ORANGE if c > 0.5 else BLUE,
                    lw=1.0 + 1.8 * c, solid_capstyle="round")
    ax.set_xlim(0, 270)
    ax.set_ylim(180, 0)
    bare(ax)
    save(fig, "flow_field.png")


def fdog_frame(L):
    """One pixel on the eye's rim: the flow line FDoG averages along and the lines Across blurs across."""
    t, clear = flow_of(L)
    gx, gy = sobel(L)
    crop = (slice(180, 300), slice(300, 470))
    y, x = np.unravel_index(np.argmax((np.hypot(gx, gy) * clear)[crop]), clear[crop].shape)
    y, x = y + crop[0].start, x + crop[1].start
    centre = np.array([x + 0.5, y + 0.5])
    steps = int(np.ceil(2 * nb.REACH))
    forth, back = flow_steps(t, centre, steps)
    reach = int(np.ceil(3 * nb.K * nb.SIGMA))
    left, top = x - 22, y - 14
    fig, ax = plt.subplots(figsize=(10, 6.6))
    ax.imshow(L[top:top + 29, left:left + 45], cmap="gray", vmin=0, vmax=1, alpha=0.75, extent=(left, left + 45, top + 29, top))
    for q in [centre] + forth[1::2] + back[1::2]:
        tx, ty = flow_point(t, q)
        n = np.array([-ty, tx]) * reach
        ax.plot([q[0] - n[0], q[0] + n[0]], [q[1] - n[1], q[1] + n[1]], color=BLUE, lw=1.8, zorder=2)
    line = np.array(back[::-1] + [centre] + forth)
    ax.plot(line[:, 0], line[:, 1], color=ORANGE, lw=2.4, zorder=3)
    for i in range(1, steps + 1):
        size = 0.25 + 0.4 * np.exp(-i * i / (2 * nb.REACH ** 2))
        for q in (forth[i - 1], back[i - 1]):
            ax.add_patch(Circle(q, size, color=ORANGE, zorder=4))
    ax.add_patch(Circle(centre, 0.9, fc="white", ec="black", lw=1.6, zorder=5))
    ax.plot([], [], color=ORANGE, lw=2.4, marker="o", label="proudnice: FDoG po ní průměruje, velikost tečky je váha kroku")
    ax.plot([], [], color=BLUE, lw=1.8, label="napříč toku: Across po úsečce rozmazává")
    ax.legend(loc="upper left", fontsize=11, framealpha=0.92)
    ax.set_xlim(left, left + 45)
    ax.set_ylim(top + 29, top)
    bare(ax)
    save(fig, "fdog_frame.png")


def fdog_compare(L):
    """The eye in the line art of section 2 and in the lines along the flow."""
    crop = (slice(80, 380), slice(180, 620))
    t, _ = flow_of(L)
    panels = [("XDoG: rozmazání do všech stran", xdog(L, *DEFAULT)),
              ("FDoG: napříč a podél toku", flow_dog(L, t))]
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8), gridspec_kw={"wspace": 0.03})
    for ax, (title, picture) in zip(axes, panels):
        ax.imshow(np.clip(picture[crop], 0, 1), cmap="gray", vmin=0, vmax=1)
        ax.set_title(title, fontsize=12)
        bare(ax)
    save(fig, "fdog_compare.png")


def pipeline():
    """The lesson's layers as a chain, an arrow from each layer to the kernel that reads it."""
    boxes = {
        "chelsea": (0.0, 1.0, "#eeeeee", "fotka"),
        "Kuwahara": (2.4, 2.0, "#fde0c5", "sekce 4"),
        "Blurs": (2.4, 0.0, "#dbe7f3", "sekce 1"),
        "DoG": (4.8, -1.0, "#dbe7f3", "sekce 1"),
        "XDoG": (4.8, 0.6, "#dbe7f3", "sekce 2"),
        "Toon": (7.2, 1.3, "#fde0c5", "sekce 3"),
    }
    edges = [("chelsea", "Kuwahara", "-"), ("chelsea", "Blurs", "-"), ("Blurs", "DoG", "-"),
             ("Blurs", "XDoG", "-"), ("XDoG", "Toon", "-"), ("chelsea", "Toon", "-"),
             ("Kuwahara", "Toon", "--"), ("Kuwahara", "Blurs", "--")]
    fig, ax = plt.subplots(figsize=(12, 4.2))
    w, h = 1.6, 0.7
    for name, (x, y, colour, note) in boxes.items():
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.05", fc=colour, ec=GREY, lw=1.2))
        ax.text(x + w / 2, y + h / 2 + 0.08, name, ha="center", va="center", fontsize=12, family="monospace")
        ax.text(x + w / 2, y + 0.14, note, ha="center", va="center", fontsize=9, color=GREY)
    for a, b, style in edges:
        xa, ya = boxes[a][0] + w, boxes[a][1] + h / 2
        xb, yb = boxes[b][0], boxes[b][1] + h / 2
        if a == "Kuwahara" and b == "Blurs":
            xa, ya, xb, yb = boxes[a][0] + w / 2, boxes[a][1], boxes[b][0] + w / 2, boxes[b][1] + h
        ax.add_patch(FancyArrowPatch((xa, ya), (xb, yb), arrowstyle="-|>", mutation_scale=14,
                                     color=ORANGE if style == "--" else GREY, lw=1.6, ls=style,
                                     connectionstyle="arc3,rad=0.0"))
    ax.text(4.0, -1.6, "plné šipky: výchozí řetěz, čárkované: varianta s malbou z konce sekce 4",
            ha="center", fontsize=10, color=GREY)
    ax.set_xlim(-0.3, 9.1)
    ax.set_ylim(-1.8, 3.0)
    ax.set_aspect("equal")
    bare(ax)
    save(fig, "pipeline.png")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    make_photo()
    img = load("chelsea.png")
    L = lightness(img)
    dog_profile()
    dog_spectrum()
    dog_photo_spectrum(L)
    xdog_curve()
    xdog_params(L)
    toon_steps(img, L)
    kuwahara(img)
    kuwahara_sectors()
    kuwahara_say()
    kuwahara_ellipses(L)
    kuwahara_compare(img, L)
    ideas(img, L)
    hatch_layers(L)
    halftone_inks(img)
    flow_field(L)
    fdog_frame(L)
    fdog_compare(L)
    pipeline()
    print("wrote", sorted(p.name for p in OUT.glob("*.png")))


if __name__ == "__main__":
    main()
