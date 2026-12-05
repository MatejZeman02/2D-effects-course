"""Draws the pictures of lesson 3's bonus on what the gradient is good for, into imgs/3.

Each one edits a picture through its gradients or its pyramid of edges and puts it back
together. The Poisson solvers are plain NumPy: integrate() finds the picture whose gradient
is closest to a given field, with the FFT of the mirrored picture, and clone() fills a mask
from a guidance field with conjugate gradients.

The painting and the two exposures are photos from Wikimedia Commons, as imgs/3/SOURCES.md
says. lesson_03_diagrams.py runs main() after its own pictures.
"""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402

import lesson_03_diagrams as d  # noqa: E402

MONET_CREDIT = "Claude Monet, Impression, soleil levant (1872), volné dílo"
ARCH_CREDIT = "Kevin McCoy, Wikimedia Commons, CC BY-SA 3.0"
SUN = (242, 591)                  # the sun's centre in monet_sunrise.jpg, row and column
GREY_CHROMA = 1.3                 # how much a colour difference counts against a lightness difference
WARM = np.array([1.0, 1.0]) / np.sqrt(2)   # the a, b direction that comes out lighter in grey
CUP_AT = (600, 740)               # where the cup's centre lands in the painting, row and column
FLOW_SIGMA, FLOW_STEPS = 8.0, 25  # the structure tensor's blur and the stroke's half length


def oklab(rgb):
    """OKLab of sRGB, (..., 3)."""
    return d.to_oklab(d.srgb_to_linear(rgb))


def from_oklab(lab):
    return np.clip(d.linear_to_srgb(np.maximum(d.oklab_to_linear(lab), 0)), 0, 1)


def grey(L):
    """OKLab lightness L as a grey sRGB picture."""
    return from_oklab(np.stack([L, np.zeros_like(L), np.zeros_like(L)], -1))


def photo(name):
    return d.load(name)[..., :3].astype(np.float64)


def coffee_half():
    """The photo of coffee.png without the drawn objects, at half size, 422 x 400."""
    return d.load("coffee.png")[::2, :d.PANEL_X:2, :3].astype(np.float64)


# --- Gradients and the Poisson solvers ---------------------------------------------
def grad(u):
    """Forward differences, 0 in the last column and row: nothing changes past the border."""
    gx, gy = np.zeros_like(u), np.zeros_like(u)
    gx[:, :-1] = u[:, 1:] - u[:, :-1]
    gy[:-1] = u[1:] - u[:-1]
    return gx, gy


def div(gx, gy):
    """Backward differences of a field, the divergence that grad's adjoint gives."""
    out = gx + gy
    out[:, 1:] -= gx[:, :-1]
    out[1:] -= gy[:-1]
    return out


def integrate(gx, gy, mean):
    """The picture whose gradient is closest to (gx, gy), with the given mean. It solves
    lap u = div g with nothing changing past the border: mirrored, the picture is periodic and
    the FFT divides by the Laplace kernel's spectrum."""
    h, w = gx.shape
    e = div(gx, gy)
    e = np.concatenate([e, e[:, ::-1]], 1)
    e = np.concatenate([e, e[::-1]], 0)
    ky = np.fft.fftfreq(2 * h)[:, None]
    kx = np.fft.fftfreq(2 * w)[None, :]
    lap = 2 * np.cos(2 * np.pi * kx) + 2 * np.cos(2 * np.pi * ky) - 4
    lap[0, 0] = 1
    spectrum = np.fft.fft2(e) / lap
    spectrum[0, 0] = 0
    u = np.real(np.fft.ifft2(spectrum))[:h, :w]
    return u - u.mean() + mean


NEIGHBOURS = [(0, 1), (0, -1), (1, 0), (-1, 0)]


def neighbour(a, dy, dx):
    """a shifted so that each pixel holds its neighbour at (y - dy, x - dx)."""
    return np.roll(a, (dy, dx), axis=(0, 1))


def clone(target, source, mask, mixed=False):
    """Poisson cloning: inside the mask the gradients of source, or with mixed the stronger of
    source's and target's, on its border the colours of target. Each channel solves
    lap u = div g with conjugate gradients, on the mask's box only."""
    rows, cols = np.nonzero(mask)
    box = (slice(rows.min() - 2, rows.max() + 3), slice(cols.min() - 2, cols.max() + 3))
    inside = mask[box]
    out = target.copy()
    for ch in range(target.shape[2]):
        t, s = target[box][..., ch], source[box][..., ch]
        b = np.zeros_like(t)
        for dy, dx in NEIGHBOURS:
            v = s - neighbour(s, dy, dx)
            if mixed:
                vt = t - neighbour(t, dy, dx)
                v = np.where(np.abs(vt) > np.abs(v), vt, v)
            b += v + np.where(neighbour(inside, dy, dx), 0.0, neighbour(t, dy, dx))
        b = np.where(inside, b, 0.0)

        def laplace(u):
            u = np.where(inside, u, 0.0)
            r = 4 * u - sum(neighbour(u, dy, dx) for dy, dx in NEIGHBOURS)
            return np.where(inside, r, 0.0)

        x = np.where(inside, t, 0.0)
        r = b - laplace(x)
        p, rr = r.copy(), (r * r).sum()
        for _ in range(3000):
            ap = laplace(p)
            alpha = rr / (p * ap).sum()
            x += alpha * p
            r -= alpha * ap
            rr, rr_old = (r * r).sum(), rr
            if rr < 1e-12:
                break
            p = r + rr / rr_old * p
        out[box][..., ch] = np.where(inside, x, t)
    return out


# --- Blurs, the pyramid and the flow -----------------------------------------------------
def separable(u, k):
    """u convolved with the 1D kernel k along rows and columns, edges mirrored."""
    r = len(k) // 2
    for axis in (0, 1):
        p = np.pad(u, [(r, r) if a == axis else (0, 0) for a in range(u.ndim)], mode="symmetric")
        n = u.shape[axis]
        u = sum(k[i] * np.take(p, np.arange(i, i + n), axis=axis) for i in range(len(k)))
    return u


BINOMIAL = np.array([1, 4, 6, 4, 1]) / 16


def down(u):
    return separable(u, BINOMIAL)[::2, ::2]


def up(u, shape):
    """u enlarged twice: its pixels on the even rows and columns, blurred, divided by how much of
    the blur fell on them, so the border keeps its brightness."""
    z, ones = np.zeros(shape), np.zeros(shape)
    z[::2, ::2], ones[::2, ::2] = u, 1.0
    return separable(z, BINOMIAL) / separable(ones, BINOMIAL)


def laplacian_pyramid(u, levels):
    """The bands, each the picture minus its blurred and halved copy enlarged again, and what is left."""
    bands = []
    for _ in range(levels):
        smaller = down(u)
        bands.append(u - up(smaller, u.shape))
        u = smaller
    return bands, u


def collapse(bands, rest):
    for band in reversed(bands):
        rest = band + up(rest, band.shape)
    return rest


def tangent_field(L, sigma):
    """Unit vectors along the edges: the structure tensor of the Sobel gradient, blurred by sigma,
    and the direction across its strongest one."""
    p = np.pad(L, 1, mode="edge")
    at = lambda dy, dx: p[1 + dy:1 + dy + L.shape[0], 1 + dx:1 + dx + L.shape[1]]  # noqa: E731
    gx = at(-1, 1) + 2 * at(0, 1) + at(1, 1) - at(-1, -1) - 2 * at(0, -1) - at(1, -1)
    gy = at(1, -1) + 2 * at(1, 0) + at(1, 1) - at(-1, -1) - 2 * at(-1, 0) - at(-1, 1)
    r = int(np.ceil(3 * sigma))
    k = np.exp(-np.arange(-r, r + 1) ** 2 / (2 * sigma ** 2))
    jxx, jxy, jyy = (separable(v, k / k.sum()) for v in (gx * gx, gx * gy, gy * gy))
    theta = 0.5 * np.arctan2(2 * jxy, jxx - jyy) + np.pi / 2
    return np.cos(theta), np.sin(theta)


def lic(tx, ty, noise, steps):
    """Line integral convolution: the noise averaged along the streamline of the field through each
    pixel, steps pixels both ways. The field has no arrows, so each step keeps the way it went."""
    h, w = tx.shape
    yy, xx = np.mgrid[:h, :w].astype(float)
    total = noise.copy()
    for sign in (1, -1):
        x, y, dx, dy = xx.copy(), yy.copy(), sign * tx, sign * ty
        for _ in range(steps):
            x, y = np.clip(x + dx, 0, w - 1), np.clip(y + dy, 0, h - 1)
            iy, ix = np.rint(y).astype(int), np.rint(x).astype(int)
            nx, ny = tx[iy, ix], ty[iy, ix]
            flip = nx * dx + ny * dy < 0
            dx, dy = np.where(flip, -nx, nx), np.where(flip, -ny, ny)
            total += noise[iy, ix]
    return total / (2 * steps + 1)


# --- The conversions ----------------------------------------------------------------
def gradient_grey(rgb):
    """A grey picture whose differences are the colour differences: each step keeps its lightness
    difference, unless the hue changes more, which then counts, lighter towards warm colours."""
    lab = oklab(rgb)
    fields = []
    for diff in grad_parts(lab):
        dL, da, db = diff
        chroma = GREY_CHROMA * np.hypot(da, db) * np.sign(da * WARM[0] + db * WARM[1])
        fields.append(np.where(np.abs(dL) >= np.abs(chroma), dL, chroma))
    return integrate(*fields, lab[..., 0].mean())


def grad_parts(lab):
    """The forward differences of L, a and b, first along the rows, then along the columns."""
    parts = [grad(lab[..., ch]) for ch in range(3)]
    return [tuple(p[0] for p in parts), tuple(p[1] for p in parts)]


def fuse(under, over):
    """Both exposures in OKLab, at each step the gradient of the one whose lightness changes more,
    integrated back, each channel with the mean of the two."""
    a, b = oklab(under), oklab(over)
    pick = [np.abs(ga) > np.abs(gb) for ga, gb in zip(grad(a[..., 0]), grad(b[..., 0]))]
    out = np.zeros_like(a)
    for ch in range(3):
        ga, gb = grad(a[..., ch]), grad(b[..., ch])
        g = [np.where(p, x, y) for p, x, y in zip(pick, ga, gb)]
        out[..., ch] = integrate(*g, 0.5 * (a[..., ch].mean() + b[..., ch].mean()))
    return from_oklab(out)


def cup_in_painting():
    """The painting, the cup cut out of coffee.png scaled to fit its water, and the cup's mask there."""
    painting = photo("monet_sunrise.jpg")
    small = Image.fromarray((d.load("coffee.png")[:, :d.PANEL_X, :3] * 255).astype(np.uint8))
    cup = np.asarray(small.resize((190, 180), Image.LANCZOS), np.float64) / 255
    h, w = cup.shape[:2]
    yy, xx = np.mgrid[:h, :w]
    oval = ((xx - 96) / 94) ** 2 + ((yy - 98) / 84) ** 2 < 1      # the saucer and a little wood
    y0, x0 = CUP_AT[0] - h // 2, CUP_AT[1] - w // 2
    source, mask = painting.copy(), np.zeros(painting.shape[:2], bool)
    source[y0:y0 + h, x0:x0 + w] = cup
    mask[y0:y0 + h, x0:x0 + w] = oval
    return painting, source, mask


# --- The pictures ---------------------------------------------------------------------
def save(fig, name):
    """At 120 dpi, about 1800 pixels across, and photos as JPEG: their noise makes a PNG big."""
    jpeg = {"pil_kwargs": {"quality": 88}} if name.endswith(".jpg") else {}
    fig.savefig(d.OUT / name, dpi=120, bbox_inches="tight", facecolor="white", **jpeg)
    plt.close(fig)


def row_of(pictures, titles, name, note, width=5.0):
    h, w = pictures[0].shape[:2]
    fig, axes = plt.subplots(1, len(pictures), figsize=(width * len(pictures), width * h / w + 0.5),
                             gridspec_kw={"wspace": 0.04})
    fig.subplots_adjust(left=0, right=1, bottom=0, top=0.9)
    for ax, pic, title in zip(axes, pictures, titles):
        ax.imshow(np.clip(pic, 0, 1), cmap="gray", vmin=0, vmax=1, interpolation="nearest")
        ax.set_title(title, fontsize=12)
        d.bare(ax)
    fig.text(0.5, -0.03, note, ha="center", va="top", fontsize=11, color=d.GREY)
    save(fig, name)


def pyramid_picture():
    L = d.lightness(d.load("coffee.png")[::2, :d.PANEL_X:2])
    bands, rest = laplacian_pyramid(L.astype(np.float64), 4)
    shown = [0.5 + band / (4 * band.std()) for band in bands] + [rest]
    titles = ["patro 1, nejjemnější", "patro 2", "patro 3", "patro 4, obrysy", "zbytek"]
    row_of(shown, titles, "gradient_pyramid.png",
           "každé patro je rozdíl dvou rozmazání v polovičním rozlišení předchozího, "
           "a sečtená patra dají přesně původní fotku", width=3.4)


def flow_picture():
    img = coffee_half()
    L = oklab(img)[..., 0]
    tx, ty = tangent_field(L, FLOW_SIGMA)
    noise = np.random.default_rng(3).random((L.shape[0] // 2 + 1, L.shape[1] // 2 + 1))
    noise = np.kron(noise, np.ones((2, 2)))[:L.shape[0], :L.shape[1]]      # grains of 2 x 2 pixels
    streaks = lic(tx, ty, noise, FLOW_STEPS)
    streaks = np.clip((streaks - streaks.mean()) / (3 * streaks.std()) + 0.5, 0, 1)
    fig, axes = plt.subplots(1, 3, figsize=(15, 5.2), gridspec_kw={"wspace": 0.04})
    fig.subplots_adjust(left=0, right=1, bottom=0, top=0.9)
    axes[0].imshow(img)
    step = 18
    for y in range(step // 2, L.shape[0], step):
        for x in range(step // 2, L.shape[1], step):
            u, v = 7 * tx[y, x], 7 * ty[y, x]
            axes[0].plot([x - u, x + u], [y - v, y + v], color="white", lw=1.6, solid_capstyle="round")
    axes[0].set_title("směr hran, kolmo na gradient", fontsize=12)
    axes[1].imshow(streaks, cmap="gray", vmin=0, vmax=1)
    axes[1].set_title("šum rozmazaný podél toku", fontsize=12)
    axes[2].imshow(np.clip(img * (0.4 + 0.9 * streaks[..., None]), 0, 1))
    axes[2].set_title("fotka s tahy podél toku", fontsize=12)
    for ax in axes:
        d.bare(ax)
    fig.text(0.5, -0.03, f"tok ze strukturního tenzoru rozmazaného Gaussem se $\\sigma$ = {FLOW_SIGMA:g}, "
             f"šum průměrovaný {FLOW_STEPS} pixelů po proudnici na obě strany",
             ha="center", va="top", fontsize=11, color=d.GREY)
    save(fig, "gradient_flow.jpg")


def grey_picture():
    painting = photo("monet_sunrise.jpg")
    crop = (slice(110, 530), slice(310, 870))          # the sun and the top of its reflection
    plain = grey(oklab(painting)[..., 0])
    fromgrad = grey(gradient_grey(painting))
    row_of([painting[crop], plain[crop], fromgrad[crop]],
           ["obraz", "světlost L z OKLabu", "šedá z gradientů barvy"], "gradient_grey.jpg",
           MONET_CREDIT)


def blend_picture():
    painting, source, mask = cup_in_painting()
    pasted = np.where(mask[..., None], source, painting)
    seamless = clone(painting, source, mask)
    mixed = clone(painting, source, mask, mixed=True)
    cy, cx = CUP_AT
    crop = (slice(cy - 135, cy + 135), slice(cx - 200, cx + 200))
    row_of([pasted[crop], seamless[crop], mixed[crop]],
           ["vložený výřez", "gradienty šálku, okraj z obrazu", "silnější gradient z obou"],
           "gradient_blend.jpg", f"{MONET_CREDIT}, šálek z fotky kávy")


def hdr_picture():
    under, over = photo("arch_under.jpg"), photo("arch_over.jpg")
    row_of([under, over, fuse(under, over)],
           ["podexponovaná, EV −1.82", "přeexponovaná, EV +4.09", "silnější gradient z obou"],
           "gradient_hdr.jpg", ARCH_CREDIT)


def main():
    pyramid_picture()
    flow_picture()
    grey_picture()
    blend_picture()
    hdr_picture()


if __name__ == "__main__":
    main()
