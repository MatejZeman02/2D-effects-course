"""Builds the lesson 4 notebook in the lecture folder above this one.

The notebook is generated: edit this file and run it again, never the .ipynb
by hand, or the next build overwrites the edit. The pictures and the blurred
test photos astronaut_blur.png, car_blur.png and car_motion.png come from
lesson_04_diagrams.py. The sharp photo car.png is the author's own picture of
cars on a road, 512 x 512 so that it fits the canvas. The sharp photo
astronaut.png and brick.png are scikit-image's sample pictures, in the public
domain and under CC0, as imgs/4/SOURCES.md says.

Markdown cells are raw strings, so LaTeX keeps single backslashes and braces.
A picture from imgs/4 is written as @img(file, width, alt text).

The solutions are constants near the top, so the markdown shows exactly the
code that test_lesson_04.py runs.
"""
import re
import textwrap
from pathlib import Path

import lesson_writer

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "lesson_04_frequency_domain.ipynb"
IMG = "imgs/4"
SIDE = 512                    # the photos' side and the canvas's, the kernels' N
BLUR_SIGMA = 2.0              # the blur astronaut_blur.png and car_blur.png were made with
MOTION_LENGTH = 15            # the line car_motion.png was blurred along, in pixels
MOTION_ANGLE = 12             # and its angle in degrees, counterclockwise
cells = []


def _pictures(text):
    return re.sub(r"@img\(([^,]+), (\d+), ([^)]*)\)",
                  lambda m: f'<img src="{IMG}/{m[1]}" width="{m[2]}" alt="{m[3]}">', text)


def md(text):
    cells.extend(lesson_writer.markdown(_pictures(text)))


def code(text, hidden=False, solve=()):
    metadata = {"jupyter": {"source_hidden": True}} if hidden else {}
    cell = {"cell_type": "code", "metadata": metadata, "execution_count": None, "outputs": [],
            "source": lesson_writer.lines(text)}
    if solve:
        cell["solution"] = lesson_writer.solved(text, solve)
    cells.append(cell)


# --- The kernels ------------------------------------------------------------------
WAVE = """\
%%gmacs "astronaut" -> "Wave"
uniform int u: hint_range(-32, 32) = 8
uniform int v: hint_range(-32, 32) = 4
uniform float phase: hint_range(0, 360) = 0.0

const float TAU = 6.28318530718


def pixel(ivec2 at) -> vec4:
    float t = TAU * (u * at.x + v * at.y) / 512.0 + radians(phase)
    return vec4(vec3(0.5 + 0.5 * cos(t)), 1.0)"""

SHOWN = """\
# The layer keeps the complex number c in red and blue for the next pass. Green,
# the brightest channel, is only for the eye: c is too small to see, so green is
# log |c|, as a spectrum is drawn.
def shown(vec2 c) -> vec4:
    float scale = N * N
    return vec4(c.x, log(1.0 + length(c) * scale) / log(1.0 + scale), c.y, 1.0)"""

DFT_ROWS = f"""\
%%gmacs "Lightness" -> "DFT rows"
const int N = {SIDE}
const float TAU = 6.28318530718


{SHOWN}


# The DFT of each row: the pixel at (u, y) gets the coefficient of frequency u
# of row y, the real part in red and the imaginary part in green.
def pixel(ivec2 at) -> vec4:
    vec2 total = vec2(0.0)
    for x in range(N):
        # whole turns dropped while still an int, so cos and sin get a small angle
        float angle = -TAU * ((at.x * x) % N) / N
        total += src[ivec2(x, at.y)].r * vec2(cos(angle), sin(angle))
    return shown(total / N)"""

SOLUTION_COLUMNS = """\
def pixel(ivec2 at) -> vec4:
    vec2 total = vec2(0.0)
    for y in range(N):
        vec2 a = src[ivec2(at.x, y)].rb
        float angle = -TAU * ((at.y * y) % N) / N
        vec2 w = vec2(cos(angle), sin(angle))
        total += vec2(a.x * w.x - a.y * w.y, a.x * w.y + a.y * w.x)
    return shown(total / N)"""

DFT_COLUMNS = f"""\
%%gmacs "DFT rows" -> "DFT"
const int N = {SIDE}
const float TAU = 6.28318530718


{SHOWN}


{{columns}}"""

BLUR_GPU = f"""\
%%gmacs "car" -> "Blur GPU"
import linear_srgb_color_space

uniform float sigma: hint_range(0.5, 8) = 3.0

const int N = {SIDE}


# A Gaussian blur in linear light, summed over a square of 4 sigma around the
# pixel. A neighbour past an edge is taken from the opposite edge.
def pixel(ivec2 at) -> vec4:
    int r = int(ceil(4.0 * sigma))
    vec3 total = vec3(0.0)
    float weight = 0.0
    for dy in range_inclusive(-r, r):
        for dx in range_inclusive(-r, r):
            float k = exp(-float(dx * dx + dy * dy) / (2.0 * sigma * sigma))
            ivec2 p = (at - ivec2(dx, dy) + N) % N
            total += k * srgb_to_linear_srgb(src[p].rgb)
            weight += k
    return vec4(linear_srgb_to_srgb(total / weight), 1.0)"""

# --- NumPy ------------------------------------------------------------------------
CONVERT_NP = '''\
def srgb_to_linear(c):
    a = np.abs(c)
    return np.sign(c) * np.where(a <= 0.04045, a / 12.92, ((a + 0.055) / 1.055) ** 2.4)


def linear_to_srgb(c):
    a = np.abs(c)
    return np.sign(c) * np.where(a <= 0.0031308, a * 12.92, 1.055 * a ** (1 / 2.4) - 0.055)'''

HELPERS_NP = CONVERT_NP + '''


M1 = np.array([                      # linear RGB to LMS
    [0.4122214708, 0.5363325363, 0.0514459929],
    [0.2119034982, 0.6806995451, 0.1073969566],
    [0.0883024619, 0.2817188376, 0.6299787005],
], dtype=np.float32)
M2 = np.array([                      # cube-rooted LMS to OKLab
    [0.2104542553,  0.7936177850, -0.0040720468],
    [1.9779984951, -2.4285922050,  0.4505937099],
    [0.0259040371,  0.7827717662, -0.8086757660],
], dtype=np.float32)


def lightness(img):
    """OKLab L of an (h, w, 4) picture in sRGB, an (h, w) array."""
    lms = srgb_to_linear(img[..., :3]) @ M1.T
    return np.cbrt(lms) @ M2[0]


def rgba(a):
    """An opaque picture from an (h, w) grey or an (h, w, 3) colour array."""
    a = np.asarray(a, dtype=np.float32)
    if a.ndim == 2:
        a = np.dstack([a, a, a])
    return np.dstack([a, np.ones(a.shape[:2], np.float32)])'''

SPECTRUM_GIVEN = '''\
def spectrum(F):
    """The spectrum F as a grey picture: zero frequency in the middle, log magnitude, 0 to 1."""
    # TODO: shift, the logarithm of the magnitude, divided by its largest value
    return rgba(np.zeros(F.shape))'''

SOLUTION_SPECTRUM = '''\
def spectrum(F):
    """The spectrum F as a grey picture: zero frequency in the middle, log magnitude, 0 to 1."""
    m = np.log1p(np.abs(np.fft.fftshift(F)))
    return rgba(m / m.max())'''

WAVE_SPECTRUM = '''\
wave = doc.layer("Wave").read()
F = np.fft.fft2(wave[..., 0])
dots = np.argwhere(np.abs(F) > 1000)                # the coefficients that are not almost zero
print("dots (u, v):", ((dots[:, ::-1] + 256) % 512 - 256).tolist())    # argwhere answers (row, column), index N - k is frequency -k
doc.new_layer("Wave spectrum", spectrum(F)).show()'''

# Given, not a task: the kernel of lesson 3 stretched to the picture's size and moved by ifftshift.
GAUSSIAN_NP = '''\
def gaussian_filter(h, w, sigma):
    """H of a Gaussian blur of sigma pixels, (h, w), its frequencies in np.fft.fft2's order."""
    r = min(int(np.ceil(4 * sigma)), (min(h, w) - 1) // 2)     # 4 sigma, as the kernel, at most half the picture
    d = np.arange(-r, r + 1)
    kernel = np.exp(-(d[:, None] ** 2 + d[None, :] ** 2) / (2 * sigma ** 2))
    kernel /= kernel.sum()                                       # the weights of lesson 3, (2r + 1, 2r + 1)
    stretched = np.zeros((h, w))                                 # the kernel in the middle of a picture of zeros
    stretched[h // 2 - r:h // 2 + r + 1, w // 2 - r:w // 2 + r + 1] = kernel
    return np.fft.fft2(np.fft.ifftshift(stretched))              # its centre moved to the corner, to pixel [0, 0]'''

FILTER_GIVEN = '''\
def filter_fft(channel, H):
    """channel, an (h, w) array, filtered through its spectrum by H, an array of the same shape."""
    # TODO: the spectrum times H, transformed back
    return channel.copy()'''

SOLUTION_FILTER = '''\
def filter_fft(channel, H):
    """channel, an (h, w) array, filtered through its spectrum by H, an array of the same shape."""
    return np.fft.ifft2(np.fft.fft2(channel) * H).real'''

WIENER_GIVEN = '''\
def wiener(channel, H, K):
    """channel without the blur H, K the noise's power to the signal's."""
    # TODO: the spectrum times conj(H) / (|H|^2 + K), transformed back
    return channel.copy()'''

SOLUTION_WIENER = '''\
def wiener(channel, H, K):
    """channel without the blur H, K the noise's power to the signal's."""
    W = np.conj(H) / (np.abs(H) ** 2 + K)
    return np.fft.ifft2(np.fft.fft2(channel) * W).real'''

# Given, not a task: H of a blur along a line, which has zeros and changes sign, unlike the Gaussian's.
MOTION_NP = '''\
def motion_filter(h, w, length, angle):
    """H of a blur along a straight line of length pixels at angle degrees, (h, w), in np.fft.fft2's order."""
    line = np.zeros((h, w))
    t = np.radians(angle)
    for s in np.linspace(-length / 2, length / 2, int(4 * length) + 1):
        x, y = s * np.cos(t), -s * np.sin(t)                 # y points down in a picture
        x0, y0 = int(np.floor(x)), int(np.floor(y))
        fx, fy = x - x0, y - y0
        for dx, dy, weight in ((0, 0, (1 - fx) * (1 - fy)), (1, 0, fx * (1 - fy)),
                               (0, 1, (1 - fx) * fy), (1, 1, fx * fy)):
            line[(y0 + dy) % h, (x0 + dx) % w] += weight     # a negative step wraps to the end of the array
    return np.fft.fft2(line / line.sum())'''

PARAMS_NP = f'''\
PARAMS = {{
    "mode": ["Deblur", "Deblur motion", "Low pass", "High pass"],
    "sigma": ({BLUR_SIGMA}, 0.5, 8.0),
    "length": ({MOTION_LENGTH}, 1, 40),
    "angle": ({MOTION_ANGLE}, -90, 90),
    "noise": (0.01, 0.001, 0.1, 0.001),
}}
UNITS = {{"sigma": "px", "length": "px"}}      # the plugin's scaled preview shrinks both with the picture'''

APPLY_NP = '''\
def apply(img, mode, sigma, length, angle, noise):
    out = img.copy()
    lin = srgb_to_linear(img[..., :3])
    h, w = img.shape[:2]
    for c in range(3):
        if mode == "Deblur":
            lin[..., c] = wiener(lin[..., c], gaussian_filter(h, w, sigma), noise ** 2)
        elif mode == "Deblur motion":
            lin[..., c] = wiener(lin[..., c], motion_filter(h, w, length, angle), noise ** 2)
        else:
            lin[..., c] = filter_fft(lin[..., c], gaussian_filter(h, w, sigma))
    out[..., :3] = linear_to_srgb(lin)
    if mode == "High pass":
        out[..., :3] = img[..., :3] - out[..., :3] + 0.5
    return out'''

# What the Krita section's first cell holds besides the lesson's own helpers: the finished functions.
KRITA_HELPERS = "\n\n\n".join([CONVERT_NP, GAUSSIAN_NP, MOTION_NP, SOLUTION_FILTER, SOLUTION_WIENER])

# The goal runs the finished filter inside a function, so the student's own half-written
# gaussian_filter and wiener keep their names in the notebook. Its menu starts with the
# blurred photo as it is and its spectrum, which section 5's filter does not have.
GOAL_EXTRA = ["Original", "Spectrum"]
GOAL_SHOWN = '''\
def shown(img, mode, **params):
    """The photo as it is, its spectrum, or the filter."""
    if mode == "Original":
        return img
    if mode == "Spectrum":
        m = np.log1p(np.abs(np.fft.fftshift(np.fft.fft2(img[..., :3].mean(axis=2)))))
        out = img.copy()
        out[..., :3] = (m / m.max())[..., None]
        return out
    return apply(img, mode, **params)'''
_FLAT_GOAL = lesson_writer.used_only(KRITA_HELPERS + "\n\n\n" + PARAMS_NP + "\n\n\n" + APPLY_NP, keep=("apply", "PARAMS"))
GOAL = ("# The filter of section 5, hidden because you write it yourself.\n"
        "def _goal():\n"
        + textwrap.indent(_FLAT_GOAL + "\n\n\n" + GOAL_SHOWN, "    ")
        + f'\n\n    return shown, {{**PARAMS, "mode": {GOAL_EXTRA!r} + PARAMS["mode"]}}\n\n\n'
        + '_apply, _params = _goal()\nsara.live(_apply, _params, source="car_blur", target="Goal")')

# --- The interactive pictures ---------------------------------------------------
# Hidden cells: what they draw is the lesson, how they draw it is not. Each one
# shows a matplotlib figure under its controls and draws it again on every move.
# No ipywidgets.Output, which VS Code cannot draw: the figure goes to an Image.
TOOLS = '''\
# The tools of the interactive pictures, hidden because they are not part of the lesson.
import io

import ipywidgets as widgets
from IPython.display import display
from matplotlib import font_manager
from matplotlib.figure import Figure
from matplotlib.patches import Circle
from PIL import Image, ImageDraw, ImageFont


class Steps(list):
    """The values of a slider that stops only at them."""


def png_of(fig):
    buffer = io.BytesIO()
    fig.savefig(buffer, format="png", dpi=72, bbox_inches="tight", facecolor="white")
    return buffer.getvalue()


def explore(draw, **controls):
    """draw's figure under a row of controls, drawn again whenever one moves.

    Each control is (label, choices): a list is a drop-down, Steps([...]) a slider over its values,
    a tuple (default, low, high) a slider of whole numbers.
    draw gets the values by the controls' names and answers a Figure, or a Figure and a caption.
    """
    made = {}
    for name, (label, choices) in controls.items():
        if isinstance(choices, Steps):
            made[name] = widgets.SelectionSlider(options=choices, value=choices[0], description=label,
                                                 continuous_update=False)
        elif isinstance(choices, list):
            made[name] = widgets.Dropdown(options=choices, value=choices[0], description=label)
        else:
            default, low, high = choices
            made[name] = widgets.IntSlider(value=default, min=low, max=high, description=label,
                                           continuous_update=False)
        made[name].style.description_width = "initial"
    picture = widgets.Image(format="png", layout=widgets.Layout(max_width="100%", max_height="400px", object_fit="contain"))
    caption = widgets.HTML(layout=widgets.Layout(max_width="60em"))

    def redraw(_=None):
        answer = draw(**{name: control.value for name, control in made.items()})
        fig, text = answer if isinstance(answer, tuple) else (answer, "")
        picture.value = png_of(fig)
        caption.value = text

    for control in made.values():
        control.observe(redraw, names="value")
    redraw()
    display(widgets.VBox([widgets.HBox(list(made.values())), picture, caption]))


def grey_of(path, side):
    """The photo at path, grey, side x side, from 0 to 1."""
    picture = Image.open(path).convert("L").resize((side, side), Image.LANCZOS)
    return np.asarray(picture, dtype=np.float64) / 255


def letter_a(side=256):
    font = ImageFont.truetype(font_manager.findfont("DejaVu Sans:bold"), int(side * 0.55))
    picture = Image.new("L", (side, side), 0)
    ImageDraw.Draw(picture).text((side / 2, side / 2), "A", fill=255, font=font, anchor="mm")
    return np.asarray(picture, dtype=np.float64) / 255


PICTURES = {
    "fotka": grey_of("imgs/4/astronaut.png", 256),
    "Lenna": grey_of("imgs/4/lenna.png", 256),
    "písmeno A": letter_a(),
    "cihly": grey_of("imgs/4/brick.png", 256),
}


def log_magnitude(F, thick=False):
    """|F| with zero frequency in the middle, in logarithm, from 0 to 1, with thick each value
    spread to its neighbours, so a lone coefficient shows on screen."""
    m = np.log1p(np.abs(np.fft.fftshift(F)))
    if thick:
        m = np.max([np.roll(m, (dy, dx), axis=(0, 1)) for dy in (-1, 0, 1) for dx in (-1, 0, 1)], axis=0)
    return m / m.max()


def phase_picture(angle, strong):
    """An angle in colour around the circle, grey where the wave is too weak to matter."""
    import matplotlib
    colours = matplotlib.colormaps["twilight"]((np.fft.fftshift(angle) + np.pi) / (2 * np.pi))[..., :3]
    colours[~np.fft.fftshift(strong)] = 0.5
    return colours


def panel(ax, a, title, **keys):
    ax.imshow(a, cmap=keys.pop("cmap", "gray"), **keys)
    ax.set_title(title, fontsize=10)
    ax.set_xticks([])
    ax.set_yticks([])'''

PARTS = '''\
# Interactive picture: the four parts of a complex spectrum.
def stripes(kind, n=256):
    x = np.arange(n)[None, :] * np.ones((n, 1))
    return 0.5 + 0.5 * (np.cos if kind == "kosinusovka" else np.sin)(2 * np.pi * 6 * x / n)


def signed_log(a):
    """a in logarithm with its sign, from -1 to 1."""
    s = np.sign(a) * np.log1p(np.abs(a))
    return s / max(np.abs(s).max(), 1e-9)


# Magenta and green of equal luminance, 0.5 each in linear RGB, that mix to grey.
MAGENTA = np.array([1.0, 0.301, 1.0])
GREEN = np.array([0.0, 0.699, 0.0])


def both_parts(F):
    """Re F's share of the energy |F|^2 in magenta, Im F's in green, mixed, as bright as log |F|."""
    F = np.fft.fftshift(F)
    share = F.real ** 2 / np.maximum(np.abs(F) ** 2, 1e-30)
    linear = np.fft.fftshift(log_magnitude(F))[..., None] * (share[..., None] * MAGENTA + (1 - share[..., None]) * GREEN)
    return np.where(linear <= 0.0031308, 12.92 * linear, 1.055 * linear ** (1 / 2.4) - 0.055)


def parts(name, shift):
    f = stripes(name) if name in ("kosinusovka", "sinusovka") else PICTURES[name]
    f = np.roll(f, shift, axis=1)
    F = np.fft.fft2(f)
    strong = np.fft.ifftshift(log_magnitude(F)) > 0.4
    views = [(signed_log(np.fft.fftshift(F.real)), "reálná část Re F", {"cmap": "RdBu_r", "vmin": -1, "vmax": 1}),
             (signed_log(np.fft.fftshift(F.imag)), "imaginární část Im F", {"cmap": "RdBu_r", "vmin": -1, "vmax": 1}),
             (both_parts(F), "Re purpurově, Im zeleně, dohromady", {}),
             (log_magnitude(F), "amplituda log |F|", {"vmin": 0, "vmax": 1}),
             (phase_picture(np.angle(F), strong), "fáze arg F, kde je vlna silná", {})]
    zoom = name in ("kosinusovka", "sinusovka")
    middle = slice(128 - 8, 128 + 9) if zoom else slice(None)
    fig = Figure(figsize=(10, 6.6))
    axes = fig.subplots(2, 3).ravel()
    panel(axes[0], f, f"{name}, posun o {shift} px", vmin=0, vmax=1)
    for ax, (a, title, keys) in zip(axes[1:], views):
        panel(ax, a[middle, middle], title + (", střed" if zoom else ""), interpolation="nearest", **keys)
    import matplotlib
    turn = matplotlib.cm.ScalarMappable(matplotlib.colors.Normalize(-180, 180), "twilight")
    fig.colorbar(turn, ax=axes[5], ticks=[-180, -90, 0, 90, 180], format="%d°", fraction=0.046, pad=0.04)
    return fig


explore(parts, name=("obrázek", ["kosinusovka", "sinusovka", "fotka", "Lenna", "písmeno A", "cihly"]),
        shift=("posun", (0, 0, 20)))'''


UV = '''\
# Interactive picture: the wave of the kernel above as the vector (u, v) and the number c = F(u, v).
import sara_notebook


def wave_vector(u, v, phase):
    """The kernel's wave as a point of the spectrum, its value c, and a cut along the wave."""
    fig = Figure(figsize=(14, 4.4))
    plane, numbers, cut = fig.subplots(1, 3, gridspec_kw={"width_ratios": [1, 1, 1.5]})
    frequency = np.hypot(u, v)
    turn = np.radians(phase)

    # the plane of the spectrum, v down as in a drawn spectrum
    plane.axhline(0, color="0.8", lw=0.8)
    plane.axvline(0, color="0.8", lw=0.8)
    if frequency:
        plane.annotate("", (u, v), (0, 0), arrowprops={"arrowstyle": "-|>", "color": "C0", "lw": 2})
        along = np.array([-v, u]) / frequency * 9
        plane.plot([u - along[0], u + along[0]], [v - along[1], v + along[1]], "--", color="0.4")
        plane.text(u + along[0], v + along[1], " pruhy", fontsize=9, color="0.3")
        plane.plot(-u, -v, "o", mfc="white", mec="C0", ms=8)
        plane.text(-u, -v, "  (-u, -v)", fontsize=9, color="C0", va="center")
        plane.set_title(f"(u, v) = ({u}, {v})\\n{frequency:.1f} period na obraz, "
                        f"směr {np.degrees(np.arctan2(v, u)):.0f}°", fontsize=10)
    else:
        plane.set_title("(u, v) = (0, 0)\\nkonstanta, DC složka", fontsize=10)
    plane.plot(u, v, "o", color="C0", ms=8)
    plane.set_xlim(-36, 36)
    plane.set_ylim(36, -36)
    plane.set_aspect("equal")
    plane.set_xlabel("u")
    plane.set_ylabel("v, dolů jako ve spektru")

    # c in the complex plane, divided by N²
    circle = np.linspace(0, 2 * np.pi, 200)
    numbers.plot(0.25 * np.cos(circle), 0.25 * np.sin(circle), color="0.85")
    numbers.axhline(0, color="0.8", lw=0.8)
    numbers.axvline(0, color="0.8", lw=0.8)
    if frequency:
        c = 0.25 * np.exp(1j * turn)
        numbers.annotate("", (c.real, -c.imag), (0, 0), arrowprops={"arrowstyle": "-|>", "color": "C0", "lw": 1, "ls": "--"})
        numbers.text(c.real, -c.imag, "  c v (-u, -v)", fontsize=9, color="C0")
        numbers.set_title(f"c / N² = ¼ · e^(i · {phase:.0f}°)", fontsize=10)
        numbers.text(-0.57, -0.57, f"|c| / N² = 0.25: amplituda\\narg c = {phase:.0f}°: fáze", fontsize=9)
    else:
        c = 0.5 + 0.5 * np.cos(turn)
        numbers.set_title(f"c / N² = {c.real:.2f}", fontsize=10)
        numbers.text(-0.57, -0.57, "průměrný jas, fáze nemá smysl", fontsize=9)
    numbers.annotate("", (np.real(c), np.imag(c)), (0, 0), arrowprops={"arrowstyle": "-|>", "color": "C0", "lw": 2})
    numbers.text(np.real(c), np.imag(c), "  c", fontsize=10, color="C0")
    numbers.set_xlim(-0.6, 1.05 if not frequency else 0.6)
    numbers.set_ylim(-0.6, 0.6)
    numbers.set_aspect("equal")
    numbers.set_xlabel("Re")
    numbers.set_ylabel("Im")

    # a cut through the wave along (u, v), from the top left pixel
    if frequency:
        length = 512 / frequency
        s = np.linspace(0, 2.5 * length, 600)
        cut.plot(s, 0.5 + 0.5 * np.cos(2 * np.pi * s / length + turn), color="0.2")
        peak = length * ((-phase) % 360) / 360
        if peak > 0.01 * length:
            cut.annotate("", (peak, 1.08), (0, 1.08), arrowprops={"arrowstyle": "-|>", "color": "C1"})
            cut.text(peak / 2, 1.12, "posun fáze", ha="center", fontsize=9, color="C1")
        else:
            cut.text(0, 1.12, " fáze 0, vrchol v počátku", fontsize=9, color="C1")
        cut.annotate("", (peak + length, -0.08), (peak, -0.08), arrowprops={"arrowstyle": "<|-|>", "color": "C0"})
        cut.text(peak + length / 2, -0.2, f"vlnová délka 512 / {frequency:.1f} = {length:.1f} px", ha="center", fontsize=9, color="C0")
        cut.axvline(peak, color="C1", lw=0.8, ls=":")
        cut.set_xlim(0, 2.5 * length)
    else:
        cut.axhline(0.5 + 0.5 * np.cos(turn), color="0.2")
    cut.set_ylim(-0.3, 1.25)
    cut.set_xlabel("vzdálenost od levého horního pixelu ve směru (u, v), px")
    cut.set_title("řez vlnou kolmo na pruhy", fontsize=10)
    return fig


# The kernel's own sliders when it ran on Sara, sliders of this picture's own otherwise.
kernel_cell = sara_notebook.GmacsMagics.last
if kernel_cell is not None and {"u", "v", "phase"} <= set(kernel_cell.sliders):
    controls = kernel_cell.sliders
else:
    controls = {"u": widgets.IntSlider(value=8, min=-32, max=32, description="u", continuous_update=False),
                "v": widgets.IntSlider(value=4, min=-32, max=32, description="v", continuous_update=False),
                "phase": widgets.FloatSlider(value=0, min=0, max=360, description="phase", continuous_update=False)}
    display(widgets.HBox(list(controls.values())))
vector_picture = widgets.Image(format="png", layout=widgets.Layout(max_width="100%", max_height="400px", object_fit="contain"))


def redraw_vector(_=None):
    vector_picture.value = png_of(wave_vector(*(controls[name].value for name in ("u", "v", "phase"))))


for name in ("u", "v", "phase"):
    controls[name].observe(redraw_vector, names="value")
redraw_vector()
display(vector_picture)'''


COMPOSE = '''\
# Interactive picture: a picture summed from a few of its waves, low, mid and high.
BANDS = [("nízké", 0, 6, (0.30, 0.47, 0.66)), ("střední", 6, 24, (0.96, 0.52, 0.09)),
         ("vysoké", 24, 1000, (0.33, 0.66, 0.31))]


def compose(picture, count, side):
    f = PICTURES[picture]
    n = int(side.split()[0])
    f = f.reshape(n, len(f) // n, n, len(f) // n).mean(axis=(1, 3))     # each n x n block's mean
    F = np.fft.fft2(f)
    rows, cols = np.indices(F.shape)
    flat = (rows * n + cols).ravel()
    mirror = (((-rows) % n) * n + (-cols) % n).ravel()      # where F(-u, -v) is
    k = np.fft.fftfreq(n, 1 / n)
    distance = np.hypot(k[:, None], k[None, :]).ravel()     # periods per picture
    one_of_pair = flat[(flat <= mirror) & (flat > 0)]        # F(u, v) and F(-u, -v) are one real wave
    fig = Figure(figsize=(18, 3.6))
    axes = fig.subplots(1, 6)
    shown = np.dstack([0.3 * log_magnitude(F)] * 3)
    total = np.full((n, n), F[0, 0].real / n ** 2)          # the mean, the wave of frequency 0
    used = 1
    for i, (name, low, high, colour) in enumerate(BANDS):
        band = one_of_pair[(distance[one_of_pair] > low) & (distance[one_of_pair] <= high)]
        strongest = band[np.argsort(-np.abs(F.ravel()[band]), kind="stable")][:count]
        mask = np.zeros(n * n, bool)
        mask[strongest] = mask[mirror[strongest]] = True
        mask = mask.reshape(n, n)
        part = np.fft.ifft2(F * mask).real
        total += part
        used += len(strongest)
        shown[np.fft.fftshift(mask)] = colour
        if n > 64:                                         # a coefficient smaller than a screen pixel gets a dot
            ys, xs = np.nonzero(np.fft.fftshift(mask))
            axes[0].scatter(xs, ys, s=7, color=colour, linewidths=0)
        top = np.abs(part).max() or 1
        panel(axes[i + 1], part, f"{name}: {len(strongest)} z {len(band)} vln", vmin=-top, vmax=top)
        for side in "top", "bottom", "left", "right":
            axes[i + 1].spines[side].set(color=colour, linewidth=3)
    if n > 64:
        panel(axes[0], shown, "střed spektra, vybrané vlny barevně")
        axes[0].set_xlim(n // 2 - 64, n // 2 + 64)        # the middle quarter, where the chosen waves lie
        axes[0].set_ylim(n // 2 + 64, n // 2 - 64)
    else:
        panel(axes[0], shown, "spektrum, vybrané vlny barevně", interpolation="nearest")
    for _, _, high, colour in BANDS[:2]:                   # the bands' borders
        axes[0].add_patch(Circle((n // 2, n // 2), high, fill=False, color=colour, lw=1))
    share = 100 * used / (len(one_of_pair) + 1)
    panel(axes[4], total, f"součet: {used} vln, {share:.3g} % ze všech", vmin=0, vmax=1, interpolation="nearest")
    panel(axes[5], f, f"obrázek {n} × {n}", vmin=0, vmax=1, interpolation="nearest")
    return fig


explore(compose, count=("vln v pásmu", Steps([1, 2, 3, 5, 10, 20, 50, 100, 200, 500, 1000, 2000])),
        picture=("obrázek", list(PICTURES)), side=("rozlišení", ["64 × 64", "256 × 256"]))'''

SPECTRA = '''\
# Interactive picture: pictures and their spectra.
CAPTIONS = {
    "konstanta": "Konstanta nemá žádnou vlnu kromě nulové frekvence. Spektrum je jediný bod uprostřed, "
                 "<b>DC složka</b>, součet všech pixelů.",
    "bod": "Jediný bod obsahuje všechny frekvence stejně silně, spektrum je konstanta. Je to opak konstanty: "
           "co je v obrázku úzké, je ve spektru široké.",
    "kosinusovka": "Jedna vlna dá ve spektru <b>dva</b> body souměrně kolem středu, a k tomu DC složku, protože "
                   "vlna jde od 0 do 1 kolem šedé. Posuvník zvyšuje frekvenci a body se vzdalují od středu.",
    "šikmá kosinusovka": "Body leží ve směru, ve kterém se vlna mění, tedy <b>kolmo na pruhy</b>.",
    "dvě blízké kosinusovky": "Blízké frekvence dají rázy (sekce 1). Ve spektru jsou to dva blízké "
                              "páry bodů, v obrázku moiré.",
    "obdélník": "Obdélník dá funkci sinc, sin(x)/x: kříž s vlnkami. Užší strana obdélníku dá delší rameno kříže s řidšími vlnkami.",
    "kruh": "Kruh dá soustředné kroužky (Besselova funkce), kruhovou obdobu funkce sinc.",
    "Gauss": "Gauss dá zase Gauss, bez vlnek. Čím širší v obrázku, tím užší ve spektru. Proto je Gauss "
             "dobrý filtr.",
    "hřeben bodů": "Body s roztečí T dají ve spektru body s roztečí N / T. Hustší mřížka v obrázku, "
                   "řidší ve spektru.",
    "Gabor": "Gauss krát kosinus dá dva Gaussy posunuté na frekvenci kosinu. Násobení vlnou spektrum posune.",
    "hrana": "Svislá hrana se mění podél x, a tak dá ve spektru <b>vodorovnou</b> čáru, kolmo na sebe.",
    "fotka": "Spektrum fotky je nejsilnější uprostřed: velké plochy nesou víc energie než detaily. "
             "Kříž přes střed dělají okraje fotky, zkuste okno.",
    "Lenna": "Klasický testovací obrázek: hladké plochy, ostré hrany i jemná textura peří, "
             "a tak má ve spektru od každého něco.",
    "písmeno A": "Šikmé hrany písmene dají ve spektru šikmé čáry, každou kolmo na svou hranu.",
    "cihly": "Opakovaný vzor dá mřížku jasných bodů, jako hřeben.",
}


def pattern(name, size, n=256):
    y, x = np.indices((n, n)) - n // 2
    r = np.hypot(x, y)
    if name in PICTURES:
        return PICTURES[name]
    if name == "konstanta":
        return np.full((n, n), 0.5)
    if name == "bod":
        return (r == 0).astype(float)
    if name == "kosinusovka":
        return 0.5 + 0.5 * np.cos(2 * np.pi * 2 * size * x / n)
    if name == "šikmá kosinusovka":
        return 0.5 + 0.5 * np.cos(2 * np.pi * (2 * size * x + size * y) / n)
    if name == "dvě blízké kosinusovky":
        return 0.5 + 0.25 * np.cos(2 * np.pi * 24 * x / n) + 0.25 * np.cos(2 * np.pi * (24 + size) * x / n)
    if name == "obdélník":
        return ((np.abs(x) < size) & (np.abs(y) < 3 * size)).astype(float)
    if name == "kruh":
        return (r < 3 * size).astype(float)
    if name == "Gauss":
        return np.exp(-r ** 2 / (2 * (2 * size) ** 2))
    if name == "hřeben bodů":
        T = [4, 8, 16, 32][min(3, (size - 1) // 3)]
        return ((x % T == 0) & (y % T == 0)).astype(float)
    if name == "Gabor":
        return np.exp(-r ** 2 / (2 * (2 * size) ** 2)) * np.cos(2 * np.pi * 24 * x / n)
    return (x >= 0).astype(float)                         # hrana


def spectra(name, size, window):
    f = pattern(name, size)
    n = len(f)
    if window == "Hannovo":
        f = f * np.outer(np.hanning(n), np.hanning(n))
    F = np.fft.fft2(f)
    fig = Figure(figsize=(14, 4.2))
    axes = fig.subplots(1, 3, gridspec_kw={"width_ratios": [1, 1, 1.5]})
    panel(axes[0], f, "obrázek")
    panel(axes[1], log_magnitude(F, thick=True), "spektrum, log |F|", vmin=0, vmax=1)
    u = np.arange(n) - n // 2
    axes[2].semilogy(u, np.abs(np.fft.fftshift(F))[n // 2] + 1e-3, color="#F58518")
    axes[2].set_title("řez spektrem vodorovně přes střed, |F(u, 0)|", fontsize=10)
    axes[2].set_xlabel("u")
    return fig, CAPTIONS[name]


explore(spectra, name=("obrázek", list(CAPTIONS)), size=("velikost", (3, 1, 10)),
        window=("okno", ["žádné", "Hannovo"]))'''

NOISES = '''\
# Interactive picture: noises, their spectra and their slopes.
NOISE_CAPTIONS = {
    "bílý": "Každý pixel je náhodný a na sousedech nezávislý. Spektrum jednoho šumu je zase zrnitý šum, "
            "rovné je až v průměru.",
    "růžový": "Amplituda klesá jako 1/f<sup>0.5</sup>: hrubší zrno se slabými mráčky.",
    "hnědý": "Amplituda klesá jako 1/f: velké měkké skvrny. Blíž fotce, ale fotka klesá ještě rychleji.",
    "Perlinův": "Jedna oktáva, 8 × 8 buněk. Spektrum je prstenec kolem velikosti kopců, uvnitř slabší a "
                "nad ním prudký pád: šum je hladký a nic většího než kopec v něm není. Kříž s pruhy "
                "je čtvercová mřížka buněk, kterou šum skrývá jen zčásti.",
    "Voroného": "Vzdálenost k nejbližšímu bodu, jeden bod v každé z 8 × 8 buněk. Zase prstenec u velikosti "
                "buněk, nad ním ale pomalejší pokles než u Perlina, protože švy mezi buňkami jsou ostré.",
}


def coloured_noise(beta, seed, n=256):
    """White noise with its spectrum times 1/f^beta."""
    F = np.fft.fft2(np.random.default_rng(seed).standard_normal((n, n)))
    f = np.hypot(*np.meshgrid(np.fft.fftfreq(n) * n, np.fft.fftfreq(n) * n, indexing="ij"))
    return np.fft.ifft2(F / np.maximum(f, 1) ** beta).real


def perlin(seed, n=256, cells=8):
    """One octave of Perlin noise: a random direction in each corner of a cell, tiling."""
    angle = np.random.default_rng(seed).uniform(0, 2 * np.pi, (cells, cells))
    y, x = (np.indices((n, n)) + 0.5) * cells / n
    i, j = np.floor(x).astype(int), np.floor(y).astype(int)
    tx, ty = x - i, y - j

    def corner(dx, dy):
        a = angle[(j + dy) % cells, (i + dx) % cells]
        return np.cos(a) * (tx - dx) + np.sin(a) * (ty - dy)

    sx, sy = [t * t * t * (t * (t * 6 - 15) + 10) for t in (tx, ty)]
    top = corner(0, 0) + sx * (corner(1, 0) - corner(0, 0))
    bottom = corner(0, 1) + sx * (corner(1, 1) - corner(0, 1))
    return top + sy * (bottom - top)


def voronoi(seed, n=256, cells=8):
    """The distance to the nearest of the points, one in each cell, tiling."""
    points = np.random.default_rng(seed).uniform(0, 1, (cells, cells, 2))
    y, x = (np.indices((n, n)) + 0.5) * cells / n
    i, j = np.floor(x).astype(int), np.floor(y).astype(int)
    best = np.full((n, n), np.inf)
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            point = points[(j + dy) % cells, (i + dx) % cells]
            best = np.minimum(best, np.hypot(i + dx + point[..., 0] - x, j + dy + point[..., 1] - y))
    return best


NOISE_KINDS = {
    "bílý": lambda seed: coloured_noise(0.0, seed),
    "růžový": lambda seed: coloured_noise(0.5, seed),
    "hnědý": lambda seed: coloured_noise(1.0, seed),
    "Perlinův": perlin,
    "Voroného": voronoi,
}


def radial(F):
    """The mean |F| over each ring around zero frequency, and the rings' frequencies."""
    n = len(F)
    fy, fx = np.meshgrid(np.fft.fftfreq(n) * n, np.fft.fftfreq(n) * n, indexing="ij")
    ring = np.hypot(fx, fy).round().astype(int).ravel()
    mean = np.bincount(ring, np.abs(F).ravel()) / np.maximum(np.bincount(ring), 1)
    return np.arange(1, n // 2), mean[1:n // 2]


def slope(f, a):
    """The slope of log a against log f above the strongest frequency, up to 100."""
    keep = (f >= max(4, 2 * f[np.argmax(a)])) & (f <= 100)
    return np.polyfit(np.log(f[keep]), np.log(a[keep]), 1)[0]


OCTAVED = ("Perlinův", "Voroného")


def octaves_of(noise, seed, octaves, gain):
    """noise in octaves, as fBm in lesson 2: each one twice as fine and gain times as strong."""
    return sum(gain ** i * noise(100 * seed + i, cells=8 * 2 ** i) for i in range(octaves))


def octaves_caption(kind, octaves, gain):
    if octaves == 1:
        return NOISE_CAPTIONS[kind]
    word = "oktávy" if octaves < 5 else "oktáv"
    target = f"{np.log2(gain) - 1:.1f}".replace("-", "−")
    return (f"{octaves} {word} od 8 × 8 buněk, každá dvakrát jemnější, se silou {gain:g} té předchozí. Prstence se "
            f"poskládají vedle sebe a sklon se blíží log<sub>2</sub>(gain) − 1 = {target}. "
            "Hnědý šum má −1, fotka asi −1.5.")


def noises(kind, count, octaves, gain):
    pictures = []
    for seed in range(count):
        g = octaves_of(NOISE_KINDS[kind], seed, octaves, gain) if kind in OCTAVED else NOISE_KINDS[kind](seed)
        pictures.append(0.5 + 0.15 * (g - g.mean()) / g.std())
    amplitude = np.mean([np.abs(np.fft.fft2(f)) for f in pictures], axis=0)
    fig = Figure(figsize=(14, 4.4))
    axes = fig.subplots(1, 3, gridspec_kw={"width_ratios": [1, 1, 1.3]})
    title = f"{kind} šum" + (f", {octaves} oktáv{'y' if octaves < 5 else ''}, gain {gain:g}" if kind in OCTAVED and octaves > 1 else "")
    panel(axes[0], np.clip(pictures[0], 0, 1), title, vmin=0, vmax=1)
    panel(axes[1], log_magnitude(amplitude), f"log |F|, průměr přes {count}", vmin=0, vmax=1)
    f, a = radial(amplitude)
    photo_f, photo_a = radial(np.fft.fft2(PICTURES["fotka"]))
    axes[2].loglog(photo_f, photo_a / photo_a[0], color="0.7", label=f"fotka, sklon {slope(photo_f, photo_a):.2f}")
    axes[2].loglog(f, a / a.max(), color="#F58518", label=f"{kind} šum, sklon {slope(f, a):.2f}")
    axes[2].set_xlabel("frekvence f, period na obrázek")
    axes[2].set_title("průměrná amplituda po kružnicích kolem středu", fontsize=10)
    axes[2].legend(fontsize=9)
    return fig, octaves_caption(kind, octaves, gain) if kind in OCTAVED else NOISE_CAPTIONS[kind]


explore(noises, kind=("šum", list(NOISE_KINDS)), count=("průměr přes", Steps([1, 4, 16, 64])),
        octaves=("oktávy", (1, 1, 5)), gain=("gain", Steps([0.5, 0.7, 1.0])))'''

PROPERTIES = '''\
# Interactive picture: what a change of the picture does to the spectrum.
CHANGES = ["posun", "otočení", "změna měřítka", "rozmazání (konvoluce)", "násobení vlnou", "součet s vlnou",
           "jen amplituda", "jen fáze", "amplituda z A, fáze z fotky", "amplituda z fotky, fáze z A"]



def changed(f, change, amount):
    """f after the change, and what the change was, in words."""
    n = len(f)
    y, x = np.indices(f.shape)
    F = np.fft.fft2(f)
    if change == "posun":
        return np.roll(f, (2 * amount, 3 * amount), axis=(0, 1)), f"posun o ({3 * amount}, {2 * amount}) px"
    if change == "otočení":
        turned = Image.fromarray(f.astype(np.float32)).rotate(9 * amount, Image.BILINEAR)
        return np.asarray(turned, dtype=np.float64), f"otočení o {9 * amount}°"
    if change == "změna měřítka":
        a = 2 ** ((amount - 5) / 5)
        c = n / 2
        grown = Image.fromarray(f.astype(np.float32)).transform(
            (n, n), Image.AFFINE, (1 / a, 0, c - c / a, 0, 1 / a, c - c / a), Image.BILINEAR)
        return np.asarray(grown, dtype=np.float64), f"měřítko {a:.2f}"
    if change == "rozmazání (konvoluce)":
        sigma = 0.6 * amount
        fy, fx = np.fft.fftfreq(n)[:, None], np.fft.fftfreq(n)[None, :]
        H = np.exp(-2 * np.pi ** 2 * sigma ** 2 * (fx ** 2 + fy ** 2))
        return np.fft.ifft2(F * H).real, f"Gauss se σ = {sigma:.1f} px"
    if change == "násobení vlnou":
        return f * np.cos(2 * np.pi * 8 * amount * x / n), f"krát kosinus s u = {8 * amount}"
    if change == "součet s vlnou":
        return f + 0.3 * np.cos(2 * np.pi * 8 * amount * x / n), f"plus kosinus s u = {8 * amount}"
    if change == "jen amplituda":
        return np.fft.fftshift(np.fft.ifft2(np.abs(F)).real), "amplituda, fáze všude 0 (posunuto doprostřed)"
    if change == "jen fáze":
        return np.fft.ifft2(np.exp(1j * np.angle(F))).real, "fáze, amplituda všude 1"
    P = np.fft.fft2(PICTURES["fotka"])
    if change == "amplituda z A, fáze z fotky":
        return np.fft.ifft2(np.abs(F) * np.exp(1j * np.angle(P))).real, "amplituda A, fáze fotky"
    return np.fft.ifft2(np.abs(P) * np.exp(1j * np.angle(F))).real, "amplituda fotky, fáze A"


def properties(change, amount):
    f = PICTURES["písmeno A"]
    g, what = changed(f, change, amount)
    fig = Figure(figsize=(12, 5.8))
    axes = fig.subplots(2, 4)
    spectra = []
    for row, (picture, title) in enumerate(((f, "písmeno A"), (g, what))):
        F = np.fft.fft2(picture)
        spectra.append(F)
        strong = np.fft.ifftshift(log_magnitude(F)) > 0.4
        lo, hi = np.percentile(picture, [0.5, 99.5])
        panel(axes[row, 0], picture, title, vmin=lo, vmax=hi if hi > lo else lo + 1)
        panel(axes[row, 1], log_magnitude(F, thick=True), "amplituda, log |F|", vmin=0, vmax=1)
        panel(axes[row, 2], phase_picture(np.angle(F), strong), "fáze arg F, kde je vlna silná")
    F, G = spectra
    both = (np.fft.ifftshift(log_magnitude(F)) > 0.4) & (np.fft.ifftshift(log_magnitude(G)) > 0.4)
    panel(axes[1, 2 + 1], phase_picture(np.angle(G * np.conj(F)), both), "změna fáze proti A")
    axes[0, 3].axis("off")
    energy = (g ** 2).sum()
    fig.suptitle(f"Parseval: Σ|f|² = {energy:.1f}, Σ|F|² / N² = {(np.abs(np.fft.fft2(g)) ** 2).sum() / g.size:.1f}",
                 fontsize=10, y=0.02)
    return fig


explore(properties, change=("změna", CHANGES), amount=("míra", (4, 0, 10)))'''

SAMPLING = '''\
# Interactive picture: sampling and aliasing.
def zone_plate(n=512):
    y, x = np.indices((n, n)) - n // 2
    return 0.5 + 0.5 * np.cos(np.pi * (x ** 2 + y ** 2) / n)     # frequency grows with the distance


def screened_photo(n=512, pitch=4.2, angle=4):
    """The photo taken through an insect screen: dark wires every pitch pixels, turned by angle degrees."""
    y, x = np.indices((n, n)) + 0.5
    a = np.radians(angle)
    u = (x * np.cos(a) + y * np.sin(a)) / pitch
    v = (-x * np.sin(a) + y * np.cos(a)) / pitch
    wires = np.maximum(np.cos(np.pi * u) ** 16, np.cos(np.pi * v) ** 16)
    return grey_of("imgs/4/astronaut.png", n) * (1 - 0.6 * wires)


SAMPLED = {"fotka za síťkou": screened_photo(), "zónová deska": zone_plate()}


def sampling(picture, frequency, factor):
    fig = Figure(figsize=(12, 6.4))
    grid = fig.add_gridspec(2, 3, height_ratios=[1, 1.5], hspace=0.35)
    ax = fig.add_subplot(grid[0, :])
    t = np.linspace(0, 1, 2000)
    samples = np.arange(16) / 16
    alias = abs(frequency - 16 * round(frequency / 16))
    ax.plot(t, np.cos(2 * np.pi * frequency * t), color="#9a9a9a", lw=1.2, label=f"vlna, {frequency} period")
    ax.plot(samples, np.cos(2 * np.pi * frequency * samples), "o", color="#F58518", label="16 vzorků")
    if alias != frequency:
        ax.plot(t, np.cos(2 * np.pi * alias * t), "--", color="#4C78A8", label=f"vzorky vypadají jako {alias} period")
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.08), ncol=3, fontsize=9, frameon=False)
    ax.set_yticks([])

    f = SAMPLED[picture]
    n = len(f)
    fy, fx = np.fft.fftfreq(n)[:, None], np.fft.fftfreq(n)[None, :]
    sigma = factor / 2                                   # cuts what the smaller picture cannot hold
    soft = np.fft.ifft2(np.fft.fft2(f) * np.exp(-2 * np.pi ** 2 * sigma ** 2 * (fx ** 2 + fy ** 2))).real
    side = n // factor
    if picture == "zónová deska":
        panel(fig.add_subplot(grid[1, 0]), f, "zónová deska, 512 × 512", vmin=0, vmax=1)
    else:
        panel(fig.add_subplot(grid[1, 0]), f[:128, 200:328], "výřez fotky 512 × 512, pixel na pixel",
              vmin=0, vmax=1, interpolation="nearest")
    panel(fig.add_subplot(grid[1, 1]), f[::factor, ::factor], f"každý {factor}. pixel, {side} × {side}",
          vmin=0, vmax=1, interpolation="nearest")
    panel(fig.add_subplot(grid[1, 2]), soft[::factor, ::factor], f"rozmazat, pak každý {factor}. pixel",
          vmin=0, vmax=1, interpolation="nearest")
    return fig


explore(sampling, picture=("obrázek", list(SAMPLED)), frequency=("frekvence", (5, 1, 20)),
        factor=("zmenšení", [4, 2, 8]))'''

FILTERS = '''\
# Interactive picture: filters as masks on the spectrum.
FILTERS = ["dolní propust, ideální", "dolní propust, Gauss", "dolní propust, Butterworth",
           "horní propust, Gauss", "pásmová propust, Gauss"]
photo_grey = grey_of("imgs/4/astronaut.png", 512)


def mask(kind, radius, n):
    fy, fx = np.fft.fftfreq(n, 1 / n)[:, None], np.fft.fftfreq(n, 1 / n)[None, :]
    d = np.hypot(fx, fy)                                 # distance from zero frequency, in periods per picture
    if kind == "dolní propust, ideální":
        return (d <= radius).astype(float)
    if kind == "dolní propust, Gauss":
        return np.exp(-d ** 2 / (2 * radius ** 2))
    if kind == "dolní propust, Butterworth":
        return 1 / (1 + (d / radius) ** 4)
    if kind == "horní propust, Gauss":
        return 1 - np.exp(-d ** 2 / (2 * radius ** 2))
    return np.exp(-(d - radius) ** 2 / (2 * (radius / 3) ** 2))


def filters(kind, radius):
    f = photo_grey
    H = mask(kind, radius, len(f))                       # in np.fft.fft2's order, zero frequency in the corner
    F = np.fft.fft2(f)
    g = np.fft.ifft2(F * H).real
    if not kind.startswith("dolní"):
        g = g + 0.5                                      # detail around grey
    fig = Figure(figsize=(15, 4.1))
    axes = fig.subplots(1, 4)
    panel(axes[0], np.fft.fftshift(H), "maska H", vmin=0, vmax=1)
    panel(axes[1], log_magnitude(F * H) * (np.fft.fftshift(H) > 1e-3), "spektrum krát H", vmin=0, vmax=1)
    panel(axes[2], g, "výsledek", vmin=0, vmax=1)
    panel(axes[3], g[150:300, 180:330], "výřez", vmin=0, vmax=1, interpolation="nearest")
    return fig


explore(filters, kind=("filtr", FILTERS), radius=("poloměr", (30, 2, 120)))'''


def answer(snippet, lang="python"):
    """A solution block's code fence."""
    return f"```{lang}\n{snippet}\n```"


# --- Title --------------------------------------------------------------------
md(r"""
# Lekce 4: Frekvenční oblast

Na konci lekce budete mít filtr, který rozmazanou fotku zaostří, i auto rozmazané pohybem fotoaparátu. Rozmazání se nedá vrátit pixel po pixelu, ve spektru obrázku je to ale obyčejné násobení, a to se vrátit dá. Nejdřív si na interaktivních obrázcích ukážete, co spektrum je a jak ho číst. Pak fotku přes frekvence rozmažete a zaostříte.

Lekce 4 navazuje na lekci 3 ve stejné vyučovací hodině: Gaussovo rozmazání z lekce 3 tu uděláte podruhé, ve frekvencích. Do Krity se filtr dostane doma. Nepovinné jsou sekce o vzorkování a o Fourierově transformaci v kernelu.

Spusťte obě buňky. První otevře v Sáře nový dokument s plátnem 512 × 512 a fotky jako vrstvy. Druhá připraví interaktivní obrázky.

<details><summary>📖 K čemu jsou fotky a schovaný kód</summary>

Fotka `astronaut_blur.png` je ostrá fotka `astronaut.png` rozmazaná Gaussem a `car_blur.png` je rozmazaná fotka aut na silnici, ve které nejde přečíst značka předního auta. Cílem je přečíst ji zase. Interaktivní obrázky mají kód schovaný: stačí buňku spustit a hýbat nabídkami a posuvníky nad obrázkem. Kdo chce vědět, jak se kreslí, buňku si rozbalí.
</details>
""")

code("""
import sys
sys.path.insert(0, "lib")            # sara.py and its helpers live in lib/
import numpy as np
import sara

doc, layer, pixels = sara.init(width=512, height=512)   # a canvas the size of the photos
photo = doc.import_image("imgs/4/astronaut.png")        # a layer called "astronaut"
blurry = doc.import_image("imgs/4/astronaut_blur.png")  # a layer called "astronaut_blur"
car = doc.import_image("imgs/4/car.png")                # a layer called "car"
car_blurry = doc.import_image("imgs/4/car_blur.png")    # a layer called "car_blur"
""")

code(TOOLS, hidden=True)

md(r"""
<details><summary>📖 Nové funkce v této lekci</summary>

**Sára v Pythonu**

| Volání | Co dělá | Sekce |
|---|---|---|
| `sara.init(width=512, height=512)` | jako `sara.init()`, jen s plátnem dané šířky a výšky | úvod |

**Kernel v buňce `%%gmacs`**

| Zápis | Co dělá | Sekce |
|---|---|---|
| `vec2` jako komplexní číslo | reálná část v `x`, imaginární v `y` | 7 |
| `log(x)`, `ceil(x)` | přirozený logaritmus a zaokrouhlení nahoru | 3, 7 |

**NumPy**

| Volání | Co dělá | Sekce |
|---|---|---|
| `np.fft.fft2(a)`, `np.fft.ifft2(F)` | dvourozměrná Fourierova transformace a zpětná transformace | 1, 3 |
| `np.fft.fftshift(F)` | přesune nulovou frekvenci doprostřed pole | 1 |
| `np.fft.ifftshift(a)` | opak `fftshift`, přesune střed pole do levého horního rohu | 3 |
| `np.abs(F)`, `F.real`, `np.conj(F)` | absolutní hodnota, reálná část a komplexně sdružené číslo, po prvcích | 1, 3, 4 |
| `np.log1p(x)` | $\ln(1 + x)$ po prvcích | 1 |
| `1j` | imaginární jednotka | 7 |
| `np.fft.fftfreq(n)` | frekvence `n` koeficientů v pořadí, v jakém je vrací `np.fft.fft2` | 2, 3 |

</details>
""")

md(r"""
## Cíl lekce
""")

code(GOAL, hidden=True)

# --- Brainstorming --------------------------------------------------------------
md(r"""
## Jak byste to udělali?

V cíli zvolte `Deblur`: rozmazaná fotka je zase ostrá a značka auta "PGA 321" čitelná. Jak byste rozmazanou fotku zaostřili, když víte, čím byla rozmazaná?

<details><summary>💭 Nápady</summary>

Dobrý nápad splní tři věci: vrátí rozmazání, ne jen zdůrazní hrany, nezesílí šum, který fotka má, a zvládne rozmazání jakékoli velikosti.

<details><summary>Zostřující maska nebo zostřující jádro</summary>

Konvoluce z lekce 3, třeba fotka plus rozdíl mezi fotkou a jejím rozmazáním. Hrany jsou ostřejší, jenže rozmazání se tím nevrací: co rozmazání smazalo, zůstane smazané a kolem hran vznikají světlé lemy. Hodí se na fotku, která je mírně měkká, ne na fotku, o které víme, čím byla rozmazaná.

@img(idea_unsharp.png, 780, Rozmazaná fotka, ta samá fotka po zostřující masce a ostrá fotka)

</details>

<details><summary>Soustava rovnic</summary>

Každý pixel rozmazané fotky je vážený součet pixelů ostré, takže ostrou fotku dá řešení soustavy rovnic. Má ale tolik neznámých, kolik má fotka pixelů, v našem případě 262 144, a matice soustavy by měla 262 144 řádků a sloupců. Přímo to nejde. Ukáže se ale, že ve spektru se soustava rozpadne na samostatné rovnice, jednu na frekvenci, a každá se vyřeší dělením. Sekce 3 a 4.

</details>

<details><summary>Vydělit spektrum fotky spektrem rozmazání</summary>

Přesně tak, sekce 4. Naivně to ale nestačí: fotka má šum a dělení zesílí šum na frekvencích, které rozmazání skoro smazalo. Vyjde šum místo fotky. Opraví to Wienerův filtr.

@img(idea_inverse.png, 780, Rozmazaná fotka, výsledek dělení spektra spektrem rozmazání, což je jen šum, a ostrá fotka)

</details>

<details><summary>Opakovaně rozmazání odhadovat a odečítat</summary>

Iterativní dekonvoluce, třeba Richardson-Lucy, začne s rozmazanou fotkou a po desítkách kroků dá velmi dobrý výsledek. Je ale pomalá, každý krok je jedno rozmazání celé fotky. Wiener je jeden krok.

</details>

<details><summary>Neuronová síť</summary>

Funguje i bez znalosti rozmazání, ale potřebuje natrénovat na mnoha fotkách a detaily, které rozmazání smazalo, si domýšlí. Tady je nepoužijeme.

</details>

</details>
""")

# --- 1. A picture as a sum of waves ---------------------------------------------
md(r"""
## 1. Obrázek jako součet vln

Rozmazání je pro každý pixel vážený součet jeho okolí a takový součet se těžko vrací. Potřebujeme zápis obrázku, ve kterém je rozmazání jednoduché. Takový zápis je součet **vln**, obrázků s průběhem kosinu. Vlna má **frekvenci** $(u, v)$: na šířku obrázku se do ní vejde $u$ period a na výšku $v$ period. Kromě frekvence má **amplitudu**, jak je silná, a **fázi**, o kolik je posunutá. **Fourierova transformace** k obrázku najde právě ty vlny, ze kterých se skládá. Je to tatáž informace, jen jinak zapsaná: převod nic neztratí a zpětná transformace vrátí původní obrázek přesně.

Obrázek níže skládá fotku z několika jejích vln, rozdělených podle frekvence do tří pásem: **nízké** (modře), **střední** (oranžově) a **vysoké** (zeleně). Z každého pásma se berou jen ty nejsilnější. Posouvejte posuvník `vln v pásmu` doprava a sledujte, co které pásmo do součtu přidá a kde jeho vlny leží ve spektru vlevo.

<details><summary>📖 Co v obrázku ukazují rozlišení a pásma</summary>

Pásma jsou dělená podle vzdálenosti od středu spektra: nízké do 6 period na obrázek, střední do 24. Obrázek začíná v rozlišení 64 × 64. Spektrum má stejně koeficientů jako obrázek pixelů, takže je vidět celé a každá vlna v něm je jeden čtvereček. Vysoké vlny jsou pruhy široké pixel nebo dva, jemnější obrázek neunese. Na konci posuvníku jsou všechny vlny a součet je původní obrázek. V nabídce `rozlišení` je i 256 × 256, kde je vln šestnáctkrát víc a ve spektru je vidět jen jeho střed. První vybrané vlny bývají svislé nebo vodorovné pruhy. Patří ke kříži ve spektru, o kterém je otázka v sekci 2.
</details>
""")

code(COMPOSE, hidden=True)

md(r"""
Nízké vlny nesou velké plochy a celkový jas, střední tvary, vysoké hrany a detaily. V rozlišení 256 × 256 je fotka čitelná s pěti sty vlnami ve středním a vysokém pásmu, asi se třemi procenty všech vln. Podobný princip má ztrátová komprese: JPEG ukládá vysoké frekvence hruběji, protože je oko vidí nejméně.

<details><summary>📖 Jak transformace vlny najde</summary>

Pro každou frekvenci $(u, v)$ obrázek vynásobí vlnou té frekvence, pixel po pixelu, a všechno sečte. Je to skalární součin obrázku s vlnou: čím víc se obrázek vlně podobá, tím větší součet. Pro obrázek $f$ o straně $N$ pixelů:

$$F(u, v) = \sum_{x=0}^{N-1} \sum_{y=0}^{N-1} f(x, y)\, e^{-2\pi i\,(ux + vy)/N}$$

Podle Eulerova vzorce je $e^{-i\varphi} = \cos\varphi - i \sin\varphi$, takže suma jsou dva součty najednou, s kosinem a se sinem téže frekvence. Kosinus sám by vlnu posunutou o čtvrt periody nenašel, jejich součin má součet nula, a tu najde sinus. Oba součty dají komplexní číslo $F(u, v)$. Jeho absolutní hodnota $|F|$ je amplituda vlny, jeho úhel $\arg F$ je její fáze.

@img(dot_product.png, 900, Malá fotka vynásobená kosinem a minus sinem frekvence 2 a 1, oba součiny pixel po pixelu, jejich součty jako reálná a imaginární část F a šipka komplexního čísla F s amplitudou a fází)

</details>

Obrázek $f(x, y)$, hodnoty pixelů, je **prostorová oblast**. Komplexní čísla $F(u, v)$ jsou **frekvenční oblast**. Obrázek amplitud $|F|$ pro všechny frekvence je **spektrum**.

Kernel níže nakreslí do Sáry jednu vlnu. Posuvníky `u` a `v` mění frekvenci, `phase` fázi.
""")

code(WAVE)

md(r"""
Vlna z kernelu je ve spektru jeden bod $(u, v)$ s komplexní hodnotou $c = F(u, v)$, a k němu dvojče v $(-u, -v)$ s hodnotou komplexně sdruženou. Obrázek pod touto buňkou se překreslí, když pohnete posuvníky kernelu: vlevo je vektor $(u, v)$ v rovině spektra, uprostřed $c$ v komplexní rovině a vpravo řez vlnou kolmo na pruhy.

<details><summary>📖 Jak z bodu spektra přečíst vlnu</summary>

Pomůže známá vlna v jednom rozměru, $a \cos(f x + o)$, s frekvencí $f$, amplitudou $a$ a posunem $o$. Ve 2D je to

$$a \cos\left(\frac{2\pi}{N}(u x + v y) + o\right), \qquad c = \frac{N^2}{2}\, a\, e^{i o}$$

a každé číslo z 1D má ve spektru své místo:

| Odkud | Veličina | V $a \cos(f x + o)$ | Co říká o vlně |
|---|---|---|---|
| poloha $(u, v)$, délka vektoru $\sqrt{u^2 + v^2}$ | frekvence | $f = \frac{2\pi}{N}\sqrt{u^2 + v^2}$ | kolik period se vejde do obrazu (hustota pruhů) |
| poloha $(u, v)$, směr vektoru $\operatorname{atan2}(v, u)$ | orientace | směr osy $x$ | kterým směrem vlna kmitá, pruhy jsou na ni kolmé |
| hodnota $c$, velikost $\lvert c \rvert$ | amplituda | $a$ | jak silná (kontrastní) vlna je |
| hodnota $c$, úhel $\arg c$ | fáze | $o$ | o kolik je vlna posunutá vůči počátku (levému hornímu pixelu) |

V 1D má vlna jen jeden směr, osu $x$. Ve 2D může kmitat kterýmkoli směrem, a ten nese druhé číslo polohy. Vlna z kernelu má $a = 0.5$, proto je v obrázku $\lvert c \rvert / N^2 = 0.25$. Vzdálenost dvou vrcholů v řezu je vlnová délka, $512 / \sqrt{u^2 + v^2}$ pixelů, a fáze posune první vrchol od počátku.

**Součet dvou vln.** Transformace je lineární, a tak součet dvou vln se stejným $(u, v)$ je zase jedna vlna té frekvence a její $c$ je součet obou $c$, jako sčítání šipek. Se stejnou fází se amplitudy sečtou, s fází posunutou o 180° se vlny vyruší. Vlny s blízkými frekvencemi dají **rázy**, $\cos a + \cos b = 2 \cos\frac{a + b}{2} \cos\frac{a - b}{2}$: rychlou vlnu, jejíž síla pomalu kolísá. V obrázku je to moiré, v sekci 2 ho ukáže volba `dvě blízké kosinusovky`.
</details>
""")

code(UV, hidden=True)

md(r"""
Pomocné funkce obsahují převody z lekce o barevných prostorech, `lightness`, která z obrázku spočítá světlost OKLab L, a `rgba`, která z šedého nebo barevného pole udělá neprůhledný obrázek. Buňku stačí spustit.
""")

code(HELPERS_NP)

md(r"""
NumPy spočítá transformaci funkcí `np.fft.fft2` algoritmem FFT (*fast Fourier transform*). Vrátí pole komplexních čísel stejného tvaru jako obrázek, ale v nezvyklém pořadí: nulová frekvence je v levém horním rohu a záporné frekvence jsou na konci pole, index $N - 1$ je frekvence $-1$. `np.fft.fftshift` prohodí kvadranty, takže nulová frekvence je uprostřed a frekvence rostou od středu ke krajům:

@img(fftshift.png, 900, Pořadí koeficientů z np.fft.fft2 s nulovou frekvencí v rohu a po np.fft.fftshift s nulovou frekvencí uprostřed, na schématu a na spektru fotky)

Velikosti koeficientů se liší o mnoho řádů. Koeficient nulové frekvence je součet všech pixelů, koeficienty jemných detailů bývají tisíckrát menší. Spektrum se proto kreslí v logaritmu, $\ln(1 + |F|)$. Jednička uvnitř drží nulu na nule, $\ln(1 + 0) = 0$, a logaritmus nuly by byl minus nekonečno.

### 🎯 Úkol 1: spektrum

Napište funkci `spectrum(F)`, která z pole komplexních koeficientů `F` z `np.fft.fft2` udělá šedý obrázek spektra, který jde ukázat v Sáře:

$$\text{jas} = \frac{\ln\bigl(1 + |F|\bigr)}{\max \ln\bigl(1 + |F|\bigr)}$$

s nulovou frekvencí uprostřed. Buňka pod funkcí ji vyzkouší na vrstvě `Wave` z kernelu výše. Vlna je šedá, takže stačí její červený kanál.

<details><summary>💡 Nápověda</summary>

1. `np.fft.fftshift(F)` dá nulovou frekvenci doprostřed.
2. `np.abs` vezme z každého komplexního čísla jeho velikost, `np.log1p` spočítá $\ln(1 + x)$.
3. Vydělte pole jeho největší hodnotou, `m.max()`, a `rgba` z něj udělá obrázek. Mezivýsledek si uložte do proměnné, třeba `m`.
</details>

<details><summary>🔑 Řešení</summary>

""" + answer(SOLUTION_SPECTRUM) + r"""
</details>
""")

code(SPECTRUM_GIVEN + "\n\n\n" + WAVE_SPECTRUM, solve=[(SPECTRUM_GIVEN, SOLUTION_SPECTRUM)])

md(r"""
Spektrum vlny jsou tři světlé pixely, v Sáře si střed vrstvy `Wave spectrum` přibližte. Prostřední je nulová frekvence, průměrný jas vlny, a dva další leží souměrně kolem středu, $u$ pixelů vodorovně a $v$ svisle. Posuňte posuvníky `u` a `v`, spusťte buňku znovu a body se posunou. Posuvník `phase` vlnu posune, ale spektrum nezmění.

<details><summary>❓ Otázka: proč má vlna ve spektru dva body?</summary>

Vlna má jednu frekvenci $(u, v)$. Proč má spektrum dva body, druhý v $(-u, -v)$?

<details><summary>🔑 Odpověď</summary>

Kosinus je součet dvou komplexních vln s opačnou frekvencí, $\cos\varphi = \frac{1}{2}\left(e^{i\varphi} + e^{-i\varphi}\right)$. Totéž platí pro každý reálný obrázek, viz Souměrnost spektra v sekci 2. Fázi `phase` nese úhel koeficientů, ne jejich velikost.
</details>

</details>

Teď spektrum fotky, ze světlosti:
""")

code("""
L = lightness(photo.read())
doc.new_layer("Spectrum", spectrum(np.fft.fft2(L))).show()
""")

md(r"""
Spektrum je komplexní a kreslit se dá po částech. Obrázek níže ukazuje všechny vedle sebe, vlevo nahoře je vždy obrázek, ze kterého spektrum vzniklo. Při posunu 0 má kosinusovka spektrum jen reálné a sinusovka kromě DC složky jen imaginární. Posuvník `posun` posune obrázek doprava a reálná a imaginární část se přelévají jedna do druhé. U fotky jsou reálná i imaginární část změť znamének a čitelná je jen amplituda. Proto se jako spektrum obvykle kreslí amplituda.

<details><summary>📖 Co jednotlivé části spektra znamenají</summary>

- **Reálná část** $\mathrm{Re}\,F$ je skalární součin obrázku s kosinem, **imaginární** $\mathrm{Im}\,F$ se sinem se znaménkem minus. Červená je kladná, modrá záporná, v logaritmu se znaménkem.
- **Obě části dohromady:** jas je amplituda, odstín poměr obou částí. Purpurová je podíl reálné části na energii vlny, $\mathrm{Re}^2 / |F|^2$, zelená podíl imaginární, $\mathrm{Im}^2 / |F|^2$. Obě barvy jsou stejně světlé a smíchané napůl dají šedou. Purpurový bod je vlna typu kosinus, zelený typu sinus, šedý obojí stejně, tedy fáze 45°, 135° a tak dál. Znaménko se v barvě ztratí, to nese fáze.
- **Amplituda** $|F| = \sqrt{\mathrm{Re}^2 + \mathrm{Im}^2}$ je délka šipky z obrázku se skalárním součinem, **fáze** $\arg F$ její úhel.

DC složka je průměrný jas a je vždy reálná. Reálná část je souměrná podle středu, imaginární má na protějších bodech opačné znaménko.
</details>
""")

code(PARTS, hidden=True)

# --- 2. Reading a spectrum ---------------------------------------------------------
md(r"""
## 2. Jak číst spektrum

- **Střed** je nulová frekvence, **DC složka** $F(0, 0)$: součet všech pixelů, tedy průměrný jas krát počet pixelů.
- **Blízko středu** jsou nízké frekvence, velké plochy a celkový tvar. **Daleko od středu** jsou vysoké, hrany, detaily a šum.
- **Směr:** pruhy a hrany dají ve spektru body nebo čáru **kolmo** na sebe. Svislá hrana se mění podél $x$, a tak dá vodorovnou čáru.
- **Souměrnost:** spektrum je souměrné podle středu a jedna kosinusovka dá dva body.

Obrázek níže ukazuje dvojice obrázek a spektrum. Vyberte obrázek v nabídce a posuvníkem `velikost` ho zužujte a rozšiřujte. Konstanta, bod, hrana a fotky žádnou velikost nemají a posuvník je nemění. Graf vpravo je vodorovný řez spektrem přes střed, v logaritmu. Pod obrázkem je vysvětlení dvojice.
""")

code(SPECTRA, hidden=True)

md(r"""
<details><summary>❓ Otázka: odkud se vzal kříž přes střed?</summary>

Vyberte fotku. Spektrum má přes střed světlou vodorovnou a svislou čáru, i když fotka žádné takové hrany nemá. Odkud se vzaly, a proč s Hannovým oknem zmizí?

<details><summary>🔑 Odpověď</summary>

Transformace počítá s obrázkem, jako by se opakoval dokola jako dlaždice: za pravým okrajem pokračuje levý, pod dolním horní. Okraje fotky na sebe nenavazují, a kde se potkají, vznikne skok, svislá hrana po celé výšce a vodorovná po celé šířce. Ty dají ve spektru čáry kolmo na ně. Hannovo okno fotku k okrajům plynule ztlumí k nule, dlaždice pak na sebe navazují a skok zmizí.
</details>

</details>

<details><summary>📖 Rozsah a tvar spektra</summary>

Obrázek o $W \times H$ pixelech má spektrum o $W \times H$ koeficientech: stejně čísel ve stejném obdélníku. Proto převod nic neztratí a nic nepřidá. Nejde ale o přiřazení jedna k jedné, koeficient na nějakém místě nepatří pixelu na stejném místě. Každý koeficient je součet přes všechny pixely a každý pixel je součet všech vln.

- **Nejnižší** nenulová frekvence je jedna perioda na celý obrázek, $u = 1$. Pomalejší vlna by na dlaždici nenavazovala.
- **Nejvyšší** je $W / 2$ period na šířku a $H / 2$ na výšku, sousední pixely střídavě tmavé a světlé. To je Nyquistova mez ze sekce 6. Indexy proto jdou od $-W / 2$ do $W / 2 - 1$.

Pásma v sekci 1 a filtry v sekci 3 měří vzdálenost od středu, kruhem, ale spektrum je obdélník. Kruh až po Nyquistovu mez se do spektra vejde celý. Rohy za ním jsou šikmé vlny, které jsou ve vodorovném i svislém směru blízko meze.

U obdélníkového obrázku záleží na jednotkách. Index $u$ počítá periody na šířku, $v$ na výšku, a kruh stejné hustoty pruhů je v indexech elipsa. Přepočet na **periody na pixel**, $u / W$ a $v / H$, dělá `np.fft.fftfreq`. V těchto jednotkách jde každé spektrum od $-0.5$ do $0.5$ v obou směrech a kruh je kruh. Proto masky filtrů v této lekci počítají s `np.fft.fftfreq`, ne s indexy, a fungují na obrázku jakéhokoli tvaru.

@img(spectrum_shape.png, 900, Fotka 512 krát 256 pixelů, její spektrum jako obdélník 512 krát 256 koeficientů s elipsami stejné hustoty pruhů 0.25 a 0.5 periody na pixel, a totéž spektrum v periodách na pixel jako čtverec od minus 0.5 do 0.5, kde jsou elipsy kruhy)

</details>

<details><summary>📖 Souměrnost spektra</summary>

Obrázek má reálné pixely, a proto jeho spektrum splňuje

$$F(-u, -v) = \overline{F(u, v)}$$

Bod a jeho protějšek přes střed mají stejnou amplitudu a opačnou fázi. Důvod je v odpovědi na otázku v sekci 1: reálná vlna je součet dvou komplexních vln s opačnou frekvencí a jejich imaginární části se vyruší, jen když jsou oba koeficienty komplexně sdružené. Každý pár bodů je tak jedna reálná vlna a druhá polovina spektra nenese nic nového.

Souměrnost je **středová**, ne osová. Protějšek bodu $(u, v)$ je $(-u, -v)$, ne $(-u, v)$. Šikmé pruhy proto dají body v protilehlých kvadrantech.

| Obrázek | Spektrum |
|---|---|
| reálný, každý obrázek v lekci | protějšky komplexně sdružené |
| sudý, $f(-x, -y) = f(x, y)$ | reálné, imaginární část je nula |
| lichý, $f(-x, -y) = -f(x, y)$ | čistě imaginární |
| souměrný zleva doprava | amplituda souměrná zleva doprava |

Kosinusovka s fází 0 je sudá, a proto má spektrum jen reálné. Sinusovka je lichá kolem šedé, a tak je její spektrum imaginární všude kromě DC složky. Posun sudost rozbije, sdružená souměrnost ale zůstane.

- Některé body jsou protějškem samy sobě: DC složka, a u sudého $N$ i frekvence $N/2$, protože $-N/2$ je v DFT tentýž index. Jejich hodnota je proto reálná.
- Po `fftshift` je nulová frekvence na indexu $N/2$ a první řádek je frekvence $-N/2$. Jeho protějšek $+N/2$ je tentýž řádek, a nakreslené spektrum je proto souměrné až na první řádek a první sloupec.
- **Polovina spektra stačí.** `np.fft.rfft2` počítá jen polovinu spektra, zhruba za polovinu času a paměti, a `np.fft.irfft2` z ní obrázek vrátí.
- **Maska musí souměrnost zachovat**, $H(-u, -v) = \overline{H(u, v)}$, jinak zpětná transformace vyjde komplexní. Gaussova i kruhová maska ji mají samy. Vrubový filtr z bonusových úkolů musí vynulovat oba body páru.

</details>

<details><summary>📖 Vlastnosti transformace</summary>

| Vlastnost | Obrázek | Spektrum |
|---|---|---|
| linearita | $a f + b g$ | $a F + b G$ |
| posun | $f(x - x_0, y - y_0)$ | $F \cdot e^{-2\pi i (u x_0 + v y_0)/N}$: amplituda stejná, mění se jen fáze |
| otočení | o úhel $\alpha$ | spektrum se otočí přibližně o tentýž úhel, a ve spektru přibude neotočený kříž z okrajů |
| změna měřítka | $f(ax, ay)$ | přibližně $\frac{1}{a^2} F(u / a, v / a)$: co se v obrázku zúží, ve spektru se roztáhne |
| derivace | $\partial f / \partial x$ | $\frac{2\pi i u}{N} F$: násobení frekvencí, tedy horní propust. Proto derivace a Sobel z lekce 3 zesilují šum |
| konvoluce | $f * g$ | $F \cdot G$ |
| násobení | $f \cdot g$ | $\frac{1}{N^2}\, F * G$, konvoluce spekter |
| oddělitelnost | $f(x, y) = g(x)\, h(y)$ | $F(u, v) = G(u)\, H(v)$. 2D transformace je 1D transformace po řádcích a pak po sloupcích |
| Parsevalova rovnost | $\sum \lvert f \rvert^2$ | $\frac{1}{N^2} \sum \lvert F \rvert^2$, energie se zachová |

Obrázek níže změní písmeno A a ukáže, co se stane se spektrem. Horní řádek je původní A, dolní změněné. Ve sloupci fáze je úhel vyjádřený barvou, šedé jsou slabé vlny, na jejichž fázi nezáleží. Poslední sloupec je rozdíl fáze změněného a původního A, tmavá barva znamená beze změny. Pod obrázkem je Parsevalova rovnost pro změněný obrázek.
</details>
""")

code(PROPERTIES, hidden=True)

md(r"""
Co si z obrázku odnést:

- **Posun** amplitudu nezmění vůbec, jen fázi, a to úhlem, který s frekvencí rovnoměrně roste: rozdíl fází jsou rovné pruhy.
- **Konvoluce je ve spektru násobení**, nejdůležitější vlastnost lekce. Rozmazání vynásobí spektrum Gaussem, který od středu klesá, a vysoké frekvence ztlumí. Stojí na ní sekce 3 a 4.
- **Fáze nese tvar.** Obrázek s amplitudou fotky a fází písmene A vypadá jako A, a obráceně. Fáze říká, kde jsou hrany, amplituda hlavně kolik čeho v obrázku je.

<details><summary>📖 Proč spektra fotek vypadají skoro stejně a co z nich vybočuje</summary>

Spektrum skoro každé fotky je stejná rozmazaná hvězda: světlý střed, který plynule tmavne ke krajům. Čím je detail menší, tím je jeho vlna slabší, a v logaritmu to dává stejný hladký kopec. Spektra v obrázku mají jas roztažený tak, aby byly vidět i slabé části.

@img(spectrum_anatomy.png, 900, Lenna a její spektrum s popsanými částmi A až E, totéž spektrum s Hannovým oknem, spektra fotky astronautky a cihel s oknem a graf průměrné amplitudy podle frekvence, kde fotky klesají skoro stejně a cihly mají hrb)

Svět má strukturu ve všech velikostech najednou. Fotka obsahuje velké plochy (nebe, zeď), menší tvary (obličej, okno) i jemné detaily (vlasy, textura), a čím je detail menší, tím je jeho vlna slabší. Amplituda proto klesá s frekvencí zhruba stejně u každé fotky, u obrázků v této lekci zhruba jako $1 / f^{1.5}$. Na amplitudě se fotky liší jen málo. Liší se fází, která říká, kde přesně hrany leží.

| Část | Co ji dělá |
|---|---|
| **A** světlý střed | DC složka a nízké frekvence: průměrný jas a velké plochy, nejsilnější vlny fotky |
| **B** kříž přes střed | okraje dlaždice: levý okraj nenavazuje na pravý a horní na dolní. S fotkou samotnou nesouvisí a okno ho odstraní |
| **C** paprsek ze středu | dlouhá rovná hrana ve fotce. Paprsek leží kolmo na ni, u Lenny jsou to šikmé hrany klobouku a vlasů |
| **D** dohasínání od středu | čím jemnější detail, tím slabší vlna. Tento sklon mají skoro všechny fotky stejný |
| **E** tmavý okraj | nejvyšší frekvence, kde už zbyl jen šum snímače a zaokrouhlení do osmi bitů: rovné dno bez struktury |
| **F** body a vějíře | opakovaný vzor, třeba cihly, látka nebo plot. Rozteč bodů je převrácená perioda vzoru |

Hvězdu tedy čtěte podle toho, co z ní *vybočuje*: paprsek znamená výraznou hranu, body opakovaný vzor, menší hvězda rozmazanou fotku (D klesá rychleji) a zrnitý okraj šum (E je výš).
</details>

<details><summary>❓ Otázka: co se změní ve spektru rozmazané fotky?</summary>

Rozmazaná fotka `astronaut_blur` má spektrum menší než `astronaut`. Která část hvězdy se změnila a proč?

<details><summary>🔑 Odpověď</summary>

Změnila se část D. Rozmazání vynásobí spektrum Gaussem, který k vysokým frekvencím klesá k nule, takže hvězda dohasíná dřív a tmavý okraj E začíná blíž ke středu. Střed A zůstal, průměrný jas a velké plochy rozmazání nemění.
</details>

</details>

<details><summary>📖 Spektrum šumu</summary>

**Bílý šum** je obrázek, ve kterém je každý pixel náhodný a na sousedech nezávislý. V průměru má všechny frekvence stejně silné, a jméno má po bílém světle, které také obsahuje všechny barvy. Spektrum jednoho konkrétního šumu ale rovné není. Každý koeficient je zase náhodné číslo: amplituda kolísá kolem společného průměru a fáze je úplně náhodná. Spektrum bílého šumu tak vypadá jako další bílý šum, zrnitá plocha bez středu, kříže i paprsků. Vybočuje jen DC složka uprostřed. Rovnou plochu ukáže teprve průměr, buď přes mnoho různých šumů, posuvník `průměr přes`, nebo přes kružnice kolem středu, graf vpravo.

Šum dostane „barvu“, když se jeho spektrum vynásobí maskou $1 / f^\beta$, kde $f$ je vzdálenost od středu. Tak vznikl růžový a hnědý šum v obrázku pod touto částí. V nabídce je i Voroného šum z lekce 2 a Perlinův šum, gradientní šum. Graf má obě osy v logaritmu, a $1 / f^\beta$ je v něm přímka se sklonem $-\beta$. Šedá čára je pro srovnání fotka astronautky.

| Obraz | Průměrná amplituda | Sklon v grafu | Jak vypadá |
|---|---|---|---|
| bílý šum | stejná na všech frekvencích | $0$ | zrno bez struktury |
| růžový šum | $1 / f^{0.5}$ | $-0.5$ | hrubší zrno se slabými mráčky |
| hnědý šum | $1 / f$ | $-1$ | velké měkké skvrny, blíž fotce |
| fotky v lekci | zhruba $1 / f^{1.5}$ | zhruba $-1.5$ | hvězda z předchozí části |
| Perlinův šum, jedna oktáva | hrb u velikosti kopců, nad ním zhruba $1 / f^5$ | žádná přímka | hladké kopce jedné velikosti |
| Perlinův nebo Voroného šum, pět oktáv | $1 / f^{\,1 - \log_2 \text{gain}}$ | $\log_2(\text{gain}) - 1$ | kopce všech velikostí, jako terén |
| Voroného šum | hrb u velikosti buněk, nad ním zhruba $1 / f^{2.5}$ | žádná přímka | buňky s ostrými švy |

Perlinův a Voroného šum mají jednu velikost útvarů a jejich spektrum je proto **prstenec**: slabé uvnitř, kde by byly útvary větší, a nad prstencem klesá. Voroného šum má na švech mezi buňkami zlom, a zlom drží vysoké frekvence déle.

Násobení bílého šumu maskou $1 / f^\beta$ se říká **spektrální syntéza** a dělají se tak terény i mraky. Fraktální šum z lekce 2 dojde k podobnému výsledku jinou cestou, sčítá oktávy, prstence šumu jedné velikosti, a ty se poskládají vedle sebe do přímky. Sklon přímky ale není $\log_2 \text{gain}$, je o jedničku strmější, protože každá další oktáva má prstenec dvakrát větší a dvakrát širší, se čtyřikrát víc koeficienty, a její energie se mezi ně rozdělí:

$$\log_2(\text{gain}) - 1$$

S `gain` 0.5 z lekce 2 je to $-2$: terén je hladší než hnědý šum i než fotka. Sklon fotek, zhruba $-1.5$, dá `gain` asi 0.7. Vyzkoušejte to posuvníky `oktávy` a `gain` u Perlinova a Voroného šumu v obrázku níže.
</details>
""")

code(NOISES, hidden=True)

md(r"""
Odtud je vidět i část E hvězdy: šum snímače a zaokrouhlení do osmi bitů jsou skoro bílý šum, ve spektru rovné dno, a kde fotka klesne pod ně, zbyde jen šum. Proto Wienerův filtr v sekci 4 frekvence pod úrovní šumu nezesiluje: z fotky v nich nic nezbylo.
""")

# --- 5. Filtering in frequency ------------------------------------------------
md(r"""
## 3. Filtrování ve frekvencích

Ze sekce 2 víte, že konvoluce obrázku s jádrem je ve spektru násobení (**věta o konvoluci**), koeficient po koeficientu:

$$\mathcal{F}\{f * g\} = \mathcal{F}\{f\} \cdot \mathcal{F}\{g\}$$

Spektrum Gaussova jádra se směrodatnou odchylkou $\sigma$ pixelů je opět Gauss, tím užší, čím je jádro širší:

$$H(f_x, f_y) = e^{-2\pi^2 \sigma^2 (f_x^2 + f_y^2)}$$

Je to tentýž Gauss jako dvouprůchodové rozmazání z lekce 3, jen místo součtu okolí se tu násobí spektrum (věta o konvoluci).

$f_x$ a $f_y$ jsou frekvence v periodách na pixel, $u / N$ a $v / N$, od $-0.5$ do $0.5$. $H$ je u nulové frekvence 1 a k vysokým frekvencím klesá k nule. Rozmazání tedy ztlumí jemné detaily a velké plochy nechá, je to **dolní propust** (*low pass*).

@img(convolution.png, 900, Nahoře konvoluce fotky s Gaussovým jádrem, dole táž operace ve spektru jako násobení spektra fotky spektrem jádra)

Rozmazání je jeden z filtrů, které spektrum násobí maskou $H$. Postup je vždy stejný: transformace obrázku, násobení maskou, zpětná transformace a reálná část. Obrázek níže zkouší několik masek: dolní propust nechá nízké frekvence a výsledek je rozmazaný, horní propust (*high pass*) nechá jen hrany a detaily, pásmová (*band pass*) jen prstenec frekvencí.

<details><summary>📖 Ideální maska a vlnky kolem hran</summary>

**Ideální** dolní propust, uvnitř kruhu 1 a venku 0, udělá kolem hran vlnky (*ringing*). Ostrý okraj masky je v obrázku funkce sinc, jako obdélník v sekci 2. Proto se používají hladké masky, Gaussova nebo Butterworthova.

Maska musí mít nulovou frekvenci tam, kde ji má spektrum. Obrázek masku počítá rovnou s frekvencemi z `np.fft.fftfreq`, ve stejném pořadí jako spektrum, a jen ji kreslí se středem uprostřed. Masku nakreslenou se středem uprostřed by před násobením vrátil do pořadí spektra `np.fft.ifftshift`.
</details>
""")

code(FILTERS, hidden=True)

md(r"""
Kernel níže rozmaže fotku přímo, váženým součtem okolí v lineárním RGB, jak znáte z lekce 3. Je to jen v jednom průchodu místo dvou, protože oddělitelnost tu nepotřebujeme. Soused za okrajem plátna se bere z protějšího okraje, stejně jako u transformace.
""")

code(BLUR_GPU)

md(r"""
### Jádro ve spektru

Kernel výše sčítá okolí s vahami Gaussova jádra z lekce 3, čtverec o straně $2r + 1$ pixelů, $r = \lceil 4\sigma \rceil$. Podle věty o konvoluci stačí totéž jádro převést do spektra a spektrum fotky jím vynásobit. Násobí se koeficient po koeficientu, takže spektrum jádra musí mít tvar spektra fotky. Jádro se proto nejdřív **roztáhne** na velikost fotky: položí se doprostřed pole nul.

`np.fft.fft2` ale počítá polohy od levého horního rohu, pixel [0, 0] je posun o nula. Jádro se středem uprostřed by fotku rozmazalo a navíc posunulo o půl obrázku. `np.fft.ifftshift` přesune střed pole do rohu, opačně než `fftshift` u spektra, a čtvrtiny jádra skončí ve čtyřech rozích. Teprve z tohoto pole spočítá `np.fft.fft2` spektrum jádra $H$.

@img(kernel_ifftshift.png, 900, Gaussovo jádro, totéž jádro uprostřed pole nul velikosti obrázku a po np.fft.ifftshift rozdělené do čtyř rohů)

Funkce `gaussian_filter` udělá všechny tři kroky. Buňku stačí spustit.
""")

code(GAUSSIAN_NP)

md(r"""
### 🎯 Úkol 2: rozmazání násobením

Napište `filter_fft(channel, H)`, která kanál převede do spektra, vynásobí ho $H$ a převede zpátky:

$$g = \mathcal{F}^{-1}\bigl\{\mathcal{F}\{f\} \cdot H\bigr\}$$

<details><summary>💡 Nápověda</summary>

1. Spektrum kanálu dá `np.fft.fft2(channel)` a `*` násobí dvě pole stejného tvaru prvek po prvku.
2. Zpátky převede `np.fft.ifft2`. Výsledek je komplexní s imaginární částí skoro nulovou, vraťte `.real`.
</details>

<details><summary>🔑 Řešení</summary>

""" + answer(SOLUTION_FILTER) + r"""
</details>
""")

code(FILTER_GIVEN, solve=[(FILTER_GIVEN, SOLUTION_FILTER)])

md(r"""
Buňka rozmaže fotku přes spektrum a zapíše ji do vrstvy `Blur FFT`, která má vypadat jako `Blur GPU`. Pokud jste posuvníkem kernelu hýbali, nastavte `sigma` v buňce na jeho hodnotu.
""")

code("""
sigma = 3.0                                    # the kernel's sigma
lin = srgb_to_linear(car.read()[..., :3])
H = gaussian_filter(512, 512, sigma)
blurred = rgba(linear_to_srgb(np.dstack([filter_fft(lin[..., c], H) for c in range(3)])))
doc.new_layer("Blur FFT", blurred).show()
""")

md(r"""
Vrstvy vyjdou stejně, až na zaokrouhlení: $H$ je spektrum právě těch vah, které sčítá kernel.

<details><summary>❓ Otázka: proč ztmavl horní okraj rozmazané fotky?</summary>

Podívejte se na horní okraj vrstvy `Blur FFT` a na to, co je na fotce u dolního okraje.

<details><summary>🔑 Odpověď</summary>

Transformace bere obrázek jako dlaždici, která se opakuje dokola, a násobení spektra je proto konvoluce dokola: horní okraj se rozmaže s dolním, kde je tmavý odraz auta. Dolní okraj fotky je přitom jen odraz spodních řádků, kterými je fotka doplněná na čtverec 512 × 512. Kernel tu dělá totéž, aby výsledky šly porovnat. Jak se tomu vyhnout, ukazuje bonusový úkol 2.
</details>

</details>

<details><summary>📖 Kdy rozmazání spočítat kernelem a kdy přes FFT</summary>

Kernel sčítá čtverec o straně $2 \cdot 4\sigma + 1$ pixelů, takže jeho čas roste s $\sigma^2$, rozdělený na dva průchody s $\sigma$. FFT násobí každý koeficient číslem $H$ jednou, ať je $\sigma$ jakákoli. Malé rozmazání obrázku, který už je na GPU, je proto práce pro kernel, velké rozmazání pro FFT.
</details>
""")

# --- 6. Wiener deconvolution --------------------------------------------------
md(r"""
## 4. Wienerova dekonvoluce

Rozmazání je ve spektru násobení číslem $H$, a tak by se mělo dát vrátit dělením. Fotka `car_blur` je fotka `car` rozmazaná Gaussem se $\sigma = 2$ v lineárním RGB, s okraji dokola, a uložená v osmi bitech na kanál. Zkusme to naivně: buňka spektrum rozmazaného auta vydělí $H$ z `gaussian_filter`.
""")

code(f"""
lin_blurry = srgb_to_linear(car_blurry.read()[..., :3])
H = gaussian_filter(512, 512, {BLUR_SIGMA})
divided = np.dstack([np.fft.ifft2(np.fft.fft2(lin_blurry[..., c]) / H).real for c in range(3)])
doc.new_layer("Inverse filter", rgba(linear_to_srgb(divided))).show()
""")

md(r"""
Vyšel šum. Uložení v osmi bitech zaokrouhlilo každý pixel až o 1/510 v hodnotách sRGB, a to je šum na všech frekvencích stejně silný. U vysokých frekvencí je $H$ tak malé, že ve spektru rozmazané fotky zbyl skoro jen ten šum, a dělení ho zvětší tolikrát, kolikrát je $H$ menší než 1. Potřebujeme filtr, který dělí jen tam, kde je signál silnější než šum. Odvodíme ho.

### Odvození Wienerova filtru

Ve spektru platí pro každou frekvenci zvlášť

$$G = H F + N$$

kde $F$ je spektrum ostré fotky, $H$ rozmazání, $N$ spektrum šumu a $G$ spektrum fotky, kterou máme. Hledáme číslo $W$, kterým $G$ vynásobíme, aby $\hat F = W G$ bylo co nejblíž $F$. Měřítkem je střední kvadratická chyba, průměr přes všechny možné šumy:

$$E\,|F - W G|^2$$

Do chyby dosadíme $G$. Rozdíl se rozloží na část, kterou rozmazání nevrátilo, a na zesílený šum:

$$F - W G = (1 - W H)\,F - W N$$

Šum je nezávislý na fotce, takže se smíšený člen v průměru vyruší. Zbyde součet výkonů, $S = E|F|^2$ je výkon signálu a $P = E|N|^2$ výkon šumu:

$$E\,|F - W G|^2 = |1 - W H|^2\, S + |W|^2\, P$$

První člen chce $W = 1 / H$, aby rozmazání zmizelo. Druhý chce $W = 0$, aby se nezesiloval šum. $W$ je komplexní a chybu najdeme nejmenší tak, že ji zderivujeme podle $\overline{W}$ a položíme nule:

$$-\overline{H}\,(1 - W H)\,S + W P = 0$$

Roznásobíme a $W$ vytkneme:

$$W \left( |H|^2 S + P \right) = \overline{H}\, S$$

Vydělíme $S$ a poměr výkonů šumu a signálu označíme $K = P / S$:

$$\boxed{\,W = \frac{\overline{H}}{|H|^2 + K}\,}, \qquad \hat F = W\, G$$

Zkouška dvou mezních případů:

- **Žádný šum**, $K = 0$: $W = \overline{H} / |H|^2 = 1 / H$, obyčejné dělení z naivního pokusu.
- **$H$ blízko nuly**: čitatel je skoro nula a jmenovatel aspoň $K$, takže $W$ zůstane malé a frekvence, které rozmazání smazalo, se nezesílí.

@img(wiener.png, 760, Zesílení podle frekvence: rozmazání H klesá k nule, dělení 1/H roste nade všechny meze a Wienerův filtr nejdřív roste a pak klesá)

Gaussovo $H$ je reálné a kladné. Rozmazání po úsečce má $H$ také reálné, ale s nulami a zápornými hodnotami. Obecné jádro, třeba posunuté, má $H$ komplexní, a tam na sdružení záleží.

### 🎯 Úkol 3: Wienerův filtr

Napište `wiener(channel, H, K)`, kanál bez rozmazání $H$:

$$\hat f = \mathcal{F}^{-1}\left\{\mathcal{F}\{g\} \cdot \frac{\overline{H}}{|H|^2 + K}\right\}$$

Buňka pod funkcí ji použije na `car_blur` s $K = 0.01^2$.

<details><summary>💡 Nápověda</summary>

1. Nejdřív spočítejte $W$ z $H$ a $K$, pak jako `filter_fft`: transformace, násobení $W$, zpětná transformace a reálná část.
2. Sdružené číslo dává `np.conj`, $|H|^2$ je `np.abs(H) ** 2`.
</details>

<details><summary>🔑 Řešení</summary>

""" + answer(SOLUTION_WIENER) + r"""
</details>
""")

code(WIENER_GIVEN + f"""


fixed = np.dstack([wiener(lin_blurry[..., c], H, 0.01 ** 2) for c in range(3)])
doc.new_layer("Deblurred", rgba(linear_to_srgb(fixed))).show()
""", solve=[(WIENER_GIVEN, SOLUTION_WIENER)])

md(r"""
Fotka je ostřejší než `car_blur`: značka je čitelná, "PGA 321", a je vidět řidič i obrysy světel. Ostrá jako `car` není, nejjemnější detaily rozmazání ztlumilo pod úroveň šumu a ty se vrátit nedají. Kolem kontrastních hran mohou být slabé vlnky.

<details><summary>❓ Otázka: co udělá jiné K?</summary>

Zkuste místo $K = 0.01^2$ hodnoty $0.001^2$ a $0.1^2$. Co se stane a proč?

<details><summary>🔑 Odpověď</summary>

S malým $K$ je filtr blízko dělení $1 / H$: vrací i vysoké frekvence, kde je skoro jen šum, a fotka je zrnitá. S velkým $K$ filtr ztlumí většinu frekvencí, kde $H$ trochu kleslo, a fotka zůstane rozmazaná. $K$ vyvažuje ostrost proti šumu. Správná hodnota závisí na tom, kolik šumu fotka má: ve fotce z mobilu ve tmě víc než v osmibitovém zaokrouhlení.
</details>

</details>

### Auto rozmazané pohybem

Skutečný problém: při focení za šera se fotoaparát zachvěje a celý snímek se rozmaže po úsečce. Takové rozmazání má jádro, úsečku délky `length` pod úhlem `angle`, a jeho $H$ je sinc podél směru pohybu: klesá, mění znaménko a má nuly. Funkce `motion_filter` ho spočítá, je hotová a vy ji jen použijete. Wienerův filtr z úkolu 3 funguje beze změny, dostane jiné $H$.

Fotka `car_motion.png` je fotka `car` rozmazaná po úsečce dlouhé 15 pixelů pod úhlem 12°, s malým šumem snímače a zaokrouhlením do osmi bitů. Značku přečíst nejde. Buňka ji načte, nastaví filtr a posuvníky `length` a `angle` hledají rozmazání, `noise` je odmocnina z $K$.
""")

code(MOTION_NP)

code('''
shaken = doc.import_image("imgs/4/car_motion.png")    # a layer called "car_motion"
''')

code('''
PARAMS_CAR = {
    "length": (15, 1, 40),
    "angle": (12, -90, 90),
    "noise": (0.03, 0.001, 0.1, 0.001),
}


def sharpen_car(img, length, angle, noise):
    out = img.copy()
    lin = srgb_to_linear(img[..., :3])
    H = motion_filter(*img.shape[:2], length, angle)
    for c in range(3):
        lin[..., c] = wiener(lin[..., c], H, noise ** 2)
    out[..., :3] = linear_to_srgb(lin)
    return out


sara.live(sharpen_car, PARAMS_CAR, source="car_motion", target="Car deblurred")
''')

md(r"""
Správná `length` a `angle` je ostré auto, jiná dá duchy a pruhy. Přečtete značku "PGA 321". Posuvník `noise` zkuste od nuly nahoru: fotka má víc šumu než zaokrouhlení v osmi bitech, a proto potřebuje větší $K$ než rozmazané auto výše.

<details><summary>❓ Otázka: proč má zrnitá fotka větší K?</summary>

Značka je tmavá a fotka má šum snímače, a při malém $K$ je zrnitá. Podívejte se na výřez se značkou níže a rozhodněte, které $K$ je nejlepší.

@img(car_wiener.png, 900, Rozmazaná značka auta a Wienerův filtr s K rovným 1e-5, 1e-3 a 1e-1, kde první je zrnitý, druhý čitelný a třetí stále rozmazaný)

<details><summary>🔑 Odpověď</summary>

Nejlepší je prostřední, $K = 10^{-3}$. S $10^{-5}$ filtr zesílí šum na frekvencích, kde rozmazání má nuly, a značka zmizí v zrnu a pruzích. S $10^{-1}$ šum nevadí, ale filtr ztlumí i užitečné frekvence a písmena zůstanou rozmazaná. Šum fotky je silnější než zaokrouhlení rozmazaného auta výše, proto je i správné $K$ větší.
</details>

</details>

<details><summary>ℹ️ Je to skutečná fotka?</summary>

Fotka `car.png` je skutečná, rozmazání je ale spočítané. Skript v `build/lesson_04_diagrams.py` rozmaže `car.png` po úsečce se známým jádrem a přidá šum snímače a zaokrouhlení do osmi bitů. Díky tomu znáte správnou `length` a `angle` a víte, co čekat. Chcete-li vlastní, vyfoťte něco s pohybem ruky, uložte do `imgs/4/` a změňte cestu v buňce. Rozmazání neznáte a musíte ho hledat posuvníky, a čím je fotka větší, tím víc výpočet trvá. Fotka z mobilu bývá komprimovaná JPEG a ten přidá artefakty, které Wiener nezvládne.
</details>
""")

# --- 7. NumPy and Krita -------------------------------------------------------
md(r"""
## 5. Doma: do Krity

Tuto sekci udělejte doma. Filtr do Krity je celý v NumPy a je hotový. Má čtyři režimy, všechny počítají v lineárním RGB:

- `Deblur`: Wienerův filtr s Gaussovým rozmazáním `sigma`.
- `Deblur motion`: Wienerův filtr s rozmazáním po úsečce `length` a `angle`.
- `Low pass`: Gaussovo rozmazání `sigma`.
- `High pass`: obrázek minus rozmazaný obrázek plus 0.5, tedy jen detaily kolem šedé. Odečítá se v hodnotách sRGB, tak jak je vrstva ukládá, rozmazaný obrázek už zakódovaný do sRGB.

Posuvník `noise` je odmocnina z $K$, poměr velikosti šumu k velikosti signálu. Posuvník v něm je rovnoměrnější: $K$ od $0.000001$ do $0.01$ je `noise` od 0.001 do 0.1.

První buňka jsou pomocné funkce, ty znáte z úkolů výše. Druhá je `PARAMS`, `UNITS` a `apply`.
""")

code(KRITA_HELPERS)

code(PARAMS_NP + "\n\n\n" + APPLY_NP + """


sara.live(apply, PARAMS, source="car_blur", target="Filter NumPy")
""")

md(r"""
S výchozími hodnotami vyjde totéž co `Goal` z úvodu. Kdo chce `Deblur motion` vyzkoušet, vybere ho a spustí na vrstvě `car_motion`.

<details><summary>📖 Co se v NumPy mění oproti kernelu</summary>

| Kernel | NumPy |
|---|---|
| jedno vlákno na pixel | operace na celém poli najednou |
| `src[at]` čte okolí pixelu | `np.fft.fft2` vidí celý obrázek, žádné okolí |
| `uniform` jsou widgety | `PARAMS` dává widgety, `apply` je dostane jako argumenty |
| barvy `vec4` | pole `float32` tvaru (h, w, 4) |
| transformace jsou dva průchody kernelů | transformaci dělá jedno volání `np.fft.fft2` |
| konvoluce jako součet okolí | násobení spektra, a proto stejná cena pro každou $\sigma$ |

Kernel transformaci spočítat umí, jako v nepovinné sekci 7, ale pomalu, a Krita pouští jen NumPy.
</details>

### 🎯 Úkol 4: filtr v Kritě

Doma zkopírujte obě buňky výše do `krita/pga_filter/effect.py`: nahraďte vším, co je pod `import numpy as np`, a nastavte `TITLE = "Frequency filter"`. Pak ho vyzkoušejte na vlastní fotce: rozmažte ji v Kritě Gaussovým rozmazáním a režimem `Deblur` zkuste zaostřit. Krita měří rozmazání poloměrem, ne směrodatnou odchylkou, takže `sigma` hledejte posuvníkem.

<details><summary>ℹ️ Vybraná oblast má barvy z protějšího okraje?</summary>

Filtr dostane výběr, nebo celou vrstvu, a transformace ho bere jako dlaždici. U okraje výběru proto rozmazání přebírá barvy z protějšího okraje. Opravit to jde odrazem okrajů, bonusový úkol 2.
</details>

<details><summary>❓ Otázka: proč Grain Merge s High pass vrátí původní obrázek?</summary>

Duplikujte vrstvu. Na spodní spusťte `Low pass`, na horní `High pass` se stejnou `sigma` a horní vrstvě nastavte režim prolnutí Grain Merge. Vrstvy dohromady vypadají jako původní obrázek. Proč?

<details><summary>🔑 Odpověď</summary>

Grain Merge sečte vrstvy a odečte 0.5. `High pass` je obrázek minus `Low pass` plus 0.5, takže součet je `Low pass` + obrázek − `Low pass` + 0.5 − 0.5, tedy obrázek, až na zaokrouhlení a ořezání do rozsahu vrstvy. Retušéři tomu říkají frekvenční separace (*frequency separation*): na spodní vrstvě sjednotí barvu pleti a struktura kůže na horní vrstvě zůstane.
</details>

</details>
""")

# --- 3. Sampling and aliasing ------------------------------------------------------
md(r"""
## 6. Vzorkování a aliasing (nepovinné)

Obrázek je vzorkovaný: z plynulého světla zná jen hodnotu v každém pixelu. Jakmile signál obsahuje frekvence nad polovinou vzorkovací frekvence, vysoká frekvence se tváří jako nízká. Tomu se říká **aliasing**: moiré na proužkované košili v televizi, schody na šikmých hranách nebo kola auta ve filmu, která se točí pozpátku. **Nyquistova věta:** vzorků musí být víc než dvakrát tolik, kolik má signál period. Obrázek o $N$ pixelech unese nejvýš $N / 2$ period, střídání černá, bílá, černá.

<details><summary>📖 Proč se frekvence přeloží</summary>

Vzorkování je násobení plynulého obrazu hřebenem bodů s roztečí $T$, jedním pixelem. Hřeben dá ve spektru zase hřeben, a násobení je ve spektru konvoluce. Konvoluce s hřebenem nakopíruje spektrum na každý jeho bod, takže se spektrum periodicky opakuje s roztečí vzorkovací frekvence. Dvojka z Nyquistovy věty je právě ta polovina rozteče kopií: jakmile signál sahá dál, kopie se překryjí.
</details>

Obrázek níže nahoře vzorkuje vlnu šestnácti vzorky. Posuvníkem `frekvence` přejděte přes 8 a sledujte, jakou vlnu vzorky ukazují. Dole je fotka focená přes síťku proti hmyzu v okně a dva způsoby, jak ji zmenšit $k$-krát. Síťka je do fotky dokreslená: tmavé dráty každých 4.2 pixelu, pootočené o 4°. Vlevo je výřez původní fotky pixel na pixel, aby byla síťka vidět.
""")

code(SAMPLING, hidden=True)

md(r"""
Obrana proti aliasingu je jediná: před zmenšením odstranit frekvence, které menší obrázek neunese, tedy obrázek rozmazat. Proto dobré programy obrázek před zmenšením filtrují.

<details><summary>📖 Jak číst fotku za síťkou</summary>

Síťka má frekvenci $1 / 4.2 \approx 0.238$ periody na pixel, těsně pod Nyquistovou mezí 0.25 obrázku zmenšeného na polovinu.

- **Každý $k$-tý pixel, $k = 4$.** Vzorkovací frekvence je $1 / 4 = 0.25$ a síťka je jen o kousek pod ní, takže vzorky trefují dráty skoro pokaždé ve stejné fázi, jako šestnáct vzorků vlny s patnácti periodami v grafu nahoře. Fáze se posouvá pomalu a z toho jsou široké šikmé pruhy přes celou fotku. To je **moiré**: rozdíl dvou blízkých frekvencí, síťky a vzorkování.
- **$k = 8$.** Vzorkovací frekvence je 0.125 a síťka leží blízko jejího dvojnásobku, takže moiré vyjde podobné, jen hustší. Rozpadá se i fotka sama: její jemné detaily jsou nad mezí 0.0625.
- **$k = 2$.** Mez je 0.25 a síťka pod ní zůstane. Malý obrázek ji nese správně, jen ostré hrany drátů se trochu přeloží.
- **Vpravo**, napřed rozmazat, pak vzorkovat. Síťka se rozmaže do rovnoměrného ztmavení dřív, než se může přeložit, a fotka zůstane čistá.
</details>

<details><summary>📖 Jak číst zónovou desku</summary>

Zónová deska, druhá volba v nabídce `obrázek`, je $\frac{1}{2} + \frac{1}{2}\cos(\pi r^2 / N)$, kruhy, které od středu houstnou: ve vzdálenosti $r$ pixelů od středu mají frekvenci $r / N$ period na pixel. Každé místo desky tak patří jedné frekvenci a deska je obrázek a zároveň mapa svého spektra. Uprostřed je frekvence 0, ve středu okraje, $r = N / 2$, Nyquistova mez.

- **Vlevo**, celá deska 512 × 512. Kruhy jsou správně skoro až k okrajům. Jen u okrajů a v rozích jsou slabé falešné oblouky: frekvence tam mez dosáhne, v rozích ji přesáhne.
- **Uprostřed**, každý $k$-tý pixel. Malý obrázek má mez $k$-krát nižší, $0.5 / k$ periody na původní pixel, a deska ji překročí už $N / (2k)$ pixelů od středu. Dál se kruhy přeloží na nízké frekvence. Kde frekvence desky dosáhne celé vzorkovací frekvence, $1 / k$, trefí vzorky vlnu pokaždé ve stejné fázi a vidí konstantu. Tam vznikne falešný střed s vlastními kruhy, každých $N / k$ původních pixelů. Jsou to kopie spektra, tady vidět přímo, protože poloha na desce je frekvence.
- **Vpravo**, napřed rozmazat Gaussem se $\sigma = k / 2$ pixelu, pak vzít každý $k$-tý pixel. Rozmazání ztlumí frekvence, které malý obrázek neunese, dřív, než se přeloží. Zbude střed desky a dál rovná šeď. Slabé zbytky kruhů jsou frekvence, které Gauss jen ztlumil: na nové mezi propustí ještě asi 30 %.
</details>

<details><summary>📖 Rekonstrukce: nejbližší soused, bilineární a bikubická interpolace</summary>

Opačný směr, **rekonstrukce** plynulého obrazu ze vzorků, potřebuje každé zvětšení, otočení a zoom. Ideální rekonstrukce ořízne ze spektra jen prostřední kopii obdélníkovou maskou, a to je v obrázku konvoluce se sinc, s vlnkami kolem hran jako ideální maska v sekci 3. Interpolace proto sinc přibližují kratšími jádry: **nejbližší soused** je konvoluce s obdélníkem, **bilineární** interpolace s trojúhelníkem a **bikubická** s kubickým jádrem, které je sinc blíž. Lanczosovo jádro je useknutá sinc. Mezi těmito filtry volí nástroj transformace v Kritě.
</details>
""")

# --- 4. The DFT in a kernel ---------------------------------------------------
md(r"""
## 7. Fourierova transformace v kernelu (nepovinné)

`np.fft.fft2` počítá na CPU. Kernel na GPU může spočítat přímo vzorec ze sekce 1, pixel výstupu $(u, v)$ je jedno vlákno. Dvojitá suma se rozdělí na dvě jednoduché, nejdřív přes $x$ v každém řádku, pak přes $y$ v každém sloupci výsledku:

$$G(u, y) = \frac{1}{N}\sum_{x=0}^{N-1} f(x, y)\, e^{-2\pi i\, ux/N}, \qquad F(u, v) = \frac{1}{N}\sum_{y=0}^{N-1} G(u, y)\, e^{-2\pi i\, vy/N}$$

Dělení $N$ v obou průchodech drží čísla malá, výsledek je `np.fft.fft2` dělené $N^2$. Kernel transformuje světlost, kterou do vrstvy `Lightness` zapíše buňka níže.

<details><summary>📖 Jak kernel nese komplexní čísla</summary>

Komplexní číslo uloží kernel do `vec2`, reálnou část do `x` a imaginární do `y`, a vrstva ho nese v červeném a modrém kanálu. Na pohled by byla vrstva skoro černá, protože nulová frekvence je tisíckrát silnější než ostatní. Funkce `shown` proto zapíše do zeleného kanálu, na oko nejjasnějšího, logaritmus velikosti, jako se kreslí spektrum. Zelená je jen pro oko, další průchod čte jen červený a modrý kanál. Vlna $e^{-i\varphi}$ je v kernelu `vec2(cos(angle), sin(angle))` s úhlem `angle` rovným $-\varphi$.
</details>
""")

code("""
doc.new_layer("Lightness", rgba(L))
""")

md(r"""
První průchod, přes řádky, transformuje každý řádek zvlášť. Vstup je reálný, takže stačí násobit číslem:
""")

code(DFT_ROWS)

md(r"""
Vrstva `DFT rows` je zeleně spektrum každého řádku zvlášť, ve stejném pořadí jako u `np.fft.fft`: nulová frekvence v levém sloupci, kladné frekvence doprava a záporné od pravého okraje. Svislé hrany fotky dají světlé vodorovné pruhy, protože každý řádek, který hranu protíná, má hodně vysokých frekvencí.

Druhý průchod, přes sloupce vrstvy `DFT rows`, je hotový. Vstup je tu už komplexní, a dvě komplexní čísla se násobí podle

$$(a + bi)(c + di) = (ac - bd) + (ad + bc)\,i$$

<details><summary>📖 Jak čte druhý průchod první</summary>

Cyklus je stejný jako v prvním průchodu, jen jde přes `y` a frekvence je `at.y`. Hodnotu prvního průchodu přečte `src[ivec2(at.x, y)].rb`, reálnou část z červeného kanálu a imaginární z modrého. Vlnu si kernel uloží do `vec2 w` a násobení podle vzorce napíše po složkách: výsledek je `vec2(reálná část, imaginární část)`.
</details>
""")

code(DFT_COLUMNS.format(columns=SOLUTION_COLUMNS))

md(r"""
Vrstva `DFT` je zeleně spektrum fotky v pořadí `np.fft.fft2`: nulová frekvence v levém horním rohu a nízké frekvence ve všech čtyřech rozích. Buňka níže ukáže spektrum spočítané na GPU se středem uprostřed, mělo by vypadat stejně jako spektrum fotky výše.
""")

code("""
dft = doc.layer("DFT").read()
F_gpu = (dft[..., 0] + 1j * dft[..., 2]) * 512 ** 2       # back to the scale of np.fft.fft2
doc.new_layer("Spectrum GPU", spectrum(F_gpu)).show()
""")

md(r"""
<details><summary>📖 Proč kernel nestačí a FFT je rychlejší</summary>

Vzorec ze sekce 1 je **diskrétní Fourierova transformace** (DFT): $N$ vzorků dá $N$ frekvencí. Spočítaná přímo potřebuje pro každou z $N$ frekvencí $N$ násobení, v jednom rozměru $N^2$ operací. Ve 2D sčítá přímý vzorec pro každou z $N^2$ frekvencí všech $N^2$ pixelů, $N^4$ operací. Průchod po řádcích a pak po sloupcích, jako kernel výše, dá $N^3$. **FFT** je algoritmus, který dá přesně tentýž výsledek za $N \log_2 N$ operací: rozdělí vzorky na sudé a liché, spočítá dvě transformace poloviční délky a složí je, a tak dál až k délce 1. Po řádcích a sloupcích je to ve 2D $N^2 \log_2 N$.

Kernel se proto vyplatí tam, kde není potřeba celá transformace: pár vybraných frekvencí, nebo malé okolí pixelu jako u konvoluce. Algoritmus FFT jde napsat i na GPU, jako $\log_2 N$ průchodů za sebou, a knihovny jako VkFFT nebo cuFFT to dělají. Buňka `%%gmacs` ale spouští jeden kernel, a proto lekce jinde počítá NumPy.

<details><summary>❓ Otázka: kolikrát déle by to trvalo pro 4096 × 4096?</summary>

Kolikrát déle by oba způsoby počítaly obrázek 4096 × 4096, v každém směru osmkrát větší?

<details><summary>🔑 Odpověď</summary>

Kernel sčítá v každém průchodu $N$ hodnot pro každý z $N^2$ pixelů, práce roste s $N^3$ a osmkrát větší strana je $8^3$, tedy 512krát víc práce. FFT potřebuje řádově $N^2 \log_2 N$ operací, tedy $64 \cdot 12 / 9$, asi 85krát víc.
</details>

</details>

</details>
""")

# --- Summary ------------------------------------------------------------------
md(r"""
## Shrnutí

- Obrázek je součet vln. Fourierova transformace dá pro každou frekvenci komplexní číslo $F(u, v)$: amplituda $|F|$ říká, kolik té vlny obrázek obsahuje, fáze $\arg F$, kam je posunutá.
- Spektrum se kreslí s nulovou frekvencí uprostřed (`np.fft.fftshift`) a v logaritmu.
- Konvoluce v obrázku je násobení ve spektru a filtr je násobení spektra maskou $H$.
- Rozmazání se vrací dělením spektra, ale jen tam, kde je signál silnější než šum. Wienerův filtr $\overline{H} / (|H|^2 + K)$ to zařídí jedním číslem $K$, pro Gaussovo i pohybové rozmazání.

<details><summary>📖 Na co si dát pozor a dvojice, které je dobré znát</summary>

- Posun mění jen fázi, amplitudu ne.
- Co je v obrázku úzké, je ve spektru široké, a naopak.
- Aliasing nastane, když vzorků není víc než dvakrát tolik, kolik má signál period.
- Ostrá, ideální maska dělá kolem hran vlnky.
- Transformace bere obrázek jako dlaždici: okraje se rozmazávají s protějšími a spektrum má přes střed kříž.

| Obrázek | Spektrum |
|---|---|
| konstanta | jeden bod, DC složka |
| bod | konstanta, všechny frekvence |
| kosinusovka | dva body souměrně kolem středu |
| obdélník | sinc, kříž s vlnkami |
| kruh | soustředné kroužky (Besselova funkce) |
| Gauss | Gauss, tím užší, čím je obrázek širší |
| hřeben bodů s roztečí $T$ | hřeben bodů s roztečí $N / T$ |
| Gauss krát kosinus (Gabor) | dva Gaussy na frekvenci kosinu |

</details>

<details><summary>📖 Co jsme vynechali</summary>

- **Slepá dekonvoluce.** Tady jste věděli, čím byla fotka rozmazaná. U skutečné fotky tvar rozmazání neznáte a musí se odhadnout z fotky samotné.
- **Komplexní obraz.** Nepovinný notebook `lesson_04b_complex_image.ipynb` dá komplexní číslo každému pixelu, barvě v OKLabu a gradientu. Násobení pak otáčí odstíny, a spektrum takového obrazu souměrné není.

</details>

<details><summary>🎯 Bonusové úkoly</summary>

1. **Vrubový filtr** (*notch filter*). Přičtěte k fotce vlnu z kernelu "Wave" jako pravidelné rušení. Najděte ve spektru její dva body, vynulujte je a fotku transformujte zpátky.
2. **Okraje bez dlaždice.** Rozšiřte kanál před `filter_fft` o odraz okrajů, `np.pad(channel, r, mode="reflect")` s `r` kolem $4\sigma$, a výsledek ořízněte. Porovnejte okraje rozmazané fotky s těmi původními.
3. **Odhad délky rozmazání.** Box rozmazání délky $L$ má ve spektru nuly na frekvencích $k / L$. Zobrazte spektrum fotky `car_motion`, najděte ve směru pohybu první tmavý pruh a z jeho polohy odhadněte `length`.
4. **Zostřující maska.** Porovnejte Wienera na `astronaut_blur` s fotkou plus dvakrát rozdíl fotky a jejího rozmazání. Co zvládne jedno a co druhé?

</details>

<details><summary>📖 Nápady na semestrální práci</summary>

- Frekvenční separace jedním příkazem: plugin, který z vrstvy udělá dvojici `Low pass` a `High pass` s režimem Grain Merge, připravenou k retuši.
- Odstranění pravidelného vzoru, třeba rastru z naskenovaného tisku: filtr najde ve spektru jasné body mimo střed a ztlumí je.
- Zaostření rozmazání pohybem s náhledem jádra a automatickým odhadem délky a úhlu.

</details>
""")


def build():
    lesson_writer.write(cells, OUT, "l4")

if __name__ == "__main__":
    build()
