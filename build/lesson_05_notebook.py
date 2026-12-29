"""Builds the lesson 5 notebook in the lecture folder above this one.

The notebook is generated: edit this file and run it again, never the .ipynb
by hand, or the next build overwrites the edit. The pictures and the test photo
chelsea.png come from lesson_05_diagrams.py, which enlarges scikit-image's
cat photo (CC0) twice, as imgs/5/SOURCES.md says.

Markdown cells are raw strings, so LaTeX keeps single backslashes and braces.
A picture from imgs/5 is written as @img(file, width, alt text).

The solutions are constants near the top, so the markdown shows exactly the
code that test_lesson_05.py runs.
"""
import math
import re
import textwrap
from pathlib import Path

import lesson_writer

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "lesson_05_stylisation.ipynb"
IMG = "imgs/5"
WIDTH, HEIGHT = 902, 600      # the photo's size and the canvas's
SIGMA, K = 1.5, 1.6           # the two blurs, sigma and k sigma
P, EPSILON, PHI = 20.0, 0.5, 10.0
LEVELS = 5
RADIUS = 4                    # Kuwahara's opening radius
GEN_RADIUS, SHARPNESS, STRETCH = 6, 8.0, 1.0   # the generalized and anisotropic Kuwahara's opening values
ZETA, GAMMA = 0.1, 3 * math.pi / 16   # how far each sector reaches past the centre, and where its weight ends
ETA = (ZETA + math.cos(GAMMA)) / math.sin(GAMMA) ** 2   # the bend of the sector's parabola that ends it there
HARDNESS = 1000.0             # how fast a sector's say falls as its lightness varies more
SCALE, ANGLE, PRESSURE, LIGHTEST = 0.75, 45.0, 1.5, 0.72   # the hatching's opening values
BAND = 0.12                   # the lightness a hatching layer needs to go from nothing to full ink
TURN = (0.0, 60.0, -60.0, 90.0)   # each hatching layer's angle from the first
PENS = ("Dense", "Wavy", "Long")  # the hatch textures in imgs/5/hatch_strokes.png, red, green and blue
BASE = (57.0, 90.0, 45.0)     # the direction of each texture's strokes, as build/lesson_05_strokes.py prints it
TILE = 512                    # the textures' size
CELL = 9.0                    # the halftone's opening cell, in pixels
FLOW_SIGMA, REACH = 3.0, 4.0  # the flow's neighbourhood and the flow DoG's stroke length
SKETCH_SIGMA, SKETCH_GAIN = 4.0, 3.0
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
BLURS = f"""\
%%gmacs "chelsea" -> "Blurs" halo=32
import linear_srgb_color_space
import oklab_color_space

uniform float sigma: hint_range(0.3, 4) = {SIGMA}
uniform float k: hint_range(1.1, 3) = {K}


def light(ivec2 p) -> float:
    return linear_srgb_to_oklab(srgb_to_linear_srgb(src[p].rgb)).x


# Two Gaussian blurs of the lightness at once: sigma into red, k sigma into
# green, and the lightness itself into blue. Each blur stops at its own 3 sigma.
def pixel(ivec2 at) -> vec4:
    float wide = k * sigma
    int r1 = int(ceil(3.0 * sigma))
    int r2 = int(ceil(3.0 * wide))
    vec2 total = vec2(0.0)
    vec2 weight = vec2(0.0)
    for dy in range_inclusive(-r2, r2):
        for dx in range_inclusive(-r2, r2):
            float d2 = dx * dx + dy * dy
            vec2 w = exp(-d2 / (2.0 * vec2(sigma * sigma, wide * wide)))
            if abs(dx) > r1 or abs(dy) > r1:
                w.x = 0.0
            total += w * light(at - ivec2(dx, dy))
            weight += w
    vec2 g = total / weight
    return vec4(g.x, g.y, light(at), 1.0)"""

DOG_STUB = """\
    # TODO: the difference of the two blurs, times gain, around grey 0.5
    return vec4(vec3(b.b), 1.0)"""

SOLUTION_DOG = """\
    float d = b.r - b.g
    return vec4(vec3(0.5 + gain * d), 1.0)"""

DOG = f"""\
%%gmacs "Blurs" -> "DoG"
uniform float gain: hint_range(1, 50) = 10.0


def pixel(ivec2 at) -> vec4:
    vec4 b = src[at]
{DOG_STUB}"""

XDOG_STUB = """\
    # TODO: S sharpened by p, white from epsilon up and a soft tanh step below it
    return vec4(vec3(b.b), 1.0)"""

SOLUTION_XDOG = """\
    float s = (1.0 + p) * b.r - p * b.g
    float t = 1.0
    if s < epsilon:
        t = 1.0 + tanh(phi * (s - epsilon))
    return vec4(vec3(t), 1.0)"""

XDOG = f"""\
%%gmacs "Blurs" -> "XDoG"
uniform float p: hint_range(0, 100) = {P}
uniform float epsilon: hint_range(0, 1) = {EPSILON}
uniform float phi: hint_range(0, 100) = {PHI}


def pixel(ivec2 at) -> vec4:
    vec4 b = src[at]
{XDOG_STUB}"""

# Given finished, the toon kernel reads the photo and the XDoG layer.
TOON = f"""\
%%gmacs "chelsea" -> "Toon" lines=XDoG levels={LEVELS}
kernel toon

import linear_srgb_color_space
import oklab_color_space

image src: readonly
image lines: readonly
image dst

params:
    int levels: hint_range(2, 12)


def toon():
    vec3 lab = linear_srgb_to_oklab(srgb_to_linear_srgb(src[pixel].rgb))
    float ink = lines[pixel].r
    float n = levels - 1
    lab.x = floor(clamp(lab.x, 0.0, 1.0) * n + 0.5) / n
    lab *= ink
    vec3 rgb = clamp(oklab_to_linear_srgb(lab), vec3(0.0), vec3(1.0))
    dst[pixel] = vec4(linear_srgb_to_srgb(rgb), 1.0)"""

QUADRANT_STUB = """\
    # TODO: the mean colour of the (radius + 1)^2 pixels, and the variance of their OKLab lightness
    return vec4(srgb_to_linear_srgb(src[at].rgb), 1.0)"""

SOLUTION_QUADRANT = """\
    vec3 total = vec3(0.0)
    float s1 = 0.0
    float s2 = 0.0
    for dy in range_inclusive(0, radius):
        for dx in range_inclusive(0, radius):
            vec3 c = srgb_to_linear_srgb(src[at + towards * ivec2(dx, dy)].rgb)
            float l = linear_srgb_to_oklab(c).x
            total += c
            s1 += l
            s2 += l * l
    float n = (radius + 1) * (radius + 1)
    return vec4(total / n, s2 / n - (s1 / n) * (s1 / n))"""

KUWAHARA = f"""\
%%gmacs "chelsea" -> "Kuwahara"
import linear_srgb_color_space
import oklab_color_space

uniform int radius: hint_range(1, 8) = {RADIUS}


def quadrant(ivec2 at, ivec2 towards) -> vec4:
    \"\"\"The square of side radius + 1 from at towards one corner: its mean colour in linear
    light, and in .a the variance of its OKLab lightness.\"\"\"
{QUADRANT_STUB}


def calmer(vec4 best, vec4 q) -> vec4:
    if q.a < best.a:
        return q
    return best


def pixel(ivec2 at) -> vec4:
    vec4 best = quadrant(at, ivec2(-1, -1))
    best = calmer(best, quadrant(at, ivec2(1, -1)))
    best = calmer(best, quadrant(at, ivec2(-1, 1)))
    best = calmer(best, quadrant(at, ivec2(1, 1)))
    return vec4(linear_srgb_to_srgb(best.rgb), 1.0)"""

# The generalized Kuwahara, given finished, and the anisotropic one, whose to_disc is the task. Both
# come from one template, so they differ only where the flow comes in.
_AXES = ", ".join(f"vec2({math.cos(k * math.pi / 4):.4f}, {math.sin(k * math.pi / 4):.4f})" for k in range(8))

ELLIPSE_STUB = """\
    # TODO: d along the tangent and across it, divided by the ellipse's half axes a and b
    return d / float(radius)"""

SOLUTION_ELLIPSE = """\
    vec2 t = f.xy * 2.0 - 1.0
    vec2 n = vec2(-t.y, t.x)
    float a = float(radius) * (1.0 + stretch * f.z)
    float b = float(radius) / (1.0 + stretch * f.z)
    return vec2(dot(d, t) / a, dot(d, n) / b)"""


def _sectors_kernel(anisotropic):
    """The generalized Kuwahara's cell, or with anisotropic the cell that stretches its disc along the flow."""
    if anisotropic:
        first = '%%gmacs "chelsea" -> "Anisotropic" flow=Flow halo=0'
        image = "\nimage flow: readonly\n"
        stretch = f"\nuniform float stretch: hint_range(0, 2) = {STRETCH}"
        to_disc = f"""


# The offset d, in pixels, where the ellipse around the pixel is the unit disc. f is the layer Flow
# at the pixel: in .xy the tangent, moved from -1..1 to 0..1, in .z how clear its direction is.
def to_disc(vec2 d, vec4 f) -> vec2:
{ELLIPSE_STUB}"""
        head = """    vec4 f = flow[at]
    int reach = int(ceil(float(radius) * (1.0 + stretch)))   # half the longest ellipse, so the loop covers it
"""
        offset = "to_disc(vec2(float(dx), float(dy)), f)"
    else:
        first = '%%gmacs "chelsea" -> "Generalized"'
        image = stretch = to_disc = ""
        head = "    int reach = radius\n"
        offset = "vec2(float(dx), float(dy)) / float(radius)"
    return f"""\
{first}
import linear_srgb_color_space
import oklab_color_space
{image}
uniform int radius: hint_range(2, 8) = {GEN_RADIUS}
uniform float sharpness: hint_range(1, 16) = {SHARPNESS}{stretch}

const ivec2 SIZE = ivec2({WIDTH}, {HEIGHT})
const float ZETA = {ZETA}
const float ETA = {ETA:.4f}
const float HARDNESS = {HARDNESS}
const vec2 AXIS[8] = vec2[8]({_AXES})


# The linear colour of the photo at p, the nearest edge pixel past the canvas.
def colour(ivec2 p) -> vec3:
    ivec2 q = clamp(p, ivec2(0), SIZE - 1)
    return srgb_to_linear_srgb(src[q].rgb)


# The weight sector k gives the point v of the unit disc, before the sectors share it out:
# the inside of a parabola that opens along the sector's axis, squared so its edge is soft.
def sector_weight(vec2 v, int k) -> float:
    vec2 d = AXIS[k]
    float along = dot(v, d)
    float across = dot(v, vec2(-d.y, d.x))
    float z = max(along + ZETA - ETA * across * across, 0.0)
    return z * z{to_disc}


def pixel(ivec2 at) -> vec4:
{head}    vec4 m[8]                           # each sector's weighted sum of colours, and in .a of its weights
    vec2 s[8]                           # each sector's weighted sums of the lightness and of its square
    for k in range(8):
        m[k] = vec4(0.0)
        s[k] = vec2(0.0)
    for dy in range_inclusive(-reach, reach):
        for dx in range_inclusive(-reach, reach):
            vec2 v = {offset}
            if dot(v, v) <= 1.0:
                vec3 c = colour(at + ivec2(dx, dy))
                float l = linear_srgb_to_oklab(c).x
                float w[8]
                float sum = 0.0
                for k in range(8):
                    w[k] = sector_weight(v, k)
                    sum += w[k]
                float g = exp(-dot(v, v)) / sum     # the point shared out, fading towards the rim
                for k in range(8):
                    m[k] += vec4(c, 1.0) * w[k] * g
                    s[k] += vec2(l, l * l) * w[k] * g
    # Each sector's mean colour, with a say that falls fast as its lightness varies more.
    vec3 total = vec3(0.0)
    float says = 0.0
    for k in range(8):
        float mean = s[k].x / m[k].a
        float variance = max(s[k].y / m[k].a - mean * mean, 0.0)
        float say = 1.0 / (1.0 + pow(HARDNESS * variance, 0.5 * sharpness))
        total += say * m[k].rgb / m[k].a
        says += say
    return vec4(linear_srgb_to_srgb(total / says), 1.0)"""


GENERALIZED = _sectors_kernel(False)
ANISOTROPIC = _sectors_kernel(True)

# Hatching, given finished. Four turned layers of a hand-drawn hatch texture, each from a darker tone than the last.
_PENS = ", ".join(f'"{name}"' for name in PENS)
_BASE = ", ".join(f"{degrees:.1f}" for degrees in BASE)
_TURN = ", ".join(f"{degrees:.1f}" for degrees in TURN)

# The hatch textures and the reading of one turned layer, shared by the hatching kernel and the goal,
# which names its own uniforms: pen picks the texture's channel and scale sizes it.
HATCH_TEXTURE = f"""\
# One texel of texture pen, the texture repeating every TILE pixels both ways.
def texel(vec2 c) -> float:
    vec4 v = strokes[ivec2(mod(c, TILE))]
    return v[{{pen}}]


# Texture pen at the point u, in its own pixels, between its four nearest texels.
def pen_at(vec2 u) -> float:
    vec2 f = u - 0.5
    vec2 c = floor(f)
    vec2 t = f - c
    float top = mix(texel(c), texel(c + vec2(1.0, 0.0)), t.x)
    float bottom = mix(texel(c + vec2(0.0, 1.0)), texel(c + vec2(1.0, 1.0)), t.x)
    return mix(top, bottom, t.y)


# The ink one layer puts on the pixel at p: texture pen turned so its strokes run along degrees,
# scale times its size, its ink times amount and at most 1.
def layer_ink(vec2 p, float degrees, float amount) -> float:
    float a = radians(BASE[{{pen}}] - degrees)
    vec2 u = vec2(cos(a) * p.x - sin(a) * p.y, sin(a) * p.x + cos(a) * p.y) / {{scale}}
    return clamp(amount * (1.0 - pen_at(u)), 0.0, 1.0)"""

HATCH = f"""\
%%gmacs "chelsea" -> "Hatching" strokes=hatch_strokes lines=XDoG halo=0
import linear_srgb_color_space
import oklab_color_space

image strokes: readonly
image lines: readonly

uniform int pen: hint_enum({_PENS}) = 0
uniform float scale: hint_range(0.4, 2) = {SCALE}
uniform float angle: hint_range(0, 180) = {ANGLE}
uniform float pressure: hint_range(0.5, 3) = {PRESSURE}
uniform float lightest: hint_range(0.5, 1.2) = {LIGHTEST}
uniform int under: hint_enum("White paper", "Photo") = 0

const int WHITE_PAPER = 0
const int PHOTO = 1
const ivec2 SIZE = ivec2({WIDTH}, {HEIGHT})
const float TILE = {TILE:.1f}
const float BASE[3] = float[3]({_BASE})
const float TURN[4] = float[4]({_TURN})
const float BAND = {BAND}


def light(ivec2 p) -> float:
    ivec2 q = clamp(p, ivec2(0), SIZE - 1)
    return linear_srgb_to_oklab(srgb_to_linear_srgb(src[q].rgb)).x


# The lightness around a pixel, a Gaussian of 2 pixels, so a layer's ink does not flicker with the grain.
def tone(ivec2 at) -> float:
    float total = 0.0
    float weight = 0.0
    for dy in range_inclusive(-6, 6):
        for dx in range_inclusive(-6, 6):
            float w = exp(-float(dx * dx + dy * dy) / 8.0)
            total += w * light(at - ivec2(dx, dy))
            weight += w
    return total / weight


{HATCH_TEXTURE.format(pen="pen", scale="scale")}


def pixel(ivec2 at) -> vec4:
    vec2 p = vec2(at) + 0.5
    float t = tone(at)
    float open = 1.0
    for i in range(4):
        float s = clamp((lightest - BAND * float(i) - t) / BAND, 0.0, 1.0)
        open *= 1.0 - layer_ink(p, angle + TURN[i], pressure * s)
    open *= lines[at].r                 # the outlines of section 2 on top
    match under:
        case WHITE_PAPER:
            return vec4(vec3(open), 1.0)
        case PHOTO:
            return vec4(mix(vec3(1.0), src[at].rgb, 0.5) * open, 1.0)"""

SCREEN_DOT = """\
    float r = sqrt(coverage / 3.14159265) * cell
    return clamp(r - length(offset) * cell + 0.5, 0.0, 1.0) * min(2.0 * r, 1.0)"""

HALFTONE = f"""\
%%gmacs "chelsea" -> "Halftone"
import linear_srgb_color_space

uniform float cell: hint_range(4, 24) = {CELL}
uniform int inks: hint_enum("CMYK", "Black only") = 0

const int CMYK = 0
const int BLACK_ONLY = 1
const int LUMA = 4
const ivec2 SIZE = ivec2({WIDTH}, {HEIGHT})
const float SCREEN[4] = float[4](15.0, 75.0, 0.0, 45.0)


# p turned by degrees about the origin.
def rotate(vec2 p, float degrees) -> vec2:
    float a = radians(degrees)
    return vec2(cos(a) * p.x + sin(a) * p.y, -sin(a) * p.x + cos(a) * p.y)


# The linear colour around a point, a Gaussian of a quarter cell, so the whole dot gets one tone.
def around(vec2 centre) -> vec3:
    float sigma = 0.25 * cell
    int r = int(ceil(3.0 * sigma))
    ivec2 middle = ivec2(floor(centre))
    vec3 total = vec3(0.0)
    float weight = 0.0
    for dy in range_inclusive(-r, r):
        for dx in range_inclusive(-r, r):
            float w = exp(-float(dx * dx + dy * dy) / (2.0 * sigma * sigma))
            total += w * srgb_to_linear_srgb(src[clamp(middle + ivec2(dx, dy), ivec2(0), SIZE - 1)].rgb)
            weight += w
    return total / weight


# How much of the paper an ink has to cover. Channels 0 to 2 are cyan, magenta and yellow with
# the black taken out, 3 is the black, LUMA is the one ink of a black and white print.
def coverage_of(vec3 lin, int channel) -> float:
    float m = max(lin.r, max(lin.g, lin.b))
    if channel == LUMA:
        return 1.0 - dot(lin, vec3(0.2126, 0.7152, 0.0722))
    if channel == 3:
        return 1.0 - m
    if m <= 0.0:
        return 0.0
    return 1.0 - lin[channel] / m


# One dot of a screen: offset is the pixel's place in its cell from the cell's centre,
# in cells, each coordinate from -0.5 to 0.5. Returns 1 inside the dot and 0 outside.
def screen_dot(vec2 offset, float coverage) -> float:
{SCREEN_DOT}


# The ink of one screen at pixel position p: the screen turned by degrees, a dot in each cell.
def ink(vec2 p, float degrees, int channel) -> float:
    vec2 q = rotate(p, degrees) / cell
    vec2 centre = rotate((floor(q) + 0.5) * cell, -degrees)
    return screen_dot(fract(q) - 0.5, clamp(coverage_of(around(centre), channel), 0.0, 1.0))


def pixel(ivec2 at) -> vec4:
    vec2 p = vec2(at) + 0.5
    match inks:
        case CMYK:
            vec3 dots = vec3(ink(p, SCREEN[0], 0), ink(p, SCREEN[1], 1), ink(p, SCREEN[2], 2))
            vec3 paper = (1.0 - dots) * (1.0 - ink(p, SCREEN[3], 3))
            return vec4(linear_srgb_to_srgb(paper), 1.0)
        case BLACK_ONLY:
            return vec4(vec3(linear_srgb_to_srgb(vec3(1.0 - ink(p, 45.0, LUMA)))), 1.0)"""

# The flow: which way the strokes of the picture run, from its structure tensor.
FLOW = f"""\
%%gmacs "chelsea" -> "Flow"
import linear_srgb_color_space
import oklab_color_space

uniform float sigma: hint_range(1, 6) = {FLOW_SIGMA}

const ivec2 SIZE = ivec2({WIDTH}, {HEIGHT})


def light(ivec2 p) -> float:
    ivec2 q = clamp(p, ivec2(0), SIZE - 1)
    return linear_srgb_to_oklab(srgb_to_linear_srgb(src[q].rgb)).x


# Sobel's gradient of the lightness at p.
def gradient(ivec2 p) -> vec2:
    float gx = light(p + ivec2(1, -1)) + 2.0 * light(p + ivec2(1, 0)) + light(p + ivec2(1, 1))
    gx -= light(p + ivec2(-1, -1)) + 2.0 * light(p + ivec2(-1, 0)) + light(p + ivec2(-1, 1))
    float gy = light(p + ivec2(-1, 1)) + 2.0 * light(p + ivec2(0, 1)) + light(p + ivec2(1, 1))
    gy -= light(p + ivec2(-1, -1)) + 2.0 * light(p + ivec2(0, -1)) + light(p + ivec2(1, -1))
    return vec2(gx, gy) / 8.0


# Into red and green the direction of the strokes, a vector of length 1 moved from -1..1 to 0..1.
# Into blue how clear the direction is, 0 where the picture is the same all ways, 1 on a straight edge.
def pixel(ivec2 at) -> vec4:
    int r = int(ceil(3.0 * sigma))
    vec3 j = vec3(0.0)
    float weight = 0.0
    for dy in range_inclusive(-r, r):
        for dx in range_inclusive(-r, r):
            float w = exp(-float(dx * dx + dy * dy) / (2.0 * sigma * sigma))
            vec2 g = gradient(at - ivec2(dx, dy))
            j += w * vec3(g.x * g.x, g.y * g.y, g.x * g.y)
            weight += w
    j /= weight
    float strength = j.x + j.y
    if strength < 0.000001:
        return vec4(1.0, 0.5, 0.0, 1.0)
    float angle = 0.5 * atan(2.0 * j.z, j.x - j.y)
    vec2 tangent = vec2(-sin(angle), cos(angle))
    float clear = sqrt((j.x - j.y) * (j.x - j.y) + 4.0 * j.z * j.z) / strength
    return vec4(0.5 + 0.5 * tangent, clear, 1.0)"""

ACROSS = f"""\
%%gmacs "chelsea" -> "Across" flow=Flow sigma={SIGMA} k={K}
kernel across

import linear_srgb_color_space
import oklab_color_space

image src: readonly
image flow: readonly
image dst

params:
    float sigma: hint_range(0.3, 4)
    float k: hint_range(1.1, 3)

const ivec2 SIZE = ivec2({WIDTH}, {HEIGHT})


def light(vec2 q) -> float:
    ivec2 p = clamp(ivec2(floor(q)), ivec2(0), SIZE - 1)
    return linear_srgb_to_oklab(srgb_to_linear_srgb(src[p].rgb)).x


# Both blurs of the lightness, taken only across the stroke, along the line through the pixel
# that stands at right angles to the flow. Red holds the narrow one, green the wide one.
def across():
    vec2 t = flow[pixel].xy * 2.0 - 1.0
    vec2 n = vec2(-t.y, t.x)
    float wide = k * sigma
    int r1 = int(ceil(3.0 * sigma))
    int r2 = int(ceil(3.0 * wide))
    vec2 total = vec2(0.0)
    vec2 weight = vec2(0.0)
    for i in range_inclusive(-r2, r2):
        vec2 w = exp(-float(i * i) / (2.0 * vec2(sigma * sigma, wide * wide)))
        if abs(i) > r1:
            w.x = 0.0
        total += w * light(vec2(pixel) + 0.5 + float(i) * n)
        weight += w
    vec2 g = total / weight
    dst[pixel] = vec4(g.x, g.y, 0.0, 1.0)"""

FDOG = f"""\
%%gmacs "Across" -> "FDoG" flow=Flow reach={REACH} p={P} epsilon={EPSILON} phi={PHI}
kernel fdog

image src: readonly
image flow: readonly
image dst

params:
    float reach: hint_range(0, 12)
    float p: hint_range(0, 100)
    float epsilon: hint_range(0, 1)
    float phi: hint_range(0, 100)

const ivec2 SIZE = ivec2({WIDTH}, {HEIGHT})


def tangent(vec2 q) -> vec2:
    ivec2 at = clamp(ivec2(floor(q)), ivec2(0), SIZE - 1)
    return flow[at].xy * 2.0 - 1.0


# The two blurs of Across, averaged along the stroke: from the pixel one step at a time along the
# flow, both ways, each step weighted by a Gaussian of reach steps. Then the XDoG of lesson 2.
def fdog():
    vec2 total = src[pixel].rg
    float weight = 1.0
    int steps = int(ceil(2.0 * reach))
    for way in range(2):
        vec2 q = vec2(pixel) + 0.5
        vec2 before = tangent(q) * (1.0 - 2.0 * float(way))
        for i in range_inclusive(1, steps):
            vec2 t = tangent(q)
            if dot(t, before) < 0.0:
                t = -t
            q += t
            before = t
            float w = exp(-float(i * i) / (2.0 * reach * reach + 0.0001))
            total += w * src[clamp(ivec2(floor(q)), ivec2(0), SIZE - 1)].rg
            weight += w
    vec2 g = total / weight
    float s = (1.0 + p) * g.x - p * g.y
    float v = 1.0
    if s < epsilon:
        v = 1.0 + tanh(phi * (s - epsilon))
    dst[pixel] = vec4(vec3(v), 1.0)"""

SKETCH = f"""\
%%gmacs "chelsea" -> "Sketch" halo=32
import linear_srgb_color_space
import oklab_color_space

uniform float sigma: hint_range(1, 8) = {SKETCH_SIGMA}
uniform float gain: hint_range(1, 8) = {SKETCH_GAIN}

const ivec2 SIZE = ivec2({WIDTH}, {HEIGHT})


def light(ivec2 p) -> float:
    ivec2 q = clamp(p, ivec2(0), SIZE - 1)
    return linear_srgb_to_oklab(srgb_to_linear_srgb(src[q].rgb)).x


# The lightness divided by its own blur: 1 on flat ground, below 1 on the dark side of an edge.
def pixel(ivec2 at) -> vec4:
    int r = int(ceil(3.0 * sigma))
    float total = 0.0
    float weight = 0.0
    for dy in range_inclusive(-r, r):
        for dx in range_inclusive(-r, r):
            float w = exp(-float(dx * dx + dy * dy) / (2.0 * sigma * sigma))
            total += w * light(at - ivec2(dx, dy))
            weight += w
    float ratio = light(at) / max(total / weight, 0.0001)
    return vec4(vec3(clamp(1.0 - gain * (1.0 - ratio), 0.0, 1.0)), 1.0)"""


HELPERS_NP = '''\
def srgb_to_linear(c):
    a = np.abs(c)
    return np.sign(c) * np.where(a <= 0.04045, a / 12.92, ((a + 0.055) / 1.055) ** 2.4)


def linear_to_srgb(c):
    a = np.abs(c)
    return np.sign(c) * np.where(a <= 0.0031308, a * 12.92, 1.055 * a ** (1 / 2.4) - 0.055)


M1 = np.array([                      # linear RGB to LMS
    [0.4122214708, 0.5363325363, 0.0514459929],
    [0.2119034982, 0.6806995451, 0.1073969566],
    [0.0883024619, 0.2817188376, 0.6299787005],
], dtype=np.float32)
M2 = np.array([                      # cube-rooted LMS to OKLab
    [0.2104542553, 0.7936177850, -0.0040720468],
    [1.9779984951, -2.4285922050, 0.4505937099],
    [0.0259040371, 0.7827717662, -0.8086757660],
], dtype=np.float32)


def oklab(lin):
    """OKLab of (..., 3) linear RGB."""
    return np.cbrt(lin @ M1.T) @ M2.T


def oklab_to_linear(lab):
    """Linear RGB of (..., 3) OKLab."""
    return (lab @ np.linalg.inv(M2).T) ** 3 @ np.linalg.inv(M1).T


def lightness(img):
    """OKLab L of an (h, w, 4) picture in sRGB, an (h, w) array."""
    return oklab(srgb_to_linear(img[..., :3]))[..., 0]


def rgba(a):
    """An opaque picture from an (h, w) grey or an (h, w, 3) colour array."""
    a = np.asarray(a, dtype=np.float32)
    if a.ndim == 2:
        a = np.dstack([a, a, a])
    return np.dstack([a, np.ones(a.shape[:2], np.float32)])


def gaussian_1d(sigma):
    """The weights of a Gaussian of sigma pixels out to 3 sigma, summing to one."""
    r = int(np.ceil(3 * sigma))
    x = np.arange(-r, r + 1)
    k = np.exp(-x ** 2 / (2 * sigma ** 2))
    return k / k.sum()


def blur(a, sigma):
    """a, (h, w, c), blurred by a Gaussian of sigma pixels, rows then columns, edges clamped (lesson 3)."""
    k = gaussian_1d(sigma)[::-1]         # a convolution turns the kernel round, a Gaussian looks the same
    r = len(k) // 2
    h, w = a.shape[:2]
    p = np.pad(a, ((0, 0), (r, r), (0, 0)), mode="edge")
    a = sum(k[i] * p[:, i:i + w] for i in range(len(k)))
    p = np.pad(a, ((r, r), (0, 0), (0, 0)), mode="edge")
    return sum(k[i] * p[i:i + h] for i in range(len(k)))'''



# --- NumPy ------------------------------------------------------------------------
STYLES_NP = '''\
def xdog(L, sigma, p, epsilon, phi, k=K):
    """XDoG ink drawing of the lightness L, (h, w), from 0 (ink) to 1 (paper)."""
    g1 = blur(L[..., None], sigma)[..., 0]
    g2 = blur(L[..., None], k * sigma)[..., 0]
    s = (1 + p) * g1 - p * g2
    return np.where(s >= epsilon, 1.0, 1.0 + np.tanh(phi * (s - epsilon)))


def toon(img, ink, levels):
    """img's colours with the lightness rounded to levels steps and darkened by ink, (h, w, 3) in sRGB."""
    lab = oklab(srgb_to_linear(img[..., :3]))
    n = levels - 1
    lab[..., 0] = np.floor(np.clip(lab[..., 0], 0, 1) * n + 0.5) / n
    lab *= ink[..., None]
    return linear_to_srgb(np.clip(oklab_to_linear(lab), 0, 1))


def pixel_grid(a):
    """The centres of a's pixels as two (h, w) arrays, x and y."""
    h, w = a.shape[:2]
    return np.meshgrid(np.arange(w) + 0.5, np.arange(h) + 0.5)


def pen_at(pen, u, v):
    """Texture pen at the points (u, v), in its own pixels, between the four nearest texels, repeating."""
    tex = STROKES[..., pen]
    n = tex.shape[0]
    x0, y0 = np.floor(u - 0.5), np.floor(v - 0.5)
    tx, ty = u - 0.5 - x0, v - 0.5 - y0
    x0, y0 = x0.astype(int) % n, y0.astype(int) % n
    x1, y1 = (x0 + 1) % n, (y0 + 1) % n
    top = tex[y0, x0] * (1 - tx) + tex[y0, x1] * tx
    bottom = tex[y1, x0] * (1 - tx) + tex[y1, x1] * tx
    return top * (1 - ty) + bottom * ty


def layer_ink(x, y, pen, scale, degrees, amount):
    """The ink one layer puts on each pixel: texture pen turned so its strokes run along degrees,
    scale times its size, its ink times amount and at most 1."""
    a = np.radians(BASE[pen] - degrees)
    u = (np.cos(a) * x - np.sin(a) * y) / scale
    v = (np.sin(a) * x + np.cos(a) * y) / scale
    return np.clip(amount * (1 - pen_at(pen, u, v)), 0, 1)


def hatch(L, scale, angle, pen=0, pressure=PRESSURE, lightest=LIGHTEST):
    """Hatching of the lightness L, (h, w), from 0 (ink) to 1 (paper): four turned layers of texture pen."""
    tone = blur(L[..., None], 2.0)[..., 0]
    x, y = pixel_grid(L)
    paper = np.ones_like(L)
    for i, turn in enumerate(TURN):
        s = np.clip((lightest - BAND * i - tone) / BAND, 0, 1)
        paper *= 1 - layer_ink(x, y, pen, scale, angle + turn, pressure * s)
    return paper


def coverage_of(lin, channel):
    """How much of the paper an ink has to cover, (h, w), from the linear colours lin, (h, w, 3)."""
    m = lin.max(axis=-1)
    if channel == LUMA:
        return 1 - lin @ np.array([0.2126, 0.7152, 0.0722], np.float32)
    if channel == 3:
        return 1 - m
    return np.where(m > 0, 1 - lin[..., channel] / np.maximum(m, 1e-6), 0)


def screen_dot(ox, oy, coverage, cell):
    """One dot of a screen: 1 inside the disc whose area is coverage of the cell, soft by a pixel."""
    r = np.sqrt(coverage / np.pi) * cell
    return np.clip(r - np.hypot(ox, oy) * cell + 0.5, 0, 1) * np.minimum(2 * r, 1)


def ink(soft, degrees, channel, cell):
    """The ink of one screen turned by degrees, (h, w): a dot in each cell, its size from the colour at the cell's centre."""
    h, w = soft.shape[:2]
    x, y = pixel_grid(soft)
    c, s = np.cos(np.radians(degrees)), np.sin(np.radians(degrees))
    qx, qy = (c * x + s * y) / cell, (-s * x + c * y) / cell
    fx, fy = np.floor(qx), np.floor(qy)
    cx, cy = (fx + 0.5) * cell, (fy + 0.5) * cell
    ix = np.clip(np.floor(c * cx - s * cy), 0, w - 1).astype(int)
    iy = np.clip(np.floor(s * cx + c * cy), 0, h - 1).astype(int)
    return screen_dot(qx - fx - 0.5, qy - fy - 0.5, np.clip(coverage_of(soft[iy, ix], channel), 0, 1), cell)


def halftone(img, cell, inks):
    """img printed with dot screens, (h, w, 3) in sRGB: cyan, magenta, yellow and black, or one black ink."""
    soft = blur(srgb_to_linear(img[..., :3]), 0.25 * cell)
    if inks == "Black only":
        return linear_to_srgb(np.repeat((1 - ink(soft, 45, LUMA, cell))[..., None], 3, axis=-1))
    dots = np.dstack([ink(soft, SCREEN[channel], channel, cell) for channel in range(3)])
    return linear_to_srgb((1 - dots) * (1 - ink(soft, SCREEN[3], 3, cell))[..., None])'''

CONSTANTS_NP = f'''\
from pathlib import Path

K = {K}                              # the second blur is K times wider
PRESSURE, LIGHTEST = {PRESSURE}, {LIGHTEST}    # the hatching's ink per layer and where its first layer starts
BAND = {BAND}                          # the lightness a hatching layer needs to go from nothing to full ink
TURN = {TURN!r}      # each hatching layer's angle from the first
BASE = {BASE!r}       # the direction of the strokes in each texture of STROKES, in degrees
SCREEN = (15.0, 75.0, 0.0, 45.0)     # the angles of the cyan, magenta, yellow and black screens
LUMA = 4                             # the one ink of a black and white print

try:
    HERE = Path(__file__).parent         # in Krita, the folder of effect.py
except NameError:
    HERE = Path("imgs/5")                # in the notebook, the lesson's pictures
STROKES = np.load(HERE / "hatch_strokes.npz")["strokes"] / 255.0   # (512, 512, 3): Dense, Wavy and Long, 0 for ink'''

PARAMS_NP = f'''\
PARAMS = {{
    "style": ["Toon", "Ink", "Hatching", "Halftone"],
    "sigma": ({SIGMA}, 0.3, 4.0),
    "p": ({P}, 0.0, 100.0),
    "epsilon": ({EPSILON}, 0.0, 1.0),
    "phi": ({PHI}, 0.0, 100.0),
    "levels": ({LEVELS}, 2, 12),
    "scale": ({SCALE}, 0.4, 2.0),
    "angle": ({ANGLE}, 0.0, 180.0),
    "on_photo": False,
    "cell": ({CELL}, 4.0, 24.0),
    "inks": ["CMYK", "Black only"],
}}
UNITS = {{"sigma": "px", "cell": "px"}}        # the plugin's scaled preview shrinks both with the picture'''

APPLY_NP = '''\
def apply(img, style, sigma, p, epsilon, phi, levels, scale, angle, on_photo, cell, inks):
    out = img.copy()
    if style == "Toon":
        out[..., :3] = toon(img, xdog(lightness(img), sigma, p, epsilon, phi), levels)
    elif style == "Ink":
        out[..., :3] = xdog(lightness(img), sigma, p, epsilon, phi)[..., None]
    elif style == "Hatching":
        L = lightness(img)
        paper = 0.5 + 0.5 * img[..., :3] if on_photo else 1.0
        out[..., :3] = paper * (hatch(L, scale, angle) * xdog(L, sigma, p, epsilon, phi))[..., None]
    else:
        out[..., :3] = halftone(img, cell, inks)
    return out'''

# The goal, one kernel with all four styles. It is not the code the lesson teaches: the blurs and the
# halftone's colour average sample a few points instead of every pixel, so a slider move stays fast.
GOAL = f"""\
%%gmacs "chelsea" -> "Goal" strokes=hatch_strokes halo=0
import linear_srgb_color_space
import oklab_color_space

image strokes: readonly

uniform int style: hint_enum("Toon", "Ink", "Hatching", "Halftone") = 0
uniform float line_detail: hint_range(0.5, 3) = {SIGMA}
uniform float line_threshold: hint_range(0, 1) = {EPSILON}
uniform float line_softness: hint_range(0, 100) = {PHI}
uniform int toon_levels: hint_range(2, 12) = {LEVELS}
uniform float hatching_scale: hint_range(0.4, 2) = {SCALE}
uniform float hatching_angle: hint_range(0, 180) = {ANGLE}
uniform bool hatching_on_photo = false
uniform float halftone_cell: hint_range(4, 24) = {CELL}
uniform bool halftone_black_only = false

const int TOON = 0
const int INK = 1
const int HATCHING = 2
const int HALFTONE = 3
const int LUMA = 4
const ivec2 SIZE = ivec2({WIDTH}, {HEIGHT})
const float K = {K}
const float P = {P}
const float PRESSURE = {PRESSURE}
const float LIGHTEST = {LIGHTEST}
const float BAND = {BAND}
const int PEN = 0                   # the Dense texture
const float TILE = {TILE:.1f}
const float BASE[3] = float[3]({_BASE})
const float TURN[4] = float[4]({_TURN})
const float SCREEN[4] = float[4](15.0, 75.0, 0.0, 45.0)


def light(ivec2 p) -> float:
    ivec2 q = clamp(p, ivec2(0), SIZE - 1)
    return linear_srgb_to_oklab(srgb_to_linear_srgb(src[q].rgb)).x


# The XDoG drawing, 0 for ink and 1 for paper. Two Gaussian blurs of the lightness at once, k times
# apart. A wide blur reads every second or third pixel only, so a pixel costs about 300 reads.
def lines(ivec2 at) -> float:
    float wide = K * line_detail
    int reach = int(ceil(3.0 * wide))
    int step = max(1, (reach + 8) / 9)
    int n = reach / step
    float near = 3.0 * line_detail
    vec2 total = vec2(0.0)
    vec2 weight = vec2(0.0)
    for j in range_inclusive(-n, n):
        for i in range_inclusive(-n, n):
            vec2 d = vec2(float(i * step), float(j * step))
            float d2 = dot(d, d)
            vec2 w = exp(-d2 / (2.0 * vec2(line_detail * line_detail, wide * wide)))
            if abs(d.x) > near or abs(d.y) > near:
                w.x = 0.0
            total += w * light(at + ivec2(i * step, j * step))
            weight += w
    vec2 g = total / weight
    float s = (1.0 + P) * g.x - P * g.y
    if s >= line_threshold:
        return 1.0
    return 1.0 + tanh(line_softness * (s - line_threshold))


# The photo with its lightness rounded to toon_levels steps and darkened by the lines.
def toon(ivec2 at) -> vec3:
    vec3 lab = linear_srgb_to_oklab(srgb_to_linear_srgb(src[at].rgb))
    float n = float(toon_levels - 1)
    lab.x = floor(clamp(lab.x, 0.0, 1.0) * n + 0.5) / n
    lab *= lines(at)
    vec3 rgb = clamp(oklab_to_linear_srgb(lab), vec3(0.0), vec3(1.0))
    return linear_srgb_to_srgb(rgb)


# The lightness around a pixel, a Gaussian of 2 pixels.
def tone(ivec2 at) -> float:
    float total = 0.0
    float weight = 0.0
    for dy in range_inclusive(-6, 6):
        for dx in range_inclusive(-6, 6):
            float w = exp(-float(dx * dx + dy * dy) / 8.0)
            total += w * light(at - ivec2(dx, dy))
            weight += w
    return total / weight


{HATCH_TEXTURE.format(pen="PEN", scale="hatching_scale")}


# Four turned layers of the dense hatch texture, each starting at a darker lightness, and the lines on top.
def hatching(ivec2 at) -> vec3:
    vec2 p = vec2(at) + 0.5
    float t = tone(at)
    float open = 1.0
    for i in range(4):
        float s = clamp((LIGHTEST - BAND * float(i) - t) / BAND, 0.0, 1.0)
        open *= 1.0 - layer_ink(p, hatching_angle + TURN[i], PRESSURE * s)
    open *= lines(at)
    if hatching_on_photo:
        return mix(vec3(1.0), src[at].rgb, 0.5) * open
    return vec3(open)


def rotate(vec2 p, float degrees) -> vec2:
    float a = radians(degrees)
    return vec2(cos(a) * p.x + sin(a) * p.y, -sin(a) * p.x + cos(a) * p.y)


# The linear colour around a point, a Gaussian of a quarter cell sampled on a grid of 5 by 5 points.
def around(vec2 centre) -> vec3:
    float sigma = 0.25 * halftone_cell
    vec3 total = vec3(0.0)
    float weight = 0.0
    for j in range_inclusive(-2, 2):
        for i in range_inclusive(-2, 2):
            float w = exp(-float(i * i + j * j) / 2.0)
            ivec2 q = clamp(ivec2(floor(centre + sigma * vec2(float(i), float(j)))), ivec2(0), SIZE - 1)
            total += w * srgb_to_linear_srgb(src[q].rgb)
            weight += w
    return total / weight


# How much of the paper an ink has to cover. Channels 0 to 2 are cyan, magenta and yellow with the
# black taken out, 3 is the black, LUMA is the one ink of a black and white print.
def coverage_of(vec3 lin, int channel) -> float:
    float m = max(lin.r, max(lin.g, lin.b))
    if channel == LUMA:
        return 1.0 - dot(lin, vec3(0.2126, 0.7152, 0.0722))
    if channel == 3:
        return 1.0 - m
    if m <= 0.0:
        return 0.0
    return 1.0 - lin[channel] / m


# One dot of a screen, 1 inside the disc whose area is coverage of the cell, soft by a pixel.
def screen_dot(vec2 offset, float coverage) -> float:
    float r = sqrt(coverage / 3.14159265) * halftone_cell
    return clamp(r - length(offset) * halftone_cell + 0.5, 0.0, 1.0) * min(2.0 * r, 1.0)


def ink(vec2 p, float degrees, int channel) -> float:
    vec2 q = rotate(p, degrees) / halftone_cell
    vec2 centre = rotate((floor(q) + 0.5) * halftone_cell, -degrees)
    return screen_dot(fract(q) - 0.5, clamp(coverage_of(around(centre), channel), 0.0, 1.0))


def halftone(ivec2 at) -> vec3:
    vec2 p = vec2(at) + 0.5
    if halftone_black_only:
        return vec3(linear_srgb_to_srgb(vec3(1.0 - ink(p, 45.0, LUMA))))
    vec3 dots = vec3(ink(p, SCREEN[0], 0), ink(p, SCREEN[1], 1), ink(p, SCREEN[2], 2))
    return linear_srgb_to_srgb((1.0 - dots) * (1.0 - ink(p, SCREEN[3], 3)))


def pixel(ivec2 at) -> vec4:
    float a = src[at].a
    match style:
        case TOON:
            return vec4(toon(at), a)
        case INK:
            return vec4(vec3(lines(at)), a)
        case HATCHING:
            return vec4(hatching(at), a)
        case HALFTONE:
            return vec4(halftone(at), a)"""


def answer(snippet, lang="python"):
    """A solution block's code fence."""
    return f"```{lang}\n{snippet}\n```"



# --- Title --------------------------------------------------------------------
md(r"""
# Lekce 5: Stylizace, kresba tuší a kreslený vzhled

Na konci lekce budete mít v Kritě filtr se čtyřmi styly: kresbu tuší, kreslený obrázek s plochými barvami a obrysy, šrafování jako v rytině a barevný tiskový rastr jako v novinách. Postavíte ho z věcí, které už umíte: dvou rozmazání z lekce 3, jejich rozdílu, posterizace z lekce 1 a tečkování z lekce 1, jen s tečkami, které mají velikost. Nejvíc času strávíte s Kuwaharovým filtrem, který z fotky udělá malbu: napíšete ho, uvidíte jeho zobecněnou verzi s měkkými výsečemi a natočíte ji podél hran fotky. V nepovinných sekcích si vyzkoušíte čáry vedené podél hran a skicu tužkou.

Spusťte buňku. Otevře v Sáře nový dokument v sRGB s plátnem 902 × 600, v něm texturu tahů pro šrafování jako vrstvu `hatch_strokes` a nad ní testovací fotku jako vrstvu `chelsea`.
""")

code(f"""
import sys
sys.path.insert(0, "lib")            # sara.py and its helpers live in lib/
import numpy as np
import sara

doc, layer, pixels = sara.init(width={WIDTH}, height={HEIGHT})  # a canvas the size of the photo
strokes = doc.import_image("imgs/5/hatch_strokes.png") # a layer called "hatch_strokes", the hatching's texture
photo = doc.import_image("imgs/5/chelsea.png")         # a layer called "chelsea"
""")

md(r"""
<details><summary>📖 Nové funkce v této lekci</summary>

**Kernel v buňce `%%gmacs`**

| Zápis | Co dělá | Sekce |
|---|---|---|
| `tanh(x)` | hyperbolický tangens, plynulý schod od −1 do 1 | 2 |
| `image lines: readonly` a `lines=XDoG` na prvním řádku | druhý vstup celého kernelu, vrstva `XDoG` pod jménem `lines` | 3 |
| `int levels` pod `params:` a `levels=5` na prvním řádku | celočíselný parametr celého kernelu a jeho hodnota | 3 |
| `vec4 m[8]` a `m[k]` | pole osmi hodnot v kernelu a jeho prvek | 5 |
| `const vec2 AXIS[8] = vec2[8](...)` | pevné pole vektorů | 5 |
| `pow(x, y)` | $x$ na $y$ | 5 |
| `atan(y, x)` | úhel vektoru $(x, y)$ v radiánech, od −π do π | 6 |
| `image flow: readonly` a `flow=Flow halo=0` v kernelu s funkcí `pixel` | druhý vstup i v krátkém kernelu, s `halo=0` | 6, 7 |
| `mod(x, y)` | zbytek po dělení, kladný i pro záporné `x`, takže textura se opakuje | 7 |
| `lin[channel]` | složka vektoru podle čísla, které se spočítá za běhu | 7, 8 |

**NumPy**

| Volání | Co dělá | Sekce |
|---|---|---|
| `np.tanh(a)` | hyperbolický tangens po prvcích | 10 |
| `np.meshgrid(x, y)` | dvě pole `(h, w)` se souřadnicemi $x$ a $y$ každého pixelu | 10 |
| `a % 1.0` | zlomková část po prvcích, jako `fract` v kernelu | 10 |
| `np.hypot(x, y)` | délka vektoru po prvcích | 10 |
| `np.load(path)["strokes"]` | načte pole uložené v souboru `.npz` | 10 |
| `soft[iy, ix]` | z pole vybere hodnotu na každé dvojici souřadnic najednou | 10 |

</details>
""")

md(r"""
## Cíl lekce

Cíl je jeden kernel se čtyřmi styly. Předpona parametru říká, kterého stylu se týká: `line_` platí pro `Toon` a `Ink`, `toon_` jen pro `Toon`, `hatching_` pro `Hatching` a `halftone_` pro `Halftone`. Aby se posuvníky hýbaly plynule, počítá cíl rozmazání a průměrování barvy z méně bodů, než budete číst vy, takže vypadá skoro stejně jako filtr z lekce, ale kód je jiný.
""")

code(GOAL, hidden=True)

# --- Brainstorming --------------------------------------------------------------
md(r"""
## Jak byste to udělali?

V cíli vyberte styl `Ink`. Fotka se změní na černé čáry na bílém papíře. Jak byste takové čáry z fotky dostali, když kernel zná jen pixel a jeho okolí?

<details><summary>💭 Nápady</summary>

Dobrá kresba tuší splní tři věci: čára je tam, kde se světlost rychle mění, a ne všude, kde je tmavo, čáry jsou souvislé a tenké a zrnitá textura srsti z nich nedělá šum. Každý pixel to musí poznat jen ze svého okolí.

<details><summary>Práh světlosti: tmavé pixely černé, světlé bílé</summary>

Nehodí se. Práh najde tmavé plochy, ne hrany. Oko a nos vyjdou jako černé skvrny, a jakmile práh posunete, srst se rozpadne na zrnitou mapu stínů. Kresba tuší ale kreslí obrysy, ne plochy.

@img(idea_threshold.png, 900, Práh světlosti 0.35 nechá jen oči a nos, práh 0.6 dá zrnitou mapu stínů, v obou případech plochy místo obrysů)

</details>

<details><summary>Sobelův operátor a práh</summary>

Skoro. Sobel z lekce 3 měří, jak rychle se světlost mění, a práh vybere největší změny. Na surové fotce ale vychází i každý chlup, a tak je kresba zrnitá. Po rozmazání jsou čáry klidnější, ale tlusté a bez ladění: velikost detailu, který se ještě počítá jako hrana, určuje jediné číslo, $\sigma$, a tvar čáry nejde měnit. Sekce 1 a 2 to řeší rozdílem dvou rozmazání.

@img(idea_sobel.png, 900, Sobel s prahem dává zrnitou kresbu, po rozmazání čistší ale tlusté dvojité čáry)

</details>

<details><summary>Rozmazat fotku a odečíst ji od originálu</summary>

Ano, a přesně to je sekce 1, jen s dvěma rozmazáními různé šířky místo jednoho. S jedním by zůstaly všechny detaily menší než $\sigma$, i šum.
</details>

<details><summary>Cannyho detektor hran</summary>

Dává nejlepší tenké čáry, ale pracuje po krocích přes celý obrázek: ztenčí hrany a spojí je prahem s hysterezí, který sleduje řetězy pixelů. Pixel by musel znát výsledek sousedů, a to kernel neumí. Souvislé čáry dají i čáry podél toku v sekci 6, a to bez sledování řetězů.
</details>

<details><summary>Fotku „vydělit“ její vlastním rozmazáním</summary>

To je trik z Photoshopu zvaný *color dodge*, který z fotky udělá skicu tužkou. Je to nepovinná sekce 9.
</details>

</details>

### A jak by fotka vypadala jako kreslený film?

Přepněte v cíli na `Toon`. Barvy jsou ploché a kolem nich jsou obrysy. Obrysy už máme, a co ty ploché plochy?

<details><summary>💭 Nápady</summary>

<details><summary>Posterizace z lekce 1</summary>

Funguje a je to základ sekce 3. Na fotce s texturou ale každý pixel padne na jednu nebo druhou úroveň, takže srst je zrnitá. Rozmazání před posterizací zrno odstraní, jenže rozmaže i hrany, které mají zůstat ostré.

@img(idea_posterise.png, 900, Posterizace fotky je zrnitá, po rozmazání hladká ale s rozmazanými okraji)

</details>

<details><summary>Vyhladit plochy a nechat hrany</summary>

Přesně to dělá Kuwaharův filtr v sekcích 4 až 6.
</details>

</details>

### A jak by šla fotka nakreslit šrafami nebo tečkami?

Přepněte v cíli na `Hatching` a `Halftone`. Šrafy jsou čáry, tmavší místa mají hustší, a rastr je mřížka teček, tmavší místa mají větší.

<details><summary>💭 Nápady</summary>

Dobrý nápad musí mít **velikost nebo hustotu značky**, kterou jde zvolit, a ne jen jeden pixel.

<details><summary>Rozptyl z lekce 1 (Bayer)</summary>

Dělá tečky podle světlosti, ale každá je velká jeden pixel a jejich velikost nejde ovlivnit. Vypadá jako zrnění, ne jako tisk.

@img(idea_dither.png, 520, Bayer dithering dává jemné zrnění, tečky jsou jen jeden pixel velké)

</details>

<details><summary>Čáry, kterých je víc, čím je tma</summary>

Ano, to je šrafování. Jedna sada čar ale dá jen dvě úrovně, a tak se vrství víc sad v různých směrech. Sekce 7.
</details>

<details><summary>Mřížka teček s poloměrem podle světlosti</summary>

Ano, rastr. Pro barvu se tiskne čtyřmi barvami zvlášť, každá s vlastní mřížkou. Sekce 8.
</details>

</details>
""")

# --- 1. DoG -----------------------------------------------------------------------
md(r"""
## 1. Rozdíl dvou rozmazání

Potřebujeme místa, kde se světlost rychle mění, a pokud možno jen ty, které odpovídají zvolené velikosti detailu. Sobel a práh to neumí naladit. Rozmazání z lekce 3 je dolní propust: nechá velké tvary a odstraní detaily menší než $\sigma$. Dvě rozmazání s různou $\sigma$ odstraní různě velké detaily, a jejich **rozdíl** (*difference of Gaussians*, DoG) nechá jen detaily mezi oběma velikostmi. Je to **pásmová propust** (*band pass*): ve spektru z lekce 4 ztlumí nízké i vysoké frekvence a nechá pásmo mezi nimi:

$$D = G_\sigma * L - G_{k\sigma} * L, \qquad k \approx 1.6$$

Ve spektru je každé rozmazání dolní propust, Gaussova křivka $e^{-2\pi^2 \sigma^2 f^2}$ z lekce 4. Každou frekvenci ztlumí na svůj díl a širší rozmazání padá k nule dřív. Ve schématu je spektrum nakreslené jako sloupce ekvalizéru a barevná část sloupce je to, co rozmazání nechá. Nízké frekvence nechají obě rozmazání skoro celé, a tak se v rozdílu odečtou. Vysoké frekvence obě utlumí. Zbude pásmo mezi nimi:

@img(dog_spectrum.png, 900, Schéma spektra jako sloupce ekvalizéru. Dolní propust rozmazání G sigma nechá nízké a střední frekvence, užší dolní propust širšího rozmazání G k sigma jen nízké, a jejich rozdíl nechá jen pásmo uprostřed, nízké i vysoké frekvence zmizí)

Takhle to vypadá na fotce kočky. Rozmazání je konvoluce a ta je ve spektru násobení, jako v lekci 4. Spektrum jádra DoG je **prstenec**: uprostřed, kde fotka nese velké tvary, je tmavé, a za prstencem také. Spektrum fotky po vynásobení přijde o jasný střed i o okraj. Každé ze spekter tu má vlastní jas, takže jejich jas neporovnávejte.

Vpravo je průměrná amplituda v kruzích stejné frekvence, celé spektrum jako jedna křivka. Fotka má na nízkých frekvencích mnohem víc energie než na vysokých. Z DoG na ní proto zbude skoro rovné pásmo: detaily od několika pixelů po několik desítek, všechny skoro stejně silné. Přerušovaná kružnice ve spektru jádra je frekvence, kterou DoG s výchozí $\sigma$ propustí nejvíc, vlna s periodou asi 9 pixelů. Z fotky ale nejvíc zbude o kus níž, kde má fotka víc energie.

@img(dog_photo_spectrum.png, 900, Nahoře světlost kočky konvolvovaná s jádrem DoG dává obrysy, dole spektrum fotky vynásobené prstencem spektra jádra a vpravo průměrná amplituda podle frekvence, kde fotka klesá a po DoG zbude rovné pásmo zhruba od 0.02 do 0.14 periody na pixel)

Na hraně je $D$ kladné na světlé straně a záporné na tmavé, uprostřed plochy nula. Podobně vidí hrany i sítnice: buňky reagují na rozdíl středu a okolí, a Marr a Hildreth z toho v roce 1980 udělali detektor hran.

@img(dog_profile.png, 900, Dvě Gaussovy křivky různé šířky, jejich rozdíl ve tvaru mexického klobouku a odezva rozdílu na schodovou hranu s překmity na obou stranách)

<details><summary>📖 Proč rozdíl dvou rozmazání najde hrany</summary>

Je to skoro **Laplaceův operátor** rozmazaného obrázku, druhá derivace z lekce o konvoluci. Rozmazání s rostoucím $\sigma$ se řídí rovnicí vedení tepla: změna Gaussova jádra s $\sigma$ je jeho Laplace, $\partial G_\sigma / \partial \sigma = \sigma\, \nabla^2 G_\sigma$. Rozdíl pro blízká $\sigma$ a $k\sigma$ je derivace krát krok:

$$G_{k\sigma} - G_\sigma \approx (k\sigma - \sigma)\, \frac{\partial G_\sigma}{\partial \sigma} = (k - 1)\, \sigma^2\, \nabla^2 G_\sigma$$

$$D \approx -(k - 1)\, \sigma^2\, \nabla^2 (G_\sigma * L)$$

DoG je tedy záporný Laplace rozmazané světlosti (*Laplacian of Gaussian*, LoG), až na násobek. Rozmazání napřed potlačí šum, který by druhá derivace jinak zesílila nejvíc. Marr a Hildreth hledali hrany jako místa, kde LoG prochází nulou, a s $k \approx 1.6$ je DoG tvarem LoG nejblíž.
</details>

Spusťte buňku níže. Její kernel je rozmazání z lekce 3, jen spočítá obě rozmazání světlosti OKLab L najednou, a tak má kód sbalený. Uloží je do jedné vrstvy `Blurs`: $G_\sigma$ do červené, $G_{k\sigma}$ do zelené a samotnou světlost do modré. Další kernely ji čtou jako tři čísla, ne jako barvu. Na plochách jsou všechna tři čísla skoro stejná, a tak vrstva vypadá šedě, s barevnými lemy u hran.
""")

code(BLURS, hidden=True)

md(r"""
### 🎯 Úkol 1: DoG

Vzorec je výše. Spočítejte rozdíl červené a zelené složky vrstvy `Blurs`, vynásobte ho `gain` a přičtěte k šedé 0.5, aby byly vidět kladné i záporné hodnoty:

$$\text{výsledek} = 0.5 + \text{gain} \cdot (G_\sigma - G_{k\sigma})$$

<details><summary>💡 Nápověda</summary>

`b.r` je $G_\sigma$, `b.g` je $G_{k\sigma}$. Výsledek je šedý, `vec3` ze tří stejných čísel.
</details>

<details><summary>🔑 Řešení</summary>

""" + answer(SOLUTION_DOG) + r"""
</details>
""")

code(DOG, solve=[(DOG_STUB, SOLUTION_DOG)])

md(r"""
<details><summary>❓ Otázka: co dělá <code>sigma</code>?</summary>

Zvětšete `sigma` v buňce `Blurs` na 3 a pak ji zmenšete na 0.5. Jak se změní, které hrany DoG najde? Kernel `DoG` po změně spusťte znovu. Nakonec spusťte buňku `Blurs` znovu, aby měla zase výchozí `sigma` 1.5.

<details><summary>🔑 Odpověď</summary>

S velkou $\sigma$ zůstanou jen obrysy velkých tvarů, hlava a uši, a srst zmizí. S malou $\sigma$ najde DoG i jednotlivé chlupy a šum. $\sigma$ volí velikost detailu, který se počítá jako hrana, a DoG je proto pásmová propust.

</details>

</details>
""")

# --- 2. XDoG ----------------------------------------------------------------------
md(r"""
## 2. XDoG: čáry jako tuší

DoG je šedý obrázek kolem nuly, kresba tuší ale potřebuje černou na bílé. Zkusit prostý práh na $D$ nestačí: dá jen tenké čáry konstantní šířky, bez plynulých stínů. Winnemöller, Kyprianidis a Olsen proto v [článku z roku 2012](https://users.cs.northwestern.edu/~sco590/winnemoeller-cag2012.pdf) rozšířili DoG o dvě úpravy (*eXtended DoG*, XDoG). Myšlenky tohoto a následujících sekcí (XDoG, čáry podél hran, šrafování) jsou z videa o Difference of Gaussians, které natočil Acerola (Garrett Gunnell), a z jeho repozitáře [Post-Processing](https://github.com/GarrettGunnell/Post-Processing). Kód je tu napsaný znovu po svém.

Nejdřív se zesílený rozdíl přičte k rozmazanému obrázku, což je zaostření z lekce 3:

$$S = (1 + p)\, G_\sigma * L - p\, G_{k\sigma} * L = G_\sigma * L + p\, D$$

Pak $S$ projde **měkkým prahem**: od $\varepsilon$ výš je papír bílý, pod $\varepsilon$ klesá plynulý schod k černé, strmý podle $\varphi$:

$$T(S) = \begin{cases} 1 & S \ge \varepsilon \\ 1 + \tanh\!\big(\varphi\,(S - \varepsilon)\big) & S < \varepsilon \end{cases}$$

@img(xdog_curve.png, 760, Měkký práh T podle S pro několik strmostí phi, od plynulého přechodu po ostrý schod)

S velkým $\varphi$ je práh ostrý a obrázek černobílý jako dřevoryt. S malým $\varphi$ zůstanou v tmavých místech šedé tóny jako kresba uhlem.

### 🎯 Úkol 2: XDoG

Napište kernel podle vzorců výše.

<details><summary>💡 Nápověda</summary>

1. `float s = (1.0 + p) * b.r - p * b.g`.
2. Výsledek je 1, a jen když je `s` menší než `epsilon`, spočítá se `tanh`.
</details>

<details><summary>🔑 Řešení</summary>

""" + answer(SOLUTION_XDOG) + r"""
</details>
""")

code(XDOG, solve=[(XDOG_STUB, SOLUTION_XDOG)])

md(r"""
Vrstva `XDoG` má vypadat jako levý horní obrázek s výchozími hodnotami, ostatní ukazují, co dělají posuvníky.

@img(xdog_params.png, 900, Šest variant kresby tuší s kočkou s různými hodnotami sigma, p, epsilon a phi)

<details><summary>❓ Otázka: co se stane s <code>p = 0</code> a proč vypadá <code>p = 60</code> s <code>epsilon = 0.9</code> jako negativ?</summary>

<details><summary>🔑 Odpověď</summary>

S $p = 0$ je $S = G_\sigma * L$, rozmazaná světlost, a XDoG je jen práh světlosti: tmavé plochy černé, světlé bílé, žádné obrysy. Velké $p$ zesílí rozdíl, takže na světlé straně hran je $S$ mnohem větší než 1 a na tmavé záporné. S $\varepsilon = 0.9$ je skoro každá plocha pod prahem a zčerná. Bílé zůstanou jen světlé strany hran, které $p$ vytáhlo nad $\varepsilon$: bílé čáry na černém, jako negativ kresby.

</details>

</details>
""")

# --- 3. Toon ----------------------------------------------------------------------
md(r"""
## 3. Kreslený vzhled

Kreslený vzhled (*toon shading*) napodobuje kreslený film: málo odstínů a černé obrysy. Odstíny dá posterizace světlosti z lekce 1, obrysy XDoG. Kernel teď čte **dvě vrstvy**: fotku jako `src` a čáry jako `lines`. Funkce `pixel` umí jen jeden vstup, a tak je kernel napsaný celý, jako sdílený průchod v lekci 3. Řádek `image lines: readonly` přidá druhý obrázek a `lines=XDoG` na prvním řádku buňky říká, která vrstva to je.

@img(toon_steps.png, 900, Fotka kočky, její posterizovaná světlost, čáry XDoG a obojí dohromady jako kreslený obrázek)

Kernel je hotový. Světlost `lab.x` se zaokrouhlí na `levels` úrovní jako v lekci 1 a celé `lab` se vynásobí hodnotou čáry `ink`, takže barva se u čáry ztmaví i odbarví:

$$L' = \frac{\lfloor L\,(n - 1) + 0.5 \rfloor}{n - 1}, \qquad \text{barva} = (L',\, a,\, b) \cdot \text{ink}$$

Spusťte ho a zkuste `levels` v prvním řádku buňky (`levels=5`).
""")

code(TOON)

md(r"""
<details><summary>❓ Otázka: srst kočky je po posterizaci zrnitá. Proč a co by pomohlo?</summary>

<details><summary>🔑 Odpověď</summary>

Světlost srsti se mění pixel od pixelu kolem hranice dvou úrovní, a každý pixel se zaokrouhlí jinam. Pomůže fotku před posterizací vyhladit tak, aby plochy byly hladké a hrany zůstaly ostré. Gaussovo rozmazání by rozmazalo i hrany, a tak přichází Kuwaharův filtr.

</details>

</details>
""")

# --- 4. Kuwahara ------------------------------------------------------------------
md(r"""
## 4. Kuwahara: fotka jako malba

Kuwaharův filtr z roku 1976 vyhladí plochy a hrany nechá ostré. Kolem pixelu vezme čtyři čtverce, každý s pixelem v jednom rohu. Spočítá v každém průměrnou barvu a rozptyl světlosti, a pixel dostane průměr čtverce s **nejmenším rozptylem**, toho nejklidnějšího. U hrany je to čtverec, který leží celý na jedné straně, a hrana se proto nerozmaže. Výsledek vypadá jako olejomalba, s plochými tahy štětce.

@img(kuwahara.png, 900, Čtyři čtverce kolem pixelu na hraně, ten s nejmenším rozptylem zvýrazněný, a výřez fotky před filtrem a po něm)

Rozptyl $\sigma^2$ je průměrný čtverec odchylky od průměru $\mu$, kde $E$ znamená průměr přes $n$ pixelů čtverce. Po roznásobení vyjde průměr čtverců minus čtverec průměru. Tenhle tvar kernel spočítá v jednom průchodu, protože průměr nepotřebuje znát předem:

$$\sigma^2 = E\big[(l - \mu)^2\big] = E[l^2] - \mu^2 = \frac{1}{n}\sum l^2 - \Big(\frac{1}{n}\sum l\Big)^2, \qquad \mu = E[l] = \frac{1}{n}\sum l$$

### 🎯 Úkol 3: Kuwahara

Doplňte funkci `quadrant`. Čtverec má stranu `radius + 1` a vede od `at` ve směru `towards`: pixel `at + towards * ivec2(dx, dy)` pro `dx` a `dy` od 0 do `radius`. Vrací průměrnou barvu v lineárním RGB a ve složce `.a` rozptyl světlosti $l$, složky L barvy v OKLab, `linear_srgb_to_oklab(c).x`. Funkce `calmer` a `pixel` jsou hotové.

Proč světlost a ne jas z lineárního RGB: jas roste se světlem, ale oko vidí poměry, a tak stejně viditelné zrno dá ve světlých místech mnohem větší rozptyl jasu než ve stínu. Filtr by pak ve stínech skoro nehladil. Světlost OKLab je stupnice, na které jsou stejně velké rozdíly stejně viditelné všude.

<details><summary>💡 Nápověda</summary>

1. Tři součty: barev `total`, světlostí `s1` a čtverců světlostí `s2`.
2. Barvu převeďte do lineárního RGB hned při čtení.
3. Počet pixelů je `(radius + 1) * (radius + 1)`, ve `float`.
</details>

<details><summary>🔑 Řešení</summary>

""" + answer(SOLUTION_QUADRANT) + r"""
</details>
""")

code(KUWAHARA, solve=[(QUADRANT_STUB, SOLUTION_QUADRANT)])

md(r"""
<details><summary>📖 Kreslený vzhled z malby a multi-pass</summary>

V buňce kernelu `Toon` změňte první řádek na

```
%%gmacs "Kuwahara" -> "Toon" lines=XDoG levels=5
```

a spusťte ji znovu. Zkuste také `Blurs` z vrstvy `Kuwahara`, aby i čáry byly klidnější: první řádek `%%gmacs "Kuwahara" -> "Blurs" halo=32` a pak znovu `XDoG` a `Toon`. Tak vypadá multi-pass pipeline: každý kernel čte vrstvu, kterou zapsal předchozí.

@img(pipeline.png, 900, Řetěz vrstev lekce: fotka, Kuwahara, rozmazání, XDoG a toon, se šipkami od vrstvy ke kernelu, který ji čte)

</details>

<details><summary>❓ Otázka: proč se s <code>radius = 8</code> objeví hranaté skvrny?</summary>

<details><summary>🔑 Odpověď</summary>

Čtverce mají rovné strany a pevné směry, takže malba se skládá z kousků čtverců. A pixel bere průměr jediného čtverce: když o pixel vedle vyhraje jiný čtverec, barva skokem přeskočí. Obojí řeší další sekce.

</details>

</details>
""")

# --- 5. Generalized Kuwahara ------------------------------------------------------
md(r"""
## 5. Generalized Kuwahara: měkké výseče

Klasická Kuwahara má dvě slabiny, obě dobře vidět s velkým `radius`. Čtverce mají rovné strany, takže malba se skládá z hranatých kousků. A pixel vezme průměr jen jednoho čtverce, takže když o pixel vedle vyhraje jiný čtverec, barva přeskočí. Papari, Petkov a Campisi filtr v roce 2007 zobecnili (*generalized Kuwahara*) a změnili obojí:

1. Místo čtyř čtverců je kolem pixelu kruh o poloměru `radius`, rozdělený na **osm výsečí**. Výseče nemají ostré hranice, sousední se trochu překrývají a váha bodu plynule klesá k okraji kruhu.
2. Místo jedné vítězné výseče se zprůměrují **všechny**, každá s vlivem podle toho, jak je klidná. Klidná výseč má na výsledek velký vliv, neklidná skoro žádný.

@img(kuwahara_sectors.png, 1000, Čtyři čtverce klasické Kuwahary, váha jedné měkké výseče jako obrázek a osm výsečí přes sebe v kruhu)

**Váha výseče.** Bod v okolí pixelu má posun $d$ v pixelech. V kruhu o poloměru 1 je to $v = d / \text{radius}$. Výseč $k$ má osu $a_k$ pod úhlem $45° \cdot k$ a váhu jí dává vnitřek paraboly, která se otevírá podél osy:

$$z_k = v \cdot a_k + \zeta - \eta\, (v \cdot a_k^\perp)^2, \qquad w_k = \max(z_k,\, 0)^2$$

$v \cdot a_k$ je vzdálenost bodu podél osy a $v \cdot a_k^\perp$ napříč, $a_k^\perp$ je osa otočená o 90°. Čím dál leží bod od osy do strany, tím víc mu parabola ubere, až na nulu. $\zeta = 0.1$ posune všechny paraboly kousek za střed, takže pixel uprostřed patří trochu do každé výseče. $\eta$ je zvolené tak, aby váha na okraji kruhu skončila $3\pi/16$ od osy, tedy 33.75°. Výseč je široká 45°, takže se se sousední na každé straně překrývá o 11.25°. Druhá mocnina dá okraji výseče měkký náběh.

Osm vah se v každém bodě vydělí svým součtem, aby se bod mezi výseče rozdělil celý, a vynásobí $e^{-|v|^2}$, takže body u okraje kruhu váží méně.

<details><summary>📖 Proč parabola a ne úhel bodu</summary>

Papari a kol. dostali měkké výseče tak, že ostrou výseč rozmazali Gaussem, a váhy si předpočítali do textury. Kyprianidis a kol. je v roce 2010 nahradili parabolou výše, která vyjde skoro stejně a počítá se jen násobením. Úhel bodu by potřeboval `atan` a ostrá hranice výsečí by v malbě nechala čáry.
</details>

**Průměr a rozptyl výseče** se počítají jako v sekci 4, jen s vahami. Průměrná barva je $m_k = \sum w_k\, c \,/\, \sum w_k$ pro barvy $c$ v lineárním RGB a rozptyl $\sigma_k^2$ světlosti OKLab vyjde stejně z vážených součtů $l$ a $l^2$.

**Vliv výseče.** Výsledek je vážený průměr barev všech osmi výsečí a vliv $\alpha_k$ je váha, se kterou do něj výseč přispěje:

$$\alpha_k = \frac{1}{1 + (h\,\sigma_k^2)^{q/2}}, \qquad \text{barva} = \frac{\sum_k \alpha_k\, m_k}{\sum_k \alpha_k}$$

$h = 1000$ (`HARDNESS`) převede rozptyl světlosti na stupnici kolem 1 a $q$ (`sharpness`) říká, jak rychle vliv s rozptylem klesá. S velkým $q$ má skoro celý vliv nejklidnější výseč, jako v sekci 4. S $q = 1$ mají všechny výseče podobný vliv a filtr spíš rozmazává.

@img(kuwahara_say.png, 760, Vliv výseče podle jejího rozptylu pro q rovné 1, 2, 4, 8 a 16, s rostoucím q se křivka mění ve schod)

Kernel je hotový. Pole `m[8]` a `s[8]` drží součty osmi výsečí, `sector_weight` je parabola výše a poslední cyklus složí výseče podle jejich vlivu. Spusťte ho a porovnejte vrstvu `Generalized` s vrstvou `Kuwahara`. Pak zkuste `sharpness` 1 a 16 a `radius` 8.
""")

code(GENERALIZED)

md(r"""
<details><summary>❓ Otázka: proč vypadá vrstva se <code>sharpness = 1</code> rozmazaně, a hrany přesto drží lépe než Gaussovo rozmazání?</summary>

<details><summary>🔑 Odpověď</summary>

S $q = 1$ klesá vliv s rozptylem pomalu, a tak se osm výsečí průměruje skoro stejně, což je rozmazání kruhem. Výseče, které leží přes hranu, mají ale velký rozptyl a i s $q = 1$ menší vliv než výseče na jedné straně hrany. Hrana se proto rozmaže méně než Gaussem stejné velikosti.

</details>

</details>
""")

# --- 6. Flow and anisotropic Kuwahara ---------------------------------------------
md(r"""
## 6. Edge tangent flow: malba a čáry podél hran

Kruh Generalized Kuwahary je stejný do všech stran a XDoG ze sekce 2 také rozmazává do všech stran stejně. Malíř ale vede štětec podél tvaru, podél chlupů nebo obrysu oka, a kreslíř stejně tak čáru. Obojí potřebuje pro každý pixel vědět, kam hrana směřuje: **edge tangent flow** (ETF), tečnu ke hraně v každém pixelu. Sekce ho spočítá jednou a použije dvakrát, nejdřív v anizotropní Kuwaharovi a pak v čarách podél toku.

### Výpočet edge tangent flow

Směr hrany je kolmý na gradient, který už umíme ze Sobela z lekce 3. Přímo ho ale průměrovat nejde: gradient míří na jednu stranu hrany a na druhé na opačnou, takže by se zrušily. Průměruje se proto jeho čtverec, **strukturní tenzor** (*structure tensor*), který na znaménku nezávisí.

<details><summary>📖 Strukturní tenzor</summary>

Ze Sobelova gradientu $g = (g_x, g_y)$ se v každém pixelu spočítá matice a Gaussem se zprůměruje v okolí o $\sigma$ pixelech:

$$J = G_\sigma * \begin{pmatrix} g_x^2 & g_x g_y \\ g_x g_y & g_y^2 \end{pmatrix}$$

Směr, ve kterém se světlost mění nejvíc, má úhel

$$\theta = \tfrac{1}{2}\, \operatorname{atan2}\!\big(2 J_{xy},\ J_{xx} - J_{yy}\big)$$

a tečna je k němu kolmá, $t = (-\sin\theta,\ \cos\theta)$. Jak jasný směr je, říká $A = \sqrt{(J_{xx} - J_{yy})^2 + 4 J_{xy}^2} \,/\, (J_{xx} + J_{yy})$: 1 na rovné hraně a 0 tam, kde se obraz mění stejně do všech stran.
</details>

@img(flow_field.png, 760, Úsečky edge tangent flow na výřezu oka kočky, oranžové tam, kde je směr jasný, modré tam, kde ne)

Kernel `Flow` je hotový. Zapíše tečnu do červené a zelené složky (z $-1$ až 1 převedenou na 0 až 1) a jasnost směru (*anisotropy*) $A$ do modré. Spusťte ho.
""")

code(FLOW)

md(r"""
### Anizotropní Kuwahara

Kyprianidis, Kang a Döllner v roce 2009 protáhli kruh Generalized Kuwahary v **elipsu** podél hran (*anisotropic Kuwahara*). Na hraně je elipsa dlouhá a úzká, na ploše bez směru zůstane kruhem. Poloosa elipsy podél tečny je $a$, napříč $b$:

$$a = r\,(1 + s A), \qquad b = \frac{r}{1 + s A}$$

$r$ je `radius`, $A$ jasnost směru z vrstvy `Flow` a $s$ (`stretch`) říká, jak moc se elipsa protáhne. Na rovné hraně s $A = 1$ a $s = 1$ je elipsa dvakrát delší a dvakrát užší než kruh a plochu má stejnou. Kde je $A = 0$, zůstane kruh. Kyprianidis a kol. píšou $a = r\,(\alpha + A) / \alpha$, což je totéž se $s = 1 / \alpha$.

@img(kuwahara_ellipses.png, 760, Elipsy anizotropní Kuwahary nad výřezem oka kočky, protažené podél srsti a obrysu oka a kulaté tam, kde směr není jasný)

Výseče z předchozí sekce pak stačí položit do elipsy místo do kruhu. Bod s posunem $d$ se převede do souřadnic, ve kterých je elipsa kruhem o poloměru 1: složka podél tečny se vydělí $a$ a složka napříč $b$:

$$v = \Big(\frac{d \cdot t}{a},\ \frac{d \cdot n}{b}\Big), \qquad n = (-t_y,\ t_x)$$

Zbytek je stejný jako v kernelu `Generalized`, jen cyklus prochází větší čtverec, do kterého se vejde nejdelší elipsa, a body mimo elipsu přeskočí.

Kernel čte vrstvu `Flow` jako druhý vstup, stejně jako `Toon` čte `lines` v sekci 3: řádek `image flow: readonly` a `flow=Flow` na prvním řádku buňky. Jde to i v kernelu s funkcí `pixel`, jen s `halo=0` na prvním řádku. Krátký kernel v Sáře 1.0.0-alpha.1 čte druhý vstup posunutý o šířku hala z lekce 3, a bez hala je posun nulový. Halo tu stejně není potřeba, protože funkce `colour` drží čtení fotky přes `clamp` uvnitř plátna.

### 🎯 Úkol 4: Kuwahara podél toku

Doplňte funkci `to_disc(d, f)`. `d` je posun bodu od pixelu v pixelech, `f` hodnota vrstvy `Flow` v pixelu. Vraťte $v$ podle vzorců výše. Dokud funkce vrací `d / float(radius)`, kernel počítá přesně `Generalized`.

<details><summary>💡 Nápověda</summary>

1. Tečna je `f.xy * 2.0 - 1.0`, jasnost směru `f.z`.
2. `float a = float(radius) * (1.0 + stretch * f.z)`, `b` je `float(radius)` vydělené stejným činitelem.
3. Složka podél tečny je `dot(d, t)`, napříč `dot(d, n)`.
</details>

<details><summary>🔑 Řešení</summary>

""" + answer(SOLUTION_ELLIPSE) + r"""
</details>
""")

code(ANISOTROPIC, solve=[(ELLIPSE_STUB, SOLUTION_ELLIPSE)])

md(r"""
Ve vrstvě `Anisotropic` vedou tahy podél srsti a obrys oka zůstane hladký. Zkuste `stretch` 0, kdy je elipsa kruhem a výsledek skoro stejný jako `Generalized`, jen výseče jsou natočené podle tečny, a pak 2.

@img(kuwahara_compare.png, 1000, Výřez oka kočky čtyřikrát: fotka, Kuwahara s poloměrem 4, Generalized a anizotropní Kuwahara s poloměrem 6)

<details><summary>❓ Otázka: proč se elipsa protahuje podél tečny a ne podél gradientu?</summary>

<details><summary>🔑 Odpověď</summary>

Podél tečny se barva skoro nemění, a tak se tam dá průměrovat daleko a hrana se nerozmaže. Elipsa protažená podél gradientu by hranu přecházela a každá výseč by kus hrany zahrnula, takže by žádná nebyla klidná.

</details>

</details>

### Čáry podél toku

Edge tangent flow poslouží i čarám. XDoG rozmazává do všech stran, a tak se čára na srsti nebo na zašuměném obrysu rozpadne na kousky. Kang, Lee a Chui v roce 2007 proto DoG rozdělili na dva jednorozměrné kroky, jeden napříč hrany a druhý podél ní (*flow-based DoG*, FDoG):

1. **Napříč** hledá hranu DoG. Kernel `Across` vezme úsečku, která pixelem prochází kolmo k tečně, ve směru $n = (-t_y,\ t_x)$, a obě Gaussova rozmazání, $G_\sigma$ i $G_{k\sigma}$, spočítá jen po ní. Úzké zapíše do červené a široké do zelené, stejně jako `Blurs` v sekci 1.
2. **Podél** se obě rozmazání zprůměrují. Kernel `FDoG` jde z pixelu krok po kroku po tečně oběma směry a v každém bodě přičte hodnotu vrstvy `Across`. Krok $i$ má Gaussovu váhu $e^{-i^2 / (2\,\text{reach}^2)}$, takže `reach` je délka tahu, přes který se průměruje. Podél hrany se světlost skoro nemění, a tak průměr hranu nerozmaže. Jen spojí přerušované kousky čáry a utlumí chlupy, které vedou napříč.
3. Z obou průměrů $g_\sigma$ a $g_{k\sigma}$ spočítá `FDoG` XDoG ze sekce 2, $S = (1 + p)\, g_\sigma - p\, g_{k\sigma}$, a pošle ho přes měkký práh.

@img(fdog_frame.png, 760, Výřez obrysu oka kočky zblízka: oranžová proudnice vede z pixelu po tečně oběma směry a tečky se zmenšují s vahou kroku, modré úsečky napříč toku ukazují, kudy rozmazává kernel Across)

Křivka, po které `FDoG` jde, je **proudnice** (*streamline*) vrstvy `Flow`. Bod $c$ se v každém kroku posune o tečnu v pixelu, ve kterém právě leží, tedy o jeden pixel:

$$c_0 = \text{střed pixelu}, \qquad c_{i+1} = c_i + t(c_i)$$

**Znaménko tečny.** Strukturní tenzor nerozliší $t$ a $-t$, obě leží podél stejné hrany. Ve vrstvě `Flow` se proto znaménko mezi sousedními pixely může překlopit a proudnice by udělala krok tam a hned zpátky. `FDoG` si pamatuje předchozí krok `before`, a když nová tečna míří proti němu, `dot(t, before) < 0`, otočí ji.

Oba kernely jsou hotové a napsané celé, jako `Toon` v sekci 3. Spusťte je.
""")

code(ACROSS)

code(FDOG)

md(r"""
@img(fdog_compare.png, 1000, Výřez oka kočky dvakrát: XDoG má na srsti přerušované kousky čar, FDoG souvislé tahy podél srsti a hladší obrys oka)

Vrstva `FDoG` má stejné čáry jako `XDoG`, ale tahy jsou souvislé a vedou podél srsti. Zkuste v prvním řádku buňky `FDoG` hodnotu `reach`, tedy délku tahu, a v prvním řádku buňky `Across` hodnotu `sigma`, tedy tloušťku čar.

**Malba s obrysy.** Obě použití toku jdou spojit. V buňce `Toon` ze sekce 3 změňte první řádek na

```
%%gmacs "Anisotropic" -> "Toon" lines=FDoG levels=5
```

a spusťte ji znovu. Plochy jsou z anizotropní Kuwahary a obrysy z čar podél toku.

<details><summary>❓ Otázka: proč se rozmazání dělají napříč a pak podél a ne obě najednou?</summary>

<details><summary>🔑 Odpověď</summary>

Napříč a podél chceme každé rozmazání jinak dlouhé. Napříč krátké se $\sigma$, aby DoG našel hranu a čára zůstala tenká. Podél dlouhé přes `reach` kroků, aby se kousky spojily. Jedno rozmazání do všech stran má jen jednu délku. A podél se jde po křivce, která se ohýbá s obrysem, což žádné pevné jádro neumí.

</details>

</details>
""")

# --- 7. Hatching ------------------------------------------------------------------
md(r"""
## 7. Šrafování

Šrafování (*hatching*) kreslí tmavá místa hustšími čarami, jako rytina nebo pero. Potřebujeme čáry, jejichž hustota sleduje světlost fotky. **Naivní pokus:** jedna sada rovnoběžných čar, nakreslená všude, kde je světlost pod 0.5. Vyjdou dvě úrovně, čáry nebo papír, a okraj mezi nimi je ostrý. Lepší je vrstvit sady čar v různých směrech, každou od tmavšího tónu než předchozí, a čáry tam, kde se tón blíží prahu vrstvy, nechat zeslabit. Nakonec se přes šrafy nakreslí obrysy z XDoG.

@img(hatch_layers.png, 1000, Jedna vrstva tahů pod prahem světlosti dává ostré skvrny, čtyři otočené vrstvy tahů dají plynulé stínování a obrysy z XDoG kresbě tvar)

Čáry nepočítá vzorec, kreslila je ruka. Kernel čte **texturu tahů**, obrázek 512 × 512 s ručně kreslenými čarami, a opakuje ho přes celou fotku. Soubor `imgs/5/hatch_strokes.png` má tři takové textury, v každém kanálu jednu, a první buňka lekce ho otevřela jako vrstvu `hatch_strokes`. Kernel ji čte jako druhý vstup, stejně jako `Anisotropic` čte `Flow` v sekci 6: řádek `image strokes: readonly`, `strokes=hatch_strokes` na prvním řádku buňky a `halo=0`. Třetí vstup jsou čáry tuší z vrstvy `XDoG` ze sekce 2, `lines=XDoG`. Posuvník `pen` vybírá kanál, tedy texturu.

Pro vrstvu $i = 0, 1, 2, 3$ kernel udělá tři věci. Tón $L$ je světlost OKLab rozmazaná Gaussem o 2 pixelech, aby inkoust neblikal se zrnem fotky. Vrstva začíná na světlosti $T_i = \text{lightest} - B\,i$, kde $B$ je pásmo tónů jedné vrstvy, a její síla roste od 0 do 1:

$$s_i = \operatorname{clamp}\!\Big(\frac{T_i - L}{B},\, 0,\, 1\Big)$$

Tahy vrstvy $i$ mají jet ve směru $\text{angle} + (0, 60, -60, 90)_i$ stupňů. V textuře ale mají vlastní směr, `BASE`, a tak se souřadnice pixelu otočí o rozdíl obou úhlů a vydělí `scale`. Textura $h$ je 0 v tahu a 1 na papíře a čte se mezi čtyřmi nejbližšími texely, jako lineární interpolace z lekce 3, aby otočené tahy neměly zubaté okraje. Za okrajem textury se čte znovu od začátku: `mod(c, TILE)` je zbytek po dělení, kladný i pro záporné souřadnice, které po otočení vzniknou. Inkoust vrstvy je

$$\text{ink}_i = \operatorname{clamp}\!\big(\text{pressure} \cdot s_i \cdot (1 - h_i),\, 0,\, 1\big)$$

Se $s_i$ inkoust přibývá. S `pressure` nad 1 dojdou do plné černé i měkké okraje tahů, takže tahy zesílí, jako při silnějším tlaku na pero. Papír propustí světlo vrstvou po vrstvě a nakonec ho ztmaví čáry z XDoG:

$$\text{papír} = \text{lines} \cdot \prod_{i=0}^{3} (1 - \text{ink}_i)$$

Šrafy samy kreslí jen tóny a kočku by v nich oko hledalo. Tvar jí dají až obrysy.

Kernel je hotový. Zkuste posuvníky, tři textury v `pen` a přepínač `under`: `Photo` vezme pod čáry polovinu barvy fotky.

<details><summary>📖 Odkud je to</summary>

Vrstvy s postupně tmavším prahem jsou zjednodušení myšlenky *tonal art maps* (Praun a kol., 2001). Textury tahů nakreslil Acerola (Garrett Gunnell) pro své [AcerolaFX](https://github.com/GarrettGunnell/AcerolaFX) pod licencí MIT a šrafuje s nimi také: jednu texturu otáčí ve čtyřech vrstvách, každou přimíchá od jiného prahu a přes ně kreslí čáry DoG. Původní textury se neopakují hladce, na okraji dlaždice tahy přeruší rovná řada mezer. Ty v `imgs/5` jsou proto slepené z originálu a jeho kopie posunuté o půl dlaždice, podél řezu, který vede mezerami mezi tahy, jako při *image quilting* (Efros a Freeman, 2001). Čtvrtou, křížovou texturu jsme vynechali, protože křížení dělají vrstvy samy.
</details>
""")

code(HATCH)

md(r"""
<details><summary>❓ Otázka: proč jsou čtyři směry zrovna 0, 60, −60 a 90 stupňů od prvního?</summary>

<details><summary>🔑 Odpověď</summary>

Druhá vrstva kříží první pod úhlem 60 stupňů, takže se tahy protínají v kosočtvercích jako na rytině a ne ve čtvercové síti, která vypadá strojově. Třetí, otočená na druhou stranu, je rozdělí na trojúhelníky a čtvrtá pod 90 stupni zaplní nejtmavší místa. Úhly jsou věc vkusu, zkuste v kernelu jiné hodnoty `TURN`.

</details>

</details>
""")

# --- 8. Halftone ------------------------------------------------------------------
md(r"""
## 8. Rastr: půltóny jako v novinách

Tiskárna nemá šedé barvy, jen černou na bílém papíře. Tmavší místa tedy dostanou větší tečky na pravidelné mřížce a oko je z dálky smíchá do šedi. Tomu se říká **rastr** (*halftone*, česky také půltónový tisk). Barevný tisk má čtyři barvy, azurovou, purpurovou, žlutou a černou (*CMYK*), každou s vlastním rastrem. **Naivní pokus:** všechny čtyři mřížky stejně, bez natočení. Tečky se pak kreslí přes sebe a drobné posuny mezi nimi dají vzory, které se mění po celém obrázku (*moiré*). Tisk to řeší natočením každé mřížky o jiný úhel, tradičně 15, 75, 0 a 45 stupňů.

@img(halftone_inks.png, 1000, Čtyři barvy rastru zvlášť, pak všechny čtyři mřížky v nule stupňů a nakonec natočené mřížky, které tvoří rozetu bez moiré)

**Kolik barvy.** Z lineárního RGB se barvy spočítají tiskovým způsobem. Černá bere největší složku, ostatní barvy zbytek:

$$m = \max(R, G, B), \qquad K = 1 - m, \qquad C = 1 - \frac{R}{m},\quad M = 1 - \frac{G}{m},\quad Y = 1 - \frac{B}{m}$$

Světlo, které papír po tisku odrazí, je součin toho, co každá barva propustí:

$$\text{barva} = (1 - C,\, 1 - M,\, 1 - Y)\,(1 - K)$$

Výpočet jde v lineárním světle, protože tečky skutečně sčítají světlo, které papír odrazí. Černobílý tisk má jedinou barvu s pokrytím $1 - L_\text{lin}$, kde $L_\text{lin}$ je jas v lineárním světle.

**Kolik papíru pokryje tečka.** Pokrytí $c$ je podíl buňky, který má tečka zakrýt. Plocha kruhu je $\pi r^2$ a plocha buňky $\text{cell}^2$, takže poloměr kruhu je

$$r = \text{cell}\,\sqrt{c / \pi}$$

Vzdálenost $d$ od středu je v pixelech `length(offset) * cell`, a hrana tečky je měkká o jeden pixel:

$$\text{dot} = \operatorname{clamp}(r - d + 0.5,\, 0,\, 1) \cdot \min(2r,\, 1)$$

Poslední činitel řeší tečku s nulovým pokrytím: bez něj by se v jejím středu kreslil poloviční pixel a prázdné barvy by zašpinily obrázek.

Kernel je hotový. Pokrytí čte `coverage_of` ze světla kolem středu buňky (`around` rozmaže na čtvrt buňky, aby celá tečka dostala jednu barvu), `ink` otočí souřadnice mřížky a najde buňku, `screen_dot` nakreslí tečku podle vzorců výše a `pixel` složí čtyři barvy.
""")

code(HALFTONE)

md(r"""
Zkuste `cell` 4 a 20 a přepněte `inks` na `Black only`. Je to jedna mřížka pod 45 stupni jako u novin.

<details><summary>❓ Otázka: proč je střed buňky rozmazaný a ne jeden pixel?</summary>

<details><summary>🔑 Odpověď</summary>

Jeden pixel uprostřed buňky by byl šum fotky, a každá tečka by dostala jinou velikost, než odpovídá jejímu okolí. Rozmazání na čtvrt buňky dá středu průměr z celého místa, které tečka zastupuje, a tečky pak sledují tvary, ne zrno.

</details>

</details>
""")

# --- 9. Sketch --------------------------------------------------------------------
md(r"""
## 9. Skica tužkou (nepovinné)

Poslední styl je trik z Photoshopu, **color dodge** s rozmazanou kopií. Světlost se vydělí vlastním rozmazáním: na ploché ploše je podíl 1 (bílá), na tmavé straně hrany pod 1:

$$\text{výsledek} = 1 - g\,\Big(1 - \frac{L}{G_\sigma * L}\Big)$$

Kernel je hotový. Zkuste `sigma`, velikost detailu, který se kreslí, a `gain`, tmavost tahů.
""")

code(SKETCH)

# --- 10. NumPy and Krita -----------------------------------------------------------
md(r"""
## 10. Do Krity

Krita pouští filtry v NumPy, takže čtyři styly jsou níže přepsané do NumPy. Spusťte obě buňky. První obsahuje konstanty, texturu tahů ze souboru `imgs/5/hatch_strokes.npz`, převody barev z úvodní lekce a rozmazání `blur` z lekce 3, druhá styly `xdog`, `toon`, `hatch`, `halftone` a `apply`.
""")

code(CONSTANTS_NP + "\n\n\n" + HELPERS_NP)

code(STYLES_NP + "\n\n\n" + PARAMS_NP + "\n\n\n" + APPLY_NP)

code("""
sara.live(apply, PARAMS, source="chelsea", target="Filter NumPy")
""")

md(r"""
Vrstva `Filter NumPy` vypadá skoro stejně jako `Goal` a jako vrstvy kernelů. Rozdíly jsou jen v zaokrouhlení a v tom, že `Goal` počítá rozmazání z méně bodů.

<details><summary>📖 Co se v NumPy mění oproti kernelu</summary>

Kernel počítá jeden pixel, NumPy celé pole najednou. Tím se liší hlavně tyhle řádky:

| Kernel | NumPy |
|---|---|
| `at`, `vec2(at) + 0.5` | `pixel_grid`: dvě pole `x` a `y` se souřadnicemi středů všech pixelů |
| `fract(x)` | `x % 1.0` |
| cyklus `for i in range(4)` nad vrstvami šrafování | tentýž cyklus v Pythonu, každý průchod ale počítá celý obrázek |
| `strokes[ivec2(mod(c, TILE))]` a `v[pen]` | `tex = STROKES[..., pen]` a `tex[y0, x0]` s celočíselnými poli souřadnic, `% n` místo `mod` |
| `around(centre)`: Gaussův průměr kolem středu buňky pro každý pixel zvlášť | `blur` celého obrázku jednou, pak výběr hodnoty ve středu buňky přes `soft[iy, ix]` |
| `lin[channel]` | `lin[..., channel]`, poslední osa jsou kanály |
| `clamp(p, ivec2(0), SIZE - 1)` na okrajích | `np.clip(..., 0, w - 1)` pro souřadnice a `mode="edge"` v `blur` |
| `match inks:` a `match under:` | `if inks == "Black only"` a `on_photo` jako zaškrtávací políčko |
| `tanh(x)`, `length(v)` | `np.tanh(x)`, `np.hypot(x, y)` |

Kuwaharovy filtry, čáry podél hran a skica v NumPy nejsou. Zobecněná Kuwahara čte pro každý pixel přes sto sousedů do osmi výsečí a tok sleduje pro každý pixel dráhu přes obraz, a to je v NumPy pomalé.

</details>

### 🎯 Úkol 5: filtr v Kritě

V `pga_filter/effect.py` nahraďte všechno pod řádkem `import numpy as np` obsahem obou buněk s kódem výše a nastavte `TITLE = "Stylisation"`. Vedle `effect.py` zkopírujte i `imgs/5/hatch_strokes.npz`, ze kterého šrafování čte texturu tahů. Vyzkoušejte všechny čtyři styly na portrétu a na krajině.

<details><summary>ℹ️ Šrafování nebo rastr v Kritě vypadá jinak než ve zmenšeném náhledu?</summary>

Zmenšený náhled zmenší s obrázkem i `sigma` a `cell`, ty má v `UNITS`. Textura tahů má ale pevnou velikost v pixelech, takže šrafy se v něm zdají hrubší, a tečky rastru jsou tak malé, že splývají. Přepněte náhled na „Centre at full size“.
</details>
""")

# --- Summary ------------------------------------------------------------------
md(r"""
## Shrnutí

- Rozdíl dvou Gaussových rozmazání je pásmová propust: nechá detaily mezi dvěma velikostmi. XDoG ho zesílí a pošle přes měkký práh, výsledek jsou čáry tuší.
- Kreslený vzhled je posterizovaná světlost krát čáry.
- Kuwahara vyhladí plochy a nechá hrany. Zobecněná verze skládá osm měkkých výsečí kruhu podle toho, jak jsou klidné.
- Edge tangent flow ze strukturního tenzoru vede tahy i čáry. Anizotropní Kuwahara protáhne kruh v elipsu podél něj a FDoG rozmaže napříč hrany a zprůměruje podél ní, takže se kousky čar spojí.
- Šrafování vrství ručně kreslenou texturu tahů otočenou do různých směrů, každá vrstva se zapíná od tmavšího tónu, a přes šrafy kreslí obrysy z XDoG.
- Rastr kreslí tečku s plochou podle pokrytí, každá barva CMYK na mřížce jiného úhlu, aby nevzniklo moiré.

<details><summary>📖 Co jsme vynechali</summary>

- **Cannyho detektor hran** a hystereze: pracují po krocích přes celý obrázek.
- **Znaky ASCII** místo teček. Potřebují obrázek s písmeny jako druhý vstup, a to teď umíte.
- **Paleta.** Místo posterizace světlosti se barvy dají zaokrouhlit na paletu několika barev, vybranou ručně nebo shlukováním (k-means).
- **Vícestupňová Kuwahara** (*multi-scale*, Kyprianidis, 2011), která filtruje i zmenšený obrázek a velké plochy tak hladí víc.
- **Tok a skica v NumPy**, tedy v Kritě.

</details>

<details><summary>🎯 Bonusové úkoly</summary>

1. **Barevné čáry.** Místo černé kreslete čáry barvou: tmavší verzí barvy plochy pod nimi, nebo pevnou barvou z výběru barvy (`source_color`).
2. **Šrafy podél toku.** Do `Hatching` pošlete vrstvu `Flow` a otáčejte čáry podle edge tangent flow místo pevného úhlu.
3. **Čárový rastr.** Nahraďte `screen_dot` pruhem, jehož šířka sleduje pokrytí, jako u rytiny.
4. **Rychlá Kuwahara.** Součty ve čtvercích jdou spočítat ze *summed-area table* v konstantním čase, nezávisle na poloměru. Napište to v NumPy přes `np.cumsum`.

</details>

<details><summary>📖 Nápady na semestrální práci</summary>

- Plugin „komiks“: kreslený vzhled s půltónovými stíny, barevnými obrysy a volbou palety.
- Malířský filtr do Krity: anizotropní Kuwahara v NumPy, s délkou tahu podle velikosti obrázku.
- Generátor omalovánek: čáry XDoG, uzavřené plochy a jejich čísla podle barvy.

</details>
""")


def build():
    lesson_writer.write(cells, OUT, "l5")


if __name__ == "__main__":
    build()
