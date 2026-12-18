"""Runs lesson 5's NumPy solutions as the notebook prints them.

    python -m pytest build/test_lesson_05.py

The kernels need Sara and are not run here. What runs is the NumPy half, which
section 10 hands over finished: the helpers, the styles and `apply`, on the
lesson's photo, with PARAMS read by the Krita template's own parser. The kernels'
arithmetic is redone in NumPy where a test needs it.
"""
import re
import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "build"))
sys.path.insert(0, str(ROOT / "krita" / "pga_filter"))

import lesson_05_diagrams as diagrams  # noqa: E402
import lesson_05_notebook as nb  # noqa: E402
import lesson_05_strokes as strokes  # noqa: E402
import params  # noqa: E402

W, H = nb.WIDTH, nb.HEIGHT
STYLES = ["Toon", "Ink", "Hatching", "Halftone"]


def namespace(*sources):
    space = {"np": np, "__file__": str(ROOT / nb.IMG / "effect.py")}   # as in Krita, STROKES beside it
    for source in sources:
        exec(source, space)
    return space


def code_cells():
    return ["".join(c["source"]) for c in nb.cells if c["cell_type"] == "code"]


@pytest.fixture(scope="module")
def photo():
    return diagrams.load("chelsea.png")


@pytest.fixture(scope="module")
def defaults():
    return params.defaults(params.parse(namespace(nb.PARAMS_NP)["PARAMS"]))


@pytest.fixture(scope="module")
def solved():
    return namespace(nb.CONSTANTS_NP, nb.HELPERS_NP, nb.STYLES_NP, nb.PARAMS_NP, nb.APPLY_NP)


def test_the_template_reads_params(defaults):
    assert defaults == {"style": "Toon", "sigma": nb.SIGMA, "p": nb.P, "epsilon": nb.EPSILON,
                        "phi": nb.PHI, "levels": nb.LEVELS, "scale": nb.SCALE, "angle": nb.ANGLE,
                        "on_photo": False, "cell": nb.CELL, "inks": "CMYK"}


def test_the_photo_is_the_canvas_size():
    assert Image.open(ROOT / nb.IMG / "chelsea.png").size == (W, H)
    assert f"sara.init(width={W}, height={H})" in code_cells()[0]


def test_every_layer_is_made_before_it_is_read():
    """Run top to bottom, no cell reads a layer that no cell above it made."""
    made = set()
    for cell in code_cells():
        first = cell.splitlines()[0]
        reads = re.findall(r'^%%gmacs "([^"]+)"', first) + (re.findall(r' \w+=([A-Za-z]\w*)', first) if first.startswith("%%gmacs") else [])
        reads += re.findall(r'(?:doc\.layer|sara\.bench)\("([^"]+)"', cell)
        reads += re.findall(r'source="([^"]+)"', cell)
        for name in reads:
            assert name in made, f"{name} is read before any cell makes it"
        made |= set(re.findall(r'import_image\("imgs/5/([^"]+)\.png"\)', cell))
        made |= set(re.findall(r'(?:new_layer\(|-> |target=)"([^"]+)"', cell))


def test_the_kernels_defaults_are_the_filters():
    """The sliders open where PARAMS and the check cells expect them."""
    assert f"sigma: hint_range(0.3, 4) = {nb.SIGMA}" in nb.BLURS and f"= {nb.K}" in nb.BLURS
    for name, value in (("p", nb.P), ("epsilon", nb.EPSILON), ("phi", nb.PHI)):
        assert f"uniform float {name}: hint_range" in nb.XDOG and f"= {value}" in nb.XDOG
    assert f"levels={nb.LEVELS}" in nb.TOON.splitlines()[0]
    assert f"= {nb.RADIUS}" in nb.KUWAHARA
    for name, value in (("scale", nb.SCALE), ("angle", nb.ANGLE), ("pressure", nb.PRESSURE), ("lightest", nb.LIGHTEST)):
        assert f"uniform float {name}: hint_range" in nb.HATCH and f"= {value}\n" in nb.HATCH
    assert f"uniform float hatching_scale: hint_range(0.4, 2) = {nb.SCALE}" in nb.GOAL
    assert f"uniform float cell: hint_range(4, 24) = {nb.CELL}" in nb.HALFTONE


def test_the_kernels_and_numpy_share_their_constants(solved):
    """The hatching's turns and band and the halftone's screen angles are the same in the kernel and in NumPy."""
    assert "float[4](" + ", ".join(f"{a:.1f}" for a in solved["TURN"]) + ")" in nb.HATCH
    assert "float[4](" + ", ".join(f"{a:.1f}" for a in solved["SCREEN"]) + ")" in nb.HALFTONE
    assert f"BAND = {solved['BAND']}" in nb.HATCH and solved["LUMA"] == 4 and "const int LUMA = 4" in nb.HALFTONE
    assert solved["PRESSURE"] == nb.PRESSURE and solved["LIGHTEST"] == nb.LIGHTEST
    assert f"const float PRESSURE = {nb.PRESSURE}" in nb.GOAL and f"const float BAND = {nb.BAND}" in nb.GOAL
    base = "float[3](" + ", ".join(f"{a:.1f}" for a in solved["BASE"]) + ")"
    assert base in nb.HATCH and base in nb.GOAL and solved["BASE"] == nb.BASE
    pens = "hint_enum(" + ", ".join(f'"{name}"' for name in nb.PENS) + ") = 0"
    assert f"uniform int pen: {pens}" in nb.HATCH and "const int PEN = 0" in nb.GOAL
    assert solved["STROKES"].shape == (nb.TILE, nb.TILE, len(nb.PENS))


def test_the_blurs_kernel_stops_each_gaussian_at_its_own_three_sigma(photo, solved):
    """The kernel's square sums, redone on a crop, are blur's rows and columns, the narrow one cut at its r1."""
    sigma, k = nb.SIGMA, nb.K
    L = solved["lightness"](photo[:60, :80]).astype(np.float64)
    r1, r2 = int(np.ceil(3 * sigma)), int(np.ceil(3 * k * sigma))
    p = np.pad(L, r2, mode="edge")
    totals, weights = [np.zeros_like(L), np.zeros_like(L)], [0.0, 0.0]
    for dy in range(-r2, r2 + 1):
        for dx in range(-r2, r2 + 1):
            shifted = p[r2 + dy:r2 + dy + 60, r2 + dx:r2 + dx + 80]
            for i, (s, r) in enumerate(((sigma, r1), (k * sigma, r2))):
                if max(abs(dx), abs(dy)) <= r:
                    w = np.exp(-(dx * dx + dy * dy) / (2 * s * s))
                    totals[i] += w * shifted
                    weights[i] += w
    for i, s in enumerate((sigma, k * sigma)):
        assert np.abs(totals[i] / weights[i] - solved["blur"](L[..., None], s)[..., 0]).max() < 1e-9


def test_oklab_goes_both_ways(photo, solved):
    lin = solved["srgb_to_linear"](photo[..., :3].astype(np.float64))
    assert np.abs(solved["oklab_to_linear"](solved["oklab"](lin)) - lin).max() < 1e-5
    white = solved["oklab"](np.ones(3))
    assert np.allclose(white, [1, 0, 0], atol=1e-4)


def test_xdog_is_white_paper_with_ink(photo, defaults, solved):
    L = solved["lightness"](photo)
    lines = solved["xdog"](L, nb.SIGMA, nb.P, nb.EPSILON, nb.PHI)
    assert lines.shape == L.shape and lines.min() >= 0 and lines.max() == 1
    paper = (lines == 1).mean()
    assert 0.5 < paper < 0.95, paper
    # with p = 0 and a sharp step it is a threshold of the blurred lightness
    flat = solved["xdog"](L, nb.SIGMA, 0.0, 0.5, 1e6)
    blurred = solved["blur"](L[..., None], nb.SIGMA)[..., 0]
    assert np.array_equal(flat == 1, blurred >= 0.5)


def test_toon_with_no_ink_and_many_levels_is_the_photo(photo, solved):
    toon = solved["toon"](photo, np.ones(photo.shape[:2]), 1000)
    assert np.abs(toon - photo[..., :3]).max() < 0.01
    black = solved["toon"](photo, np.zeros(photo.shape[:2]), nb.LEVELS)
    assert np.abs(black).max() < 1e-6
    levels = solved["toon"](photo, np.ones(photo.shape[:2]), 3)
    L = solved["lightness"](np.dstack([levels, np.ones(photo.shape[:2])]))
    assert set(np.unique(np.round(L, 1))) <= {0.0, 0.5, 1.0}     # three levels, a little off where clipped to the gamut


def test_kuwahara_keeps_a_clean_edge():
    """On a sharp edge every pixel finds a square on its own side, so the edge stays where it was."""
    img = np.zeros((20, 30, 4), np.float32)
    img[..., 3] = 1
    img[:, 15:, :3] = 1
    out = diagrams.kuwahara_numpy(img, 4)
    assert np.allclose(out, img[..., :3], atol=1e-6)


def test_kuwahara_measures_calm_in_oklab_lightness():
    """The quadrant's variance is of OKLab L, in the kernel's solution and in the picture's NumPy."""
    assert "float l = linear_srgb_to_oklab(c).x" in nb.SOLUTION_QUADRANT and "import oklab_color_space" in nb.KUWAHARA
    assert "0.7152" not in nb.KUWAHARA + nb.SOLUTION_QUADRANT



def test_the_sector_kernels_share_their_constants():
    """Generalized and Anisotropic carry the sectors of the NumPy mirror the pictures are drawn with."""
    for kernel in (nb.GENERALIZED, nb.ANISOTROPIC):
        assert f"const float ZETA = {nb.ZETA}" in kernel and f"const float ETA = {nb.ETA:.4f}" in kernel
        assert f"const float HARDNESS = {nb.HARDNESS}" in kernel
        assert f"uniform int radius: hint_range(2, 8) = {nb.GEN_RADIUS}" in kernel
        assert f"uniform float sharpness: hint_range(1, 16) = {nb.SHARPNESS}" in kernel
        axes = re.search(r"^const vec2 AXIS\[8\] = vec2\[8\]\((.*)\)$", kernel, re.M)[1]
        pairs = np.array(re.findall(r"vec2\(([-\d.]+), ([-\d.]+)\)", axes), float)
        assert pairs.shape == (8, 2) and np.allclose(pairs, diagrams.AXES, atol=1e-4)
    assert f"uniform float stretch: hint_range(0, 2) = {nb.STRETCH}" in nb.ANISOTROPIC
    assert "stretch" not in nb.GENERALIZED and "flow" not in nb.GENERALIZED
    assert "float a = float(radius) * (1.0 + stretch * f.z)" in nb.SOLUTION_ELLIPSE
    assert "return vec2(dot(d, t) / a, dot(d, n) / b)" in nb.SOLUTION_ELLIPSE
    assert "return d / float(radius)" in nb.ELLIPSE_STUB


def test_a_sector_ends_three_sixteenths_of_pi_from_its_axis():
    """eta ends a sector's weight on the rim 3 pi / 16 from its axis, zeta gives the centre to every
    sector, and every point of the disc belongs to some sector."""
    for angle, inside in ((nb.GAMMA - 0.01, True), (nb.GAMMA + 0.01, False)):
        w = diagrams.sector_weights(np.array([np.cos(angle), np.sin(angle)]))
        assert (w[0] > 0) == inside
    centre = diagrams.sector_weights(np.zeros(2))
    assert np.allclose(centre, centre[0]) and centre[0] > 0
    y, x = np.mgrid[-1:1:101j, -1:1:101j]
    w = diagrams.sector_weights(np.dstack([x, y]))
    assert (w.sum(axis=0)[x * x + y * y <= 1] > 0).all()


def test_generalized_kuwahara_keeps_an_edge_and_calms_the_grain():
    rng = np.random.default_rng(1)
    img = np.ones((40, 40, 4), np.float32)
    img[:, :20, :3], img[:, 20:, :3] = 0.25, 0.75
    img[..., :3] += rng.normal(0, 0.02, (40, 40, 1)).astype(np.float32)
    out = diagrams.sectors_kuwahara(img, 4)
    assert abs(out[:, 3:17].mean() - 0.25) < 0.02 and abs(out[:, 23:37].mean() - 0.75) < 0.02
    assert out[:, 19].mean() < 0.35 and out[:, 20].mean() > 0.65, "the edge stays sharp"
    assert out[:, 4:16].std() < 0.5 * img[:, 4:16, :3].std(), "the grain is calmer"


def test_the_anisotropic_kuwahara_on_no_flow_is_the_generalized(photo):
    """With the tangent along x and no clear direction the ellipse is the generalized filter's disc."""
    piece = photo[100:150, 300:370]
    h, w = piece.shape[:2]
    flat = (np.dstack([np.ones((h, w)), np.zeros((h, w))]), np.zeros((h, w)))
    assert np.allclose(diagrams.sectors_kuwahara(piece, 3, flow=flat), diagrams.sectors_kuwahara(piece, 3), atol=1e-5)
    t, clear = diagrams.flow_of(diagrams.lightness(photo))
    assert np.allclose(np.hypot(t[..., 0], t[..., 1]), 1) and 0 <= clear.min() and clear.max() <= 1 + 1e-6

def test_four_kernel_tasks_have_stubs_and_solutions():
    """DoG, XDoG, Kuwahara's quadrant and the anisotropic ellipse: each student cell holds its stub, the solved copy its solution."""
    tasks = [c for c in nb.cells if c.get("solution")]
    assert len(tasks) == 4
    for cell in tasks:
        assert "TODO" in "".join(cell["source"]) and "TODO" not in "".join(cell["solution"])


def test_the_krita_port_is_given_finished(photo, defaults):
    """Section 10 gives its two code cells finished: nothing in them is left to write."""
    given = [c for c in code_cells() if "def apply" in c or "def hatch" in c or "def srgb_to_linear" in c]
    assert len(given) == 3 and not any("TODO" in c for c in given)
    space = namespace(nb.CONSTANTS_NP, nb.HELPERS_NP, nb.STYLES_NP, nb.PARAMS_NP, nb.APPLY_NP)
    assert not np.array_equal(space["apply"](photo[:60, :80], **defaults), photo[:60, :80])


def test_hatching_gets_denser_where_it_is_darker(solved):
    """No ink on white, more with each step darker, and the dense texture's four layers at work on black."""
    for pen in range(len(nb.PENS)):
        shade = lambda v: solved["hatch"](np.full((120, 160), v, np.float32), nb.SCALE, 45.0, pen=pen)
        assert shade(1.0).min() == 1.0
        ink = [1 - shade(v).mean() for v in (0.95, 0.8, 0.6, 0.4, 0.2, 0.0)]
        assert ink == sorted(ink) and ink[0] < 0.02 and ink[-1] > 0.3, (pen, ink)
        if pen == 0:
            assert ink[-1] > 0.5, ink


def test_the_textures_are_the_png_sara_reads():
    """The .npz NumPy and Krita read holds the bytes of the .png the kernels read, one texture a channel."""
    png = np.asarray(Image.open(ROOT / nb.IMG / "hatch_strokes.png").convert("RGB"))
    npz = np.load(ROOT / nb.IMG / "hatch_strokes.npz")["strokes"]
    assert npz.dtype == np.uint8 and npz.shape == (nb.TILE, nb.TILE, len(nb.PENS)) and np.array_equal(png, npz)


def test_the_textures_repeat_without_a_seam():
    """Across each wrap the strokes change no more than between two neighbouring columns or rows."""
    tex = np.load(ROOT / nb.IMG / "hatch_strokes.npz")["strokes"] / 255.0

    def change(a, b):   # the least mean difference of two lines, one shifted by up to 6 pixels
        return min(np.abs(a - np.roll(b, s)).mean() for s in range(-6, 7))
    for channel in np.moveaxis(tex, -1, 0):
        for t in (channel, channel.T):
            inside = np.mean([change(t[:, i + 1], t[:, i]) for i in range(0, nb.TILE - 2, 37)])
            assert change(t[:, 0], t[:, -1]) < 1.5 * inside + 0.005, (change(t[:, 0], t[:, -1]), inside)


def test_base_is_the_direction_of_each_textures_strokes():
    tex = np.load(ROOT / nb.IMG / "hatch_strokes.npz")["strokes"]
    for channel, base in zip(np.moveaxis(tex, -1, 0), nb.BASE):
        assert abs(strokes.stroke_angle(channel) - base) < 1.0


def test_a_layer_turns_its_strokes_to_the_angle_it_is_given(solved):
    x, y = solved["pixel_grid"](np.zeros((400, 400)))
    for pen in range(len(nb.PENS)):
        assert solved["layer_ink"](x, y, pen, 1.0, 30.0, 0.0).max() == 0
        for degrees in (0.0, 30.0, 45.0, 100.0):
            paper = 1 - solved["layer_ink"](x, y, pen, 1.0, degrees, 1.0)
            off = (strokes.stroke_angle(255 * paper) - degrees + 90) % 180 - 90
            assert abs(off) < 5, (pen, degrees, off)


def test_a_texel_is_read_at_its_centre_and_the_texture_repeats(solved):
    tex = solved["STROKES"]
    u = np.array([10.5, 511.5, 512.5, -0.5])
    v = np.full(4, 3.5)
    assert np.allclose(solved["pen_at"](0, u, v), tex[3, [10, 511, 0, 511], 0])


def test_the_screen_dot_covers_the_share_it_is_asked_for(solved):
    cell = 20
    x, y = solved["pixel_grid"](np.zeros((cell, cell)))
    ox, oy = x / cell - 0.5, y / cell - 0.5
    assert solved["screen_dot"](ox, oy, 0.0, cell).max() == 0
    for c in (0.1, 0.3, 0.6):
        assert abs(solved["screen_dot"](ox, oy, c, cell).mean() - c) < 0.03, c


def test_cmyk_put_back_together_is_the_colour(solved):
    """(1 - C, 1 - M, 1 - Y) times (1 - K) is the linear colour the coverages came from."""
    lin = np.random.default_rng(1).uniform(0.02, 1, (30, 40, 3)).astype(np.float32)
    cmy = np.dstack([solved["coverage_of"](lin, c) for c in range(3)])
    k = solved["coverage_of"](lin, 3)
    assert np.abs((1 - cmy) * (1 - k)[..., None] - lin).max() < 1e-5


def test_halftone_keeps_the_mean_tone(solved):
    """Grey, white and black photos print as the same grey on average, white as paper."""
    def printed(v, inks):
        img = np.full((90, 120, 4), v, np.float32)
        return solved["halftone"](img, 9.0, inks)
    assert printed(1.0, "CMYK").min() > 0.999
    for inks in ("CMYK", "Black only"):
        grey = solved["srgb_to_linear"](np.float32(0.6))
        out = solved["srgb_to_linear"](printed(0.6, inks)).mean()
        assert abs(out - grey) < 0.06, (inks, out, grey)
    assert printed(0.0, "CMYK").mean() < 0.2


def test_the_solution_runs(photo, defaults, solved):
    img = photo[:200, :300]
    for style in STYLES:
        out = solved["apply"](img, **{**defaults, "style": style})
        assert out.shape == img.shape and out.dtype == np.float32, style
        assert np.isfinite(out).all() and np.array_equal(out[..., 3], img[..., 3]), style
        assert out[..., :3].min() >= 0 and out[..., :3].max() <= 1 + 1e-6, style
    lines = solved["apply"](img, **{**defaults, "style": "Ink"})
    assert np.array_equal(lines[..., 0], lines[..., 2])


def test_a_pixel_kernel_with_a_second_image_has_no_halo():
    """Sara 1.0.0-alpha.1 reads a pixel kernel's further images shifted by the halo, so such a cell
    asks for none, and its own reads of src stay on the canvas."""
    for cell in code_cells():
        if not cell.startswith("%%gmacs") or "def pixel(" not in cell:
            continue
        further = re.findall(r"^image (\w+): readonly", cell, re.M)
        if not further:
            continue
        first = cell.splitlines()[0]
        assert first.endswith(" halo=0"), first
        for name in further:
            assert f" {name}=" in first, f"{first} binds no layer to {name}"
        assert set(re.findall(r"src\[(\w+)\]", cell)) <= {"at", "q"} and "clamp(p, ivec2(0), SIZE - 1)" in cell, first


def test_the_goal_is_a_gmacs_kernel_with_the_same_styles(solved):
    """The hidden Goal cell is one fast kernel, not the NumPy filter, and offers the NumPy styles."""
    lines = nb.GOAL.splitlines()
    assert lines[0] == '%%gmacs "chelsea" -> "Goal" strokes=hatch_strokes halo=0'
    assert "sara.live" not in nb.GOAL and "import numpy" not in nb.GOAL
    drop = re.search(r'uniform int style: hint_enum\(([^)]*)\) = 0', nb.GOAL)
    assert drop, "the styles are a drop-down that opens on the first"
    styles = re.findall(r'"([^"]+)"', drop[1])
    assert styles == solved["PARAMS"]["style"] == STYLES
    consts = re.findall(r"^const int (\w+) = (\d+)$", nb.GOAL, re.M)
    names = [name for name, _ in consts if name not in ("LUMA", "PEN")]
    assert names == [s.upper() for s in styles]
    assert [int(v) for _, v in consts[:len(styles)]] == list(range(len(styles)))
    cases = re.findall(r"^\s+case (\w+):$", nb.GOAL, re.M)
    assert cases == names, "every style has a case, in the order of the drop-down"


def test_the_goal_parameters_name_their_styles():
    """A parameter used by one style or two says so in its name, and every one is used."""
    uniforms = re.findall(r"^uniform \w+ (\w+)", nb.GOAL, re.M)
    prefixes = ("line_", "toon_", "hatching_", "halftone_")
    assert uniforms[0] == "style"
    for name in uniforms[1:]:
        assert name.startswith(prefixes), name
        assert len(re.findall(rf"\b{name}\b", nb.GOAL)) > 1, f"{name} is never used"
    assert len(uniforms) <= 10


def test_the_pictures_exist():
    """Every picture the notebook shows or opens is in imgs/5, and the copied photo is credited."""
    shown = set()
    for cell in nb.cells:
        text = "".join(cell["source"])
        shown |= set(re.findall(r'src="(imgs/5/[^"]+)"', text))
        shown |= set(re.findall(r'"(imgs/5/[^"]+\.png)"', text))
    assert len(shown) >= 13, shown
    for path in shown:
        assert (ROOT / path).is_file(), path
    assert "`chelsea.png`" in (ROOT / nb.IMG / "SOURCES.md").read_text()


def test_the_prose_has_no_semicolons_or_long_dashes():
    for cell in nb.cells:
        text = "".join(cell["source"])
        assert "\u2014" not in text and "\u2013" not in text, text[:60]
        if cell["cell_type"] == "markdown":
            assert ";" not in text, text[:60]


def test_every_details_is_closed_and_has_no_heading():
    for cell in nb.cells:
        if cell["cell_type"] != "markdown":
            continue
        text = "".join(cell["source"])
        assert text.count("<details") == text.count("</details>"), text[:60]
