"""Runs lesson 3's NumPy solutions as the notebook prints them.

    python -m pytest build/test_lesson_03.py

The kernels need Sara and are not run here. What runs is the NumPy half: the
helpers cell, the given cells unfinished and the solutions, on the lesson's
photo, with PARAMS read by the Krita template's own parser. The kernels'
arithmetic is redone in NumPy where a test needs it: the 2D Gaussian with its
edges clamped, the two passes of one kernel, Sobel's weights and XDoG beside it.
Sobel is a finished kernel, the lesson's tasks are the convolution and the Krita copy,
the bilateral filter is a bonus, and the lesson fills a whole class. The goal is one fast kernel
with the three effects of the brainstorm, not the NumPy filter.
"""
import contextlib
import io
import re
import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "build"))
sys.path.insert(0, str(ROOT / "krita" / "pga_filter"))

import lesson_03_diagrams as diagrams  # noqa: E402
import lesson_03_gradients as gradients  # noqa: E402
import lesson_03_notebook as nb  # noqa: E402
import params  # noqa: E402

W, H = nb.WIDTH, nb.HEIGHT


def namespace(*sources):
    space = {"np": np}
    for source in sources:
        exec(source, space)
    return space


def code_cells():
    return ["".join(c["source"]) for c in nb.cells if c["cell_type"] == "code"]


@pytest.fixture(scope="module")
def photo():
    return diagrams.load("coffee.png")


@pytest.fixture(scope="module")
def defaults():
    return params.defaults(params.parse(namespace(nb.PARAMS_NP)["PARAMS"]))


@pytest.fixture(scope="module")
def solved():
    return namespace(nb.HELPERS_NP, nb.SOLUTION_BLUR_NP, nb.PARAMS_NP, nb.SOLUTION_APPLY)


def test_the_template_reads_params(defaults):
    assert defaults == {"mode": "Blur", "sigma": nb.SIGMA, "sharpen": 1.0}


def test_the_photo_is_the_canvas_size():
    assert Image.open(ROOT / nb.IMG / "coffee.png").size == (W, H)
    assert f"sara.init(width={W}, height={H})" in code_cells()[0]


def test_the_own_grid_starts_as_sharpen_mirrored():
    numbers = re.search(r"own\[4\] = \{([^}]*)\}", nb.CONV)[1]
    assert [float(n) for n in numbers.split(",")] == nb.OWN
    assert np.array_equal(nb.preset_weights("Own grid", spread=1), [[0, -1, 0], [-1, 5, -1], [0, -1, 0]])
    assert np.allclose(nb.preset_weights("Own grid", [1, 1, 1, 1], spread=1), np.full((3, 3), 1 / 9))
    assert "own[(1 - abs(gj)) * 2 + (1 - abs(gi))] / float(spread * spread)" in nb.CONV


def test_the_own_grid_spreads_each_weight_over_a_square():
    """With spread s the 3 x 3 grid is a 3s x 3s kernel of s x s squares, each square summing to its
    weight, and the opening spread makes the default sharpen big enough to see on the photo."""
    assert f"uniform int spread: hint_range(1, 9, 2) = {nb.SPREAD}" in nb.CONV
    assert "return (3 * spread - 1) / 2" in nb.CONV and "(i + r) / spread - 1" in nb.CONV
    assert nb.own_reach(9) <= 16 and 2 * nb.own_reach(nb.SPREAD) + 1 == 3 * nb.SPREAD
    for s in (1, 3, 5, 9):
        w = nb.preset_weights("Own grid", spread=s)
        assert w.shape == (3 * s, 3 * s)
        blocks = w.reshape(3, s, 3, s).sum(axis=(1, 3))
        assert np.allclose(blocks, nb.preset_weights("Own grid", spread=1)), s
    assert np.allclose(nb.preset_weights("Own grid", [1, 1, 1, 1], spread=3), np.full((9, 9), 1 / 81))


def test_the_presets_are_the_kernels_constants():
    """Every preset sums to 1 but the edges, which sum to 0, and the kernel divides by the same sums."""
    for name, r in nb.PRESETS.items():
        w = nb.preset_weights(name)
        assert w.shape == (2 * r + 1, 2 * r + 1), name
        assert abs(w.sum() - (0.0 if name.startswith("Edges") else 1.0)) < 1e-9, name
        assert r <= 16, name                   # within the 16 pixels Sara reads past the edge unasked
        if name != "Own grid":                 # its reach follows spread, the test above checks it
            assert f"case {name.split()[0].upper()}:\n            return {r}" in nb.CONV, name
    disc = (nb.preset_weights("Disc 25 x 25") > 0).sum()
    assert f"return 1.0 / {disc}.0" in nb.CONV and "return 1.0 / 225.0" in nb.CONV
    gauss = nb.preset_weights("Gauss 25 x 25")
    assert abs(gauss[12, 12] - 1 / float(re.search(r"/ 32\.0\) / ([\d.]+)", nb.CONV)[1])) < 1e-6
    assert "hint_enum(" + ", ".join(f'"{n}"' for n in nb.PRESETS) + ")" in nb.CONV


def test_every_layer_is_made_before_it_is_read():
    """Run top to bottom, no cell reads a layer that no cell above it made."""
    made = set()
    for cell in code_cells():
        first = cell.splitlines()[0]
        reads = re.findall(r'^%%gmacs "([^"]+)"', first)
        reads += re.findall(r'(?:doc\.layer|sara\.check|sara\.bench)\("([^"]+)"', cell)
        reads += re.findall(r'source="([^"]+)"', cell)
        made |= set(re.findall(r'into="([^"]+)"', cell))     # the second pass, which the same cell shows
        for name in reads:
            assert name in made, f"{name} is read before any cell makes it"
        made |= set(re.findall(r'import_image\("imgs/3/([^"]+)\.png"\)', cell))
        made |= set(re.findall(r'(?:new_layer\(|-> |target=)"([^"]+)"', cell))


def test_the_blur_is_the_2d_kernel(photo, solved):
    """blur, rows then columns, is the 2D kernel's weighted square of 3 sigma with the edges clamped."""
    sigma = 1.5
    r = int(np.ceil(3 * sigma))
    lin = solved["srgb_to_linear"](photo[:120, :160, :3].astype(np.float64))
    p = np.pad(lin, ((r, r), (r, r), (0, 0)), mode="edge")
    total, weight = np.zeros_like(lin), 0.0
    for dy in range(-r, r + 1):
        for dx in range(-r, r + 1):
            k = np.exp(-(dx * dx + dy * dy) / (2 * sigma * sigma))
            total += k * p[r + dy:r + dy + 120, r + dx:r + dx + 160]
            weight += k
    assert np.abs(solved["blur"](lin, sigma) - total / weight).max() < 1e-9


def printed(source):
    """What a code cell prints, run with NumPy."""
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        exec(source, {"np": np})
    return out.getvalue().split()


def test_one_pixel_by_hand_is_the_figures_window():
    """The NumPy and the plain Python cell of section 1 take the orange window of box_window.png and
    print its mean, as the figure writes it."""
    n = 9
    j, i = np.mgrid[0:n, 0:n]
    patch = np.where(i + j > n - 1, 0.9, np.where(i + j < n - 1, 0.1, 0.5))
    window = patch[3:6, 2:5]                     # around (row 4, column 3), the figure's `at`
    assert "at = (4, 3)" in Path(diagrams.__file__).read_text()
    space = {"np": np}
    exec(nb.BOX_NUMPY.split("print")[0], space)
    assert np.array_equal(space["f"], window)
    exec(nb.BOX_LOOPS.split("g = 0.0")[0], space)
    assert np.array_equal(np.array(space["f"]), window)
    assert printed(nb.BOX_NUMPY) == ["0.28", "0.28"]
    assert printed(nb.BOX_LOOPS) == ["0.00"]                 # task 1 as the student gets it
    assert printed(nb.BOX_LOOPS.replace(nb.BOX_LOOPS_STUB, nb.SOLUTION_BOX_LOOPS)) == ["0.28"]
    assert f"{window.mean():.2f}" == "0.28"


def test_sobel_by_hand_is_the_figures_pixel():
    space = {"np": np}
    with contextlib.redirect_stdout(io.StringIO()):
        exec(nb.SOBEL_BY_HAND, space)
    assert np.array_equal(space["L"], diagrams.SOBEL_PATCH)
    assert np.array_equal(space["Gx"], diagrams.SOBEL_GX)
    assert abs(space["gx"] - 1.8) < 1e-9 and abs(space["gy"] - 1.8) < 1e-9
    assert "1.8, 1.8" in " ".join(printed(nb.SOBEL_BY_HAND))


def test_the_two_passes_are_the_2d_kernel(photo, solved):
    """The one-pass kernel, along x on the photo and along y on what it wrote, each reading and
    writing sRGB, is the 2D Gaussian of Gauss 2D, as Blur Y and Gauss 2D are said to look alike."""
    to_lin, to_srgb = solved["srgb_to_linear"], solved["linear_to_srgb"]
    sigma = 3.0
    r = int(np.ceil(3 * sigma))
    k = np.exp(-np.arange(-r, r + 1) ** 2 / (2 * sigma * sigma))
    img = photo[:90, :120, :3].astype(np.float64)

    def one_pass(a, axis):
        n = a.shape[axis]
        p = np.pad(to_lin(a), [(r, r) if ax == axis else (0, 0) for ax in range(3)], mode="edge")
        total = sum(k[i] * np.take(p, range(i, i + n), axis=axis) for i in range(2 * r + 1))
        return to_srgb(total / k.sum())

    two = one_pass(one_pass(img, 1), 0)
    p = np.pad(to_lin(img), ((r, r), (r, r), (0, 0)), mode="edge")
    w = np.outer(k, k)
    flat = sum(w[dy, dx] * p[dy:dy + 90, dx:dx + 120] for dy in range(2 * r + 1) for dx in range(2 * r + 1))
    assert np.abs(two - to_srgb(flat / w.sum())).max() < 1e-9
    assert "src[at + i * step]" in nb.PASS and "if along_y:" in nb.PASS
    assert nb.PASS.splitlines()[0] == '%%gmacs "coffee" -> "Blur X" halo=32'
    assert 'first = doc.kernels["Blur X"]' in nb.SECOND_PASS and "along_y=True" in nb.SECOND_PASS
    assert 'into="Blur Y"' in nb.SECOND_PASS and "%%gmacs" not in nb.SECOND_PASS   # the same kernel, rerun
    assert 'sigma: hint_range(0.5, 8) = 3.0' in nb.PASS and 'sigma: hint_range(0.5, 8) = 3.0' in nb.GAUSS_2D


def test_the_bench_says_what_it_measures():
    """The class learns the canvas and the kernel size of the timing, in the text and from the cell."""
    side = 2 * int(np.ceil(3 * nb.SIGMA)) + 1
    before = markdown_text().split("## 4. Hrany")[0].split("### Oddělitelnost")[1]
    assert f"{W} × {H}" in before and f"{side} × {side}, {side * side} sousedů" in before
    assert f"2 × {side}, tedy {2 * side}" in before
    assert "pixels.shape" in nb.BENCH and 'doc.kernels["Gauss 2D"]["params"].get("sigma", 3.0)' in nb.BENCH
    assert f'.get("sigma", {nb.SIGMA})' in nb.BENCH and f"= {nb.SIGMA}" in nb.GAUSS_2D


def test_xdog_is_beside_sobel_with_fixed_values(photo):
    """The Sobel cell's XDoG has its values as constants, reads within Sara's 16 pixels and is
    lesson 5's formula."""
    for name in ("SIGMA", "K", "P", "EPSILON", "PHI"):
        value = getattr(nb, f"XDOG_{name}")
        assert f"const float XDOG_{name} = {value}" in nb.SOBEL, name
        assert f"uniform float {name.lower()}" not in nb.SOBEL, name
    assert int(np.ceil(3 * nb.XDOG_K * nb.XDOG_SIGMA)) <= 16
    assert "(1.0 + XDOG_P) * blurred.x - XDOG_P * blurred.y" in nb.SOBEL
    assert "1.0 + tanh(XDOG_PHI * (s - XDOG_EPSILON))" in nb.SOBEL
    assert "S = (1 + p)" in markdown_text().split("## 5. Zaostření")[0]


def test_the_edge_rules_are_only_mentioned():
    """Section 1 names the rules and what Sara does with none, and no kernel shifts the photo any more."""
    text = markdown_text()
    part = text.split("### Za okrajem obrázku")[1].split("## 2. Konvoluce")[0]
    for rule in ("Zero", "Clamp", "Mirror", "Wrap", "Halo (Sára)", "Skip"):
        assert f"| {rule} |" in part, rule
    assert f"{diagrams.SARA_HALO} pixelů" in part and "`halo=32`" in part and "```" not in part
    assert "váhu 0" in part and "součtem vah, které zbyly" in part
    assert text.index("### Za okrajem obrázku") < text.index("## 2. Konvoluce")
    assert not any('"Shifted"' in c for c in code_cells()) and not hasattr(nb, "EDGES")


def test_three_boxes_are_nearly_the_gaussian():
    """The cell after the associativity says what box_to_gauss.png draws: the box convolved with itself
    grows the variance n r(r + 1) / 3 and is within the stated part of the Gaussian's peak by the third."""
    text = markdown_text()
    part = text.split("### Oddělitelnost")[1].split("## 4. Hrany")[0]
    assert "$$(I * W) * W * W = I * (W * W * W)$$" in part and "box_to_gauss.png" in part
    assert part.index("Proč je konvoluce asociativní") < part.index("(I * W) * W * W") < part.index("První průchod")
    for n in range(1, diagrams.REPEATS + 1):
        k, g = diagrams.repeated_box(n)
        x = np.arange(len(k)) - len(k) // 2
        r = diagrams.REPEAT_R
        assert np.isclose(k.sum(), 1) and np.isclose((k * x * x).sum(), n * r * (r + 1) / 3)
    k, g = diagrams.repeated_box(3)
    said = int(re.search(r"nejvýš o (\d+) % jeho vrcholu", part).group(1))
    assert round(100 * np.abs(k - g).max() / g.max()) == said
    assert r"\sigma = \sqrt{n\, r(r + 1) / 3}" in part


def test_the_maths_recap_opens_the_lesson():
    """A collapsed recap stands above the goal and names what the sections lean on."""
    text = markdown_text()
    recap = text.split("📐 Opakování matematiky")[1].split("</details>")[0]
    assert text.index("📐 Opakování matematiky") < text.index("## Cíl lekce")
    for term in ("skalární součin", "vnější součin", "Hodnost", "Centrální limitní věta", "68 %",
                 "polárních souřadnicích", "Gradient", "Druhá derivace", "Taylorův polynom",
                 "(1\\;\\,{-2}\\;\\,1)"):
        assert term in recap, term
    assert "<details>" not in recap and "\n#" not in recap      # one collapsed block, no heading inside


def test_the_gradient_tools_put_a_picture_back_together():
    rng = np.random.default_rng(0)
    u = rng.random((37, 53))
    assert np.allclose(gradients.integrate(*gradients.grad(u), u.mean()), u)
    bands, rest = gradients.laplacian_pyramid(u, 3)
    assert np.allclose(gradients.collapse(bands, rest), u)
    img = rng.random((40, 50, 3))
    mask = np.zeros((40, 50), bool)
    mask[10:30, 12:40] = True
    assert np.allclose(gradients.fill(img, mask, gradients.differences(img)), img, atol=1e-5)
    ramp = np.dstack([np.add.outer(np.arange(40.0), np.arange(50.0))] * 3) / 100
    other = ramp + 0.3                       # the same gradients, other colours: the border's colours win
    assert np.allclose(gradients.fill(ramp, mask, gradients.differences(other)), ramp, atol=1e-5)


def test_the_centaur_has_no_hem():
    """Pasted, the torso ends on the horse in a step of colour. In the gradient domain the step
    all but goes, and nothing outside the torso changes."""
    headless, pasted, blended, mask, body = gradients.centaur()
    hem = mask[:-1] & body[1:] & ~mask[1:]                  # the torso's last row, the horse below
    assert hem.sum() > 100
    step = {name: np.abs(u[:-1] - u[1:])[hem].mean() for name, u in (("pasted", pasted), ("blended", blended))}
    assert step["pasted"] > 0.08 and step["blended"] < step["pasted"] / 10, step
    assert np.array_equal(np.where(mask[..., None], 0, blended), np.where(mask[..., None], 0, headless))
    head = ~body & (np.linalg.norm(headless - gradients.photo("whistlejacket.jpg"), axis=2) > 0.15)
    assert head.sum() > 20000                               # the head, neck and mane are gone


def test_the_sun_shows_only_in_the_gradient_grey():
    """The bonus says the sun all but vanishes in lightness and stays light in the gradient grey."""
    painting = gradients.photo("monet_sunrise.jpg")
    L = gradients.oklab(painting)[..., 0]
    grey = gradients.gradient_grey(painting)
    yy, xx = np.mgrid[:L.shape[0], :L.shape[1]]
    dist = np.hypot(yy - gradients.SUN[0], xx - gradients.SUN[1])
    sun, sky = dist < 12, (dist > 30) & (dist < 50)
    assert abs(L[sun].mean() - L[sky].mean()) < 0.02
    assert grey[sun].mean() - grey[sky].mean() > 0.05
    assert abs(grey.mean() - L.mean()) < 1e-9


def test_every_photo_names_its_source():
    """Each photo of imgs/3 that no script draws has its file, author and licence in SOURCES.md."""
    sources = (ROOT / nb.IMG / "SOURCES.md").read_text()
    for name in ("monet_sunrise.jpg", "arch_under.jpg", "arch_over.jpg", "whistlejacket.jpg",
                 "ingres_torso.jpg"):
        row = next(line for line in sources.splitlines() if line.startswith(f"| `{name}`"))
        assert "commons.wikimedia.org" in row and ("CC BY-SA 3.0" in row or "public domain" in row), name
    assert "`gradient_hdr.jpg`" in sources and "lesson_03_gradients.py" in sources
    assert "`ingres_torso_mask.png`" in sources and (ROOT / nb.IMG / "ingres_torso_mask.png").exists()
    text = markdown_text()
    for name in re.findall(r'src="[^"]*/(gradient_[a-z]+\.(?:png|jpg))"', text):
        assert (ROOT / nb.IMG / name).exists(), name


def test_sobels_weights_are_the_matrices():
    gx = np.array([[i * (2 - abs(j)) for i in (-1, 0, 1)] for j in (-1, 0, 1)])
    gy = np.array([[j * (2 - abs(i)) for i in (-1, 0, 1)] for j in (-1, 0, 1)])
    assert np.array_equal(gx, [[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]])
    assert np.array_equal(gy, gx.T)
    assert "vec2(i * (2 - abs(j)), j * (2 - abs(i)))" in nb.SOBEL
    assert "TODO" not in nb.SOBEL
    # Without the average the column is (0 4 0), the same sum as (1 2 1), so a straight edge is as strong.
    central = np.array([[i * 4 * (1 - abs(j)) for i in (-1, 0, 1)] for j in (-1, 0, 1)])
    assert np.array_equal(central, [[0, 0, 0], [-4, 0, 4], [0, 0, 0]])
    assert np.abs(central).sum() == np.abs(gx).sum()
    assert "vec2(i * 4 * (1 - abs(j)), j * 4 * (1 - abs(i)))" in nb.SOBEL
    assert f"c = clamp(c + {nb.GRAIN} * grain, 0.0, 1.0)" in nb.SOBEL and "uniform bool noisy_photo" in nb.SOBEL
    text = markdown_text().split("## 4. Hrany")[1].split("## 5.")[0]
    assert "sobel_smoothing.png" in text and r"$(0\;\,4\;\,0)$" in text


def test_the_kernels_reach_as_far_as_they_read():
    """The goal reads out to 2.5 blur_size, within Sara's 16 pixels, and the bilateral filter out to
    3 sigma at its largest sigma."""
    size = float(re.search(r"blur_size: hint_range\(0.5, (\d+)\)", nb.GOAL)[1])
    assert "int(ceil(2.5 * blur_size))" in nb.GOAL and int(np.ceil(2.5 * size)) <= 16
    assert f"R_MAX = {int(np.ceil(2.5 * size))} " in nb.GOAL     # the shared rows reach the largest blur
    sigma = float(re.search(r"sigma: hint_range\(0.5, (\d+)\)", nb.BILATERAL)[1])
    assert int(np.ceil(3 * sigma)) <= int(re.search(r"halo=(\d+)", nb.BILATERAL)[1])
    radius = int(re.search(r"radius: hint_range\(1, (\d+)\)", nb.SPACES)[1])
    assert f"halo={radius}" in nb.SPACES.splitlines()[0]
    sigma = float(re.search(r"sigma: hint_range\(0.5, (\d+)\)", nb.SHARPEN)[1])
    assert int(np.ceil(3 * sigma)) <= 16 and "halo=" not in nb.SHARPEN.splitlines()[0]
    sigma = float(re.search(r"sigma: hint_range\(0.5, (\d+)\)", nb.GAUSS_2D)[1])
    assert int(np.ceil(3 * sigma)) <= 32 and "halo=32" in nb.GAUSS_2D.splitlines()[0]


def test_the_enums_are_matched_by_name():
    presets = [name.split()[0].upper() for name in nb.PRESETS]
    for kernel, names in ((nb.CONV, presets), (nb.GOAL, ["BLUR", "EDGES", "DENOISE"]),
                          (nb.SHARPEN, ["BLURRED", "DETAIL", "SHARPENED"]), (nb.SOBEL, ["SOBEL", "CENTRAL", "XDOG"])):
        for i, name in enumerate(names):
            assert f"const int {name} = {i}" in kernel
            assert f"case {name}:" in kernel, name          # every choice has its own case
        assert "match " in kernel and " == 1" not in kernel
    for name in ("BLUR", "SHARPEN", "SRGB", "LINEAR", "OKLAB"):
        assert f"case {name}:" in nb.SPACES, name


def test_the_shared_row_fits_the_largest_sigma():
    assert "R_MAX = 24" in nb.SHARED and int(np.ceil(3 * 8.0)) == 24
    assert 'halo=32 sigma=3' in nb.SHARED.splitlines()[0]


def test_the_solution_runs(photo, defaults, solved):
    img = photo[:200, :300]
    for mode in ("Blur", "Sharpen"):
        out = solved["apply"](img, **{**defaults, "mode": mode})
        assert out.shape == img.shape and out.dtype == np.float32, mode
        assert np.isfinite(out).all() and np.array_equal(out[..., 3], img[..., 3]), mode
    same = solved["apply"](img, **{**defaults, "mode": "Sharpen", "sharpen": 0.0})
    assert np.abs(same - img).max() < 1e-5
    soft = solved["apply"](img, **defaults)
    sharp = solved["apply"](img, **{**defaults, "mode": "Sharpen"})
    detail = np.abs(np.diff(img[..., 1], axis=1)).mean()
    assert np.abs(np.diff(soft[..., 1], axis=1)).mean() < detail < np.abs(np.diff(sharp[..., 1], axis=1)).mean()


def test_the_goal_is_one_kernel_with_the_three_effects():
    """The hidden Goal cell is a kernel on the photo, one effect per question of the brainstorm,
    and every control it shows is used."""
    lines = nb.GOAL.splitlines()
    assert lines[0].startswith('%%gmacs "coffee" -> "Goal" ')
    assert 'hint_enum("Blur", "Edges", "Denoise")' in nb.GOAL and "sara.live" not in nb.GOAL
    body = nb.GOAL.split("const int BLUR")[1]
    names = re.findall(r"^    (?:int|float|bool) (\w+)", nb.GOAL.split("params:")[1].split("const int")[0], flags=re.M)
    assert names == ["effect", "blur_size", "tolerance", "noisy_photo"]
    for name in names:
        assert re.search(rf"\b{name}\b", body), name
        assert f" {name}=" in lines[0], name          # the line gives each its opening value
    text = markdown_text().split("## Jak byste")[0].split("## Cíl lekce")[1]
    for name in ("effect", "blur_size", "tolerance", "noisy_photo"):
        assert f"`{name}`" in text, name


def test_the_pictures_exist():
    """Every picture the notebook shows or opens is in imgs/3, and the copied photo is credited."""
    shown = set()
    for cell in nb.cells:
        text = "".join(cell["source"])
        shown |= set(re.findall(r'src="(imgs/3/[^"]+)"', text))
        shown |= set(re.findall(r'"(imgs/3/[^"]+\.png)"', text))
    assert len(shown) >= 16, shown
    for path in shown:
        assert (ROOT / path).is_file(), path
    assert "`coffee.png`" in (ROOT / nb.IMG / "SOURCES.md").read_text()


def markdown_text():
    return "\n".join("".join(c["source"]) for c in nb.cells if c["cell_type"] == "markdown")


def test_the_krita_port_is_given_and_one_task_copies_it():
    """The NumPy cells run as they are, with no TODO, and the only task of section 6 is the copy, in class."""
    cells = code_cells()
    assert not [c for c in cells if "TODO" in c and "def apply" in c]
    text = markdown_text()
    assert text.count("### 🎯 Úkol") == 3 and text.count("### 🎯 Bonus: bilaterální filtr") == 1
    assert "Doma" not in text
    assert "## 6. Do Krity" in text and "Úkol 3: filtr v Kritě" in text
    assert "TITLE = \"Blur and sharpen\"" in text
    assert "def apply" in nb.SOLUTION_APPLY and "def blur" in nb.SOLUTION_BLUR_NP
    assert any("sara.live(apply, PARAMS" in c for c in cells)


def test_every_task_is_preceded_by_its_formula():
    """A $$ formula stands in its section above the task's details (the Krita copy needs none)."""
    seen = ""
    for cell in nb.cells:
        if cell["cell_type"] != "markdown":
            continue
        text = "".join(cell["source"])
        if text.startswith("## "):
            seen = ""
        if text.startswith("### 🎯") and "filtr v Kritě" not in text:
            assert "$$" in seen + text.split("<details>")[0], text.splitlines()[0]
        seen += text


def test_the_tasks_come_in_order_and_sobel_is_not_one():
    text = markdown_text()
    heads = re.findall(r"^### 🎯 (.*?):", text, flags=re.M)
    assert heads == ["Úkol 1", "Úkol 2", "Úkol 3", "Bonus"]
    assert text.index("Úkol 1: průměr dvěma cykly") < text.index("### Za okrajem obrázku")
    sections = re.findall(r"^## (.*)$", text, flags=re.M)
    assert sections == ["Cíl lekce", "Jak byste to udělali?", "1. Rozmazání", "2. Konvoluce",
                        "3. Gauss ve dvou průchodech", "4. Hrany", "5. Zaostření", "6. Do Krity",
                        "7. Rozmazání, které nechá hrany (bonus)", "Nepovinné: sdílená paměť a druhá derivace",
                        "Bonus: k čemu se hodí gradient", "Shrnutí"]
    assert "Úkol 4" not in text and "úkolu 1" not in text and not hasattr(nb, "SOLUTION_SOBEL") and not hasattr(nb, "BLUR_X")
    cells = code_cells()
    first = cells.index(nb.PASS)
    assert cells[first + 1:first + 3] == [nb.SECOND_PASS, nb.BENCH]     # one kernel, rerun, then timed
    separability = text.split("### Oddělitelnost")[1].split("## 4. Hrany")[0]
    assert "🎯" not in separability
    assert "lekce 4" in text.split("## Shrnutí")[1]
    for short in ("krátká", "hned za ní", "do hodiny se nevejde", "nepovinná sekce"):
        assert short not in text, short


def test_the_lesson_opens_with_a_brainstorm_after_the_goal():
    text = markdown_text()
    assert text.index("## Cíl lekce") < text.index("## Jak byste to udělali?") < text.index("## 1. Rozmazání")
    brainstorm = text.split("## Jak byste to udělali?")[1].split("## 1. Rozmazání")[0]
    heads = re.findall(r"^### (.*)$", brainstorm, flags=re.M)
    assert heads == ["Rozmazání", "Hrany", "Rozmazání, které nechá hrany"]
    assert brainstorm.count("<details><summary>💭 Nápady</summary>") == 3
    assert text.count("<details><summary>💭 Nápady</summary>") == 3
    assert "```" not in markdown_text().split("## 1. Rozmazání")[0]


def test_no_heading_hides_in_a_details_and_every_details_closes():
    for cell in nb.cells:
        if cell["cell_type"] != "markdown":
            continue
        text = "".join(cell["source"])
        assert text.count("<details") == text.count("</details>"), text[:60]
    open_ = 0
    for cell in nb.cells:
        if cell["cell_type"] != "markdown":
            continue
        fenced = False
        for line in "".join(cell["source"]).splitlines():
            fenced ^= line.startswith("```")
            if line.startswith("#") and not fenced:
                assert open_ == 0, line
            open_ += line.count("<details") - line.count("</details>")
    assert open_ == 0


def test_the_prose_has_no_semicolon_or_long_dash():
    for cell in nb.cells:
        text = "".join(cell["source"])
        if cell["cell_type"] == "markdown":
            text = re.sub(r"\$[^$]*\$", "", text)
        assert "\u2014" not in text and "\u2013" not in text, text[:60]
        assert ";" not in text.replace("&nbsp;", ""), text[:60]
