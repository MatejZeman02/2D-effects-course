"""Runs lesson 4's NumPy solutions as the notebook prints them.

    python -m pytest build/test_lesson_04.py

The kernels need Sara and are not run here. What runs is the NumPy half: the
helpers cell, the given cells unfinished and the solutions, on the lesson's
photos, with PARAMS read by the Krita template's own parser. The kernels'
arithmetic is redone in NumPy where a test needs it, the DFT's whole turns
dropped as integers and the blur's neighbours wrapped around the canvas.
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

import lesson_04_diagrams as diagrams  # noqa: E402
import lesson_04_notebook as nb  # noqa: E402
import params  # noqa: E402

N = nb.SIDE
MODES = ["Deblur", "Deblur motion", "Low pass", "High pass"]


def namespace(*sources):
    space = {"np": np}
    for source in sources:
        exec(source, space)
    return space


def code_cells():
    return ["".join(c["source"]) for c in nb.cells if c["cell_type"] == "code"]


@pytest.fixture(scope="module")
def photo():
    return diagrams.load("astronaut.png")


@pytest.fixture(scope="module")
def blurry():
    return diagrams.load("astronaut_blur.png")


@pytest.fixture(scope="module")
def defaults():
    return params.defaults(params.parse(namespace(nb.PARAMS_NP)["PARAMS"]))


@pytest.fixture(scope="module")
def solved():
    return namespace(nb.HELPERS_NP, nb.SOLUTION_SPECTRUM, nb.GAUSSIAN_NP, nb.MOTION_NP,
                     nb.SOLUTION_FILTER, nb.SOLUTION_WIENER, nb.PARAMS_NP, nb.APPLY_NP)


def test_the_template_reads_params(defaults):
    assert defaults == {"mode": "Deblur", "sigma": nb.BLUR_SIGMA, "length": nb.MOTION_LENGTH,
                        "angle": nb.MOTION_ANGLE, "noise": 0.01}


def test_the_photos_are_the_canvas_size():
    """The canvas the setup cell asks for, the photos and every N in the kernels are one size."""
    for name in ("astronaut.png", "astronaut_blur.png", "brick.png", "car.png", "car_blur.png", "car_motion.png"):
        assert Image.open(ROOT / nb.IMG / name).size == (N, N), name
    assert f"sara.init(width={N}, height={N})" in code_cells()[0]
    kernels = [c for c in code_cells() if c.startswith("%%gmacs")]
    assert len(kernels) == 4
    for kernel in kernels:
        assert set(re.findall(r"const int N = (\d+)", kernel)) <= {str(N)}
    assert f"/ {N}.0" in nb.WAVE
    assert f"* {N} ** 2" in code_cells()[[i for i, c in enumerate(code_cells()) if "F_gpu =" in c][0]]


def test_every_layer_is_made_before_it_is_read():
    """Run top to bottom, no cell reads a layer that no cell above it made."""
    made = set()
    for cell in code_cells():
        first = cell.splitlines()[0]
        reads = re.findall(r'^%%gmacs "([^"]+)"', first)
        reads += re.findall(r'doc\.layer\("([^"]+)"', cell)
        reads += re.findall(r'source="([^"]+)"', cell)
        for name in reads:
            assert name in made, f"{name} is read before any cell makes it"
        made |= set(re.findall(r'import_image\("imgs/4/([^"]+)\.png"\)', cell))
        made |= set(re.findall(r'(?:new_layer\(|-> |target=)"([^"]+)"', cell))


def test_the_spectrum_of_a_wave_is_three_dots(solved):
    """The wave kernel's picture, redone in NumPy, has its dots at the middle and at plus and minus (u, v)."""
    y, x = np.mgrid[0:N, 0:N]
    for u, v, phase in ((8, 4, 0.0), (8, -4, 90.0), (-3, 17, 200.0)):
        wave = 0.5 + 0.5 * np.cos(2 * np.pi * (u * x + v * y) / N + np.radians(phase))
        picture = solved["spectrum"](np.fft.fft2(wave))
        assert picture.shape == (N, N, 4) and np.all(picture[..., 3] == 1)
        grey = picture[..., 0]
        assert grey.min() >= 0 and grey.max() == 1 and grey[N // 2, N // 2] == 1
        bright = {(int(r) - N // 2, int(c) - N // 2) for r, c in zip(*np.nonzero(grey > 0.5))}
        assert bright == {(0, 0), (v, u), (-v, -u)}


def test_two_passes_with_whole_turns_dropped_are_the_dft(photo, solved):
    """The rows' and the columns' sums of the kernels, angles from (u * x) % N, give np.fft.fft2 / N^2."""
    L = solved["lightness"](photo).astype(np.float64)
    k = np.arange(N)
    W = np.exp(1j * (-2 * np.pi * ((k[:, None] * k[None, :]) % N) / N))
    rows = L @ W.T / N                       # DFT rows: (y, u)
    both = W @ rows / N                      # DFT: (v, u)
    assert np.abs(rows - np.fft.fft(L, axis=1) / N).max() < 1e-9
    assert np.abs(both - np.fft.fft2(L) / N ** 2).max() < 1e-9


def test_gaussian_filter_is_the_spectrum_of_the_kernels_weights(solved):
    """H is 1 at zero frequency, the DFT of the weights the blur kernel sums, and close to the Gaussian's formula."""
    H = solved["gaussian_filter"](N, N, 3.0)
    assert H.shape == (N, N) and np.isclose(H[0, 0], 1) and np.abs(H.imag).max() < 1e-12
    d = np.minimum(np.arange(N), N - np.arange(N))         # distance to pixel 0, around the edge
    weights = np.exp(-(d[:, None] ** 2 + d[None, :] ** 2) / (2 * 3.0 ** 2))
    weights[np.maximum(d[:, None], d[None, :]) > 12] = 0    # the kernel's square of 4 sigma
    assert np.abs(np.fft.fft2(weights / weights.sum()) - H).max() < 1e-12
    f = np.fft.fftfreq(N)
    formula = np.exp(-2 * np.pi ** 2 * 3.0 ** 2 * (f[:, None] ** 2 + f[None, :] ** 2))
    assert np.abs(formula - H).max() < 1e-3
    # a picture that is not square, odd or even: the centre ends at pixel [0, 0] all the same
    for h, w in ((64, 48), (65, 47)):
        tall = solved["gaussian_filter"](h, w, 2.0)
        assert tall.shape == (h, w) and np.abs(tall.imag).max() < 1e-12
        assert np.isclose(tall[1, 0], np.exp(-2 * np.pi ** 2 * 4.0 / h ** 2), atol=1e-4)
        assert np.isclose(tall[0, 1], np.exp(-2 * np.pi ** 2 * 4.0 / w ** 2), atol=1e-4)
    # a picture smaller than the kernel gets a kernel cut to its size, not an error
    small = solved["gaussian_filter"](20, 30, 8.0)
    assert small.shape == (20, 30) and np.isclose(small[0, 0], 1)


def test_filter_fft_matches_the_blur_kernel(photo, solved):
    """filter_fft with the Gaussian H in linear light is the kernel's wrapped, weighted sum of 4 sigma around each pixel."""
    sigma = 1.5
    r = int(np.ceil(4 * sigma))
    lin = solved["srgb_to_linear"](photo[..., :3].astype(np.float64))
    total, weight = np.zeros_like(lin), 0.0
    for dy in range(-r, r + 1):
        for dx in range(-r, r + 1):
            k = np.exp(-(dx * dx + dy * dy) / (2 * sigma * sigma))
            total += k * np.roll(lin, (-dy, -dx), axis=(0, 1))
            weight += k
    gpu = solved["linear_to_srgb"](total / weight)
    blurred = np.dstack([solved["filter_fft"](lin[..., c], solved["gaussian_filter"](N, N, sigma)) for c in range(3)])
    assert np.abs(gpu - solved["linear_to_srgb"](blurred)).max() < 0.003
    assert np.allclose(blurred.mean(axis=(0, 1)), lin.mean(axis=(0, 1)))     # H is 1 at zero frequency


def test_wiener_undoes_a_clean_blur(solved):
    """Without noise and with K near zero the filter gives back the picture the blur was made from."""
    rng = np.random.default_rng(4)
    picture = rng.random((64, 48))
    H = solved["gaussian_filter"](*picture.shape, 1.0)
    blurred = solved["filter_fft"](picture, H)
    assert np.abs(blurred - picture).max() > 0.1
    assert np.abs(solved["wiener"](blurred, H, 1e-14) - picture).max() < 1e-6


def test_wiener_undoes_a_motion_blur(solved):
    """The line's H changes sign and has near zeros, and the same wiener still gives the picture back."""
    rng = np.random.default_rng(5)
    picture = rng.random((64, 64))
    H = solved["motion_filter"](64, 64, 9, 30)
    assert H.real.min() < -0.05 and np.isclose(H[0, 0], 1)
    blurred = solved["filter_fft"](picture, H)
    assert np.abs(blurred - picture).max() > 0.1
    assert np.abs(solved["wiener"](blurred, H, 1e-3) - picture).mean() < 0.15


def letter_edges(grey):
    """How much the letters of "PGA 321" on the plate of car.png change from pixel to pixel: sharp letters
    have many edges, blurred ones few."""
    return np.abs(np.diff(grey[446:459, 231:286], axis=1)).mean()


def test_the_shaken_car_is_the_diagram_script_s_and_wiener_reads_the_plate():
    """car_motion.png is what the diagram script makes of car.png, and the lesson's filter at K = 1e-3
    brings the plate back: the plate's dark letters on its light ground get several times more contrast."""
    sharp = diagrams.load("car.png")
    shipped = np.asarray(Image.open(ROOT / nb.IMG / "car_motion.png").convert("RGB"))
    assert np.array_equal(diagrams.car_photo(sharp), shipped)
    fixed = diagrams.deblur_car(shipped.astype(np.float64) / 255, 1e-3).mean(axis=2)
    blurred = shipped.astype(np.float64).mean(axis=2) / 255
    before, after, truth = (letter_edges(a) for a in (blurred, fixed, sharp[..., :3].mean(axis=2)))
    assert after > 4 * before and after > 0.7 * truth, (before, after, truth)


def test_the_gaussian_car_is_the_lessons_blur_and_wiener_reads_the_plate(solved):
    """car_blur.png is what the diagram script makes of car.png, and Wiener at the lesson's K reads the plate."""
    sharp = diagrams.load("car.png")
    shipped = np.asarray(Image.open(ROOT / nb.IMG / "car_blur.png").convert("RGB"))
    assert np.array_equal(diagrams.blurred_photo(sharp), shipped)
    lin = solved["srgb_to_linear"](shipped.astype(np.float64) / 255)
    H = solved["gaussian_filter"](N, N, nb.BLUR_SIGMA)
    fixed = np.dstack([solved["wiener"](lin[..., c], H, 0.01 ** 2) for c in range(3)])
    fixed = np.clip(solved["linear_to_srgb"](fixed), 0, 1).mean(axis=2)
    before, after = letter_edges(shipped.astype(np.float64).mean(axis=2) / 255), letter_edges(fixed)
    assert after > 4 * before, (before, after)


def test_wiener_sharpens_the_lesson_photo(photo, blurry, solved):
    """On the eight-bit photo dividing by H explodes, and the filter at the lesson's K gets closer to the sharp one."""
    lin = solved["srgb_to_linear"](blurry[..., :3].astype(np.float64))
    H = solved["gaussian_filter"](N, N, nb.BLUR_SIGMA)
    divided = np.fft.ifft2(np.fft.fft2(lin[..., 0]) / H).real
    assert np.abs(divided).max() > 100
    fixed = np.dstack([solved["wiener"](lin[..., c], H, 0.01 ** 2) for c in range(3)])
    before = np.abs(blurry[..., :3] - photo[..., :3]).mean()
    after = np.abs(np.clip(solved["linear_to_srgb"](fixed), 0, 1) - photo[..., :3]).mean()
    assert after < 0.8 * before, (before, after)


def test_the_blurred_photo_is_the_lessons_blur(photo):
    """astronaut_blur.png is what the diagram script makes of astronaut.png, to the last bit."""
    shipped = np.asarray(Image.open(ROOT / nb.IMG / "astronaut_blur.png").convert("RGB"))
    assert np.array_equal(diagrams.blurred_photo(photo), shipped)


def test_unfinished_cells_are_harmless(photo, defaults):
    space = namespace(nb.HELPERS_NP, nb.SPECTRUM_GIVEN, nb.GAUSSIAN_NP, nb.FILTER_GIVEN, nb.WIENER_GIVEN,
                      nb.MOTION_NP, nb.PARAMS_NP, nb.APPLY_NP)
    black = space["spectrum"](np.fft.fft2(photo[..., 0]))
    assert black.shape == (N, N, 4) and np.all(black[..., :3] == 0) and np.all(black[..., 3] == 1)
    channel = photo[..., 1]
    H = space["gaussian_filter"](N, N, 3.0)                  # given, not a task
    assert np.array_equal(space["filter_fft"](channel, H), channel)
    assert np.array_equal(space["wiener"](channel, H, 1e-4), channel)


def test_the_solution_runs(blurry, defaults, solved):
    out = {}
    for mode in MODES:
        out[mode] = solved["apply"](blurry, **{**defaults, "mode": mode})
        assert out[mode].shape == blurry.shape and out[mode].dtype == np.float32, mode
        assert np.isfinite(out[mode]).all() and np.array_equal(out[mode][..., 3], blurry[..., 3]), mode
    assert np.abs(out["High pass"][..., :3] - 0.5).mean() < 0.05            # detail around grey
    # Grain Merge, bottom + top - 0.5, of the two passes is the picture again
    merged = out["Low pass"][..., :3] + out["High pass"][..., :3] - 0.5
    assert np.abs(merged - blurry[..., :3]).max() < 1e-5


def test_the_goal_is_the_solution(blurry, solved):
    """The hidden Goal cell runs the same filter, PARAMS and source as section 5."""
    called = {}

    class Sara:
        @staticmethod
        def live(apply, params, source, target):
            called.update(apply=apply, params=params, source=source, target=target)

    namespace_ = {"np": np, "sara": Sara}
    exec(nb.GOAL, namespace_)
    assert called["source"] == "car_blur" and called["target"] == "Goal"
    assert called["params"] == {**solved["PARAMS"], "mode": nb.GOAL_EXTRA + MODES}
    for mode in MODES:
        values = {"mode": mode, "sigma": 2.5, "length": 15, "angle": -20, "noise": 0.02}
        assert np.array_equal(called["apply"](blurry, **values), solved["apply"](blurry, **values)), mode
    values = {"sigma": 2.5, "length": 15, "angle": -20, "noise": 0.02}
    assert np.array_equal(called["apply"](blurry.copy(), mode="Original", **values), blurry)
    shown = called["apply"](blurry.copy(), mode="Spectrum", **values)
    assert shown.shape == blurry.shape and shown.dtype == np.float32
    assert np.array_equal(shown[..., 0], shown[..., 2]) and np.array_equal(shown[..., 3], blurry[..., 3])
    h, w = blurry.shape[:2]
    assert shown[h // 2, w // 2, 0] == shown[..., 0].max() == 1          # zero frequency in the middle


def test_the_pictures_exist():
    """Every picture the notebook shows or opens is in imgs/4, and the copied photos are credited."""
    shown = set()
    for cell in nb.cells:
        text = "".join(cell["source"])
        shown |= set(re.findall(r'src="(imgs/4/[^"]+)"', text))
        shown |= set(re.findall(r'"(imgs/4/[^"]+\.png)"', text))
    assert len(shown) >= 10, shown
    for path in shown:
        assert (ROOT / path).is_file(), path
    sources = (ROOT / nb.IMG / "SOURCES.md").read_text()
    assert all(f"`{name}`" in sources for name in ("astronaut.png", "brick.png", "lenna.png"))


def test_sections_and_tasks_are_numbered_in_order():
    """The class sections come first, the Krita homework and the optional sections after, tasks 1 to 4 in order."""
    text = [("".join(c["source"])) for c in nb.cells if c["cell_type"] == "markdown"]
    headings = [line for t in text for line in t.splitlines() if re.match(r"##+ ", line)]
    sections = [h for h in headings if h.startswith("## ") and re.match(r"## \d", h)]
    assert [int(re.match(r"## (\d+)\.", h)[1]) for h in sections] == list(range(1, len(sections) + 1))
    assert "Doma: do Krity" in sections[4]
    assert all("(nepovinné)" in h for h in sections[5:]) and len(sections) == 7
    tasks = [h for h in headings if h.startswith("### 🎯 Úkol")]
    assert [int(re.search(r"Úkol (\d+)", h)[1]) for h in tasks] == [1, 2, 3, 4]
