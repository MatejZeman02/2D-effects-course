# Where the photos and textures come from

`chelsea.png` is the cat photo that [scikit-image](https://scikit-image.org)
ships as `skimage.data.chelsea`, taken by Stefan van der Walt and released
under CC0. `build/lesson_05_diagrams.py` enlarges it twice, from 451 × 300 to
902 × 600, with Lanczos resampling, and writes it again on every run.

| File | Picture | Licence |
|---|---|---|
| `chelsea.png` | Chelsea the cat, Stefan van der Walt (`skimage.data.chelsea`), enlarged twice | CC0 |
| `hatch_strokes.png`, `hatch_strokes.npz` | three hatch textures of Garrett Gunnell's AcerolaFX, made to repeat | MIT |

`hatch_strokes.png` packs three hatch textures from Garrett Gunnell's
[AcerolaFX](https://github.com/GarrettGunnell/AcerolaFX) (`Textures/`), one in
each channel: red is `hatch.png`, green `hatch 3.png` and blue `hatch 4.png`,
each turned grey. `build/lesson_05_strokes.py` made them repeat without a seam
by cutting each between itself and a copy rolled half a tile, through the gaps
between strokes, so every pixel is one of the original's. `hatch_strokes.npz`
holds the same bytes for NumPy. AcerolaFX's licence:

> MIT License
>
> Copyright (c) 2022 Garrett Gunnell
>
> Permission is hereby granted, free of charge, to any person obtaining a copy
> of this software and associated documentation files (the "Software"), to deal
> in the Software without restriction, including without limitation the rights
> to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
> copies of the Software, and to permit persons to whom the Software is
> furnished to do so, subject to the following conditions:
>
> The above copyright notice and this permission notice shall be included in all
> copies or substantial portions of the Software.
>
> THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
> IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
> FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
> AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
> LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
> OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
> SOFTWARE.

Every other picture here is drawn by the diagram script.
