# Where the photos come from

`coffee.png` is the coffee photo that [scikit-image](https://scikit-image.org)
ships as `skimage.data.coffee`, taken by Rachel Michetti and released under
CC0. `build/lesson_03_diagrams.py` enlarges it twice, from 600 × 400 to
1200 × 800, with Lanczos resampling, so that the timing cells of the lesson
have enough pixels to tell the kernels apart. It keeps the columns from 130 to
975, the whole saucer, and draws three objects on the right in place of the
wood: a yellow sun in a blue sky, a black line at 45 degrees on white and
small lights at night. The script writes it again on every run.

Five more photos come from Wikimedia Commons, for the bonus on what the
gradient is good for. The painting by Monet and the two exposures were taken
from the Commons thumbnail 1280 pixels wide and scaled to 960 pixels wide,
Whistlejacket from the same thumbnail to 760 pixels wide and the self-portrait
from the thumbnail 960 pixels wide to 600 pixels wide, all with Lanczos
resampling. `build/lesson_03_gradients.py` draws its pictures from them and
writes each author and licence under the picture. `gradient_hdr.jpg` is made
from the two exposures and shares their licence, CC BY-SA 3.0.

| File | Picture | Licence |
|---|---|---|
| `coffee.png` | a cup of coffee, Rachel Michetti (`skimage.data.coffee`), enlarged twice, cropped, with the drawn objects | CC0 |
| `monet_sunrise.jpg` | [Impression, soleil levant](https://commons.wikimedia.org/wiki/File:Monet_-_Impression,_Sunrise.jpg), Claude Monet, 1872 | public domain |
| `arch_under.jpg` | [St. Louis, the Old Courthouse and the Gateway Arch at night, EV -1.82](https://commons.wikimedia.org/wiki/File:StLouisArchMultExpEV-1.82.JPG), Kevin McCoy | [CC BY-SA 3.0](https://creativecommons.org/licenses/by-sa/3.0) |
| `arch_over.jpg` | [the same at EV +4.09](https://commons.wikimedia.org/wiki/File:StLouisArchMultExpEV%2B4.09.JPG), Kevin McCoy | [CC BY-SA 3.0](https://creativecommons.org/licenses/by-sa/3.0) |
| `whistlejacket.jpg` | [Whistlejacket](https://commons.wikimedia.org/wiki/File:Whistlejacket_by_George_Stubbs.jpg), George Stubbs, about 1762 | public domain |
| `stubbs_self_portrait.jpg` | [Self-portrait](https://commons.wikimedia.org/wiki/File:George_Stubbs_-_self_portrait.jpg), George Stubbs, 1781 | public domain |

Every other picture here is drawn by the diagram scripts.
