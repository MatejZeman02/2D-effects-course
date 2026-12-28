"""Builds the lesson 0 notebook in the lecture folder above this one.

The notebook is generated: edit this file and run it again, never the .ipynb
by hand, or the next build overwrites the edit. The pictures come from
lesson_00_diagrams.py.

Markdown cells are raw strings, so LaTeX keeps single backslashes and braces.
A picture from imgs/0 is written as @img(file, width, alt text).
"""
import re
from pathlib import Path

import lesson_writer

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "lesson_00_canvas_kernel_krita.ipynb"
IMG = "imgs/0"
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


# --- Title --------------------------------------------------------------------
md(r"""
# Lekce 0: Plátno, kernel a Krita

V této lekci si připravíte nástroje pro celý blok 2D grafiky a vyzkoušíte je na inverzi barev a převodu do šedi. Na konci budete mít:

- **Sáru**, malířský program počítající na grafické kartě, propojenou s tímto notebookem,
- první **kernel**, krátký program pro GPU, který přepočítá každý pixel obrázku,
- stejné efekty v **NumPy**,
- **plugin do Krity**, ve kterém poběží tatáž NumPy funkce.

Stejný postup má každá lekce:

@img(course_loop.png, 860, Kernel v gmacs, funkce v NumPy, plugin v Kritě)

Semestrální práce je plugin do Krity. Efekt se ladí v notebooku, kde se kernel po pohybu posuvníkem hned přepočítá. Hotový efekt se přepíše do NumPy a vloží do pluginu.
""")

md(r"""
### Jak číst tento notebook

- Buňky spouštějte popořadě (`Shift + Enter`). Většina je hotová, stačí ji spustit.
- **🎯 Úkol** je místo pro vaši práci. Pod ním je rozbalovací **💡 Nápověda** a zvlášť **🔑 Řešení**, které otevřete až po vlastním pokusu.
- **✅ Kontrola** porovná váš výsledek s očekávaným. Nic se nehodnotí.
- Rámečky **❓ Otázka**, **ℹ️ Poznámka**, **👉 Tip** a **⚠️ Pozor** doplňují výklad.

### Co budete potřebovat

| Co | Kde |
|---|---|
| Sára | ze stránky [Releases](https://github.com/MatejZeman02/sara/releases) jejího repozitáře soubor končící `-release.zip` pro Windows nebo `-release.tar.gz` pro Linux, rozbalený do složky `Sara` vedle notebooků |
| Python, JupyterLab, NumPy, Numba, ipywidgets, Matplotlib a zvýraznění syntaxe gmacs pro JupyterLab | `pip install -r requirements.txt` ve složce s notebookem, před spuštěním JupyterLab |
| zvýraznění syntaxe gmacs pro VS Code | `code --install-extension lib/gmacs-syntax-1.2.2.vsix` ve složce s notebookem, pak **Developer: Reload Window** |
| Krita 6 | [krita.org](https://krita.org/) |
| plugin `pga_filter` | `pga_filter-windows.zip` nebo `pga_filter-linux.zip` ze stránky [Releases](https://github.com/MatejZeman02/2D-effects-course/releases/latest) tohoto repozitáře |

Vedle notebooku nechte složku `lib` se soubory `sara*.py` (`sara.py` a jeho pomocné soubory), které notebook načítá, a s balíčky pro zvýraznění gmacs, a složku `imgs` s obrázky.
""")

# --- Functions -----------------------------------------------------------------
md(r"""
### Funkce v této lekci

Přehled toho, co lekce používá, s odkazem na sekci, kde se funkce objeví poprvé. Úplný přehled metod `doc` a `layer` je v příloze na konci.

**Sára v Pythonu**

| Volání | Co dělá | Sekce |
|---|---|---|
| `sara.init()` | připojí notebook k Sáře, otevře dokument v sRGB a vrátí `doc, layer, pixels` | 1 |
| `doc.import_image("cesta.png")` | otevře obrázek jako vrstvu pojmenovanou podle souboru | 1 |
| `layer.read()`, `layer.show()` | pixely vrstvy jako pole, zmenšený náhled vrstvy | 1 |
| `doc.new_layer("jméno", pole)` | nová vrstva z pole | 2 |
| `sara.bench("vrstva")` | změří čas kernelu, který vrstvu naposledy zapsal | 4 |
| `sara.live(apply, PARAMS, target="...")` | posuvníky pro NumPy funkci, výsledek zapisuje do vrstvy `target` | 7 |
| `sara.check("vrstva", pole)` | porovná vrstvu s polem a vypíše největší rozdíl | 7 |

**Kernel v buňce `%%gmacs`**

| Zápis | Co dělá | Sekce |
|---|---|---|
| `uniform float x: hint_range(0, 1) = 1.0` | parametr kernelu s posuvníkem | 4 |
| `src[at]` | barva zdrojové vrstvy v pixelu `at` | 4 |
| `vec3`, `vec4`, `c.rgb`, `c.a` | vektory a jejich složky, jako v GLSL | 4 |
| `mix(a, b, t)` | lineární přechod z `a` do `b` podle `t` od 0 do 1 | 4 |
| `srgb_to_linear_srgb`, `linear_srgb_to_srgb` | dekódování a kódování sRGB, knihovna `linear_srgb_color_space` | 5 |
| `linear_srgb_to_oklab`, `oklab_to_linear_srgb` | převody mezi lineárním RGB a OKLabem, knihovna `oklab_color_space` | 5 |
| `dot(a, b)` | skalární součin dvou vektorů | 6 |
| `image_size(sa_target)` | velikost výsledné vrstvy v pixelech | 9 |
| `uint`, `^`, `>>`, `&` | celé číslo bez znaménka a bitové operace, ze kterých je hash | 9 |
| `sin`, `cos`, `radians`, `exp2` | goniometrické funkce, stupně na radiány, $2^x$ | 9 |
| `length(v)`, `floor(x)` | délka vektoru, zaokrouhlení dolů | 9 |
| `for i in range(n):`, `break` | cyklus v kernelu, zápis jako v Pythonu | 9 |

**NumPy**

| Volání | Co dělá | Sekce |
|---|---|---|
| `pixels[y, x]`, `img[..., :3]` | jeden pixel, barevné kanály všech pixelů | 2 |
| `pixels.min()`, `pixels.max()` | nejmenší a největší hodnota v poli | 2 |
| `np.mgrid[0:h, 0:w]` | souřadnice y a x každého pixelu | 2 |
| `np.zeros((h, w, 4), dtype=np.float32)` | pole nul daného tvaru | 2 |
| `img.copy()` | kopie pole, původní obrázek zůstane beze změny | 3 |
| `rgb.mean(axis=-1)` | průměr přes poslední osu, tady přes kanály R, G a B | 7 |
| `np.stack([y, y, y], axis=-1)` | složí tři pole tvaru (výška, šířka) do jednoho tvaru (výška, šířka, 3) | 7 |
| `np.where(podmínka, a, b)` | po prvcích vybere `a`, kde podmínka platí, jinak `b` | 7 |
| `rgb @ M.T` | vynásobí maticí $M$ barvu každého pixelu | 7 |
| `np.cbrt(x)` | třetí odmocnina po prvcích, i ze záporných čísel | 7 |

**Numba**

| Volání | Co dělá | Sekce |
|---|---|---|
| `njit(funkce)` | přeloží funkci v Pythonu do strojového kódu, první volání ji teprve překládá | 3 |
""")

# --- 1. Sara ------------------------------------------------------------------
md(r"""
## 1. Spuštění Sáry a připojení

Notebook se Sárou komunikuje přes místní spojení (*agent door*). Ve výchozím stavu je vypnuté. Nejpohodlnější je nechat ji spustit notebook, návod je hned pod tabulkou. Jinak ji spusťte jedním z těchto způsobů:

| Systém | Spuštění |
|---|---|
| Windows | dvojklik na `sara-with-door.cmd` |
| Linux | v terminálu `./sara.x86_64 --display-driver wayland -- --agent-door` |
| Sára už běží | v menu **Modules › Local Server** zaškrtněte spojení |

Na Linuxu s X11 místo Waylandu vynechte `--display-driver wayland`. Bez něj Sára na Waylandu běží přes XWayland, nezjistí měřítko obrazovky a velikost rozhraní jen odhadne.

### Notebook spustí Sáru sám

Když `sara.init()` žádnou běžící Sáru nenajde, spustí ji sám se zapnutým spojením. Hledá ji na dvou místech:

1. **Program `sara` v systémové proměnné `PATH`**, návod je níže. Hodí se, když Sáru používáte i mimo kurz.
2. **Složka vedle notebooků, jejíž jméno začíná na `Sara`.** Rozbalte Sáru přímo do naklonovaného repozitáře, do složky `Sara`, nebo nechte složku, kterou vytvoří rozbalení. Sára tam může ležet přímo, nebo o jednu složku hlouběji. Git takovou složku ignoruje, do vašeho repozitáře se nedostane. Nic dalšího nastavovat nemusíte.

Když jich najde víc, spustí tu nejnovější. Na Linuxu musí mít `sara.x86_64` právo ke spuštění, které některé rozbalovací programy zahodí. Vrátí ho `chmod +x Sara/sara.x86_64`.

<details><summary>Sára v <code>PATH</code></summary>

**Windows.** Rozbalte zip Sáry do stálé složky, třeba `Sara` ve vaší domovské složce, ať v ní leží `sara.exe`. V PowerShellu pak tuto složku přidejte do `PATH` svého účtu:

```powershell
[Environment]::SetEnvironmentVariable("Path", [Environment]::GetEnvironmentVariable("Path", "User") + ";$HOME\Sara", "User")
```

Stejně to jde v okně **Proměnné prostředí** (najde ho hledání ve Start menu), řádek `Path` v horní části pro váš účet.

**Linux.** Rozbalte archiv `.tar.gz` do `~/sara`, ať v ní leží `sara.x86_64`, a ve složce `~/.local/bin` vytvořte krátký spouštěč `sara`:

```bash
mkdir -p ~/.local/bin
printf '#!/bin/sh\nexec "$HOME/sara/sara.x86_64" --display-driver wayland "$@"\n' > ~/.local/bin/sara
chmod +x ~/.local/bin/sara
```

Na X11 v něm vynechte `--display-driver wayland`. Ubuntu i Fedora mají `~/.local/bin` v `PATH` samy, Ubuntu po novém přihlášení, pokud složka předtím neexistovala.

Na obou systémech pak zavřete a znovu otevřete JupyterLab nebo VS Code, i terminál, ze kterého jste je spustili, ať novou `PATH` vidí. Ověříte to v novém terminálu příkazem `where.exe sara` na Windows nebo `which sara` na Linuxu, který vypíše cestu k Sáře.
</details>

Když Sára neběží, první buňka níže ji otevře a vypíše `Starting Sara with its door…`. Když už běží bez spojení, notebook druhou nespustí, spojení pak zapněte v menu **Modules › Local Server**.

Spusťte buňku níže. `sara.init()` se připojí k Sáře, otevře v ní nový dokument v sRGB ve výchozí velikosti (1920 × 1080), zaregistruje příkaz `%%gmacs` (sekce 4) a vrátí tři hodnoty: dokument `doc`, vrstvu vybranou v Sáře `layer` a její obsah jako pole čísel `pixels`.

> **⚠️ Pozor**
> Nový dokument nahradí ten, který máte v Sáře otevřený. Rozdělanou práci si nejdřív uložte.
""")

code("""
import sys
sys.path.insert(0, "lib")            # sara.py and its helpers live in lib/
import sara

doc, layer, pixels = sara.init()
""")

md(r"""
Buňka nic nevypíše, v Sáře se jen otevře nový prázdný dokument. Verzi Sáry a grafickou kartu ukáže v Sáře **Help › About Sara**, kartu v řádku `Device`. Co umí `doc` a `layer`, shrnuje příloha na konci notebooku. V JupyterLab ukáže `Tab` za `doc.` seznam metod a `Shift + Tab` na názvu funkce její popis.

> **ℹ️ Poznámka**
> Chyba `No module named 'sara'` znamená, že vedle notebooku chybí složka `lib`. Jiná chyba při připojení obvykle znamená, že Sára neběží se zapnutým spojením.

> **ℹ️ Poznámka**
> Sára mluví najednou jen s jedním kernelem notebooku, a otevřené notebooky se proto střídají: kernel, který dvě sekundy nic neposlal, Sáru pustí dalšímu. Chyba `Sara is busy with another client` znamená, že ji jiný notebook právě používá, třeba v něm běží buňka nebo táhnete jeho posuvník. Počkejte, až skončí, a buňku spusťte znovu.

> **❓ Otázka**
> Na jaké grafické kartě Sára počítá? Je to samostatná karta, nebo grafika v procesoru? Notebooky se dvěma kartami někdy použijí tu slabší.

### Testovací obrázek

Efekty budeme zkoušet na obrázku `imgs/0/color_chart.png`. `doc.import_image` ho otevře jako novou vrstvu pojmenovanou podle souboru, `color_chart`, a vybere ji:
""")

code("""
layer = doc.import_image("imgs/0/color_chart.png")   # a new layer called "color_chart"
pixels = layer.read()
layer.show()
""")

md(r"""
Nahoře je šest čistých barev (červená, zelená, modrá, žlutá, azurová a purpurová), uprostřed všechny odstíny s plnou sytostí a dole šedá od černé po bílou. Do vrstvy můžete v Sáře i malovat.

> **ℹ️ Poznámka**
> Opakované spuštění buňky načte obrázek do stávající vrstvy `color_chart`, druhou nepřidá. Stejně se chovají všechny vrstvy, které notebook pojmenuje.
""")

# --- 2. Arrays ----------------------------------------------------------------
md(r"""
## 2. Obrázek je pole čísel

Každý pixel jsou čtyři čísla: červená, zelená, modrá a průhlednost (alfa), zkráceně **RGBA**. Sára je ukládá jako desetinná čísla, 0 je nulová a 1 plná intenzita. V NumPy je obrázek pole tvaru **(výška, šířka, 4)**.

@img(image_as_array.png, 900, Mřížka pixelů a čtyři kanály jednoho pixelu)

> **⚠️ Pozor**
> NumPy indexuje **nejdřív řádkem `y`, pak sloupcem `x`**: `pixels[y, x]`. V kernelu je pořadí opačné, `(x, y)`, stejně jako v OpenGL.
""")

code("""
h, w = pixels.shape[:2]

print("shape:", pixels.shape)
print("dtype:", pixels.dtype)
print("min and max:", pixels.min(), pixels.max())
""")

code("""
y, x = 100, 200
print(f"pixel x = {x}, y = {y}:", pixels[y, x])
""")

md(r"""
Pixel leží v červeném poli, proto 1, 0, 0, 1: plná červená, žádná zelená ani modrá a plná alfa. Prázdný pixel by měl všechna čtyři čísla nulová, byl by černý a úplně průhledný.

### 🎯 Úkol 1

Kde na plátně je pixel `pixels[0, w - 1]`? A kde je `pixels[h - 1, 0]`? Odpovězte nejdřív sami, pak to ověřte výpisem. Barva pixelu prozradí, ve kterém poli leží.

<details><summary>💡 Nápověda</summary>

1. První index je řádek `y`, druhý sloupec `x`.
2. Řádek 0 je nahoře, sloupec 0 vlevo.
</details>

<details><summary>🔑 Řešení</summary>

`pixels[0, w - 1]` je pravý horní roh, purpurové pole s hodnotami 1, 0, 1, 1. `pixels[h - 1, 0]` je levý dolní roh, začátek šedé škály, černá s hodnotami 0, 0, 0, 1.

```python
print(pixels[0, w - 1], pixels[h - 1, 0])
```
</details>
""")

code("""
# Task 1: print both pixels

""", solve=[("print both pixels\n", "print both pixels\nprint(pixels[0, w - 1], pixels[h - 1, 0])\n")])

md(r"""
### Z NumPy do Sáry

Pole spočítané v NumPy jde poslat do Sáry jako novou vrstvu. Tento obrázek vzniká jen ze souřadnic, červená roste zleva doprava a zelená shora dolů:
""")

code("""
import numpy as np

yy, xx = np.mgrid[0:h, 0:w]          # y and x of every pixel

gradient = np.zeros((h, w, 4), dtype=np.float32)
gradient[..., 0] = xx / (w - 1)      # red follows x
gradient[..., 1] = yy / (h - 1)      # green follows y
gradient[..., 3] = 1.0               # alpha, fully opaque

doc.new_layer("From numbers", gradient)
doc.show()
""")

md(r"""
`gradient[..., 0]` je kanál 0 (červená) všech pixelů najednou, tři tečky zastupují všechny řádky i sloupce. Takto NumPy pracuje s celým obrázkem bez cyklu.

Vrstva „From numbers“ zakrývá testovací obrázek, proto ji smažeme. Smazání je krok historie, `Ctrl + Z` v Sáře ho vrátí:
""")

code("""
doc.layer("From numbers").delete()
""")

md(r"""
### Jak pixely putují mezi Sárou a NumPy

Pixely vrstvy leží v paměti grafické karty, pole NumPy v paměti Pythonu. Přenos má dvě cesty:

@img(transport.png, 900, Příkazy jdou přes místní spojení, pixely přes dočasný soubor .npy)

- **Příkazy** jsou krátké zprávy v JSON, například „přečti vrstvu color_chart“. Na Linuxu jdou přes Unix socket, na Windows přes místní TCP spojení chráněné tokenem.
- **Pixely** jdou přes dočasný soubor `.npy`, vlastní formát NumPy: krátká hlavička s tvarem a typem pole, za ní surová data.

Při `layer.read()` Sára zkopíruje vrstvu z GPU do RAM, uloží ji jako `.npy` a odpoví cestou k souboru, který Python načte funkcí `np.load`. Zápis (`layer.write()`, `doc.new_layer()`) jde opačně přes `np.save` a v Sáře je jedním krokem historie.

> **ℹ️ Poznámka**
> Pole obsahuje přesně ta čísla, která Sára ukládá. Nic se neořezává, hodnoty mohou být i větší než 1 nebo záporné. Barvy jsou v dokumentu od `sara.init()` kódované v **sRGB** jako v běžném obrázku, co to znamená, ukáže sekce 5.

Na plátně 1920 × 1080 je jeden přenos $1920 \cdot 1080 \cdot 4 \text{ kanály} \cdot 4 \text{ B} \approx 33 \text{ MB}$, náhledy pod buňkami jsou proto zmenšené. Kolik přenos trvá na vašem počítači, změří tato buňka. Pomocnou vrstvu „Transfer test“ na konci smaže.
""")

code("""
import time

start = time.perf_counter()
pixels = layer.read()                          # GPU to NumPy
t_read = (time.perf_counter() - start) * 1000

scratch = doc.new_layer("Transfer test")
start = time.perf_counter()
scratch.write(pixels)                          # NumPy to GPU
t_write = (time.perf_counter() - start) * 1000
scratch.delete()                               # only the timing was needed

print(f"{pixels.nbytes / 1e6:.0f} MB, read {t_read:.0f} ms, write {t_write:.0f} ms")
""")

# --- 3. Why GPU ---------------------------------------------------------------
md(r"""
## 3. Proč GPU: jeden pixel, jedno vlákno

Inverze barev nahradí každý kanál $c$ hodnotou $1 - c$, z bílé udělá černou a z červené azurovou. Nejpřímočařeji ji napíše cyklus přes pixely v Pythonu, kvůli času jen na výřezu 200 × 200 px:
""")

code("""
crop = pixels[:200, :200]

def invert_loop(img):
    out = img.copy()
    rows, cols, _ = img.shape
    for y in range(rows):
        for x in range(cols):
            for c in range(3):                  # R, G, B, alpha stays
                out[y, x, c] = 1.0 - img[y, x, c]
    return out

start = time.perf_counter()
invert_loop(crop)
t_loop = time.perf_counter() - start

whole = t_loop * (h * w) / (200 * 200)
print(f"Python loop, 200 x 200 crop: {t_loop * 1000:.0f} ms")
print(f"estimate for the whole {w} x {h} canvas: {whole:.1f} s")
""")

md(r"""
Plynulý posuvník potřebuje aspoň 30 snímků za sekundu, tedy nejvýš **33 ms** na celý obrázek. Stejná inverze v NumPy, na celém plátně:
""")

code("""
def invert_numpy(img):
    out = img.copy()
    out[..., :3] = 1.0 - img[..., :3]    # every pixel, channels R, G, B
    return out

times = []
for _ in range(5):                       # the first run is often slower, keep the best of five
    start = time.perf_counter()
    invert_numpy(pixels)
    times.append(time.perf_counter() - start)
t_numpy = min(times)

print(f"NumPy, whole canvas: {t_numpy * 1000:.1f} ms")
print(f"about {whole / t_numpy:.0f} times faster than the loop")
""")

md(r"""
### Numba: stejný cyklus, přeložený

Knihovna Numba přeloží funkci v Pythonu do strojového kódu. Stačí ji obalit funkcí `njit` a cyklus z `invert_loop` poběží bez přepisu do výrazů NumPy. Numba se instaluje s `requirements.txt`, Krita ji ale nemá, ve filtru pro Kritu ji proto nepoužijete. Prostředí vytvořené dřív ji doinstaluje příkazem `pip install -r requirements.txt`. Bez ní buňka čas jen odhadne podle měření na autorově počítači.
""")

code("""
try:
    from numba import njit
except ImportError:
    njit = None

if njit is not None:
    invert_numba = njit(invert_loop)     # the same loop, compiled to machine code

    start = time.perf_counter()
    invert_numba(pixels)                 # the first call compiles the function
    t_compile = time.perf_counter() - start

    times = []
    for _ in range(5):
        start = time.perf_counter()
        invert_numba(pixels)
        times.append(time.perf_counter() - start)
    t_numba = min(times)
    print(f"Numba, first call with compiling: {t_compile * 1000:.0f} ms")
    print(f"Numba, whole canvas: {t_numba * 1000:.1f} ms")
else:
    t_numba = t_numpy / 3.4              # Numba 0.68 was 3.4 times faster than NumPy on an i7-10700K
    print("Numba is not installed, so this is an estimate.")
    print(f"Numba, whole canvas: about {t_numba * 1000:.1f} ms")
print(f"NumPy, whole canvas: {t_numpy * 1000:.1f} ms")
""")

md(r"""
> **ℹ️ Poznámka**
> První volání trvá déle, Numba v něm funkci teprve překládá. Inverze skoro nic nepočítá, jen čte a zapisuje paměť. NumPy si navíc vytvoří dočasné pole `1.0 - img[..., :3]` velikosti celého obrázku, a proto je přeložený cyklus rychlejší. Víc jader (`njit(parallel=True)`) tu skoro nepomůže, procesor čeká na paměť.

NumPy i Numba jsou rychlejší než cyklus v Pythonu, protože pixely prochází předkompilovaný strojový kód. Inverze se do 33 ms nejspíš vejde. Efekt, který pro každý pixel čte desítky sousedů, bude ale úměrně pomalejší.

Grafická karta dá každému pixelu vlastní vlákno (*thread*) a tisíce vláken běží současně. Spouštějí se po skupinách (*workgroups*), v Sáře po 8 × 8 = 64 vláknech, takže se plátno rozdělí na dlaždice 8 × 8:

@img(thread_grid.png, 900, Plátno rozdělené na skupiny 8 × 8, každá má 64 vláken)

Pro plátno 1920 × 1080 px to je

$$\left\lceil \tfrac{1920}{8} \right\rceil \cdot \left\lceil \tfrac{1080}{8} \right\rceil = 240 \cdot 135 = 32\,400 \text{ skupin}, \qquad 32\,400 \cdot 64 = 2\,073\,600 \text{ vláken},$$

jedno vlákno na pixel. Kernel proto popisuje výpočet jednoho pixelu a GPU ho spustí pro všechny.
""")

# --- 4. First kernel ----------------------------------------------------------
md(r"""
## 4. První kernel

Kernel se píše do buňky, která začíná `%%gmacs`. Za ním je jméno vrstvy, ze které kernel čte, šipka a jméno vrstvy pro výsledek. Pokud výsledná vrstva neexistuje, Sára ji vytvoří.

> **⚠️ Pozor**
> Kernel, který běží příliš dlouho, třeba kvůli nekonečnému cyklu, grafická karta přeruší a Sára spadne. Neuložená práce se ztratí. Malbu, o kterou nechcete přijít, si proto uložte dřív, než začnete kernely psát.
""")

code("""
%%gmacs "color_chart" -> "Invert"
uniform float amount: hint_range(0, 1) = 1.0

def pixel(ivec2 at) -> vec4:
    vec4 c = src[at]
    return vec4(mix(c.rgb, 1.0 - c.rgb, amount), c.a)
""")

md(r"""
Pod buňkou se objeví posuvník `amount` a náhled nové vrstvy. Posuvník mění obrázek v notebooku i v Sáře.

| Řádek | Význam |
|---|---|
| `uniform float amount: hint_range(0, 1) = 1.0` | parametr kernelu s výchozí hodnotou 1.0. `hint_range(0, 1)` z něj udělá posuvník od 0 do 1, stejně jako v shaderech Godotu |
| `def pixel(ivec2 at) -> vec4:` | funkce, kterou GPU zavolá **pro každý pixel zvlášť**. `at` je pozice pixelu `(x, y)`, výsledek je jeho nová barva RGBA |
| `vec4 c = src[at]` | přečte pixel na pozici `at` ze zdrojové vrstvy (`color_chart`) |
| `c.rgb`, `c.a` | barevné kanály a alfa, stejný swizzle jako v GLSL |
| `mix(c.rgb, 1.0 - c.rgb, amount)` | přechod mezi původní a invertovanou barvou |

`mix` je lineární interpolace z GLSL. Pro `amount = 0` vrací původní obrázek, pro `amount = 1` inverzi:

$$\operatorname{mix}(a, b, t) = (1 - t)\,a + t\,b$$

@img(mix_graph.png, 480, Nová hodnota kanálu podle původní pro tři hodnoty amount)

> **❓ Otázka**
> Nastavte posuvník přesně na 0.5. Co se stane s obrázkem a proč?

<details><summary>🔑 Odpověď</summary>

$\operatorname{mix}(c, 1 - c, 0.5) = 0.5\,c + 0.5\,(1 - c) = 0.5$. Výsledek na `c` nezávisí, celý obrázek je stejně šedý.
</details>

### Jak dlouho kernel běží

Pod posuvníkem buňka ukazuje dva časy, například `GPU 0.21 ms, round trip 38 ms`:

| Čas | Co zahrnuje |
|---|---|
| GPU | jen běh kernelu na grafické kartě, změřený časovými značkami (*timestamps*) přímo na GPU |
| round trip | celou cestu z notebooku a zpět: příkaz přes spojení, běh kernelu a odpověď |

Výkon metody popisuje čas GPU. Round trip bývá o řád i víc delší, je to režie spojení a Pythonu a v hotovém filtru odpadne. Jedno měření kolísá, proto `sara.bench` spustí kernel, který naposledy zapsal danou vrstvu, víckrát po sobě a vrátí medián obou časů v milisekundách:
""")

code("""
t = sara.bench("Invert", runs=20)     # medians in ms: t.gpu_ms and t.round_trip_ms

print(f"Python loop (estimate): {whole * 1000:8.1f} ms")
print(f"NumPy:                  {t_numpy * 1000:8.1f} ms")
print(f"GPU kernel:             {t.gpu_ms:8.2f} ms")
print(f"round trip:             {t.round_trip_ms:8.1f} ms")
""")

# --- 5. Grey ------------------------------------------------------------------
md(r"""
## 5. Převod do šedi

Šedá barva má ve všech třech kanálech stejnou hodnotu. Jakou hodnotu z barvy spočítat, ukážeme dvěma způsoby.

### 🎯 Úkol 2: průměr kanálů

Nejjednodušší je průměr kanálů:

$$y = \frac{R + G + B}{3}$$

Buňka funguje, jen zatím vrací černou. Doplňte řádek s `TODO`. Posuvník `amount` přechází od barevného obrázku (0) k šedému (1).

<details><summary>💡 Nápověda</summary>

1. Jednotlivé kanály jsou `c.r`, `c.g` a `c.b`.
2. Nahraďte `0.0` na řádku `float y = 0.0` jejich průměrem.
</details>

<details><summary>🔑 Řešení</summary>

```python
float y = (c.r + c.g + c.b) / 3.0
```
</details>
""")

code("""
%%gmacs "color_chart" -> "Grey mean"
uniform float amount: hint_range(0, 1) = 1.0

def pixel(ivec2 at) -> vec4:
    vec4 c = src[at]
    float y = 0.0                 # TODO: mean of the three channels
    vec3 grey = vec3(y)
    return vec4(mix(c.rgb, grey, amount), c.a)
""", solve=[("float y = 0.0                 # TODO: mean of the three channels", "float y = (c.r + c.g + c.b) / 3.0")])

md(r"""
### Proč průměr nestačí

Ve vrstvě „Grey mean“ dostane zelené i modré pole v horním pásu stejnou šedou, přestože zelená působí mnohem světleji. Průměr čisté červené, zelené i modré je vždy 1/3:

@img(grey_comparison.png, 900, Průměr dává stejnou šedou červené, zelené i modré, OKLab je rozliší)

Průměr dělá dvě chyby:

1. **Oko není stejně citlivé na všechny barvy.** Na zelenou je nejcitlivější, na modrou nejméně.
2. **Hodnoty nejsou úměrné množství světla.** Jsou kódované v sRGB, které dává víc přesnosti tmavým odstínům, kde oko rozliší nejvíc rozdílů. Hodnota 0.5 odpovídá zhruba 21 % světla (dekódováním vyjde 0.214).

Obojí řeší barevný prostor **OKLab**:

| Složka | Význam |
|---|---|
| $L$ | vnímaná světlost (*lightness*), 0 je černá, 1 bílá |
| $a$ | osa zelená ↔ červená |
| $b$ | osa modrá ↔ žlutá |

Šedá má $a = b = 0$. Převod do šedi tedy převede barvu do OKLabu, vynuluje $a$ a $b$, ponechá $L$ a převede barvu zpět. Pro `amount` mezi 0 a 1 se $a$ a $b$ jen zmenší.

Převod do OKLabu má čtyři kroky:

$$\text{sRGB} \xrightarrow{\text{dekódování}} \text{lineární RGB} \xrightarrow{M_1} \text{LMS} \xrightarrow{\sqrt[3]{\cdot}} \text{L'M'S'} \xrightarrow{M_2} \text{OKLab}$$

1. **Dekódování sRGB** převede každý kanál na množství světla:
$$c_\text{lin} = \begin{cases} \dfrac{c}{12.92} & c \le 0.04045 \\[6pt] \left(\dfrac{c + 0.055}{1.055}\right)^{2.4} & \text{jinak} \end{cases}$$
2. **Matice $M_1$** přepočítá lineární RGB na odezvu tří typů čípků v oku, LMS (*long, medium, short* podle vlnové délky). Toto L se světlostí nesouvisí.
3. **Třetí odmocnina** odpovídá tomu, že vnímaná světlost roste pomaleji než množství světla.
4. **Matice $M_2$** z odezvy čípků poskládá světlost $L$ a barevné osy $a$, $b$.

Zpět se jde stejnými kroky pozpátku. Odkud se vzaly matice a jak OKLab navazuje na CIE L\*a\*b\* z roku 1976, probere lekce o barevných prostorech. V kernelu jsou převody hotové v knihovnách Sáry.

### 🎯 Úkol 3: šedá podle OKLab

Buňka převede barvu do OKLabu a hned zpět, takže zatím vrací původní obrázek. Doplňte řádek s `TODO`, aby se $a$ a $b$ zmenšily podle `amount` a $L$ zůstalo.

<details><summary>💡 Nápověda</summary>

1. Řádky s `import` načtou knihovny Sáry: `linear_srgb_color_space` (dekódování a kódování sRGB) a `oklab_color_space` (převody mezi lineárním RGB a OKLabem).
2. Ve vektoru `lab` je $L$ složka `lab.x`, $a$ a $b$ jsou `lab.yz`. Swizzle funguje i pro zápis.
</details>

<details><summary>🔑 Řešení</summary>

```python
lab.yz = lab.yz * (1.0 - amount)
```
</details>
""")

code("""
%%gmacs "color_chart" -> "Grey OKLab"
import linear_srgb_color_space
import oklab_color_space

uniform float amount: hint_range(0, 1) = 1.0

def pixel(ivec2 at) -> vec4:
    vec4 c = src[at]
    vec3 lab = linear_srgb_to_oklab(srgb_to_linear_srgb(c.rgb))   # lab.x is L, lab.yz are a and b
    # TODO: scale a and b by (1 - amount), keep L
    vec3 rgb = linear_srgb_to_srgb(oklab_to_linear_srgb(lab))
    return vec4(rgb, c.a)
""", solve=[("# TODO: scale a and b by (1 - amount), keep L", "lab.yz = lab.yz * (1.0 - amount)")])

md(r"""
Porovnejte „Grey mean“ a „Grey OKLab“ přepínáním viditelnosti, v Sáře ikonou oka v panelu vrstev, nebo z notebooku:
""")

code("""
grey_oklab = doc.layer("Grey OKLab")
grey_oklab.visible = False    # the layer below shows through
""")

md(r"""
Zpátky ji zapne `grey_oklab.visible = True`. V horním pásu se vrstvy nejvíc liší u žluté, zelené a modré. V prostředním pásu průměr střídá stejně tmavé a stejně světlé pruhy, kdežto OKLab ukáže žlutou jako nejsvětlejší a modrou jako nejtmavší.
""")

# --- 6. gmacs is GLSL ---------------------------------------------------------
md(r"""
## 6. gmacs: dialekt GLSL

Jazyk kernelů se jmenuje **gmacs**. Je to dialekt GLSL: výrazy, typy (`vec4`, `ivec2`), swizzle (`c.rgb`) i vestavěné funkce (`mix`, `step`, `dot`, …) má stejné jako GLSL z OpenGL. Bloky ale zapisuje jako Python a několik jmen má jinak.

### Fragment shader a compute kernel

Fragment shader z OpenGL dostane jeden fragment vzniklý rasterizací trojúhelníku a vrátí jeho barvu. Compute kernel trojúhelníky nemá. Spustí se mřížka vláken, každé vlákno zná svou pozici a samo čte a zapisuje obrázky.

@img(fragment_vs_compute.png, 900, OpenGL pipeline a compute kernel)

Funkce `pixel(ivec2 at) -> vec4` se fragment shaderu podobá, dostane pozici a vrátí barvu. Hranatá závorka `src[p]` ale přečte **libovolný** pixel vrstvy, nejen ten na pozici `at`. To později využije rozostření i detekce hran.

### Rozdíly proti GLSL

| GLSL | gmacs |
|---|---|
| `{ … }` a středníky | odsazení o 4 mezery, dvojtečka na konci řádku |
| `float f(vec3 c) { … }` | `def f(vec3 c) -> float:` |
| `&&`, `\|\|`, `!` | `and`, `or`, `not` |
| `for (int i = 0; i < n; i++)` | `for i in range(n):` |
| `for (int i = 1; i <= n; i++)` | `for i in range_inclusive(1, n):` |
| `switch` / `case` / `default` | `match` / `case` / `case _` |
| `imageLoad(img, p)`, `imageStore(img, p, v)` | `img[p]`, `img[p] = v` |
| `imageSize` | `image_size` |
| `ivec2(gl_GlobalInvocationID.xy)` | `pixel` |
| `#include` | `import` |
| `// komentář` | `# komentář` |

Následuje inverze ze sekce 4 a pod ní zhruba GLSL 450, které z ní vznikne, přeložené ručně a zjednodušené.
""")

md(r"""
**gmacs, jak jste ho napsali:**

```python
uniform float amount: hint_range(0, 1) = 1.0

def pixel(ivec2 at) -> vec4:
    vec4 c = src[at]
    return vec4(mix(c.rgb, 1.0 - c.rgb, amount), c.a)
```
""")

md(r"""
**GLSL 450 po překladu (zjednodušeno):**

```glsl
#version 450
layout(local_size_x = 8, local_size_y = 8, local_size_z = 1) in;   // 8 x 8 workgroup

layout(rgba32f, binding = 0) uniform readonly image2D sa_source;     // color_chart
layout(rgba32f, binding = 1) uniform image2D sa_target;              // Invert

layout(push_constant, std430) uniform Params {   // slider values
    vec2 origin;      // top left corner of the processed area
    float amount;     // your uniform
    float _pad_0;     // padding to 16 bytes, added by the compiler
};

vec4 src(ivec2 at) {                             // reads the source layer
    ivec2 p = at - ivec2(origin);
    ivec2 size = imageSize(sa_source);
    if (p.x < 0 || p.y < 0 || p.x >= size.x || p.y >= size.y)
        return vec4(0.0);                        // outside the layer, transparent black
    return imageLoad(sa_source, p);
}

vec4 pixel_function(ivec2 at) {                  // your pixel function
    vec4 c = src(at);
    return vec4(mix(c.rgb, 1.0 - c.rgb, amount), c.a);
}

void main() {                                    // runs once per thread
    ivec2 pixel = ivec2(gl_GlobalInvocationID.xy);
    if (pixel.x >= imageSize(sa_target).x || pixel.y >= imageSize(sa_target).y)
        return;                                  // threads outside the image do nothing
    imageStore(sa_target, pixel, pixel_function(pixel + ivec2(origin)));
}
```

Deklarace obrázků, blok parametrů (*push constants*), `src` a `main` doplní Sára, v buňce zůstává jen výpočet jednoho pixelu. Formát `rgba32f` odpovídá 32bitovému dokumentu, u 16bitového je to `rgba16f`.

<details><summary>Celý kernel v gmacs, který Sára kolem vaší funkce vygeneruje</summary>

```python
kernel invert

image sa_source: readonly
image sa_target

params:
    vec2 origin
    float amount


def src(ivec2 at) -> vec4:
    ivec2 at_source = at - ivec2(origin)
    ivec2 source_size = image_size(sa_source)
    if at_source.x < 0 or at_source.y < 0 or at_source.x >= source_size.x or at_source.y >= source_size.y:
        return vec4(0.0)
    return image_load(sa_source, at_source)


def luminance(vec3 rgb) -> float:
    return dot(rgb, vec3(0.2126, 0.7152, 0.0722))


import sara_pixels/invert    # your cell, with pixel renamed to pixel_function


def invert():
    ivec2 target_size = image_size(sa_target)
    if pixel.x >= target_size.x or pixel.y >= target_size.y:
        return
    image_store(sa_target, pixel, pixel_function(pixel + ivec2(origin)))
```

Funkce `luminance` je vážený součet kanálů podle normy Rec. 709. Váhy odpovídají citlivosti oka, ale počítá s hodnotami kódovanými v sRGB, takže světlost vychází jen přibližně. Proto jsme v úkolu 3 použili OKLab.
</details>
""")

md(r"""
### Cesta jedné buňky

@img(cell_journey.png, 900, Buňka, obalení, gmacs na GLSL, SPIR-V, GPU, nová vrstva, náhled)

Překlad proběhne jen při spuštění buňky. Pohyb posuvníkem pošle Sáře jen nové hodnoty parametrů a kernel se spustí znovu bez překladu.

### Krátký tvar a celý kernel

Krátký tvar s funkcí `pixel` stačí, když jedna vrstva vstupuje, jedna vystupuje a barva pixelu závisí na něm a na jeho sousedech. `src[p]` mimo vrstvu vrací průhlednou černou, okraje proto hlídat nemusíte. V buňce můžete psát pomocné funkce, cykly, podmínky a struktury a načítat knihovny přes `import`.

Do buňky jde napsat i celý kernel, jako ten v rozbalovacím bloku výše. Umí vše, co compute shader v GLSL 450, třeba sdílenou paměť skupiny (*shared memory*), `barrier()` a atomické operace. Parametry (`uniform`) se předávají jako push constants, dohromady nejvýš 128 bajtů, což stačí na desítky posuvníků.

V celém kernelu se obrázek čte i zapisuje hranatými závorkami: `src[p]` čte pixel `p`, `dst[p] = v` do něj zapíše. Vygenerovaný kernel výše je napsaný ještě s `image_load(img, p)` a `image_store(img, p, v)`, ty fungují dál a znamenají totéž.
""")

# --- 7. NumPy -----------------------------------------------------------------
md(r"""
## 7. Stejná matematika v NumPy

Krita kernely spouštět neumí, její pluginy běží v Pythonu na procesoru. Proto každý efekt přepíšeme do NumPy:

| Kernel na GPU | NumPy na CPU |
|---|---|
| popisuje, co se stane s **jedním** pixelem | popisuje, co se stane s **celým polem** najednou |
| `c.rgb` je barva jednoho pixelu | `img[..., :3]` jsou barvy všech pixelů, tvar (výška, šířka, 3) |
| `mix(a, b, t)` je vestavěná funkce | `mix` si napíšeme sami, je to jeden řádek |

Efekt pro Kritu má dvě části s pevnými jmény:

- **`PARAMS`**: ke jménu každého parametru trojice (výchozí hodnota, minimum, maximum),
- **`apply(img, ...)`**: dostane pole tvaru (výška, šířka, 4) a parametry pojmenované podle `PARAMS` a vrátí pole stejného tvaru.
""")

code("""
def mix(a, b, t):
    \"\"\"Same as mix in GLSL: (1 - t) * a + t * b.\"\"\"
    return (1.0 - t) * a + t * b


PARAMS = {
    "amount": (1.0, 0.0, 1.0),   # (default, minimum, maximum)
}


def apply(img, amount):
    out = img.copy()
    rgb = img[..., :3]
    out[..., :3] = mix(rgb, 1.0 - rgb, amount)
    return out
""")

md(r"""
Místo barvy jednoho pixelu `c.rgb` je tu pole barev všech pixelů `rgb`, zbytek je stejný. `sara.live` vytvoří z `PARAMS` posuvníky, při každém pohybu zavolá `apply` na vrstvu přečtenou na začátku a výsledek zapíše do vrstvy `target`:
""")

code("""
sara.live(apply, PARAMS, target="Invert NumPy")
""")

md(r"""
Posuvník reaguje pomaleji než u kernelu, protože se celý obrázek pokaždé spočítá na procesoru a přenese do Sáry.

### ✅ Kontrola

`sara.check` porovná vrstvu spočítanou na GPU s polem z NumPy a vypíše největší rozdíl.

> **⚠️ Pozor**
> Posuvník kernelu „Invert“ v sekci 4 nejdřív vraťte na 1. `sara.check` porovnává s tím, co je ve vrstvě právě teď.
""")

code("""
sara.check("Invert", apply(pixels, amount=1.0))
""")

md(r"""
Rozdíl v řádu tisícin je v pořádku, GPU a CPU zaokrouhlují trochu jinak a dokument může mít menší bitovou hloubku. Rozdíl v desetinách znamená, že obě verze počítají něco jiného.

### 🎯 Úkol 4: průměr v NumPy

Přepište průměr z úkolu 2 do NumPy. Buňka funguje, jen zatím vrací černou.

<details><summary>💡 Nápověda</summary>

1. `rgb` má tvar (výška, šířka, 3), průměr potřebujete přes poslední osu, tedy přes kanály.
2. Metoda `mean` bere parametr `axis`, osu, přes kterou se průměruje. Poslední osa je `-1`.
</details>

<details><summary>🔑 Řešení</summary>

```python
y = rgb.mean(axis=-1)
```
</details>
""")

code("""
PARAMS_GREY = {
    "amount": (1.0, 0.0, 1.0),
}


def apply_grey_mean(img, amount):
    out = img.copy()
    rgb = img[..., :3]
    y = np.zeros(img.shape[:2], dtype=np.float32)    # TODO: mean of R, G, B for every pixel
    grey = np.stack([y, y, y], axis=-1)              # (h, w) to (h, w, 3)
    out[..., :3] = mix(rgb, grey, amount)
    return out


sara.live(apply_grey_mean, PARAMS_GREY, target="Grey mean NumPy")
""", solve=[("y = np.zeros(img.shape[:2], dtype=np.float32)    # TODO: mean of R, G, B for every pixel", "y = rgb.mean(axis=-1)")])

md(r"""
### ✅ Kontrola

Kontrola porovná se správným výsledkem obě vaše verze, kernel „Grey mean“ z úkolu 2 i NumPy z úkolu 4. Posuvníky obou nastavte na 1. Správný výsledek spočítá skrytá buňka, aby neprozradila řešení:
""")

code("""
# The answer of tasks 2 and 4, hidden so that it does not give them away.
def grey_mean_goal(img):
    out = img.copy()
    out[..., :3] = img[..., :3].mean(axis=-1, keepdims=True)
    return out
""", hidden=True)

code("""
goal = grey_mean_goal(pixels)          # the right answer, from the hidden cell above
sara.check("Grey mean", goal)          # your kernel from task 2
sara.check("Grey mean NumPy", goal)    # your NumPy from task 4
""")

md(r"""
### OKLab v NumPy

V NumPy převody napíšeme sami, jsou to čtyři kroky ze sekce 5. Buňku stačí spustit.

`rgb @ M1.T` vynásobí maticí $M_1$ barvu každého pixelu najednou. Transpozice je tu proto, že barva pixelu je v NumPy řádkový vektor. Inverzní matice spočítá `np.linalg.inv`.
""")

code("""
def srgb_to_linear(c):
    \"\"\"sRGB decoding, mirrored through zero so that negative values survive.\"\"\"
    a = np.abs(c)
    linear = np.where(a <= 0.04045, a / 12.92, ((a + 0.055) / 1.055) ** 2.4)
    return np.sign(c) * linear


def linear_to_srgb(c):
    \"\"\"sRGB encoding, the inverse of srgb_to_linear.\"\"\"
    a = np.abs(c)
    encoded = np.where(a <= 0.0031308, a * 12.92, 1.055 * a ** (1 / 2.4) - 0.055)
    return np.sign(c) * encoded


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
M1_INV = np.linalg.inv(M1)
M2_INV = np.linalg.inv(M2)


def linear_to_oklab(rgb):
    lms = rgb @ M1.T                 # M1 times the colour of every pixel
    return np.cbrt(lms) @ M2.T


def oklab_to_linear(lab):
    lms = (lab @ M2_INV.T) ** 3
    return lms @ M1_INV.T
""")

md(r"""
### 🎯 Úkol 5: šedá podle OKLab v NumPy

Jako v úkolu 3 buňka převede barvy do OKLabu a zpět a zatím vrací původní obrázek. Doplňte řádek s `TODO`.

<details><summary>💡 Nápověda</summary>

1. `lab` má tvar (výška, šířka, 3). $L$ je `lab[..., 0]`, $a$ a $b$ jsou `lab[..., 1:]`.
2. Výřez pole jde násobit na místě, operátorem `*=`.
</details>

<details><summary>🔑 Řešení</summary>

```python
lab[..., 1:] *= 1.0 - amount
```
</details>
""")

code("""
def apply_grey_oklab(img, amount):
    out = img.copy()
    lab = linear_to_oklab(srgb_to_linear(img[..., :3]))    # lab[..., 0] is L, lab[..., 1:] are a and b
    # TODO: scale a and b by (1 - amount), keep L
    out[..., :3] = linear_to_srgb(oklab_to_linear(lab))
    return out


sara.live(apply_grey_oklab, PARAMS_GREY, target="Grey OKLab NumPy")
""", solve=[("# TODO: scale a and b by (1 - amount), keep L", "lab[..., 1:] *= 1.0 - amount")])

md(r"""
### ✅ Kontrola

Stejná kontrola pro OKLab, kernel z úkolu 3 i NumPy z úkolu 5, posuvníky obou na 1:
""")

code("""
# The answer of tasks 3 and 5, hidden so that it does not give them away.
def grey_oklab_goal(img):
    out = img.copy()
    lab = linear_to_oklab(srgb_to_linear(img[..., :3]))
    lab[..., 1:] = 0.0
    out[..., :3] = linear_to_srgb(oklab_to_linear(lab))
    return out
""", hidden=True)

code("""
goal = grey_oklab_goal(pixels)          # the right answer, from the hidden cell above
sara.check("Grey OKLab", goal)          # your kernel from task 3
sara.check("Grey OKLab NumPy", goal)    # your NumPy from task 5
""")

md(r"""
### Rychlost: NumPy a GPU

Převod do OKLabu dá procesoru víc práce než inverze:
""")

code("""
times = []
for _ in range(3):
    start = time.perf_counter()
    apply_grey_oklab(pixels, amount=1.0)
    times.append(time.perf_counter() - start)

t = sara.bench("Grey OKLab", runs=20)
print(f"NumPy:      {min(times) * 1000:8.1f} ms")
print(f"GPU kernel: {t.gpu_ms:8.2f} ms")
""")

md(r"""
> **❓ Otázka**
> Porovnejte oba časy s inverzí ze sekcí 3 a 4. Kolikrát se zpomalilo NumPy a kolikrát kernel?

<details><summary>🔑 Odpověď</summary>

NumPy se zpomalí výrazně. Každý pixel prochází dekódováním, dvěma maticemi, třetí odmocninou a zpět, a každý krok vytvoří v paměti nové pole velikosti celého obrázku. Kernel se zpomalí mnohem méně. Výpočtů na pixel je pořád málo a většinu času zabere čtení a zápis vrstvy v paměti grafické karty.
</details>
""")

# --- 8. Krita -----------------------------------------------------------------
md(r"""
## 8. Do Krity: šablona pluginu

Šablona `pga_filter` obstará okno, čtení vrstvy i zápis výsledku. Vy do ní vložíte jen `PARAMS` a `apply`.

### Instalace (jednou)

1. V Kritě zvolte **Tools → Scripts → Import Python Plugin from File…** a vyberte zip pro svůj systém.
2. Restartujte Kritu.
3. V **Settings → Configure Krita… → Python Plugin Manager** zaškrtněte **PGA filter** a Kritu restartujte ještě jednou.

### Co je ve složce

Plugin leží ve složce s daty Krity, kterou otevře **Settings → Manage Resources… → Open Resource Folder** (na Windows obvykle `%APPDATA%\krita`, na Linuxu `~/.local/share/krita`):

```
pykrita/
├── pga_filter.desktop
└── pga_filter/
    ├── effect.py
    ├── Manual.html
    ├── dialog.py, engine.py, pixels.py, ...
    └── vendor/
```

| Soubor | K čemu je |
|---|---|
| `pga_filter.desktop` | popis pluginu, podle kterého ho Krita najde |
| `effect.py` | **váš kód**: `TITLE`, `PARAMS` a `apply` |
| `Manual.html` | návod, Krita ho ukáže v Python Plugin Manageru |
| ostatní `.py` | okno s ovládacími prvky, náhled, čtení a zápis vrstvy. Upravovat je nemusíte |
| `vendor/` | přibalený NumPy, Krita vlastní nemá |

Po instalaci obsahuje `effect.py` inverzi ze sekce 7:

```python
import numpy as np

TITLE = "Invert"


def mix(a, b, t):
    return (1.0 - t) * a + t * b


PARAMS = {
    "amount": (1.0, 0.0, 1.0),
}


def apply(img, amount):
    out = img.copy()
    rgb = img[..., :3]
    out[..., :3] = mix(rgb, 1.0 - rgb, amount)
    return out
```

### Spuštění

1. Otevřete v Kritě obrázek, třeba fotku, a vyberte vrstvu.
2. **Tools → Scripts → Invert…** (podle `TITLE`) otevře okno s posuvníky z `PARAMS` a s náhledem.
3. Klikněte na **Apply**. Je-li v obrázku výběr, filtr se použije jen na něj. Výsledek nahradí vrstvu její kopií, původní vrstvu vrátí dvakrát `Ctrl + Z`.

Šablona za vás řeší, v čem se Krita od notebooku liší: vrstvy v 8, 16 i 32 bitech a jiné pořadí kanálů (8bitové barvy Krita ukládá jako BGRA). `apply` proto vždy dostane pole RGBA s hodnotami 0 až 1 jako v notebooku, u běžného obrázku kódované v sRGB.

> **👉 Tip**
> Po uložení `effect.py` stačí okno filtru zavřít a znovu otevřít, Kritu restartovat nemusíte.

<details><summary>📖 Parametry v pixelech a dlouhý výpočet</summary>

Náhled počítá zmenšenou kopii obrázku. Poloměr 10 pixelů v ní zabere větší část obrázku než na vrstvě, a efekt proto vypadá silnější. Řekněte šabloně, které parametry jsou v pixelech, a náhled je zmenší s obrázkem. `"px"` je délka, `"px2"` plocha:

```python
UNITS = {"radius": "px", "min_area": "px2"}
```

Když výpočet trvá dlouho, okno ukazuje, jak dlouho už běží, a tlačítko **Stop** ho ukončí. Pokud `apply` ví, kolik má hotovo, může volat funkci `progress` s číslem od 0 do 1 a okno ukáže procenta. V notebooku nedělá nic, v Kritě ji šablona nahradí svou:

```python
def progress(done):
    pass
```
</details>

### 🎯 Úkol 6: šedá podle OKLab v Kritě

Vložte do `effect.py` verzi s OKLabem z úkolu 5 a vyzkoušejte ji na fotce.

<details><summary>💡 Nápověda</summary>

1. Z notebooku zkopírujte buňku s převody (`srgb_to_linear` až `oklab_to_linear`, včetně matic) a vložte ji pod `mix`.
2. Místo stávajících `PARAMS` a `apply` vložte `PARAMS_GREY` a `apply_grey_oklab` a přejmenujte je na `PARAMS` a `apply`. Jiná jména šablona nenajde. `TITLE` přepište na "Grey OKLab".
</details>

<details><summary>🔑 Řešení</summary>

Pod `mix` a převody z notebooku stojí:

```python
TITLE = "Grey OKLab"

PARAMS = {
    "amount": (1.0, 0.0, 1.0),
}


def apply(img, amount):
    out = img.copy()
    lab = linear_to_oklab(srgb_to_linear(img[..., :3]))
    lab[..., 1:] *= 1.0 - amount
    out[..., :3] = linear_to_srgb(oklab_to_linear(lab))
    return out
```
</details>
""")

# --- 9. Showcase --------------------------------------------------------------
md(r"""
## 9. Co dalšího kernel umí

Dosud kernel jen přepočítával barvu, kterou přečetl ze zdrojové vrstvy. Funkce `pixel` ale dostává i pozici `at` a barvu z ní může vyrobit sama, bez čtení `src`. Ukázky v této sekci zdrojovou vrstvu nečtou vůbec, `"color_chart"` v hlavičce buňky jen určí velikost výsledku. Tu kernel zjistí voláním `image_size(sa_target)`, kde `sa_target` je výsledná vrstva.

Spusťte je a vyzkoušejte posuvníky.

### Bílý šum z hashe

GPU nemá funkci `random()`, každé vlákno ale zná svou pozici. **Hash** promíchá bity čísla tak, že ze sousedních vstupů vyjdou nesouvisející výstupy. Z pozice pixelu a semínka `seed` tak vznikne číslo, které vypadá náhodně, a přitom vyjde při každém spuštění stejně. `uint` je celé číslo bez znaménka, `^` je bitový XOR a `>>` posun bitů doprava. Přetečení při násobení je tu záměr. Šumu a hashům se podrobně věnuje lekce 2.
""")

code("""
%%gmacs "color_chart" -> "White noise"
uniform int seed: hint_range(0, 100) = 0

def hash(uint x) -> uint:
    x ^= x >> 16u
    x *= 2146121005u
    x ^= x >> 15u
    x *= 2221713035u
    x ^= x >> 16u
    return x

def pixel(ivec2 at) -> vec4:
    uint h = hash(uint(at.x) + 1973u * hash(uint(at.y) + 9277u * uint(seed)))
    float v = float(h >> 8u) / 16777216.0     # the top 24 bits as a number from 0 to 1
    return vec4(vec3(v), 1.0)
""")

md(r"""
### Šachovnice

Souřadnice se nejdřív posunou tak, aby počátek ležel ve středu obrázku, a otočí se o úhel `angle`. `floor` pak určí, ve kterém čtverci pixel leží, a součet čísla sloupce a řádku rozhodne o barvě. `& 1` je bitový AND s jedničkou, tedy zbytek po dělení dvěma.
""")

code("""
%%gmacs "color_chart" -> "Checkers"
uniform float cell: hint_range(4, 200) = 60.0
uniform float angle: hint_range(0, 90) = 30.0

def pixel(ivec2 at) -> vec4:
    vec2 p = vec2(at) - vec2(image_size(sa_target)) / 2.0
    float a = radians(angle)
    vec2 q = vec2(cos(a) * p.x + sin(a) * p.y, -sin(a) * p.x + cos(a) * p.y) / cell
    ivec2 square = ivec2(floor(q))
    float v = float((square.x + square.y) & 1)
    return vec4(vec3(v), 1.0)
""")

md(r"""
### Plazma

Součet několika sinusovek s různými směry a frekvencemi dá plynulé vlny. Kosinus posunutý pro každý kanál jinak, `vec3(0.0, 2.1, 4.2)`, pak z jednoho čísla udělá barevnou paletu. Posuvník `shift` vlny posouvá, zkuste s ním pomalu táhnout.
""")

code("""
%%gmacs "color_chart" -> "Plasma"
uniform float scale: hint_range(20, 400) = 160.0
uniform float shift: hint_range(0, 6.28) = 0.0

def pixel(ivec2 at) -> vec4:
    vec2 p = vec2(at) / scale
    float v = sin(p.x + shift) + sin(p.y * 1.3 - shift) + sin((p.x + p.y) * 0.7) + sin(length(p - vec2(6.0, 3.0)) * 1.5)
    vec3 colour = 0.5 + 0.5 * cos(v + vec3(0.0, 2.1, 4.2))
    return vec4(colour, 1.0)
""")

md(r"""
### Mandelbrotova množina

Každý pixel je komplexní číslo $c$, reálná část vodorovně, imaginární svisle. Kernel opakuje $z \leftarrow z^2 + c$ od $z = 0$ a počítá, po kolika krocích $|z|$ přesáhne 2. Body, kde se to do `iterations` kroků nestane, patří do množiny a jsou černé, ostatní obarví počet kroků. Cyklus `for i in range(n):` a `break` se píšou jako v Pythonu.

Posuvník `zoom` přibližuje k bodu na okraji množiny, každý dílek dvakrát. S větším přiblížením zvyšte i `iterations`, jinak se okraj rozmaže do černé.
""")

code("""
%%gmacs "color_chart" -> "Mandelbrot"
uniform float zoom: hint_range(0, 12) = 0.0
uniform int iterations: hint_range(16, 512) = 128

def pixel(ivec2 at) -> vec4:
    vec2 size = vec2(image_size(sa_target))
    vec2 c = (vec2(at) - size / 2.0) / size.y * 3.0 / exp2(zoom) + vec2(-0.743643887, 0.131825904)
    vec2 z = vec2(0.0)
    int n = 0
    for i in range(iterations):
        if dot(z, z) > 4.0:
            break
        z = vec2(z.x * z.x - z.y * z.y, 2.0 * z.x * z.y) + c     # z squared plus c
        n += 1
    if n == iterations:
        return vec4(0.0, 0.0, 0.0, 1.0)
    float t = float(n) / float(iterations)
    vec3 colour = 0.5 + 0.5 * cos(6.2832 * (sqrt(t) * 3.0 + vec3(0.0, 0.33, 0.67)))
    return vec4(colour, 1.0)
""")

md(r"""
### 🎯 Úkol 7: kruhové vlny

Doplňte kernel tak, aby nakreslil soustředné vlny kolem středu obrázku, jako když hodíte kámen do vody. Vzdálenost pixelu od středu už kernel počítá do `r`. Doplňte jas `v` od 0 do 1, který se se vzdáleností vlní s délkou vlny `wavelength`. Posuvník `phase` vlny posouvá.

Máte-li hotovo, nakreslete místo vln cokoli vlastního: spirálu, terč s barevnými kruhy, vlny přes šachovnici nebo šum, který se s posuvníkem mění.

<details><summary>💡 Nápověda</summary>

1. `sin(x)` vrací hodnoty od −1 do 1 a opakuje se po $2\pi$, tedy po 6.2832.
2. Na vzdálenost `r` připadá `r / wavelength` vln, jedna vlna na každou délku `wavelength` je tedy `sin(6.2832 * r / wavelength)`. Fázi odečtěte od argumentu.
3. Rozsah −1 až 1 převede na 0 až 1 výraz `0.5 + 0.5 * x`.
</details>

<details><summary>🔑 Řešení</summary>

```python
float v = 0.5 + 0.5 * sin(6.2832 * r / wavelength - phase)
```
</details>
""")

code("""
%%gmacs "color_chart" -> "Ripples"
uniform float wavelength: hint_range(4, 200) = 40.0
uniform float phase: hint_range(0, 6.28) = 0.0

def pixel(ivec2 at) -> vec4:
    vec2 centre = vec2(image_size(sa_target)) / 2.0
    float r = length(vec2(at) - centre)
    # TODO: a brightness from 0 to 1 that waves with r
    float v = 0.5
    return vec4(vec3(v), 1.0)
""", solve=[("# TODO: a brightness from 0 to 1 that waves with r\n    float v = 0.5\n", "float v = 0.5 + 0.5 * sin(6.2832 * r / wavelength - phase)\n")])

# --- Summary ------------------------------------------------------------------
md(r"""
## Shrnutí

- Obrázek je pole tvaru **(výška, šířka, 4)**. V NumPy se indexuje `pixels[y, x]`, v kernelu `(x, y)`.
- Příkazy jdou mezi notebookem a Sárou přes místní spojení, pixely přes dočasný soubor `.npy`.
- Cyklus přes pixely v Pythonu je pomalý. NumPy počítá s celým polem najednou, GPU dává každému pixelu vlastní vlákno.
- Kernel v buňce `%%gmacs` je funkce `pixel(ivec2 at) -> vec4`. `src[at]` čte zdrojovou vrstvu, `uniform` s `hint_range` je posuvník. Jeho výkon popisuje čas GPU z `sara.bench`.
- **gmacs je dialekt GLSL** s odsazením místo závorek. Zbytek kernelu kolem vaší funkce doplní Sára.
- Kernel nemusí zdrojovou vrstvu číst. Z pozice `at` sám vyrobí šum, vzor i fraktál.
- Průměr kanálů není dobrá šedá. Hodnoty v sRGB je potřeba dekódovat a světlost $L$ z OKLabu odpovídá tomu, jak světlost vnímá oko.
- Efekt pro Kritu je **`PARAMS` a `apply(img, ...)`** v NumPy, šablona `pga_filter` ho spustí beze změny.

### Co jsme vynechali

- **Barevné prostory podrobně**: odkud pocházejí matice OKLabu, CIE L\*a\*b\*, proč sRGB kóduje právě takto. To probere lekce o barevných prostorech.
- **Sousední pixely.** Dnešní efekty byly bodové operace, výsledek pixelu závisel jen na něm samém. Rozostření, hrany a sdílená paměť skupiny přijdou později.
- **Hodnoty nad 1.** Sára nic neořezává, takže kanál může být větší než 1 a inverze z něj udělá záporné číslo. K tomu se vrátíme u HDR.
- **Jak šablona čte pixely z Krity.** Podrobnosti jsou v okomentovaném `pga_filter/pixels.py`.

### Bonusové úkoly

1. **Pruhy.** Funkce `pixel` dostává pozici `at`, efekt tedy může záviset na tom, kde pixel leží. Upravte buňku níže tak, aby invertovala jen každý druhý svislý pruh. Pak zkuste pruhy úhlopříčně, stačí místo `at.x` použít jiný výraz z `at.x` a `at.y`.
2. **Práh.** Kernel, který obrázek převede jen na černou a bílou podle světlosti $L$ z OKLabu a posuvníku `level`. Hodí se funkce `step(edge, x)` z GLSL, která vrací 0 pro `x < edge`, jinak 1.
3. **Prohození kanálů.** Co udělá `vec4(c.brg, c.a)`? A `c.gbr`? Odhadněte výsledek a teprve pak ho spusťte.

<details><summary>💡 Nápověda k pruhům</summary>

1. `at.x / int(width)` je celočíselné dělení, číslo pruhu, ve kterém pixel leží (0, 1, 2, …).
2. Lichý pruh poznáte podle zbytku po dělení dvěma: `stripe % 2 == 1`.
3. Podmínka se v gmacs píše jako v Pythonu, bez závorek a s dvojtečkou.
</details>

<details><summary>🔑 Řešení pruhů</summary>

```python
if stripe % 2 == 1:
    return vec4(1.0 - c.rgb, c.a)
```

Úhlopříčné pruhy dá například `int stripe = (at.x + at.y) / int(width)`.
</details>
""")

code("""
%%gmacs "color_chart" -> "Stripes"
uniform float width: hint_range(2, 64, 1) = 16.0

def pixel(ivec2 at) -> vec4:
    vec4 c = src[at]
    int stripe = at.x / int(width)
    # TODO: return odd stripes inverted
    return c
""", solve=[("# TODO: return odd stripes inverted\n", "if stripe % 2 == 1:\n        return vec4(1.0 - c.rgb, c.a)\n")])

md(r"""
### Nápady na semestrální práci

- Plugin s několika bodovými efekty v jednom okně (inverze, šedá, práh, prohození kanálů). Mezi efekty se přepíná rozbalovacím seznamem, v `PARAMS` je to seznam textů jako `["Invert", "Grey", "Threshold"]`.
- **Duotone**: obrázek převedený na přechod mezi dvěma barvami podle světlosti $L$. Obě barvy si uživatel vybere, v `PARAMS` jsou to dvě barvy jako `"#1a2b6d"`. Přechod je v OKLabu rovnoměrnější než v sRGB, víc v lekci o barevných prostorech.
""")

# --- Appendix: the API --------------------------------------------------------
md(r"""
## Příloha: přehled funkcí

Funkce, které notebook používá, jsou v souborech `sara.py`, `sara_notebook.py` a `sara_live.py` ve složce `lib`, vedle nich leží pomocné soubory `sara_measure.py`, `sara_documents.py`, `sara_paths.py` a `sara_params.py`. Podrobný popis každé ukáže `help(...)`, například `help(doc.new_layer)`.

**Modul `sara`**

| Volání | Co dělá |
|---|---|
| `sara.init()` | připojí se k Sáře, zaregistruje `%%gmacs` a vrátí `doc, layer, pixels` |
| `sara.connect()` | jen se připojí a vrátí `doc` |
| `sara.live(apply, PARAMS, target="...")` | posuvníky pro NumPy funkci, výsledek zapisuje do vrstvy `target` |
| `sara.check("vrstva", pole)` | vypíše největší rozdíl mezi vrstvou a polem |
| `sara.bench("vrstva", runs=20)` | medián času kernelu, který vrstvu naposledy zapsal: `.gpu_ms` a `.round_trip_ms` |

**Dokument `doc`**

| Volání | Co dělá |
|---|---|
| `doc.layer("color_chart")`, `doc.layer(0)` | vrstva podle jména, nebo podle pořadí odspodu (0 je nejspodnější) |
| `doc.layers()` | seznam vrstev odspodu: jméno, viditelnost, krytí a která je vybraná |
| `doc.new_layer("jméno", pole)` | nová vrstva nad aktivní. Pole je nepovinné, bez něj je vrstva prázdná. Vrstvu, která se tak už jmenuje, použije znovu |
| `doc.import_image("cesta.png")` | otevře obrázek jako vrstvu pojmenovanou podle souboru |
| `doc.show()` | zmenšený náhled složeného obrazu ze všech vrstev |
| `doc.undo(steps=1)` | vrátí kroky historie |
| `doc.undo_step("jméno")` | pojmenuje další krok historie |
| `doc.close()` | ukončí spojení, Sára běží dál |

**Vrstva `layer`**

| Volání | Co dělá |
|---|---|
| `layer.read()` | pixely celé vrstvy jako pole `float32` tvaru (výška, šířka, 4) |
| `layer.read([x, y, w, h])` | jen obdélník |
| `layer.write(pole)` | zapíše pole do vrstvy jako jeden krok historie |
| `layer.show()` | zmenšený náhled vrstvy |
| `layer.visible = False` | skryje vrstvu, `True` ji zase zobrazí |
| `layer.opacity = 0.5` | krytí vrstvy od 0 do 1 |
| `layer.duplicate()` | kopie vrstvy nad ní, vrátí novou vrstvu |
| `layer.select()` | vybere vrstvu v Sáře |
| `layer.delete()` | smaže vrstvu jako krok historie, `doc.undo()` ji vrátí |

**Buňka `%%gmacs`**

| Zápis | Co dělá |
|---|---|
| `%%gmacs "Zdroj" -> "Cíl"` | spustí kernel nad vrstvou „Zdroj“ a zapíše výsledek do vrstvy „Cíl“, kterou vytvoří, pokud neexistuje |
| `uniform float x: hint_range(0, 1) = 0.5` | parametr kernelu s posuvníkem od 0 do 1. Třetí číslo nastaví krok: `hint_range(0, 1, 0.1)` |
| `def pixel(ivec2 at) -> vec4:` | funkce pro jeden pixel |
| `src[at]` | barva zdrojové vrstvy na pozici `at`, mimo vrstvu průhledná černá |
| `import oklab_color_space` | načte knihovnu Sáry |
""")


def build():
    lesson_writer.write(cells, OUT, "l0")


if __name__ == "__main__":
    build()
