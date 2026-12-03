# Data (A11)

No color versions of 1800s portraits exist, so we cannot train on real pairs. Instead we train on modern color photographs, make each one look like an antique plate, and teach the model to recover the original colors. For evaluation we use a held-out set of these synthetic pairs, where metrics can be computed, together with real 19th-century portraits, which can only be judged by eye.

## Training faces: FFHQ

We use the first 20,000 images of FFHQ (Karras et al., 2019) at 256×256 (the `merkol/ffhq-256` release on Hugging Face). A fixed random seed shuffles them into 18,000 training, 1,000 validation and 1,000 test images (`data/prepare_ffhq.py`). The split is deterministic, so every machine and every experiment uses the same images. FFHQ is varied in age, pose and lighting, but it is a modern dataset: modern clothing, makeup and hairstyles, and a skin-tone distribution skewed toward lighter skin. We come back to both points under Limitations.

## Simulating an 1800s plate

Each training pair is built from one color photo:

    target: RGB → Lab → ab                                   (true colors)
    input:  RGB → film sensitivity → damage → Lab L         (looks like an antique plate)

**Film sensitivity** (`data/film.py`). Early photographic plates did not see color the way the eye does. Daguerreotypes, wet collodion and tintypes (roughly 1839–1873) were sensitive almost only to blue light, so red lips and cheeks come out dark and blue eyes come out pale. Later orthochromatic plates (about 1873–1906) added green but stayed nearly blind to red. We simulate this with a weighted sum of the R, G and B channels in *linear* light (the physical amount of light on the plate), not in gamma-encoded sRGB:

| Mode | Era | (R, G, B) weights |
|---|---|---|
| `blue` | ~1839–1873 | (0.03, 0.12, 0.85) |
| `ortho` | ~1873–1906 | (0.05, 0.40, 0.55) |
| `standard` (reference) | modern | (0.2126, 0.7152, 0.0722) — the Rec. 709 luminance used by Lab |

During training, each image gets `blue` with probability 0.6 or `ortho` with probability 0.4. Gaussian noise (σ = 0.05) is added to the three weights, to cover the variation in plate chemistry and exposure. The era boundaries follow Time-Travel Rephotography (Luo et al., 2021).

**Damage** (`data/degrade.py`). The simulated plate then goes through a random subset of procedural effects, applied with random strength in roughly the order they happen in reality. The recipe is adapted from Wan et al. (2020).

| Effect | Probability | Range |
|---|---|---|
| Gaussian blur (lens, motion) | 0.7 | σ 0.3–2.5 px |
| Vignette | 0.6 | strength 0.1–0.5 |
| Faded contrast, lifted blacks, dimmed whites | 0.8 | contrast −0–40%, black +0–0.15, white −0–0.15 |
| Stains / foxing | 0.3 | strength 0.1–0.4 |
| Noise and grain | 0.7 | σ 0.005–0.04 |
| Scratches | 0.4 | 1–6 lines |
| Dust spots | 0.5 | 5–40 spots |
| JPEG compression (scanning) | 0.5 | quality 40–90 |

Effects are drawn from PyTorch's random generator, so every data-loader worker and every epoch produces different damage. The `baseline_blur` experiment instead reproduces an earlier Pix2Pix colorization project. It uses the standard luminance with Gaussian blur only (probability 0.8, σ 0.3–2.0) and no film simulation.

The input L always comes from the simulated plate. The target ab always comes from the true colors of the original photo. The model is therefore asked to undo the film's color response and to see through the damage.

## Real test set: Library of Congress daguerreotypes

We built a test set of real 1800s portraits from the Library of Congress Daguerreotype Collection, which is public domain (`data/fetch_real.py`, `data/clean_real.py`):

1. **Candidates.** We queried the collection's public API for portraits dated 1839–1869, automatically excluding records whose catalog text says hand-colored or hand-tinted. This gave 300 candidates.
2. **Manual review.** We inspected numbered contact sheets and rejected 57 plates. The reasons were an unreadable face (blank, destroyed, washed out, or damage over the face), visible hand coloring, a face too small to crop (open cases, stereo pairs, full-length portraits), group portraits, duplicates and a post-mortem portrait. The rejects and their reasons are kept in `data/real_rejects.txt`.
3. **Cropping.** OpenCV's YuNet face detector finds the face. We crop a square around it framed like FFHQ (head and shoulders, with the face about 45% of the crop width). Detection worked on 232 plates. For 10 plates it fell back to an upper-center crop, and one plate was cropped by hand.
4. **Normalization.** Each crop is converted to grayscale and contrast-stretched to its 1st–99th percentile. We save a 256×256 version (model input) and a full-resolution version (for full-resolution inference).

The final set has **243 daguerreotype portraits dated 1840–1864**. Most are half plates (95) and sixth plates (78), followed by quarter, ninth and whole plates. Year, plate size, title and source URL are recorded for each plate in `metadata.csv`. The sitters reflect who was photographed and catalogued at the time. Most named sitters are men, many of them politicians and officers. Catalog titles identify at least 30 sitters as women. Only one title identifies an African American sitter, though more appear in the images (for example plates 147 and 283). Skin-tone coverage is therefore thin, and we judge it on a handful of plates.

## Fixed sample set

To compare experiments by eye, every model is run on the same 10 images (`samples/fixed/`):
- **5 FFHQ test faces** (varied in age, sex and skin tone), each with a seeded simulated film type and damage so the input never changes.
- **5 real daguerreotypes:** a clean plate of a young Black man (147), a light plate of a young girl (170), an older woman in a lace bonnet (194), a heavily damaged plate of a man with glasses (141), and a woman of color in a headwrap (283).

## COCO (two-stage experiment only)

For the two-stage experiment (B10) we use 18,000 images from COCO `test2017` (Lin et al., 2014), chosen for color (`data/prepare_coco.py`). Each image is center-cropped to a square and resized to 256×256. An image is kept only if its Hasler–Süsstrunk colorfulness is at least 20, which drops grayscale and nearly gray photos. A further 200 images are held out for training-time sample grids.
