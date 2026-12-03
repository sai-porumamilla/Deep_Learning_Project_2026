# Introduction

Photography arrived in 1839, and for the next sixty years almost every portrait was made in black and white. Daguerreotypes, tintypes and cartes de visite are often the only images we have of people from that period, and the lack of color makes them feel more distant than they were. Automatic colorization could make these archives more approachable, but historical portraits are a harder target than the modern grayscale photos most colorizers are trained and tested on.

Three problems set them apart:

- **The film saw color differently.** Early plates were sensitive almost only to blue light. Red lips and cheeks came out dark, blue eyes came out pale, and skin looked rougher than it was. A model trained on standard grayscale conversions sees inputs that 1800s plates never produced. In our experiments, Pix2Pix trained without film simulation comes out much duller on simulated plates: its colorfulness error is 13.40, against 5.25 when it is trained with the simulation.
- **The plates are damaged.** Real scans carry blur, noise, fading, scratches, dust and tarnish. None of these appear in modern training photos.
- **There is no ground truth.** No color versions of these sitters exist, so a colorization of a real plate can only be judged by eye.

## Approach

We colorize in CIELAB space with a conditional GAN in the style of Pix2Pix (Isola et al., 2017). The generator sees the lightness channel L and predicts the two chroma channels ab. The output keeps the original L, so the structure and detail of the plate are untouched and the model only supplies color.

We cannot train on real pairs, so we manufacture them. Each modern color face from FFHQ (Karras et al., 2019) is turned into a simulated antique plate: its grayscale is computed with blue-sensitive or orthochromatic film weights, then damaged with random blur, noise, fading, scratches and other effects. The model learns to recover the original colors from that input. We then start from a Pix2Pix baseline and add one upgrade at a time, each as its own experiment. The first five build on each other; the last two branch from the perceptual-loss model:

1. an ImageNet-pretrained ResNet-34 encoder (He et al., 2016),
2. an L1-only warm-up before adversarial training,
3. a VGG perceptual loss (Johnson et al., 2016),
4. a global fusion layer at the bottleneck (Iizuka et al., 2016),
5. a colorfulness loss (Kang et al., 2023),
6. two-stage training on colorful COCO images (Lin et al., 2014) before faces,
7. longer training of the best configuration.

Every model is scored on 1,000 simulated validation plates (the two strongest also on 1,000 untouched test plates) with FID, colorfulness (CF and ΔCF) and PSNR, and run on 243 real daguerreotypes (1840–1864) from the Library of Congress, which we compare by eye and against DDColor, a recent state-of-the-art colorizer.

## Related work

Learning-based colorization moved from regression to classification over quantized colors (Zhang et al., 2016) to adversarial image-to-image translation (Pix2Pix). Iizuka et al. (2016) added a global feature vector so that colors stay consistent across the image. Recent transformer models such as ColorFormer (Ji et al., 2022) and DDColor (Kang et al., 2023) produce vivid, photo-realistic color and add perceptual and colorfulness objectives to avoid the dull, brownish output of plain regression losses. All of them are trained on modern photographs.

For old photographs, Wan et al. (2020) model photo damage to restore old prints, and Time-Travel Rephotography (Luo et al., 2021) simulates blue-sensitive and orthochromatic film to recover modern-looking portraits from antique ones. HistoryNet (Jin et al., 2021) trains on stills from historical films (MHMD) to get period clothing right. Closest to our setting, a 2021 Towards Data Science project (Tang, 2021) trained Pix2Pix on Smithsonian portraits using only blur as augmentation. We reproduce it as our `baseline_blur` and extend it with film simulation, a damage model, and the architectural and loss upgrades above.

## Contributions

- A training pipeline that simulates 1800s film sensitivity and plate damage, so that a colorizer trained on modern faces sees realistic period inputs.
- An ablation of seven upgrades to Pix2Pix (five cumulative, two branching from the perceptual-loss model) under one evaluation protocol. The best model lowers FID from 28.13 (Pix2Pix on the same simulated data) and 30.54 (blur-only Pix2Pix) to 24.68.
- A cleaned test set of 243 real daguerreotypes with metadata, with outputs from every model and from DDColor.
- An analysis of where the synthetic metrics and the appearance on real plates disagree.

The rest of the report covers the method, the data and simulation, the evaluation and the limitations, and ends with our conclusions.
