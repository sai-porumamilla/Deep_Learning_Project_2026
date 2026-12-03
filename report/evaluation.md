# Evaluation

Real 1800s portraits have no ground-truth colors, so we evaluate in two ways:
- **Metrics on synthetic plates.** Held-out FFHQ faces are passed through the same film simulation and damage, so the true colors are known.
- **Visual comparison on real daguerreotypes.**

## Protocol

All models are scored on the 1,000 FFHQ validation faces with an identical input (`eval.py`):
- **Input.** Each face goes through the training film simulation (random `blue`/`ortho`) and full damage, with a fixed seed. Every model therefore sees exactly the same damaged inputs, including `baseline_blur`, which was trained without film simulation.
- **Output.** The scored image is the *true* L combined with the *predicted* ab. The metrics then measure color only. If we kept the degraded L, the damage would dominate both PSNR and FID by the same amount for every model, and hide the differences in color.

Metrics, following DDColor (Kang et al., 2023):

| Metric | What it measures | Better |
|---|---|---|
| FID (Heusel et al., 2017) | Distance between Inception-v3 (Szegedy et al., 2016) features (2,048-d) of the colorized set and the real color set | lower |
| CF | Hasler–Süsstrunk colorfulness (Hasler and Süsstrunk, 2003), averaged over images (real faces: 48.72) | close to real |
| ΔCF | \|CF − CF_real\|: too dull or too saturated both count | lower |
| PSNR | Pixel fidelity in RGB | higher; rewards safe, averaged colors |

Two reference rows bracket the scale: **gray** (predicts no color: CF = 0) and **oracle** (predicts the true ab: FID = 0, ΔCF = 0). PSNR and FID pull in different directions. A model that hedges with dull average colors scores well on PSNR and badly on FID and ΔCF, so no single metric is enough.

## Results

From `resnet` to `colorfulness`, each row adds one change to the row above it (cumulative ablation). `two_stage` and `final` instead branch from the `perceptual` run. Every run trains for 20 epochs on the same data, except the final model (30 epochs).

| Experiment | Change | FID ↓ | CF | ΔCF ↓ | PSNR ↑ |
|---|---|---|---|---|---|
| baseline_blur | Pix2Pix, blur-only augmentation, no film simulation | 30.54 | 35.32 | 13.40 | 23.06 |
| baseline_degraded | Pix2Pix + film simulation + full damage | 28.13 | 43.47 | 5.25 | 23.48 |
| resnet | + ResNet-34 encoder | 26.53 | 46.87 | 1.84 | 23.23 |
| warmup | + 3-epoch L1 warm-up | 26.89 | 41.13 | 7.58 | 23.47 |
| perceptual | + VGG perceptual loss | 26.31 | 50.30 | **1.58** | 22.89 |
| fusion | + global fusion | 25.06 | 43.34 | 5.37 | 23.42 |
| colorfulness | + colorfulness loss | 27.25 | 44.97 | 3.75 | **23.83** |
| two_stage | perceptual config, COCO 4 ep → FFHQ 16 ep | 28.50 | 51.96 | 3.25 | 22.92 |
| **final** | perceptual config, 30 epochs | **24.68** | 45.36 | 3.35 | 23.61 |
| *gray* | reference | 51.06 | 0.00 | 48.71 | 20.74 |
| *oracle* | reference | 0.00 | 48.72 | 0.00 | ∞ |

What the table shows:

- **Simulating the period matters.** Training on simulated plates (`baseline_degraded`) beats blur-only training on all four metrics. The biggest change is ΔCF, from 13.40 to 5.25: a model that never saw blue-sensitive film turns out much duller on it.
- **The pretrained ResNet U-Net gives the largest architectural gain.** Replacing the Pix2Pix generator with an ImageNet-pretrained ResNet-34 encoder and a new decoder lowers FID by 1.6 and ΔCF from 5.25 to 1.84, with less than half the parameters. This step changes the encoder architecture, the pretraining and the decoder at once, so we cannot say how much of the gain comes from pretraining alone.
- **The L1 warm-up makes colors duller.** ΔCF rises from 1.84 to 7.58, while FID changes by only 0.36, which is a tie. A likely explanation is that during the warm-up the generator learns to predict average colors, and the GAN does not fully undo this in the remaining 17 epochs. On its own, the warm-up hurts colorfulness.
- **The perceptual loss restores color.** It gives the closest-to-real colorfulness of any model (ΔCF 1.58) and keeps FID about the same.
- **Global fusion gives the most realistic but most conservative output.** It has the best FID among the 20-epoch runs (25.06), but its colors are muted (ΔCF 5.37).
- **The colorfulness loss is a trade-off.** On top of fusion it brings color partly back (ΔCF 5.37 → 3.75), at a cost in FID (27.25). It gives the highest PSNR, and it did not push CF above the perceptual run.
- **Colorful pretraining overshoots.** Starting from COCO produces the most colorful model, CF 51.96, above the real 48.72. It also has the worst FID of the ResNet runs. COCO's scene colors carry over as over-saturation, and the model gets only 16 epochs on faces.
- **Training longer gives the best model.** Continuing the perceptual configuration to 30 epochs gives the best FID overall, 24.68, which is 3.4 below `baseline_degraded`. Colorfulness drops from 50.3 to 45.4, so the extra training makes the output more realistic but more conservative.

All numbers come from one training run per configuration, without confidence intervals. Differences under about 0.5 FID should be read as ties.

### Held-out test split

The final model was chosen by its FID on the validation faces above, so its validation score could be optimistic. We therefore re-scored the two strongest models on the 1,000 test faces, which were not used for any decision, under the same protocol:

| Model | Split | FID ↓ | CF | ΔCF ↓ | PSNR ↑ |
|---|---|---|---|---|---|
| final | val | 24.68 | 45.36 | 3.35 | 23.61 |
| final | **test** | **24.39** | 45.83 | **2.62** | **23.51** |
| fusion | val | 25.06 | 43.34 | 5.37 | 23.42 |
| fusion | **test** | 25.31 | 43.02 | 5.43 | 23.36 |

Real test faces have CF 48.45 (48.72 on val). The test scores were computed on a CPU and the validation scores on a GPU. Re-scoring fusion on validation with the CPU gives FID 25.02 against 25.06, so the two sets of numbers are comparable.

On the test split, final beats fusion on every metric. The FID gap widens from 0.38 to 0.93, which is beyond what we treat as a tie. The final model's test FID is even slightly lower than its validation FID, so selecting it on validation did not inflate its score. The other rows of the table were not re-scored.

## Real daguerreotypes

`figures/fixed_set.jpg` and `figures/fixed_set_compact.jpg` show every model on the fixed sample set. `figures/real_plates.jpg` shows five full-resolution plates. Several patterns are consistent across plates:

- **Red cast on faces and coats.** `baseline_degraded` turns dark regions red or magenta: coats, backgrounds, and the skin of dark-skinned sitters (147, 283). Every ResNet model removes this, and skin looks natural for all sitters in the fixed set.
- **Invented clothing and background colors.** No model has any signal about the true color of a coat or a backdrop, and the two best models guess in different ways. The final model keeps backdrops fairly neutral but adds saturated magenta and purple to clothing (147, 194) and sometimes blue or violet to backdrops. Fusion invents fewer separate colors but puts a strong warm tint, from amber to red, over the whole plate, backdrop included.
- **Patchy backgrounds.** Two-stage training and the external DDColor model both paint empty plate backgrounds with patches of unrelated color. Colorful scene datasets seem to teach the model to fill large flat areas with color.
- **Damage.** On the heavily damaged plate (141), tarnish and stains pick up color in all of our models: pink blotches (baseline), green and yellow (fusion), and blue and brown with a red patch (final). DDColor's even sepia is the cleanest result on this plate.

To check that the hand-picked plates are representative, `figures/final_vs_fusion.jpg` compares final and fusion on 20 more plates drawn at random (seed 0), and we measured both models on all 243 plates in Lab space:

| On 243 real plates | final | fusion |
|---|---|---|
| Overall tint: chroma of the mean ab | 9.9 | 20.5 |
| Invented color: share of pixels that are colored (chroma > 15) and more than 45° in hue from the plate's main hue | 8.3% | 4.0% |
| Plates with more than 10% invented color | 74 | 27 |

The random plates show the same pattern. Final invents more distinct colors than fusion on 72% of plates, and fusion's tint is about twice as strong. Hasler–Süsstrunk colorfulness counts the tint as color, so on real plates it rates fusion as *more* colorful than final (55.4 vs 38.4), the reverse of the synthetic results. Which failure looks more like a real 1840s sitter, a few made-up colors or an overall amber cast, is a question for human judges. These observations are qualitative, and a user study on real plates is left for future work.

## External comparison: DDColor

We ran DDColor (Kang et al., 2023; `ddcolor_modelscope`, 512 px input), a recent state-of-the-art colorizer, on the fixed set and all 243 plates. We did not score it on our FFHQ protocol, so this comparison is qualitative (see Limitations).

On real plates DDColor is a strong reference. It gives natural skin for all sitters and plausible period details (red cravats, gold trim), and on some plates it looks better than our models. On plate 194, its skin and dark dress are more plausible than the final model's violet backdrop and magenta dress. Its consistent weakness is backgrounds: it fills empty backdrops with patches of unrelated color (plate 283). With the measure used above, on the 15 plates we compared directly, 15.3% of DDColor's pixels are colored far from the plate's main hue, against 7.5% for the final model and 5.2% for fusion.

Damage separates the models in both directions. On simulated damage, DDColor turns heavy noise into pink and purple casts (for example `ffhq_01310` in the fixed set), while our models, trained on that damage, do not. On real damage the reverse holds: on plate 141 DDColor's output is the cleanest, while our models color the tarnish.

