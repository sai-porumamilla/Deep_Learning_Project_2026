| Experiment | FID ↓ | CF | ΔCF ↓ | PSNR ↑ |
|---|---|---|---|---|
| baseline_blur | 30.54 | 35.32 | 13.40 | 23.06 |
| baseline_degraded | 28.13 | 43.47 | 5.25 | 23.48 |
| resnet | 26.53 | 46.87 | 1.84 | 23.23 |
| warmup | 26.89 | 41.13 | 7.58 | 23.47 |
| perceptual | 26.31 | 50.30 | **1.58** | 22.89 |
| fusion | 25.06 | 43.34 | 5.37 | 23.42 |
| colorfulness | 27.25 | 44.97 | 3.75 | **23.83** |
| two_stage | 28.50 | 51.96 | 3.25 | 22.92 |
| final | **24.68** | 45.36 | 3.35 | 23.61 |
| *reference* | | | | |
| gray | 51.06 | 0.00 | 48.71 | 20.74 |
| oracle | 0.00 | 48.72 | 0.00 | ∞ |
| ddcolor | – | – | – | – |

Degraded FFHQ val (1,000 faces, film `random` + full damage, fixed seed); output = true L + predicted ab. CF of the real images = 48.72.
