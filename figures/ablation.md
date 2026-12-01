| Experiment | FID ↓ | CF | ΔCF ↓ | PSNR ↑ |
|---|---|---|---|---|
| baseline_blur | 30.54 | 35.32 | 13.40 | 23.06 |
| baseline_degraded | **28.13** | 43.47 | **5.25** | **23.48** |
| *reference* | | | | |
| gray | 51.06 | 0.00 | 48.71 | 20.74 |
| oracle | 0.00 | 48.72 | 0.00 | ∞ |
| ddcolor | – | – | – | – |

Degraded FFHQ val (1,000 faces, film `random` + full damage, fixed seed); output = true L + predicted ab. CF of the real images = 48.72.
