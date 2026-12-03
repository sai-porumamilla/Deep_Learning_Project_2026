# Limitations

**No ground truth for the real task.** Every metric is computed on modern faces passed through our own film and damage simulation. The real goal, plausible color on 1800s plates, can only be judged by eye. The two disagree in places. On synthetic plates final is better than fusion on every metric (test FID 24.39 vs 25.31) and closer to real colorfulness. On real plates, final invents more distinct clothing colors, while fusion puts a strong amber tint over the whole plate. Our metrics cannot say which of these looks more plausible for the period. A lower FID on synthetic plates is therefore evidence, but not proof, of better colorization of real daguerreotypes.

**The simulation is hand-tuned.** The film weights and the damage parameters were set by comparing samples with real plates by eye. They were not fitted to measured spectral sensitivities or to real damage statistics. Anything real plates do that the simulation does not (tarnish, silver mirroring, case reflections, retouching) is out of distribution. The model colors some of it, for example tarnish on plate 141.

**Model selection used the reporting split.** The final configuration was chosen by FID on the same 1,000 validation faces that the main table reports. We re-scored final and fusion on the unused test faces. Both moved by less than 0.3 FID (final 24.68 → 24.39, fusion 25.06 → 25.31), so the selection did not inflate the final model's score. The other rows were not re-scored, so small differences between them may still partly reflect the choice of split.

**One run per configuration, no tuning.** Each row is a single training run with one seed, so we cannot give confidence intervals, and differences under about 0.5 FID should be read as ties. The loss weights were set once from gradient norms. We planned to tune λ_cf on the fixed sample set, but tried only one value. The ablation is cumulative, so each upgrade is measured in the presence of the ones before it, not in isolation. For example, we did not test fusion without the warm-up.

**Confounds in specific comparisons.**
- *Two-stage run.* It saw 16 FFHQ epochs instead of 20, so part of its worse FID may come from less face training rather than from COCO.
- *Final model.* It is not a separate configuration but a continuation of the perceptual run. Its gain mixes "better configuration" with "more training": the other rows might also improve with 30 epochs.
- *ResNet generator.* The ResNet step changes the encoder architecture, adds ImageNet pretraining and uses a new decoder at once. Without a ResNet trained from scratch, the gain cannot be credited to pretraining alone.
- *Hardware.* Runs were split across Colab and Kaggle T4s, and several were resumed after a disconnect. A mid-epoch resume repeats part of that epoch. The code is identical, but this is not perfectly reproducible.

**Period mismatch.** FFHQ shows modern clothing, makeup and hairstyles. The model has never seen 1840s fabrics, uniforms or backdrops, so it falls back on modern palettes or invents colors. Training on historical images, such as the MHMD dataset of period film stills (access by request), would address this. We did not get access in time.

**Skin tone and fairness.** FFHQ is skewed toward lighter skin, and blue-sensitive film darkens skin and lips. The baseline gave dark-skinned sitters a red cast, and the ResNet models removed it. Our evidence for this comes from only a few plates (147, 283, and the FFHQ faces in the fixed set), because the real test set has few dark-skinned sitters. We did not measure skin-tone error by group. A proper audit would need a labeled, balanced test set.

**Narrow real test set.** It contains only Library of Congress daguerreotypes from 1840–1864. Tintypes, ambrotypes, cartes de visite and later orthochromatic prints are not covered, although the `ortho` film mode was trained for them. Hand-colored plates were excluded, so we never compared against the colors people of the time actually chose. The Smithsonian portraits planned at the start were not included.

**Limited external comparison.** DDColor is compared only by eye. It could be scored on the same simulated test plates as our models, which would measure directly how much an off-the-shelf colorizer suffers from period inputs. We also did not compare against diffusion-based colorizers.

**No user study.** Judgments on real plates come from the authors alone. A blind preference study with outside participants was designed but not run, so the qualitative claims above are not independently confirmed.

**Inference shortcut.** At full resolution, color is predicted at 256×256 and upsampled. Thin color details, such as jewelry, embroidery and the edges of fine features, can blur or bleed a few pixels across edges. A model working at higher resolution, or one using L to guide the upsampling of ab, would reduce this.
