# Conclusion

We built a colorizer for 1800s portraits by training a conditional GAN on modern faces made to look like antique plates. Starting from Pix2Pix, we added seven upgrades one at a time and scored each on the same 1,000 simulated plates and 243 real daguerreotypes.

What we found:

- **Simulating the period is the first thing that matters.** Training on blue-sensitive film and damaged inputs instead of blur alone improved all four metrics. It also brought colorfulness much closer to real (ΔCF 13.40 → 5.25), because a model that never saw blue-sensitive film becomes dull on it.
- **A pretrained ResNet-34 U-Net was the largest architectural gain.** It lowered FID by 1.6 with less than half the parameters, and it removed the red cast that the baseline gave dark skin and dark clothing. We did not separate the effect of pretraining from the architecture change.
- **Losses trade realism against color.** The perceptual loss gave the most natural colorfulness. The colorfulness loss and COCO pretraining both pushed color up, but cost FID, and COCO overshot into patchy, over-saturated backgrounds. An L1 warm-up on its own made the output duller.
- **The best model is the perceptual configuration trained for 30 epochs.** It reaches FID 24.68 on validation and 24.39 on the held-out test faces, compared with 28.13 for Pix2Pix trained on the same simulated data.

The main lesson is that the synthetic metrics and the real task do not fully agree. On synthetic plates the final model is the best model: on the held-out test faces it beats fusion on every metric (FID 24.39 vs 25.31) and is closer to real colorfulness. On real daguerreotypes the two fail in different ways. Final invents about twice as much separate color, mostly on clothing (8.3% of pixels vs 4.0%), while fusion puts an amber tint over the whole plate that is twice as strong. No model knows what color a coat or a backdrop really was, so neither behavior is correct, and our metrics cannot say which one people find more convincing. We therefore recommend the final model on the evidence we have, and treat the choice between final and fusion on real plates as open until a user study is run.

## Future work

- **Ask people.** Run a blind preference study on real plates, ideally including historians of photography, to check the qualitative claims we made by eye.
- **Period data.** Fine-tune on historical images such as MHMD, so that clothing and backdrops follow 1800s palettes instead of modern ones.
- **Cleaner evaluation.** Re-score the remaining ablation rows on the test split (only final and fusion were), score DDColor on the same simulated plates, train the ResNet U-Net from scratch to isolate pretraining, repeat runs with several seeds, and tune the colorfulness weight properly.
- **Wider real test set.** Add tintypes, ambrotypes, cartes de visite and hand-colored plates, and audit skin-tone accuracy on a balanced, labeled set.
- **Higher resolution.** Predict color at higher resolution, or use L to guide the upsampling of ab, so that fine details such as jewelry and embroidery keep their color.
