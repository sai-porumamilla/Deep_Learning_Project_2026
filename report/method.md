# Method (B12)

## Problem formulation

We colorize in CIELAB space. Given the lightness channel L of a grayscale portrait, the generator predicts the two chroma channels (a, b). The output image is built from the input L and the predicted ab, so it keeps the exact structure and detail of the original photograph and the model only has to supply color. Both channels are scaled to [−1, 1] (L/50 − 1 and ab/110). The generator ends in a tanh. Lab↔RGB conversion uses kornia (Riba et al., 2020) and is differentiable, so losses defined on RGB images (perceptual, colorfulness) can be backpropagated into the generator.

The model is a conditional GAN in the style of Pix2Pix (Isola et al., 2017): a U-Net generator (Ronneberger et al., 2015) G maps L to ab, and a PatchGAN discriminator D judges (L, ab) pairs.

## Generator

**Baseline (Pix2Pix U-Net).** Eight stride-2 4×4 convolutions take the 256×256 input down to 1×1 (64 to 512 filters, BatchNorm, LeakyReLU 0.2). Eight transposed convolutions bring it back up to 256×256, each concatenated with the matching encoder feature map. Dropout of 0.5 is applied in the first three decoder blocks. The model has 54.4M parameters.

**ResUNet (B5).** The encoder is a ResNet-34 (He et al., 2016) pretrained on ImageNet (Deng et al., 2009), from torchvision. Its first convolution expects RGB, so we sum its weights over the three input channels. For a gray image (R = G = B) this gives exactly the response the pretrained filter would produce. Skip connections come from the stem (128×128×64, before max-pooling) and from layers 1 to 3 (64×64×64, 32×32×128, 16×16×256). Layer 4 is the bottleneck (8×8×512). The decoder has five blocks. Each block does a nearest-neighbor ×2 upsample followed by two 3×3 conv–BatchNorm–ReLU layers (256, 128, 64, 64 and 32 channels) and is concatenated with the matching skip. As in Pix2Pix, dropout 0.5 is used in the first three blocks. A 1×1 convolution and a tanh produce ab. Only the decoder is initialized from N(0, 0.02); the encoder keeps its ImageNet weights. The model has 24.1M parameters, less than half the baseline.

**Global fusion (B8).** Following Iizuka et al. (2016), the bottleneck is average-pooled into a 512-d vector, passed through FC(512→256) + ReLU, tiled back to 8×8 and concatenated with the bottleneck (768 channels). A 1×1 conv + ReLU mixes it back to 512 channels. Every decoder location therefore sees a summary of the whole image (scene, lighting, overall palette), which is meant to keep colors consistent across the frame. This adds 0.6M parameters (24.7M in total).

## Discriminator

We use the standard 70×70 PatchGAN. The input is L concatenated with ab (3 channels). It goes through 4×4 convolutions with 64, 128, 256 and 512 filters (strides 2, 2, 2, 1), with BatchNorm everywhere except the first layer and LeakyReLU 0.2. A final convolution produces a 30×30 map of logits, and each logit classifies one 70×70 patch as real or generated. Because the discriminator sees L as well, it judges whether the colors fit the input, not only whether they look plausible.

## Losses

The generator minimizes

  L_G = L_cGAN + λ_L1 · L_L1 + λ_perc · L_perc + λ_cf · L_cf

- **L_cGAN**: binary cross-entropy on the PatchGAN logits, with generated pairs labeled real. The discriminator loss is the average of its real and fake terms, which halves it relative to the generator, as in Pix2Pix.
- **L_L1** (λ = 100): mean absolute error between predicted and true ab. It sets the overall layout and average color.
- **L_perc** (B7), following Johnson et al. (2016): L1 distance between VGG16 (Simonyan and Zisserman, 2015) features at relu1_2, relu2_2, relu3_3 and relu4_3, summed over the four layers. The VGG16 is frozen and ImageNet-pretrained. Both images are rendered to RGB from the same input L (predicted vs. true ab) and ImageNet-normalized. Unlike L1, this loss compares textures and structures, so it does not reward averaging several plausible colors into a single brownish one.
- **L_cf** (B9): 1 − CF/100, as in DDColor (Kang et al., 2023). CF is the colorfulness of Hasler and Süsstrunk (2003) of the predicted RGB image (std + 0.3·mean of the rg and yb opponent channels). Minimizing it pushes the output toward stronger color. We add a small ε inside the mean's square root so that the gradient stays finite for gray outputs.

**Choosing the weights.** Instead of guessing λ_perc and λ_cf, we measured the norm of each term's gradient with respect to the generator output on 16 validation faces. Per unit weight, the norms were 0.069 for 100·L1, 0.050 for L_perc and 0.003 for L_cf. We set λ_perc = 0.5 (about 35% of the L1 gradient) and λ_cf = 3 (about 13%). That is enough to change the result, but neither term dominates the reconstruction loss. DDColor warns that a strong colorfulness term causes red artifacts.

## Training

| Setting | Value |
|---|---|
| Data | 18,000 FFHQ faces at 256×256, random horizontal flip |
| Inputs | simulated 1800s plate: random film sensitivity + random damage (see Data) |
| Optimizer | Adam, lr 2·10⁻⁴ (constant), β = (0.5, 0.999), for both G and D |
| Batch size | 16 (1,125 steps per epoch) |
| Epochs | 20 for every ablation row; 30 for the final model |
| Initialization | N(0, 0.02) for all non-pretrained conv layers; BatchNorm weights N(1, 0.02) |
| Checkpointing | full state (G, D, both optimizers, step) every 500 steps and every epoch; runs resume automatically |

**L1 warm-up (B6).** For the first three epochs only the generator is trained, with L1 alone. The discriminator, perceptual and colorfulness terms all switch on together at epoch 4. The idea is to give the generator a sensible starting point before adversarial training. The generator weights at the end of the warm-up are saved, so that a run can be restarted from there if the GAN becomes unstable. That never happened.

**Two-stage training (B10).** We first train on 18,000 colorful COCO images (see Data) for four epochs (two of L1 warm-up), using the same film simulation and damage. We then train on FFHQ for 16 epochs, starting from the COCO generator and a freshly initialized discriminator, with a one-epoch L1 warm-up. The total budget stays at 20 epochs, so the run is comparable to the other rows.

**Final model (B11).** The final model uses the configuration of the best finished candidate at the time: ResNet-34 encoder + L1 warm-up + perceptual loss. It continues from that run's epoch-20 checkpoint (generator, discriminator and optimizer states) to epoch 30.

**Compute.** All training ran on free NVIDIA T4 GPUs: Google Colab and Kaggle. Steps took 0.6 s without the VGG loss and 0.9 s with it, so each 20-epoch run took about 4–6 hours. The free GPU quotas forced us to run experiments on several accounts in parallel. Colab disconnected several times, and every interrupted run was resumed from its last checkpoint.

## Full-resolution inference

The real scans are much larger than 256×256. Color carries far less detail than lightness, so we predict ab at 256×256 and upsample it bicubically to the scan's resolution. We then combine it with the scan's own full-resolution L. The output keeps every detail of the original plate (`infer.py`). In a self-test, predicting the true ab at 256 px and upsampling it rebuilds a 4× larger image at over 30 dB PSNR.
