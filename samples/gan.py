"""cGAN loss for Pix2Pix: binary cross-entropy on PatchGAN logits."""
import torch
import torch.nn.functional as F


def gan_loss(logits, real: bool):
    """Mean BCE between every patch's logit and the target label (1 = real, 0 = fake)."""
    target = torch.ones_like(logits) if real else torch.zeros_like(logits)
    return F.binary_cross_entropy_with_logits(logits, target)