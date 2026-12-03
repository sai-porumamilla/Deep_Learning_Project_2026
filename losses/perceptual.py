"""B7: VGG-16 perceptual loss (Johnson et al. 2016): L1 between ImageNet features of the
colorized and the true RGB image at relu1_2, relu2_2, relu3_3, relu4_3."""
import torch
import torch.nn as nn
import torch.nn.functional as F


class PerceptualLoss(nn.Module):
    def __init__(self):
        super().__init__()
        from torchvision.models import VGG16_Weights, vgg16

        f = vgg16(weights=VGG16_Weights.IMAGENET1K_V1).features[:23].eval()
        self.slices = nn.ModuleList([f[:4], f[4:9], f[9:16], f[16:23]])
        for p in self.parameters():
            p.requires_grad_(False)
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406])[None, :, None, None])
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225])[None, :, None, None])

    def train(self, mode=True):  # frozen: always eval
        return super().train(False)

    def forward(self, fake_rgb, real_rgb):
        x, y = (fake_rgb - self.mean) / self.std, (real_rgb - self.mean) / self.std
        loss = 0
        for s in self.slices:
            x, y = s(x), s(y)
            loss = loss + F.l1_loss(x, y)
        return loss
