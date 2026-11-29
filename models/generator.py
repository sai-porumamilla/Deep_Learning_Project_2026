"""B1: Pix2Pix U-Net generator (Isola et al., CVPR 2017), 256x256.

Input:  L  [B, 1, 256, 256] in [-1, 1]
Output: ab [B, 2, 256, 256] in [-1, 1] (tanh)

Encoder: 8 stride-2 conv blocks, 256 -> 1 pixel (64 -> 512 filters).
Decoder: 8 transposed-conv blocks back to 256, each concatenated with the
matching encoder output (skip connections). Dropout 0.5 in the first 3.

Self-check:  python -m models.generator
"""
import torch
import torch.nn as nn


def down(cin, cout, norm=True):
    layers = [nn.Conv2d(cin, cout, 4, 2, 1, bias=not norm)]
    if norm:
        layers.append(nn.BatchNorm2d(cout))
    layers.append(nn.LeakyReLU(0.2, inplace=True))
    return nn.Sequential(*layers)


def up(cin, cout, dropout=False):
    layers = [nn.ConvTranspose2d(cin, cout, 4, 2, 1, bias=False), nn.BatchNorm2d(cout)]
    if dropout:
        layers.append(nn.Dropout(0.5))
    layers.append(nn.ReLU(inplace=True))
    return nn.Sequential(*layers)


class UNetGenerator(nn.Module):
    def __init__(self, in_ch=1, out_ch=2, nf=64):
        super().__init__()
        self.downs = nn.ModuleList([
            down(in_ch, nf, norm=False),  # 128
            down(nf, nf * 2),             # 64
            down(nf * 2, nf * 4),         # 32
            down(nf * 4, nf * 8),         # 16
            down(nf * 8, nf * 8),         # 8
            down(nf * 8, nf * 8),         # 4
            down(nf * 8, nf * 8),         # 2
            down(nf * 8, nf * 8, norm=False),  # 1 (bottleneck; no BatchNorm on a 1x1 map)
        ])
        self.ups = nn.ModuleList([
            up(nf * 8, nf * 8, dropout=True),       # 2,   then concat -> 1024 channels
            up(nf * 16, nf * 8, dropout=True),      # 4
            up(nf * 16, nf * 8, dropout=True),      # 8
            up(nf * 16, nf * 8),                    # 16
            up(nf * 16, nf * 4),                    # 32
            up(nf * 8, nf * 2),                     # 64
            up(nf * 4, nf),                         # 128
        ])
        self.final = nn.ConvTranspose2d(nf * 2, out_ch, 4, 2, 1)  # 256

    def forward(self, x):
        skips = []
        for d in self.downs:
            x = d(x)
            skips.append(x)
        x = skips.pop()  # bottleneck
        for u in self.ups:
            x = torch.cat([u(x), skips.pop()], dim=1)
        return torch.tanh(self.final(x))


def init_weights(m):
    """Pix2Pix init: conv weights ~ N(0, 0.02); BatchNorm weights ~ N(1, 0.02), bias 0."""
    if isinstance(m, (nn.Conv2d, nn.ConvTranspose2d)):
        nn.init.normal_(m.weight, 0.0, 0.02)
        if m.bias is not None:
            nn.init.zeros_(m.bias)
    elif isinstance(m, nn.BatchNorm2d):
        nn.init.normal_(m.weight, 1.0, 0.02)
        nn.init.zeros_(m.bias)


if __name__ == "__main__":
    G = UNetGenerator()
    G.apply(init_weights)
    out = G(torch.randn(2, 1, 256, 256))
    assert out.shape == (2, 2, 256, 256), out.shape
    assert out.abs().max() <= 1
    n = sum(p.numel() for p in G.parameters())
    print(f"ok: generator output {tuple(out.shape)}, {n / 1e6:.1f}M parameters")