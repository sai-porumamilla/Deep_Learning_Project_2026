"""B2: 70x70 PatchGAN discriminator (Pix2Pix).

Input:  L and ab concatenated [B, 3, 256, 256] (conditional: it sees the input too)
Output: logits [B, 1, 30, 30]; each value scores one 70x70 patch as real or fake.

Self-check:  python -m models.discriminator
"""
import torch
import torch.nn as nn


class PatchDiscriminator(nn.Module):
    def __init__(self, in_ch=3, nf=64):
        super().__init__()

        def block(cin, cout, stride, norm=True):
            layers = [nn.Conv2d(cin, cout, 4, stride, 1, bias=not norm)]
            if norm:
                layers.append(nn.BatchNorm2d(cout))
            layers.append(nn.LeakyReLU(0.2, inplace=True))
            return layers

        self.net = nn.Sequential(
            *block(in_ch, nf, 2, norm=False),  # 128
            *block(nf, nf * 2, 2),             # 64
            *block(nf * 2, nf * 4, 2),         # 32
            *block(nf * 4, nf * 8, 1),         # 31
            nn.Conv2d(nf * 8, 1, 4, 1, 1),     # 30  (raw logits; the loss applies the sigmoid)
        )

    def forward(self, L, ab):
        return self.net(torch.cat([L, ab], dim=1))


if __name__ == "__main__":
    from models.generator import init_weights

    D = PatchDiscriminator()
    D.apply(init_weights)
    out = D(torch.randn(2, 1, 256, 256), torch.randn(2, 2, 256, 256))
    assert out.shape == (2, 1, 30, 30), out.shape
    n = sum(p.numel() for p in D.parameters())
    print(f"ok: discriminator output {tuple(out.shape)}, {n / 1e6:.1f}M parameters")