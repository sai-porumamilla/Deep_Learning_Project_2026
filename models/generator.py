"""B1: Pix2Pix U-Net generator (Isola et al., CVPR 2017), 256x256.

Input:  L  [B, 1, 256, 256] in [-1, 1]
Output: ab [B, 2, 256, 256] in [-1, 1] (tanh)

Encoder: 8 stride-2 conv blocks, 256 -> 1 pixel (64 -> 512 filters).
Decoder: 8 transposed-conv blocks back to 256, each concatenated with the
matching encoder output (skip connections). Dropout 0.5 in the first 3.

B5/B8: ResUNet below (pretrained ResNet-34 encoder, optional global fusion).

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


class ResUNet(nn.Module):
    """B5/B8: U-Net with an ImageNet-pretrained ResNet-34 encoder (+ optional global fusion).

    Encoder (torchvision resnet34, first conv summed to 1 channel):
        stem 128x128x64 | layer1 64x64x64 | layer2 32x32x128 | layer3 16x16x256 | layer4 8x8x512
    Fusion (Iizuka et al. 2016): global avg pool -> FC -> 256-d scene vector, tiled over the 8x8
        bottleneck, concatenated (768 ch) and mixed back to 512 by a 1x1 conv.
    Decoder: upsample x2 + 2 convs per block, concatenated with the matching encoder skip;
        dropout 0.5 in the first 3 blocks (Pix2Pix); 1x1 conv + tanh -> ab.
    """

    def __init__(self, fusion=False, pretrained=True):
        super().__init__()
        from torchvision.models import ResNet34_Weights, resnet34

        r = resnet34(weights=ResNet34_Weights.IMAGENET1K_V1 if pretrained else None)
        conv1 = nn.Conv2d(1, 64, 7, 2, 3, bias=False)
        conv1.weight.data = r.conv1.weight.data.sum(1, keepdim=True)  # gray = R + G + B
        self.stem = nn.Sequential(conv1, r.bn1, r.relu)
        self.pool = r.maxpool
        self.layers = nn.ModuleList([r.layer1, r.layer2, r.layer3, r.layer4])

        self.fusion = fusion
        if fusion:
            self.global_fc = nn.Sequential(nn.Linear(512, 256), nn.ReLU(inplace=True))
            self.fuse = nn.Sequential(nn.Conv2d(512 + 256, 512, 1), nn.ReLU(inplace=True))

        def block(cin, cout, dropout):
            layers = [nn.Upsample(scale_factor=2, mode="nearest"),
                      nn.Conv2d(cin, cout, 3, 1, 1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True),
                      nn.Conv2d(cout, cout, 3, 1, 1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True)]
            if dropout:
                layers.append(nn.Dropout(0.5))
            return nn.Sequential(*layers)

        self.ups = nn.ModuleList([
            block(512, 256, True),          # 16, then concat layer3 -> 512
            block(512, 128, True),          # 32, concat layer2 -> 256
            block(256, 64, True),           # 64, concat layer1 -> 128
            block(128, 64, False),          # 128, concat stem -> 128
            block(128, 32, False),          # 256
        ])
        self.final = nn.Conv2d(32, 2, 1)
        new = [self.ups, self.final] + ([self.global_fc, self.fuse] if fusion else [])
        for m in new:  # pretrained encoder keeps its ImageNet weights
            m.apply(init_weights)

    def forward(self, x):
        x = self.stem(x)
        skips = [x]
        x = self.pool(x)
        for layer in self.layers:
            x = layer(x)
            skips.append(x)
        x = skips.pop()  # 8x8x512 bottleneck
        if self.fusion:
            g = self.global_fc(x.mean((2, 3)))[:, :, None, None].expand(-1, -1, *x.shape[2:])
            x = self.fuse(torch.cat([x, g], 1))
        for u in self.ups[:-1]:
            x = torch.cat([u(x), skips.pop()], 1)
        return torch.tanh(self.final(self.ups[-1](x)))


def build_generator(args, pretrained=True):
    """Generator from train.py args (dict). Old runs have no 'generator' key -> Pix2Pix U-Net."""
    if args.get("generator", "unet") == "resnet":
        return ResUNet(fusion=args.get("fusion", False), pretrained=pretrained)
    G = UNetGenerator()
    G.apply(init_weights)
    return G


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
    for args in ({}, {"generator": "resnet"}, {"generator": "resnet", "fusion": True}):
        G = build_generator(args, pretrained=False)
        out = G(torch.randn(2, 1, 256, 256))
        assert out.shape == (2, 2, 256, 256), out.shape
        assert out.abs().max() <= 1
        n = sum(p.numel() for p in G.parameters())
        print(f"ok: {args or 'unet'} -> {tuple(out.shape)}, {n / 1e6:.1f}M parameters")