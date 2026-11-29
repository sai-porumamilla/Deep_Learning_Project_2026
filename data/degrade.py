"""A4: make a simulated plate (from data/film.py) look like a damaged 1800s photo.

Every call applies a random subset of effects with random strength, in roughly
the order they happen in reality:

    optics   blur (soft lenses, long exposures, subject movement)
    plate    vignette, faded contrast and lifted blacks, stains / foxing
    surface  noise and grain, scratches, dust spots
    scanning JPEG compression

All effects are procedural (no texture files needed). Recipe adapted from
Bringing Old Photos Back to Life (Wan et al., CVPR 2020).

Usage with the dataset:
    from data.degrade import degrade, blur_only
    PortraitDataset(root, "train", film="random", degrade=degrade)   # baseline_degraded
    PortraitDataset(root, "train", film=None, degrade=blur_only)     # baseline_blur
    # weaker damage: functools.partial(degrade, strength=0.5)

Self-check (also writes samples/degrade_check.png):
    python -m data.degrade <dataset_root>
"""
import io
import math

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

# torch RNG (not numpy) so DataLoader workers get different random damage


def _u(lo, hi):
    return lo + (hi - lo) * torch.rand(1).item()


def _p(prob):
    return torch.rand(1).item() < prob


def _grid(h, w):
    ys = torch.arange(h, dtype=torch.float32)
    xs = torch.arange(w, dtype=torch.float32)
    return torch.meshgrid(ys, xs, indexing="ij")


# ---- individual effects; each takes and returns gray [1, H, W] ----


def blur(img, sigma):
    """Separable Gaussian blur."""
    r = max(1, int(math.ceil(3 * sigma)))
    x = torch.arange(-r, r + 1, dtype=img.dtype)
    k = torch.exp(-(x**2) / (2 * sigma**2))
    k = k / k.sum()
    out = img.unsqueeze(0)
    out = F.conv2d(F.pad(out, (r, r, 0, 0), mode="reflect"), k.view(1, 1, 1, -1))
    out = F.conv2d(F.pad(out, (0, 0, r, r), mode="reflect"), k.view(1, 1, -1, 1))
    return out.squeeze(0)


def vignette(img, strength):
    """Darker corners."""
    _, h, w = img.shape
    y = torch.linspace(-1, 1, h).view(-1, 1)
    x = torch.linspace(-1, 1, w).view(1, -1)
    r2 = (x**2 + y**2) / 2  # 0 at center, 1 in the corners
    return img * (1 - strength * r2)


def fade(img, contrast, black, white):
    """Lower contrast, lifted blacks and dimmed whites, like a faded print."""
    m = img.mean()
    img = (m + (img - m) * contrast).clamp(0, 1)
    return black + img * (white - black)


def _lowfreq(h, w, cells):
    """Smooth random field [1, H, W]."""
    n = torch.randn(1, 1, cells, cells)
    return F.interpolate(n, size=(h, w), mode="bicubic", align_corners=False)[0]


def stains(img, amount):
    """Sparse dark blotches (foxing, water stains)."""
    _, h, w = img.shape
    n = _lowfreq(h, w, cells=int(_u(3, 10)))
    n = (n - n.mean()) / n.std().clamp_min(1e-6)
    blob = torch.sigmoid((n - 1.5) * 4)  # only the highest peaks become stains
    return img * (1 - amount * blob)


def noise(img, sigma, grain=0.0):
    """Gaussian noise; grain > 0 makes it clumpy like film grain."""
    n = torch.randn_like(img)
    if grain > 0.2:
        n = blur(n, grain)
        n = n / n.std().clamp_min(1e-6)
    return img + sigma * n


def scratches(img, count):
    """Thin straight scratches, mostly bright (emulsion scraped off)."""
    _, h, w = img.shape
    yy, xx = _grid(h, w)
    out = img.clone()
    for _ in range(count):
        x0, y0 = _u(0, w), _u(0, h)
        angle = _u(0, math.pi)
        length = _u(0.2, 1.0) * max(h, w)
        dx, dy = length * math.cos(angle), length * math.sin(angle)
        # distance from every pixel to the segment
        t = (((xx - x0) * dx + (yy - y0) * dy) / (dx * dx + dy * dy)).clamp(0, 1)
        d = torch.hypot(xx - (x0 + t * dx), yy - (y0 + t * dy))
        mask = (1 - d / _u(0.3, 1.2)).clamp(0, 1) * _u(0.4, 1.0)
        value = 1.0 if _p(0.7) else 0.0
        out = out * (1 - mask) + value * mask
    return out


def dust(img, count):
    """Small bright or dark spots."""
    _, h, w = img.shape
    yy, xx = _grid(h, w)
    out = img.clone()
    for _ in range(count):
        cx, cy, r = _u(0, w), _u(0, h), _u(0.5, 2.5)
        d = torch.hypot(xx - cx, yy - cy)
        mask = (1 - (d - r).clamp_min(0)).clamp(0, 1) * _u(0.5, 1.0)  # 1 inside, 1px soft edge
        value = 1.0 if _p(0.5) else 0.0
        out = out * (1 - mask) + value * mask
    return out


def jpeg(img, quality):
    """Round-trip through JPEG at the given quality."""
    arr = (img[0].detach().cpu().clamp(0, 1).numpy() * 255).round().astype(np.uint8)
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format="JPEG", quality=int(quality))
    buf.seek(0)
    arr = np.asarray(Image.open(buf), dtype=np.float32) / 255
    return torch.from_numpy(arr).unsqueeze(0).to(img)


# ---- what the dataset uses ----


def degrade(gray, strength=1.0):
    """Gray [1, H, W] in [0, 1] -> randomly damaged gray [1, H, W] in [0, 1].

    strength scales how harsh the damage is (1.0 = default, 0 = almost none).
    """
    s = strength
    x = gray.float()
    if _p(0.7):
        x = blur(x, _u(0.3, 1.0 + 1.5 * s))
    if _p(0.6):
        x = vignette(x, _u(0.1, 0.5) * s)
    if _p(0.8):
        x = fade(x, contrast=1 - _u(0, 0.4) * s, black=_u(0, 0.15) * s, white=1 - _u(0, 0.15) * s)
    if _p(0.3):
        x = stains(x, _u(0.1, 0.4) * s)
    if _p(0.7):
        x = noise(x, _u(0.005, 0.04) * s, grain=_u(0, 1.0))
    if _p(0.4):
        x = scratches(x, int(_u(1, 6)))
    if _p(0.5):
        x = dust(x, int(_u(5, 40)))
    x = x.clamp(0, 1)
    if _p(0.5):
        x = jpeg(x, _u(40, 90))
    return x.clamp(0, 1).to(gray.dtype)


def blur_only(gray):
    """Augmentation for the baseline_blur experiment (replicates the Smithsonian pix2pix project)."""
    if _p(0.8):
        return blur(gray.float(), _u(0.3, 2.0)).clamp(0, 1).to(gray.dtype)
    return gray


if __name__ == "__main__":
    import sys
    from pathlib import Path

    from data.dataset import PortraitDataset, load_rgb
    from data.film import film_gray

    root = Path(sys.argv[1])
    names = (root / "val.txt").read_text().split()[:4]
    torch.manual_seed(0)
    g = film_gray(load_rgb(root / "images" / names[0]), "blue")

    # 1. full pipeline: shape, dtype, range, and it actually changes the image
    for _ in range(20):
        d = degrade(g)
        assert d.shape == g.shape and d.dtype == g.dtype, (d.shape, d.dtype)
        assert d.min() >= 0 and d.max() <= 1, (d.min(), d.max())
    assert not torch.equal(degrade(g), g)

    # 2. every effect on its own
    effects = {
        "blur": lambda x: blur(x, 1.5),
        "vignette": lambda x: vignette(x, 0.4),
        "fade": lambda x: fade(x, 0.7, 0.1, 0.9),
        "stains": lambda x: stains(x, 0.3),
        "noise": lambda x: noise(x, 0.03, 0.5),
        "scratches": lambda x: scratches(x, 3),
        "dust": lambda x: dust(x, 20),
        "jpeg": lambda x: jpeg(x, 50),
        "blur_only": blur_only,
    }
    for name, f in effects.items():
        assert f(g).shape == g.shape, name

    # 3. works inside the dataset
    ds = PortraitDataset(root, "val", flip=False, film="random", degrade=degrade)
    item = ds[0]
    assert item["L"].shape == (1, 256, 256) and item["L"].abs().max() <= 1

    # 4. visual check: columns = color | blue plate | 3 random degradations
    rows = []
    for n in names:
        rgb = load_rgb(root / "images" / n)
        p = film_gray(rgb, "blue")
        cols = [rgb, p.expand(3, -1, -1)] + [degrade(p).expand(3, -1, -1) for _ in range(3)]
        rows.append(torch.cat(cols, dim=-1))
    grid = torch.cat(rows, dim=-2).permute(1, 2, 0).numpy()
    out = Path("samples/degrade_check.png")
    out.parent.mkdir(exist_ok=True)
    Image.fromarray((grid * 255).round().astype(np.uint8)).save(out)

    print(f"ok: degrade shapes/ranges, all {len(effects)} effects, dataset integration -> {out}")
