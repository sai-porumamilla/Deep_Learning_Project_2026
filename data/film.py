"""A3: simulate the color sensitivity of 19th-century photographic plates.

Early plates did not see color the way the human eye (or a standard grayscale
conversion) does:

    blue   ~1839-1873  daguerreotype, wet collodion, tintype.
                       Sensitive almost only to blue (and UV): red lips and
                       cheeks come out dark, blue eyes and skies come out pale.
    ortho  ~1873-1906  orthochromatic plates. Blue + green, still nearly
                       blind to red.

Era guidance follows Time-Travel Rephotography (Luo et al., 2021). The weights
below are starting points: tune them by comparing samples/film_check.png with
real daguerreotypes.

The weighting is applied in *linear* light (the physical amount of light hitting
the plate), not on gamma-encoded sRGB values.

Usage:
    gray = film_gray(rgb, "blue")   # rgb [(B,) 3, H, W] in [0, 1] -> gray [(B,) 1, H, W] in [0, 1]
    gray = random_film(rgb)         # random mode + weight jitter, for training

Self-check (also writes samples/film_check.png):
    python -m data.film <dataset_root>
"""
import torch

# (R, G, B) sensitivity weights in linear light; normalized to sum to 1 when used.
WEIGHTS = {
    "standard": (0.2126, 0.7152, 0.0722),  # human-eye luminance (Rec. 709) = the Y used by Lab
    "ortho": (0.05, 0.40, 0.55),
        "blue": (0.03, 0.12, 0.85),  # less red than ortho: blue plates were blind to red AND green,
}
MODES = tuple(WEIGHTS)


def srgb_to_linear(x):
    x = x.clamp(0, 1)
    return torch.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4)


def linear_to_srgb(x):
    x = x.clamp(0, 1)
    return torch.where(x <= 0.0031308, x * 12.92, 1.055 * x ** (1 / 2.4) - 0.055)


def _weighted_sum(lin, weights):
    w = torch.as_tensor(weights, dtype=lin.dtype, device=lin.device)
    w = w / w.sum()
    return (lin * w.view(3, 1, 1)).sum(dim=-3, keepdim=True)


def film_gray(rgb, mode="blue", weights=None, normalize_exposure=True):
    """RGB [(B,) 3, H, W] in [0, 1] -> simulated plate gray [(B,) 1, H, W] in [0, 1] (sRGB-encoded).

    mode: one of MODES. weights: optional (R, G, B) tuple that overrides mode.
    normalize_exposure: scale each image so its mean brightness matches the
        standard grayscale version. A blue-sensitive plate makes skin much darker
        overall; photographers compensated with longer exposures, so we keep the
        overall brightness and only change the *relative* tones.
    """
    if weights is None:
        if mode not in WEIGHTS:
            raise ValueError(f"mode must be one of {MODES}, got {mode!r}")
        weights = WEIGHTS[mode]
    lin = srgb_to_linear(rgb)
    gray = _weighted_sum(lin, weights)
    if normalize_exposure:
        ref = _weighted_sum(lin, WEIGHTS["standard"])
        dims = (-3, -2, -1)
        scale = ref.mean(dim=dims, keepdim=True) / gray.mean(dim=dims, keepdim=True).clamp_min(1e-6)
        gray = gray * scale
    return linear_to_srgb(gray)


def random_film(rgb, probs=(("blue", 0.6), ("ortho", 0.4)), jitter=0.05):
    """Training augmentation: pick a plate type at random and jitter its weights.

    Real plates varied with chemistry and exposure, so small random changes to the
    weights help the model generalize to real 1800s photos.
    """
    modes, p = zip(*probs)
    mode = modes[torch.multinomial(torch.tensor(p, dtype=torch.float), 1).item()]
    w = torch.tensor(WEIGHTS[mode]) + jitter * torch.randn(3)
    return film_gray(rgb, weights=w.clamp_min(0.0).tolist())


if __name__ == "__main__":
    import sys
    from pathlib import Path

    import numpy as np
    from PIL import Image

    from data.dataset import gray_to_L, load_rgb, rgb_to_lab

    # 1. "standard" must reproduce the Lab L channel the dataset already uses
    root = Path(sys.argv[1])
    names = (root / "val.txt").read_text().split()[:4]
    rgbs = torch.stack([load_rgb(root / "images" / n) for n in names])
    L_ref, _ = rgb_to_lab(rgbs)
    L_std = gray_to_L(film_gray(rgbs, "standard", normalize_exposure=False))
    err = (L_std - L_ref).abs().max().item()
    assert err < 0.01, f"standard mode should match Lab L, max error {err:.4f}"

    # 2. blue plates darken red relative to blue
    patch = torch.zeros(3, 8, 16)
    patch[0, :, :8] = 0.8  # red half
    patch[2, :, 8:] = 0.8  # blue half

    def red_vs_blue(mode):
        g = film_gray(patch, mode)
        return (g[..., :8].mean() / g[..., 8:].mean()).item()

    assert red_vs_blue("blue") < red_vs_blue("ortho") < red_vs_blue("standard"), "red should darken: standard > ortho > blue"

    # 3. shapes and ranges, single and batched
    for x in (rgbs[0], rgbs):
        for m in MODES:
            g = film_gray(x, m)
            assert g.shape == (*x.shape[:-3], 1, *x.shape[-2:]) and g.min() >= 0 and g.max() <= 1
        g = random_film(x)
        assert g.shape == (*x.shape[:-3], 1, *x.shape[-2:])

    # 4. visual check: columns = color | standard | ortho | blue
    rows = [torch.cat([rgb] + [film_gray(rgb, m).expand(3, -1, -1) for m in MODES], dim=-1) for rgb in rgbs]
    grid = torch.cat(rows, dim=-2).permute(1, 2, 0).numpy()
    out = Path("samples/film_check.png")
    out.parent.mkdir(exist_ok=True)
    Image.fromarray((grid * 255).round().astype(np.uint8)).save(out)

    print(f"ok: standard matches Lab L (max error {err:.5f}), red darkens under blue/ortho, shapes ok -> {out}")
