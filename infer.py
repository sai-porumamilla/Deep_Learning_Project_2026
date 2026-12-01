"""A7: full-resolution colorization of a scan (or a folder of scans).

    python infer.py --ckpt $RUNS/baseline_degraded/G_final.pt --input scan.tif --out colorized/
    python infer.py --ckpt ... --input datasets/real/full/ --out colorized/ --compare

Color carries much less detail than lightness, so the model only has to run at 256x256:
    1. load the scan as grayscale; keep its full-resolution L
    2. resize a copy to 256x256 and predict ab
    3. upsample ab back to the scan's size (bicubic)
    4. combine full-res L + upsampled ab -> RGB
The output keeps every detail of the original scan.

Options:
    --face      crop a square around the face first (same framing as the A5 test set);
                use this for uncropped plates with mats and frames
    --no-stretch  skip the 1st-99th percentile contrast stretch (A5 inputs already have it)
    --compare   also save original | colorized side by side

Self-check (no checkpoint needed): python infer.py --selftest <any color image>
"""
import argparse
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from data.dataset import gray_to_L, lab_to_rgb, load_rgb, rgb_to_lab

SIZE = 256
EXTS = {".png", ".jpg", ".jpeg", ".tif", ".tiff"}


def load_gray(path, face=False, stretch=True):
    """Scan -> gray tensor [1, H, W] in [0, 1] (optionally face-cropped and contrast-stretched)."""
    img = Image.open(path)
    img = img.convert("L") if img.mode not in ("L", "I;16") else img
    g = np.asarray(img, dtype=np.float32)
    g /= 65535 if g.max() > 255 else 255
    if face:
        import cv2  # only needed here

        from data.clean_real import detector, find_crop

        bgr = cv2.cvtColor((g * 255).astype(np.uint8), cv2.COLOR_GRAY2BGR)
        x, y, side, _ = find_crop(detector(Path("datasets/real")), bgr)
        g = g[y : y + side, x : x + side]
    if stretch:
        lo, hi = np.percentile(g, (1, 99))
        g = np.clip((g - lo) / max(hi - lo, 1e-6), 0, 1)
    return torch.from_numpy(g.astype(np.float32))[None]


@torch.no_grad()
def colorize(predict, gray, device="cpu"):
    """gray [1, H, W] in [0, 1] -> RGB [3, H, W] in [0, 1] at full resolution."""
    L = gray_to_L(gray.to(device))[None]                       # [1, 1, H, W] full-res
    # non-square scans are squashed to 256x256 and un-squashed by the upsample;
    # pad to square instead if faces start looking stretched
    small = F.interpolate(L, size=(SIZE, SIZE), mode="area")
    ab = predict(small).clamp(-1, 1)
    ab = F.interpolate(ab, size=L.shape[-2:], mode="bicubic", align_corners=False).clamp(-1, 1)
    return lab_to_rgb(L, ab)[0].cpu()


def save(rgb, path):
    Image.fromarray((rgb.clamp(0, 1) * 255).round().byte().permute(1, 2, 0).numpy()).save(path)


def selftest(path):
    """Oracle check: true ab predicted at 256 + full-res L must rebuild a large image almost exactly."""
    rgb = load_rgb(path)
    big = F.interpolate(rgb[None], scale_factor=4, mode="bicubic", align_corners=False)[0].clamp(0, 1)
    _, ab_true = rgb_to_lab(big)
    oracle = lambda small: F.interpolate(ab_true[None], size=(SIZE, SIZE), mode="area")
    gray = rgb_to_lab(big)[0]  # normalized L -> back to the gray image whose L it is
    gray = lab_to_rgb(gray, torch.zeros_like(ab_true))[:1]
    out = colorize(oracle, gray)
    assert out.shape == big.shape, (out.shape, big.shape)
    psnr = 10 * torch.log10(1 / ((out - big) ** 2).mean()).item()
    assert psnr > 30, f"full-res rebuild PSNR {psnr:.1f} dB, expected > 30"
    print(f"ok: {tuple(big.shape[-2:])} rebuilt from 256px color, PSNR {psnr:.1f} dB")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", help="last.pt / G_final.pt from train.py")
    p.add_argument("--input", help="image file or folder")
    p.add_argument("--out", default="colorized")
    p.add_argument("--face", action="store_true", help="crop around the face first")
    p.add_argument("--no-stretch", action="store_true")
    p.add_argument("--compare", action="store_true", help="also save original | colorized")
    p.add_argument("--selftest", metavar="IMAGE", help="check the full-res pipeline and exit")
    a = p.parse_args()
    if a.selftest:
        return selftest(a.selftest)
    if not (a.ckpt and a.input):
        p.error("--ckpt and --input are required")

    from eval import load_generator  # reuse eval's checkpoint loading

    device = "cuda" if torch.cuda.is_available() else "cpu"
    predict, name, _ = load_generator(a.ckpt, device)
    src = Path(a.input)
    files = sorted(f for f in src.iterdir() if f.suffix.lower() in EXTS) if src.is_dir() else [src]
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    for f in files:
        gray = load_gray(f, face=a.face, stretch=not a.no_stretch)
        rgb = colorize(lambda L: predict(L, None), gray, device)
        save(rgb, out / f"{f.stem}.png")
        if a.compare:
            save(torch.cat([gray.repeat(3, 1, 1), rgb], dim=-1), out / f"{f.stem}_compare.png")
        print(f"{f.name}: {tuple(gray.shape[-2:])} -> {out / (f.stem + '.png')}")


if __name__ == "__main__":
    main()
