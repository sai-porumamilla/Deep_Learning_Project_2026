"""B10: colorful COCO at 256x256 for stage-1 training (then fine-tune on FFHQ with train.py --init).

Reads the official COCO zip straight from disk (no unzip), center-crops to a square, resizes to 256,
and keeps only colorful images (CF >= --min-cf, which drops COCO's grayscale / near-gray photos).
Output has the PortraitDataset layout, so train.py takes it as --data:
    <out>/images/000000.png ...   <out>/train.txt, val.txt

    wget -q http://images.cocodataset.org/zips/test2017.zip   (6.2 GB, 40k images)
    python data/prepare_coco.py --zip test2017.zip --out /tmp/coco256

Self-check (no download): python data/prepare_coco.py --selftest
"""
import argparse
import io
import zipfile
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from losses.colorfulness import colorfulness

SIZE = 256


def square(img):
    w, h = img.size
    s = min(w, h)
    return img.crop(((w - s) // 2, (h - s) // 2, (w - s) // 2 + s, (h - s) // 2 + s)).resize((SIZE, SIZE), Image.LANCZOS)


def cf(img):
    rgb = torch.from_numpy(np.asarray(img, dtype=np.float32) / 255).permute(2, 0, 1)[None]
    return colorfulness(rgb).item()


def prepare(zip_path, out, n, n_val, min_cf):
    out = Path(out)
    (out / "images").mkdir(parents=True, exist_ok=True)
    names = []
    with zipfile.ZipFile(zip_path) as z:
        for member in sorted(m for m in z.namelist() if m.lower().endswith(".jpg")):
            img = square(Image.open(io.BytesIO(z.read(member))).convert("RGB"))
            if cf(img) < min_cf:
                continue
            name = f"{len(names):06d}.png"
            img.save(out / "images" / name)
            names.append(name)
            if len(names) == n + n_val:
                break
    (out / "val.txt").write_text("\n".join(names[:n_val]) + "\n")
    (out / "train.txt").write_text("\n".join(names[n_val:]) + "\n")
    print(f"{len(names) - n_val} train + {n_val} val colorful images (CF >= {min_cf}) -> {out}")
    return names


def selftest(tmp="/tmp/prepare_coco_selftest"):
    tmp = Path(tmp)
    tmp.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)
    with zipfile.ZipFile(tmp / "fake.zip", "w") as z:
        for i, colorful in enumerate([True, False, True, True]):
            a = rng.integers(0, 255, (300, 400, 3), dtype=np.uint8)
            if not colorful:
                a[:] = a[..., :1]  # gray
            buf = io.BytesIO()
            Image.fromarray(a).save(buf, "JPEG")
            z.writestr(f"test2017/{i:03d}.jpg", buf.getvalue())
    names = prepare(tmp / "fake.zip", tmp / "out", n=2, n_val=1, min_cf=20)
    assert len(names) == 3, names  # the gray image is skipped
    assert Image.open(tmp / "out" / "images" / names[0]).size == (SIZE, SIZE)
    assert (tmp / "out" / "train.txt").read_text().split() == names[1:]
    print("ok: square crop, 256px, gray images filtered, train/val split")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--zip", help="COCO image zip, e.g. test2017.zip")
    p.add_argument("--out", default="datasets/coco256")
    p.add_argument("--n", type=int, default=18000, help="training images (same count as FFHQ train)")
    p.add_argument("--n-val", type=int, default=200)
    p.add_argument("--min-cf", type=float, default=20, help="Hasler-Suesstrunk CF; 15 = 'slightly colorful'")
    p.add_argument("--selftest", action="store_true")
    a = p.parse_args()
    if a.selftest:
        return selftest()
    prepare(a.zip, a.out, a.n, a.n_val, a.min_cf)


if __name__ == "__main__":
    main()
