"""Fixed sample set (Data Contract): 5 degraded FFHQ test faces + 5 real daguerreotypes.
Every experiment is run on exactly these inputs, so outputs compare across experiments.

Build once (inputs are committed in samples/fixed/, so nobody needs to rebuild):
    python -m data.fixed_set build --ffhq datasets/ffhq256 --real datasets/real

Run a checkpoint on them (writes samples/<name>/grid.png + one PNG per image):
    python -m data.fixed_set run --ckpt $RUNS/baseline_degraded/G_final.pt

samples/fixed/
    inputs/<id>.png   256x256 grayscale model input (FFHQ: film "random" + degrade, seeded)
    truth/<id>.png    true color, FFHQ only (no color exists for daguerreotypes)
    fixed_set.csv     id, source, src, note
"""
import argparse
import csv
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from data.dataset import gray_to_L, lab_to_rgb, load_rgb, rgb_to_lab
from data.degrade import degrade
from data.film import random_film

FIXED = Path(__file__).resolve().parent.parent / "samples" / "fixed"
FFHQ = [  # from test.txt
    ("ffhq_00060", "00060.png", "older Black man, dark background"),
    ("ffhq_00257", "00257.png", "older white woman, white hair"),
    ("ffhq_00507", "00507.png", "East Asian man, smiling"),
    ("ffhq_01310", "01310.png", "woman in white hijab"),
    ("ffhq_01177", "01177.png", "Black girl, colorful clothes"),
]
DAG = [  # idx in datasets/real/metadata.csv
    ("dag_147", "147.png", "young Black man, clean plate"),
    ("dag_170", "170.png", "young girl, light plate"),
    ("dag_194", "194.png", "older woman, lace bonnet"),
    ("dag_141", "141.png", "man with glasses, heavy damage over face"),
    ("dag_283", "283.png", "woman of color, headwrap"),
]


def to_png(x):
    """[C, H, W] in [0, 1] -> PIL image (L for 1 channel, RGB for 3)."""
    a = (x.clamp(0, 1) * 255).round().byte().permute(1, 2, 0).numpy()
    return Image.fromarray(a[..., 0] if a.shape[-1] == 1 else a)


def build(ffhq, real, out=FIXED):
    (out / "inputs").mkdir(parents=True, exist_ok=True)
    (out / "truth").mkdir(exist_ok=True)
    for k, (id_, src, _) in enumerate(FFHQ):
        rgb = load_rgb(Path(ffhq) / "images" / src)
        torch.manual_seed(1000 + k)  # same plate type and damage forever
        to_png(degrade(random_film(rgb))).save(out / "inputs" / f"{id_}.png")
        to_png(rgb).save(out / "truth" / f"{id_}.png")
    for id_, src, _ in DAG:
        Image.open(Path(real) / "images" / src).convert("L").save(out / "inputs" / f"{id_}.png")
    with open(out / "fixed_set.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["id", "source", "src", "note"])
        w.writerows([(i, "ffhq_test", s, n) for i, s, n in FFHQ] + [(i, "loc_daguerreotype", s, n) for i, s, n in DAG])
    print(f"{len(FFHQ) + len(DAG)} inputs -> {out}")


def load(fixed=FIXED):
    """-> (ids, L [10, 1, 256, 256] normalized, truth RGB [10, 3, 256, 256] or None per image)."""
    ids = [r["id"] for r in csv.DictReader(open(fixed / "fixed_set.csv"))]
    gray = torch.stack([torch.from_numpy(np.asarray(Image.open(fixed / "inputs" / f"{i}.png"), dtype=np.float32) / 255)[None]
                        for i in ids])
    truth = [load_rgb(fixed / "truth" / f"{i}.png") if (fixed / "truth" / f"{i}.png").exists() else None for i in ids]
    return ids, gray_to_L(gray), truth


@torch.no_grad()
def run(predict, name, out_root="samples", device="cpu"):
    """Colorize the fixed set with predict(L) -> ab and save samples/<name>/."""
    ids, L, truth = load()
    L = L.to(device)
    rgb_in = lab_to_rgb(L, torch.zeros_like(L).repeat(1, 2, 1, 1)).cpu()
    rgb_out = lab_to_rgb(L, predict(L).clamp(-1, 1)).cpu()
    out = Path(out_root) / name
    out.mkdir(parents=True, exist_ok=True)
    for i, y in zip(ids, rgb_out):
        to_png(y).save(out / f"{i}.png")
    grid(name, out_root)


def grid(name, out_root="samples"):
    """samples/<name>/<id>.png (from run() or an external model) -> samples/<name>/grid.png."""
    ids, L, truth = load()
    rgb_in = lab_to_rgb(L, torch.zeros_like(L).repeat(1, 2, 1, 1))
    out = Path(out_root) / name
    rows = []
    for i, x, t in zip(ids, rgb_in, truth):
        y = load_rgb(out / f"{i}.png")
        if y.shape != x.shape:
            y = torch.nn.functional.interpolate(y[None], size=x.shape[-2:], mode="area")[0]
        rows.append(torch.cat([x, y, t if t is not None else torch.ones_like(x)], dim=-1))  # input | output | truth
    to_png(torch.cat(rows, dim=-2)).save(out / "grid.png")
    print(f"{len(ids)} outputs -> {out}/ (grid.png: input | output | truth, blank = no truth)")


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("--ffhq", default="datasets/ffhq256")
    b.add_argument("--real", default="datasets/real")
    r = sub.add_parser("run")
    r.add_argument("--ckpt", required=True, help="last.pt or G_final.pt from train.py")
    r.add_argument("--name", help="experiment name (default: from the checkpoint)")
    r.add_argument("--out", default="samples")
    g = sub.add_parser("grid", help="build grid.png from outputs already in samples/<name>/ (external models)")
    g.add_argument("--name", required=True)
    g.add_argument("--out", default="samples")
    a = p.parse_args()
    if a.cmd == "build":
        return build(a.ffhq, a.real)
    if a.cmd == "grid":
        return grid(a.name, a.out)
    from eval import load_generator  # reuse eval's checkpoint loading

    device = "cuda" if torch.cuda.is_available() else "cpu"
    predict, name, _ = load_generator(a.ckpt, device)
    run(lambda L: predict(L, None), a.name or name, a.out, device)


if __name__ == "__main__":
    main()
