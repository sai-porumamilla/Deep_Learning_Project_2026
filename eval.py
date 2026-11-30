"""A6: evaluate a generator checkpoint on held-out degraded FFHQ faces.

    python eval.py --ckpt /content/drive/MyDrive/dl_project/runs/baseline_degraded/last.pt \
        --data /content/ffhq256

Metrics (definitions follow DDColor, Kang et al. ICCV 2023):
    FID   realism of the colorized set vs. the real color set (Inception-v3, lower is better)
    CF    colorfulness (Hasler & Suesstrunk 2003), averaged over images; CF_real is the target
    dCF   |CF - CF_real|, lower is better
    PSNR  pixel fidelity in RGB, higher is better (rewards safe, averaged colors)

Protocol, identical for every experiment so ablation rows are comparable:
    - input L: film "random" + full degrade() with a fixed seed, whatever the model was
      trained on (so baseline_blur is also tested on old-looking photos)
    - output image = TRUE L + predicted ab. The metrics then measure color only; the
      damage in the input L would otherwise dominate PSNR and FID equally for all models.

--ckpt also accepts two reference "models" (useful as extra table rows and as a sanity check):
    gray    predicts ab = 0 (no color)      -> CF = 0, dCF = CF_real
    oracle  predicts the true ab            -> FID ~ 0, dCF = 0, PSNR = inf

Results: one row appended to --csv (default eval.csv next to the checkpoint).
"""
import argparse
import csv
import datetime
import json
import math
from pathlib import Path

import torch
from torch.utils.data import DataLoader, Dataset

from data.dataset import PortraitDataset, lab_to_rgb
from data.degrade import degrade
from models.generator import UNetGenerator


class EvalSet(Dataset):
    """Pairs each degraded input L with the clean L and true ab of the same image."""

    def __init__(self, root, split, film, degrade_input):
        self.clean = PortraitDataset(root, split, flip=False)
        self.old = PortraitDataset(root, split, flip=False, film=film,
                                   degrade=degrade if degrade_input else None)

    def __len__(self):
        return len(self.clean)

    def __getitem__(self, i):
        c = self.clean[i]
        return {"L_in": self.old[i]["L"], "L": c["L"], "ab": c["ab"]}


def colorfulness(rgb):
    """Hasler & Suesstrunk colorfulness per image. rgb [B, 3, H, W] in [0, 1] -> [B], 0-255 scale."""
    r, g, b = (rgb * 255).unbind(1)
    rg, yb = r - g, 0.5 * (r + g) - b
    std = (rg.flatten(1).std(1) ** 2 + yb.flatten(1).std(1) ** 2).sqrt()
    mean = (rg.flatten(1).mean(1) ** 2 + yb.flatten(1).mean(1) ** 2).sqrt()
    return std + 0.3 * mean


def psnr(x, y):
    """Per-image PSNR in dB. x, y [B, 3, H, W] in [0, 1] -> [B]."""
    mse = ((x - y) ** 2).flatten(1).mean(1)
    return 10 * torch.log10(1 / mse)


def load_generator(ckpt, device):
    """Returns (predict_fn(L_in, batch) -> ab, experiment name, training args)."""
    if ckpt == "gray":
        return lambda L, b: torch.zeros_like(b["ab"]), "gray", {}
    if ckpt == "oracle":
        return lambda L, b: b["ab"], "oracle", {}

    path = Path(ckpt)
    state = torch.load(path, map_location=device)
    if "G" in state:  # last.pt from train.py: full checkpoint with args
        args, weights = state.get("args", {}), state["G"]
    else:  # G_final.pt: bare state_dict, args.json sits next to it
        args_file = path.parent / "args.json"
        args, weights = (json.loads(args_file.read_text()) if args_file.exists() else {}), state
    # ponytail: Pix2Pix U-Net only; when B5+ add other generators, pick the class from args here
    G = UNetGenerator().to(device)
    G.load_state_dict(weights)
    G.eval()
    return lambda L, b: G(L), args.get("name", path.parent.name), args


@torch.no_grad()
def evaluate(predict, root, split="val", film="random", degrade_input=True, limit=0,
             batch_size=32, workers=2, seed=0, fid=True, device="cpu"):
    ds = EvalSet(root, split, film, degrade_input)
    if limit:
        ds = torch.utils.data.Subset(ds, range(min(limit, len(ds))))
    torch.manual_seed(seed)  # same damage on every image, every run
    loader = DataLoader(ds, batch_size=batch_size, num_workers=workers)

    if fid:
        from torchmetrics.image.fid import FrechetInceptionDistance
        fid_metric = FrechetInceptionDistance(feature=2048, normalize=True).to(device)

    cf, cf_real, ps = [], [], []
    for b in loader:
        b = {k: v.to(device) for k, v in b.items()}
        ab = predict(b["L_in"], b).clamp(-1, 1)
        out, real = lab_to_rgb(b["L"], ab), lab_to_rgb(b["L"], b["ab"])
        cf.append(colorfulness(out))
        cf_real.append(colorfulness(real))
        ps.append(psnr(out, real))
        if fid:
            fid_metric.update(real, real=True)
            fid_metric.update(out, real=False)

    cf, cf_real, ps = torch.cat(cf).mean().item(), torch.cat(cf_real).mean().item(), torch.cat(ps)
    return {
        "n": len(ds),
        "FID": fid_metric.compute().item() if fid else float("nan"),
        "CF": cf,
        "CF_real": cf_real,
        "dCF": abs(cf - cf_real),
        # mean of per-image PSNR; inf only if every image is pixel-perfect
        "PSNR": ps.mean().item() if torch.isfinite(ps).all() else math.inf,
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", required=True, help="last.pt / G_final.pt, or 'gray' / 'oracle'")
    p.add_argument("--data", required=True, help="dataset root (images/ + split files)")
    p.add_argument("--split", default="val")
    p.add_argument("--film", default="random", choices=["none", "random", "blue", "ortho"])
    p.add_argument("--no-degrade", action="store_true", help="evaluate on film-only inputs")
    p.add_argument("--no-fid", action="store_true", help="skip FID (it is the slow part)")
    p.add_argument("--limit", type=int, default=0, help="first N images only (quick tests)")
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--csv", help="results file to append to (default: eval.csv next to ckpt)")
    a = p.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    predict, name, train_args = load_generator(a.ckpt, device)
    res = evaluate(predict, a.data, a.split, None if a.film == "none" else a.film, not a.no_degrade,
                   a.limit, a.batch_size, a.workers, fid=not a.no_fid, device=device)

    row = {"experiment": name, "date": datetime.date.today().isoformat(), "ckpt": a.ckpt,
           "split": a.split, "n": res["n"], "film": a.film, "degrade": not a.no_degrade,
           **{k: round(res[k], 3) for k in ("FID", "CF", "CF_real", "dCF", "PSNR")},
           "train_film": train_args.get("film", ""), "train_degrade": train_args.get("degrade", "")}
    out = Path(a.csv) if a.csv else (Path(a.ckpt).parent / "eval.csv" if Path(a.ckpt).exists() else Path("eval.csv"))
    new = not out.exists()
    with open(out, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(row))
        if new:
            w.writeheader()
        w.writerow(row)
    print(json.dumps(row, indent=2))
    print(f"-> appended to {out}")


if __name__ == "__main__":
    main()
