"""B3: train the Pix2Pix colorization baseline (+ the B5-B9 upgrades, all off by default).

Objective (Pix2Pix):  G* = arg min_G max_D  L_cGAN(G, D) + lambda * L1(G)
    Adam lr 2e-4, betas (0.5, 0.999), lambda = 100, D loss halved.

Upgrades (README Phase 3), each a flag so every ablation row is one command:
    B5 --generator resnet     pretrained ResNet-34 encoder U-Net
    B6 --l1-warmup-epochs N   G alone with L1 for the first N epochs (saves G_warmup.pt)
    B7 --lambda-perc W        + W * VGG perceptual loss
    B8 --fusion               global fusion layer at the bottleneck
    B9 --lambda-cf W          + W * colorfulness loss
    B10 --init G.pt           start G from a stage-1 run (colorful COCO, data/prepare_coco.py)

Everything for one experiment goes to <out>/<name>/:
    last.pt      full checkpoint (G, D, optimizers, step), overwritten as training goes
    G_final.pt   generator weights at the end
    samples/     step_XXXXXX.png grids: rows = images, columns = input | output | ground truth
    log.csv      losses over time
    args.json    the settings used

Re-running the same command resumes from last.pt automatically (Colab disconnects).

Quick local test on the Mac (tiny dataset, a few steps):
    python train.py --data datasets/ffhq_small --name smoke --limit 40 --epochs 2 \
        --batch-size 4 --workers 0 --sample-every 10 --log-every 1

Colab (checkpoints on Drive):
    python train.py --data /content/ffhq256 --out /content/drive/MyDrive/dl_project/runs \
        --name baseline_degraded --film random --degrade full --epochs 20
"""
import argparse
import csv
import json
import os
import time
from functools import partial
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset
from torchvision.utils import save_image

from data.dataset import PortraitDataset, lab_to_rgb
from data.degrade import blur_only, degrade
from losses.colorfulness import colorfulness_loss
from losses.gan import gan_loss
from losses.perceptual import PerceptualLoss
from models.discriminator import PatchDiscriminator
from models.generator import build_generator, init_weights


def get_args():
    p = argparse.ArgumentParser()
    p.add_argument("--data", required=True, help="dataset root (images/ + split files)")
    p.add_argument("--out", default="runs", help="folder for all experiments")
    p.add_argument("--name", required=True, help="experiment name, e.g. baseline_degraded")
    p.add_argument("--film", default="none", choices=["none", "random", "blue", "ortho"])
    p.add_argument("--degrade", default="none", choices=["none", "full", "blur"])
    p.add_argument("--degrade-strength", type=float, default=1.0)
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--lambda-l1", type=float, default=100.0)
    p.add_argument("--generator", default="unet", choices=["unet", "resnet"], help="B5: resnet = pretrained ResNet-34 encoder")
    p.add_argument("--fusion", action="store_true", help="B8: global fusion layer at the bottleneck (resnet only)")
    p.add_argument("--l1-warmup-epochs", type=int, default=0, help="B6: train G with L1 only for this many epochs")
    p.add_argument("--lambda-perc", type=float, default=0.0, help="B7: VGG perceptual loss weight (0 = off)")
    p.add_argument("--lambda-cf", type=float, default=0.0, help="B9: colorfulness loss weight (0 = off)")
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--limit", type=int, default=0, help="use only the first N training images (quick tests)")
    p.add_argument("--n-samples", type=int, default=8)
    p.add_argument("--sample-every", type=int, default=500, help="steps between sample grids")
    p.add_argument("--save-every", type=int, default=500, help="steps between checkpoints")
    p.add_argument("--log-every", type=int, default=50)
    p.add_argument("--fresh", action="store_true", help="ignore an existing last.pt and start over")
    p.add_argument("--init", help="B10: start G from these weights (G_final.pt / last.pt), e.g. a COCO stage-1 run")
    return p.parse_args()


def get_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def make_dataset(args, split):
    film = None if args.film == "none" else args.film
    deg = {"none": None, "blur": blur_only, "full": partial(degrade, strength=args.degrade_strength)}[args.degrade]
    return PortraitDataset(args.data, split, film=film, degrade=deg)


def fixed_batch(args):
    """Same validation images (and same random damage) every run, so sample grids are comparable."""
    state = torch.get_rng_state()
    torch.manual_seed(1234)
    ds = make_dataset(args, "val")
    items = [ds[i] for i in range(min(args.n_samples, len(ds)))]
    torch.set_rng_state(state)
    return torch.stack([x["L"] for x in items]), torch.stack([x["ab"] for x in items])


@torch.no_grad()
def save_samples(G, L, ab, path):
    G.eval()
    fake = G(L)
    G.train()
    gray = lab_to_rgb(L, torch.zeros_like(ab))
    rows = torch.cat([gray, lab_to_rgb(L, fake), lab_to_rgb(L, ab)], dim=-1)  # input | output | truth
    save_image(rows.cpu(), path, nrow=1)


def save_checkpoint(path, **state):
    tmp = path.with_suffix(".tmp")
    torch.save(state, tmp)
    os.replace(tmp, path)  # atomic: a disconnect mid-save never corrupts last.pt


def main():
    args = get_args()
    device = get_device()
    run = Path(args.out) / args.name
    (run / "samples").mkdir(parents=True, exist_ok=True)
    (run / "args.json").write_text(json.dumps(vars(args), indent=2))

    train_ds = make_dataset(args, "train")
    if args.limit:
        train_ds = Subset(train_ds, range(min(args.limit, len(train_ds))))
    loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        drop_last=True,
        num_workers=args.workers,
        pin_memory=device.type == "cuda",
        persistent_workers=args.workers > 0,
    )
    sample_L, sample_ab = (t.to(device) for t in fixed_batch(args))

    assert not args.fusion or args.generator == "resnet", "--fusion needs --generator resnet"
    G, D = build_generator(vars(args)).to(device), PatchDiscriminator().to(device)
    D.apply(init_weights)
    perceptual = PerceptualLoss().to(device) if args.lambda_perc else None
    opt_G = torch.optim.Adam(G.parameters(), lr=args.lr, betas=(0.5, 0.999))
    opt_D = torch.optim.Adam(D.parameters(), lr=args.lr, betas=(0.5, 0.999))

    start_epoch, step = 0, 0
    ckpt_path = run / "last.pt"
    if ckpt_path.exists() and not args.fresh:
        ckpt = torch.load(ckpt_path, map_location=device)
        G.load_state_dict(ckpt["G"])
        D.load_state_dict(ckpt["D"])
        opt_G.load_state_dict(ckpt["opt_G"])
        opt_D.load_state_dict(ckpt["opt_D"])
        start_epoch, step = ckpt["epoch"], ckpt["step"]
        print(f"resumed from {ckpt_path}: epoch {start_epoch}, step {step}")
    elif args.init:  # only on a fresh start; a resume already has its own (later) weights
        state = torch.load(args.init, map_location=device)
        G.load_state_dict(state.get("G", state))
        print(f"G initialized from {args.init}")

    def checkpoint(epoch):
        save_checkpoint(ckpt_path, G=G.state_dict(), D=D.state_dict(), opt_G=opt_G.state_dict(),
                        opt_D=opt_D.state_dict(), epoch=epoch, step=step, args=vars(args))

    log_path = run / "log.csv"
    new_log = not log_path.exists() or args.fresh
    log_file = open(log_path, "w" if new_log else "a", newline="")
    log = csv.writer(log_file)
    if new_log:
        log.writerow(["step", "epoch", "loss_D", "loss_G_gan", "loss_G_l1", "sec_per_step", "loss_G_perc", "loss_G_cf"])

    print(f"device {device} | {len(train_ds)} train images | {len(loader)} steps/epoch | -> {run}")
    G.train()
    D.train()
    for epoch in range(start_epoch, args.epochs):
        use_gan = epoch >= args.l1_warmup_epochs
        t0 = time.time()
        for batch in loader:
            L, ab = batch["L"].to(device), batch["ab"].to(device)
            fake = G(L)

            # --- discriminator: real pairs -> 1, generated pairs -> 0 ---
            loss_D = torch.zeros((), device=device)
            if use_gan:
                loss_D = 0.5 * (gan_loss(D(L, ab), True) + gan_loss(D(L, fake.detach()), False))
                opt_D.zero_grad(set_to_none=True)
                loss_D.backward()
                opt_D.step()

            # --- generator: fool D + stay close to the true colors ---
            loss_l1 = F.l1_loss(fake, ab)
            zero = torch.zeros((), device=device)
            loss_gan = gan_loss(D(L, fake), True) if use_gan else zero
            loss_perc = loss_cf = zero  # B7/B9 terms join with the GAN, after the L1 warm-up
            if use_gan and (args.lambda_perc or args.lambda_cf):
                fake_rgb = lab_to_rgb(L, fake)
                if args.lambda_perc:
                    loss_perc = perceptual(fake_rgb, lab_to_rgb(L, ab))
                if args.lambda_cf:
                    loss_cf = colorfulness_loss(fake_rgb)
            loss_G = loss_gan + args.lambda_l1 * loss_l1 + args.lambda_perc * loss_perc + args.lambda_cf * loss_cf
            opt_G.zero_grad(set_to_none=True)
            loss_G.backward()
            opt_G.step()

            step += 1
            if step % args.log_every == 0:
                dt = (time.time() - t0) / args.log_every
                t0 = time.time()
                row = [step, epoch, loss_D.item(), loss_gan.item(), loss_l1.item(), round(dt, 3),
                       loss_perc.item(), loss_cf.item()]
                log.writerow(row)
                log_file.flush()
                print(f"ep {epoch} step {step} | D {row[2]:.3f} | G_gan {row[3]:.3f} | L1 {row[4]:.4f} | "
                      f"perc {row[6]:.3f} | cf {row[7]:.3f} | {dt:.2f}s/step")
            if step % args.sample_every == 0:
                save_samples(G, sample_L, sample_ab, run / "samples" / f"step_{step:06d}.png")
            if step % args.save_every == 0:
                checkpoint(epoch)  # a mid-epoch resume restarts this epoch

        checkpoint(epoch + 1)
        if epoch + 1 == args.l1_warmup_epochs:  # README: restart from here if the GAN phase goes unstable
            torch.save(G.state_dict(), run / "G_warmup.pt")
        save_samples(G, sample_L, sample_ab, run / "samples" / f"epoch_{epoch + 1:03d}.png")
        print(f"epoch {epoch + 1}/{args.epochs} done")

    torch.save(G.state_dict(), run / "G_final.pt")
    log_file.close()
    print(f"finished -> {run / 'G_final.pt'}")


if __name__ == "__main__":  # required on macOS when --workers > 0
    main()