"""A9: tables and figures for the report. Everything is rebuilt from files, so rerun after each experiment.

    python figures.py table                     # experiments.csv -> figures/ablation.{md,tex}
    python figures.py fixed                     # samples/<model>/ -> figures/fixed_set.jpg
    python figures.py real --out-root $DL/real_out --orig /content/real/full --ids 147 283 194 141 170
                                                # real_out/<model>/<idx>.png -> figures/real_plates.jpg

Models default to every experiment with outputs, in experiments.csv order; pass --models to choose.
Reference rows (gray, oracle, external models) go below a rule in the table.
"""
import argparse
import csv
import math
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent
FIG = ROOT / "figures"
REFERENCE = {"gray", "oracle", "ddcolor"}  # not our models: listed separately, never bolded
METRICS = [("FID", "FID ↓", min), ("CF", "CF", None), ("dCF", "ΔCF ↓", min), ("PSNR", "PSNR ↑", max)]
CELL = 256


def read_log(path=ROOT / "experiments.csv"):
    return list(csv.DictReader(open(path)))


def num(s):
    try:
        return float(s)
    except (TypeError, ValueError):
        return None


# ---------------- table ----------------

def table(rows):
    ours = [r for r in rows if r["experiment"] not in REFERENCE]
    refs = [r for r in rows if r["experiment"] in REFERENCE]
    best = {}
    for key, _, pick in METRICS:
        vals = [num(r[key]) for r in ours if num(r[key]) is not None and math.isfinite(num(r[key]))]
        if pick and vals:
            best[key] = pick(vals)
    cf_real = next((num(r["CF"]) for r in rows if r["experiment"] == "oracle"), None)

    def cells(r, bold):
        out = []
        for key, _, _ in METRICS:
            v = num(r[key])
            s = "–" if v is None else ("∞" if math.isinf(v) else f"{v:.2f}")
            out.append((s, bold and v is not None and best.get(key) == v))
        return out

    head = ["Experiment"] + [h for _, h, _ in METRICS]
    md = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    tex = [r"\begin{tabular}{l" + "r" * len(METRICS) + "}", r"\toprule",
           " & ".join(["Experiment"] + [h.replace("↓", r"$\downarrow$").replace("↑", r"$\uparrow$").replace("Δ", r"$\Delta$")
                                        for _, h, _ in METRICS]) + r" \\", r"\midrule"]
    for group, bold in ((ours, True), (refs, False)):
        if group is refs and refs:
            md.append("| *reference* |" + " |" * len(METRICS))
            tex.append(r"\midrule")
        for r in group:
            c = cells(r, bold)
            md.append(f"| {r['experiment']} | " + " | ".join(f"**{s}**" if b else s for s, b in c) + " |")
            name = r["experiment"].replace("_", r"\_")
            tex.append(" & ".join([name] + [rf"\textbf{{{s}}}" if b else s.replace("∞", r"$\infty$").replace("–", "--")
                                             for s, b in c]) + r" \\")
    tex += [r"\bottomrule", r"\end{tabular}"]
    note = (f"Degraded FFHQ val (1,000 faces, film `random` + full damage, fixed seed); output = true L + predicted ab. "
            f"CF of the real images = {cf_real:.2f}." if cf_real else "")
    return "\n".join(md) + ("\n\n" + note if note else "") + "\n", "\n".join(tex) + "\n"


# ---------------- image grids ----------------

def font(size=18):
    return ImageFont.load_default(size=size)


def grid(rows, col_titles, row_titles=None, cell=CELL, pad=4):
    """rows: list of lists of PIL images (None = blank). Returns one labelled image."""
    head, left = 28, (110 if row_titles else 0)
    ncol = len(col_titles)
    W = left + ncol * (cell + pad) + pad
    H = head + len(rows) * (cell + pad) + pad
    sheet = Image.new("RGB", (W, H), "white")
    d = ImageDraw.Draw(sheet)
    for c, t in enumerate(col_titles):
        x = left + pad + c * (cell + pad)
        d.text((x + cell / 2, head / 2), t, fill="black", font=font(), anchor="mm")
    for r, row in enumerate(rows):
        y = head + pad + r * (cell + pad)
        if row_titles:
            d.text((left - 8, y + cell / 2), row_titles[r], fill="black", font=font(15), anchor="rm")
        for c, im in enumerate(row):
            if im is not None:
                sheet.paste(im.convert("RGB").resize((cell, cell), Image.LANCZOS), (left + pad + c * (cell + pad), y))
    return sheet


def models_with(folder_of, rows, wanted):
    if wanted:
        return wanted
    return [r["experiment"] for r in rows if r["experiment"] not in {"gray", "oracle"} and folder_of(r["experiment"]).is_dir()]


def fixed_figure(models, samples=ROOT / "samples"):
    fixed = samples / "fixed"
    ids = [r["id"] for r in csv.DictReader(open(fixed / "fixed_set.csv"))]
    rows = []
    for i in ids:
        truth = fixed / "truth" / f"{i}.png"
        rows.append([Image.open(fixed / "inputs" / f"{i}.png")]
                    + [Image.open(samples / m / f"{i}.png") for m in models]
                    + [Image.open(truth) if truth.exists() else None])
    return grid(rows, ["input"] + models + ["truth"], ids)


def real_figure(models, out_root, orig, ids):
    rows = [[Image.open(Path(orig) / f"{i:03d}.png")] + [Image.open(Path(out_root) / m / f"{i:03d}.png") for m in models]
            for i in ids]
    return grid(rows, ["original"] + models, [f"#{i}" for i in ids])


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("table")
    f = sub.add_parser("fixed")
    f.add_argument("--models", nargs="+")
    r = sub.add_parser("real")
    r.add_argument("--out-root", required=True, help="folder with <model>/<idx>.png (Drive: dl_project/real_out)")
    r.add_argument("--orig", required=True, help="real/full (or real/images) with <idx>.png")
    r.add_argument("--ids", nargs="+", type=int, required=True, help="plate numbers, e.g. 147 283 194")
    r.add_argument("--models", nargs="+")
    r.add_argument("--name", default="real_plates")
    a = p.parse_args()
    FIG.mkdir(exist_ok=True)
    rows = read_log()

    if a.cmd == "table":
        md, tex = table(rows)
        (FIG / "ablation.md").write_text(md)
        (FIG / "ablation.tex").write_text(tex)
        print(md + f"-> {FIG}/ablation.md, ablation.tex")
    elif a.cmd == "fixed":
        models = models_with(lambda m: ROOT / "samples" / m, rows, a.models)
        fixed_figure(models).save(FIG / "fixed_set.jpg", quality=92)
        print(f"models {models} -> {FIG}/fixed_set.jpg")
    else:
        models = models_with(lambda m: Path(a.out_root) / m, rows, a.models)
        real_figure(models, a.out_root, a.orig, a.ids).save(FIG / f"{a.name}.jpg", quality=92)
        print(f"models {models}, plates {a.ids} -> {FIG}/{a.name}.jpg")


if __name__ == "__main__":
    main()
