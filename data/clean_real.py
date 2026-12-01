"""A5 step 3: turn the reviewed Library of Congress candidates into the real test set.

    python data/clean_real.py --root datasets/real

Reads (inputs that are kept in git, since they are human decisions):
    data/real_rejects.txt   idx numbers dropped in review
    data/real_crops.csv     idx,x,y,side manual square crops (raw-pixel coords) that
                            override face detection for plates it gets wrong
and <root>/candidates.csv + <root>/raw/ from data/fetch_real.py.

For each kept plate: find the face (OpenCV YuNet), crop a square around it framed like
FFHQ (head and shoulders), convert to grayscale, stretch contrast to the 1st-99th
percentile. Writes:
    <root>/images/<idx>.png    256x256 grayscale (model input size)
    <root>/full/<idx>.png      same crop at scan resolution (for infer.py, A7)
    <root>/metadata.csv        idx, file, lccn, title, year, process, plate, crop, x, y, side, url
    <root>/review/crops_XX.jpg numbered crops to check by eye; red label = not face-detected
"""
import argparse
import csv
import re
import urllib.request
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw

YUNET = ("https://github.com/opencv/opencv_zoo/raw/main/models/"
         "face_detection_yunet/face_detection_yunet_2023mar.onnx")
REPO = Path(__file__).resolve().parent
SIZE = 256
FACE_FRAC = 0.45  # face box width / crop side; FFHQ faces fill roughly this much of the frame


def read_rejects(path):
    return {int(t) for line in open(path) for t in re.sub(r"#.*", "", line).split()}


def read_crops(path):
    return {int(r["idx"]): (int(r["x"]), int(r["y"]), int(r["side"])) for r in csv.DictReader(open(path))}


def detector(root):
    model = root / "yunet.onnx"
    if not model.exists():
        model.parent.mkdir(parents=True, exist_ok=True)  # fresh clones (Colab) have no datasets/
        model.write_bytes(urllib.request.urlopen(YUNET, timeout=60).read())
    return cv2.FaceDetectorYN.create(str(model), "", (320, 320), 0.5)


def square(cx, cy, side, w, h):
    """Square of the given side centered near (cx, cy), shrunk/shifted to stay inside the image."""
    side = int(min(side, w, h))
    x = int(np.clip(cx - side / 2, 0, w - side))
    y = int(np.clip(cy - side / 2, 0, h - side))
    return x, y, side


def find_crop(det, img):
    """(x, y, side, method). Falls back to an upper-center crop when no face is found."""
    h, w = img.shape[:2]
    det.setInputSize((w, h))
    _, faces = det.detect(img)
    if faces is not None and len(faces):
        fx, fy, fw, fh = faces[faces[:, 14].argmax(), :4]  # most confident face
        side = max(fw, fh) / FACE_FRAC
        return (*square(fx + fw / 2, fy + fh / 2 + 0.05 * side, side, w, h), "face")
    # ponytail: fixed guess for plates YuNet misses; fix bad ones in data/real_crops.csv
    return (*square(w / 2, h * 0.42, 0.6 * min(w, h), w, h), "fallback")


def to_gray(crop_bgr):
    g = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
    lo, hi = np.percentile(g, (1, 99))
    return np.clip((g - lo) / max(hi - lo, 1) * 255, 0, 255).astype(np.uint8)


def review_sheets(rows, img_dir, out, per_sheet=48, cols=8, thumb=200):
    out.mkdir(parents=True, exist_ok=True)
    for s in range(0, len(rows), per_sheet):
        chunk = rows[s : s + per_sheet]
        sheet = Image.new("RGB", (cols * thumb, ((len(chunk) + cols - 1) // cols) * (thumb + 20)), "white")
        draw = ImageDraw.Draw(sheet)
        for k, r in enumerate(chunk):
            x, y = (k % cols) * thumb, (k // cols) * (thumb + 20)
            im = Image.open(img_dir / r["file"]).resize((thumb - 4, thumb - 4))
            sheet.paste(im, (x + 2, y + 20))
            draw.text((x + 4, y + 4), f"{r['idx']}  {'' if r['crop'] == 'face' else r['crop']}",
                      fill="black" if r["crop"] == "face" else "red")
        sheet.save(out / f"crops_{s // per_sheet + 1:02d}.jpg", quality=85)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", default="datasets/real")
    p.add_argument("--rejects", default=REPO / "real_rejects.txt")
    p.add_argument("--crops", default=REPO / "real_crops.csv")
    a = p.parse_args()
    root = Path(a.root)
    (root / "images").mkdir(exist_ok=True)
    (root / "full").mkdir(exist_ok=True)

    rejects, manual = read_rejects(a.rejects), read_crops(a.crops)
    det = detector(root)
    rows = []
    for c in csv.DictReader(open(root / "candidates.csv")):
        idx = int(c["idx"])
        if idx in rejects:
            continue
        img = cv2.imread(str(root / "raw" / f"{c['lccn']}.jpg"))
        x, y, side, method = (*manual[idx], "manual") if idx in manual else find_crop(det, img)
        gray = to_gray(img[y : y + side, x : x + side])
        name = f"{idx:03d}.png"
        Image.fromarray(gray).save(root / "full" / name)
        Image.fromarray(gray).resize((SIZE, SIZE), Image.LANCZOS).save(root / "images" / name)
        rows.append({"idx": idx, "file": name, "lccn": c["lccn"], "title": c["title"], "year": c["year"],
                     "process": c["process"], "plate": c["plate"], "crop": method,
                     "x": x, "y": y, "side": side, "url": c["url"]})

    with open(root / "metadata.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    review_sheets(rows, root / "images", root / "review")
    n = {m: sum(r["crop"] == m for r in rows) for m in ("face", "manual", "fallback")}
    print(f"{len(rows)} portraits ({n}) -> {root}/images, full/, metadata.csv, review/")
    print("fallback crops:", [r["idx"] for r in rows if r["crop"] == "fallback"])


if __name__ == "__main__":
    main()
