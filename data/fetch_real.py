"""A5 step 1: download candidate 1800s portraits from the Library of Congress
Daguerreotype collection (public domain, no API key) and make contact sheets for review.

    python data/fetch_real.py --out datasets/real --n 300

Output:
    <out>/raw/<lccn>.jpg         ~1024px scans
    <out>/candidates.csv         idx, lccn, title, year, process, plate, flags, url
    <out>/contact/sheet_XX.jpg   numbered thumbnails (idx), 48 per sheet

Filters applied in code: dated 1839-1869, subject contains "portrait", and the
catalog record does not say hand-colored / hand-tinted. Records that look like
groups (two people, family, ...) or mention "colored" are kept but flagged, so
they show up with a mark on the contact sheet. Everything else needs eyes:
review the sheets and list the idx numbers to drop (step 2).
"""
import argparse
import csv
import json
import re
import time
import urllib.request
from pathlib import Path

from PIL import Image, ImageDraw

API = "https://www.loc.gov/collections/daguerreotypes/"
UA = {"User-Agent": "dl-course-project/0.1 (research; low volume)"}
HAND_COLORED = re.compile(r"hand[- ]?(colou?r|tint)|\btinted\b")
MAYBE_COLORED = re.compile(r"colou?red|gilt|gilded")
GROUP = re.compile(r"\b(two|three|four|five|six|group|family|couple|children|brothers|sisters|"
                   r"husband|wife|twins|mother and|father and)\b")
PLATE = re.compile(r"(whole|half|quarter|sixth|ninth|sixteenth)[- ]plate")


def get(url, tries=5):
    for k in range(tries):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=60) as r:
                return r.read()
        except Exception as e:  # LoC rate-limits bursts: back off and retry
            if k == tries - 1:
                raise
            print(f"  retry {k + 1} ({e})")
            time.sleep(5 * (k + 1))


def search_page(page):
    """One page of results, or None if LoC keeps failing on it (it 404s some pages at random)."""
    for k in range(5):
        try:
            d = json.loads(get(f"{API}?fo=json&c=100&q=portrait&sp={page}", tries=2))
        except Exception as e:
            d = {}
            print(f"  page {page}: {e}")
        if "results" in d:  # a rate-limited reply is a different JSON doc
            return d
        time.sleep(5 * (k + 1))
    return None


def search():
    first = search_page(1)
    if first is None:
        raise SystemExit("LoC search is not responding; try again later")
    items, n_pages = first["results"], first["pagination"]["total"]
    for page in range(2, n_pages + 1):
        time.sleep(1)
        d = search_page(page)
        if d is None:
            print(f"  skipping page {page} (LoC keeps failing on it)")
            continue
        items += d["results"]
        print(f"search page {page}/{n_pages}: {len(items)} items")
    return items


def record(r):
    """Catalog item -> row dict, or None if filtered out."""
    text = " ".join([r.get("title") or ""] + (r.get("description") or []) + (r.get("subject") or [])).lower()
    m = re.match(r"(\d{4})", r.get("date") or "")
    year = int(m.group(1)) if m else None
    url = next((u.split("#")[0] for u in r.get("image_url") or [] if "v.jpg" in u), None)
    if not (year and 1839 <= year <= 1869 and "portrait" in text and url) or HAND_COLORED.search(text):
        return None
    plate = PLATE.search(text)
    flags = [f for f, rx in (("group?", GROUP), ("colored?", MAYBE_COLORED)) if rx.search(text)]
    return {
        "lccn": r["id"].rstrip("/").split("/")[-1],
        "title": r.get("title", ""),
        "year": year,
        "process": "daguerreotype",
        "plate": f"{plate.group(1)} plate" if plate else "",
        "flags": " ".join(flags),
        "url": url,
    }


def contact_sheets(rows, raw, out, per_sheet=48, cols=8, thumb=200):
    out.mkdir(parents=True, exist_ok=True)
    for s in range(0, len(rows), per_sheet):
        chunk = rows[s : s + per_sheet]
        n_rows = (len(chunk) + cols - 1) // cols
        sheet = Image.new("RGB", (cols * thumb, n_rows * (thumb + 20)), "white")
        draw = ImageDraw.Draw(sheet)
        for k, row in enumerate(chunk):
            x, y = (k % cols) * thumb, (k // cols) * (thumb + 20)
            im = Image.open(raw / f"{row['lccn']}.jpg").convert("RGB")
            im.thumbnail((thumb - 4, thumb - 4))
            sheet.paste(im, (x + (thumb - im.width) // 2, y + 20 + (thumb - im.height) // 2))
            label = f"{row['idx']}  {row['flags']}".strip()
            draw.text((x + 4, y + 4), label, fill="red" if row["flags"] else "black")
        sheet.save(out / f"sheet_{s // per_sheet + 1:02d}.jpg", quality=85)
    print(f"{(len(rows) + per_sheet - 1) // per_sheet} contact sheets -> {out}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", default="datasets/real")
    p.add_argument("--n", type=int, default=300, help="candidates to download")
    a = p.parse_args()
    out, raw = Path(a.out), Path(a.out) / "raw"
    raw.mkdir(parents=True, exist_ok=True)

    rows = {}
    for r in search():
        row = record(r)
        if row:
            rows.setdefault(row["lccn"], row)
    # unflagged single sitters first, then by catalog number (deterministic)
    rows = sorted(rows.values(), key=lambda r: (bool(r["flags"]), r["lccn"]))[: a.n]
    print(f"{len(rows)} candidates after filters")

    for i, row in enumerate(rows):
        row["idx"] = i
        dst = raw / f"{row['lccn']}.jpg"
        if not dst.exists():  # resumable; write to .tmp first so a crash never leaves a broken file
            tmp = dst.with_suffix(".tmp")
            tmp.write_bytes(get(row["url"]))
            Image.open(tmp).verify()
            tmp.rename(dst)
            time.sleep(0.5)
        if i % 25 == 0:
            print(f"downloaded {i + 1}/{len(rows)}")

    fields = ["idx", "lccn", "title", "year", "process", "plate", "flags", "url"]
    with open(out / "candidates.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    contact_sheets(rows, raw, out / "contact")


if __name__ == "__main__":
    main()
