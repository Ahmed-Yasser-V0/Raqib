"""Turn a Roboflow YOLOv8 export of Egyptian plates into training plates for Raqib's reader.

Usage:  .venv\\Scripts\\python.exe training\\import_roboflow_plates.py <export.zip or folder> [name]

The export marks whole car pictures: a "License Plate" box plus a box per letter/digit.
Raqib's reader is trained on the plate alone, so for every picture this:
  - crops the plate (with a small margin),
  - keeps the letters and digits inside it, moved to the crop's coordinates,
  - renames each class to Raqib's Arabic letter (kaaf / kaf / k -> ك, aain -> ع, 7 -> ٧ ...),
  - skips a plate if it has a class Raqib can't map (so no letter is taught as "background").
Output: training/plates_import/<name>/images + labels (class numbers as in train_plate_chars.py),
and a summary with how many plates contain each letter.
"""
import glob
import os
import shutil
import sys
import tempfile
import zipfile

import cv2

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from train_plate_chars import NAMES  # noqa: E402

DIGITS = "٠١٢٣٤٥٦٧٨٩"
ALIASES = {
    "ع": ["aain", "ain", "ein", "e", "3een"], "أ": ["alef", "alf", "alif", "a", "aa"], "ب": ["baa", "ba", "b"],
    "ج": ["geem", "gim", "jeem", "g", "j"], "د": ["daal", "dal", "d"], "ر": ["raa", "ra", "r"],
    "س": ["seen", "sen", "sin", "s"], "ص": ["sad", "saad", "ss"], "ط": ["taa", "ta", "t", "tah"],
    "ف": ["faa", "fa", "f"], "ق": ["qaf", "qaaf", "q"], "ل": ["laam", "lam", "l"], "م": ["meem", "mim", "m"],
    "ن": ["noon", "non", "nun", "n"], "ھ": ["haa", "ha", "h", "heh"], "و": ["waaw", "waw", "w"],
    "ى": ["yaa", "ya", "y", "yeh"], "ك": ["kaaf", "kaf", "k", "kaf_letter"],
}
PLATE_NAMES = {"license plate", "license_plate", "licence plate", "plate", "lp", "car_plate", "license-plate"}
IGNORE = {"car", "vehicle", "egypt", "مصر", "\\", "/"}


def to_raqib(name):
    """Class name in the export -> Raqib class number, or None (unknown), or 'plate' / 'ignore'."""
    n = str(name).strip()
    low = n.lower()
    if low in PLATE_NAMES:
        return "plate"
    if low in IGNORE:
        return "ignore"
    if n in NAMES:                                   # already Arabic
        return NAMES.index(n)
    if n.isdigit() and len(n) == 1:
        return NAMES.index(DIGITS[int(n)])
    if n in ("ه", "ة"):
        return NAMES.index("ھ")
    if n in ("ا", "إ", "آ"):
        return NAMES.index("أ")
    if n == "ي":
        return NAMES.index("ى")
    for letter, names in ALIASES.items():
        if low in names:
            return NAMES.index(letter)
    return None


def read_yaml_names(path):
    import yaml
    with open(path, encoding="utf-8") as f:
        data = yaml.safe_load(f)
    names = data["names"]
    return names if isinstance(names, list) else [names[k] for k in sorted(names)]


def convert(src, name="roboflow"):
    tmp = None
    if src.lower().endswith(".zip"):
        tmp = tempfile.mkdtemp(prefix="rf_")
        with zipfile.ZipFile(src) as z:
            z.extractall(tmp)
        src = tmp
    yamls = glob.glob(os.path.join(src, "**", "data.yaml"), recursive=True)
    if not yamls:
        raise SystemExit("No data.yaml found: export the dataset in YOLOv8 format.")
    root = os.path.dirname(yamls[0])
    names = read_yaml_names(yamls[0])
    mapping = {i: to_raqib(n) for i, n in enumerate(names)}
    unknown = sorted({names[i] for i, m in mapping.items() if m is None})
    print("classes:", len(names), "| not mapped (plates with them are skipped):", unknown or "none")

    out = os.path.join(HERE, "plates_import", name)
    shutil.rmtree(out, ignore_errors=True)
    os.makedirs(os.path.join(out, "images")); os.makedirs(os.path.join(out, "labels"))
    counts, kept, skipped = {}, 0, {"no plate box": 0, "unknown letter": 0, "too small": 0, "no letters": 0}
    for lab in glob.glob(os.path.join(root, "**", "labels", "*.txt"), recursive=True):
        stem = os.path.splitext(os.path.basename(lab))[0]
        imgs = glob.glob(os.path.join(os.path.dirname(os.path.dirname(lab)), "images", stem + ".*"))
        if not imgs:
            continue
        img = cv2.imread(imgs[0])
        if img is None:
            continue
        h, w = img.shape[:2]
        plates, chars = [], []
        for line in open(lab, encoding="utf-8").read().split("\n"):
            parts = line.split()
            if len(parts) < 5:
                continue
            cls, cx, cy, bw, bh = int(parts[0]), *map(float, parts[1:5])
            m = mapping.get(cls)
            box = ((cx - bw / 2) * w, (cy - bh / 2) * h, (cx + bw / 2) * w, (cy + bh / 2) * h)
            if m == "plate":
                plates.append(box)
            elif m != "ignore":
                chars.append((m, box))
        if not chars:
            skipped["no letters"] += 1
            continue
        if not plates:                                # some exports are plate crops already
            plates = [(0, 0, w, h)] if all(b[2] - b[0] < w * 0.5 for _, b in chars) else []
        if not plates:
            skipped["no plate box"] += 1
            continue
        for p_i, (x1, y1, x2, y2) in enumerate(plates):
            mine = [(m, b) for m, b in chars
                    if x1 <= (b[0] + b[2]) / 2 <= x2 and y1 <= (b[1] + b[3]) / 2 <= y2]
            if not mine:
                continue
            if any(m is None for m, _ in mine):
                skipped["unknown letter"] += 1
                continue
            mx, my = (x2 - x1) * 0.06, (y2 - y1) * 0.12
            X1, Y1 = max(0, int(x1 - mx)), max(0, int(y1 - my))
            X2, Y2 = min(w, int(x2 + mx)), min(h, int(y2 + my))
            if X2 - X1 < 40 or Y2 - Y1 < 15:
                skipped["too small"] += 1
                continue
            crop = img[Y1:Y2, X1:X2]
            cw, ch = X2 - X1, Y2 - Y1
            lines = []
            for m, (a, b, c, d) in mine:
                a, b, c, d = max(a, X1), max(b, Y1), min(c, X2), min(d, Y2)
                lines.append(f"{m} {((a + c) / 2 - X1) / cw:.6f} {((b + d) / 2 - Y1) / ch:.6f} "
                             f"{(c - a) / cw:.6f} {(d - b) / ch:.6f}")
                counts[NAMES[m]] = counts.get(NAMES[m], 0) + 1
            out_stem = f"{name}_{stem}_{p_i}"
            cv2.imwrite(os.path.join(out, "images", out_stem + ".jpg"), crop)
            with open(os.path.join(out, "labels", out_stem + ".txt"), "w") as f:
                f.write("\n".join(lines) + "\n")
            kept += 1
    if tmp:
        shutil.rmtree(tmp, ignore_errors=True)
    print(f"plates kept: {kept} | skipped: {skipped}")
    print("letters:", " ".join(f"{k}:{counts[k]}" for k in NAMES if k in counts))
    print("plates with ك:", sum(1 for f in glob.glob(os.path.join(out, "labels", "*.txt"))
                               if f" {NAMES.index('ك')} " in " " + open(f).read().replace("\n", " \n ")))
    return out


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    if len(sys.argv) < 2:
        raise SystemExit(__doc__)
    convert(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else "roboflow")
