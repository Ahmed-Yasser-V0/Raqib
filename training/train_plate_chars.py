"""Retrain the plate-character reader, adding new letters (for example ك).

1. The CCTV page saves every plate it reads into training/plates_new/images + labels
   (labels are the model's own guesses).
2. Open those folders in a labelling tool (LabelImg, or upload to Roboflow), fix the plates that
   have the new letter, and give it class number 27 (= ك, see NEW_LETTERS below).
   Aim for 30-50 plates that contain each new letter.
3. Run train_plate_chars.bat. It downloads the original EALPR plates (first time only, ~600 MB),
   merges your plates (repeated 5x so the new letter is learned), trains, and only replaces
   models/plate_chars.pt if the new model reads the old test plates at least as well.
"""
import glob
import os
import random
import shutil
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
EALPR = os.path.join(HERE, "datasets", "EALPR")
NEW = os.path.join(HERE, "plates_new")
IMPORTED = os.path.join(HERE, "plates_import")          # from import_roboflow_plates.py
WORK = os.path.join(HERE, "plate_chars_work")
OLD = ["أ", "ب", "ج", "د", "ر", "س", "ص", "ط", "ع", "ف", "ق", "ل", "م", "ن", "ھ", "و", "ى",
       "٠", "١", "٢", "٣", "٤", "٥", "٦", "٧", "٨", "٩"]
NEW_LETTERS = ["ك"]                 # class 27; add more here if needed (28, 29, ...)
NAMES = OLD + NEW_LETTERS


def get_ealpr():
    if not os.path.isdir(EALPR):
        os.makedirs(os.path.dirname(EALPR), exist_ok=True)
        subprocess.check_call(["git", "clone", "--depth", "1", "https://github.com/ahmedramadan96/EALPR.git", EALPR])


def build():
    random.seed(7)
    shutil.rmtree(WORK, ignore_errors=True)
    pairs = []
    for img in glob.glob(os.path.join(EALPR, "EALPR- Plates dataset", "*.png")):
        lab = os.path.join(EALPR, "EALPR- LP characters dataset", "Characters Labeling",
                           os.path.splitext(os.path.basename(img))[0] + ".txt")
        if os.path.exists(lab):
            pairs.append((img, lab, 1))
    old_count = len(pairs)
    for img in glob.glob(os.path.join(NEW, "images", "*")):
        lab = os.path.join(NEW, "labels", os.path.splitext(os.path.basename(img))[0] + ".txt")
        if os.path.exists(lab) and os.path.getsize(lab):
            pairs.append((img, lab, 5))                      # a few hand-fixed plates count 5x
    for img in glob.glob(os.path.join(IMPORTED, "*", "images", "*")):
        lab = os.path.join(os.path.dirname(os.path.dirname(img)), "labels",
                           os.path.splitext(os.path.basename(img))[0] + ".txt")
        if os.path.exists(lab) and os.path.getsize(lab):
            pairs.append((img, lab, 1))                      # imported datasets are large already
    random.shuffle(pairs)
    n_val = len(pairs) // 8
    val_old = [p for p in pairs[:n_val] if "EALPR" in p[0]]   # to check old plates don't get worse
    for split, items in (("val", pairs[:n_val]), ("train", pairs[n_val:]), ("val_old", val_old)):
        os.makedirs(os.path.join(WORK, "images", split)); os.makedirs(os.path.join(WORK, "labels", split))
        for i, (img, lab, times) in enumerate(items):
            for k in range(times if split == "train" else 1):
                stem = f"{i:05d}_{k}"
                shutil.copy(img, os.path.join(WORK, "images", split, stem + os.path.splitext(img)[1]))
                shutil.copy(lab, os.path.join(WORK, "labels", split, stem + ".txt"))
    for yaml_name, val, names in (("data.yaml", "images/val", NAMES), ("old.yaml", "images/val_old", NAMES),
                                  ("old27.yaml", "images/val_old", OLD)):     # the current model knows 27
        with open(os.path.join(WORK, yaml_name), "w", encoding="utf-8") as f:
            f.write(f"path: {WORK}\ntrain: images/train\nval: {val}\nnames:\n")
            f.writelines(f"  {i}: '{n}'\n" for i, n in enumerate(names))
    print(f"{len(pairs)} plates ({old_count} EALPR, {len(pairs) - old_count} new)")


def main():
    from ultralytics import YOLO
    get_ealpr()
    build()
    current = os.path.join(ROOT, "models", "plate_chars.pt")
    model = YOLO(current)
    device = 0 if __import__("torch").cuda.is_available() else "cpu"
    model.train(data=os.path.join(WORK, "data.yaml"), imgsz=224, epochs=40, batch=64, device=device,
                fliplr=0.0, mosaic=0.0, degrees=4, translate=0.05, scale=0.25, hsv_v=0.4, patience=10,
                project=os.path.join(HERE, "runs"), name="plate_chars", exist_ok=True)
    best = os.path.join(HERE, "runs", "plate_chars", "weights", "best.pt")
    old_yaml, all_yaml = os.path.join(WORK, "old.yaml"), os.path.join(WORK, "data.yaml")
    before = YOLO(current).val(data=os.path.join(WORK, "old27.yaml"), imgsz=224, device=device, verbose=False).box.map50
    new = YOLO(best).val(data=all_yaml, imgsz=224, device=device)
    after = YOLO(best).val(data=old_yaml, imgsz=224, device=device, verbose=False).box.map50
    kaf = NAMES.index("ك")
    kaf_ap = float(new.box.ap50[list(new.box.ap_class_index).index(kaf)]) if kaf in list(new.box.ap_class_index) else 0.0
    print(f"old plates (EALPR test) mAP50: before {before:.3f}  after {after:.3f}")
    print(f"all test plates mAP50: {new.box.map50:.3f}   letter ك AP50: {kaf_ap:.3f}")
    if after >= before - 0.005 and kaf_ap >= 0.80:
        shutil.copy(current, os.path.join(ROOT, "models", "plate_chars_old.pt"))
        shutil.copy(best, current)
        print("INSTALLED. The old model was kept as models/plate_chars_old.pt")
    else:
        print("NOT installed: it would read the old plates worse, or ك isn't reliable yet. The old model stays.")


if __name__ == "__main__":
    sys.exit(main())
