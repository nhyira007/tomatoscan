"""
Build the two non-plant photo sets used by the LeafGate evaluation and by the
Not_tomato_leaf class.

    data/negatives_train/   DTD textures      - TRAINING only
    data/negatives/         COCO 2017 val     - TESTING only

The two sources are deliberately different datasets, not two halves of one. A
gate or a class trained on DTD surfaces and tested on DTD surfaces would be
measuring memorisation of a texture distribution. Testing on COCO photographs
instead means the test images are unlike anything the model was trained on,
which is the only way the number means what it claims to.

A NOTE ON HOW THE COCO SET IS FILTERED
--------------------------------------
Images are selected by their COCO *labels* - semantic annotations produced by
human annotators - and never by any colour statistic.

That restraint is the whole point. The obvious way to drop "images where plants
fill the frame" would be to measure the green fraction and threshold it. But
green fraction is exactly what LeafGate.assess() computes, so filtering the test
set that way would construct a set guaranteed to be rejected by the gate, and
the resulting rejection rate would measure the filter rather than the gate. The
test would be circular and would flatter the gate for free.

So: exclude by label (no potted plant, no broccoli), prefer indoor-scene
supercategories, then inspect a sample by eye and drop frames that are still
plant-dominant. Nothing in the pipeline looks at pixel colour.

Usage:
    python -m src.build_negatives coco       # build data/negatives
    python -m src.build_negatives dtd        # build data/negatives_train
    python -m src.build_negatives contact    # contact sheet for visual review
"""
from __future__ import annotations

import argparse
import json
import random
import shutil
import tarfile
import zipfile
from pathlib import Path

DOWNLOADS = Path("data/_downloads")
NEG_TEST = Path("data/negatives")
NEG_TRAIN = Path("data/negatives_train")

TARGET_TEST = 500

# Excluded outright: plants or plant parts.
BANNED = {"potted plant", "broccoli"}

# Also excluded, after reviewing a contact sheet of a first pass: categories
# that in practice guarantee a grass or foliage backdrop. Field sports are
# played on turf and large wild animals are photographed in vegetation, so an
# image carrying any of these labels is very likely to be the "plants fill much
# of the frame" case the brief asks to drop. Excluding them by label keeps the
# filter semantic - no colour statistic is consulted anywhere (see module
# docstring for why that matters).
BANNED_OUTDOOR = {
    "sports ball", "baseball bat", "baseball glove", "tennis racket",
    "frisbee", "skis", "snowboard", "surfboard", "kite", "skateboard",
    "horse", "sheep", "cow", "elephant", "bear", "zebra", "giraffe", "bird",
    "bench",
}

# An image must contain at least one object from a genuinely indoor
# supercategory. "person" and "vehicle" alone are not enough: a footballer on a
# pitch is a person, and a car may be parked under trees.
REQUIRED_SUPER = {"kitchen", "furniture", "electronic", "appliance", "indoor"}

# Secondary pool, used only if the indoor pool cannot fill the quota.
SECONDARY_SUPER = {"vehicle", "food", "accessory"}


def build_coco(seed: int = 42) -> None:
    ann_zip = DOWNLOADS / "annotations_trainval2017.zip"
    img_zip = DOWNLOADS / "val2017.zip"
    for p in (ann_zip, img_zip):
        if not p.exists():
            raise SystemExit(f"missing download: {p}")

    print("reading instances_val2017.json ...", flush=True)
    with zipfile.ZipFile(ann_zip) as z:
        with z.open("annotations/instances_val2017.json") as f:
            inst = json.load(f)

    cats = {c["id"]: c for c in inst["categories"]}
    banned_ids = {cid for cid, c in cats.items()
                  if c["name"] in (BANNED | BANNED_OUTDOOR)}
    print(f"banned {len(banned_ids)} categories "
          f"({len(BANNED)} plant, {len(BANNED_OUTDOOR)} outdoor-scene)",
          flush=True)

    # Which categories each image contains.
    per_image: dict[int, set[int]] = {}
    for a in inst["annotations"]:
        per_image.setdefault(a["image_id"], set()).add(a["category_id"])

    images = {im["id"]: im for im in inst["images"]}

    indoor, secondary = [], []
    for img_id, cat_ids in per_image.items():
        if cat_ids & banned_ids:
            continue
        supers = {cats[c]["supercategory"] for c in cat_ids}
        if supers & REQUIRED_SUPER:
            indoor.append(img_id)
        elif supers & SECONDARY_SUPER:
            secondary.append(img_id)

    print(f"images with annotations: {len(per_image)}", flush=True)
    print(f"indoor-object images after exclusions: {len(indoor)}", flush=True)
    print(f"secondary (vehicle/food/accessory): {len(secondary)}", flush=True)

    rng = random.Random(seed)
    rng.shuffle(indoor)
    chosen = indoor[:TARGET_TEST]
    if len(chosen) < TARGET_TEST:
        rng.shuffle(secondary)
        chosen += secondary[:TARGET_TEST - len(chosen)]
        print(f"topped up with {TARGET_TEST - len(indoor)} secondary images",
              flush=True)

    NEG_TEST.mkdir(parents=True, exist_ok=True)
    print(f"extracting {len(chosen)} images ...", flush=True)
    with zipfile.ZipFile(img_zip) as z:
        for img_id in chosen:
            name = images[img_id]["file_name"]
            member = f"val2017/{name}"
            with z.open(member) as src, (NEG_TEST / name).open("wb") as dst:
                shutil.copyfileobj(src, dst)

    manifest = {
        "selected": [images[i]["file_name"] for i in chosen],
        "selection_seed": seed,
        "excluded_categories": sorted(BANNED),
    }
    (NEG_TEST / "_selection.json").write_text(json.dumps(manifest, indent=2))
    print(f"wrote {len(chosen)} images to {NEG_TEST}", flush=True)


def build_dtd() -> None:
    tgz = DOWNLOADS / "dtd-r1.0.1.tar.gz"
    if not tgz.exists():
        raise SystemExit(f"missing download: {tgz}")

    NEG_TRAIN.mkdir(parents=True, exist_ok=True)
    print("extracting DTD ...", flush=True)
    n = 0
    cats: set[str] = set()
    with tarfile.open(tgz, "r:gz") as t:
        for m in t:
            # dtd/images/<category>/<file>.jpg
            parts = Path(m.name).parts
            if len(parts) < 4 or parts[1] != "images" or not m.isfile():
                continue
            if not m.name.lower().endswith(".jpg"):
                continue
            category = parts[2]
            cats.add(category)
            src = t.extractfile(m)
            if src is None:
                continue
            out = NEG_TRAIN / f"{category}_{Path(m.name).name}"
            with out.open("wb") as dst:
                shutil.copyfileobj(src, dst)
            n += 1

    print(f"extracted {n} images across {len(cats)} categories", flush=True)
    (NEG_TRAIN / "_categories.json").write_text(
        json.dumps(sorted(cats), indent=2))


def contact_sheet(folder: Path, out: Path, n: int = 64, seed: int = 0) -> None:
    """Grid of random samples, so the set can be reviewed by eye."""
    import numpy as np
    import tensorflow as tf

    files = sorted(p for p in folder.iterdir()
                   if p.suffix.lower() in {".jpg", ".jpeg", ".png"})
    rng = random.Random(seed)
    rng.shuffle(files)
    files = files[:n]

    cell, cols = 128, 8
    rows = (len(files) + cols - 1) // cols
    sheet = np.full((rows * cell, cols * cell, 3), 255, dtype=np.uint8)

    for i, f in enumerate(files):
        try:
            img = tf.io.decode_image(tf.io.read_file(str(f)), channels=3,
                                     expand_animations=False)
            img = tf.image.resize(img, [cell, cell], method="bilinear")
            arr = np.clip(img.numpy(), 0, 255).astype(np.uint8)
        except Exception:                                 # noqa: BLE001
            continue
        r, c = divmod(i, cols)
        sheet[r * cell:(r + 1) * cell, c * cell:(c + 1) * cell] = arr

    out.parent.mkdir(parents=True, exist_ok=True)
    tf.io.write_file(str(out), tf.io.encode_png(sheet))
    print(f"contact sheet -> {out}  ({len(files)} of "
          f"{len(list(folder.iterdir()))} images)", flush=True)
    for i, f in enumerate(files):
        print(f"  [{i // cols},{i % cols}] {f.name}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("command", choices=["coco", "dtd", "contact"])
    ap.add_argument("--folder", default="data/negatives")
    ap.add_argument("--out", default="artifacts/reports/negatives_contact.png")
    ap.add_argument("--n", type=int, default=64)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    if args.command == "coco":
        build_coco()
    elif args.command == "dtd":
        build_dtd()
    else:
        contact_sheet(Path(args.folder), Path(args.out), args.n, args.seed)


if __name__ == "__main__":
    main()
