"""
Build artifacts/splits_improved.json: the original ten tomato classes plus an
eleventh, Not_tomato_leaf.

TWO INVARIANTS, BOTH CHECKED
----------------------------
1. The ten tomato classes keep EXACTLY the files they had in
   artifacts/splits.json - same images, same split, same order. If a tomato
   image moved between train and test, the improved model's PlantVillage
   accuracy would not be comparable with the original's and the whole
   experiment would be void. assert_tomato_unchanged() fails loudly otherwise.

2. No PlantDoc image appears anywhere. PlantDoc is the out-of-distribution
   evaluation set; training on any of it would make the PlantDoc numbers
   meaningless. assert_no_plantdoc() checks every path.

HOW BIG SHOULD CLASS 11 BE?
---------------------------
Everything available comes to roughly 10,300 images - 5,640 DTD textures and
~4,600 PlantVillage pepper and potato leaves. Used whole, class 11 would hold
~7,200 training images: 39% of the training set, and 3.2x the largest tomato
class (Yellow Leaf Curl, 2,246). A class that size does not just add an option,
it changes the prior - the cheapest way for the network to cut its loss becomes
"say Not_tomato_leaf", which would show up as a flattering collapse in false
accepts bought with tomato recall.

So class 11 is capped at the size of the LARGEST existing class, 2,246 training
images. The imbalance across the eleven classes is then 8.6:1, exactly what it
already was across the ten, and the class weighting the protocol already applies
(train.class_weighting) handles it on the same terms. Nothing new is introduced
for the experiment to be confounded by.

The cap is filled half from pepper/potato and half from DTD, stratified within
each - evenly across the five crop classes, and evenly across the 47 texture
categories. Half and half because the two halves teach different things: the
leaves teach "this is foliage but not tomato foliage", which is the distinction
that actually fails in the field; the textures teach "this is not a plant at
all", which is the failure the gate was written for. A class made mostly of
textures would learn only the easy half.

Unused images are simply unused. They are not moved into any test set: test
negatives come from COCO (data/negatives/), a different dataset entirely.

Usage:
    python -m src.splits_improved build
"""
from __future__ import annotations

import argparse
import json
import random
from collections import Counter, defaultdict
from pathlib import Path

ORIGINAL = Path("artifacts/splits.json")
IMPROVED = Path("artifacts/splits_improved.json")

NOT_TOMATO = "Not_tomato_leaf"
PEPPER_POTATO = Path("data/raw/PlantVillage-Extra")
TEXTURES = Path("data/negatives_train")

SPLIT = {"train": 0.70, "val": 0.15, "test": 0.15}
SEED = 42

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".JPG", ".JPEG", ".PNG"}


def _images(root: Path) -> dict[str, list[Path]]:
    """Group images by immediate parent (crop class), or by filename prefix for
    the flattened texture folder."""
    if not root.is_dir():
        return {}
    groups: dict[str, list[Path]] = defaultdict(list)
    if root == TEXTURES:
        for p in sorted(root.glob("*")):
            if p.suffix.lower() in {".jpg", ".jpeg", ".png"}:
                groups[p.name.split("_")[0]].append(p)
    else:
        for d in sorted(root.iterdir()):
            if d.is_dir():
                for p in sorted(d.iterdir()):
                    if p.suffix.lower() in {".jpg", ".jpeg", ".png"}:
                        groups[d.name].append(p)
    return dict(groups)


def _stratified_sample(groups: dict[str, list[Path]], n: int,
                       rng: random.Random) -> list[Path]:
    """Take n images spread as evenly as possible across groups."""
    if not groups:
        return []
    picked: list[Path] = []
    pools = {k: list(v) for k, v in groups.items()}
    for v in pools.values():
        rng.shuffle(v)
    keys = sorted(pools)
    i = 0
    while len(picked) < n and any(pools[k] for k in keys):
        k = keys[i % len(keys)]
        if pools[k]:
            picked.append(pools[k].pop())
        i += 1
    return picked


def assert_no_plantdoc(paths: list[str]) -> None:
    bad = [p for p in paths if "plantdoc" in p.replace("\\", "/").lower()]
    if bad:
        raise AssertionError(
            f"{len(bad)} PlantDoc path(s) in the training manifest, e.g. "
            f"{bad[:3]}. PlantDoc is test-only.")


def assert_tomato_unchanged(original: dict, improved: dict) -> None:
    """The ten tomato classes must be bit-identical across both manifests."""
    for split in ("train", "val", "test"):
        orig = [tuple(e) for e in original[split]]
        impr = [tuple(e) for e in improved[split]
                if e[1] < len(original["classes"])]
        if orig != impr:
            o, i = set(orig), set(impr)
            raise AssertionError(
                f"tomato {split} split changed: {len(o - i)} removed, "
                f"{len(i - o)} added, {len(orig)} -> {len(impr)}")


def build() -> None:
    original = json.loads(ORIGINAL.read_text())
    classes = list(original["classes"])
    if NOT_TOMATO in classes:
        raise SystemExit("original manifest already has the extra class")
    new_idx = len(classes)

    train_counts = Counter(e[1] for e in original["train"])
    cap_train = max(train_counts.values())
    cap_total = round(cap_train / SPLIT["train"])
    print(f"largest tomato train class: {cap_train} -> class 11 pool "
          f"{cap_total} images", flush=True)

    leaves = _images(PEPPER_POTATO)
    textures = _images(TEXTURES)
    n_leaf = sum(len(v) for v in leaves.values())
    n_tex = sum(len(v) for v in textures.values())
    print(f"available: pepper/potato {n_leaf} in {len(leaves)} classes, "
          f"textures {n_tex} in {len(textures)} categories", flush=True)

    if n_leaf == 0:
        raise SystemExit(
            "No pepper/potato images. Run: python -m src.plantvillage_extra fetch")
    if n_tex == 0:
        raise SystemExit(
            "No textures. Run: python -m src.build_negatives dtd")

    rng = random.Random(SEED)
    half = cap_total // 2
    picked = (_stratified_sample(leaves, half, rng)
              + _stratified_sample(textures, cap_total - half, rng))
    # Top up from whichever source still has images, if one ran short.
    if len(picked) < cap_total:
        spare = [p for g in (leaves, textures) for v in g.values() for p in v
                 if p not in set(picked)]
        rng.shuffle(spare)
        picked += spare[:cap_total - len(picked)]

    rng.shuffle(picked)
    n = len(picked)
    n_tr = int(n * SPLIT["train"])
    n_va = int(n * SPLIT["val"])
    parts = {"train": picked[:n_tr],
             "val": picked[n_tr:n_tr + n_va],
             "test": picked[n_tr + n_va:]}
    print(f"class 11: {n} images -> train {len(parts['train'])}, "
          f"val {len(parts['val'])}, test {len(parts['test'])}", flush=True)

    improved = {
        "seed": original["seed"],
        "classes": classes + [NOT_TOMATO],
        "derived_from": str(ORIGINAL).replace("\\", "/"),
        "extra_class": {
            "name": NOT_TOMATO,
            "index": new_idx,
            "cap_rule": "size of the largest tomato training class",
            "sources": {
                "pepper_potato": {
                    "root": str(PEPPER_POTATO).replace("\\", "/"),
                    "available": n_leaf,
                    "used": sum(1 for p in picked
                                if PEPPER_POTATO.as_posix()
                                in p.as_posix()),
                },
                "textures_dtd": {
                    "root": str(TEXTURES).replace("\\", "/"),
                    "available": n_tex,
                    "used": sum(1 for p in picked
                                if TEXTURES.as_posix() in p.as_posix()),
                },
            },
            "split": SPLIT,
            "split_seed": SEED,
        },
    }

    for split in ("train", "val", "test"):
        improved[split] = ([list(e) for e in original[split]]
                           + [[p.as_posix(), new_idx] for p in parts[split]])

    all_paths = [e[0] for s in ("train", "val", "test") for e in improved[s]]
    assert_no_plantdoc(all_paths)
    assert_tomato_unchanged(original, improved)

    IMPROVED.write_text(json.dumps(improved, indent=2))
    print(f"\n[ok] tomato splits unchanged, no PlantDoc paths", flush=True)
    print(f"[written] {IMPROVED}", flush=True)
    for split in ("train", "val", "test"):
        print(f"  {split}: {len(original[split])} -> {len(improved[split])}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("command", choices=["build"])
    ap.parse_args()
    build()


if __name__ == "__main__":
    main()
