"""
Leaf segmentation, shared between the perturbation test and training-time
background replacement.

This logic was previously embedded in src/perturb.py, where it ran at test time
only. It is factored out here because the background-replacement augmentation of
Section 3.4.3 needs the same masks during training, and the two must agree: if
training composited leaves using one segmentation and the perturbation test
measured robustness using another, the test would no longer be measuring the
thing training was trying to change.

Masks are cached to disk as PNG. Two reasons:

  1. Segmentation is deterministic given an image and a target size, so
     recomputing it every epoch is pure waste - roughly 16,000 Otsu passes per
     epoch on this dataset.
  2. The segmentation is NumPy, and the tf.data training pipeline runs in graph
     mode where NumPy cannot execute. Wrapping it in tf.py_function would work
     but serialises the map function and defeats num_parallel_calls. A cached
     PNG, by contrast, is read with tf.io.decode_png, which is a native graph
     op - so the training pipeline stays fully parallel.

Usage:
    python -m src.segmentation build-cache          # all splits
    python -m src.segmentation build-cache --split train
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import tensorflow as tf

from src.data import load_config, load_manifest

# A segmentation retaining almost none, or almost all, of the frame has failed.
MIN_LEAF_FRACTION = 0.05
MAX_LEAF_FRACTION = 0.95


# --------------------------------------------------------------------------- #
# Segmentation (moved verbatim from src/perturb.py)
# --------------------------------------------------------------------------- #
def leaf_mask(img: np.ndarray) -> np.ndarray:
    """
    Boolean leaf mask for a uint8 RGB image.

    PlantVillage backgrounds are a uniform grey or black sheet, so they are
    unsaturated, while leaf tissue - green, chlorotic or necrotic - is not.
    Thresholding saturation separates the two. Otsu's method chooses the
    threshold per image rather than globally, since exposure varies between
    capture sessions.
    """
    x = img.astype(np.float32) / 255.0
    mx = x.max(axis=2)
    mn = x.min(axis=2)
    sat = np.where(mx > 0, (mx - mn) / np.maximum(mx, 1e-6), 0.0)

    thresh = _otsu(sat)
    # Floor the threshold: on an image that is almost entirely leaf, Otsu splits
    # the leaf itself rather than leaf from background.
    mask = sat > max(thresh, 0.15)

    # Green dominance recovers leaf pixels that specular highlights desaturated.
    r = img[..., 0].astype(np.int16)
    g = img[..., 1].astype(np.int16)
    b = img[..., 2].astype(np.int16)
    mask |= (g > r + 8) & (g > b + 8)

    return _fill_small_holes(mask)


def _otsu(values: np.ndarray, bins: int = 64) -> float:
    hist, edges = np.histogram(values, bins=bins, range=(0.0, 1.0))
    hist = hist.astype(np.float64)
    total = hist.sum()
    if total == 0:
        return 0.5
    p = hist / total
    centres = (edges[:-1] + edges[1:]) / 2
    omega = np.cumsum(p)
    mu = np.cumsum(p * centres)
    mu_t = mu[-1]
    denom = omega * (1.0 - omega)
    with np.errstate(divide="ignore", invalid="ignore"):
        sigma_b = (mu_t * omega - mu) ** 2 / np.where(denom > 0, denom, np.nan)
    return float(centres[int(np.nanargmax(sigma_b))])


def _fill_small_holes(mask: np.ndarray, passes: int = 2) -> np.ndarray:
    """
    Binary closing by repeated dilation then erosion, implemented with array
    shifts to avoid a SciPy dependency in the inference path.
    """
    m = mask
    for _ in range(passes):
        m = _dilate(m)
    for _ in range(passes):
        m = _erode(m)
    return m


def _neighbour_stack(m: np.ndarray) -> np.ndarray:
    pad = np.pad(m, 1, mode="edge")
    return np.stack([
        pad[:-2, 1:-1], pad[2:, 1:-1], pad[1:-1, :-2], pad[1:-1, 2:], m
    ], axis=0)


def _dilate(m: np.ndarray) -> np.ndarray:
    return _neighbour_stack(m).any(axis=0)


def _erode(m: np.ndarray) -> np.ndarray:
    return _neighbour_stack(m).all(axis=0)


def mask_is_plausible(mask: np.ndarray) -> bool:
    """A mask covering almost none or almost all of the frame has failed."""
    frac = float(mask.mean())
    return MIN_LEAF_FRACTION <= frac <= MAX_LEAF_FRACTION


# --------------------------------------------------------------------------- #
# Disk cache
# --------------------------------------------------------------------------- #
def cache_path(image_path: str, size: int, cache_dir: str | Path) -> Path:
    """
    Deterministic cache location for one image at one target size.

    The size is part of the key because masks are computed after the bilinear
    resize in decode_and_resize; a mask cached at 224 is wrong for any other
    input resolution, and silently so.
    """
    norm = str(image_path).replace("\\", "/")
    digest = hashlib.sha1(f"{norm}|{size}".encode("utf-8")).hexdigest()
    return Path(cache_dir) / digest[:2] / f"{digest}.png"


def compute_mask(image_path: str, size: int) -> np.ndarray:
    """Decode, resize and segment a single image. Returns a boolean mask."""
    raw = tf.io.read_file(image_path)
    img = tf.io.decode_image(raw, channels=3, expand_animations=False)
    img = tf.image.resize(img, [size, size], method="bilinear")
    arr = np.clip(img.numpy(), 0, 255).astype(np.uint8)
    return leaf_mask(arr)


def write_mask(mask: np.ndarray, out: Path) -> None:
    out.parent.mkdir(parents=True, exist_ok=True)
    png = tf.io.encode_png(mask.astype(np.uint8)[..., None] * 255)
    tf.io.write_file(str(out), png)


def build_cache(cfg: dict, splits: tuple[str, ...] = ("train", "val", "test"),
                force: bool = False, exclude: tuple[str, ...] = ()) -> dict:
    """
    Pre-compute and store masks for every image in the named splits.

    Reports how many masks were judged implausible. Those are kept rather than
    discarded - the training pipeline decides what to do with them, and an
    implausible mask there simply means the image is left unmodified.
    """
    size = cfg["data"]["image_size"]
    cache_dir = cfg["augment"]["background_replace"]["mask_cache_dir"]
    manifest = load_manifest(cfg)

    stats = {"computed": 0, "reused": 0, "implausible": 0, "failed": 0,
             "excluded": 0}
    fractions: list[float] = []

    for split in splits:
        entries = manifest[split]
        print(f"\n[{split}] {len(entries)} images", flush=True)
        for i, entry in enumerate(entries):
            path = entry[0] if isinstance(entry, (list, tuple)) else entry

            # Images with nothing leaf-shaped in them - the texture photographs
            # of the Not_tomato_leaf class - are skipped rather than segmented.
            # Otsu on a woven fabric returns a confident mask of nothing, and
            # compositing that onto soil would manufacture a chimera that is
            # neither texture nor leaf. With no cached mask, make_dataset()
            # leaves the image untouched, which is the behaviour wanted.
            if exclude and any(x in path.replace("\\", "/") for x in exclude):
                stats["excluded"] += 1
                continue

            out = cache_path(path, size, cache_dir)

            if out.exists() and not force:
                stats["reused"] += 1
                continue

            try:
                mask = compute_mask(path, size)
            except Exception as exc:                      # noqa: BLE001
                print(f"  [fail] {path}: {exc}", flush=True)
                stats["failed"] += 1
                continue

            fractions.append(float(mask.mean()))
            if not mask_is_plausible(mask):
                stats["implausible"] += 1

            write_mask(mask, out)
            stats["computed"] += 1

            if (i + 1) % 2000 == 0:
                print(f"  {i + 1}/{len(entries)}", flush=True)

    if fractions:
        stats["leaf_fraction_mean"] = round(float(np.mean(fractions)), 4)
        stats["leaf_fraction_p05"] = round(float(np.percentile(fractions, 5)), 4)
        stats["leaf_fraction_p95"] = round(float(np.percentile(fractions, 95)), 4)

    print("\n" + json.dumps(stats, indent=2))
    return stats


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("command", choices=["build-cache"])
    ap.add_argument("--split", choices=["train", "val", "test", "all"], default="all")
    ap.add_argument("--force", action="store_true", help="recompute existing masks")
    ap.add_argument("--config", default="configs/config.yaml")
    ap.add_argument("--exclude", default="",
                    help="comma-separated path substrings to skip, e.g. "
                         "data/negatives_train (images with no leaf in them)")
    args = ap.parse_args()

    cfg = load_config(args.config)
    splits = ("train", "val", "test") if args.split == "all" else (args.split,)
    exclude = tuple(x.strip() for x in args.exclude.split(",") if x.strip())
    build_cache(cfg, splits, force=args.force, exclude=exclude)


if __name__ == "__main__":
    main()
