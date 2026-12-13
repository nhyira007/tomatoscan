"""
Data pipeline for the tomato leaf disease study.

Design rules enforced here, each corresponding to a methodological requirement
in Chapter 3:

1. SPLIT BEFORE ANYTHING ELSE (Sec 3.2.3). The split manifest is built from
   raw file paths and written once. Augmentation and class balancing are applied
   downstream, to the training split only. This makes train/test leakage
   structurally impossible rather than merely unintended.

2. THE MANIFEST IS THE SPLIT. Every architecture, every seed and every
   evaluation reads artifacts/splits.json. Regenerating splits per run would
   make architectures incomparable.

3. NO OVERSAMPLING. Class imbalance is handled by class-weighted loss, so no
   image is ever duplicated across splits.

Usage:
    python -m src.data build      # one time: dedupe, split, write manifest
    python -m src.data inspect    # print class counts per split
"""
from __future__ import annotations

import json
import os
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import tensorflow as tf
import yaml

AUTOTUNE = tf.data.AUTOTUNE

# Standard ImageNet channel statistics, in [0, 1] units. Used by the
# EfficientNet-Lite0 checkpoint; see preprocess_fn.
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


# --------------------------------------------------------------------------- #
# Config
# --------------------------------------------------------------------------- #
def load_config(path: str = "configs/config.yaml") -> dict:
    with open(path) as fh:
        return yaml.safe_load(fh)


# --------------------------------------------------------------------------- #
# Split construction
# --------------------------------------------------------------------------- #
def _collect_files(raw_dir: Path, classes: list[str]) -> dict[str, list[str]]:
    """Return {class_name: [file paths]}, failing loudly on a missing class."""
    per_class: dict[str, list[str]] = {}
    for cls in classes:
        cls_dir = raw_dir / cls
        if not cls_dir.is_dir():
            raise FileNotFoundError(
                f"Expected class directory not found: {cls_dir}\n"
                f"Check that your PlantVillage download uses these exact folder "
                f"names. Several repackaged versions circulate with different "
                f"naming; rename them to match configs/config.yaml rather than "
                f"editing the config, so your class order stays stable."
            )
        files = sorted(
            str(p) for p in cls_dir.iterdir()
            if p.suffix.lower() in {".jpg", ".jpeg", ".png"}
        )
        if not files:
            raise ValueError(f"No images found in {cls_dir}")
        per_class[cls] = files
    return per_class


def _dedupe(per_class: dict[str, list[str]]) -> dict[str, list[str]]:
    """
    Remove exact and near-duplicate images by perceptual hash.

    PlantVillage contains near-duplicate frames from the same capture session.
    If two near-duplicates land on opposite sides of the split, test accuracy is
    inflated. This is a milder form of the leakage the split-first rule prevents,
    and it is worth removing explicitly.
    """
    try:
        import imagehash
        from PIL import Image
    except ImportError:
        print("[warn] imagehash/Pillow not installed - skipping dedupe. "
              "Install them; report in the thesis whether dedupe was applied.")
        return per_class

    cleaned, removed = {}, 0
    for cls, files in per_class.items():
        seen: set[str] = set()
        keep: list[str] = []
        for fp in files:
            try:
                h = str(imagehash.phash(Image.open(fp).convert("RGB")))
            except Exception as exc:                      # corrupt file
                print(f"[warn] unreadable, dropping: {fp} ({exc})")
                removed += 1
                continue
            if h in seen:
                removed += 1
                continue
            seen.add(h)
            keep.append(fp)
        cleaned[cls] = keep
    print(f"[dedupe] removed {removed} duplicate/corrupt images")
    return cleaned


def build_manifest(cfg: dict) -> dict:
    """Stratified split written once to disk. Deterministic given the seed."""
    raw_dir = Path(cfg["data"]["raw_dir"])
    classes = cfg["data"]["classes"]
    frac = cfg["data"]["split"]
    rng = np.random.default_rng(cfg["data"]["seed"])

    per_class = _dedupe(_collect_files(raw_dir, classes))

    manifest: dict = {"seed": cfg["data"]["seed"], "classes": classes,
                      "train": [], "val": [], "test": []}

    for cls_idx, cls in enumerate(classes):
        files = np.array(per_class[cls])
        rng.shuffle(files)
        n = len(files)
        n_train = int(round(frac["train"] * n))
        n_val = int(round(frac["val"] * n))

        for split, chunk in (
            ("train", files[:n_train]),
            ("val", files[n_train:n_train + n_val]),
            ("test", files[n_train + n_val:]),
        ):
            # Forward slashes, always. str(Path) yields backslashes on Windows,
            # and a manifest written there is then unusable anywhere else: on
            # Linux a backslash is an ordinary character in a filename, so
            # TensorFlow looks for a file literally called
            # "data\raw\PlantVillage-Tomato\..." and reports it missing.
            # Forward slashes resolve correctly on both platforms, so the
            # manifest stays portable between the training machine and a hosted
            # GPU runtime.
            manifest[split].extend([(Path(f).as_posix(), cls_idx) for f in chunk])

    out = Path(cfg["data"]["manifest"])
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(manifest, indent=2))
    print(f"[split] manifest written to {out}")
    return manifest


def load_manifest(cfg: dict) -> dict:
    path = Path(cfg["data"]["manifest"])
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found. Run `python -m src.data build` first. "
            "Do not let training scripts create splits on the fly."
        )
    return json.loads(path.read_text())


# --------------------------------------------------------------------------- #
# Preprocessing
# --------------------------------------------------------------------------- #
def preprocess_fn(architecture: str):
    """
    Return the normalisation used by the architecture's ImageNet pretraining.

    IMPORTANT: whatever this returns must be replicated exactly in
    ImagePreprocessor.kt on Android. A mismatch here is the most common cause
    of an app that scores far below the reported model accuracy. See Sec 3.6.
    """
    if architecture == "resnet50":
        # Keras ResNet50 uses 'caffe' mode: BGR order, mean-subtracted, no scaling.
        return tf.keras.applications.resnet50.preprocess_input

    if architecture == "efficientnet_lite0":
        # ImageNet mean/std standardisation: (x/255 - mean) / std.
        #
        # NOT [-1, 1]. The KerasHub checkpoint used for this backbone
        # (efficientnet_lite0_ra_imagenet) declares scale and offset in its
        # image_converter config that decode exactly to the ImageNet statistics
        # below - 1/(255 x 0.229) = 0.017125, -0.485/0.229 = -2.1179 - and
        # feeding it [-1, 1] inputs silently degrades the pretrained features.
        # Verified against the preset's own preprocessor.json.
        mean = tf.constant(IMAGENET_MEAN, dtype=tf.float32) * 255.0
        std = tf.constant(IMAGENET_STD, dtype=tf.float32) * 255.0
        return lambda x: (x - mean) / std

    # MobileNetV2: scale to [-1, 1].
    return lambda x: (x / 127.5) - 1.0


def decode_and_resize(path: tf.Tensor, size: int) -> tf.Tensor:
    img = tf.io.read_file(path)
    img = tf.io.decode_image(img, channels=3, expand_animations=False)
    img = tf.image.resize(img, [size, size], method="bilinear")
    return tf.cast(img, tf.float32)


# --------------------------------------------------------------------------- #
# Background replacement (Sec 3.4.3) - training split only
# --------------------------------------------------------------------------- #
def apply_background_replacement(img: tf.Tensor, mask_png: tf.Tensor,
                                 pool: tf.Tensor, probability: float,
                                 size: int) -> tf.Tensor:
    """
    Composite the leaf onto a background drawn from the pool, with probability
    `probability`. Leaf pixels are preserved exactly; only pixels outside the
    mask are replaced.

    The mask arrives as encoded PNG bytes rather than as an array because
    tf.io.decode_png is a native graph op, which keeps the map function
    parallel. An empty mask string means segmentation was never cached for this
    image, in which case the image passes through unmodified - that is the safe
    direction, since compositing against a mask that does not exist would
    destroy the leaf rather than the background.

    A mask covering almost none or almost all of the frame indicates failed
    segmentation and is likewise skipped, matching the exclusion rule the
    perturbation test applies in Sec 3.8.4.
    """
    def unchanged():
        return img

    def composite():
        mask = tf.io.decode_png(mask_png, channels=1)
        mask = tf.image.resize(mask, [size, size], method="nearest")
        keep = tf.cast(mask, tf.float32) / 255.0          # 1 on leaf, 0 elsewhere

        frac = tf.reduce_mean(keep)
        plausible = tf.logical_and(frac >= 0.05, frac <= 0.95)

        idx = tf.random.uniform([], 0, tf.shape(pool)[0], dtype=tf.int32)
        bg = tf.cast(tf.gather(pool, idx), tf.float32)

        # Flip the background independently of the leaf so a given pool image
        # does not always present the same way.
        bg = tf.cond(tf.random.uniform([]) < 0.5,
                     lambda: tf.image.flip_left_right(bg), lambda: bg)

        blended = img * keep + bg * (1.0 - keep)
        return tf.cond(plausible, lambda: blended, unchanged)

    has_mask = tf.greater(tf.strings.length(mask_png), 0)
    draw = tf.random.uniform([]) < probability
    return tf.cond(tf.logical_and(has_mask, draw), composite, unchanged)


# --------------------------------------------------------------------------- #
# Augmentation (training split only)
# --------------------------------------------------------------------------- #
def augment(img: tf.Tensor, acfg: dict, size: int) -> tf.Tensor:
    if acfg.get("hflip"):
        img = tf.image.random_flip_left_right(img)
    if acfg.get("vflip"):
        img = tf.image.random_flip_up_down(img)

    if acfg.get("rotation_deg"):
        # Quarter-turn rotation. For arbitrary-angle rotation use
        # tf.keras.layers.RandomRotation in the model's preprocessing head or
        # tensorflow_addons.image.rotate; both are heavier per step.
        img = tf.image.rot90(img, k=tf.random.uniform([], 0, 4, tf.int32))

    img = tf.image.random_brightness(img, acfg["brightness"] * 255.0)
    img = tf.image.random_contrast(img, 1 - acfg["contrast"], 1 + acfg["contrast"])
    img = tf.image.random_saturation(img, 1 - acfg["saturation"], 1 + acfg["saturation"])
    img = tf.image.random_hue(img, acfg["hue"])

    # Random resized crop: zoom in up to (1 - crop_scale_min), then restore size.
    scale = tf.random.uniform([], acfg["crop_scale_min"], 1.0)
    crop = tf.cast(tf.cast(size, tf.float32) * scale, tf.int32)
    img = tf.image.random_crop(img, [crop, crop, 3])
    img = tf.image.resize(img, [size, size], method="bilinear")

    return tf.clip_by_value(img, 0.0, 255.0)


# --------------------------------------------------------------------------- #
# Dataset builders
# --------------------------------------------------------------------------- #
def make_dataset(cfg: dict, split: str, architecture: str,
                 shuffle: bool | None = None, augment_data: bool | None = None,
                 batch: bool = True) -> tf.data.Dataset:
    manifest = load_manifest(cfg)
    entries = manifest[split]
    paths = [e[0] for e in entries]
    labels = [e[1] for e in entries]

    size = cfg["data"]["image_size"]
    n_classes = len(cfg["data"]["classes"])
    prep = preprocess_fn(architecture)

    # Defaults: only the training split is shuffled and augmented.
    if shuffle is None:
        shuffle = (split == "train")
    if augment_data is None:
        augment_data = (split == "train")

    # Background replacement is a training-split augmentation only, and is
    # prepared here rather than inside the map function so that the mask paths
    # and the background pool are resolved once per dataset instead of once
    # per image.
    bcfg = cfg.get("augment", {}).get("background_replace", {})
    bg_enabled = bool(bcfg.get("enabled")) and augment_data and split == "train"
    pool_tensor = None
    mask_paths: list[str] = []

    if bg_enabled:
        from src import backgrounds as _bg
        from src.segmentation import cache_path as _mask_cache_path

        pool_np = _bg.load_pool(bcfg["pool_dir"], size)
        _bg.assert_disjoint_from_test(pool_np)
        pool_tensor = tf.constant(pool_np, dtype=tf.uint8)

        # Mask paths are derived in Python, where the image paths are already
        # known. Doing it here keeps the hashing out of graph mode, where it
        # would need either tf.py_function or a reimplementation of SHA1.
        cache_dir = bcfg["mask_cache_dir"]
        missing = 0
        for pth in paths:
            mp = _mask_cache_path(pth, size, cache_dir)
            if mp.exists():
                mask_paths.append(str(mp))
            else:
                mask_paths.append("")        # read as "leave this image alone"
                missing += 1

        print(f"[bg-replace] pool={pool_np.shape[0]} images  "
              f"p={bcfg['probability']}  masks missing={missing}/{len(paths)}")
        if missing == len(paths):
            raise RuntimeError(
                "Background replacement is enabled but no cached masks were "
                "found. Run: python -m src.segmentation build-cache --split train"
            )

    if bg_enabled:
        ds = tf.data.Dataset.from_tensor_slices((paths, labels, mask_paths))
    else:
        ds = tf.data.Dataset.from_tensor_slices((paths, labels))

    if shuffle:
        ds = ds.shuffle(len(paths), seed=cfg["data"]["seed"],
                        reshuffle_each_iteration=True)

    probability = float(bcfg.get("probability", 0.0))

    def _load(path, label):
        img = decode_and_resize(path, size)
        if augment_data:
            img = augment(img, cfg["augment"], size)
        return prep(img), tf.one_hot(label, n_classes)

    def _load_bg(path, label, mask_path):
        img = decode_and_resize(path, size)
        # Composite BEFORE the geometric and photometric augmentation, so that
        # flips, rotation and cropping act on the finished scene and the
        # substituted background receives the same colour jitter as the leaf.
        # Compositing afterwards would leave an unjittered background pasted
        # behind a jittered leaf, which is itself a detectable cue.
        mask_png = tf.cond(
            tf.greater(tf.strings.length(mask_path), 0),
            lambda: tf.io.read_file(mask_path),
            lambda: tf.constant("", dtype=tf.string),
        )
        img = apply_background_replacement(img, mask_png, pool_tensor,
                                           probability, size)
        img = augment(img, cfg["augment"], size)
        return prep(img), tf.one_hot(label, n_classes)

    ds = ds.map(_load_bg if bg_enabled else _load, num_parallel_calls=AUTOTUNE)
    if batch:
        ds = ds.batch(cfg["train"]["batch_size"])
    return ds.prefetch(AUTOTUNE)


def make_field_dataset(cfg: dict, architecture: str) -> tf.data.Dataset | None:
    """
    Ghanaian field validation set (Sec 3.2.2). Test-only, never trained on,
    never used for hyperparameter selection.
    """
    field_dir = Path(cfg["data"]["field_dir"])
    if not field_dir.is_dir():
        print(f"[info] no field set at {field_dir} - skipping RQ4 evaluation")
        return None

    classes = cfg["data"]["classes"]
    size = cfg["data"]["image_size"]
    prep = preprocess_fn(architecture)

    paths, labels = [], []
    for i, cls in enumerate(classes):
        d = field_dir / cls
        if not d.is_dir():
            continue                       # class not observed in the field
        for p in sorted(d.iterdir()):
            if p.suffix.lower() in {".jpg", ".jpeg", ".png"}:
                paths.append(str(p))
                labels.append(i)

    if not paths:
        return None
    print(f"[field] {len(paths)} images across "
          f"{len(set(labels))} observed classes")

    ds = tf.data.Dataset.from_tensor_slices((paths, labels))
    ds = ds.map(
        lambda p, l: (prep(decode_and_resize(p, size)),
                      tf.one_hot(l, len(classes))),
        num_parallel_calls=AUTOTUNE,
    )
    return ds.batch(cfg["train"]["batch_size"]).prefetch(AUTOTUNE)


def class_weights(cfg: dict) -> dict[int, float]:
    """Inverse-frequency weights, normalised to mean 1.0 (Sec 3.2.5)."""
    manifest = load_manifest(cfg)
    counts = Counter(label for _, label in manifest["train"])
    total = sum(counts.values())
    k = len(counts)
    raw = {c: total / (k * n) for c, n in counts.items()}
    mean = sum(raw.values()) / k
    return {c: w / mean for c, w in raw.items()}


def representative_dataset(cfg: dict, architecture: str, n: int):
    """Generator of unbatched samples for INT8 PTQ calibration (Sec 3.5, C1)."""
    ds = make_dataset(cfg, "train", architecture,
                      shuffle=True, augment_data=False, batch=False)
    for img, _ in ds.take(n):
        yield [tf.expand_dims(img, 0)]


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def _inspect(cfg: dict) -> None:
    manifest = load_manifest(cfg)
    classes = cfg["data"]["classes"]
    table = defaultdict(dict)
    for split in ("train", "val", "test"):
        for _, label in manifest[split]:
            table[classes[label]][split] = table[classes[label]].get(split, 0) + 1

    print(f"\n{'class':<52}{'train':>8}{'val':>8}{'test':>8}{'total':>8}")
    print("-" * 84)
    grand = 0
    for cls in classes:
        r = table[cls]
        tot = sum(r.values())
        grand += tot
        print(f"{cls:<52}{r.get('train',0):>8}{r.get('val',0):>8}"
              f"{r.get('test',0):>8}{tot:>8}")
    print("-" * 84)
    print(f"{'TOTAL':<52}{'':>8}{'':>8}{'':>8}{grand:>8}")
    print("\nPaste this table into Chapter 3 Sec 3.2.1 - report YOUR counts, "
          "not figures quoted from other papers.\n")


if __name__ == "__main__":
    cfg = load_config()
    cmd = sys.argv[1] if len(sys.argv) > 1 else "build"
    if cmd == "build":
        build_manifest(cfg)
        _inspect(cfg)
    elif cmd == "inspect":
        _inspect(cfg)
    else:
        print(__doc__)
        sys.exit(1)
