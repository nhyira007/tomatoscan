"""
Background-perturbation robustness test (Chapter 3, Sec 3.8.4).

The question this answers is stated in Sec 2.6.3 and, on the evidence of the
review, has not been examined in this literature:

    If a network's accuracy depends partly on background artefacts, and
    compression reduces representational capacity, does compression
    preferentially preserve the shortcut or the pathological signal?

Noyan (2022) showed that a classifier trained on eight PlantVillage background
pixels - carrying no pathological information whatsoever - reaches 49.0%
accuracy against a 2.6% chance baseline. The dataset therefore contains
capture-condition signatures correlated with class label, and a model is under
no obligation to ignore them.

Method. Each test image is segmented into leaf and background, the background is
replaced, and accuracy is remeasured. A model relying on pathology should be
largely unaffected; a model relying on session signatures should degrade. Running
this for every compression configuration and comparing the degradation answers
the question above.

What this is not. Segmentation here is a colour-statistics heuristic, viable only
because PlantVillage backgrounds are uniform by construction. It would not
transfer to field imagery, and it is not offered as a segmentation method. Its
adequacy is checked by reporting the leaf-area fraction distribution, and images
whose segmentation is implausible are excluded rather than silently perturbed.

Usage:
    python -m src.perturb --model artifacts/tflite/mobilenetv2_seed42/c1_int8_ptq.tflite \\
                          --arch mobilenetv2
    python -m src.perturb --sweep            # every converted artefact
"""
from __future__ import annotations

import argparse
import glob
import json
from pathlib import Path

import numpy as np
import tensorflow as tf

from src.data import load_config, preprocess_fn

# Segmentation now lives in src/segmentation.py so that training-time
# background replacement (Sec 3.4.3) and this test share one implementation.
# If they diverged, the augmentation would be compositing against different
# masks from the ones this test measures robustness with, and the comparison
# between baseline and augmented models would not be meaningful. Re-exported
# here so existing callers and the thesis text continue to refer to
# perturb.leaf_mask.
from src.segmentation import (                                   # noqa: F401
    MAX_LEAF_FRACTION,
    MIN_LEAF_FRACTION,
    leaf_mask,
)

RNG = np.random.default_rng(20260814)


# --------------------------------------------------------------------------- #
# Perturbations
# --------------------------------------------------------------------------- #
def _texture(h: int, w: int, base: tuple[int, int, int]) -> np.ndarray:
    """
    Coarse blotchy field standing in for soil or canopy litter.

    The variation is generated on a single channel and applied to all three, so
    it reads as light and shade over a surface of constant hue. Drawing noise
    independently per channel instead produces chromatic confetti, which is not
    a natural background at all: it would test robustness to saturated colour
    noise rather than to a plausible substitute scene, and would overstate the
    measured degradation.
    """
    lo_h, lo_w = max(h // 16, 2), max(w // 16, 2)
    luma = RNG.normal(0.0, 1.0, size=(lo_h, lo_w, 1))
    up = tf.image.resize(luma[None, ...], [h, w], method="bicubic")[0].numpy()

    field = np.array(base, dtype=np.float32)[None, None, :] + up * 30.0
    # Slight per-pixel grain, shared across channels for the same reason.
    field += RNG.normal(0.0, 4.0, size=(h, w, 1))
    return np.clip(field, 0, 255).astype(np.uint8)


def perturb(img: np.ndarray, mask: np.ndarray, mode: str) -> np.ndarray:
    """Replace everything outside `mask`, leaving leaf pixels untouched."""
    h, w, _ = img.shape
    if mode == "uniform":
        bg = np.full_like(img, 128)
    elif mode == "noise":
        bg = RNG.integers(0, 256, size=img.shape, dtype=np.uint8)
    elif mode == "soil":
        bg = _texture(h, w, (110, 84, 62))
    elif mode == "foliage":
        bg = _texture(h, w, (58, 92, 46))
    else:
        raise ValueError(f"unknown perturbation mode: {mode}")

    out = img.copy()
    out[~mask] = bg[~mask]
    return out


MODES = ("none", "uniform", "noise", "soil", "foliage")


# --------------------------------------------------------------------------- #
# Evaluation
# --------------------------------------------------------------------------- #
def _load_test(cfg: dict, tomato_only: bool = False) -> list[tuple[str, int]]:
    """
    Test-split paths and labels.

    `tomato_only` keeps just the classes named Tomato___*. It exists for the
    eleven-class manifest, whose test split also holds 482 Not_tomato_leaf
    images - pepper and potato leaves and fabric textures. Measuring "accuracy
    with the background replaced" over those would not be the same experiment:
    this test asks whether a tomato diagnosis survives a change of background,
    and a swatch of woven fabric has no diagnosis to survive. Restricting to the
    2,398 tomato images keeps the figure comparable with the ten-class arms.
    """
    manifest = json.loads(Path(cfg["data"]["manifest"]).read_text())
    classes = manifest.get("classes", cfg["data"]["classes"])
    items = [(e[0], int(e[1])) if isinstance(e, (list, tuple)) else (e, -1)
             for e in manifest["test"]]
    if tomato_only:
        items = [(p, y) for p, y in items
                 if 0 <= y < len(classes) and classes[y].startswith("Tomato___")]
    return items


def evaluate_under_perturbation(model_path: str, arch: str, cfg: dict,
                                limit: int | None = None,
                                tomato_only: bool = False) -> dict:
    size = cfg["data"]["image_size"]
    prep = preprocess_fn(arch)

    interp = tf.lite.Interpreter(model_path=model_path)
    interp.allocate_tensors()
    inp_d, out_d = interp.get_input_details()[0], interp.get_output_details()[0]

    def predict(arr_uint8: np.ndarray) -> int:
        x = prep(tf.constant(arr_uint8, dtype=tf.float32))[None, ...].numpy()
        if inp_d["dtype"] in (np.int8, np.uint8):
            scale, zero = inp_d["quantization"]
            lo, hi = (-128, 127) if inp_d["dtype"] == np.int8 else (0, 255)
            x = np.clip(np.round(x / scale + zero), lo, hi)
        interp.set_tensor(inp_d["index"], x.astype(inp_d["dtype"]))
        interp.invoke()
        out = interp.get_tensor(out_d["index"])[0].astype(np.float32)
        if out_d["dtype"] in (np.int8, np.uint8):
            scale, zero = out_d["quantization"]
            out = scale * (out - zero)
        return int(np.argmax(out))

    items = _load_test(cfg, tomato_only=tomato_only)
    if limit:
        items = items[:limit]

    correct = {m: 0 for m in MODES}
    counted = 0
    skipped = 0
    leaf_fractions: list[float] = []

    for path, label in items:
        raw = tf.io.read_file(path)
        img = tf.io.decode_image(raw, channels=3, expand_animations=False)
        img = tf.image.resize(img, [size, size], method="bilinear")
        arr = np.clip(img.numpy(), 0, 255).astype(np.uint8)

        mask = leaf_mask(arr)
        frac = float(mask.mean())
        leaf_fractions.append(frac)

        # A failed segmentation would perturb leaf tissue, or nothing at all;
        # either way the resulting accuracy would not measure what is intended.
        if not (MIN_LEAF_FRACTION <= frac <= MAX_LEAF_FRACTION):
            skipped += 1
            continue

        counted += 1
        for mode in MODES:
            view = arr if mode == "none" else perturb(arr, mask, mode)
            if predict(view) == label:
                correct[mode] += 1

    acc = {m: (correct[m] / counted if counted else 0.0) for m in MODES}
    return {
        "model": model_path,
        "architecture": arch,
        "n_evaluated": counted,
        "n_skipped_segmentation": skipped,
        "leaf_fraction_mean": round(float(np.mean(leaf_fractions)), 4),
        "leaf_fraction_p05": round(float(np.percentile(leaf_fractions, 5)), 4),
        "leaf_fraction_p95": round(float(np.percentile(leaf_fractions, 95)), 4),
        "tomato_classes_only": bool(tomato_only),
        "accuracy": {m: round(acc[m], 4) for m in MODES},
        "drop_from_unperturbed": {
            m: round(acc["none"] - acc[m], 4) for m in MODES if m != "none"
        },
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", help="path to a .tflite artefact")
    ap.add_argument("--arch", help="architecture, selects preprocessing")
    ap.add_argument("--sweep", action="store_true",
                    help="evaluate every artefact under artifacts/tflite/")
    ap.add_argument("--limit", type=int, default=None,
                    help="evaluate only the first N test images (smoke test)")
    ap.add_argument("--config", default="configs/config.yaml")
    ap.add_argument("--tomato-only", action="store_true",
                    help="restrict to Tomato___* classes; use with the "
                         "eleven-class manifest so the figure stays "
                         "comparable with the ten-class arms")
    args = ap.parse_args()

    cfg = load_config(args.config)
    out_dir = Path(cfg["paths"]["reports"])
    out_dir.mkdir(parents=True, exist_ok=True)

    targets: list[tuple[str, str]] = []
    if args.sweep:
        for path in sorted(glob.glob("artifacts/tflite/*/*.tflite")):
            arch = Path(path).parent.name.rsplit("_seed", 1)[0]
            targets.append((path, arch))
    elif args.model:
        targets.append((args.model, args.arch or "mobilenetv2"))
    else:
        ap.error("give --model or --sweep")

    for path, arch in targets:
        print(f"\n=== {path} ({arch}) ===", flush=True)
        res = evaluate_under_perturbation(path, arch, cfg, args.limit,
                                          tomato_only=args.tomato_only)
        stem = Path(path).parent.name + "_" + Path(path).stem
        (out_dir / f"perturb_{stem}.json").write_text(json.dumps(res, indent=2))

        a = res["accuracy"]
        print(f"  evaluated {res['n_evaluated']}, skipped {res['n_skipped_segmentation']} "
              f"(leaf fraction mean {res['leaf_fraction_mean']:.3f})")
        for m in MODES:
            tail = "" if m == "none" else f"   drop {res['drop_from_unperturbed'][m]:+.4f}"
            print(f"  {m:<9} {a[m]:.4f}{tail}")


if __name__ == "__main__":
    main()
