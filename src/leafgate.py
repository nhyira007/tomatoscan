"""
Python port of the Android LeafGate, for offline measurement of the deployed
rejection pipeline (Sec 3.7.4).

This is a PORT, not a reimplementation. Every constant and comparison below is
copied from android/app/src/main/java/gh/ug/tomatoscan/domain/LeafGate.kt and
must stay identical to it; if the two drift, the numbers reported here stop
describing the app that was shipped. Nothing in this module may be "improved".

WHICH BITMAP THE GATE SEES
--------------------------
Traced through the Kotlin before porting, because getting this wrong would
invalidate every figure:

    CameraFragment.analyse()      -> centreCropSquare(imageProxyToBitmap(proxy))
    CameraFragment gallery path   -> centreCropSquare(decodeWithExifOrientation(..))
                                        |
                                        v
    ClassificationViewModel.evaluate(bitmap)
        LeafGate.assess(bitmap)            <-- the centre-cropped square,
        c.classify(bitmap)                     at NATIVE resolution
            ImagePreprocessor.toModelInput(..) <-- resize to 224 happens HERE

So the gate runs on the centre-cropped square BEFORE any resize to 224x224.
This module therefore crops to a centre square and leaves the resolution alone.
Running the gate on a 224x224 thumbnail instead would change both the sampled
pixel population and the stride phase, and would not be the shipped behaviour.

DECISION ORDER
--------------
ClassificationViewModel.evaluate() checks, in this order:

    1. !gate.looksLikeFoliage      -> NoLeaf
    2. !result.isConfident         -> Uncertain     (top-1 < 0.60)
    3. LeafGate.entropyTooHigh     -> Uncertain     (normalised entropy > 0.80)
    4. otherwise                   -> Success       (disease name shown)

Note that CONFIDENCE IS TESTED BEFORE ENTROPY, which is the reverse of the
order in which the two checks are usually described. It matters only for
attribution - an image failing both is counted against confidence, not entropy
- so this module reports the app-order attribution and the independent
per-check rates side by side.
"""
from __future__ import annotations

import numpy as np

# --------------------------------------------------------------------------- #
# Constants - mirrored from LeafGate.kt. Do not tune.
# --------------------------------------------------------------------------- #
MIN_GREEN_FRACTION = np.float32(0.18)
MIN_PLANT_HUE_FRACTION = np.float32(0.45)
MAX_NORMALISED_ENTROPY = np.float32(0.80)
STRIDE = 4

# TomatoClassifier.DEFAULT_CONFIDENCE_THRESHOLD
CONFIDENCE_THRESHOLD = np.float32(0.60)


def centre_crop_square(img: np.ndarray) -> np.ndarray:
    """ImagePreprocessor.centreCropSquare - integer division, as in Kotlin."""
    h, w = img.shape[:2]
    side = min(w, h)
    x = (w - side) // 2
    y = (h - side) // 2
    return img[y:y + side, x:x + side]


def rgb_to_hsv(r: np.ndarray, g: np.ndarray, b: np.ndarray
               ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    android.graphics.Color.RGBToHSV, vectorised.

    Android delegates to Skia's SkRGBToHSV: hue in [0,360), saturation and
    value in [0,1], computed from the 0-255 integer channels. Reproduced here
    including the max==0 and delta==0 special cases, since those decide the
    outcome for black and for perfectly grey pixels, which real frames contain
    in quantity (letterboxing, blown highlights, deep shadow).
    """
    r = r.astype(np.int16)
    g = g.astype(np.int16)
    b = b.astype(np.int16)

    mx = np.maximum(np.maximum(r, g), b)
    mn = np.minimum(np.minimum(r, g), b)
    delta = (mx - mn).astype(np.float32)

    value = mx.astype(np.float32) / np.float32(255.0)

    sat = np.where(mx > 0, delta / np.maximum(mx.astype(np.float32),
                                              np.float32(1.0)),
                   np.float32(0.0)).astype(np.float32)

    safe = np.where(delta > 0, delta, np.float32(1.0))
    hue = np.where(
        mx == r, (g - b).astype(np.float32) / safe,
        np.where(mx == g,
                 np.float32(2.0) + (b - r).astype(np.float32) / safe,
                 np.float32(4.0) + (r - g).astype(np.float32) / safe),
    ).astype(np.float32)
    hue = hue * np.float32(60.0)
    hue = np.where(hue < 0, hue + np.float32(360.0), hue).astype(np.float32)
    hue = np.where(delta > 0, hue, np.float32(0.0)).astype(np.float32)

    return hue, sat, value


def assess(img: np.ndarray) -> dict:
    """
    LeafGate.assess(). `img` is a uint8 RGB array that has ALREADY been
    centre-cropped, matching what the app hands in.

    The stride walks the flattened row-major pixel array exactly as the Kotlin
    walks the IntArray returned by Bitmap.getPixels(), so the same pixels are
    sampled - not merely the same proportion of them.
    """
    flat = img.reshape(-1, 3)[::STRIDE]
    counted = flat.shape[0]
    if counted == 0:
        return {"looks_like_foliage": False, "green_fraction": 0.0,
                "plant_hue_fraction": 0.0, "mean_saturation": 0.0}

    r, g, b = flat[:, 0], flat[:, 1], flat[:, 2]
    hue, sat, value = rgb_to_hsv(r, g, b)

    ri, gi, bi = r.astype(np.int16), g.astype(np.int16), b.astype(np.int16)

    # if (g > r && g > b && sat >= 0.15f && value in 0.08f..0.98f) green++
    green = np.count_nonzero(
        (gi > ri) & (gi > bi)
        & (sat >= np.float32(0.15))
        & (value >= np.float32(0.08)) & (value <= np.float32(0.98))
    )

    # if (hue in 20f..170f && sat >= 0.20f && value in 0.10f..0.98f) plantHue++
    plant_hue = np.count_nonzero(
        (hue >= np.float32(20.0)) & (hue <= np.float32(170.0))
        & (sat >= np.float32(0.20))
        & (value >= np.float32(0.10)) & (value <= np.float32(0.98))
    )

    green_frac = np.float32(green) / np.float32(counted)
    plant_frac = np.float32(plant_hue) / np.float32(counted)
    mean_sat = np.float32(sat.sum()) / np.float32(counted)

    looks = bool(green_frac >= MIN_GREEN_FRACTION
                 or plant_frac >= MIN_PLANT_HUE_FRACTION)

    return {"looks_like_foliage": looks,
            "green_fraction": float(green_frac),
            "plant_hue_fraction": float(plant_frac),
            "mean_saturation": float(mean_sat),
            "counted": int(counted)}


def normalised_entropy(probs: np.ndarray) -> float:
    """
    LeafGate.normalisedEntropy(). Renormalises by the sum first, exactly as the
    Kotlin does - the dequantised INT8 output does not sum to precisely 1, and
    skipping that step would shift the entropy slightly on every image.
    """
    p = np.asarray(probs, dtype=np.float32)
    if p.size == 0:
        return 1.0
    total = np.float32(p[p > 0].sum())
    if total <= 0:
        return 1.0
    q = p / total
    q = q[q > 0]
    entropy = float(-(q.astype(np.float64) * np.log(q.astype(np.float64))).sum())
    return float(entropy / np.log(float(p.size)))


def entropy_too_high(probs: np.ndarray) -> bool:
    return normalised_entropy(probs) > float(MAX_NORMALISED_ENTROPY)


def decide(gate_looks: bool, probs: np.ndarray) -> str:
    """
    ClassificationViewModel.evaluate(), returning which branch the app takes:
    "no_leaf" | "uncertain_confidence" | "uncertain_entropy" | "shown".
    Order is the Kotlin's, confidence before entropy.
    """
    if not gate_looks:
        return "no_leaf"
    top1 = float(np.max(probs)) if np.size(probs) else 0.0
    if not (top1 >= float(CONFIDENCE_THRESHOLD)):
        return "uncertain_confidence"
    if entropy_too_high(probs):
        return "uncertain_entropy"
    return "shown"
