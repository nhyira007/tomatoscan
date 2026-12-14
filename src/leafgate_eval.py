"""
Measurement of the deployed rejection pipeline (Sec 3.7.4).

Runs the app's full decision path offline, over four image sets, and reports
where each image is stopped. Nothing here tunes anything: the thresholds are
imported from src.leafgate, which mirrors LeafGate.kt, and the point of the
exercise is to find out what the shipped values actually do.

THE PIPELINE, AS THE APP RUNS IT
--------------------------------
    centre-crop square (native resolution)
        -> LeafGate.assess()        reject -> "No leaf"
        -> resize 224, MobileNetV2 INT8 PTQ seed 42
        -> top-1 < 0.60             reject -> "Uncertain"
        -> normalised entropy > 0.80 reject -> "Uncertain"
        -> otherwise                       -> disease name shown

Confidence is tested BEFORE entropy, which is the order in
ClassificationViewModel.evaluate() and the reverse of how the two checks are
usually described. Attribution therefore differs from the usual description for
any image that fails both, so this script reports two things side by side:

  * app-order attribution  - mutually exclusive, sums to 100%, what users get
  * independent rates      - how often each check fires on its own, ignoring
                             the other, which is what you need to judge whether
                             a check is earning its place

THE FOUR SETS
-------------
  a. PlantVillage test split      in-distribution, labelled
  b. PlantDoc tomato subset       out-of-distribution tomato, labelled
  c. PlantDoc non-tomato classes  real green leaves that are NOT tomato
  d. data/negatives/              non-plant photographs, skipped if absent

(c) is the set that matters most for the gate's honesty. The gate keys on
foliage colour, so it cannot distinguish a tomato leaf from an apple leaf, and
every image it passes becomes a confident tomato diagnosis of a non-tomato
plant. For (c) and (d) there is no correct class, so "shown a disease name" is
a false accept outright.

Usage:
    python -m src.leafgate_eval
"""
from __future__ import annotations

import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import tensorflow as tf

from src.data import load_config, preprocess_fn
from src.leafgate import (CONFIDENCE_THRESHOLD, MAX_NORMALISED_ENTROPY,
                          MIN_GREEN_FRACTION, MIN_PLANT_HUE_FRACTION,
                          assess, centre_crop_square, entropy_too_high,
                          normalised_entropy)

MODEL = "artifacts/tflite/mobilenetv2_seed42/c1_int8_ptq.tflite"
ARCH = "mobilenetv2"


# --------------------------------------------------------------------------- #
# Model
# --------------------------------------------------------------------------- #
class Classifier:
    """TomatoClassifier.classify(), minus the Android plumbing."""

    def __init__(self, model_path: str, arch: str, size: int):
        self.interp = tf.lite.Interpreter(model_path=model_path)
        self.interp.allocate_tensors()
        self.inp = self.interp.get_input_details()[0]
        self.out = self.interp.get_output_details()[0]
        self.prep = preprocess_fn(arch)
        self.size = size

    def probs(self, img_uint8: np.ndarray) -> np.ndarray:
        img = tf.image.resize(tf.constant(img_uint8), [self.size, self.size],
                              method="bilinear")
        x = self.prep(tf.cast(img, tf.float32))[None, ...].numpy()

        if self.inp["dtype"] in (np.int8, np.uint8):
            scale, zero = self.inp["quantization"]
            lo, hi = (-128, 127) if self.inp["dtype"] == np.int8 else (0, 255)
            x = np.clip(np.round(x / scale + zero), lo, hi)
        self.interp.set_tensor(self.inp["index"], x.astype(self.inp["dtype"]))
        self.interp.invoke()

        p = self.interp.get_tensor(self.out["index"])[0].astype(np.float32)
        if self.out["dtype"] in (np.int8, np.uint8):
            scale, zero = self.out["quantization"]
            p = scale * (p - zero)
        return p


def load_rgb(path: Path) -> np.ndarray | None:
    try:
        raw = tf.io.read_file(str(path))
        img = tf.io.decode_image(raw, channels=3, expand_animations=False)
        return img.numpy().astype(np.uint8)
    except Exception:                                     # noqa: BLE001
        return None


# --------------------------------------------------------------------------- #
# One set
# --------------------------------------------------------------------------- #
def run_set(name: str, items: list[tuple[Path, int | None]],
            clf: Classifier, classes: list[str], labelled: bool,
            min_green: float = float(MIN_GREEN_FRACTION),
            min_hue: float = float(MIN_PLANT_HUE_FRACTION),
            use_entropy: bool = True,
            reject_index: int | None = None) -> dict:
    """
    `items` pairs each path with its class index, or None where the set has no
    correct answer (non-tomato leaves, non-plant photographs).

    The four keyword arguments exist so the eleven-class model can be measured
    under the decision rule it is actually meant to run with, without editing
    src/leafgate.py - that file mirrors LeafGate.kt line for line and is the
    evidence that these numbers describe the shipped app, so it stays untouched.
    assess() already returns both colour fractions, so a different threshold is
    applied to its output rather than inside it.

      min_green / min_hue  thresholds for the colour gate
      use_entropy          False drops the entropy check entirely
      reject_index         a class index whose prediction counts as a rejection
                           rather than a diagnosis (the Not_tomato_leaf class)
    """
    outcomes = Counter()
    per_class_total = Counter()
    per_class_gate_reject = Counter()
    shown_correct = shown_total = 0
    unreadable = 0

    # Independent of the app's ordering.
    n_scored = 0            # reached the model at all
    n_low_conf = 0
    n_high_entropy = 0
    n_both = 0

    green_fracs: list[float] = []

    for path, label in items:
        img = load_rgb(path)
        if img is None or img.size == 0:
            unreadable += 1
            continue

        if labelled and label is not None:
            per_class_total[label] += 1

        square = centre_crop_square(img)
        gate = assess(square)
        green_fracs.append(gate["green_fraction"])

        looks = (gate["green_fraction"] >= min_green
                 or gate["plant_hue_fraction"] >= min_hue)

        if not looks:
            outcomes["gate_rejected"] += 1
            if labelled and label is not None:
                per_class_gate_reject[label] += 1
            continue

        probs = clf.probs(square)
        n_scored += 1
        top1 = float(np.max(probs))
        pred = int(np.argmax(probs))
        low_conf = top1 < float(CONFIDENCE_THRESHOLD)
        high_ent = entropy_too_high(probs) if use_entropy else False
        if low_conf:
            n_low_conf += 1
        if high_ent:
            n_high_entropy += 1
        if low_conf and high_ent:
            n_both += 1

        # App order: confidence first, then entropy. The not-a-tomato-leaf
        # prediction is checked before either, because it is a decision the
        # model has made rather than a doubt about the one it made.
        if reject_index is not None and pred == reject_index:
            outcomes["class_rejected"] += 1
        elif low_conf:
            outcomes["confidence_rejected"] += 1
        elif high_ent:
            outcomes["entropy_rejected"] += 1
        else:
            outcomes["shown"] += 1
            shown_total += 1
            if labelled and label is not None and pred == label:
                shown_correct += 1

    n = sum(outcomes.values())
    pct = lambda k: round(100.0 * outcomes[k] / n, 2) if n else 0.0   # noqa: E731

    result = {
        "set": name,
        "n_images": n,
        "n_unreadable": unreadable,
        "app_order_outcome_pct": {
            "gate_rejected": pct("gate_rejected"),
            "class_rejected": pct("class_rejected"),
            "confidence_rejected": pct("confidence_rejected"),
            "entropy_rejected": pct("entropy_rejected"),
            "shown_a_disease_name": pct("shown"),
        },
        "app_order_outcome_counts": {
            "gate_rejected": outcomes["gate_rejected"],
            "class_rejected": outcomes["class_rejected"],
            "confidence_rejected": outcomes["confidence_rejected"],
            "entropy_rejected": outcomes["entropy_rejected"],
            "shown_a_disease_name": outcomes["shown"],
        },
        "total_rejected_pct": round(
            pct("gate_rejected") + pct("class_rejected")
            + pct("confidence_rejected") + pct("entropy_rejected"), 2),
        "independent_of_order": {
            "n_reached_model": n_scored,
            "pct_of_scored_below_confidence": (
                round(100.0 * n_low_conf / n_scored, 2) if n_scored else 0.0),
            "pct_of_scored_above_entropy": (
                round(100.0 * n_high_entropy / n_scored, 2) if n_scored else 0.0),
            "pct_of_scored_failing_both": (
                round(100.0 * n_both / n_scored, 2) if n_scored else 0.0),
        },
        "green_fraction_mean": round(float(np.mean(green_fracs)), 4) if green_fracs else None,
    }

    if labelled:
        result["accuracy_on_shown"] = (
            round(shown_correct / shown_total, 4) if shown_total else None)
        result["n_shown"] = shown_total
        result["n_shown_correct"] = shown_correct
        result["gate_rejection_by_class"] = {
            classes[c]: {
                "n": per_class_total[c],
                "gate_rejected": per_class_gate_reject[c],
                "pct": round(100.0 * per_class_gate_reject[c] / per_class_total[c], 2)
                if per_class_total[c] else 0.0,
            }
            for c in sorted(per_class_total)
        }
    else:
        # No correct class exists: anything shown is a false accept.
        result["false_accept_pct"] = result["app_order_outcome_pct"]["shown_a_disease_name"]

    return result


# --------------------------------------------------------------------------- #
# Set construction
# --------------------------------------------------------------------------- #
def plantvillage_test(cfg: dict) -> list[tuple[Path, int | None]]:
    manifest = json.loads(Path(cfg["data"]["manifest"]).read_text())
    return [(Path(e[0]), int(e[1])) for e in manifest["test"]]


def plantdoc_tomato(classes: list[str]) -> list[tuple[Path, int | None]]:
    idx = {c: i for i, c in enumerate(classes)}
    root = Path("data/plantdoc-tomato")
    out: list[tuple[Path, int | None]] = []
    for d in sorted(root.iterdir()) if root.is_dir() else []:
        if not d.is_dir() or d.name not in idx:
            continue
        for f in sorted(d.iterdir()):
            if f.is_file():
                out.append((f, idx[d.name]))
    return out


def unlabelled_dir(root: Path) -> list[tuple[Path, int | None]]:
    if not root.is_dir():
        return []
    return [(f, None) for f in sorted(root.rglob("*"))
            if f.is_file() and f.suffix.lower() in
            {".jpg", ".jpeg", ".png", ".bmp", ".webp"}]


# --------------------------------------------------------------------------- #
# Loosened colour gate, for the eleven-class model only.
#
# With a Not_tomato_leaf class, the colour gate no longer has to carry the
# whole burden of refusing non-leaves - the model itself can say "that is not a
# tomato leaf", which it can do for a blighted leaf on dark soil where the
# original gate could not. What is left for the gate is the case the model
# cannot help with: a frame with no vegetation in it at all, pointed at a wall,
# a hand or the sky, where any classification is meaningless.
#
# So the thresholds drop from 0.18/0.45 to the values below: an image passes if
# as little as 2% of sampled pixels are green, or 5% fall in the plant-hue band.
# That still rejects a blank wall, and admits nearly anything with a plant in
# it. The figures are reported in the output so the change is visible.
LOOSE_MIN_GREEN = 0.02
LOOSE_MIN_PLANT_HUE = 0.05


def main() -> None:
    import argparse

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", default=MODEL, help="path to a .tflite artefact")
    ap.add_argument("--arch", default=ARCH)
    ap.add_argument("--config", default="configs/config.yaml")
    ap.add_argument("--out", default="leafgate_eval",
                    help="report basename under the config's reports dir")
    ap.add_argument("--loose-gate", action="store_true",
                    help=f"colour gate at {LOOSE_MIN_GREEN}/{LOOSE_MIN_PLANT_HUE} "
                         "instead of the shipped 0.18/0.45")
    ap.add_argument("--no-entropy", action="store_true",
                    help="drop the entropy check (it rejects nothing in practice)")
    ap.add_argument("--reject-class", default=None,
                    help="class name whose prediction counts as a rejection, "
                         "e.g. Not_tomato_leaf")
    args = ap.parse_args()

    cfg = load_config(args.config)
    classes = cfg["data"]["classes"]
    clf = Classifier(args.model, args.arch, cfg["data"]["image_size"])

    min_green = LOOSE_MIN_GREEN if args.loose_gate else float(MIN_GREEN_FRACTION)
    min_hue = (LOOSE_MIN_PLANT_HUE if args.loose_gate
               else float(MIN_PLANT_HUE_FRACTION))
    use_entropy = not args.no_entropy

    reject_index = None
    if args.reject_class:
        if args.reject_class not in classes:
            raise SystemExit(
                f"--reject-class {args.reject_class!r} is not in this config's "
                f"classes: {classes}")
        reject_index = classes.index(args.reject_class)

    # The tomato classes keep indices 0-9 in both manifests, so a labelled set
    # built against the ten-class list stays valid for the eleven-class model.
    sets: list[tuple[str, list, bool]] = [
        ("a. PlantVillage test split", plantvillage_test(cfg), True),
        ("b. PlantDoc tomato subset", plantdoc_tomato(classes), True),
        ("c. PlantDoc non-tomato leaves",
         unlabelled_dir(Path("data/plantdoc-nontomato")), False),
        ("d. Non-plant negatives", unlabelled_dir(Path("data/negatives")), False),
    ]

    results = []
    for name, items, labelled in sets:
        if not items:
            print(f"[skip] {name}: no images present", flush=True)
            results.append({"set": name, "skipped": "no images present"})
            continue
        print(f"\n=== {name}: {len(items)} images ===", flush=True)
        r = run_set(name, items, clf, classes, labelled,
                    min_green=min_green, min_hue=min_hue,
                    use_entropy=use_entropy, reject_index=reject_index)
        results.append(r)
        o = r["app_order_outcome_pct"]
        print(f"  gate {o['gate_rejected']:5.2f}%  "
              f"class {o.get('class_rejected', 0.0):5.2f}%  "
              f"conf {o['confidence_rejected']:5.2f}%  "
              f"entropy {o['entropy_rejected']:5.2f}%  "
              f"shown {o['shown_a_disease_name']:5.2f}%", flush=True)

    order = "gate -> "
    if reject_index is not None:
        order += "not-a-tomato-leaf -> "
    order += "confidence"
    order += " -> entropy" if use_entropy else " (entropy check removed)"

    payload = {
        "model": args.model,
        "architecture": args.arch,
        "config": args.config,
        "thresholds": {
            "min_green_fraction": min_green,
            "min_plant_hue_fraction": min_hue,
            "confidence": float(CONFIDENCE_THRESHOLD),
            "max_normalised_entropy": (float(MAX_NORMALISED_ENTROPY)
                                       if use_entropy else None),
        },
        "gate_loosened": bool(args.loose_gate),
        "entropy_check": use_entropy,
        "reject_class": args.reject_class,
        "gate_input": "centre-cropped square at native resolution, as traced "
                      "through CameraFragment -> ClassificationViewModel",
        "decision_order": order,
        "sets": results,
    }

    out = Path(cfg["paths"]["reports"]) / f"{args.out}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2))
    print(f"\n[report] {out}")

    write_markdown(payload, out.with_suffix(".md"))
    print(f"[report] {out.with_suffix('.md')}")


def write_markdown(payload: dict, path: Path) -> None:
    L: list[str] = []
    L.append("# LeafGate and abstention evaluation\n")
    L.append(f"Model: `{payload['model']}`  ")
    t = payload["thresholds"]
    # Rounded for display: these are Kotlin Floats, so the stored values carry
    # float32 representation error (0.18 -> 0.18000000715255737). The JSON keeps
    # the exact values; the table does not need to show the noise.
    label = "loosened" if payload.get("gate_loosened") else "unchanged"
    ent = (f"entropy {t['max_normalised_entropy']:.2f}"
           if t.get("max_normalised_entropy") is not None
           else "entropy check REMOVED")
    L.append(f"Thresholds (colour gate {label}): "
             f"green {t['min_green_fraction']:.2f}, "
             f"plant-hue {t['min_plant_hue_fraction']:.2f}, "
             f"confidence {t['confidence']:.2f}, {ent}  ")
    if payload.get("reject_class"):
        L.append(f"Counted as a rejection: a prediction of "
                 f"`{payload['reject_class']}`  ")
    L.append(f"Gate input: {payload['gate_input']}  ")
    L.append(f"Decision order: {payload['decision_order']}\n")

    L.append("## Where each image is stopped\n")
    L.append("| Set | n | Gate | Not-a-leaf | Confidence | Entropy | Shown a name |")
    L.append("|---|---:|---:|---:|---:|---:|---:|")
    for s in payload["sets"]:
        if s.get("skipped"):
            L.append(f"| {s['set']} | — | — | — | — | — | _{s['skipped']}_ |")
            continue
        o = s["app_order_outcome_pct"]
        L.append(f"| {s['set']} | {s['n_images']} | {o['gate_rejected']:.2f}% | "
                 f"{o.get('class_rejected', 0.0):.2f}% | "
                 f"{o['confidence_rejected']:.2f}% | {o['entropy_rejected']:.2f}% | "
                 f"**{o['shown_a_disease_name']:.2f}%** |")

    L.append("\n## Accuracy on images that were shown a name\n")
    L.append("| Set | Shown | Correct | Accuracy |")
    L.append("|---|---:|---:|---:|")
    for s in payload["sets"]:
        if s.get("skipped") or "accuracy_on_shown" not in s:
            continue
        acc = s["accuracy_on_shown"]
        L.append(f"| {s['set']} | {s['n_shown']} | {s['n_shown_correct']} | "
                 f"{acc:.4f} |" if acc is not None else
                 f"| {s['set']} | 0 | 0 | — |")

    L.append("\n## Checks taken independently (share of images that reached the model)\n")
    L.append("| Set | Reached model | Below confidence | Above entropy | Both |")
    L.append("|---|---:|---:|---:|---:|")
    for s in payload["sets"]:
        if s.get("skipped"):
            continue
        i = s["independent_of_order"]
        L.append(f"| {s['set']} | {i['n_reached_model']} | "
                 f"{i['pct_of_scored_below_confidence']:.2f}% | "
                 f"{i['pct_of_scored_above_entropy']:.2f}% | "
                 f"{i['pct_of_scored_failing_both']:.2f}% |")

    for s in payload["sets"]:
        if s.get("skipped") or "gate_rejection_by_class" not in s:
            continue
        L.append(f"\n## Gate rejections per class — {s['set']}\n")
        L.append("| Class | n | Gate-rejected | % |")
        L.append("|---|---:|---:|---:|")
        for cls, v in s["gate_rejection_by_class"].items():
            L.append(f"| {cls} | {v['n']} | {v['gate_rejected']} | {v['pct']:.2f}% |")

    path.write_text("\n".join(L) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
