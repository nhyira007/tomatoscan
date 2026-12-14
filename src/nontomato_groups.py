"""
PlantDoc non-tomato leaves, split into crops the model was trained to reject and
crops it has never seen.

WHY THE SPLIT MATTERS
---------------------
The Not_tomato_leaf class is trained on PlantVillage bell pepper and potato.
PlantDoc also photographs bell pepper and potato, but in the field - different
cameras, backgrounds, lighting and disease presentation. So the non-tomato set
divides into two questions that a single pooled number would hide:

  TRAINED CROPS (bell pepper, potato, 337 images)
      Does "pepper and potato are not tomato", learned from clean PlantVillage
      studio shots, survive the move to field photographs of the same species?
      This is a domain-shift question.

  UNSEEN CROPS (apple, corn, grape, peach, raspberry, soybean, squash,
      strawberry, blueberry, cherry - 1,415 images)
      Does the class generalise to species that were never in training at all?
      This is the question that decides whether the eleventh class is a genuine
      "not a tomato leaf" concept or just a memorised list of two crops.

If rejection is high on trained crops and low on unseen ones, the class has
memorised rather than generalised, and should be described that way in the
thesis rather than reported as a single flattering average.

There is no correct label for any of these images: none of them is a tomato, so
every disease name shown is a false accept. "Shown a name" is therefore the
error rate, and anything that stops the image is a success.

Usage:
    python -m src.nontomato_groups --model <tflite> [--loose-gate]
        [--no-entropy] [--reject-class Not_tomato_leaf] [--out <basename>]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from src.data import load_config
from src.leafgate import MIN_GREEN_FRACTION, MIN_PLANT_HUE_FRACTION
from src.leafgate_eval import (LOOSE_MIN_GREEN, LOOSE_MIN_PLANT_HUE, ARCH,
                               MODEL, Classifier, run_set, unlabelled_dir)

NONTOMATO = Path("data/plantdoc-nontomato")

# Directory-name fragments for the two crops that are in training. Matched
# case-insensitively against the immediate parent directory.
TRAINED_CROPS = ("bell_pepper", "potato")


def _groups() -> dict[str, list]:
    items = unlabelled_dir(NONTOMATO)
    trained, unseen = [], []
    for path, label in items:
        parent = Path(path).parent.name.lower()
        (trained if any(c in parent for c in TRAINED_CROPS) else unseen).append(
            (path, label))
    return {"trained crops (bell pepper, potato)": trained,
            "unseen crops (all others)": unseen}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", default=MODEL)
    ap.add_argument("--arch", default=ARCH)
    ap.add_argument("--config", default="configs/config.yaml")
    ap.add_argument("--out", default="plantdoc_nontomato_groups")
    ap.add_argument("--loose-gate", action="store_true")
    ap.add_argument("--no-entropy", action="store_true")
    ap.add_argument("--reject-class", default=None)
    args = ap.parse_args()

    cfg = load_config(args.config)
    classes = cfg["data"]["classes"]
    clf = Classifier(args.model, args.arch, cfg["data"]["image_size"])

    min_green = LOOSE_MIN_GREEN if args.loose_gate else float(MIN_GREEN_FRACTION)
    min_hue = (LOOSE_MIN_PLANT_HUE if args.loose_gate
               else float(MIN_PLANT_HUE_FRACTION))
    reject_index = classes.index(args.reject_class) if args.reject_class else None
    if args.reject_class and reject_index is None:
        raise SystemExit(f"{args.reject_class!r} not in {classes}")

    groups = _groups()
    if not any(groups.values()):
        raise SystemExit(f"no images under {NONTOMATO}")

    results = []
    for name, items in groups.items():
        if not items:
            print(f"[skip] {name}: no images")
            continue
        print(f"\n=== {name}: {len(items)} images ===", flush=True)
        r = run_set(name, items, clf, classes, labelled=False,
                    min_green=min_green, min_hue=min_hue,
                    use_entropy=not args.no_entropy, reject_index=reject_index)
        # Every image here is a non-tomato, so a shown name is an error.
        r["false_accept_pct"] = r["app_order_outcome_pct"]["shown_a_disease_name"]
        r["per_directory"] = sorted(
            {Path(p).parent.name for p, _ in items})
        results.append(r)
        o = r["app_order_outcome_pct"]
        print(f"  gate {o['gate_rejected']:5.2f}%  "
              f"class {o.get('class_rejected', 0.0):5.2f}%  "
              f"conf {o['confidence_rejected']:5.2f}%  "
              f"entropy {o['entropy_rejected']:5.2f}%  "
              f"FALSE ACCEPT {r['false_accept_pct']:5.2f}%", flush=True)

    payload = {
        "model": args.model,
        "architecture": args.arch,
        "config": args.config,
        "gate_loosened": bool(args.loose_gate),
        "entropy_check": not args.no_entropy,
        "reject_class": args.reject_class,
        "note": "No image in either group is a tomato leaf, so "
                "'shown a disease name' is the false-accept rate.",
        "groups": results,
    }

    out = Path(cfg["paths"]["reports"]) / f"{args.out}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2))
    print(f"\n[report] {out}")

    L = ["# PlantDoc non-tomato leaves, by whether the crop was trained on\n",
         f"Model: `{args.model}`  ",
         f"Colour gate: {'loosened' if args.loose_gate else 'as shipped'}  ",
         f"Entropy check: {'removed' if args.no_entropy else 'active'}  ",
         f"Counted as rejection: "
         f"{args.reject_class or 'nothing beyond the usual checks'}\n",
         "Every image here is a non-tomato leaf, so **shown a name** is the "
         "false-accept rate and every other column is a save.\n",
         "| Group | n | Gate | Not-a-leaf | Confidence | Entropy | "
         "False accept |",
         "|---|---:|---:|---:|---:|---:|---:|"]
    for r in results:
        o = r["app_order_outcome_pct"]
        L.append(f"| {r['set']} | {r['n_images']} | {o['gate_rejected']:.2f}% | "
                 f"{o.get('class_rejected', 0.0):.2f}% | "
                 f"{o['confidence_rejected']:.2f}% | "
                 f"{o['entropy_rejected']:.2f}% | "
                 f"**{r['false_accept_pct']:.2f}%** |")
    md = out.with_suffix(".md")
    md.write_text("\n".join(L) + "\n", encoding="utf-8")
    print(f"[report] {md}")


if __name__ == "__main__":
    main()
