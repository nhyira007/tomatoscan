"""
PlantDoc out-of-distribution evaluation set (Chapter 3, Sec 3.3.5 as amended).

PlantVillage depicts detached leaves on a uniform sheet. The perturbation
experiment in src/perturb.py shows that models trained on it lose 28 to 49
accuracy points when only the background changes, so held-out accuracy on that
benchmark cannot be read as evidence of field performance. PlantDoc
(Singh et al., 2020) supplies the missing distribution: leaves photographed in
situ, with canopy, soil and debris in frame, under uncontrolled illumination.

Class coverage. PlantDoc carries nine tomato classes, which map onto nine of the
ten used here. Target Spot has no PlantDoc equivalent and is therefore absent
from this evaluation; accuracy reported on PlantDoc is accuracy over nine
classes, and the confusion matrix cannot show whether Target Spot images would
have been recognised. State this rather than reporting a ten-class figure.

PlantDoc is CC BY 4.0. Attribute it.

Usage:
    python -m src.plantdoc fetch      # download and arrange the tomato subset
    python -m src.plantdoc eval --model <path.tflite> --arch mobilenetv2
"""
from __future__ import annotations

import argparse
import json
import time
import urllib.parse
import urllib.request
from pathlib import Path

import numpy as np
import tensorflow as tf

from src.data import load_config, preprocess_fn

DEST = Path("data/plantdoc-tomato")

# PlantDoc directory name -> class name in configs/config.yaml.
# "Tomato leaf" is PlantDoc's healthy class: an unqualified leaf with no
# disease term in the label.
CLASS_MAP = {
    "Tomato Early blight leaf": "Tomato___Early_blight",
    "Tomato Septoria leaf spot": "Tomato___Septoria_leaf_spot",
    "Tomato leaf": "Tomato___healthy",
    "Tomato leaf bacterial spot": "Tomato___Bacterial_spot",
    "Tomato leaf late blight": "Tomato___Late_blight",
    "Tomato leaf mosaic virus": "Tomato___Tomato_mosaic_virus",
    "Tomato leaf yellow virus": "Tomato___Tomato_Yellow_Leaf_Curl_Virus",
    "Tomato mold leaf": "Tomato___Leaf_Mold",
    "Tomato two spotted spider mites leaf":
        "Tomato___Spider_mites_Two-spotted_spider_mite",
}

# Present in this study, absent from PlantDoc. Recorded so the omission is
# visible in the report rather than inferred from a missing row.
UNCOVERED = ("Tomato___Target_Spot",)


API = "https://api.github.com/repos/pratikkayal/PlantDoc-Dataset/contents"
RAW = "https://raw.githubusercontent.com/pratikkayal/PlantDoc-Dataset/master"


def _get(url: str, timeout: int = 60, attempts: int = 4) -> bytes:
    """GET with retries. The archive download is unreliable on a slow link, so
    every request here is individually retried rather than one large transfer
    being restarted from scratch."""
    last: Exception | None = None
    for i in range(attempts):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "python"})
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return resp.read()
        except Exception as exc:                      # noqa: BLE001 - retry any
            last = exc
            time.sleep(2 * (i + 1))
    raise RuntimeError(f"failed after {attempts} attempts: {url}") from last


def fetch() -> None:
    """
    Download the tomato classes file by file.

    Fetching the whole repository archive in one request fails on an unstable
    connection - a stall part-way through discards the entire transfer. Listing
    each class through the API and pulling files individually costs more
    requests but each one is small and independently retryable, and a resumed
    run skips whatever is already on disk.
    """
    DEST.mkdir(parents=True, exist_ok=True)
    total = skipped = 0

    for split in ("train", "test"):
        for plantdoc_cls, our_cls in CLASS_MAP.items():
            quoted = urllib.parse.quote(plantdoc_cls)
            try:
                listing = json.loads(_get(f"{API}/{split}/{quoted}"))
            except Exception as exc:                  # noqa: BLE001
                print(f"  [warn] {split}/{plantdoc_cls}: {exc}", flush=True)
                continue

            out_dir = DEST / our_cls
            out_dir.mkdir(parents=True, exist_ok=True)
            got = 0
            for entry in listing:
                if entry.get("type") != "file":
                    continue
                target = out_dir / f"{split}_{entry['name']}"
                if target.exists() and target.stat().st_size > 0:
                    skipped += 1
                    continue
                url = f"{RAW}/{split}/{quoted}/{urllib.parse.quote(entry['name'])}"
                try:
                    target.write_bytes(_get(url))
                    got += 1
                    total += 1
                except Exception as exc:              # noqa: BLE001
                    print(f"    [skip] {entry['name']}: {exc}", flush=True)
            print(f"  {split}/{plantdoc_cls} -> {our_cls}: +{got}", flush=True)

    print(f"\ndownloaded {total}, already present {skipped}")
    for d in sorted(DEST.iterdir()):
        if d.is_dir():
            print(f"  {d.name}: {len(list(d.iterdir()))}")
    print(f"\nnot represented in PlantDoc: {', '.join(UNCOVERED)}")


# --------------------------------------------------------------------------- #
# Non-tomato leaves, for the LeafGate evaluation (Sec 3.7.4)
# --------------------------------------------------------------------------- #
DEST_NONTOMATO = Path("data/plantdoc-nontomato")


def fetch_nontomato() -> None:
    """
    Download every PlantDoc class that is NOT tomato.

    These are the hardest honest negatives available for the LeafGate colour
    check: real field photographs of green leaves that are not tomato. A gate
    that keys on foliage colour should accept them - it has no way not to - and
    quantifying that is the point. Rejecting a wall says little; failing to
    reject an apple leaf is what tells you the gate cannot stand in for a
    "not a tomato leaf" class.

    Any directory whose name mentions tomato is excluded, not just the nine in
    CLASS_MAP, so that a PlantDoc class this study does not map onto cannot
    leak into the negative set and be scored as a non-tomato leaf.
    """
    DEST_NONTOMATO.mkdir(parents=True, exist_ok=True)
    total = skipped = 0

    for split in ("train", "test"):
        try:
            listing = json.loads(_get(f"{API}/{split}"))
        except Exception as exc:                          # noqa: BLE001
            print(f"  [warn] listing {split}: {exc}", flush=True)
            continue

        classes = [e["name"] for e in listing if e.get("type") == "dir"]
        non_tomato = [c for c in classes if "tomato" not in c.lower()]
        print(f"[{split}] {len(non_tomato)} non-tomato classes "
              f"of {len(classes)}", flush=True)

        for cls in non_tomato:
            quoted = urllib.parse.quote(cls)
            try:
                files = json.loads(_get(f"{API}/{split}/{quoted}"))
            except Exception as exc:                      # noqa: BLE001
                print(f"  [warn] {split}/{cls}: {exc}", flush=True)
                continue

            out_dir = DEST_NONTOMATO / cls.replace(" ", "_")
            out_dir.mkdir(parents=True, exist_ok=True)
            got = 0
            for entry in files:
                if entry.get("type") != "file":
                    continue
                target = out_dir / f"{split}_{entry['name']}"
                if target.exists() and target.stat().st_size > 0:
                    skipped += 1
                    continue
                url = f"{RAW}/{split}/{quoted}/{urllib.parse.quote(entry['name'])}"
                try:
                    target.write_bytes(_get(url))
                    got += 1
                    total += 1
                except Exception:                         # noqa: BLE001
                    pass
            print(f"  {split}/{cls}: +{got}", flush=True)

    print(f"\ndownloaded {total}, already present {skipped}")
    n = sum(1 for _ in DEST_NONTOMATO.rglob("*") if _.is_file())
    print(f"non-tomato pool: {n} images in {DEST_NONTOMATO}")


def evaluate(model_path: str, arch: str, cfg: dict) -> dict:
    """
    Evaluate a .tflite artefact on the PlantDoc tomato subset.

    Both splits of PlantDoc are used. The distinction is irrelevant here because
    no model in this study was trained on any part of it - the whole set is
    out-of-distribution by construction.
    """
    classes = cfg["data"]["classes"]
    idx = {c: i for i, c in enumerate(classes)}
    size = cfg["data"]["image_size"]
    prep = preprocess_fn(arch)

    interp = tf.lite.Interpreter(model_path=model_path)
    interp.allocate_tensors()
    inp_d, out_d = interp.get_input_details()[0], interp.get_output_details()[0]

    y_true, y_pred, confidences = [], [], []
    unreadable = 0

    for cls_dir in sorted(DEST.iterdir()):
        if not cls_dir.is_dir() or cls_dir.name not in idx:
            continue
        label = idx[cls_dir.name]
        for img_path in sorted(cls_dir.iterdir()):
            try:
                raw = tf.io.read_file(str(img_path))
                img = tf.io.decode_image(raw, channels=3, expand_animations=False)
                img = tf.image.resize(img, [size, size], method="bilinear")
            except Exception:
                unreadable += 1
                continue

            x = prep(tf.cast(img, tf.float32))[None, ...].numpy()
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

            y_true.append(label)
            y_pred.append(int(np.argmax(out)))
            confidences.append(float(np.max(out)))

    y_true = np.array(y_true)
    y_pred = np.array(y_pred)
    conf = np.array(confidences)

    covered = sorted({c for c in CLASS_MAP.values()})
    per_class = {}
    for c in covered:
        i = idx[c]
        m = y_true == i
        if m.sum():
            per_class[c] = {
                "n": int(m.sum()),
                "recall": round(float((y_pred[m] == i).mean()), 4),
            }

    return {
        "model": model_path,
        "architecture": arch,
        "dataset": "PlantDoc tomato subset",
        "n": int(len(y_true)),
        "n_unreadable": unreadable,
        "classes_covered": len(covered),
        "classes_absent": list(UNCOVERED),
        "accuracy": round(float((y_true == y_pred).mean()), 4),
        "macro_recall": round(float(np.mean([v["recall"] for v in per_class.values()])), 4),
        "mean_confidence": round(float(conf.mean()), 4),
        "mean_confidence_when_correct": round(float(conf[y_true == y_pred].mean()), 4) if (y_true == y_pred).any() else None,
        "mean_confidence_when_wrong": round(float(conf[y_true != y_pred].mean()), 4) if (y_true != y_pred).any() else None,
        "per_class": per_class,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("command", choices=["fetch", "fetch-nontomato", "eval"])
    ap.add_argument("--model")
    ap.add_argument("--arch", default="mobilenetv2")
    ap.add_argument("--config", default="configs/config.yaml")
    args = ap.parse_args()

    if args.command == "fetch":
        fetch()
        return

    if args.command == "fetch-nontomato":
        fetch_nontomato()
        return

    cfg = load_config(args.config)
    if not DEST.exists():
        raise SystemExit("PlantDoc subset not present. Run: python -m src.plantdoc fetch")

    res = evaluate(args.model, args.arch, cfg)
    out = Path(cfg["paths"]["reports"]) / f"plantdoc_{Path(args.model).parent.name}_{Path(args.model).stem}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=2))

    print(f"\n{res['model']}")
    print(f"  images        {res['n']} across {res['classes_covered']} classes")
    print(f"  accuracy      {res['accuracy']:.4f}")
    print(f"  macro recall  {res['macro_recall']:.4f}")
    print(f"  confidence    {res['mean_confidence']:.3f} "
          f"(correct {res['mean_confidence_when_correct']}, wrong {res['mean_confidence_when_wrong']})")
    print(f"  absent class  {', '.join(res['classes_absent'])}")
    print(f"  report        {out}")


if __name__ == "__main__":
    main()
