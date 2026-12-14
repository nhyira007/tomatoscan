"""
One table: original vs background-replacement vs background + eleventh class.

THE THREE ARMS
--------------
  A. original     ten classes, no background replacement
                  artifacts/models/mobilenetv2_seed<S>
  B. background   ten classes, background replacement on 50% of training images
                  artifacts/models/mobilenetv2_seed<S>_bgaug
  C. +11th class  background replacement AND a Not_tomato_leaf class
                  artifacts/models/improved/mobilenetv2_seed<S>

Each arm differs from the one above it by exactly one change, which is what
makes it possible to say which change did what. Hyperparameters are identical
throughout (see configs/config_improved.yaml).

COMPARING ACROSS A DIFFERENT NUMBER OF CLASSES
----------------------------------------------
Arm C's test split has 2,880 images because it includes 482 of the new class.
Reporting its accuracy over all of them against arm A's 2,398 would compare two
different questions. So arm C's PlantVillage figures are computed over the 2,398
TOMATO images only, from the saved prediction arrays - and a tomato image the
model calls Not_tomato_leaf counts as WRONG, because to the user it is: the app
refuses to name a disease the leaf actually has. Arm C is given no credit for
abstaining on a real tomato.

Cells that have no data yet are printed as "-" rather than omitted, so what is
missing is visible.

Usage:
    python -m src.comparison_table
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

REPORTS = Path("artifacts/reports")
IMPROVED = REPORTS / "improved"
SEEDS = (42, 1337, 2026)
N_TOMATO_CLASSES = 10

ARMS = [
    ("A. original", "", REPORTS),
    ("B. + background replacement", "_bgaug", REPORTS),
    ("C. + background + 11th class", "", IMPROVED),
]


def _load(path: Path):
    try:
        return json.loads(path.read_text())
    except Exception:                                      # noqa: BLE001
        return None


def _fmt(vals: list[float] | None, pct: bool = False, dp: int = 4) -> str:
    """Mean across seeds, with the spread when more than one seed is present."""
    if not vals:
        return "—"
    m = float(np.mean(vals))
    s = f"{100 * m:.2f}%" if pct else f"{m:.{dp}f}"
    if len(vals) > 1:
        rng = max(vals) - min(vals)
        s += f" ±{100 * rng / 2:.2f}" if pct else f" ±{rng / 2:.{dp}f}"
    return s + (f" ({len(vals)})" if len(vals) != 3 else "")


def plantvillage(suffix: str, root: Path) -> dict[str, list[float]]:
    """Accuracy and macro-F1 on the tomato test images."""
    acc, f1 = [], []
    for s in SEEDS:
        name = f"mobilenetv2_seed{s}{suffix}_c1_int8_ptq"
        npz = root / f"preds_{name}_test.npz"
        rep = _load(root / f"eval_{name}_test.json")

        if npz.exists():
            # Recompute over tomato images only, so all three arms answer the
            # same question. For arms A and B this reproduces the stored value.
            d = np.load(npz)
            y, p = d["y_true"], d["probs"].argmax(axis=1)
            keep = y < N_TOMATO_CLASSES
            if keep.sum():
                y, p = y[keep], p[keep]
                acc.append(float((y == p).mean()))
                per = [float(((p == c) & (y == c)).sum()) for c in range(N_TOMATO_CLASSES)]
                prec, rec = [], []
                for c in range(N_TOMATO_CLASSES):
                    tp = per[c]
                    prec.append(tp / max((p == c).sum(), 1))
                    rec.append(tp / max((y == c).sum(), 1))
                f1.append(float(np.mean([
                    0.0 if (pr + rc) == 0 else 2 * pr * rc / (pr + rc)
                    for pr, rc in zip(prec, rec)])))
        elif rep:
            acc.append(rep["accuracy"])
            f1.append(rep["macro_f1"])
    return {"accuracy": acc, "macro_f1": f1}


def perturbation(suffix: str, root: Path) -> dict[str, list[float]]:
    out: dict[str, list[float]] = {k: [] for k in
                                   ("none", "uniform", "noise", "soil", "foliage")}
    for s in SEEDS:
        r = _load(root / f"perturb_mobilenetv2_seed{s}{suffix}_c1_int8_ptq.json")
        if r:
            for k in out:
                if k in r.get("accuracy", {}):
                    out[k].append(r["accuracy"][k])
    return out


def plantdoc(suffix: str, root: Path) -> dict[str, list[float]]:
    acc, rec = [], []
    for s in SEEDS:
        r = _load(root / f"plantdoc_mobilenetv2_seed{s}{suffix}_c1_int8_ptq.json")
        if r:
            acc.append(r["accuracy"])
            rec.append(r["macro_recall"])
    return {"accuracy": acc, "macro_recall": rec}


def leafgate(names: list[Path]) -> dict | None:
    for n in names:
        r = _load(n)
        if r:
            return r
    return None


def _sets(payload: dict | None) -> dict:
    if not payload:
        return {}
    return {s["set"]: s for s in payload.get("sets", []) if not s.get("skipped")}


def main() -> None:
    L: list[str] = ["# Original vs background replacement vs eleventh class\n"]
    L.append("MobileNetV2, INT8 post-training quantisation, the configuration "
             "the app ships. Each arm differs from the one above by one change; "
             "hyperparameters are identical throughout. Values are the mean "
             "across seeds with half-range after ±, and the seed count in "
             "brackets where fewer than three were available.\n")
    L.append("Arm C's PlantVillage and PlantDoc figures cover the 2,398 tomato "
             "test images only. A tomato image that arm C labels "
             "`Not_tomato_leaf` is counted **wrong**, not abstained: the app "
             "refuses to name a disease the leaf really has.\n")

    data = {label: {
        "pv": plantvillage(sfx, root),
        "pt": perturbation(sfx, root),
        "pd": plantdoc(sfx, root),
    } for label, sfx, root in ARMS}

    L.append("## 1. PlantVillage test split (in-distribution)\n")
    L.append("| Arm | Accuracy | Macro F1 |")
    L.append("|---|---:|---:|")
    for label, _, _ in ARMS:
        d = data[label]["pv"]
        L.append(f"| {label} | {_fmt(d['accuracy'], pct=True)} | "
                 f"{_fmt(d['macro_f1'])} |")

    L.append("\n## 2. Background perturbation (accuracy with the leaf kept, "
             "the background replaced)\n")
    L.append("| Arm | Unperturbed | Uniform | Noise | Soil | Foliage | "
             "Worst drop |")
    L.append("|---|---:|---:|---:|---:|---:|---:|")
    for label, _, _ in ARMS:
        d = data[label]["pt"]
        base = np.mean(d["none"]) if d["none"] else None
        worst = "—"
        if base is not None:
            drops = [base - np.mean(d[k]) for k in
                     ("uniform", "noise", "soil", "foliage") if d[k]]
            if drops:
                worst = f"-{100 * max(drops):.2f} pp"
        L.append(f"| {label} | {_fmt(d['none'], pct=True)} | "
                 f"{_fmt(d['uniform'], pct=True)} | {_fmt(d['noise'], pct=True)} | "
                 f"{_fmt(d['soil'], pct=True)} | {_fmt(d['foliage'], pct=True)} | "
                 f"{worst} |")

    L.append("\n## 3. PlantDoc tomato subset (out-of-distribution, 726 field "
             "photographs)\n")
    L.append("| Arm | Accuracy | Macro recall |")
    L.append("|---|---:|---:|")
    for label, _, _ in ARMS:
        d = data[label]["pd"]
        L.append(f"| {label} | {_fmt(d['accuracy'], pct=True)} | "
                 f"{_fmt(d['macro_recall'], pct=True)} |")

    # ---- leaf-check pipeline -------------------------------------------- #
    arm_a = leafgate([REPORTS / "leafgate_eval.json"])
    arm_b = leafgate([REPORTS / f"leafgate_eval_seed{s}_bgaug.json" for s in SEEDS])
    arm_c = leafgate([IMPROVED / "leafgate_eval_improved.json"]
                     + [IMPROVED / f"leafgate_eval_improved_seed{s}.json"
                        for s in SEEDS])

    L.append("\n## 4. The leaf check, as the app runs it\n")
    L.append("Percentage of each set shown a tomato disease name. For sets c "
             "and d every name shown is a false accept, so lower is better; for "
             "sets a and b a name is wanted, so higher is better.\n")
    L.append("Unlike the tables above, **this section is a single seed per "
             "arm**, not a mean: the leaf check is run once per arm because it "
             "measures the pipeline's decision rule rather than the model's "
             "accuracy. The seed used is the first available of 42, 1337, "
             "2026.\n")
    L.append("| Set | A. original | B. background | C. + 11th class |")
    L.append("|---|---:|---:|---:|")
    sa, sb, sc = _sets(arm_a), _sets(arm_b), _sets(arm_c)
    for key in sorted(set(sa) | set(sb) | set(sc)):
        def cell(d):
            s = d.get(key)
            return (f"{s['app_order_outcome_pct']['shown_a_disease_name']:.2f}%"
                    if s else "—")
        L.append(f"| {key} | {cell(sa)} | {cell(sb)} | {cell(sc)} |")

    if arm_c:
        t = arm_c["thresholds"]
        L.append(f"\nArm C runs the loosened rule: colour gate "
                 f"{t['min_green_fraction']:.2f} green / "
                 f"{t['min_plant_hue_fraction']:.2f} plant-hue "
                 f"(shipped: 0.18 / 0.45), entropy check removed, a "
                 f"`Not_tomato_leaf` prediction counted as a rejection.\n")

    # ---- non-tomato, by crop group --------------------------------------- #
    L.append("\n## 5. PlantDoc non-tomato, trained crops vs unseen crops\n")
    ga = _load(REPORTS / "plantdoc_nontomato_groups.json")
    gb = _load(REPORTS / "plantdoc_nontomato_groups_bgaug.json")
    gc = _load(IMPROVED / "plantdoc_nontomato_groups_improved.json")
    if not gc:
        for s_ in SEEDS:
            gc = _load(IMPROVED
                       / f"plantdoc_nontomato_groups_improved_seed{s_}.json")
            if gc:
                break
    if ga or gb or gc:
        # Arm B matters here. Without it the eleventh class is credited with
        # the share of the improvement that background replacement had already
        # delivered on its own, which on these groups is substantial.
        L.append("| Group | n | A. original | B. background-only | "
                 "C. + 11th class | of which sent to `Not_tomato_leaf` (C) |")
        L.append("|---|---:|---:|---:|---:|---:|")
        idx = {g["set"]: g for g in (ga or {}).get("groups", [])}
        idxb = {g["set"]: g for g in (gb or {}).get("groups", [])}
        idxc = {g["set"]: g for g in (gc or {}).get("groups", [])}
        for key in sorted(set(idx) | set(idxb) | set(idxc)):
            a, b, c = idx.get(key), idxb.get(key), idxc.get(key)
            n = (a or b or c)["n_images"]
            ca = f"{a['false_accept_pct']:.2f}%" if a else "—"
            cb = f"{b['false_accept_pct']:.2f}%" if b else "—"
            cc = f"{c['false_accept_pct']:.2f}%" if c else "—"
            rej = (f"{c['app_order_outcome_pct'].get('class_rejected', 0.0):.2f}%"
                   if c else "—")
            L.append(f"| {key} | {n} | {ca} | {cb} | {cc} | {rej} |")
        L.append("\nFalse accept is the share shown a tomato disease name; no "
                 "image in either group is a tomato leaf. Arms A and B have no "
                 "eleventh class, so their rejections come entirely from the "
                 "colour gate and the confidence threshold.\n")
    else:
        L.append("_Not yet run._\n")

    out = REPORTS / "comparison_original_vs_improved.md"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))
    print(f"\n[report] {out}")


if __name__ == "__main__":
    main()
