"""Where the leaf check sends each kind of image: 11-class against 10-class.

The headline rejection figures come from the three field sets, not from the
held-out Not_tomato_leaf test images. Those 482 images are the test split of
the same two pools the eleventh class was trained on (pepper and potato from
PlantVillage-Extra, textures from DTD), so recall on them measures how well the
model learned its training distribution, not whether it rejects an unfamiliar
photograph. They are reported, clearly marked, as a secondary row.

The three field sets are independent of training:

  b. PlantDoc tomato subset      726 field photographs of tomato leaves
  c. PlantDoc non-tomato leaves  1,752 real leaves that are not tomato
  d. COCO non-plant              500 photographs from COCO 2017 val

Set (a), the PlantVillage test split, is reported underneath as a control. A
fall in rejection on sets c and d means nothing if it was bought by refusing
real tomato leaves, and set (a) is where that would show.

Decision order is gate -> Not_tomato_leaf -> confidence -> entropy -> shown.
The gate runs before the model, so a frame the gate stops never reaches the
classifier and cannot be attributed to the reject class. The 'stopped by gate
or confidence' column therefore includes work the eleventh class never had the
chance to do.

Three arms, so that the model change and the decision-rule change are
separable:

  10-class bgaug, shipped rule    background replacement, no eleventh class
  11-class, shipped rule          only the model changed
  11-class, improved rule         loosened colour gate, entropy check removed,
                                  Not_tomato_leaf treated as a rejection

Writes artifacts/reports/improved/leafgate_field_comparison.md.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

REPORTS = Path("artifacts/reports")
IMPROVED = REPORTS / "improved"
OUT = IMPROVED / "leafgate_field_comparison.md"

SEEDS = [42, 1337, 2026]
NEG_INDEX = 10
N_TOMATO = 10

# The three field sets, keyed by the leading letter of the set name.
FIELD_SETS = ["b", "c", "d"]
SET_MEANING = {
    "b": "tomato leaves; 'shown' is correct behaviour",
    "c": "real leaves, not tomato (PlantDoc); 'shown' is a FALSE ACCEPT",
    "d": "not a plant at all (COCO 2017 val); 'shown' is a FALSE ACCEPT",
}


def load(path: Path):
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8-sig"))
    except json.JSONDecodeError:
        print(f"[skip] {path} does not parse")
        return None


def suffix(seed: int) -> str:
    """Seed 42 ran before the seed-suffixed naming; its files carry no suffix."""
    return "" if seed == 42 else f"_seed{seed}"


def arms_for(seed: int):
    """(label, payload) for each arm that has a report on disk."""
    candidates = [
        ("10-class bgaug, shipped rule",
         REPORTS / f"leafgate_eval_seed{seed}_bgaug.json"),
        ("11-class, shipped rule",
         IMPROVED / f"leafgate_eval_improved_shipped_rule{suffix(seed)}.json"),
        ("11-class, improved rule",
         IMPROVED / f"leafgate_eval_improved{suffix(seed)}.json"),
    ]
    out = []
    for label, path in candidates:
        d = load(path)
        if d:
            out.append((label, d, path))
    return out


def set_by_letter(payload, letter):
    for s in payload.get("sets", []):
        if s.get("set", "").lower().startswith(letter + "."):
            return s
    return None


def buckets(s):
    """The three figures asked for, plus what is needed to read them."""
    if s is None:
        return None
    o = s.get("app_order_outcome_pct")
    if not o:
        return None
    return {
        "n": s.get("n_images"),
        "to_reject_class": o.get("class_rejected", 0.0),
        "gate_or_conf": round(
            o.get("gate_rejected", 0.0) + o.get("confidence_rejected", 0.0), 2
        ),
        "gate": o.get("gate_rejected", 0.0),
        "conf": o.get("confidence_rejected", 0.0),
        "entropy": o.get("entropy_rejected", 0.0),
        "shown": o.get("shown_a_disease_name", 0.0),
        "acc_on_shown": s.get("accuracy_on_shown"),
    }


def held_out_negative_recall(seed: int, cfg: str = "c1_int8_ptq"):
    """Secondary only. Same source pools as the eleventh class's training."""
    p = IMPROVED / f"preds_mobilenetv2_seed{seed}_{cfg}_test.npz"
    if not p.exists():
        return None, None
    d = np.load(p)
    probs, y = d["probs"], d["y_true"]
    neg = y >= N_TOMATO
    if not neg.any():
        return None, None
    recall = float((probs[neg].argmax(axis=1) == NEG_INDEX).mean())
    return recall, int(neg.sum())


def f2(x):
    return "n/a" if x is None else f"{x:.2f}"


def pct(x):
    return "n/a" if x is None else f"{100 * x:.2f}"


def main():
    seeds_present = [s for s in SEEDS if arms_for(s)]
    if not seeds_present:
        print("[wait] no leaf-check reports to compare yet")
        return 1

    lines = [
        "# Leaf check on the field sets: 11-class against 10-class",
        "",
        "Generated by `src/leafgate_compare.py`. Do not edit by hand.",
        "",
        "Headline rejection figures come from the three field sets below, none",
        "of which contributed anything to training. Recall on the 482 held-out",
        "`Not_tomato_leaf` test images is kept as a secondary row only: those",
        "images are the test split of the same pools the eleventh class was",
        "trained on (pepper and potato from PlantVillage-Extra, textures from",
        "DTD), so they measure how well the model learned its own training",
        "distribution rather than whether it rejects an unfamiliar photograph.",
        "",
        "Decision order is `gate -> Not_tomato_leaf -> confidence -> entropy ->",
        "shown`. The gate runs before the classifier, so a frame it stops never",
        "reaches the model and cannot be credited to the reject class. The",
        "'stopped by gate or confidence' column therefore contains work the",
        "eleventh class never had the chance to do; it is not a rival to the",
        "'sent to Not_tomato_leaf' column.",
        "",
        "All arms use background-replacement augmentation, so the eleventh class",
        "and the decision rule are the only things that vary. The two 11-class",
        "rows separate them: 'shipped rule' changes only the model, 'improved",
        "rule' then loosens the colour gate, removes the entropy check and",
        "treats `Not_tomato_leaf` as a rejection.",
        "",
    ]

    for seed in seeds_present:
        arms = arms_for(seed)
        lines.append(f"## Seed {seed}\n")

        for letter in FIELD_SETS:
            name = None
            for _, payload, _ in arms:
                s = set_by_letter(payload, letter)
                if s:
                    name = s.get("set")
                    break
            if not name:
                continue
            lines.append(f"### {name} - {SET_MEANING[letter]}\n")
            lines.append(
                "| Arm | n | Sent to Not_tomato_leaf (%) | "
                "Stopped by gate or confidence (%) | Shown a tomato name (%) |"
            )
            lines.append("|---|---:|---:|---:|---:|")
            for label, payload, _ in arms:
                b = buckets(set_by_letter(payload, letter))
                if not b:
                    continue
                reject = "-" if not payload.get("reject_class") else f2(b["to_reject_class"])
                lines.append(
                    f"| {label} | {b['n']} | {reject} | {f2(b['gate_or_conf'])} "
                    f"| {f2(b['shown'])} |"
                )
            lines.append("")
            # The three columns are meant to partition the set. They only do so
            # if nothing was lost to the entropy check, which is still on in the
            # shipped-rule arms, so state it rather than leave it assumed.
            ent = []
            for label, payload, _ in arms:
                b = buckets(set_by_letter(payload, letter))
                if b:
                    ent.append((label, b["entropy"]))
            if any(v > 0 for _, v in ent):
                detail = "; ".join(f"{lab}: {v:.2f}%" for lab, v in ent)
                lines.append(
                    f"Entropy rejections, not shown above: {detail}. The three "
                    "columns therefore do not sum to 100% for those arms.\n"
                )
            else:
                lines.append(
                    "Entropy rejections: 0.00% in every arm, so the three "
                    "columns above sum to 100%.\n"
                )
            if letter == "b":
                lines.append("Accuracy on the frames shown a name, same set:\n")
                lines.append("| Arm | Accuracy on shown (%) |")
                lines.append("|---|---:|")
                for label, payload, _ in arms:
                    b = buckets(set_by_letter(payload, letter))
                    if b:
                        lines.append(f"| {label} | {pct(b['acc_on_shown'])} |")
                lines.append("")

        # Control: the clean test split. Rejection gains on c and d are only
        # real if this has not collapsed.
        a = None
        for _, payload, _ in arms:
            if set_by_letter(payload, "a"):
                a = set_by_letter(payload, "a").get("set")
                break
        if a:
            lines.append(f"### Control - {a}\n")
            lines.append(
                "Real tomato leaves. A fall in false accepts on sets c and d is "
                "only worth having if this row holds up.\n"
            )
            lines.append(
                "**Not like-for-like across arms, unlike the field sets above.** "
                "Set (a) is each config's own test split, so the 10-class arm "
                "sees 2,398 tomato images while the 11-class arms see 2,880 - "
                "the same 2,398 plus the 482 held-out `Not_tomato_leaf` images. "
                "Most of the 11-class arms' 'sent to Not_tomato_leaf' figure "
                "here is those negatives being rejected correctly, which is the "
                "right answer rather than a cost. Read the n column, and take "
                "the true cost to clean tomato data from "
                "`tomato_only_comparison.md`, which restricts both arms to the "
                "identical 2,398 files. Sets b, c and d are read from "
                "`data/plantdoc-*` and `data/negatives/` independently of the "
                "config, so those are directly comparable.\n"
            )
            lines.append(
                "| Arm | n | Sent to Not_tomato_leaf (%) | "
                "Stopped by gate or confidence (%) | Shown a tomato name (%) | "
                "Accuracy on shown (%) |"
            )
            lines.append("|---|---:|---:|---:|---:|---:|")
            for label, payload, _ in arms:
                b = buckets(set_by_letter(payload, "a"))
                if not b:
                    continue
                reject = "-" if not payload.get("reject_class") else f2(b["to_reject_class"])
                lines.append(
                    f"| {label} | {b['n']} | {reject} | {f2(b['gate_or_conf'])} "
                    f"| {f2(b['shown'])} | {pct(b['acc_on_shown'])} |"
                )
            lines.append("")

        recall, n_neg = held_out_negative_recall(seed)
        lines.append("### Secondary: held-out Not_tomato_leaf test images\n")
        if recall is None:
            lines.append("Not available for this seed yet.\n")
        else:
            lines.append(
                f"| Set | n | Recall (%) | Why this is secondary |"
            )
            lines.append("|---|---:|---:|---|")
            lines.append(
                f"| Not_tomato_leaf test split | {n_neg} | {pct(recall)} "
                "| same source pools as training (PlantVillage-Extra pepper and "
                "potato, DTD textures); not an independent test of rejection |"
            )
            lines.append("")

        # Per-arm thresholds, so the rows cannot be misread as like-for-like.
        lines.append("Decision rule actually used by each arm:\n")
        lines.append(
            "| Arm | Gate loosened | Entropy check | Reject class | Report |"
        )
        lines.append("|---|---|---|---|---|")
        for label, payload, path in arms:
            lines.append(
                f"| {label} | {payload.get('gate_loosened')} "
                f"| {payload.get('entropy_check')} "
                f"| {payload.get('reject_class') or '-'} "
                f"| `{path.as_posix()}` |"
            )
        lines.append("")

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text("\n".join(lines), encoding="utf-8")
    print(f"[report] {OUT}")
    print(f"(seeds compared: {seeds_present})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
