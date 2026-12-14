"""The 11-class model scored over the 10 tomato classes only.

Aggregate 11-class metrics are not comparable with 10-class ones: the extra
class changes both the denominator and the set of labels macro-F1 averages
over. This script restricts the 11-class model's test predictions to the
tomato classes and puts them beside the 10-class background-replacement model
for the same seed.

The comparison is exact rather than approximate. artifacts/splits_improved.json
is derived from artifacts/splits.json: its test split holds the same 2,398
tomato files in the same order with the same class indices 0-9, plus 482
Not_tomato_leaf images at index 10. The script asserts this before reporting,
so a future change to either manifest fails loudly instead of producing a
quietly invalid table.

Two scorings are reported, because they answer different questions:

  as deployed       argmax over all 11 outputs. A tomato leaf sent to
                    Not_tomato_leaf is an error. This is what the app does and
                    it is the honest comparison.
  reject disabled   argmax over the 10 tomato outputs only, ignoring the
                    Not_tomato_leaf output. This isolates how well the model
                    tells the ten diseases apart, separately from how often it
                    declines to answer. It is a diagnostic, not a result to
                    quote as the model's accuracy.

Writes artifacts/reports/improved/tomato_only_comparison.md.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from sklearn.metrics import f1_score, recall_score

REPORTS = Path("artifacts/reports")
IMPROVED = REPORTS / "improved"
OUT = IMPROVED / "tomato_only_comparison.md"

N_TOMATO = 10
NEG_INDEX = 10
CONFIGS = [("c0_fp32", "FP32"), ("c1_int8_ptq", "INT8")]
SEEDS = [42, 1337, 2026]


def load_preds(path: Path):
    if not path.exists():
        return None
    d = np.load(path)
    return d["probs"], d["y_true"]


def metrics(y_true, y_pred):
    """Accuracy and macro-F1 over the ten tomato labels.

    labels=range(10) keeps macro-F1 averaging over the same ten classes in both
    arms. A prediction of Not_tomato_leaf is outside that label set, so it is
    counted as a miss for the true class and never credited to any class.
    """
    acc = float((y_pred == y_true).mean())
    f1 = float(f1_score(y_true, y_pred, labels=list(range(N_TOMATO)),
                        average="macro", zero_division=0))
    return acc, f1


def check_alignment(y11, y10):
    """The two arms must be scored on the same images in the same order."""
    tomato = y11 < N_TOMATO
    if int(tomato.sum()) != len(y10):
        raise SystemExit(
            f"[abort] 11-class test holds {int(tomato.sum())} tomato rows but the "
            f"10-class test holds {len(y10)}. The manifests have diverged; the "
            "comparison would not be like for like."
        )
    if not np.array_equal(y11[tomato], y10):
        raise SystemExit(
            "[abort] the tomato label sequences differ between the two arms. "
            "artifacts/splits_improved.json is supposed to reuse the test files "
            "of artifacts/splits.json in order; it no longer does."
        )
    return tomato


def rows_for(seed: int, cfg: str):
    p11 = load_preds(IMPROVED / f"preds_mobilenetv2_seed{seed}_{cfg}_test.npz")
    p10 = load_preds(REPORTS / f"preds_mobilenetv2_seed{seed}_bgaug_{cfg}_test.npz")
    if p11 is None or p10 is None:
        return None

    probs11, y11 = p11
    probs10, y10 = p10
    if probs11.shape[1] != N_TOMATO + 1:
        raise SystemExit(
            f"[abort] expected {N_TOMATO + 1} outputs from the 11-class model, "
            f"got {probs11.shape[1]}"
        )
    tomato = check_alignment(y11, y10)

    y_t = y11[tomato]
    p_all = probs11[tomato]

    deployed = p_all.argmax(axis=1)
    rejected = int((deployed == NEG_INDEX).sum())
    no_reject = p_all[:, :N_TOMATO].argmax(axis=1)

    # The 11-class model's own behaviour on the negatives it was trained for.
    neg = ~tomato
    neg_recall = (
        float((probs11[neg].argmax(axis=1) == NEG_INDEX).mean())
        if neg.any() else None
    )

    acc_d, f1_d = metrics(y_t, deployed)
    acc_n, f1_n = metrics(y_t, no_reject)
    acc_b, f1_b = metrics(y10, probs10.argmax(axis=1))

    return {
        "n_tomato": int(tomato.sum()),
        "n_neg": int(neg.sum()),
        "baseline10": (acc_b, f1_b),
        "deployed": (acc_d, f1_d),
        "no_reject": (acc_n, f1_n),
        "tomato_sent_to_neg": rejected,
        "neg_recall": neg_recall,
    }


def pp(x):
    return "n/a" if x is None else f"{100 * x:.2f}"


def f4(x):
    return "n/a" if x is None else f"{x:.4f}"


def delta(a, b, nd=2, unit=" pp"):
    if a is None or b is None:
        return "n/a"
    return f"{100 * (a - b):+.{nd}f}{unit}"


def delta_raw(a, b):
    if a is None or b is None:
        return "n/a"
    return f"{a - b:+.4f}"


def main():
    results = {}
    for seed in SEEDS:
        for cfg, _ in CONFIGS:
            r = rows_for(seed, cfg)
            if r:
                results[(seed, cfg)] = r

    if not results:
        print("[wait] no matching prediction files yet; nothing to compare")
        return 1

    seeds_present = sorted({s for s, _ in results})
    lines = [
        "# The 11-class model scored over the 10 tomato classes only",
        "",
        "Generated by `src/tomato_only_table.py`. Do not edit by hand.",
        "",
        "Aggregate 11-class metrics cannot be set beside 10-class ones: the",
        "extra class changes the denominator and the set of labels macro-F1",
        "averages over. Everything below is restricted to the ten tomato",
        "classes, so both arms are scored on the same 2,398 images, in the same",
        "order, against the same ten labels. `splits_improved.json` is derived",
        "from `splits.json` and reuses its test files unchanged; the script",
        "asserts this and refuses to report if it ever stops being true.",
        "",
        "Both arms use background-replacement augmentation. The only difference",
        "is the eleventh class, so the comparison isolates what adding a reject",
        "class did.",
        "",
        "Two scorings, answering different questions:",
        "",
        "- **as deployed** - argmax over all 11 outputs. A tomato leaf sent to",
        "  `Not_tomato_leaf` counts as an error. This is what the app does, and",
        "  it is the number to quote.",
        "- **reject disabled** - argmax over the 10 tomato outputs only. This",
        "  separates how well the model tells the diseases apart from how often",
        "  it declines to answer. A diagnostic, not a headline figure.",
        "",
    ]

    for cfg, label in CONFIGS:
        rows = [(s, results[(s, cfg)]) for s in seeds_present if (s, cfg) in results]
        if not rows:
            continue
        lines.append(f"## {label}\n")
        lines.append(
            "| Seed | Arm | Accuracy (%) | Macro F1 | vs 10-class acc | vs 10-class F1 |"
        )
        lines.append("|---|---|---:|---:|---:|---:|")
        for seed, r in rows:
            acc_b, f1_b = r["baseline10"]
            lines.append(
                f"| {seed} | 10-class (bgaug) | {pp(acc_b)} | {f4(f1_b)} | - | - |"
            )
            for key, name in (("deployed", "11-class, as deployed"),
                              ("no_reject", "11-class, reject disabled")):
                acc, f1 = r[key]
                lines.append(
                    f"| {seed} | {name} | {pp(acc)} | {f4(f1)} "
                    f"| {delta(acc, acc_b)} | {delta_raw(f1, f1_b)} |"
                )
        lines.append("")
        lines.append("What the eleventh class costs and buys, same seeds:\n")
        lines.append(
            "| Seed | Tomato leaves sent to Not_tomato_leaf | as % of 2,398 "
            "| Recall on the 482 held-out negatives (%) |"
        )
        lines.append("|---|---:|---:|---:|")
        for seed, r in rows:
            n = r["tomato_sent_to_neg"]
            lines.append(
                f"| {seed} | {n} | {100 * n / r['n_tomato']:.2f} "
                f"| {pp(r['neg_recall'])} |"
            )
        lines.append("")

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text("\n".join(lines), encoding="utf-8")
    print(f"[report] {OUT}")
    print(f"({len(results)} seed/config pairs compared)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
