"""
Evaluation and statistical analysis (Chapter 3, Sec 3.8).

Produces everything Chapter 4 needs:
  * accuracy, macro precision/recall/F1, per-class metrics, Cohen's kappa
  * 10x10 confusion matrix (figure + CSV)
  * bootstrap 95% confidence intervals on accuracy
  * McNemar's test for paired architecture comparison, Bonferroni-corrected
  * expected calibration error and reliability diagram
  * laboratory -> field generalisation gap (RQ4)

Evaluates .tflite artefacts, not Keras models, because the .tflite file is what
actually ships in the APK. Evaluating the Keras model and reporting the number
as the deployed system's accuracy is a category error.

Usage:
    python -m src.evaluate --model artifacts/tflite/mobilenetv2_seed42/c1_int8_ptq.tflite --arch mobilenetv2
    python -m src.evaluate --compare artifacts/reports/preds_*.npz
"""
from __future__ import annotations

import argparse
import glob
import json
from itertools import combinations
from pathlib import Path

import numpy as np
import tensorflow as tf
from scipy import stats
from sklearn.metrics import (accuracy_score, classification_report,
                             cohen_kappa_score, confusion_matrix,
                             precision_recall_fscore_support)

from src.data import load_config, make_dataset, make_field_dataset


# --------------------------------------------------------------------------- #
# Inference
# --------------------------------------------------------------------------- #
def tflite_predict(model_path: str, dataset: tf.data.Dataset) -> tuple[np.ndarray, np.ndarray]:
    """Run a .tflite model over a batched dataset. Returns (probs, y_true)."""
    interp = tf.lite.Interpreter(model_path=model_path)
    interp.allocate_tensors()
    inp_d, out_d = interp.get_input_details()[0], interp.get_output_details()[0]

    probs, truths = [], []
    for batch_x, batch_y in dataset:
        for i in range(batch_x.shape[0]):
            x = batch_x[i:i + 1].numpy()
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
            probs.append(out)
        truths.append(batch_y.numpy())

    return np.array(probs), np.argmax(np.concatenate(truths), axis=1)


# --------------------------------------------------------------------------- #
# Metrics
# --------------------------------------------------------------------------- #
def bootstrap_ci(y_true: np.ndarray, y_pred: np.ndarray,
                 n_resamples: int = 10_000, alpha: float = 0.05,
                 seed: int = 42) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    n = len(y_true)
    scores = np.empty(n_resamples)
    for i in range(n_resamples):
        idx = rng.integers(0, n, n)
        scores[i] = np.mean(y_true[idx] == y_pred[idx])
    return (float(np.percentile(scores, 100 * alpha / 2)),
            float(np.percentile(scores, 100 * (1 - alpha / 2))))


def expected_calibration_error(probs: np.ndarray, y_true: np.ndarray,
                               n_bins: int = 10) -> tuple[float, list]:
    """
    ECE and per-bin data for a reliability diagram.

    This matters because the app shows a confidence percentage to a farmer. A
    model that says 95% when it is right 70% of the time is actively misleading
    in a context where the user may spray chemicals on the strength of it.
    """
    conf = np.max(probs, axis=1)
    pred = np.argmax(probs, axis=1)
    correct = (pred == y_true).astype(float)

    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece, bins = 0.0, []
    for lo, hi in zip(edges[:-1], edges[1:]):
        mask = (conf > lo) & (conf <= hi)
        if not mask.any():
            bins.append({"bin": f"({lo:.1f},{hi:.1f}]", "n": 0,
                         "avg_confidence": None, "accuracy": None})
            continue
        acc = float(correct[mask].mean())
        avg_conf = float(conf[mask].mean())
        ece += (mask.sum() / len(conf)) * abs(acc - avg_conf)
        bins.append({"bin": f"({lo:.1f},{hi:.1f}]", "n": int(mask.sum()),
                     "avg_confidence": round(avg_conf, 4),
                     "accuracy": round(acc, 4)})
    return float(ece), bins


def abstention_analysis(probs: np.ndarray, y_true: np.ndarray,
                        thresholds=(0.5, 0.6, 0.7, 0.8, 0.9)) -> list[dict]:
    """
    Accuracy on retained predictions vs fraction abstained, for the
    low-confidence abstention feature (Sec 3.7.4). Use this to choose the
    threshold on the VALIDATION set, then report the test result at that
    fixed threshold.
    """
    conf = np.max(probs, axis=1)
    pred = np.argmax(probs, axis=1)
    rows = []
    for t in thresholds:
        keep = conf >= t
        rows.append({
            "threshold": t,
            "coverage": round(float(keep.mean()), 4),
            "accuracy_on_retained": round(float((pred[keep] == y_true[keep]).mean()), 4)
            if keep.any() else None,
        })
    return rows


def evaluate(probs: np.ndarray, y_true: np.ndarray,
             classes: list[str]) -> dict:
    y_pred = np.argmax(probs, axis=1)
    p, r, f1, support = precision_recall_fscore_support(
        y_true, y_pred, labels=range(len(classes)), zero_division=0)
    lo, hi = bootstrap_ci(y_true, y_pred)
    ece, bins = expected_calibration_error(probs, y_true)

    return {
        "n": int(len(y_true)),
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "accuracy_ci95": [round(lo, 4), round(hi, 4)],
        "macro_precision": round(float(p.mean()), 4),
        "macro_recall": round(float(r.mean()), 4),
        "macro_f1": round(float(f1.mean()), 4),
        "cohen_kappa": round(float(cohen_kappa_score(y_true, y_pred)), 4),
        "expected_calibration_error": round(ece, 4),
        "calibration_bins": bins,
        "abstention": abstention_analysis(probs, y_true),
        "per_class": {
            classes[i]: {"precision": round(float(p[i]), 4),
                         "recall": round(float(r[i]), 4),
                         "f1": round(float(f1[i]), 4),
                         "support": int(support[i])}
            for i in range(len(classes))
        },
        "confusion_matrix": confusion_matrix(
            y_true, y_pred, labels=range(len(classes))).tolist(),
        "sklearn_report": classification_report(
            y_true, y_pred, labels=range(len(classes)),
            target_names=classes, zero_division=0),
    }


# --------------------------------------------------------------------------- #
# Paired comparison
# --------------------------------------------------------------------------- #
def mcnemar(y_true: np.ndarray, pred_a: np.ndarray, pred_b: np.ndarray) -> dict:
    """
    McNemar's test on paired classifier predictions over the same samples.

    Uses the exact binomial test when the discordant count is small (<25),
    where the chi-square approximation is unreliable.
    """
    a_ok, b_ok = pred_a == y_true, pred_b == y_true
    n01 = int(np.sum(a_ok & ~b_ok))     # A right, B wrong
    n10 = int(np.sum(~a_ok & b_ok))     # A wrong, B right

    if n01 + n10 == 0:
        return {"n01": 0, "n10": 0, "test": "none", "p_value": 1.0,
                "note": "models make identical predictions"}

    if n01 + n10 < 25:
        p = float(stats.binomtest(n01, n01 + n10, 0.5).pvalue)
        test = "exact binomial"
    else:
        chi2 = (abs(n01 - n10) - 1) ** 2 / (n01 + n10)   # continuity-corrected
        p = float(stats.chi2.sf(chi2, df=1))
        test = "chi-square (continuity-corrected)"

    return {"n01": n01, "n10": n10, "test": test, "p_value": round(p, 6)}


def compare_all(pred_files: list[str], alpha: float = 0.05) -> dict:
    """Pairwise McNemar across saved prediction files, Bonferroni-corrected."""
    loaded = {}
    for f in pred_files:
        d = np.load(f, allow_pickle=True)
        loaded[Path(f).stem] = (d["y_true"], np.argmax(d["probs"], axis=1))

    names = sorted(loaded)
    pairs = list(combinations(names, 2))
    corrected = alpha / max(1, len(pairs))

    results = {}
    for a, b in pairs:
        ya, pa = loaded[a]
        yb, pb = loaded[b]
        if not np.array_equal(ya, yb):
            results[f"{a} vs {b}"] = {
                "error": "prediction files cover different samples - McNemar "
                         "requires identical, identically-ordered test sets"}
            continue
        res = mcnemar(ya, pa, pb)
        res["significant_at_bonferroni"] = res["p_value"] < corrected
        results[f"{a} vs {b}"] = res

    return {"alpha": alpha, "n_comparisons": len(pairs),
            "bonferroni_alpha": round(corrected, 6), "comparisons": results}


# --------------------------------------------------------------------------- #
# Plots
# --------------------------------------------------------------------------- #
def plot_confusion(cm: list[list[int]], classes: list[str], out: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    arr = np.array(cm, dtype=float)
    norm = arr / np.clip(arr.sum(axis=1, keepdims=True), 1, None)

    fig, ax = plt.subplots(figsize=(11, 9))
    im = ax.imshow(norm, cmap="Blues", vmin=0, vmax=1)
    short = [c.replace("Tomato___", "").replace("_", " ")[:26] for c in classes]
    ax.set_xticks(range(len(classes)), short, rotation=45, ha="right", fontsize=8)
    ax.set_yticks(range(len(classes)), short, fontsize=8)
    ax.set_xlabel("Predicted"); ax.set_ylabel("True")
    ax.set_title("Confusion matrix (row-normalised)")
    for i in range(len(classes)):
        for j in range(len(classes)):
            if arr[i, j]:
                ax.text(j, i, int(arr[i, j]), ha="center", va="center",
                        fontsize=7, color="white" if norm[i, j] > 0.5 else "black")
    fig.colorbar(im, ax=ax, fraction=0.046)
    fig.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=200)
    plt.close(fig)
    print(f"[plot] {out}")


# --------------------------------------------------------------------------- #
# Driver
# --------------------------------------------------------------------------- #
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", help="path to a .tflite file")
    ap.add_argument("--arch", help="architecture (selects preprocessing)")
    ap.add_argument("--split", default="test", choices=["test", "val", "field"])
    ap.add_argument("--compare", nargs="*", help="glob(s) of saved *.npz preds")
    ap.add_argument("--config", default="configs/config.yaml")
    args = ap.parse_args()

    cfg = load_config(args.config)
    reports = Path(cfg["paths"]["reports"])
    reports.mkdir(parents=True, exist_ok=True)

    if args.compare:
        files = sorted(f for pattern in args.compare for f in glob.glob(pattern))
        out = reports / "statistical_comparison.json"
        out.write_text(json.dumps(compare_all(files), indent=2))
        print(f"[report] {out}")
        return

    if not (args.model and args.arch):
        ap.error("--model and --arch are required unless --compare is used")

    classes = cfg["data"]["classes"]
    if args.split == "field":
        ds = make_field_dataset(cfg, args.arch)
        if ds is None:
            print("No field dataset present. See Sec 3.2.2 - collecting it is "
                  "the highest-value remaining task in this project.")
            return
    else:
        ds = make_dataset(cfg, args.split, args.arch,
                          shuffle=False, augment_data=False)

    probs, y_true = tflite_predict(args.model, ds)
    results = evaluate(probs, y_true, classes)
    results["model"] = args.model
    results["split"] = args.split

    tag = f"{Path(args.model).parent.name}_{Path(args.model).stem}_{args.split}"
    np.savez(reports / f"preds_{tag}.npz", probs=probs, y_true=y_true)
    (reports / f"eval_{tag}.json").write_text(json.dumps(results, indent=2))
    plot_confusion(results["confusion_matrix"], classes,
                   reports / f"confusion_{tag}.png")

    print(f"\n{results['sklearn_report']}")
    print(f"accuracy    {results['accuracy']:.4f}  "
          f"95% CI [{results['accuracy_ci95'][0]:.4f}, {results['accuracy_ci95'][1]:.4f}]")
    print(f"macro F1    {results['macro_f1']:.4f}")
    print(f"kappa       {results['cohen_kappa']:.4f}")
    print(f"ECE         {results['expected_calibration_error']:.4f}")
    print(f"\n[report] {reports / f'eval_{tag}.json'}")


if __name__ == "__main__":
    main()
