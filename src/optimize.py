"""
Model compression and TFLite/LiteRT conversion (Chapter 3, Secs 3.5 - 3.6).

Produces four configurations per architecture:
    C0  fp32          FP32 TFLite baseline
    C1  int8_ptq      Full-integer post-training quantization
    C2  int8_qat      Quantization-aware training, then full-integer conversion
    C3  pruned_int8   Magnitude pruning at each target sparsity, then INT8

An honest note carried through into the reports this script writes:
tfmot's standard magnitude pruning produces UNSTRUCTURED sparsity. That reduces
the compressed file size but does NOT reduce latency on the standard TFLite CPU
path, which has no sparse kernels. Expect size reduction with flat latency, and
report it that way. Claiming a speed-up you did not measure is the kind of
error an examiner will find.

Usage:
    python -m src.optimize --arch mobilenetv2 --seed 42 --configs all
"""
from __future__ import annotations

import argparse
import json
import tempfile
from pathlib import Path

import numpy as np
import tensorflow as tf

from src.data import (load_config, make_dataset, representative_dataset)
from src.train import MacroF1, WarmupCosine, set_seeds


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
def _run_name(arch: str, seed: int, run_tag: str = "") -> str:
    """
    Directory name for one training run.

    `run_tag` mirrors src.train's --tag. It exists because a run that changes
    the data pipeline rather than the architecture - the background-replacement
    augmentation of Sec 3.4.3 - needs its own directory, and this module must be
    able to find it. It defaults to empty, so every name this produced before is
    produced identically now.
    """
    return f"{arch}_seed{seed}" + (f"_{run_tag}" if run_tag else "")


def _load_keras(cfg: dict, arch: str, seed: int,
                run_tag: str = "") -> tf.keras.Model:
    path = (Path(cfg["paths"]["models"]) / _run_name(arch, seed, run_tag)
            / "best.keras")
    if not path.exists():
        path = path.with_name("final.keras")
    if not path.exists():
        raise FileNotFoundError(f"No trained model at {path}. Run src.train first.")
    return tf.keras.models.load_model(
        path, custom_objects={"MacroF1": MacroF1, "WarmupCosine": WarmupCosine},
        compile=False)


def _converter_from_model(model: tf.keras.Model, tmp: Path):
    """
    Build a TFLiteConverter for `model` via an intermediate SavedModel.

    Why not TFLiteConverter.from_keras_model directly: under TF 2.16 with
    Keras 3, that path crashes inside the MLIR converter on these nested
    functional models (a backbone Model wrapped in an outer Model), with
    "error: missing attribute 'value'" followed by
    "LLVM ERROR: Failed to infer result type(s)".

    Exporting to SavedModel and converting from that is the supported route
    for Keras 3 and produces the same graph. Verified: identical layer
    structure, and top-1 agreement is checked by verify_conversion below.
    """
    sm_dir = tmp / "saved_model"
    model.export(str(sm_dir), verbose=False)
    return tf.lite.TFLiteConverter.from_saved_model(str(sm_dir))


def _save(tflite_bytes: bytes, out: Path) -> dict:
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_bytes(tflite_bytes)
    size_mb = len(tflite_bytes) / (1024 * 1024)
    print(f"[saved] {out.name}  {size_mb:.2f} MB")
    return {"path": str(out), "size_bytes": len(tflite_bytes), "size_mb": round(size_mb, 3)}


def _report_quantization_coverage(tflite_bytes: bytes) -> dict:
    """
    Report the dtype of every operator's tensors so you can state whether the
    model is FULLY integer or partially float. This matters: a model with float
    fallbacks cannot run on an integer-only NNAPI accelerator, which changes
    the latency interpretation completely.
    """
    interp = tf.lite.Interpreter(model_content=tflite_bytes)
    interp.allocate_tensors()
    dtypes: dict[str, int] = {}
    for d in interp.get_tensor_details():
        name = np.dtype(d["dtype"]).name
        dtypes[name] = dtypes.get(name, 0) + 1
    inp = interp.get_input_details()[0]
    out = interp.get_output_details()[0]
    coverage = {
        "tensor_dtype_counts": dtypes,
        "input_dtype": np.dtype(inp["dtype"]).name,
        "output_dtype": np.dtype(out["dtype"]).name,
        "input_quantization": [float(x) for x in inp["quantization"]],
        "fully_integer": np.dtype(inp["dtype"]).name in ("int8", "uint8")
                         and "float32" not in dtypes,
    }
    if not coverage["fully_integer"]:
        print("[warn] model is NOT fully integer - some ops fall back to float. "
              "Record this in Chapter 4; it affects NNAPI delegation.")
    return coverage


# --------------------------------------------------------------------------- #
# C0 - FP32 baseline
# --------------------------------------------------------------------------- #
def convert_fp32(model: tf.keras.Model, out: Path) -> dict:
    with tempfile.TemporaryDirectory() as tmp:
        converter = _converter_from_model(model, Path(tmp))
        blob = converter.convert()
    return _save(blob, out)


# --------------------------------------------------------------------------- #
# C1 - Post-training INT8
# --------------------------------------------------------------------------- #
def convert_int8_ptq(model: tf.keras.Model, cfg: dict, arch: str,
                     out: Path) -> dict:
    n = cfg["optimize"]["representative_samples"]

    with tempfile.TemporaryDirectory() as tmp:
        converter = _converter_from_model(model, Path(tmp))
        converter.optimizations = [tf.lite.Optimize.DEFAULT]
        converter.representative_dataset = lambda: representative_dataset(cfg, arch, n)
        # Force full integer: fail loudly rather than silently emitting float ops.
        converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
        converter.inference_input_type = tf.int8
        converter.inference_output_type = tf.int8

        blob = converter.convert()

    meta = _save(blob, out)
    meta["quantization"] = _report_quantization_coverage(blob)
    return meta


# --------------------------------------------------------------------------- #
# C2 - Quantization-aware training
# --------------------------------------------------------------------------- #
def train_qat(model: tf.keras.Model, cfg: dict, arch: str,
              seed: int) -> tf.keras.Model:
    import tensorflow_model_optimization as tfmot

    set_seeds(seed)
    ocfg = cfg["optimize"]
    n_classes = len(cfg["data"]["classes"])

    try:
        q_model = tfmot.quantization.keras.quantize_model(model)
    except Exception as exc:
        raise RuntimeError(
            f"quantize_model failed for {arch}: {exc}\n"
            "This usually means an unsupported layer type. Options: apply QAT "
            "selectively with quantize_annotate_layer, or report QAT as "
            "attempted-and-infeasible for this architecture - a negative result "
            "you should state rather than hide."
        ) from exc

    q_model.compile(
        optimizer=tf.keras.optimizers.Adam(ocfg["qat_lr"]),
        loss=tf.keras.losses.CategoricalCrossentropy(
            label_smoothing=cfg["train"]["label_smoothing"]),
        metrics=["accuracy", MacroF1(n_classes)])

    q_model.fit(make_dataset(cfg, "train", arch),
                validation_data=make_dataset(cfg, "val", arch),
                epochs=ocfg["qat_epochs"], verbose=2)
    return q_model


def convert_qat(q_model: tf.keras.Model, out: Path) -> dict:
    with tempfile.TemporaryDirectory() as tmp:
        converter = _converter_from_model(q_model, Path(tmp))
        converter.optimizations = [tf.lite.Optimize.DEFAULT]
        converter.inference_input_type = tf.int8
        converter.inference_output_type = tf.int8
        blob = converter.convert()

    meta = _save(blob, out)
    meta["quantization"] = _report_quantization_coverage(blob)
    return meta


# --------------------------------------------------------------------------- #
# C3 - Pruning
# --------------------------------------------------------------------------- #
def prune_model(model: tf.keras.Model, cfg: dict, arch: str,
                sparsity: float, seed: int) -> tf.keras.Model:
    import tensorflow_model_optimization as tfmot

    set_seeds(seed)
    ocfg = cfg["optimize"]
    train_ds = make_dataset(cfg, "train", arch)
    steps = int(tf.data.experimental.cardinality(train_ds).numpy())
    end_step = steps * ocfg["prune_epochs"]

    schedule = tfmot.sparsity.keras.PolynomialDecay(
        initial_sparsity=0.0, final_sparsity=sparsity,
        begin_step=0, end_step=end_step)

    p_model = tfmot.sparsity.keras.prune_low_magnitude(
        model, pruning_schedule=schedule)
    p_model.compile(
        optimizer=tf.keras.optimizers.Adam(cfg["train"]["stage2_lr"]),
        loss=tf.keras.losses.CategoricalCrossentropy(
            label_smoothing=cfg["train"]["label_smoothing"]),
        metrics=["accuracy", MacroF1(len(cfg["data"]["classes"]))])

    p_model.fit(train_ds, validation_data=make_dataset(cfg, "val", arch),
                epochs=ocfg["prune_epochs"],
                callbacks=[tfmot.sparsity.keras.UpdatePruningStep()],
                verbose=2)

    return tfmot.sparsity.keras.strip_pruning(p_model)


def measure_sparsity(model: tf.keras.Model) -> float:
    zeros = total = 0
    for w in model.trainable_weights:
        if len(w.shape) < 2:            # skip biases and BN parameters
            continue
        arr = w.numpy()
        zeros += int(np.sum(arr == 0))
        total += arr.size
    return zeros / total if total else 0.0


# --------------------------------------------------------------------------- #
# Verification (Sec 3.6)
# --------------------------------------------------------------------------- #
def verify_conversion(keras_model: tf.keras.Model, tflite_path: Path,
                      cfg: dict, arch: str, n_samples: int = 500) -> dict:
    """
    Compare Keras and TFLite predictions on the same images.

    For FP32 this should be near-exact. For INT8 it will not be, and the
    quantity to report is the TOP-1 AGREEMENT RATE - the fraction of images on
    which the quantized model predicts what its FP32 parent predicted.
    """
    interp = tf.lite.Interpreter(model_path=str(tflite_path))
    interp.allocate_tensors()
    inp_d, out_d = interp.get_input_details()[0], interp.get_output_details()[0]

    ds = make_dataset(cfg, "test", arch, shuffle=False,
                      augment_data=False, batch=False).take(n_samples)

    agree = 0
    n = 0
    max_abs_diff = 0.0
    for img, _ in ds:
        batch = tf.expand_dims(img, 0)
        keras_out = keras_model.predict(batch, verbose=0)[0]

        x = batch.numpy()
        if inp_d["dtype"] in (np.int8, np.uint8):
            scale, zero = inp_d["quantization"]
            x = np.clip(np.round(x / scale + zero), -128, 127).astype(inp_d["dtype"])
        interp.set_tensor(inp_d["index"], x.astype(inp_d["dtype"]))
        interp.invoke()
        lite_out = interp.get_tensor(out_d["index"])[0].astype(np.float32)
        if out_d["dtype"] in (np.int8, np.uint8):
            scale, zero = out_d["quantization"]
            lite_out = scale * (lite_out - zero)

        agree += int(np.argmax(keras_out) == np.argmax(lite_out))
        max_abs_diff = max(max_abs_diff,
                           float(np.max(np.abs(keras_out - lite_out))))
        n += 1

    result = {"samples": n,
              "top1_agreement": round(agree / n, 4) if n else 0.0,
              "max_abs_output_diff": round(max_abs_diff, 6)}
    print(f"[verify] {tflite_path.name}: top-1 agreement with Keras "
          f"{result['top1_agreement']:.2%}")
    if result["top1_agreement"] < 0.95:
        print("[warn] agreement below 95% - investigate before benchmarking. "
              "Common causes: too few representative samples, or an activation "
              "range outlier saturating the quantization scale.")
    return result


# --------------------------------------------------------------------------- #
# Driver
# --------------------------------------------------------------------------- #
def run(cfg: dict, arch: str, seed: int, configs: list[str],
        run_tag: str = "") -> None:
    name = _run_name(arch, seed, run_tag)
    model = _load_keras(cfg, arch, seed, run_tag)
    out_dir = Path(cfg["paths"]["tflite"]) / name
    report: dict = {"architecture": arch, "seed": seed, "tag": run_tag,
                    "configs": {}}

    if "fp32" in configs:
        p = out_dir / "c0_fp32.tflite"
        meta = convert_fp32(model, p)
        meta["verification"] = verify_conversion(model, p, cfg, arch)
        report["configs"]["c0_fp32"] = meta

    if "int8_ptq" in configs:
        p = out_dir / "c1_int8_ptq.tflite"
        meta = convert_int8_ptq(model, cfg, arch, p)
        meta["verification"] = verify_conversion(model, p, cfg, arch)
        report["configs"]["c1_int8_ptq"] = meta

    if "int8_qat" in configs:
        p = out_dir / "c2_int8_qat.tflite"
        q_model = train_qat(model, cfg, arch, seed)
        meta = convert_qat(q_model, p)
        meta["verification"] = verify_conversion(q_model, p, cfg, arch)
        report["configs"]["c2_int8_qat"] = meta

    if "pruned" in configs:
        for sparsity in cfg["optimize"]["prune_sparsities"]:
            tag = f"c3_pruned{int(sparsity * 100)}_int8"
            p = out_dir / f"{tag}.tflite"
            pruned = prune_model(model, cfg, arch, sparsity, seed)
            achieved = measure_sparsity(pruned)
            meta = convert_int8_ptq(pruned, cfg, arch, p)
            meta["target_sparsity"] = sparsity
            meta["achieved_sparsity"] = round(achieved, 4)
            meta["sparsity_type"] = "unstructured"
            meta["latency_expectation"] = (
                "Unstructured sparsity: expect file-size reduction with NO "
                "latency change on the standard TFLite CPU path. Report "
                "accordingly.")
            meta["verification"] = verify_conversion(pruned, p, cfg, arch)
            report["configs"][tag] = meta

    out = Path(cfg["paths"]["reports"]) / f"optimize_{name}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2))
    print(f"\n[report] {out}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arch", required=True)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--configs", default="all",
                    help="comma list of: fp32,int8_ptq,int8_qat,pruned | all")
    ap.add_argument("--config", default="configs/config.yaml")
    ap.add_argument("--tag", default="",
                    help="run-directory suffix, matching src.train --tag "
                         "(e.g. --tag bgaug)")
    args = ap.parse_args()

    cfg = load_config(args.config)
    configs = (["fp32", "int8_ptq", "int8_qat", "pruned"]
               if args.configs == "all" else args.configs.split(","))
    run(cfg, args.arch, args.seed, configs, run_tag=args.tag)


if __name__ == "__main__":
    main()
