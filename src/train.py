"""
Two-stage transfer-learning training (Chapter 3, Sec 3.4).

Stage 1: backbone frozen, new head trained at 1e-3.
Stage 2: top `unfreeze_fraction` of backbone unfrozen, trained at 1e-5.

Controls that make the architecture comparison valid:
  * identical splits (from the manifest), identical augmentation, identical
    batch size, identical schedule and identical seeds across architectures;
  * BatchNorm layers kept in inference mode while frozen - otherwise the
    running statistics drift under a frozen backbone and results become
    irreproducible;
  * early stopping and checkpointing on validation MACRO-F1, not accuracy,
    because the dataset is imbalanced.

Usage:
    python -m src.train --arch mobilenetv2 --seed 42
    python -m src.train --arch all --seed all      # full grid (9 runs)
"""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import numpy as np
import tensorflow as tf

from src.data import (class_weights, load_config, make_dataset)

ARCHITECTURES = ("mobilenetv2", "efficientnet_lite0", "resnet50")


# --------------------------------------------------------------------------- #
# Reproducibility
# --------------------------------------------------------------------------- #
def set_seeds(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    tf.random.set_seed(seed)
    tf.keras.utils.set_random_seed(seed)


# --------------------------------------------------------------------------- #
# Metrics
# --------------------------------------------------------------------------- #
class MacroF1(tf.keras.metrics.Metric):
    """Macro-averaged F1 over one-hot targets and softmax outputs."""

    def __init__(self, n_classes: int, name: str = "macro_f1", **kw):
        super().__init__(name=name, **kw)
        self.n = n_classes
        self.tp = self.add_weight(name="tp", shape=(n_classes,), initializer="zeros")
        self.fp = self.add_weight(name="fp", shape=(n_classes,), initializer="zeros")
        self.fn = self.add_weight(name="fn", shape=(n_classes,), initializer="zeros")

    def update_state(self, y_true, y_pred, sample_weight=None):
        y_t = tf.one_hot(tf.argmax(y_true, -1), self.n)
        y_p = tf.one_hot(tf.argmax(y_pred, -1), self.n)
        self.tp.assign_add(tf.reduce_sum(y_t * y_p, axis=0))
        self.fp.assign_add(tf.reduce_sum((1 - y_t) * y_p, axis=0))
        self.fn.assign_add(tf.reduce_sum(y_t * (1 - y_p), axis=0))

    def result(self):
        f1 = 2 * self.tp / (2 * self.tp + self.fp + self.fn + tf.keras.backend.epsilon())
        return tf.reduce_mean(f1)

    def reset_state(self):
        for v in (self.tp, self.fp, self.fn):
            v.assign(tf.zeros((self.n,)))


# --------------------------------------------------------------------------- #
# Model factory
# --------------------------------------------------------------------------- #
def build_backbone(architecture: str, input_shape=(224, 224, 3)):
    """
    Return (backbone, n_params). All backbones are ImageNet-pretrained and
    returned WITHOUT their classification head.

    Note on EfficientNet-Lite0: it is not in tf.keras.applications. The
    canonical source is TensorFlow Hub. If the Hub download fails in your Colab
    session (it occasionally does behind proxies), EfficientNetB0 is the
    documented fallback - but say so explicitly in Chapter 4, because B0 has
    squeeze-and-excitation blocks and swish activation that Lite0 deliberately
    removes for edge deployment, which changes the quantization result you are
    trying to measure.
    """
    if architecture == "mobilenetv2":
        return tf.keras.applications.MobileNetV2(
            input_shape=input_shape, include_top=False, weights="imagenet")

    if architecture == "resnet50":
        return tf.keras.applications.ResNet50(
            input_shape=input_shape, include_top=False, weights="imagenet")

    if architecture == "efficientnet_lite0":
        # Loaded from KerasHub, NOT TensorFlow Hub.
        #
        # The tfhub.dev EfficientNet-Lite0 feature-vector module is published in
        # the TF1 Hub format, which raises
        #   "Setting hub.KerasLayer.trainable = True is unsupported when
        #    loading from the TF1 Hub format"
        # and therefore cannot be fine-tuned at all - the two-stage protocol in
        # Sec 3.5.1 requires a trainable backbone. tensorflow_hub is
        # additionally a Keras 2 library and its KerasLayer is rejected by
        # Keras 3, which TensorFlow 2.16 bundles.
        #
        # The KerasHub preset is Keras 3 native, carries ImageNet weights
        # (RandAugment recipe) and is trainable. Note that its inputs must be
        # standardised with ImageNet mean/std, not scaled to [-1, 1]; see
        # preprocess_fn in src/data.py.
        try:
            import keras_hub
            backbone = keras_hub.models.Backbone.from_preset(
                "hf://keras/efficientnet_lite0_ra_imagenet")
            backbone._name = "efficientnet_lite0"
            return backbone
        except Exception as exc:
            raise RuntimeError(
                f"EfficientNet-Lite0 could not be loaded from KerasHub ({exc}).\n"
                "Options, in order of preference:\n"
                "  1. Retry - the preset is cached after the first success, but "
                "the initial download requires network access.\n"
                "  2. Download the preset once and load from a local path.\n"
                "  3. Substitute EfficientNetB0 and DOCUMENT the substitution.\n"
                "Do not silently swap in B0; the Lite variant's removal of SE "
                "blocks and swish is precisely what makes it quantization-friendly, "
                "and that property is what Sec 2.8.1 predicts a result about."
            ) from exc

    raise ValueError(f"Unknown architecture: {architecture}")


def build_model(architecture: str, n_classes: int, dropout: float = 0.3):
    backbone = build_backbone(architecture)
    backbone.trainable = False

    inputs = tf.keras.Input(shape=(224, 224, 3), name="input_image")
    x = backbone(inputs, training=False)          # keeps BN in inference mode
    if len(x.shape) == 4:                          # conv feature map
        x = tf.keras.layers.GlobalAveragePooling2D(name="gap")(x)
    x = tf.keras.layers.Dropout(dropout, name="dropout")(x)
    outputs = tf.keras.layers.Dense(n_classes, activation="softmax",
                                    name="predictions")(x)

    model = tf.keras.Model(inputs, outputs, name=f"{architecture}_tomato")
    return model, backbone


def unfreeze_top(backbone, fraction: float) -> int:
    """Unfreeze the top `fraction` of layers, keeping every BN layer frozen."""
    layers = backbone.layers
    cut = int(len(layers) * (1.0 - fraction))
    backbone.trainable = True
    for i, layer in enumerate(layers):
        if i < cut or isinstance(layer, tf.keras.layers.BatchNormalization):
            layer.trainable = False
        else:
            layer.trainable = True
    n_trainable = sum(1 for l in layers if l.trainable)
    print(f"[unfreeze] {n_trainable}/{len(layers)} layers trainable "
          f"(BatchNorm held frozen throughout)")
    return cut


# --------------------------------------------------------------------------- #
# Schedules and callbacks
# --------------------------------------------------------------------------- #
class WarmupCosine(tf.keras.optimizers.schedules.LearningRateSchedule):
    def __init__(self, base_lr, total_steps, warmup_steps):
        self.base_lr, self.total_steps = base_lr, float(total_steps)
        self.warmup_steps = float(max(1, warmup_steps))

    def __call__(self, step):
        step = tf.cast(step, tf.float32)
        warm = self.base_lr * step / self.warmup_steps
        prog = (step - self.warmup_steps) / max(1.0, self.total_steps - self.warmup_steps)
        cos = 0.5 * self.base_lr * (1.0 + tf.cos(np.pi * tf.clip_by_value(prog, 0.0, 1.0)))
        return tf.where(step < self.warmup_steps, warm, cos)

    def get_config(self):
        return {"base_lr": self.base_lr, "total_steps": self.total_steps,
                "warmup_steps": self.warmup_steps}


def callbacks_for(ckpt_path: Path, patience: int, log_dir: Path):
    return [
        tf.keras.callbacks.ModelCheckpoint(
            str(ckpt_path), monitor="val_macro_f1", mode="max",
            save_best_only=True, save_weights_only=False, verbose=1),
        tf.keras.callbacks.EarlyStopping(
            monitor="val_macro_f1", mode="max", patience=patience,
            restore_best_weights=True, verbose=1),
        tf.keras.callbacks.CSVLogger(str(log_dir / "history.csv"), append=True),
        tf.keras.callbacks.TensorBoard(log_dir=str(log_dir)),
    ]


# --------------------------------------------------------------------------- #
# Training
# --------------------------------------------------------------------------- #
def train_one(cfg: dict, architecture: str, seed: int, tag: str = "") -> Path:
    set_seeds(seed)
    tcfg = cfg["train"]
    classes = cfg["data"]["classes"]
    n_classes = len(classes)

    # `tag` exists so that a run which changes the data pipeline rather than the
    # architecture gets its own directory. Without it the background-replacement
    # runs of Sec 3.4.3 would write to artifacts/models/<arch>_seed<n>/ and
    # overwrite the very baseline they are supposed to be compared against.
    # It defaults to empty, so every existing run name is unchanged.
    run = f"{architecture}_seed{seed}" + (f"_{tag}" if tag else "")
    model_dir = Path(cfg["paths"]["models"]) / run
    # `paths.logs` exists because `paths.models` alone is not enough to keep two
    # experiments apart. config_improved.yaml redirects models/tflite/reports but
    # inherits `artifacts`, so an 11-class run named mobilenetv2_seed42 wrote its
    # CSVLogger and TensorBoard output into the 10-class baseline's log
    # directory. CSVLogger is opened with append=True, so the baseline's rows
    # survived and the 11-class rows were added after them, leaving one
    # history.csv describing two experiments with the epoch counter restarting
    # in the middle. No computed metric reads history.csv, so no result in the
    # thesis is affected; the training-curve record is. Defaults to the previous
    # path, so every existing run name and location is unchanged.
    log_root = cfg["paths"].get("logs") or (Path(cfg["paths"]["artifacts"]) / "logs")
    log_dir = Path(log_root) / run
    model_dir.mkdir(parents=True, exist_ok=True)
    log_dir.mkdir(parents=True, exist_ok=True)

    train_ds = make_dataset(cfg, "train", architecture)
    val_ds = make_dataset(cfg, "val", architecture)
    steps = tf.data.experimental.cardinality(train_ds).numpy()
    weights = class_weights(cfg) if tcfg["class_weighting"] else None

    model, backbone = build_model(architecture, n_classes)
    loss = tf.keras.losses.CategoricalCrossentropy(
        label_smoothing=tcfg["label_smoothing"])
    metrics = ["accuracy", MacroF1(n_classes)]

    # ---------- Stage 1: frozen backbone, head only ----------
    print(f"\n=== {run} | Stage 1: head training ===")
    model.compile(optimizer=tf.keras.optimizers.Adam(tcfg["stage1_lr"]),
                  loss=loss, metrics=metrics)
    model.fit(train_ds, validation_data=val_ds,
              epochs=tcfg["stage1_epochs"],
              class_weight=weights,
              callbacks=callbacks_for(model_dir / "stage1.keras",
                                      tcfg["early_stopping_patience"], log_dir),
              verbose=2)

    # ---------- Stage 2: partial unfreeze, fine-tune ----------
    print(f"\n=== {run} | Stage 2: fine-tuning ===")
    cut = unfreeze_top(backbone, tcfg["unfreeze_fraction"])
    schedule = WarmupCosine(tcfg["stage2_lr"],
                            total_steps=tcfg["stage2_epochs"] * steps,
                            warmup_steps=tcfg["warmup_epochs"] * steps)
    model.compile(optimizer=tf.keras.optimizers.Adam(schedule),
                  loss=loss, metrics=metrics)
    history = model.fit(train_ds, validation_data=val_ds,
                        epochs=tcfg["stage2_epochs"],
                        class_weight=weights,
                        callbacks=callbacks_for(model_dir / "best.keras",
                                                tcfg["early_stopping_patience"],
                                                log_dir),
                        verbose=2)

    final = model_dir / "final.keras"
    model.save(final)

    (model_dir / "run.json").write_text(json.dumps({
        "architecture": architecture,
        "seed": seed,
        "tag": tag,
        # Recorded so a run's provenance can be read off the artefact rather
        # than inferred from the directory name.
        "background_replace": cfg.get("augment", {}).get(
            "background_replace", {}).get("enabled", False),
        "unfreeze_cut_layer_index": cut,
        "trainable_params": int(sum(
            np.prod(v.shape) for v in model.trainable_variables)),
        "total_params": model.count_params(),
        "best_val_macro_f1": float(max(history.history.get("val_macro_f1", [0]))),
        "epochs_run": len(history.history.get("loss", [])),
        "config": cfg["train"],
    }, indent=2))

    print(f"[done] {run} -> {final}")
    return final


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arch", default="mobilenetv2",
                    choices=list(ARCHITECTURES) + ["all"])
    ap.add_argument("--seed", default="42")
    ap.add_argument("--config", default="configs/config.yaml")
    ap.add_argument("--tag", default="",
                    help="suffix for the run directory, e.g. --tag bgaug")
    ap.add_argument("--bg-replace", dest="bg_replace", action="store_true",
                    help="enable background-replacement augmentation (Sec 3.4.3) "
                         "for this run, overriding the config flag")
    args = ap.parse_args()

    cfg = load_config(args.config)

    # Overriding here rather than editing config.yaml keeps the committed
    # baseline configuration authoritative: a baseline rerun cannot pick up the
    # augmentation by accident because someone left a flag flipped in the file.
    tag = args.tag
    if args.bg_replace:
        cfg.setdefault("augment", {}).setdefault("background_replace", {})
        cfg["augment"]["background_replace"]["enabled"] = True
        tag = tag or "bgaug"

    archs = ARCHITECTURES if args.arch == "all" else (args.arch,)
    seeds = cfg["train"]["seeds"] if args.seed == "all" else (int(args.seed),)

    for arch in archs:
        for seed in seeds:
            train_one(cfg, arch, seed, tag=tag)


if __name__ == "__main__":
    main()
