"""
Convert and evaluate the MobileNetV2 seeds that were trained but never taken
through the deployment pipeline.

Seed 42 was converted and evaluated during pipeline validation; 1337 and 2026
were trained at the same time but left as Keras checkpoints. Chapter 3 Sec 3.2.1
requires results across three seeds, so this closes that gap before any
architecture comparison is attempted.

Runs sequentially rather than in parallel: two TensorFlow processes competing
for the same CPU produce latency figures that describe the contention, not the
model.
"""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

PY = sys.executable
ARCH = "mobilenetv2"
SEEDS = (1337, 2026)
CONFIGS = ("c0_fp32", "c1_int8_ptq")


def run(args: list[str]) -> int:
    print(f"\n>>> {' '.join(args)}", flush=True)
    return subprocess.run([PY, "-m", *args]).returncode


def main() -> None:
    for seed in SEEDS:
        print(f"\n{'=' * 62}\n  seed {seed}: convert\n{'=' * 62}", flush=True)
        rc = run(["src.optimize", "--arch", ARCH, "--seed", str(seed),
                  "--configs", "fp32,int8_ptq"])
        if rc != 0:
            print(f"[warn] conversion failed for seed {seed} (rc={rc})", flush=True)
            continue

        for cfg in CONFIGS:
            model = f"artifacts/tflite/{ARCH}_seed{seed}/{cfg}.tflite"
            if not Path(model).exists():
                print(f"[warn] missing artefact {model}", flush=True)
                continue
            print(f"\n--- seed {seed}: evaluate {cfg} ---", flush=True)
            run(["src.evaluate", "--model", model, "--arch", ARCH, "--split", "test"])

    print("\n>>> paired comparison across every saved prediction set", flush=True)
    run(["src.evaluate", "--compare", "artifacts/reports/preds_*_test.npz"])
    print("\n[done] remaining seeds processed", flush=True)


if __name__ == "__main__":
    main()
