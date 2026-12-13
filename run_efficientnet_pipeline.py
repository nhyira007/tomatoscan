"""
Take EfficientNet-Lite0 through the identical pipeline MobileNetV2 went through.

Convert, evaluate, perturb, then evaluate on PlantDoc, for all three seeds. Runs
sequentially: concurrent TensorFlow processes on this CPU roughly double each
other's runtime and would distort nothing here except the wall clock, but there
is no benefit either.
"""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

PY = sys.executable
ARCH = "efficientnet_lite0"
SEEDS = (42, 1337, 2026)
CONFIGS = ("c0_fp32", "c1_int8_ptq")


def run(args: list[str]) -> int:
    print(f"\n>>> {' '.join(args)}", flush=True)
    return subprocess.run([PY, "-m", *args]).returncode


def main() -> None:
    for seed in SEEDS:
        print(f"\n{'=' * 64}\n  {ARCH} seed {seed}: convert\n{'=' * 64}", flush=True)
        if run(["src.optimize", "--arch", ARCH, "--seed", str(seed),
                "--configs", "fp32,int8_ptq"]) != 0:
            print(f"[warn] conversion failed for seed {seed}", flush=True)
            continue

        for cfg in CONFIGS:
            model = f"artifacts/tflite/{ARCH}_seed{seed}/{cfg}.tflite"
            if not Path(model).exists():
                print(f"[warn] missing {model}", flush=True)
                continue
            run(["src.evaluate", "--model", model, "--arch", ARCH, "--split", "test"])
            run(["src.perturb", "--model", model, "--arch", ARCH])
            run(["src.plantdoc", "eval", "--model", model, "--arch", ARCH])

    print("\n>>> paired comparison across every saved prediction set", flush=True)
    run(["src.evaluate", "--compare", "artifacts/reports/preds_*_test.npz"])
    print("\n[done] EfficientNet-Lite0 pipeline complete", flush=True)


if __name__ == "__main__":
    main()
