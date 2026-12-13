"""Evaluate every converted artefact against the PlantDoc tomato subset."""
from __future__ import annotations

import glob
import subprocess
import sys
from pathlib import Path

for model in sorted(glob.glob("artifacts/tflite/*/*.tflite")):
    arch = Path(model).parent.name.rsplit("_seed", 1)[0]
    print(f"\n=== {model} ({arch}) ===", flush=True)
    subprocess.run([sys.executable, "-m", "src.plantdoc", "eval",
                    "--model", model, "--arch", arch])
print("\n[done] PlantDoc evaluation complete", flush=True)
