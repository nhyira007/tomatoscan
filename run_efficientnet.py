"""
Train EfficientNet-Lite0 across the three seeds, once the seed-conversion run
has released the CPU.

Waits rather than starting immediately: two TensorFlow processes on the same
CPU roughly double each other's epoch time, and this machine has no GPU.
"""
from __future__ import annotations

import subprocess
import sys
import time

WAIT_FOR_PID = 49196          # run_remaining_seeds.py
POLL_SECONDS = 30


def still_running(pid: int) -> bool:
    out = subprocess.run(
        ["powershell", "-NoProfile", "-Command",
         f"if (Get-Process -Id {pid} -ErrorAction SilentlyContinue) {{'yes'}} else {{'no'}}"],
        capture_output=True, text=True,
    ).stdout.strip()
    return out == "yes"


def main() -> None:
    waited = 0
    while still_running(WAIT_FOR_PID):
        time.sleep(POLL_SECONDS)
        waited += POLL_SECONDS
        if waited % 300 == 0:
            print(f"[wait] seed run still active after {waited // 60} min", flush=True)

    print("[start] CPU free; beginning EfficientNet-Lite0 training", flush=True)
    subprocess.run([sys.executable, "-m", "src.train",
                    "--arch", "efficientnet_lite0", "--seed", "all"])
    print("[done] EfficientNet-Lite0 training finished", flush=True)


if __name__ == "__main__":
    main()
