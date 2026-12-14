"""Cross-device latency table for Sec 3.8.2 / 3.8.3.

Collects every on-device benchmark JSON under artifacts/reports/device/ and
writes one table of architecture x configuration x delegate x device.

Two things this deliberately does not hide:

1. **The delegate that was asked for is not always the delegate that ran.** The
   TFLite GPU delegate falls back to the CPU path silently, and the table
   therefore prints what actually ran, not what was requested. A row where the
   two differ is a result about the hardware, not a failed measurement.

2. **Thermal state.** A sweep taken while the device reports `severe` thermal
   throttling is not comparable with one taken cool, so the state is carried
   into the table rather than averaged away.

Run:
    python -m src.device_table
"""
from __future__ import annotations

import json
from pathlib import Path

REPORTS = Path("artifacts/reports/device")
OUT = Path("artifacts/reports/device_comparison.md")

# Asset filename -> architecture. The benchmark harness loads models by asset
# name, and TomatoClassifier.normalizationFor() keys off the same substrings,
# so these names are the architecture's identity on the device.
ARCH = {
    "c0_fp32.tflite": "MobileNetV2",
    "c1_int8_ptq.tflite": "MobileNetV2",
    "efficientnet_lite0_c0_fp32.tflite": "EfficientNet-Lite0",
    "efficientnet_lite0_c1_int8_ptq.tflite": "EfficientNet-Lite0",
    "resnet50_c0_fp32.tflite": "ResNet50",
    "resnet50_c1_int8_ptq.tflite": "ResNet50",
}
ARCH_ORDER = ["MobileNetV2", "EfficientNet-Lite0", "ResNet50"]
CONFIG_ORDER = ["FP32", "INT8"]
DELEGATE_ORDER = ["CPU", "NNAPI", "GPU"]


def _config(model: str) -> str:
    return "INT8" if "int8" in model else "FP32"


def _num(v) -> float | None:
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


def _collect() -> tuple[list[dict], dict[str, dict]]:
    """Every result row, plus the conditions each device directory recorded."""
    rows: list[dict] = []
    conditions: dict[str, dict] = {}

    for path in sorted(REPORTS.rglob("benchmark_*.json")):
        # utf-8-sig: the harness writes a BOM through adb exec-out redirection.
        try:
            payload = json.loads(path.read_text(encoding="utf-8-sig"))
        except json.JSONDecodeError:
            print(f"[skip] {path} is not valid JSON")
            continue

        # A run directory names the sweep; files at the root are the Pixel 6,
        # which was collected before the per-device layout existed.
        group = path.parent.name if path.parent != REPORTS else "legacy"
        device = payload.get("device") or payload.get("device_model") or "unknown"

        for r in payload.get("results", [payload]):
            model = r.get("model", "")
            if model not in ARCH:
                print(f"[skip] unknown model asset {model!r} in {path.name}")
                continue
            rows.append({
                "group": group,
                "device": device,
                "arch": ARCH[model],
                "config": _config(model),
                "requested": r.get("requested_delegate", "?"),
                "actual": r.get("actual_delegate"),
                "median_ms": _num(r.get("median_ms")),
                "p95_ms": _num(r.get("p95_ms")),
                "load_ms": _num(r.get("load_time_ms")),
                "mem_kb": _num(r.get("peak_memory_kb")),
                "thermal": r.get("thermal_status", "-"),
                "error": r.get("error"),
                "timed_out": bool(r.get("timed_out")),
            })

    for cond in sorted(REPORTS.rglob("run_conditions*.json")):
        try:
            payload = json.loads(cond.read_text(encoding="utf-8-sig"))
        except json.JSONDecodeError:
            payload = None
        # A failed sweep can leave a file holding `null`; it records nothing and
        # must not be presented as a set of conditions.
        if not isinstance(payload, dict):
            print(f"[skip] {cond} records no conditions")
            continue
        conditions[cond.parent.name] = payload
    return rows, conditions


def _fmt(v: float | None, places: int = 2) -> str:
    return "—" if v is None else f"{v:.{places}f}"


def main() -> None:
    rows, conditions = _collect()
    if not rows:
        print("no benchmark files found under", REPORTS)
        return

    # One column per sweep, so a pilot and a canonical run of the same handset
    # sit side by side instead of being averaged into each other.
    groups = sorted({r["group"] for r in rows})
    labels = {}
    for g in groups:
        dev = next(r["device"] for r in rows if r["group"] == g)
        labels[g] = dev if g == "legacy" else f"{dev} ({g.split('_', 1)[-1]})" \
            if "_" in g else dev

    L: list[str] = ["# On-device latency, every architecture and delegate\n"]
    L.append("Seed 42 throughout. Ten warm-up and fifty measured runs over a "
             "fixed image, with a 15 s cool-down between combinations and model "
             "load time recorded separately. Latency is the median over the "
             "fifty measured runs, in milliseconds; memory is peak PSS.\n")
    L.append("**The delegate named is the one that actually ran**, which is not "
             "always the one requested — see the fallback table below.\n")

    for arch in ARCH_ORDER:
        L.append(f"\n## {arch}\n")
        L.append("| Config | Delegate requested | Delegate that ran | Device | "
                 "Median ms | p95 ms | Load ms | Peak PSS MB | Thermal |")
        L.append("|---|---|---|---|---:|---:|---:|---:|---|")
        for config in CONFIG_ORDER:
            for delegate in DELEGATE_ORDER:
                for g in groups:
                    m = [r for r in rows if r["arch"] == arch
                         and r["config"] == config
                         and r["requested"] == delegate
                         and r["group"] == g]
                    if not m:
                        continue
                    r = m[0]
                    if r["error"]:
                        note = "timed out" if r["timed_out"] else "failed"
                        L.append(f"| {config} | {delegate} | — | {labels[g]} | "
                                 f"{note} | — | — | — | — |")
                        continue
                    mem = r["mem_kb"] / 1024 if r["mem_kb"] else None
                    L.append(
                        f"| {config} | {delegate} | {r['actual']} | {labels[g]} "
                        f"| {_fmt(r['median_ms'])} | {_fmt(r['p95_ms'])} "
                        f"| {_fmt(r['load_ms'], 1)} | {_fmt(mem, 1)} "
                        f"| {r['thermal']} |")

    # ---- delegate fallback ------------------------------------------------ #
    L.append("\n## Delegates that did not run as requested\n")
    fell_back = [r for r in rows
                 if r["actual"] and r["requested"].lower() not in
                 str(r["actual"]).lower()]
    if fell_back:
        L.append("| Device | Architecture | Config | Requested | Actually ran |")
        L.append("|---|---|---|---|---|")
        for r in fell_back:
            L.append(f"| {labels[r['group']]} | {r['arch']} | {r['config']} "
                     f"| {r['requested']} | {r['actual']} |")
        n_gpu = sum(1 for r in fell_back if r["requested"] == "GPU")
        L.append(f"\n{len(fell_back)} of {len(rows)} combinations did not run on "
                 f"the delegate requested, {n_gpu} of them GPU requests that "
                 f"resolved to the CPU path. Where a GPU row's latency matches "
                 f"its CPU row, that is why: it is the same code path, measured "
                 f"twice.\n")
    else:
        L.append("_Every delegate ran as requested._\n")

    # ---- thermal state ----------------------------------------------------- #
    severe = [r for r in rows if r["thermal"] in ("severe", "critical")]
    if severe:
        L.append("\n## Thermal throttling\n")
        by_group: dict[str, int] = {}
        for r in severe:
            by_group[r["group"]] = by_group.get(r["group"], 0) + 1
        for g, n in sorted(by_group.items()):
            total = sum(1 for r in rows if r["group"] == g)
            L.append(f"- **{labels[g]}**: {n} of {total} combinations were "
                     f"measured while the device reported severe thermal "
                     f"throttling.")
        L.append("\nA throttled measurement understates the hardware and is not "
                 "comparable with a cool one. Rows above carry their own "
                 "thermal state for this reason; do not quote a throttled "
                 "latency as the device's capability.\n")

    # ---- conditions -------------------------------------------------------- #
    if conditions:
        L.append("\n## Conditions each sweep ran under\n")
        L.append("| Sweep | Battery | Temp C | Power | Aeroplane | Protocol |")
        L.append("|---|---:|---:|---|---|---|")
        for g, c in sorted(conditions.items()):
            t = c.get("battery_temp_decidegC")
            t = f"{float(t) / 10:.1f}" if t else "—"
            power = c.get("power_state", "—")
            power = "charging" if "true" in str(power).lower() else "battery"
            air = {"1": "on", "0": "off"}.get(str(c.get("airplane_mode")), "—")
            prot = "canonical" if c.get("canonical") else "pilot, conditions as recorded"
            L.append(f"| {g} | {c.get('battery_level', '—')}% | {t} | {power} "
                     f"| {air} | {prot} |")

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text("\n".join(L) + "\n", encoding="utf-8")
    print(f"[report] {OUT}  ({len(rows)} measurements, {len(groups)} sweeps)")


if __name__ == "__main__":
    main()
