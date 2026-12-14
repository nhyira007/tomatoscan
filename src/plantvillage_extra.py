"""
PlantVillage pepper and potato classes, for the Not_tomato_leaf class (class 11).

WHY THIS MODULE EXISTS
----------------------
The improvement brief specifies "the PlantVillage pepper and potato classes from
the same Kaggle download (data/raw)". Those classes are not there: the original
download for this project was the tomato subset only, so data/raw contains
PlantVillage-Tomato and nothing else.

Rather than substitute something different, this fetches the same five classes
from the canonical public PlantVillage repository, which is the upstream source
the Kaggle mirrors are themselves derived from. Same dataset, same images,
different distribution channel - and no Kaggle credentials needed.

WHY PEPPER AND POTATO SPECIFICALLY
----------------------------------
They are the hardest possible negatives from the same capture process. Pepper
and potato are solanaceous crops photographed in the same PlantVillage sessions,
against the same uniform backgrounds, under the same lighting, often with
visually similar lesions. A Not_tomato_leaf class trained only on textures and
indoor scenes would learn "leaf vs not-leaf"; trained on these as well it has to
learn something closer to "tomato leaf vs other leaf", which is the distinction
that actually fails in the field (leafgate_eval.md, set c).

Usage:
    python -m src.plantvillage_extra fetch
"""
from __future__ import annotations

import argparse
import json
import time
import urllib.parse
import urllib.request
from pathlib import Path

DEST = Path("data/raw/PlantVillage-Extra")

REPO = "spMohanty/PlantVillage-Dataset"
API = f"https://api.github.com/repos/{REPO}/contents/raw/color"
RAW = f"https://raw.githubusercontent.com/{REPO}/master/raw/color"

CLASSES = [
    "Pepper,_bell___Bacterial_spot",
    "Pepper,_bell___healthy",
    "Potato___Early_blight",
    "Potato___Late_blight",
    "Potato___healthy",
]


def _get(url: str, timeout: int = 60, attempts: int = 4) -> bytes:
    last: Exception | None = None
    for i in range(attempts):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "python"})
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return resp.read()
        except Exception as exc:                          # noqa: BLE001
            last = exc
            time.sleep(2 * (i + 1))
    raise RuntimeError(f"failed after {attempts} attempts: {url}") from last


TREE = f"https://api.github.com/repos/{REPO}/git/trees/master?recursive=1"
_TREE_CACHE: dict[str, list[str]] | None = None


def _all_listings() -> dict[str, list[str]]:
    """
    Filenames per class, from ONE API request.

    The Contents API needs a request per 100 entries - roughly 47 requests for
    these five classes - against an unauthenticated limit of 60 per hour. That
    limit was reached in practice and the fetch stalled in retry loops with no
    files written. The Git Trees API returns every path in the repository in a
    single response, so the whole listing costs one request instead of 47.
    """
    global _TREE_CACHE
    if _TREE_CACHE is not None:
        return _TREE_CACHE

    print("fetching repository tree (1 API request) ...", flush=True)
    data = json.loads(_get(TREE, timeout=180))
    if data.get("truncated"):
        raise RuntimeError("repository tree was truncated; cannot list reliably")

    wanted = set(CLASSES)
    out: dict[str, list[str]] = {c: [] for c in CLASSES}
    for node in data.get("tree", []):
        if node.get("type") != "blob":
            continue
        p = node["path"]                       # raw/color/<class>/<file>
        parts = p.split("/")
        if len(parts) != 4 or parts[0] != "raw" or parts[1] != "color":
            continue
        if parts[2] in wanted:
            out[parts[2]].append(parts[3])

    _TREE_CACHE = out
    for c in CLASSES:
        print(f"  {c}: {len(out[c])} files listed", flush=True)
    return out


def _listing(cls: str) -> list[str]:
    return _all_listings()[cls]


def fetch() -> None:
    DEST.mkdir(parents=True, exist_ok=True)
    total = skipped = failed = 0

    for cls in CLASSES:
        try:
            names = _listing(cls)
        except Exception as exc:                          # noqa: BLE001
            print(f"  [warn] {cls}: {exc}", flush=True)
            continue

        out_dir = DEST / cls.replace(",", "").replace(" ", "_")
        out_dir.mkdir(parents=True, exist_ok=True)
        got = 0
        quoted = urllib.parse.quote(cls)

        for name in names:
            target = out_dir / name
            if target.exists() and target.stat().st_size > 0:
                skipped += 1
                continue
            try:
                target.write_bytes(
                    _get(f"{RAW}/{quoted}/{urllib.parse.quote(name)}"))
                got += 1
                total += 1
            except Exception:                             # noqa: BLE001
                failed += 1
        print(f"  {cls}: +{got} (listing had {len(names)})", flush=True)

    print(f"\ndownloaded {total}, already present {skipped}, failed {failed}")
    for d in sorted(DEST.iterdir()):
        if d.is_dir():
            print(f"  {d.name}: {len(list(d.iterdir()))}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("command", choices=["fetch"])
    ap.parse_args()
    fetch()


if __name__ == "__main__":
    main()
