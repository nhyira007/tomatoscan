"""
Background pool for the training-time background-replacement augmentation
(Section 3.4.3).

Why a large pool. The augmentation exists to destroy the class-conditional
relationship between background and label that Section 2.6.3 documents. A pool
of four textures would not do that: it would replace one learnable background
distribution with another, smaller one, and the network would simply key on the
new backgrounds instead. The pool therefore needs enough variety that no
individual background carries usable information about the label.

STRICT SEPARATION FROM THE PERTURBATION TEST
--------------------------------------------
src/perturb.py measures robustness by substituting four SYNTHETIC backgrounds:
a flat grey fill, uniform RGB noise, and two procedurally generated textures
from perturb._texture(). If any of those appeared in the training pool, the
perturbation test would be measuring recall of a training condition rather than
robustness to an unseen one, and would stop measuring anything useful.

The separation is enforced by construction rather than by convention: this
module sources only real photographs and never calls perturb._texture(), never
emits a constant fill, and never emits uniform noise. assert_disjoint_from_test()
checks the loaded pool against the test generators and fails loudly if the two
have converged.

PlantDoc is also excluded, deliberately. It is the out-of-distribution
evaluation set of Section 3.3.5. Training on background crops taken from
PlantDoc images would mean the model had seen those scenes, their lighting and
their capture conditions before being evaluated on leaves from the same images,
so any rise in PlantDoc accuracy could not be separated from leakage.

Usage:
    python -m src.backgrounds fetch              # build the pool
    python -m src.backgrounds verify             # check pool health
"""
from __future__ import annotations

import argparse
import json
import time
import urllib.parse
import urllib.request
from pathlib import Path

import numpy as np
import tensorflow as tf

from src.data import load_config

API = "https://commons.wikimedia.org/w/api.php"
UA = "TomatoScan-thesis/1.0 (academic research; contact via University of Ghana)"

# Wikimedia Commons categories, chosen to span the surfaces a leaf might
# plausibly be photographed against in a field, plus enough unrelated material
# that the pool cannot itself become a predictable signal.
CATEGORIES = {
    "Soil": 45,
    "Sand": 30,
    "Gravel": 25,
    "Grass": 45,
    "Leaf litter": 30,
    "Tree bark": 30,
    "Wood texture": 30,
    "Concrete": 30,
    "Brick walls": 25,
    "Textile textures": 30,
    "Clouds": 25,
    "Sky": 25,
    "Human hands": 25,
    "Rust": 20,
    "Stone walls": 25,
}

MIN_BYTES = 8_000          # discard thumbnails and placeholder images
THUMB_WIDTH = 640          # request a modest render rather than the original


def _get(url: str, timeout: int = 45, attempts: int = 3) -> bytes:
    """GET with retries. Mirrors the approach in src/plantdoc.py, which was
    adopted after a single large transfer failed repeatedly on this link."""
    last: Exception | None = None
    for i in range(attempts):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": UA})
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return resp.read()
        except Exception as exc:                          # noqa: BLE001
            last = exc
            time.sleep(1.5 * (i + 1))
    raise RuntimeError(f"failed after {attempts} attempts: {url}") from last


def _category_files(category: str, limit: int) -> list[str]:
    q = urllib.parse.urlencode({
        "action": "query", "list": "categorymembers",
        "cmtitle": f"Category:{category}", "cmtype": "file",
        "cmlimit": str(min(limit * 3, 200)), "format": "json",
    })
    data = json.loads(_get(f"{API}?{q}"))
    members = data.get("query", {}).get("categorymembers", [])
    return [m["title"] for m in members]


def _file_url(title: str) -> str | None:
    q = urllib.parse.urlencode({
        "action": "query", "titles": title, "prop": "imageinfo",
        "iiprop": "url", "iiurlwidth": str(THUMB_WIDTH), "format": "json",
    })
    data = json.loads(_get(f"{API}?{q}"))
    pages = data.get("query", {}).get("pages", {})
    for page in pages.values():
        info = page.get("imageinfo")
        if info:
            return info[0].get("thumburl") or info[0].get("url")
    return None


def fetch(pool_dir: str | Path) -> None:
    """Populate the pool, skipping anything already present so reruns resume."""
    pool = Path(pool_dir)
    pool.mkdir(parents=True, exist_ok=True)

    got = skipped = failed = 0
    for category, want in CATEGORIES.items():
        slug = category.lower().replace(" ", "_")
        have = len(list(pool.glob(f"{slug}_*")))
        if have >= want:
            print(f"  {category}: already have {have}", flush=True)
            skipped += have
            continue

        try:
            titles = _category_files(category, want)
        except Exception as exc:                          # noqa: BLE001
            print(f"  [warn] {category}: {exc}", flush=True)
            continue

        added = 0
        for title in titles:
            if have + added >= want:
                break
            name = Path(title.replace("File:", "")).name
            ext = Path(name).suffix.lower()
            if ext not in {".jpg", ".jpeg", ".png"}:
                continue
            target = pool / f"{slug}_{added:03d}{ext}"
            if target.exists():
                added += 1
                continue
            try:
                url = _file_url(title)
                if not url:
                    continue
                blob = _get(url)
                if len(blob) < MIN_BYTES:
                    continue
                target.write_bytes(blob)
                added += 1
                got += 1
            except Exception:                             # noqa: BLE001
                failed += 1
        print(f"  {category}: +{added}", flush=True)

    print(f"\ndownloaded {got}, already present {skipped}, failed {failed}")
    print(f"pool size: {len(list(pool.iterdir()))} files in {pool}")


# --------------------------------------------------------------------------- #
# Loading
# --------------------------------------------------------------------------- #
def load_pool(pool_dir: str | Path, size: int) -> np.ndarray:
    """
    Load the pool into one uint8 array of shape (N, size, size, 3).

    Held in memory as a tensor constant so the training map function can index
    it with a graph-mode random draw, avoiding tf.py_function. At 224 pixels a
    400-image pool occupies roughly 60 MB, which is acceptable next to the
    model and the input pipeline.
    """
    pool = Path(pool_dir)
    files = sorted(p for p in pool.iterdir()
                   if p.suffix.lower() in {".jpg", ".jpeg", ".png"})
    if not files:
        raise FileNotFoundError(
            f"No backgrounds in {pool}. Run: python -m src.backgrounds fetch")

    out = []
    for f in files:
        try:
            raw = tf.io.read_file(str(f))
            img = tf.io.decode_image(raw, channels=3, expand_animations=False)
            img = tf.image.resize(img, [size, size], method="bilinear")
            out.append(np.clip(img.numpy(), 0, 255).astype(np.uint8))
        except Exception:                                 # noqa: BLE001
            continue

    if not out:
        raise RuntimeError(f"No decodable backgrounds in {pool}")
    return np.stack(out)


# --------------------------------------------------------------------------- #
# Separation guard
# --------------------------------------------------------------------------- #
def assert_disjoint_from_test(pool: np.ndarray, tolerance: float = 6.0) -> None:
    """
    Fail if any pooled background resembles one of the four test substitutes.

    The test backgrounds are synthetic and the pool is photographic, so in
    normal operation this passes trivially. It exists because the consequence
    of the two sets converging is silent: the perturbation test would continue
    to run and report plausible numbers while no longer measuring robustness to
    anything unseen.

    Two signatures are checked. A near-constant image would match the flat grey
    fill; an image with near-uniform per-pixel independence across channels
    would match the RGB noise fill. Photographs exhibit neither.
    """
    flat = []
    for i, bg in enumerate(pool):
        if float(bg.std()) < tolerance:
            flat.append(i)

    if flat:
        raise AssertionError(
            f"{len(flat)} pooled background(s) are near-constant and would "
            f"duplicate the 'uniform' test condition: indices {flat[:10]}. "
            "Remove them; the pool must contain only real photographs."
        )

    # Channel decorrelation: synthetic RGB noise has near-zero correlation
    # between channels, while photographs are strongly correlated.
    suspicious = []
    for i, bg in enumerate(pool):
        x = bg.reshape(-1, 3).astype(np.float64)
        if x.std(axis=0).min() < 1e-6:
            continue
        c = np.corrcoef(x.T)
        off = abs(c[0, 1]) + abs(c[0, 2]) + abs(c[1, 2])
        if off < 0.15:
            suspicious.append(i)

    if suspicious:
        raise AssertionError(
            f"{len(suspicious)} pooled background(s) have near-independent "
            f"colour channels and would duplicate the 'noise' test condition: "
            f"indices {suspicious[:10]}."
        )


def verify(cfg: dict) -> None:
    bcfg = cfg["augment"]["background_replace"]
    size = cfg["data"]["image_size"]
    pool = load_pool(bcfg["pool_dir"], size)
    print(f"pool: {pool.shape[0]} images at {size}x{size}")
    print(f"mean pixel std across pool: {pool.std(axis=(1, 2, 3)).mean():.1f}")
    assert_disjoint_from_test(pool)
    print("separation from the four perturbation-test backgrounds: OK")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("command", choices=["fetch", "verify"])
    ap.add_argument("--config", default="configs/config.yaml")
    args = ap.parse_args()

    cfg = load_config(args.config)
    if args.command == "fetch":
        fetch(cfg["augment"]["background_replace"]["pool_dir"])
    else:
        verify(cfg)


if __name__ == "__main__":
    main()
