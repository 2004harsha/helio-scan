"""Dataset audit and leakage-free splitting.

The public panel dataset was scraped from the web, so the same photo often appears
twice (resized, re-encoded, or as a neighbouring shot). Splitting it at random puts
copies in both train and test and inflates accuracy. Here every group of
near-identical photos is kept on one side of the split.
"""

from __future__ import annotations

import hashlib
import random
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

CLASSES = ["Bird-drop", "Clean", "Dusty", "Electrical-damage", "Physical-Damage", "Snow-Covered"]
EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
SPLITS = {"train": 0.70, "val": 0.15, "test": 0.15}


@dataclass
class Sample:
    path: Path
    label: int
    digest: str
    signature: np.ndarray
    group: int = -1


def load_rgb(path: Path) -> Image.Image:
    with Image.open(path) as im:
        return ImageOps.exif_transpose(im).convert("RGB")


def signature(im: Image.Image) -> np.ndarray:
    """256-bit difference hash: robust to resizing and re-encoding."""
    a = np.asarray(im.convert("L").resize((17, 16), Image.Resampling.BICUBIC), dtype=np.int16)
    return (a[:, 1:] > a[:, :-1]).ravel()


def scan(root: Path) -> tuple[list[Sample], int]:
    """Find images under any folder named after a class. Returns samples and unreadable count."""
    lookup = {c.lower(): i for i, c in enumerate(CLASSES)}
    samples, unreadable = [], 0
    for path in sorted(root.rglob("*")):
        if path.suffix.lower() not in EXTENSIONS or path.name.startswith("."):
            continue
        folders = [p.lower() for p in path.relative_to(root).parts[:-1]]
        label = next((lookup[f] for f in reversed(folders) if f in lookup), None)
        if label is None:
            continue
        try:
            im = load_rgb(path)
        except (OSError, ValueError):
            unreadable += 1
            continue
        digest = hashlib.sha256(f"{im.size}".encode() + im.tobytes()).hexdigest()
        samples.append(Sample(path, label, digest, signature(im)))
    return samples, unreadable


def audit(samples: list[Sample], max_distance: int = 20) -> tuple[list[Sample], dict]:
    """Drop exact copies and contradictory labels, then group near-duplicates."""
    by_digest: dict[str, list[Sample]] = defaultdict(list)
    for s in samples:
        by_digest[s.digest].append(s)

    kept, exact, conflicting = [], 0, 0
    for copies in by_digest.values():
        if len({s.label for s in copies}) > 1:
            conflicting += len(copies)  # same pixels, different labels: truth unknown
            continue
        kept.append(copies[0])
        exact += len(copies) - 1
    if not kept:
        raise SystemExit("No usable images found.")

    parent = list(range(len(kept)))

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    bits = np.stack([s.signature for s in kept])
    for i in range(len(kept) - 1):
        for j in np.flatnonzero((bits[i + 1 :] != bits[i]).sum(1) <= max_distance) + i + 1:
            parent[find(int(j))] = find(i)
    for i, s in enumerate(kept):
        s.group = find(i)

    groups = Counter(s.group for s in kept)
    return kept, {
        "raw_images": len(samples),
        "exact_duplicates": exact,
        "near_duplicates": sum(n - 1 for n in groups.values()),
        "conflicting_labels": conflicting,
        "clean_images": len(kept),
        "per_class": {c: sum(s.label == i for s in kept) for i, c in enumerate(CLASSES)},
    }


def split(samples: list[Sample], seed: int = 42) -> dict[str, list[Sample]]:
    """Stratified split that never separates a near-duplicate group."""
    groups: dict[int, list[Sample]] = defaultdict(list)
    for s in samples:
        groups[s.group].append(s)
    ordered = list(groups.values())
    random.Random(seed).shuffle(ordered)
    ordered.sort(key=len, reverse=True)  # place big groups first; stable sort keeps the shuffle

    totals = Counter(s.label for s in samples)
    have = {name: Counter() for name in SPLITS}
    out: dict[str, list[Sample]] = {name: [] for name in SPLITS}
    for group in ordered:
        label = Counter(s.label for s in group).most_common(1)[0][0]
        # Send the group to the split furthest below its target for this class.
        name = max(SPLITS, key=lambda n: SPLITS[n] - have[n][label] / totals[label])
        out[name] += group
        have[name].update(s.label for s in group)
    return out
