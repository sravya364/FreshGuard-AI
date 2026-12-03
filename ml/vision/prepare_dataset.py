"""Dataset verification, deduplication, curation, and leak-free splitting for Phase 2.

Inspects the Mendeley 'Spoiled and fresh fruit inspection dataset' (FRUIT-16K,
DOI: 10.17632/6ps7gtp2wg.1, CC BY 4.0) across all 8 fruit types
(Banana, Lemon, Lulo, Mango, Orange, Strawberry, Tamarillo, and Tomato),
checks image integrity and class balance, flags/excludes mislabeled or ambiguous
cross-class duplicates, optionally deduplicates exact within-class SHA-256 copies,
clusters near-duplicate images, and builds stratified group-aware
train/validation/test splits with an auditable manifest.csv.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
import re
import shutil
import sys
import urllib.request
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from PIL import Image, UnidentifiedImageError

SUPPORTED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
ALL_FRUIT16K_FRUITS = (
    "banana",
    "lemon",
    "lulo",
    "mango",
    "orange",
    "strawberry",
    "tamarillo",
    "tomato",
)
TARGET_FRUITS = ALL_FRUIT16K_FRUITS
KNOWN_NON_TARGET_FRUITS: tuple[str, ...] = ()

FRESH_WORDS = {"fresh", "good", "healthy", "fresco", "bueno"}
SPOILED_WORDS = {
    "non-fresh",
    "non_fresh",
    "nonfresh",
    "spoiled",
    "rotten",
    "bad",
    "stale",
    "podrido",
    "malo",
}

# Verified FRUIT-16K prefixes: F_<Fruit> = Fresh, S_<Fruit> = Spoiled
FRUIT16K_PREFIX_PATTERN = re.compile(r"^(?P<prefix>[fs])_(?P<fruit>[a-z]+)$")

# Protected legacy processed output directory (must never be overwritten by v2 prep)
PROTECTED_V1_RELATIVE = Path("data/processed/freshguard_v1")

# Visually verified label-curation decisions for FRUIT-16K (raw files remain untouched)
VERIFIED_CURATED_EXCLUSIONS: dict[str, str] = {
    "FRUIT-16K/F_Banana/1.jpg": (
        "Visually verified: Mislabeled in upstream dataset as F_Banana (Fresh); visual inspection "
        "confirmed heavily browned/spoiled banana matching FRUIT-16K/S_Banana/6.jpg (dHash distance 0)."
    ),
}

_LEMON_TRAY_FINDING = (
    "Visually verified via side-by-side contact sheet audit: intact green fresh lemon vs. "
    "spoiled lemon with visible dark/tan rot lesion on identical ribbed metal tray background."
)
_STRAWBERRY_TRAY_FINDING = (
    "Visually verified via side-by-side contact sheet audit: bright red firm fresh strawberry vs. "
    "moldy/desiccated spoiled strawberry on identical ribbed metal tray background."
)

# 33 visually verified Lemon (7) and Strawberry (26) pairs from reports/fruit_duplicate_audit/
_AUDITED_LEMON_AND_STRAWBERRY_PAIRS: tuple[tuple[str, str, int, str], ...] = (
    ("FRUIT-16K/F_Lemon/702.jpg", "FRUIT-16K/S_Lemon/932.jpg", 2, _LEMON_TRAY_FINDING),
    ("FRUIT-16K/F_Lemon/771.jpg", "FRUIT-16K/S_Lemon/757.jpg", 2, _LEMON_TRAY_FINDING),
    ("FRUIT-16K/F_Lemon/772.jpg", "FRUIT-16K/S_Lemon/757.jpg", 2, _LEMON_TRAY_FINDING),
    ("FRUIT-16K/F_Lemon/853.jpg", "FRUIT-16K/S_Lemon/937.jpg", 2, _LEMON_TRAY_FINDING),
    ("FRUIT-16K/F_Lemon/853.jpg", "FRUIT-16K/S_Lemon/938.jpg", 2, _LEMON_TRAY_FINDING),
    ("FRUIT-16K/F_Lemon/854.jpg", "FRUIT-16K/S_Lemon/937.jpg", 2, _LEMON_TRAY_FINDING),
    ("FRUIT-16K/F_Lemon/854.jpg", "FRUIT-16K/S_Lemon/938.jpg", 2, _LEMON_TRAY_FINDING),
    ("FRUIT-16K/F_Strawberry/820.jpg", "FRUIT-16K/S_Strawberry/904.jpg", 2, _STRAWBERRY_TRAY_FINDING),
    ("FRUIT-16K/F_Strawberry/824.jpg", "FRUIT-16K/S_Strawberry/948.jpg", 2, _STRAWBERRY_TRAY_FINDING),
    ("FRUIT-16K/F_Strawberry/824.jpg", "FRUIT-16K/S_Strawberry/992.jpg", 2, _STRAWBERRY_TRAY_FINDING),
    ("FRUIT-16K/F_Strawberry/825.jpg", "FRUIT-16K/S_Strawberry/974.jpg", 1, _STRAWBERRY_TRAY_FINDING),
    ("FRUIT-16K/F_Strawberry/829.jpg", "FRUIT-16K/S_Strawberry/934.jpg", 2, _STRAWBERRY_TRAY_FINDING),
    ("FRUIT-16K/F_Strawberry/829.jpg", "FRUIT-16K/S_Strawberry/943.jpg", 2, _STRAWBERRY_TRAY_FINDING),
    ("FRUIT-16K/F_Strawberry/829.jpg", "FRUIT-16K/S_Strawberry/945.jpg", 2, _STRAWBERRY_TRAY_FINDING),
    ("FRUIT-16K/F_Strawberry/833.jpg", "FRUIT-16K/S_Strawberry/936.jpg", 2, _STRAWBERRY_TRAY_FINDING),
    ("FRUIT-16K/F_Strawberry/834.jpg", "FRUIT-16K/S_Strawberry/826.jpg", 2, _STRAWBERRY_TRAY_FINDING),
    ("FRUIT-16K/F_Strawberry/836.jpg", "FRUIT-16K/S_Strawberry/945.jpg", 2, _STRAWBERRY_TRAY_FINDING),
    ("FRUIT-16K/F_Strawberry/836.jpg", "FRUIT-16K/S_Strawberry/953.jpg", 2, _STRAWBERRY_TRAY_FINDING),
    ("FRUIT-16K/F_Strawberry/836.jpg", "FRUIT-16K/S_Strawberry/954.jpg", 2, _STRAWBERRY_TRAY_FINDING),
    ("FRUIT-16K/F_Strawberry/841.jpg", "FRUIT-16K/S_Strawberry/954.jpg", 2, _STRAWBERRY_TRAY_FINDING),
    ("FRUIT-16K/F_Strawberry/903.jpg", "FRUIT-16K/S_Strawberry/897.jpg", 2, _STRAWBERRY_TRAY_FINDING),
    ("FRUIT-16K/F_Strawberry/906.jpg", "FRUIT-16K/S_Strawberry/838.jpg", 2, _STRAWBERRY_TRAY_FINDING),
    ("FRUIT-16K/F_Strawberry/920.jpg", "FRUIT-16K/S_Strawberry/948.jpg", 2, _STRAWBERRY_TRAY_FINDING),
    ("FRUIT-16K/F_Strawberry/969.jpg", "FRUIT-16K/S_Strawberry/967.jpg", 2, _STRAWBERRY_TRAY_FINDING),
    ("FRUIT-16K/F_Strawberry/975.jpg", "FRUIT-16K/S_Strawberry/880.jpg", 2, _STRAWBERRY_TRAY_FINDING),
    ("FRUIT-16K/F_Strawberry/976.jpg", "FRUIT-16K/S_Strawberry/952.jpg", 2, _STRAWBERRY_TRAY_FINDING),
    ("FRUIT-16K/F_Strawberry/977.jpg", "FRUIT-16K/S_Strawberry/923.jpg", 1, _STRAWBERRY_TRAY_FINDING),
    ("FRUIT-16K/F_Strawberry/977.jpg", "FRUIT-16K/S_Strawberry/994.jpg", 2, _STRAWBERRY_TRAY_FINDING),
    ("FRUIT-16K/F_Strawberry/980.jpg", "FRUIT-16K/S_Strawberry/948.jpg", 1, _STRAWBERRY_TRAY_FINDING),
    ("FRUIT-16K/F_Strawberry/980.jpg", "FRUIT-16K/S_Strawberry/953.jpg", 2, _STRAWBERRY_TRAY_FINDING),
    ("FRUIT-16K/F_Strawberry/980.jpg", "FRUIT-16K/S_Strawberry/954.jpg", 2, _STRAWBERRY_TRAY_FINDING),
    ("FRUIT-16K/F_Strawberry/981.jpg", "FRUIT-16K/S_Strawberry/948.jpg", 2, _STRAWBERRY_TRAY_FINDING),
    ("FRUIT-16K/F_Strawberry/998.jpg", "FRUIT-16K/S_Strawberry/905.jpg", 2, _STRAWBERRY_TRAY_FINDING),
)

VERIFIED_CROSS_CLASS_AUDIT: list[dict[str, Any]] = [
    {
        "pair": ["FRUIT-16K/F_Banana/1.jpg", "FRUIT-16K/S_Banana/6.jpg"],
        "dhash_distance": 0,
        "verification_status": "visually_verified",
        "resolution": "excluded_f_banana_1_kept_s_banana_6",
        "finding": (
            "Both images show the same spoiled banana. FRUIT-16K/F_Banana/1.jpg was mislabeled "
            "as Fresh and excluded; FRUIT-16K/S_Banana/6.jpg is verified Spoiled and retained."
        ),
    },
    {
        "pair": ["FRUIT-16K/F_Mango/319.jpg", "FRUIT-16K/S_Mango/219.jpg"],
        "dhash_distance": 2,
        "verification_status": "visually_verified",
        "resolution": "both_verified_and_grouped",
        "finding": (
            "Visually distinct mangoes on similar light-gray background: F_Mango/319.jpg is intact "
            "Fresh mango; S_Mango/219.jpg shows dark necrotic spoilage spots. Both retained and "
            "linked in the same group_id to prevent cross-split background similarity."
        ),
    },
    {
        "pair": ["FRUIT-16K/F_Tomato/266.jpg", "FRUIT-16K/S_Tomato/310.jpg"],
        "dhash_distance": 2,
        "verification_status": "visually_verified",
        "resolution": "both_verified_and_grouped",
        "finding": (
            "Visually distinct conditions on similar surface: F_Tomato/266.jpg is intact Fresh "
            "tomato; S_Tomato/310.jpg shows a deep vertical skin split/rot. Both retained and "
            "linked in the same group_id to prevent cross-split background similarity."
        ),
    },
    *[
        {
            "pair": [fresh_p, spoiled_p],
            "dhash_distance": dist,
            "verification_status": "visually_verified",
            "resolution": "both_verified_and_grouped",
            "finding": finding,
        }
        for fresh_p, spoiled_p, dist, finding in _AUDITED_LEMON_AND_STRAWBERRY_PAIRS
    ],
]

VERIFIED_CROSS_CLASS_PAIRS_SET: set[tuple[str, str]] = {
    tuple(sorted(entry["pair"]))  # type: ignore[arg-type]
    for entry in VERIFIED_CROSS_CLASS_AUDIT
}

MENDELEY_API_URL = "https://data.mendeley.com/public-api/datasets/6ps7gtp2wg"
MENDELEY_WEB_URL = "https://data.mendeley.com/datasets/6ps7gtp2wg/1"


@dataclass(frozen=True)
class ImageRecord:
    """Metadata, hashes, split assignment, and exclusion/deduplication tracking for an image."""

    relative_path: str
    processed_path: str
    absolute_path: str
    raw_folder_label: str
    fruit: str
    condition: str
    canonical_class: str
    width: int
    height: int
    image_mode: str
    file_size_bytes: int
    sha256: str
    dhash: str
    group_id: str = ""
    split: str = ""
    excluded_reason: str = ""
    retained_representative: str = ""


def compute_sha256(file_path: Path) -> str:
    """Compute hex SHA-256 digest of a file."""
    digest = hashlib.sha256()
    with file_path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def compute_dhash(image: Image.Image, hash_size: int = 8) -> str:
    """Compute a 64-bit difference hash (dHash) on grayscale resized image."""
    resized = image.convert("L").resize((hash_size + 1, hash_size), Image.Resampling.LANCZOS)
    pixels = list(resized.getdata())
    bits: list[str] = []
    stride = hash_size + 1
    for row in range(hash_size):
        row_start = row * stride
        for col in range(hash_size):
            bits.append("1" if pixels[row_start + col] > pixels[row_start + col + 1] else "0")
    return f"{int(''.join(bits), 2):016x}"


def hamming_distance_hex(hex_a: str, hex_b: str) -> int:
    """Return Hamming distance between two equal-length hex dHash strings."""
    return (int(hex_a, 16) ^ int(hex_b, 16)).bit_count()


def infer_fruit_and_condition(
    rel_parts: tuple[str, ...],
    *,
    target_fruits: tuple[str, ...] = TARGET_FRUITS,
) -> tuple[str, str] | None:
    """Infer target fruit (from the 8 FRUIT-16K types) and condition ('fresh'|'spoiled').

    Supports:
    1. Mendeley FRUIT-16K folder naming: F_<Fruit> -> fresh, S_<Fruit> -> spoiled.
    2. Explicit hierarchical folder names using exact tokens (e.g. Banana/Fresh/1.jpg).

    Does not guess unknown prefixes or ambiguous labels; returns None when unmapped
    or when the folder belongs to a non-target fruit.
    """
    folder_parts = [part.strip().lower() for part in rel_parts[:-1] if part.strip()]
    if not folder_parts:
        return None

    leaf_folder = folder_parts[-1]
    prefix_match = FRUIT16K_PREFIX_PATTERN.match(leaf_folder)
    if prefix_match:
        prefix = prefix_match.group("prefix")
        fruit_name = prefix_match.group("fruit")
        if fruit_name not in target_fruits:
            return None
        condition = "fresh" if prefix == "f" else "spoiled"
        return fruit_name, condition

    tokens: list[str] = []
    for part in folder_parts:
        if "non-fresh" in part or "non_fresh" in part or "nonfresh" in part:
            tokens.append("non-fresh")
        tokens.extend(tok for tok in re.split(r"[\s_/-]+", part) if tok)

    token_set = set(tokens)
    matched_fruit: str | None = None
    for fruit in target_fruits:
        if fruit in token_set:
            matched_fruit = fruit
            break

    if matched_fruit is None:
        return None

    if token_set & SPOILED_WORDS:
        return matched_fruit, "spoiled"
    if token_set & FRESH_WORDS:
        return matched_fruit, "fresh"

    return None


def classify_unmapped_folder(
    rel_parts: tuple[str, ...],
    *,
    target_fruits: tuple[str, ...] = TARGET_FRUITS,
    known_non_target_fruits: tuple[str, ...] | None = None,
) -> str:
    """Distinguish known non-target fruits from genuinely uncertain folder names."""
    if known_non_target_fruits is None:
        non_target = tuple(f for f in ALL_FRUIT16K_FRUITS if f not in target_fruits)
    else:
        non_target = known_non_target_fruits

    folder_text = " ".join(part.lower() for part in rel_parts[:-1])
    if any(fruit in folder_text for fruit in target_fruits):
        return "uncertain_target_folder"
    if any(other in folder_text for other in non_target):
        return "non_target_fruit"
    return "uncertain_other_folder"


def inspect_image_file(
    file_path: Path,
    raw_dir: Path,
    *,
    target_fruits: tuple[str, ...] = TARGET_FRUITS,
) -> tuple[ImageRecord | None, str | None, str | None]:
    """Validate image readability and extract hashes and dimensions."""
    rel_path = file_path.relative_to(raw_dir)
    parsed = infer_fruit_and_condition(rel_path.parts, target_fruits=target_fruits)
    raw_label = "/".join(rel_path.parts[:-1])

    if parsed is None:
        category = classify_unmapped_folder(rel_path.parts, target_fruits=target_fruits)
        if category == "non_target_fruit":
            return None, raw_label, None
        return None, None, f"Uncertain/unmapped folder '{raw_label}' for file '{rel_path.as_posix()}'"

    fruit, condition = parsed
    canonical_class = f"{fruit}_{condition}"

    try:
        with Image.open(file_path) as img:
            img.verify()
        with Image.open(file_path) as img:
            rgb_img = img.convert("RGB")
            width, height = rgb_img.size
            mode = img.mode
            dhash = compute_dhash(rgb_img)
    except (UnidentifiedImageError, OSError, SyntaxError, ValueError) as exc:
        return None, None, f"Corrupted image '{rel_path.as_posix()}': {exc}"

    if width <= 0 or height <= 0:
        return None, None, f"Invalid dimensions ({width}x{height}) for '{rel_path.as_posix()}'"

    return (
        ImageRecord(
            relative_path=rel_path.as_posix(),
            processed_path="",
            absolute_path=str(file_path.resolve()),
            raw_folder_label=raw_label,
            fruit=fruit,
            condition=condition,
            canonical_class=canonical_class,
            width=width,
            height=height,
            image_mode=mode,
            file_size_bytes=file_path.stat().st_size,
            sha256=compute_sha256(file_path),
            dhash=dhash,
        ),
        None,
        None,
    )


def apply_exclusions_and_cluster(
    records: list[ImageRecord],
    *,
    target_fruits: tuple[str, ...] = TARGET_FRUITS,
    curated_exclusions: dict[str, str] | None = None,
    deduplicate_sha256: bool = False,
    max_dhash_distance: int = 4,
    cross_class_dhash_distance: int = 2,
) -> tuple[list[ImageRecord], list[ImageRecord], list[ImageRecord], dict[str, Any]]:
    """Exclude curated/contradictory images, optionally deduplicate SHA-256 within class, and cluster.

    1. Applies `curated_exclusions` (e.g. visually verified mislabeled FRUIT-16K/F_Banana/1.jpg).
    2. Automatically flags and excludes any remaining cross-class exact SHA-256 collisions
       or same-fruit zero-distance dHash (dHash == 0) collisions as ambiguous/unverified.
    3. If `deduplicate_sha256=True`, retains exactly one deterministic representative
       (lowest lexicographical relative_path) per (canonical_class, sha256) and marks excess
       copies as `split='duplicate_removed'` with `retained_representative`. Never deduplicates
       across different classes.
    4. Clusters retained active records by SHA-256, within-class dHash <= max_dhash_distance,
       and cross-class dHash <= cross_class_dhash_distance so near-duplicates share a group_id.
    """
    exclusion_map = curated_exclusions if curated_exclusions is not None else VERIFIED_CURATED_EXCLUSIONS
    excluded_reasons: dict[int, str] = {}
    exclusion_sources: dict[int, str] = {}

    for idx, rec in enumerate(records):
        if rec.relative_path in exclusion_map:
            excluded_reasons[idx] = exclusion_map[rec.relative_path]
            exclusion_sources[idx] = "visually_verified_curated"

    # Check remaining active records for unverified exact SHA-256 or dHash == 0 cross-class collisions
    active_by_sha: dict[str, list[int]] = defaultdict(list)
    active_by_fruit_cond: dict[tuple[str, str], list[int]] = defaultdict(list)
    for idx, rec in enumerate(records):
        if idx in excluded_reasons:
            continue
        active_by_sha[rec.sha256].append(idx)
        active_by_fruit_cond[(rec.fruit, rec.condition)].append(idx)

    cross_class_sha_collisions: list[dict[str, Any]] = []
    for sha, indices in active_by_sha.items():
        classes = sorted({records[i].canonical_class for i in indices})
        if len(classes) > 1:
            paths = [records[i].relative_path for i in indices]
            cross_class_sha_collisions.append(
                {
                    "sha256": sha,
                    "classes": classes,
                    "paths": paths,
                    "verification_status": "auto_detected_unverified",
                }
            )
            for idx in indices:
                excluded_reasons[idx] = (
                    "Auto-detected (unverified): Ambiguous cross-class exact SHA-256 duplicate "
                    f"across conflicting labels ({', '.join(classes)})."
                )
                exclusion_sources[idx] = "auto_detected_unverified"

    cross_class_dhash0_collisions: list[dict[str, Any]] = []
    for fruit in target_fruits:
        fresh_indices = [
            i for i in active_by_fruit_cond.get((fruit, "fresh"), []) if i not in excluded_reasons
        ]
        spoiled_indices = [
            i for i in active_by_fruit_cond.get((fruit, "spoiled"), []) if i not in excluded_reasons
        ]
        spoiled_by_dhash: dict[str, list[int]] = defaultdict(list)
        for j in spoiled_indices:
            spoiled_by_dhash[records[j].dhash].append(j)
        for i in fresh_indices:
            matching_spoiled = spoiled_by_dhash.get(records[i].dhash, [])
            if matching_spoiled:
                cross_class_dhash0_collisions.append(
                    {
                        "fruit": fruit,
                        "fresh_path": records[i].relative_path,
                        "spoiled_paths": [records[j].relative_path for j in matching_spoiled],
                        "dhash": records[i].dhash,
                        "verification_status": "auto_detected_unverified",
                    }
                )
                excluded_reasons[i] = (
                    "Auto-detected (unverified): Ambiguous cross-class exact dHash=0 match with "
                    f"{records[matching_spoiled[0]].relative_path}."
                )
                exclusion_sources[i] = "auto_detected_unverified"
                for j in matching_spoiled:
                    excluded_reasons[j] = (
                        "Auto-detected (unverified): Ambiguous cross-class exact dHash=0 match with "
                        f"{records[i].relative_path}."
                    )
                    exclusion_sources[j] = "auto_detected_unverified"

    non_excluded_records = [rec for idx, rec in enumerate(records) if idx not in excluded_reasons]
    excluded_records = [
        ImageRecord(
            **{
                **asdict(rec),
                "group_id": f"excluded_{rec.sha256[:10]}",
                "split": "excluded",
                "excluded_reason": excluded_reasons[idx],
            }
        )
        for idx, rec in enumerate(records)
        if idx in excluded_reasons
    ]
    excluded_metadata = [
        {
            "relative_path": rec.relative_path,
            "raw_canonical_class": rec.canonical_class,
            "verification_status": exclusion_sources[idx],
            "reason": excluded_reasons[idx],
        }
        for idx, rec in enumerate(records)
        if idx in excluded_reasons
    ]

    # Optional within-class exact SHA-256 deduplication (never deduplicates across classes)
    duplicate_removed_records: list[ImageRecord] = []
    removed_duplicates_detail: list[dict[str, str]] = []
    removed_by_class: Counter[str] = Counter()

    if deduplicate_sha256:
        by_class_sha: dict[tuple[str, str], list[ImageRecord]] = defaultdict(list)
        for rec in non_excluded_records:
            by_class_sha[(rec.canonical_class, rec.sha256)].append(rec)

        active_records = []
        for (cls_name, sha), group_recs in sorted(by_class_sha.items()):
            ordered = sorted(group_recs, key=lambda item: item.relative_path)
            representative = ordered[0]
            active_records.append(representative)
            for dup_rec in ordered[1:]:
                reason = (
                    f"Exact SHA-256 duplicate copy removed within class '{cls_name}'; "
                    f"retained representative: '{representative.relative_path}'."
                )
                duplicate_removed_records.append(
                    ImageRecord(
                        **{
                            **asdict(dup_rec),
                            "group_id": f"dup_{sha[:10]}",
                            "split": "duplicate_removed",
                            "excluded_reason": reason,
                            "retained_representative": representative.relative_path,
                        }
                    )
                )
                removed_by_class[cls_name] += 1
                removed_duplicates_detail.append(
                    {
                        "canonical_class": cls_name,
                        "removed_relative_path": dup_rec.relative_path,
                        "retained_representative": representative.relative_path,
                        "sha256": sha,
                    }
                )
        active_records.sort(key=lambda item: item.relative_path)
    else:
        active_records = non_excluded_records

    # Cluster active records using Union-Find
    n = len(active_records)
    parent = list(range(n))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    by_sha: dict[str, list[int]] = defaultdict(list)
    for idx, rec in enumerate(active_records):
        by_sha[rec.sha256].append(idx)

    exact_dup_groups = 0
    exact_dup_groups_by_class: Counter[str] = Counter()
    exact_dup_sample_groups: list[dict[str, Any]] = []
    for sha, indices in by_sha.items():
        if len(indices) > 1:
            exact_dup_groups += 1
            cls_name = active_records[indices[0]].canonical_class
            exact_dup_groups_by_class[cls_name] += 1
            if len(exact_dup_sample_groups) < 20:
                exact_dup_sample_groups.append(
                    {
                        "canonical_class": cls_name,
                        "sha256": sha[:12],
                        "paths": [active_records[i].relative_path for i in indices],
                    }
                )
            for other in indices[1:]:
                union(indices[0], other)

    by_class: dict[str, list[int]] = defaultdict(list)
    for idx, rec in enumerate(active_records):
        by_class[rec.canonical_class].append(idx)

    near_dup_links = 0
    near_dup_links_by_class: Counter[str] = Counter()
    if max_dhash_distance >= 0:
        for cls_name, indices in by_class.items():
            dhashes_int = [int(active_records[i].dhash, 16) for i in indices]
            count = len(indices)
            for i in range(count):
                hi = dhashes_int[i]
                idx_i = indices[i]
                for j in range(i + 1, count):
                    if (hi ^ dhashes_int[j]).bit_count() <= max_dhash_distance:
                        union(idx_i, indices[j])
                        near_dup_links += 1
                        near_dup_links_by_class[cls_name] += 1

    remaining_cross_class: list[dict[str, Any]] = []
    if cross_class_dhash_distance >= 0:
        for fruit in target_fruits:
            fresh_idx = by_class.get(f"{fruit}_fresh", [])
            spoiled_idx = by_class.get(f"{fruit}_spoiled", [])
            fresh_hashes = [(i, int(active_records[i].dhash, 16)) for i in fresh_idx]
            spoiled_hashes = [(j, int(active_records[j].dhash, 16)) for j in spoiled_idx]
            for i, hi in fresh_hashes:
                for j, hj in spoiled_hashes:
                    dist = (hi ^ hj).bit_count()
                    if dist <= cross_class_dhash_distance:
                        union(i, j)
                        pair_key = tuple(
                            sorted(
                                (
                                    active_records[i].relative_path,
                                    active_records[j].relative_path,
                                )
                            )
                        )
                        is_verified = pair_key in VERIFIED_CROSS_CLASS_PAIRS_SET
                        remaining_cross_class.append(
                            {
                                "fruit": fruit,
                                "fresh_path": active_records[i].relative_path,
                                "spoiled_path": active_records[j].relative_path,
                                "dhash_distance": dist,
                                "verification_status": (
                                    "visually_verified" if is_verified else "auto_detected_unverified"
                                ),
                            }
                        )

    root_to_gid: dict[int, str] = {}
    grouped_active: list[ImageRecord] = []
    group_sizes: Counter[int] = Counter()
    for idx in range(n):
        group_sizes[find(idx)] += 1

    for idx, rec in enumerate(active_records):
        root = find(idx)
        if root not in root_to_gid:
            root_to_gid[root] = f"grp_{len(root_to_gid):06d}"
        grouped_active.append(ImageRecord(**{**asdict(rec), "group_id": root_to_gid[root]}))

    multi_item_groups = sum(1 for size in group_sizes.values() if size > 1)
    unverified_cross_count = sum(
        1 for p in remaining_cross_class if p["verification_status"] != "visually_verified"
    )
    dup_stats = {
        "deduplicate_sha256_enabled": deduplicate_sha256,
        "excluded_images_count": len(excluded_records),
        "excluded_images_detail": excluded_metadata,
        "duplicate_copies_removed_count": len(duplicate_removed_records),
        "duplicate_copies_removed_by_class": dict(sorted(removed_by_class.items())),
        "removed_sha256_duplicates_sample": removed_duplicates_detail[:25],
        "removed_sha256_duplicates_all": removed_duplicates_detail,
        "exact_sha256_duplicate_groups_remaining": exact_dup_groups,
        "exact_sha256_duplicate_groups_by_class": dict(sorted(exact_dup_groups_by_class.items())),
        "exact_sha256_duplicate_samples": exact_dup_sample_groups,
        "cross_class_sha256_collisions_count": len(cross_class_sha_collisions),
        "cross_class_sha256_collisions": cross_class_sha_collisions,
        "auto_excluded_cross_class_dhash0_count": len(cross_class_dhash0_collisions),
        "auto_excluded_cross_class_dhash0_pairs": cross_class_dhash0_collisions,
        "near_duplicate_pairs_linked": near_dup_links,
        "near_duplicate_pairs_linked_by_class": dict(sorted(near_dup_links_by_class.items())),
        "remaining_cross_class_near_duplicate_count": len(remaining_cross_class),
        "remaining_cross_class_unverified_count": unverified_cross_count,
        "remaining_cross_class_near_duplicate_pairs": remaining_cross_class,
        "total_unique_groups": len(group_sizes),
        "groups_with_multiple_images": multi_item_groups,
        "max_dhash_distance": max_dhash_distance,
        "cross_class_dhash_distance": cross_class_dhash_distance,
    }
    return grouped_active, excluded_records, duplicate_removed_records, dup_stats


def assign_stratified_group_splits(
    records: list[ImageRecord],
    *,
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    seed: int = 42,
) -> list[ImageRecord]:
    """Split active records into train/val/test preserving group integrity and class balance."""
    if abs((train_ratio + val_ratio + test_ratio) - 1.0) > 1e-6:
        raise ValueError("Split ratios must sum to 1.0.")

    rng = random.Random(seed)
    by_group: dict[str, list[ImageRecord]] = defaultdict(list)
    for rec in records:
        by_group[rec.group_id].append(rec)

    groups_by_class: dict[str, list[str]] = defaultdict(list)
    for gid, items in by_group.items():
        dominant_class = Counter(item.canonical_class for item in items).most_common(1)[0][0]
        groups_by_class[dominant_class].append(gid)

    group_to_split: dict[str, str] = {}
    for cls_name in sorted(groups_by_class):
        gids = sorted(groups_by_class[cls_name])
        rng.shuffle(gids)
        total_items = sum(len(by_group[g]) for g in gids)
        target_train = round(total_items * train_ratio)
        target_val = round(total_items * val_ratio)

        counts = {"train": 0, "val": 0, "test": 0}
        if len(gids) >= 3:
            group_to_split[gids[0]] = "train"
            counts["train"] += len(by_group[gids[0]])
            group_to_split[gids[1]] = "val"
            counts["val"] += len(by_group[gids[1]])
            group_to_split[gids[2]] = "test"
            counts["test"] += len(by_group[gids[2]])
            remaining = gids[3:]
        else:
            remaining = gids

        for gid in remaining:
            if counts["train"] < target_train:
                split_name = "train"
            elif counts["val"] < target_val:
                split_name = "val"
            else:
                split_name = "test"
            group_to_split[gid] = split_name
            counts[split_name] += len(by_group[gid])

    result: list[ImageRecord] = []
    for rec in records:
        split_name = group_to_split[rec.group_id]
        src_name = Path(rec.absolute_path).name
        dest_rel = f"{split_name}/{rec.canonical_class}/{rec.sha256[:10]}_{src_name}"
        result.append(
            ImageRecord(
                **{
                    **asdict(rec),
                    "split": split_name,
                    "processed_path": dest_rel,
                }
            )
        )
    return result


def _is_protected_v1_output(output_dir: Path) -> bool:
    """Return True if output_dir resolves to the protected data/processed/freshguard_v1 folder."""
    norm = output_dir.as_posix().rstrip("/").lower()
    return norm.endswith("freshguard_v1")


def verify_and_prepare_dataset(
    raw_dir: Path,
    *,
    output_dir: Path | None = None,
    inspect_only: bool = False,
    target_fruits: tuple[str, ...] = TARGET_FRUITS,
    curated_exclusions: dict[str, str] | None = None,
    deduplicate_sha256: bool = False,
    max_dhash_distance: int = 4,
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    seed: int = 42,
) -> dict[str, Any]:
    """Inspect raw directory, validate/curate images, and materialize leak-free splits."""
    if not raw_dir.exists() or not raw_dir.is_dir():
        raise FileNotFoundError(
            f"Dataset directory not found: '{raw_dir}'. "
            "See data/ATTRIBUTION.md for Windows download and extraction instructions."
        )

    if not inspect_only and output_dir is not None and _is_protected_v1_output(output_dir):
        raise ValueError(
            f"Refusing to overwrite protected Phase 2A dataset directory '{output_dir}'. "
            "Use a new output directory such as 'data/processed/freshguard_v2'."
        )

    top_level_dirs = sorted(p.name for p in raw_dir.iterdir() if p.is_dir())
    all_files = sorted(p for p in raw_dir.rglob("*") if p.is_file())
    image_files = [p for p in all_files if p.suffix.lower() in SUPPORTED_EXTENSIONS]
    other_files = [
        p.relative_to(raw_dir).as_posix()
        for p in all_files
        if p.suffix.lower() not in SUPPORTED_EXTENSIONS
    ]

    records: list[ImageRecord] = []
    errors: list[str] = []
    skipped_folders: Counter[str] = Counter()

    for file_path in image_files:
        rec, skipped_lbl, err = inspect_image_file(
            file_path,
            raw_dir,
            target_fruits=target_fruits,
        )
        if err is not None:
            errors.append(err)
        elif skipped_lbl is not None:
            skipped_folders[skipped_lbl] += 1
        elif rec is not None:
            records.append(rec)

    if not records:
        fruits_display = ", ".join(f.capitalize() for f in target_fruits)
        raise RuntimeError(
            f"No valid images with Fresh/Spoiled labels found for [{fruits_display}] under '{raw_dir}'. "
            f"Top-level folders detected: {top_level_dirs}. Errors: {errors[:5]}"
        )

    grouped_active, excluded_records, duplicate_removed_records, dup_stats = (
        apply_exclusions_and_cluster(
            records,
            target_fruits=target_fruits,
            curated_exclusions=curated_exclusions,
            deduplicate_sha256=deduplicate_sha256,
            max_dhash_distance=max_dhash_distance,
        )
    )
    split_records = assign_stratified_group_splits(
        grouped_active,
        train_ratio=train_ratio,
        val_ratio=val_ratio,
        test_ratio=test_ratio,
        seed=seed,
    )

    class_counts = dict(sorted(Counter(r.canonical_class for r in split_records).items()))
    raw_folder_counts = dict(sorted(Counter(r.raw_folder_label for r in records).items()))
    label_mapping = {
        raw_lbl: sorted({r.canonical_class for r in records if r.raw_folder_label == raw_lbl})
        for raw_lbl in sorted(raw_folder_counts)
    }

    split_counts: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    split_totals: Counter[str] = Counter()
    for r in split_records:
        split_counts[r.split][r.canonical_class] += 1
        split_totals[r.split] += 1

    # Verify zero group_id and zero sha256 leakage across train/val/test
    split_groups: dict[str, set[str]] = defaultdict(set)
    split_shas: dict[str, set[str]] = defaultdict(set)
    for r in split_records:
        split_groups[r.split].add(r.group_id)
        split_shas[r.split].add(r.sha256)

    if (
        (split_groups["train"] & split_groups["val"])
        or (split_groups["train"] & split_groups["test"])
        or (split_groups["val"] & split_groups["test"])
    ):
        raise AssertionError("Group leakage detected across train/val/test splits!")

    if (
        (split_shas["train"] & split_shas["val"])
        or (split_shas["train"] & split_shas["test"])
        or (split_shas["val"] & split_shas["test"])
    ):
        raise AssertionError("Exact SHA-256 leakage detected across train/val/test splits!")

    min_count = min(class_counts.values())
    max_count = max(class_counts.values())
    imbalance_ratio = round(max_count / min_count, 3) if min_count > 0 else None
    dimension_counts = dict(Counter(f"{r.width}x{r.height}" for r in split_records).most_common(10))
    image_mode_counts = dict(sorted(Counter(r.image_mode for r in split_records).items()))

    all_manifest_records = sorted(
        [*split_records, *excluded_records, *duplicate_removed_records],
        key=lambda item: (item.split, item.canonical_class, item.relative_path),
    )

    # Omit bulky full duplicate list from stdout JSON unless written to disk report
    dup_stats_for_report = dict(dup_stats)
    removed_all = dup_stats_for_report.pop("removed_sha256_duplicates_all", [])

    report: dict[str, Any] = {
        "dataset_doi": "10.17632/6ps7gtp2wg.1",
        "license": "CC BY 4.0",
        "raw_dir": str(raw_dir),
        "target_fruits": list(target_fruits),
        "deduplicate_sha256_enabled": deduplicate_sha256,
        "top_level_directories": top_level_dirs,
        "total_files_scanned": len(all_files),
        "non_image_files_count": len(other_files),
        "skipped_non_target_images": sum(skipped_folders.values()),
        "skipped_non_target_folders": dict(sorted(skipped_folders.items())),
        "total_target_images_scanned": len(records),
        "excluded_images_count": len(excluded_records),
        "excluded_images": dup_stats["excluded_images_detail"],
        "duplicate_copies_removed_count": len(duplicate_removed_records),
        "duplicate_copies_removed_by_class": dup_stats["duplicate_copies_removed_by_class"],
        "valid_included_images": len(split_records),
        "corrupted_or_unmapped_count": len(errors),
        "corrupted_or_unmapped_samples": errors[:20],
        "raw_folder_counts": raw_folder_counts,
        "confirmed_label_mapping": label_mapping,
        "canonical_class_counts": class_counts,
        "class_imbalance_ratio_max_to_min": imbalance_ratio,
        "image_dimensions_summary": dimension_counts,
        "image_modes_summary": image_mode_counts,
        "visually_verified_cross_class_audit_count": len(VERIFIED_CROSS_CLASS_AUDIT),
        "visually_verified_cross_class_audit": VERIFIED_CROSS_CLASS_AUDIT,
        "duplicate_analysis": dup_stats_for_report,
        "split_counts": {k: dict(sorted(v.items())) for k, v in sorted(split_counts.items())},
        "split_totals": dict(sorted(split_totals.items())),
        "group_leakage_verified_zero": True,
        "sha256_leakage_verified_zero": True,
    }

    if not inspect_only and output_dir is not None:
        if output_dir.exists():
            shutil.rmtree(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        for r in split_records:
            dest_path = output_dir / r.processed_path
            dest_path.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(Path(r.absolute_path), dest_path)

        manifest_path = output_dir / "manifest.csv"
        fieldnames = list(ImageRecord.__dataclass_fields__.keys())
        with manifest_path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=fieldnames)
            writer.writeheader()
            for r in all_manifest_records:
                writer.writerow(asdict(r))

        disk_report = {
            **report,
            "removed_sha256_duplicates": removed_all,
        }
        report_path = output_dir / "dataset_report.json"
        report_path.write_text(json.dumps(disk_report, indent=2), encoding="utf-8")

    return report


def check_mendeley_download_status() -> dict[str, Any]:
    """Query Mendeley public API for dataset metadata and explain download requirements."""
    req = urllib.request.Request(MENDELEY_API_URL, headers={"User-Agent": "FreshGuard-AI/1.0"})
    with urllib.request.urlopen(req, timeout=15) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    return {
        "name": data.get("name"),
        "doi": data.get("doi", {}).get("id"),
        "license": data.get("data_licence", {}).get("short_name"),
        "size_bytes": data.get("size"),
        "web_download_url": MENDELEY_WEB_URL,
        "direct_zip_without_browser": False,
        "note": (
            "Full archive ZIP requires manual browser download via 'Download All' on "
            f"{MENDELEY_WEB_URL} because unauthenticated public API does not expose folder names."
        ),
    }


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint for dataset verification and leak-free split preparation."""
    parser = argparse.ArgumentParser(description="FreshGuard AI Phase 2 dataset verifier & splitter")
    parser.add_argument(
        "--raw-dir",
        type=Path,
        default=Path("data/raw/mendeley_fruit_inspection"),
        help="Path to extracted Mendeley dataset directory",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("data/processed/freshguard_v2"),
        help="Destination directory for materialized train/val/test splits",
    )
    parser.add_argument(
        "--fruits",
        nargs="+",
        default=list(TARGET_FRUITS),
        help="Subset of fruit names to include (defaults to all 8 FRUIT-16K fruits)",
    )
    parser.add_argument(
        "--deduplicate-sha256",
        action="store_true",
        help="Retain one deterministic representative per SHA-256 within each canonical class",
    )
    parser.add_argument(
        "--inspect-only",
        action="store_true",
        help="Verify structure, counts, corruption, and duplicates without copying split files",
    )
    parser.add_argument(
        "--check-remote",
        action="store_true",
        help="Query Mendeley Data public API metadata and download status",
    )
    parser.add_argument(
        "--max-dhash-distance",
        type=int,
        default=4,
        help="Max dHash Hamming distance to group near-duplicate/augmented images (default: 4)",
    )
    parser.add_argument("--seed", type=int, default=42, help="Random seed for split shuffling")
    args = parser.parse_args(argv)

    if args.check_remote:
        print(json.dumps(check_mendeley_download_status(), indent=2))
        return 0

    selected_fruits = tuple(fruit.strip().lower() for fruit in args.fruits if fruit.strip())
    try:
        report = verify_and_prepare_dataset(
            args.raw_dir,
            output_dir=None if args.inspect_only else args.output_dir,
            inspect_only=args.inspect_only,
            target_fruits=selected_fruits,
            deduplicate_sha256=args.deduplicate_sha256,
            max_dhash_distance=args.max_dhash_distance,
            seed=args.seed,
        )
    except (FileNotFoundError, ValueError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2

    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
