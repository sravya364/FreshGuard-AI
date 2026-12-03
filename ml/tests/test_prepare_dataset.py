"""Unit tests for Phase 2 dataset verification, curation, SHA-256 dedup, and leak-free splits."""

import csv
import json
from collections import defaultdict
from pathlib import Path

import pytest
from PIL import Image

from ml.vision.prepare_dataset import (
    ALL_FRUIT16K_FRUITS,
    VERIFIED_CROSS_CLASS_AUDIT,
    infer_fruit_and_condition,
    verify_and_prepare_dataset,
)


def _create_sample_image(path: Path, color: tuple[int, int, int], stripe_x: int = 0) -> None:
    """Create a distinct RGB JPEG image for testing."""
    path.parent.mkdir(parents=True, exist_ok=True)
    img = Image.new("RGB", (64, 64), color=color)
    for x in range(64):
        for y in range(64):
            val = ((x + stripe_x) * 7 + y * 3) % 255
            img.putpixel((x, y), ((color[0] + val) % 255, (color[1] + val // 2) % 255, color[2]))
    img.save(path, format="JPEG")


def test_verified_cross_class_audit_includes_all_36_audited_pairs() -> None:
    """Ensure the 3 prior entries and all 33 Lemon/Strawberry pairs are marked visually_verified."""
    assert len(VERIFIED_CROSS_CLASS_AUDIT) == 36
    assert all(item["verification_status"] == "visually_verified" for item in VERIFIED_CROSS_CLASS_AUDIT)
    pairs = {tuple(item["pair"]) for item in VERIFIED_CROSS_CLASS_AUDIT}
    assert ("FRUIT-16K/F_Banana/1.jpg", "FRUIT-16K/S_Banana/6.jpg") in pairs
    assert ("FRUIT-16K/F_Lemon/702.jpg", "FRUIT-16K/S_Lemon/932.jpg") in pairs
    assert ("FRUIT-16K/F_Strawberry/825.jpg", "FRUIT-16K/S_Strawberry/974.jpg") in pairs


def test_infer_fruit_and_condition_handles_all_8_fruit16k_and_explicit_folders() -> None:
    """Verify all 8 FRUIT-16K prefixes (F_/S_) and explicit folders map accurately without guessing."""
    for fruit in ALL_FRUIT16K_FRUITS:
        cap = fruit.capitalize()
        assert infer_fruit_and_condition(("FRUIT-16K", f"F_{cap}", "1.jpg")) == (fruit, "fresh")
        assert infer_fruit_and_condition(("FRUIT-16K", f"S_{cap}", "1.jpg")) == (fruit, "spoiled")

    assert infer_fruit_and_condition(("FRUIT-16K", "F_Apple", "1.jpg")) is None
    assert infer_fruit_and_condition(("FRUIT-16K", "X_Banana", "1.jpg")) is None
    assert infer_fruit_and_condition(("FRUIT-16K", "M_Lemon", "1.jpg")) is None

    assert infer_fruit_and_condition(("Lemon", "Fresh", "1.jpg")) == ("lemon", "fresh")
    assert infer_fruit_and_condition(("Banana", "Non-fresh", "1.jpg")) == ("banana", "spoiled")


def test_verify_and_prepare_dataset_all_8_fruits_and_exclusions(tmp_path: Path) -> None:
    """Verify 16-class mapping, curated/auto exclusions, manifest audit, and zero leakage."""
    raw_dir = tmp_path / "raw"
    out_dir = tmp_path / "processed_v2"

    for fruit_idx, fruit in enumerate(ALL_FRUIT16K_FRUITS):
        cap = fruit.capitalize()
        for cond_prefix, base_rgb in (
            ("F", (200 + fruit_idx * 5, 160, 40 + fruit_idx * 10)),
            ("S", (90 + fruit_idx * 5, 60, 30 + fruit_idx * 10)),
        ):
            folder = f"FRUIT-16K/{cond_prefix}_{cap}"
            for idx in range(5):
                _create_sample_image(
                    raw_dir / folder / f"{idx + 1}.jpg",
                    base_rgb,
                    stripe_x=idx * 19 + fruit_idx * 3,
                )

    dup_bytes = (raw_dir / "FRUIT-16K/F_Banana/2.jpg").read_bytes()
    (raw_dir / "FRUIT-16K/F_Banana/2_copy.jpg").write_bytes(dup_bytes)

    collision_bytes = (raw_dir / "FRUIT-16K/F_Lemon/2.jpg").read_bytes()
    (raw_dir / "FRUIT-16K/S_Lemon/collision_from_fresh.jpg").write_bytes(collision_bytes)

    (raw_dir / "FRUIT-16K/S_Tomato/corrupt.jpg").write_bytes(b"not-a-valid-jpeg")
    _create_sample_image(raw_dir / "FRUIT-16K/X_Banana/u1.jpg", (180, 180, 50), stripe_x=3)

    report = verify_and_prepare_dataset(
        raw_dir,
        output_dir=out_dir,
        inspect_only=False,
        deduplicate_sha256=False,
        max_dhash_distance=2,
        seed=42,
    )

    assert len(report["canonical_class_counts"]) == 16
    assert report["corrupted_or_unmapped_count"] == 2
    assert report["excluded_images_count"] == 3
    assert report["duplicate_copies_removed_count"] == 0
    assert report["valid_included_images"] == 79
    assert report["duplicate_analysis"]["cross_class_sha256_collisions_count"] == 1
    assert report["group_leakage_verified_zero"] is True
    assert report["sha256_leakage_verified_zero"] is True

    manifest_path = out_dir / "manifest.csv"
    assert manifest_path.exists()
    assert (out_dir / "dataset_report.json").exists()

    with manifest_path.open("r", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))

    assert len(rows) == 82
    excluded_rows = [row for row in rows if row["split"] == "excluded"]
    included_rows = [row for row in rows if row["split"] != "excluded"]
    assert len(excluded_rows) == 3
    assert all(row["excluded_reason"] != "" for row in excluded_rows)
    assert all(row["processed_path"] == "" for row in excluded_rows)
    assert all((out_dir / row["processed_path"]).exists() for row in included_rows)

    groups_by_split: dict[str, set[str]] = defaultdict(set)
    shas_by_split: dict[str, set[str]] = defaultdict(set)
    for row in included_rows:
        groups_by_split[row["split"]].add(row["group_id"])
        shas_by_split[row["split"]].add(row["sha256"])

    assert not (groups_by_split["train"] & groups_by_split["val"])
    assert not (groups_by_split["train"] & groups_by_split["test"])
    assert not (groups_by_split["val"] & groups_by_split["test"])
    assert not (shas_by_split["train"] & shas_by_split["val"])
    assert not (shas_by_split["train"] & shas_by_split["test"])
    assert not (shas_by_split["val"] & shas_by_split["test"])
    assert (raw_dir / "FRUIT-16K/F_Banana/1.jpg").exists()


def test_deterministic_sha256_dedup_preserves_classes_and_prevents_leakage(tmp_path: Path) -> None:
    """Verify --deduplicate-sha256 keeps deterministic representative per class and logs removals."""
    raw_dir = tmp_path / "raw"
    out_dir_a = tmp_path / "processed_a"
    out_dir_b = tmp_path / "processed_b"

    for fruit_idx, fruit in enumerate(ALL_FRUIT16K_FRUITS):
        cap = fruit.capitalize()
        for cond_prefix, base_rgb in (
            ("F", (200 + fruit_idx * 5, 160, 40 + fruit_idx * 10)),
            ("S", (90 + fruit_idx * 5, 60, 30 + fruit_idx * 10)),
        ):
            folder = f"FRUIT-16K/{cond_prefix}_{cap}"
            for idx in range(4):
                _create_sample_image(
                    raw_dir / folder / f"{idx + 1}.jpg",
                    base_rgb,
                    stripe_x=idx * 23 + fruit_idx * 7,
                )

    # Exact within-class duplicate in F_Lemon (1.jpg < 1_dup.jpg -> 1.jpg must be retained)
    lemon_bytes = (raw_dir / "FRUIT-16K/F_Lemon/1.jpg").read_bytes()
    (raw_dir / "FRUIT-16K/F_Lemon/1_dup.jpg").write_bytes(lemon_bytes)
    (raw_dir / "FRUIT-16K/F_Lemon/1_dup2.jpg").write_bytes(lemon_bytes)

    # Cross-class identical bytes between F_Orange and S_Orange MUST NOT be deduplicated;
    # they must trigger cross-class collision exclusion instead.
    orange_bytes = (raw_dir / "FRUIT-16K/F_Orange/2.jpg").read_bytes()
    (raw_dir / "FRUIT-16K/S_Orange/2_cross_collision.jpg").write_bytes(orange_bytes)

    rep_a = verify_and_prepare_dataset(
        raw_dir,
        output_dir=out_dir_a,
        inspect_only=False,
        deduplicate_sha256=True,
        max_dhash_distance=2,
        seed=42,
    )
    rep_b = verify_and_prepare_dataset(
        raw_dir,
        output_dir=out_dir_b,
        inspect_only=False,
        deduplicate_sha256=True,
        max_dhash_distance=2,
        seed=42,
    )

    assert rep_a["deduplicate_sha256_enabled"] is True
    assert rep_a["total_target_images_scanned"] == 67  # 16*4 + 2 lemon dups + 1 orange collision
    assert rep_a["excluded_images_count"] == 3  # F_Banana/1.jpg + F_Orange/2.jpg + S_Orange/2_cross_collision.jpg
    assert rep_a["duplicate_copies_removed_count"] == 2
    assert rep_a["duplicate_copies_removed_by_class"] == {"lemon_fresh": 2}
    assert rep_a["valid_included_images"] == 62
    assert rep_a["duplicate_analysis"]["exact_sha256_duplicate_groups_remaining"] == 0
    assert rep_a["split_counts"] == rep_b["split_counts"]

    # Check manifest records removed duplicates and retained representative deterministically
    with (out_dir_a / "manifest.csv").open("r", encoding="utf-8") as handle:
        rows_a = list(csv.DictReader(handle))
    with (out_dir_b / "manifest.csv").open("r", encoding="utf-8") as handle:
        rows_b = list(csv.DictReader(handle))

    assert rows_a == rows_b

    dup_rows = [row for row in rows_a if row["split"] == "duplicate_removed"]
    assert {row["relative_path"] for row in dup_rows} == {
        "FRUIT-16K/F_Lemon/1_dup.jpg",
        "FRUIT-16K/F_Lemon/1_dup2.jpg",
    }
    assert all(row["retained_representative"] == "FRUIT-16K/F_Lemon/1.jpg" for row in dup_rows)
    assert all(row["processed_path"] == "" for row in dup_rows)

    disk_report = json.loads((out_dir_a / "dataset_report.json").read_text(encoding="utf-8"))
    assert len(disk_report["removed_sha256_duplicates"]) == 2


def test_refuses_to_overwrite_protected_freshguard_v1(tmp_path: Path) -> None:
    """Materializing into data/processed/freshguard_v1 must be blocked."""
    raw_dir = tmp_path / "raw"
    _create_sample_image(raw_dir / "FRUIT-16K/F_Banana/2.jpg", (220, 200, 40), stripe_x=1)

    with pytest.raises(ValueError, match="freshguard_v1"):
        verify_and_prepare_dataset(
            raw_dir,
            output_dir=Path("data/processed/freshguard_v1"),
            inspect_only=False,
        )
