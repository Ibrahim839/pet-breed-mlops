from pathlib import Path
import pytest
from PIL import Image

from pet_breed.data import breed_from_filename, parse_annotation_line, load_annotations, build_label_map, split_trainval, find_missing_images, build_manifest_entries


def test_breed_from_filename_valid() -> None:
    assert breed_from_filename("Abyssinian_100") == "Abyssinian"
    assert breed_from_filename("american_bulldog_42.jpg") == "american_bulldog"


def test_breed_from_filename_invalid() -> None:
    with pytest.raises(ValueError):
        breed_from_filename("no_number_here")


def test_parse_annotation_line_cat_and_dog() -> None:
    assert parse_annotation_line("Abyssinian_100 1 1 1") == ("Abyssinian_100", 1, "cat")
    assert parse_annotation_line("american_bulldog_10 2 2 1") == ("american_bulldog_10", 2, "dog")


def test_parse_annotation_line_invalid_species() -> None:
    with pytest.raises(ValueError, match="Unknown species_id"):
        parse_annotation_line("Abyssinian_100 1 9 1")


def test_parse_annotation_line_malformed() -> None:
    with pytest.raises(ValueError, match="Expected 4 fields"):
        parse_annotation_line("Abyssinian_100 1")


def test_load_annotations(tmp_path: Path) -> None:
    ann_file = tmp_path / "sample.txt"
    ann_file.write_text(
        "# comment line\n"
        "\n"
        "Abyssinian_100 1 1 1\n"
        "american_bulldog_10 2 2 1\n",
        encoding="utf-8",
    )

    records = load_annotations(ann_file)

    assert len(records) == 2
    assert records[0] == {"image_id": "Abyssinian_100", "breed": "Abyssinian", "species": "cat"}
    assert records[1] == {
        "image_id": "american_bulldog_10",
        "breed": "american_bulldog",
        "species": "dog",
    }


def test_build_label_map_sorted_and_zero_based() -> None:
    records = [
        {"image_id": "pug_1", "breed": "pug", "species": "dog"},
        {"image_id": "Abyssinian_1", "breed": "Abyssinian", "species": "cat"},
        {"image_id": "pug_2", "breed": "pug", "species": "dog"},
    ]

    label_map = build_label_map(records)

    assert label_map == {"Abyssinian": 0, "pug": 1}


def test_split_trainval_stratified_and_no_leakage() -> None:
    records = [
        {"image_id": f"Abyssinian_{i}", "breed": "Abyssinian", "species": "cat"}
        for i in range(5)
    ] + [
        {"image_id": f"pug_{i}", "breed": "pug", "species": "dog"}
        for i in range(5)
    ]

    train_1, val_1 = split_trainval(records, val_ratio=0.2, seed=42)
    train_2, val_2 = split_trainval(records, val_ratio=0.2, seed=42)

    assert len(train_1) == 8
    assert len(val_1) == 2

    train_ids = {r["image_id"] for r in train_1}
    val_ids = {r["image_id"] for r in val_1}
    assert train_ids.isdisjoint(val_ids)  # No data leakage between splits
    assert train_1 == train_2 and val_1 == val_2  # Deterministic with same seed


def test_find_missing_images(tmp_path: Path) -> None:
    (tmp_path / "Abyssinian_100.jpg").write_bytes(b"fake-jpg")

    records = [
        {"image_id": "Abyssinian_100", "breed": "Abyssinian", "species": "cat"},
        {"image_id": "pug_10", "breed": "pug", "species": "dog"},
    ]

    missing = find_missing_images(records, tmp_path)

    assert missing == ["pug_10.jpg"]

def test_build_manifest_entries(tmp_path: Path) -> None:
    
    Image.new("RGB", (64, 48)).save(tmp_path / "Abyssinian_100.jpg")

    records = [{"image_id": "Abyssinian_100", "breed": "Abyssinian", "species": "cat"}]
    label_map = {"Abyssinian": 0}

    entries = build_manifest_entries(records, tmp_path, label_map, split="train")

    assert len(entries) == 1
    assert entries[0] == {
        "image_id": "Abyssinian_100",
        "path": (tmp_path / "Abyssinian_100.jpg").as_posix(),
        "breed": "Abyssinian",
        "species": "cat",
        "class_index": 0,
        "split": "train",
        "corruption": None,
        "severity": 0,
        "width": 64,
        "height": 48,
    }