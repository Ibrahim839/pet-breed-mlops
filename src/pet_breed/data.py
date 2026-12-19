import random
from pathlib import Path

from PIL import Image


def breed_from_filename(filename: str) -> str:
    stem = Path(filename).stem
    breed, separator, image_number = stem.rpartition("_")

    if not separator or not breed or not image_number.isdecimal():
        raise ValueError(f"Unexpected pet image filename: {filename}")

    return breed

SPECIES_MAP: dict[int, str] = {1: "cat", 2: "dog"}
def parse_annotation_line(line: str) -> tuple[str, int, str]:

    parts = line.strip().split()
    if len(parts) != 4:
        raise ValueError(f"Expected 4 fields in annotation line, got {len(parts)}: {line!r}")
    image_id, class_id, species_id, _bread_id = parts
    species_code = int(species_id)

    if species_code not in SPECIES_MAP:
        raise ValueError(f"Unknown species_id {species_code} in line :{line!r}")

    return image_id, int(class_id), SPECIES_MAP[species_code]

Record = dict[str, str]
def load_annotations(file_path: str | Path) -> list[Record]:
    """Read an annotation file and return a list of records with image_id, breed, and species."""
    records: list[Record] = []

    with Path(file_path).open("r", encoding="utf-8") as file:
        for line in file:
            stripped = line.strip()
            if not stripped or stripped.startswith("#"):
                continue

            image_id, _raw_class_id, species = parse_annotation_line(stripped)
            breed = breed_from_filename(image_id)

            records.append(
                {
                    "image_id": image_id,
                    "breed": breed,
                    "species": species,
                }
            )

    return records

def build_label_map(records: list[Record]) -> dict[str, int]:
    """
    Create a sorted mapping from breed name to 0-based class index.
    """

    unique_breeds = sorted({record["breed"] for record in records})
    return {breed: index for index, breed in enumerate(unique_breeds)}


def split_trainval(
    records: list[Record],
    val_ratio: float = 0.2,
    seed: int = 42,
    ) -> tuple[list[Record], list[Record]]:
    """
    Splite records into stratified train and val sets using a fixed random seed
    """
    records_by_breed: dict[str, list[Record]] = {}

    for record in records:
        breed = record["breed"]
        records_by_breed.setdefault(breed, []).append(record)

    train_records: list[Record] = []
    val_records: list[Record] = []
    rng = random.Random(seed)

    for breed in sorted(records_by_breed.keys()):
        group = sorted(records_by_breed[breed], key=lambda rec: rec ["image_id"])
        rng.shuffle(group)

        val_count = max(1, round(len(group) * val_ratio)) if len(group) > 1 else 0
        val_records.extend(group[:val_count])
        train_records.extend(group[val_count:])

    return train_records, val_records


def find_missing_images(records: list[Record], images_dir: str | Path) -> list[str]:
    """
    Return a list of image filenames that are missing from image_dir
    """
    images_path = Path(images_dir)
    missing_images: list[str] = []

    for record in records:
        filename = f"{record['image_id']}.jpg"
        if not (images_path / filename).is_file():
            missing_images.append(filename)
    return missing_images


def add_image_paths(records, images_dir):
    """
    add the image file path to each record
    """
    records_with_paths = []

    for record in records:
        filename = record["image_id"] + ".jpg"

        updated_record = record.copy()
        updated_record["image_path"] = str(Path(images_dir) / filename)
        records_with_paths.append(updated_record)
    return records_with_paths


ManifestEntry = dict[str, str | int | None]
def build_manifest_entries(
    records: list[Record],
    images_dir: str | Path,
    label_map: dict[str, int],
    split: str,
    corruption: str | None = None,
    severity: int = 0,
    ) -> list[ManifestEntry]:
    """
    Build manifest entries matching the project schema with image dimensions.
    """
    images_path = Path(images_dir)
    entries: list[ManifestEntry] = []

    for record in records:
        image_path = images_path / f"{record['image_id']}.jpg"
        with Image.open(image_path) as img:
            width, height = img.size

        entries.append(
            {
                "image_id": record["image_id"],
                "path": image_path.as_posix(),
                "breed": record["breed"],
                "species": record["species"],
                "class_index": label_map[record["breed"]],
                "split": split,
                "corruption": corruption,
                "severity": severity,
                "width": width,
                "height": height,
            }
        )

    return entries
