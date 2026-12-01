"""Prepare the raw Kaggle datasets with python -m src.preprocessing.kaggle."""

import argparse
import csv
import json
from pathlib import Path
import unicodedata
import xml.etree.ElementTree as ET

from PIL import Image, ImageOps

TEXT_FIELDS = (
    "title", "url", "deadline", "award", "eligibility", "last_updated",
    "status", "category", "location",
)
MISSING_VALUES = {"", "n/a", "na", "null", "none", "-"}


def clean_text(value):
    if value is None:
        return ""
    cleaned = " ".join(unicodedata.normalize("NFKC", value).split())
    return "" if cleaned.casefold() in MISSING_VALUES else cleaned


def preprocess_text(source, destination):
    listings = {}
    input_count = 0
    files = sorted(source.glob("*.json"))
    if not files:
        raise FileNotFoundError(f"No scholarship JSON files in {source}")

    for path in files:
        with path.open(encoding="utf-8") as handle:
            rows = json.load(handle)["scholarships"]
        input_count += len(rows)

        for row in rows:
            values = tuple(clean_text(row.get(field)) for field in TEXT_FIELDS)
            if not values[0]:
                continue
            # Keep distinct deadlines, locations, and other listing details.
            listing = listings.setdefault(values, set())
            listing.add(path.name)

    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow((*TEXT_FIELDS, "source_files"))
        for values, sources in listings.items():
            writer.writerow((*values, "|".join(sorted(sources))))
    return input_count, len(listings)


def preprocess_images(source, destination, max_side):
    root = ET.parse(source / "annotations.xml").getroot()
    labels = sorted({box.attrib["label"] for box in root.findall("image/box")})
    categories = {label: index for index, label in enumerate(labels, start=1)}
    dataset = {
        "images": [],
        "annotations": [],
        "categories": [
            {"id": index, "name": label} for label, index in categories.items()
        ],
    }
    (destination / "images").mkdir(parents=True, exist_ok=True)

    for item in root.findall("image"):
        image_id = int(item.attrib["id"])
        original_name = Path(item.attrib["name"])
        output_name = Path("images") / f"{image_id}.png"
        with Image.open(source / original_name) as original:
            upright = ImageOps.exif_transpose(original)
            width, height = upright.size
            expected_size = (int(item.attrib["width"]), int(item.attrib["height"]))
            if upright.size != expected_size:
                raise ValueError(f"Image and annotation dimensions differ for {original_name}")
            image = upright.convert("RGB")
            image.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
            image.save(destination / output_name)

        dataset["images"].append({
            "id": image_id,
            "file_name": output_name.as_posix(),
            "width": image.width,
            "height": image.height,
        })
        scale_x = image.width / width
        scale_y = image.height / height

        for box in item.findall("box"):
            left = max(0.0, float(box.attrib["xtl"]) * scale_x)
            top = max(0.0, float(box.attrib["ytl"]) * scale_y)
            right = min(image.width, float(box.attrib["xbr"]) * scale_x)
            bottom = min(image.height, float(box.attrib["ybr"]) * scale_y)
            box_width, box_height = right - left, bottom - top
            if box_width <= 0 or box_height <= 0:
                raise ValueError(f"Invalid bounding box in {original_name}: {box.attrib}")
            dataset["annotations"].append({
                "id": len(dataset["annotations"]) + 1,
                "image_id": image_id,
                "category_id": categories[box.attrib["label"]],
                "bbox": [left, top, box_width, box_height],
                "area": box_width * box_height,
                "iscrowd": 0,
            })

    with (destination / "annotations.json").open("w", encoding="utf-8") as handle:
        json.dump(dataset, handle, indent=2)
        handle.write("\n")
    return len(dataset["images"]), len(dataset["annotations"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-dir", type=Path, default=Path("data/raw/kaggle"))
    parser.add_argument("--output-dir", type=Path, default=Path("data/processed/kaggle"))
    parser.add_argument("--max-side", type=int, default=1024)
    args = parser.parse_args()
    if args.max_side < 1:
        parser.error("--max-side must be positive")

    input_count, record_count = preprocess_text(
        args.raw_dir / "scholarship_text", args.output_dir / "scholarships.csv"
    )
    image_count, box_count = preprocess_images(
        args.raw_dir / "document_images", args.output_dir / "document_images", args.max_side
    )
    print(f"Scholarship listings: {record_count} cleaned from {input_count} input records")
    print(f"Document images: {image_count} images and {box_count} bounding boxes")


if __name__ == "__main__":
    main()
