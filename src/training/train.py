"""Train both Kaggle baselines and export a self-contained offline dashboard."""

import base64
from collections import Counter, defaultdict
import csv
from io import BytesIO
import json
import math
from pathlib import Path
import random
import re

from PIL import Image, ImageOps


def tokens(text):
    return re.findall(r"[a-z0-9]+", text.lower(), flags=re.ASCII)


def document(row):
    return " ".join(row[field] for field in ("title", "award", "eligibility"))


def split_groups(items, key, seed=42):
    groups = sorted({key(item) for item in items})
    random.Random(seed).shuffle(groups)
    held_out = set(groups[:max(1, round(len(groups) * 0.25))])
    return (
        [item for item in items if key(item) not in held_out],
        [item for item in items if key(item) in held_out],
    )


def train_text(rows):
    counts = defaultdict(Counter)
    sizes = Counter()
    for row in rows:
        label = row["category"]
        sizes[label] += 1
        counts[label].update(tokens(document(row)))
    vocabulary = sorted(set().union(*(words.keys() for words in counts.values())))

    model = {}
    for label, words in sorted(counts.items()):
        denominator = words.total() + len(vocabulary)
        model[label] = {
            "prior": math.log(sizes[label] / len(rows)),
            "unknown": -math.log(denominator),
            "words": {word: math.log((count + 1) / denominator) for word, count in words.items()},
        }
    return {"vocabulary": vocabulary, "classes": model}


def classify_text(model, words, vocabulary):
    words = [word for word in words if word in vocabulary]
    return max(
        model["classes"],
        key=lambda label: model["classes"][label]["prior"] + sum(
            model["classes"][label]["words"].get(word, model["classes"][label]["unknown"])
            for word in words
        ),
    )


def image_features(crop):
    grayscale = ImageOps.autocontrast(crop.convert("L"))
    pixels = grayscale.resize((32, 24), Image.Resampling.BILINEAR).tobytes()
    dark = [(255 - pixel) / 255 for pixel in pixels]
    row_density = [sum(dark[offset:offset + 32]) / 32 for offset in range(0, len(dark), 32)]
    col_density = [sum(dark[column::32]) / 24 for column in range(32)]
    aspect = math.log(crop.width / crop.height) / 3
    return [aspect, sum(dark) / len(dark), *row_density, *col_density]


def classify_image(features, examples):
    neighbors = sorted(examples, key=lambda item: math.dist(features, item["features"]))[:3]
    return Counter(item["label"] for item in neighbors).most_common(1)[0][0]


def load_image_regions(folder):
    data = json.loads((folder / "annotations.json").read_text(encoding="utf-8"))
    categories = {entry["id"]: entry["name"] for entry in data["categories"]}
    boxes = defaultdict(list)
    for annotation in data["annotations"]:
        boxes[annotation["image_id"]].append(annotation)

    regions = []
    for item in data["images"]:
        with Image.open(folder / item["file_name"]) as image:
            for box in boxes[item["id"]]:
                x, y, width, height = box["bbox"]
                crop = image.crop((math.floor(x), math.floor(y),
                                   math.ceil(x + width), math.ceil(y + height)))
                regions.append({
                    "image_id": item["id"],
                    "label": categories[box["category_id"]],
                    "features": image_features(crop),
                    "bbox": box["bbox"],
                })
    return regions


def image_preview(path):
    with Image.open(path) as image:
        image.thumbnail((560, 560), Image.Resampling.LANCZOS)
        buffer = BytesIO()
        image.save(buffer, "JPEG", quality=82)
    return "data:image/jpeg;base64," + base64.b64encode(buffer.getvalue()).decode("ascii")


def score(actual, predicted):
    return {"correct": sum(a == p for a, p in zip(actual, predicted)), "total": len(actual)}


def train_model(
    processed=Path("data/processed/kaggle"),
    models=Path("models"),
    dashboard=Path("data/processed/kaggle/dashboard.html"),
):
    with (processed / "scholarships.csv").open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    train_rows, test_rows = split_groups(rows, lambda row: " ".join(tokens(row["title"])))
    text_model = train_text(train_rows)
    vocabulary = set(text_model["vocabulary"])
    text_predictions = [
        classify_text(text_model, tokens(document(row)), vocabulary) for row in test_rows
    ]

    image_folder = processed / "document_images"
    regions = load_image_regions(image_folder)
    train_regions, test_regions = split_groups(regions, lambda region: region["image_id"])
    image_model = [{key: row[key] for key in ("label", "features")} for row in train_regions]
    image_predictions = [classify_image(row["features"], image_model) for row in test_regions]
    image_pages = {}
    for region, prediction in zip(test_regions, image_predictions):
        image_id = region["image_id"]
        if image_id not in image_pages:
            path = image_folder / "images" / f"{image_id}.png"
            with Image.open(path) as image:
                width, height = image.size
            image_pages[image_id] = {
                "id": image_id, "src": image_preview(path), "width": width, "height": height,
                "regions": [],
            }
        image_pages[image_id]["regions"].append({
            "bbox": region["bbox"], "actual": region["label"], "predicted": prediction,
        })

    metrics = {
        "text": score([row["category"] for row in test_rows], text_predictions),
        "images": score([row["label"] for row in test_regions], image_predictions),
        "training_listings": len(train_rows),
        "training_regions": len(train_regions),
        "training_documents": len({row["image_id"] for row in train_regions}),
        "held_out_documents": len(image_pages),
    }
    payload = {
        "metrics": metrics,
        "text_model": text_model,
        "scholarships": rows,
        "documents": list(image_pages.values()),
    }
    models.mkdir(parents=True, exist_ok=True)
    for name, data in (("scholarship_text", text_model), ("document_regions", image_model),
                       ("kaggle_metrics", metrics)):
        (models / f"{name}.json").write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    template = Path(__file__).resolve().parents[1] / "interface" / "dashboard.html"
    dashboard.parent.mkdir(parents=True, exist_ok=True)
    dashboard.write_text(
        template.read_text(encoding="utf-8").replace(
            "__DASHBOARD_DATA__", json.dumps(payload, ensure_ascii=True).replace("<", r"\u003c"), 1
        ),
        encoding="utf-8",
    )
    print(json.dumps(metrics, indent=2))
    print(f"Offline dashboard: {dashboard}")


if __name__ == "__main__":
    train_model()
