import json
import math
import shutil
import hashlib

from pathlib import Path
from collections import Counter, defaultdict
from PIL import Image

ROOT = Path(
    "datasets/raw/EdgeVision Dataset/EdgeVision-Dataset"
)

OUT = Path("datasets/processed/edgevision-clean")
AUDIT = Path("outputs/training/audit")

CLASSES = {
    0: "BikeWithRider",
    1: "NoHelmet",
    2: "Helmet"
}

if OUT.exists():
    raise SystemExit(
        "Clean dataset already exists. Preserve it before rerunning."
    )

for folder in ("images", "labels"):
    (OUT / folder).mkdir(parents=True)

AUDIT.mkdir(parents=True, exist_ok=True)

images = sorted((ROOT / "images").glob("*.jpg"))

counts = Counter()
hashes = defaultdict(list)
rejected = []
accepted = []
adjusted = 0

for image in images:

    label = ROOT / "labels/yolo" / f"{image.stem}.txt"

    cleaned = []
    errors = []
    local_adjusted = 0

    try:
        with Image.open(image) as img:
            img.load()

        lines = label.read_text().splitlines()

        for number, line in enumerate(lines, 1):

            if not line.strip():
                continue

            try:
                values = line.split()

                if len(values) != 5:
                    raise ValueError("Invalid number of values")

                cls = int(values[0])
                x, y, w, h = map(float, values[1:])

                if cls not in CLASSES:
                    raise ValueError("Invalid class")

                if not all(map(math.isfinite, (x, y, w, h))):
                    raise ValueError("Non-finite coordinates")

                if w <= 0 or h <= 0:
                    raise ValueError("Invalid dimensions")

                x1 = x - w / 2
                y1 = y - h / 2
                x2 = x + w / 2
                y2 = y + h / 2

                overflow = max(
                    0, -x1, -y1, x2 - 1, y2 - 1
                )

                if overflow > 0.001:
                    raise ValueError(
                        f"Box outside image: {overflow:.6f}"
                    )

                if overflow > 0:
                    local_adjusted += 1

                x1 = max(0, x1)
                y1 = max(0, y1)
                x2 = min(1, x2)
                y2 = min(1, y2)

                if x2 <= x1 or y2 <= y1:
                    raise ValueError("Empty bounding box")

                cleaned.append((
                    cls,
                    (x1 + x2) / 2,
                    (y1 + y2) / 2,
                    x2 - x1,
                    y2 - y1
                ))

            except ValueError as error:
                errors.append({
                    "line": number,
                    "reason": str(error)
                })

    except Exception as error:
        errors.append({"reason": str(error)})

    if errors or not cleaned:

        rejected.append({
            "image": image.name,
            "errors": errors or [{"reason": "Empty annotation"}]
        })

        continue

    shutil.copy2(image, OUT / "images" / image.name)

    destination = OUT / "labels" / f"{image.stem}.txt"

    destination.write_text(
        "\n".join(
            f"{c} {x:.8f} {y:.8f} {w:.8f} {h:.8f}"
            for c, x, y, w, h in cleaned
        ) + "\n"
    )

    counts.update(row[0] for row in cleaned)
    adjusted += local_adjusted

    digest = hashlib.sha256(image.read_bytes()).hexdigest()

    hashes[digest].append(image.name)
    accepted.append(image.name)

    if len(accepted) % 200 == 0:
        print("Accepted:", len(accepted), flush=True)

duplicates = [
    group for group in hashes.values()
    if len(group) > 1
]

report = {
    "original_images": len(images),
    "accepted_images": len(accepted),
    "quarantined_images": len(rejected),
    "minor_box_adjustments": adjusted,
    "valid_boxes": sum(counts.values()),
    "boxes_per_class": {
        CLASSES[k]: v for k, v in sorted(counts.items())
    },
    "exact_duplicate_groups": len(duplicates)
}

(OUT / "classes.txt").write_text(
    "\n".join(CLASSES.values()) + "\n"
)

for filename in ("README.txt", "LICENSE.txt"):
    shutil.copy2(ROOT / filename, OUT / filename)

for filename, data in (
    ("cleaning-report.json", report),
    ("quarantined.json", rejected),
    ("duplicate-groups.json", duplicates),
    ("image-hashes.json", dict(hashes)),
    ("accepted-images.json", accepted)
):
    (AUDIT / filename).write_text(
        json.dumps(data, indent=2)
    )

print(json.dumps(report, indent=2))

print("\n===== CLEANING COMPLETE =====")
