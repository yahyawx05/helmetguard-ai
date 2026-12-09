import cv2
import json
import numpy as np

from pathlib import Path
from collections import defaultdict

ROOT = Path("datasets/processed/edgevision-clean/images")
OUT = Path("outputs/training/audit/duplicates")

OUT.mkdir(parents=True, exist_ok=True)

images = sorted(ROOT.glob("*.jpg"))

assert images, "No dataset images found"

def phash(path):
    image = cv2.imread(
        str(path),
        cv2.IMREAD_GRAYSCALE |
        cv2.IMREAD_IGNORE_ORIENTATION
    )

    if image is None:
        raise RuntimeError(f"Invalid image: {path}")

    image = cv2.resize(
        image, (32, 32),
        interpolation=cv2.INTER_AREA
    )

    dct = cv2.dct(image.astype(np.float32))

    values = dct[:8, :8].flatten()[1:]
    median = np.median(values)

    result = 0

    for bit in values > median:
        result = (result << 1) | int(bit)

    return result

hashes = []

for i, path in enumerate(images, 1):

    hashes.append(phash(path))

    if i % 250 == 0:
        print("Hashed:", i, flush=True)

parents = list(range(len(images)))

def find(i):
    while parents[i] != i:
        parents[i] = parents[parents[i]]
        i = parents[i]

    return i

def union(a, b):
    parents[find(b)] = find(a)

pairs = []

for i in range(len(images)):

    for j in range(i + 1, len(images)):

        distance = (hashes[i] ^ hashes[j]).bit_count()

        if distance <= 6:

            union(i, j)

            pairs.append({
                "image_a": images[i].name,
                "image_b": images[j].name,
                "distance": distance
            })

groups = defaultdict(list)

for i, path in enumerate(images):
    groups[find(i)].append(path.name)

duplicates = [
    group for group in groups.values()
    if len(group) > 1
]

duplicates.sort(key=len, reverse=True)

report = {
    "total_images": len(images),
    "phash_distance_threshold": 6,
    "similar_pairs": len(pairs),
    "similar_groups": len(duplicates),
    "images_in_similar_groups": sum(
        len(group) for group in duplicates
    ),
    "largest_group": max(
        map(len, duplicates), default=0
    )
}

for filename, content in (
    ("report.json", report),
    ("pairs.json", pairs),
    ("groups.json", duplicates)
):
    (OUT / filename).write_text(
        json.dumps(content, indent=2)
    )

print(json.dumps(report, indent=2))

print("\n===== NEAR DUPLICATE CHECK COMPLETE =====")
