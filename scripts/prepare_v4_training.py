import cv2
import json
import random
import shutil
from pathlib import Path
from collections import defaultdict, Counter

root = Path("datasets/processed/edgevision-clean")
out = Path("datasets/processed/edgevision-v4-baseline")

exclude = {
    "Image_00460",
    "Image_02122",
    "Image_01782"
}

images = [
    p for p in sorted((root / "images").glob("*.jpg"))
    if p.stem not in exclude
]

assert images, "Dataset missing"
assert not out.exists(), "Output already exists"

similar = json.loads(
    Path(
        "outputs/training/audit/duplicates/groups.json"
    ).read_text()
)

parents = {p.name: p.name for p in images}

def find(x):
    while parents[x] != x:
        parents[x] = parents[parents[x]]
        x = parents[x]
    return x

def union(a, b):
    parents[find(b)] = find(a)

# Group neighboring image IDs.
blocks = defaultdict(list)

for p in images:
    block = (int(p.stem.split("_")[-1]) - 1) // 50
    blocks[block].append(p.name)

for group in list(blocks.values()) + similar:
    group = [n for n in group if n in parents]

    for name in group[1:]:
        union(group[0], name)

groups = defaultdict(list)

for p in images:
    groups[find(p.name)].append(p)

targets = {
    "train": len(images) * 0.70,
    "val": len(images) * 0.15,
    "test": len(images) * 0.15
}

items = list(groups.values())
random.Random(42).shuffle(items)
items.sort(key=len, reverse=True)

splits = {k: [] for k in targets}

for group in items:
    split = max(
        targets,
        key=lambda k: targets[k] - len(splits[k])
    )
    splits[split].extend(group)

assert all(splits.values()), "Empty dataset split"

report = {}

for split, files in splits.items():

    (out / "images" / split).mkdir(parents=True)
    (out / "labels" / split).mkdir(parents=True)

    counts = Counter()

    for i, path in enumerate(files, 1):

        image = cv2.imread(
            str(path),
            cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION
        )

        if image is None:
            raise RuntimeError(path)

        h, w = image.shape[:2]
        scale = min(1, 1280 / max(h, w))

        if scale < 1:
            image = cv2.resize(
                image, None, fx=scale, fy=scale,
                interpolation=cv2.INTER_AREA
            )

        if not cv2.imwrite(
            str(out / "images" / split / path.name),
            image,
            [cv2.IMWRITE_JPEG_QUALITY, 90]
        ):
            raise RuntimeError(path)

        label = root / "labels" / f"{path.stem}.txt"

        shutil.copy2(
            label,
            out / "labels" / split / label.name
        )

        for line in label.read_text().splitlines():
            if line.strip():
                counts[int(line.split()[0])] += 1

        if i % 200 == 0:
            print(split, i, "/", len(files), flush=True)

    report[split] = {
        "images": len(files),
        "boxes": dict(counts)
    }

(out / "data.yaml").write_text(
    "path: /content/edgevision-v4-baseline\n"
    "train: images/train\n"
    "val: images/val\n"
    "test: images/test\n"
    "names:\n"
    "  0: BikeWithRider\n"
    "  1: NoHelmet\n"
    "  2: Helmet\n"
)

for name in ("README.txt", "LICENSE.txt"):
    shutil.copy2(root / name, out / name)

(out / "split-report.json").write_text(
    json.dumps(report, indent=2)
)

print(json.dumps(report, indent=2))
print("===== TRAINING DATASET READY =====")
