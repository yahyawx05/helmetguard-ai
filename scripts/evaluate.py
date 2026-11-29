import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

CLASSES = ("helmet", "no_helmet")


def load_boxes(path, frames):
    grouped = defaultdict(list)
    with path.open(encoding="utf-8-sig", newline="") as source:
        for row in csv.DictReader(source):
            frame, label = int(row["frame"]), row["class"]
            if frame in frames and label in CLASSES:
                box = tuple(float(row[key]) for key in ("x1", "y1", "x2", "y2"))
                if box[2] <= box[0] or box[3] <= box[1]:
                    raise ValueError(f"Boîte invalide : {path}, image {frame}.")
                grouped[(frame, label)].append(box)
    return grouped


def iou(a, b):
    intersection = max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(0, min(a[3], b[3]) - max(a[1], b[1]))
    area_a = (a[2] - a[0]) * (a[3] - a[1])
    area_b = (b[2] - b[0]) * (b[3] - b[1])
    return intersection / (area_a + area_b - intersection)


def score(frames, truth, predictions, threshold):
    report = {}
    for label in CLASSES:
        tp = fp = fn = 0
        for frame in frames:
            expected = truth[frame, label]
            actual = predictions[frame, label]
            pairs = sorted(((iou(a, b), i, j) for i, a in enumerate(expected) for j, b in enumerate(actual)), reverse=True)
            used_truth, used_predictions = set(), set()
            for overlap, i, j in pairs:
                if overlap >= threshold and i not in used_truth and j not in used_predictions:
                    used_truth.add(i)
                    used_predictions.add(j)
            matches = len(used_truth)
            tp += matches
            fp += len(actual) - matches
            fn += len(expected) - matches
        report[label] = {
            "tp": tp, "fp": fp, "fn": fn, "support": tp + fn,
            "precision": tp / (tp + fp) if tp + fp else None,
            "recall": tp / (tp + fn) if tp + fn else None,
            "f1": 2 * tp / (2 * tp + fp + fn) if tp + fp + fn else None,
        }
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Évaluer les boîtes par classe à un seuil IoU fixe.")
    parser.add_argument("annotations", type=Path)
    parser.add_argument("predictions", type=Path)
    parser.add_argument("--frames", type=Path, required=True, help="Numéros d’images évaluées, séparés par des espaces ou des sauts de ligne.")
    parser.add_argument("--iou", type=float, default=0.5)
    args = parser.parse_args()
    frames = {int(index) for index in args.frames.read_text(encoding="utf-8-sig").split()}
    if not frames or min(frames) < 0 or not 0 < args.iou <= 1:
        parser.error("Fournissez au moins une image et un seuil IoU entre 0 (exclu) et 1.")
    truth = load_boxes(args.annotations, frames)
    predictions = load_boxes(args.predictions, frames)
    print(json.dumps({"evaluated_frames": len(frames), "iou": args.iou,
                      "classes": score(frames, truth, predictions, args.iou)}, indent=2))
