import csv
import json

from pathlib import Path
from collections import defaultdict, Counter
from ai.detector import head_distance

v1 = Path("outputs/evaluation/unseen/E")
v2 = Path("outputs/evaluation/v2/full")
out = Path("outputs/evaluation/v3/fusion")

out.mkdir(parents=True, exist_ok=True)

THRESHOLDS = {
    "Helmet": 0.45,
    "NoHelmet": 0.70
}

LABELS = {
    "Helmet": "helmet",
    "NoHelmet": "no_helmet"
}

def load(path):
    frames = defaultdict(list)

    with path.open() as f:
        for row in csv.DictReader(f):

            row["confidence"] = float(row["confidence"])

            row["box"] = tuple(
                float(row[k])
                for k in ("x1", "y1", "x2", "y2")
            )

            frames[int(row["frame"])].append(row)

    return frames


reports = []

for path in sorted(v2.glob("test-*.csv")):

    old = v1 / path.name

    if not old.exists():
        print("Missing V1:", old)
        continue

    a = load(old)
    b = load(path)

    counts = Counter()
    decisions = []

    for frame in sorted(set(a) | set(b)):

        people = [
            r for r in a[frame]
            if r["class"] in ("helmet", "no_helmet")
        ]

        heads = [
            r for r in b[frame]
            if r["class"] in THRESHOLDS
            and r["confidence"] >= THRESHOLDS[r["class"]]
        ]

        matches = defaultdict(list)

        for head in heads:

            candidates = []

            for i, person in enumerate(people):

                x1, y1, x2, y2 = person["box"]

                if x2 <= x1 or y2 <= y1:
                    continue

                distance = head_distance(
                    person["box"], head["box"]
                )

                if distance is not None:
                    candidates.append((distance, i))

            candidates.sort()

            unique = (
                len(candidates) == 1
                or (
                    len(candidates) >= 2
                    and candidates[1][0] -
                        candidates[0][0] >= 0.12
                )
            )

            if unique:
                matches[candidates[0][1]].append(head)

            else:
                counts["v2_only"] += 1

                decisions.append({
                    "frame": frame,
                    "decision": "context_unverified",
                    "class": LABELS[head["class"]],
                    "confidence": head["confidence"]
                })

        for i, person in enumerate(people):

            candidates = matches[i]

            labels = {
                LABELS[h["class"]]
                for h in candidates
            }

            if not labels:
                decision = "v1_only"

            elif labels == {person["class"]}:
                decision = "agreement"

            else:
                decision = "conflict"

            counts[decision] += 1

            decisions.append({
                "frame": frame,
                "decision": decision,
                "class": (
                    "unknown"
                    if decision == "conflict"
                    else person["class"]
                ),
                "confidence": person["confidence"]
            })

    report = {
        "video": path.stem,
        "agreement": counts["agreement"],
        "conflict": counts["conflict"],
        "v1_only": counts["v1_only"],
        "v2_only": counts["v2_only"]
    }

    reports.append(report)

    (out / f"{path.stem}-decisions.json").write_text(
        json.dumps(decisions, indent=2)
    )

    print(json.dumps(report, indent=2))

(out / "summary.json").write_text(
    json.dumps(reports, indent=2)
)

print("\n===== FUSION TEST COMPLETE =====")
