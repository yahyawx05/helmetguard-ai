import argparse
import cv2
import json
import torch

from pathlib import Path
from collections import Counter, defaultdict
from time import perf_counter
from uuid import uuid4
from ultralytics import YOLO

from ai.detector import (
    YoloDetector,
    Detection,
    HelmetStatus,
    head_distance,
    annotate
)
from backend.temporal import TrackState

parser = argparse.ArgumentParser()
parser.add_argument("video", type=Path)
parser.add_argument("--output", type=Path, required=True)
parser.add_argument("--stride", type=int, default=5)
args = parser.parse_args()

if args.stride < 1:
    parser.error("Invalid stride")

if args.video.resolve() == args.output.resolve():
    parser.error("Output must differ from source")

args.output.parent.mkdir(parents=True, exist_ok=True)

torch.backends.nnpack.set_flags(False)
torch.set_num_threads(4)
cv2.setNumThreads(1)

v1 = YoloDetector(
    "models/helmet-small.pt",
    "cpu",
    416,
    4,
    "models/rider-nano.pt"
)

v2 = YOLO(
    "models/candidates/helmet-compliance.onnx",
    task="detect"
)

tracks = TrackState(str(uuid4()), 0.45, 2)

THRESHOLDS = {
    "Helmet": 0.45,
    "NoHelmet": 0.70
}

LABELS = {
    "Helmet": HelmetStatus.HELMET,
    "NoHelmet": HelmetStatus.NO_HELMET
}

cap = cv2.VideoCapture(str(args.video))

if not cap.isOpened():
    raise RuntimeError("Cannot open source video")

fps = cap.get(cv2.CAP_PROP_FPS)
width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

if fps <= 0:
    cap.release()
    raise RuntimeError("Invalid source FPS")

writer = cv2.VideoWriter(
    str(args.output),
    cv2.VideoWriter_fourcc(*"mp4v"),
    fps / args.stride,
    (width, height)
)

if not writer.isOpened():
    cap.release()
    raise RuntimeError("Cannot create output")

counts = Counter()
events = []

frame_no = -1
processed = 0
start = perf_counter()

try:
    while True:

        ok, frame = cap.read()

        if not ok:
            break

        frame_no += 1

        if frame_no % args.stride:
            continue

        processed += 1

        people = [
            p for p in v1.infer(frame)
            if p.xyxy[2] > p.xyxy[0]
            and p.xyxy[3] > p.xyxy[1]
        ]

        result = v2.predict(
            frame,
            imgsz=768,
            conf=0.25,
            classes=[0, 1, 3],
            device="cpu",
            verbose=False
        )[0]

        heads = []

        for box in result.boxes:

            label = result.names[int(box.cls.item())]
            confidence = float(box.conf.item())

            if label not in THRESHOLDS:
                continue

            if confidence < THRESHOLDS[label]:
                continue

            coords = tuple(
                round(x)
                for x in box.xyxy[0].tolist()
            )

            heads.append(
                Detection(
                    None,
                    coords,
                    LABELS[label],
                    confidence
                )
            )

        matches = defaultdict(list)
        unmatched = []

        for head in heads:

            choices = []

            for i, person in enumerate(people):

                distance = head_distance(
                    person.xyxy,
                    head.xyxy
                )

                if distance is not None:
                    choices.append((distance, i))

            choices.sort()

            unique = (
                len(choices) == 1
                or (
                    len(choices) > 1
                    and choices[1][0] -
                        choices[0][0] >= 0.12
                )
            )

            if unique:
                matches[choices[0][1]].append(head)
            else:
                unmatched.append(head)

        annotated = frame.copy()

        for i, person in enumerate(people):

            status = person.helmet_status
            confidence = person.confidence

            if confidence < 0.45:
                status = HelmetStatus.UNKNOWN

            candidates = matches[i]

            labels = {
                h.helmet_status
                for h in candidates
            }

            if len(labels) > 1:

                status = HelmetStatus.UNKNOWN
                counts["conflict"] += 1

            elif len(labels) == 1:

                best = max(
                    candidates,
                    key=lambda h: h.confidence
                )

                if status == HelmetStatus.UNKNOWN:

                    status = best.helmet_status
                    confidence = best.confidence
                    counts["v2_recovery"] += 1

                elif status == best.helmet_status:

                    counts["agreement"] += 1

                else:

                    status = HelmetStatus.UNKNOWN
                    counts["conflict"] += 1

            else:
                counts["v1_only"] += 1

            detection = Detection(
                person.track_id,
                person.xyxy,
                status,
                confidence
            )

            confirmed, event = tracks.observe(
                detection,
                processed,
                perf_counter(),
                frame_no / fps * 1000
            )

            annotate(
                annotated,
                detection,
                confirmed
            )

            if event:
                events.append(event)

        for head in unmatched:

            counts["unverified_heads"] += 1

            x1, y1, x2, y2 = head.xyxy

            color = (255, 180, 0)

            label = (
                "CASQUE"
                if head.helmet_status ==
                    HelmetStatus.HELMET
                else "SANS CASQUE"
            )

            cv2.rectangle(
                annotated,
                (x1, y1),
                (x2, y2),
                color,
                2
            )

            cv2.putText(
                annotated,
                f"{label} - CONTEXTE NON VERIFIE",
                (max(0, x1), max(25, y1-8)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                color,
                2
            )

        writer.write(annotated)

        if processed % 25 == 0:
            print(
                "Processed:", processed,
                "Alerts:", len(events),
                flush=True
            )

finally:
    cap.release()
    writer.release()

elapsed = perf_counter() - start

report = {
    "video": str(args.video),
    "frames_processed": processed,
    "offline_fps": round(processed / elapsed, 2),
    "required_fps": round(fps / args.stride, 2),
    "fusion": dict(counts),
    "tracks": tracks.counts(),
    "alerts": events
}

args.output.with_suffix(".json").write_text(
    json.dumps(report, indent=2)
)

print(json.dumps(report, indent=2))
print("===== HYBRID TEST COMPLETE =====")
