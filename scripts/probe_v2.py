import cv2
import csv
import json
import torch

from pathlib import Path
from collections import Counter
from statistics import median
from time import perf_counter
from ultralytics import YOLO

torch.backends.nnpack.set_flags(False)
torch.set_num_threads(4)
cv2.setNumThreads(1)

MODEL = "models/candidates/helmet-compliance.onnx"
STRIDE = 5
THRESHOLD = 0.25

model = YOLO(MODEL, task="detect")

print("CLASSES:", model.names)

root = Path("outputs/evaluation/v2/full")
root.mkdir(parents=True, exist_ok=True)

videos = sorted(
    Path("samples/unseen/normalized").glob("*.mp4")
)

videos += [
    Path("samples/demo-casque.mp4"),
    Path("samples/demo-sans-casque.mp4")
]

for video in videos:

    print(f"\n===== {video.name} =====")

    cap = cv2.VideoCapture(str(video))

    if not cap.isOpened():
        raise RuntimeError(f"Cannot open {video}")

    fps = cap.get(cv2.CAP_PROP_FPS)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    if fps <= 0:
        cap.release()
        raise RuntimeError("Invalid FPS")

    writer = cv2.VideoWriter(
        str(root / f"{video.stem}.mp4"),
        cv2.VideoWriter_fourcc(*"mp4v"),
        fps / STRIDE,
        (width, height)
    )

    if not writer.isOpened():
        cap.release()
        raise RuntimeError("Cannot create output video")

    rows = []
    latencies = []
    detected_frames = Counter()
    detections = Counter()

    frame_no = -1
    processed = 0
    start = perf_counter()

    try:
        while True:

            ok, frame = cap.read()

            if not ok:
                break

            frame_no += 1

            if frame_no % STRIDE:
                continue

            t0 = perf_counter()

            result = model.predict(
                frame,
                imgsz=768,
                conf=THRESHOLD,
                classes=[0, 1, 3],
                device="cpu",
                verbose=False
            )[0]

            latencies.append(
                (perf_counter() - t0) * 1000
            )

            labels = set()

            for box in result.boxes:

                label = result.names[int(box.cls.item())]
                confidence = float(box.conf.item())

                coords = [
                    round(x)
                    for x in box.xyxy[0].tolist()
                ]

                rows.append([
                    frame_no,
                    round(frame_no / fps * 1000),
                    label,
                    round(confidence, 4),
                    *coords
                ])

                labels.add(label)
                detections[label] += 1

            detected_frames.update(labels)

            writer.write(result.plot())

            processed += 1

            if processed % 50 == 0:
                print("Processed:", processed, flush=True)

    finally:
        cap.release()
        writer.release()

    elapsed = perf_counter() - start

    if not processed:
        raise RuntimeError(f"No frames: {video}")

    report = {
        "video": video.name,
        "model": MODEL,
        "imgsz": 768,
        "stride": STRIDE,
        "threshold": THRESHOLD,
        "frames_processed": processed,
        "source_fps": fps,
        "required_fps": round(fps / STRIDE, 2),
        "offline_fps": round(processed / elapsed, 2),
        "median_latency_ms": round(
            median(latencies[1:] or latencies), 2
        ),
        "frames_with_detection": {
            c: detected_frames[c]
            for c in ("Rider", "Helmet", "NoHelmet")
        },
        "raw_detections": {
            c: detections[c]
            for c in ("Rider", "Helmet", "NoHelmet")
        }
    }

    with (root / f"{video.stem}.csv").open(
        "w", newline=""
    ) as f:

        writer_csv = csv.writer(f)

        writer_csv.writerow([
            "frame", "source_ms", "class",
            "confidence", "x1", "y1", "x2", "y2"
        ])

        writer_csv.writerows(rows)

    (root / f"{video.stem}.json").write_text(
        json.dumps(report, indent=2)
    )

    print(json.dumps(report, indent=2))

print("\n===== V2 FULL BENCHMARK COMPLETE =====")
