import cv2
import torch
import json
import time
import numpy as np

from pathlib import Path
from collections import Counter
from ultralytics import YOLO

torch.backends.nnpack.set_flags(False)
torch.set_num_threads(4)
cv2.setNumThreads(2)

MODEL = "models/custom/helmetguard-v4-baseline.pt"
OUT = Path("outputs/evaluation/v4")

OUT.mkdir(parents=True, exist_ok=True)
(OUT / "videos").mkdir(exist_ok=True)

model = YOLO(MODEL)

print("Classes:", model.names)

# ====================================
# PHASE 1: CPU BENCHMARK
# ====================================

print("\n===== CPU BENCHMARK =====")

frames = []

for video in sorted(Path("samples/holdout").glob("*.mp4")):

    cap = cv2.VideoCapture(str(video))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    if total > 0:
        for index in np.linspace(
            0, total - 1, 10, dtype=int
        ):
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(index))

            ok, frame = cap.read()

            if ok:
                frames.append(frame)

    cap.release()

assert frames, "No benchmark frames found"

benchmark = []

for size in (416, 512, 640):

    print(f"\n===== RESOLUTION {size} =====", flush=True)

    for _ in range(3):
        model.predict(
            frames[0],
            imgsz=size,
            conf=0.25,
            device="cpu",
            verbose=False
        )

    times = []
    counts = Counter()

    for frame in frames:

        start = time.perf_counter()

        result = model.predict(
            frame,
            imgsz=size,
            conf=0.25,
            device="cpu",
            verbose=False
        )[0]

        times.append(time.perf_counter() - start)

        counts.update(
            model.names[int(c)]
            for c in result.boxes.cls.cpu().tolist()
        )

    report = {
        "resolution": size,
        "frames": len(frames),
        "mean_ms": round(np.mean(times)*1000, 2),
        "p95_ms": round(np.percentile(times, 95)*1000, 2),
        "fps": round(len(times)/sum(times), 2),
        "detections": dict(counts)
    }

    benchmark.append(report)

    print(json.dumps(report, indent=2), flush=True)

(OUT / "cpu-benchmark.json").write_text(
    json.dumps(benchmark, indent=2)
)

del frames

# ====================================
# PHASE 2: VIDEO EVALUATION
# ====================================

print("\n===== VIDEO EVALUATION =====")

sources = [
    Path("samples/demo-casque.mp4"),
    Path("samples/demo-sans-casque.mp4")
]

sources += sorted(Path("samples/holdout").glob("*.mp4"))

IMGSZ = 640
STRIDE = 5
CONF = 0.35

summary = []

for source in sources:

    if not source.exists():
        print("Missing:", source)
        continue

    print(f"\n===== {source.name} =====", flush=True)

    cap = cv2.VideoCapture(str(source))

    fps = cap.get(cv2.CAP_PROP_FPS)
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    if not cap.isOpened() or fps <= 0 or min(w, h) <= 0:
        cap.release()
        print("Invalid video")
        continue

    scale = min(1, 1280/max(w,h))

    W = max(2, int(w*scale)//2*2)
    H = max(2, int(h*scale)//2*2)

    destination = OUT / "videos" / f"{source.stem}-v4.mp4"

    writer = cv2.VideoWriter(
        str(destination),
        cv2.VideoWriter_fourcc(*"mp4v"),
        fps/STRIDE,
        (W,H)
    )

    if not writer.isOpened():
        cap.release()
        raise RuntimeError("Cannot create output video")

    processed = 0
    index = 0

    counts = Counter()
    presence = Counter()

    start = time.perf_counter()

    while True:

        ok, frame = cap.read()

        if not ok:
            break

        index += 1

        if (index-1) % STRIDE:
            continue

        result = model.predict(
            frame,
            imgsz=IMGSZ,
            conf=CONF,
            device="cpu",
            verbose=False
        )[0]

        detected = [
            model.names[int(c)]
            for c in result.boxes.cls.cpu().tolist()
        ]

        counts.update(detected)
        presence.update(set(detected))

        annotated = result.plot()
        annotated = cv2.resize(annotated, (W,H))

        writer.write(annotated)

        processed += 1

        if processed % 50 == 0:
            print("Processed:", processed, flush=True)

    elapsed = time.perf_counter() - start

    cap.release()
    writer.release()

    report = {
        "video": source.name,
        "processed_frames": processed,
        "processing_fps": round(processed/elapsed, 2),
        "detections": dict(counts),
        "frames_with_class": dict(presence),
        "output": str(destination)
    }

    summary.append(report)

    (OUT / "video-summary.json").write_text(
        json.dumps(summary, indent=2)
    )

    print(json.dumps(report, indent=2), flush=True)

print("\n===== V4 EVALUATION COMPLETE =====")
