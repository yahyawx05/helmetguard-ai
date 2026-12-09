import argparse
import cv2
import json
import time
import hashlib

from pathlib import Path
from uuid import uuid4

from ai.v4 import V4Detector
from ai.v4_context import V4ContextDetector
from ai.detector import annotate
from backend.temporal import TrackState

parser = argparse.ArgumentParser()

parser.add_argument("--weights", required=True)
parser.add_argument("--name", required=True)
parser.add_argument("--fresh", action="store_true")

args = parser.parse_args()

OUT = Path("outputs/evaluation/final") / args.name
OUT.mkdir(parents=True, exist_ok=False)

weights = Path(args.weights)

assert weights.is_file(), "Model weights missing"

cv2.setNumThreads(2)

if args.fresh:
    videos = sorted(
        Path("samples/final-test").glob("*.mp4")
    )
else:
    videos = [
        Path("samples/demo-casque.mp4"),
        Path("samples/demo-sans-casque.mp4")
    ]
    videos += sorted(
        Path("samples/holdout").glob("*.mp4")
    )

assert videos, "No evaluation videos"

STRIDE = 5
THRESHOLD = 0.45
CONFIRM = 3
IMGSZ = 640

engines = {
    "person_context": V4Detector,
    "head_context": V4ContextDetector
}

reports = []

for engine_name, factory in engines.items():

    for video in videos:

        if not video.exists():
            continue

        print(
            f"\n===== {engine_name} | {video.name} =====",
            flush=True
        )

        detector = factory(
            weights,
            "cpu",
            IMGSZ,
            4,
            Path("models/rider-nano.pt")
        )

        tracks = TrackState(
            str(uuid4()),
            THRESHOLD,
            CONFIRM,
            allow_alerts=True
        )

        cap = cv2.VideoCapture(str(video))
        fps = cap.get(cv2.CAP_PROP_FPS)

        if not cap.isOpened() or fps <= 0:
            cap.release()
            raise RuntimeError(f"Invalid video: {video}")

        folder = OUT / engine_name / video.stem
        folder.mkdir(parents=True)

        events = []
        index = 0
        processed = 0

        start = time.perf_counter()

        while True:

            ok, image = cap.read()

            if not ok:
                break

            index += 1

            if (index - 1) % STRIDE:
                continue

            processed += 1

            detections = detector.infer(image)

            now = time.perf_counter()
            source_ms = (index - 1) * 1000 / fps

            new_events = []

            for detection in detections:

                status, event = tracks.observe(
                    detection,
                    processed,
                    now,
                    source_ms
                )

                annotate(image, detection, status)

                if event is not None:
                    new_events.append(event)

            for event in new_events:

                events.append(event)

                cv2.imwrite(
                    str(folder / f"alert-{len(events):03d}.jpg"),
                    image
                )

            if processed % 50 == 0:
                print("Frames:", processed, flush=True)

        elapsed = time.perf_counter() - start

        cap.release()

        counts = tracks.counts()

        known = (
            counts.get("helmet", 0)
            + counts.get("no_helmet", 0)
        )

        total = counts.get("total", 0)

        report = {
            "engine": engine_name,
            "model": weights.name,
            "video": video.name,
            "frames": processed,
            "fps": round(processed / elapsed, 2),
            "coverage_pct": round(
                100 * known / max(total, 1), 2
            ),
            "stats": counts,
            "events": len(events)
        }

        (folder / "events.json").write_text(
            json.dumps(events, indent=2)
        )

        reports.append(report)

        (OUT / "summary.json").write_text(
            json.dumps(reports, indent=2)
        )

        print(json.dumps(report, indent=2))

metadata = {
    "model": str(weights),
    "sha256": hashlib.sha256(
        weights.read_bytes()
    ).hexdigest(),
    "resolution": IMGSZ,
    "stride": STRIDE,
    "threshold": THRESHOLD,
    "confirmation_frames": CONFIRM
}

(OUT / "metadata.json").write_text(
    json.dumps(metadata, indent=2)
)

print("\n===== FINAL EVALUATION COMPLETE =====")
