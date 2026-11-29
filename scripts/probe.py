import argparse
import csv
import json
from pathlib import Path
from statistics import mean, median, quantiles
from time import perf_counter
from uuid import uuid4

import cv2

from ai.detector import YoloDetector, annotate
from backend.temporal import TrackState


def main():
    parser = argparse.ArgumentParser(description="Mesurer l’inférence et annoter une vidéo locale.")
    parser.add_argument("source", type=Path)
    parser.add_argument("--model", type=Path, default=Path("models/helmet-small.pt"))
    parser.add_argument("--rider-model", type=Path, default=Path("models/rider-nano.pt"))
    parser.add_argument("--head-only", action="store_true")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--stride", type=int, default=3)
    parser.add_argument("--threshold", type=float, default=0.45)
    parser.add_argument("--confirm", type=int, default=3)
    parser.add_argument("--max-frames", type=int, default=100)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--output", type=Path, default=Path("outputs/probe.mp4"))
    args = parser.parse_args()
    if min(args.stride, args.max_frames, args.threads) < 1 or args.confirm < 2 or not 0.10 <= args.threshold <= 1:
        parser.error("Vérifiez stride, max-frames, threads, confirm et threshold.")
    if not args.source.is_file() or not args.model.is_file():
        parser.error("Pointez vers une vidéo et un modèle local.")
    if args.source.resolve() == args.output.resolve():
        parser.error("Le chemin de sortie doit être différent de la source.")
    rider_model = None if args.head_only else args.rider_model
    if rider_model is not None and not rider_model.is_file():
        parser.error("Téléchargez d’abord le modèle COCO ou utilisez --head-only.")
    detector = YoloDetector(args.model, args.device, args.imgsz, args.threads, rider_model)
    capture = cv2.VideoCapture(str(args.source))
    writer = None
    elapsed_ms = []
    alerts = []
    origin = perf_counter()
    tracks = TrackState(str(uuid4()), args.threshold, args.confirm)
    try:
        success, image = capture.read()
        if not success:
            parser.error("OpenCV ne parvient pas à lire la vidéo.")
        fps = capture.get(cv2.CAP_PROP_FPS) or 25
        height, width = image.shape[:2]
        args.output.parent.mkdir(parents=True, exist_ok=True)
        writer = cv2.VideoWriter(str(args.output), cv2.VideoWriter_fourcc(*"mp4v"),
                                 fps / args.stride, (width, height))
        if not writer.isOpened():
            parser.error("OpenCV n’a pas pu créer la vidéo de sortie.")
        with args.output.with_suffix(".csv").open("w", encoding="utf-8", newline="") as output:
            results = csv.writer(output)
            results.writerow(["frame", "class", "x1", "y1", "x2", "y2", "confidence"])
            for index in range(args.max_frames):
                if not success:
                    break
                before = perf_counter()
                detections = detector.infer(image)
                latest = perf_counter()
                elapsed_ms.append((latest - before) * 1000)
                for detection in detections:
                    if detection.helmet_status.value != "unknown" and detection.confidence >= args.threshold:
                        results.writerow([index * args.stride, detection.helmet_status.value,
                                          *detection.xyxy, f"{detection.confidence:.4f}"])
                    status, event = tracks.observe(detection, index + 1, latest, index * args.stride * 1000 / fps)
                    if event is not None:
                        alerts.append(event)
                    annotate(image, detection, status)
                writer.write(image)
                for _ in range(args.stride - 1):
                    if not capture.grab():
                        break
                success, image = capture.read()
    finally:
        capture.release()
        if writer is not None:
            writer.release()
    run_ms = (perf_counter() - origin) * 1000
    warm = elapsed_ms[1:] or elapsed_ms
    report = {
        "model": str(args.model), "rider_model": str(rider_model) if rider_model else None,
        "source": str(args.source), "device": args.device,
        "classes": detector.model.names, "source_size": [width, height], "source_fps": fps,
        "imgsz": args.imgsz, "stride": args.stride, "threshold": args.threshold,
        "confirm_frames": args.confirm, "threads": args.threads,
        "frames_processed": len(elapsed_ms), "inference_ms_first": round(elapsed_ms[0], 1),
        "inference_ms_p50_warm": round(median(warm), 1),
        "inference_ms_p95_warm": round(quantiles(warm, n=100, method="inclusive")[94], 1) if len(warm) > 1 else None,
        "inference_fps_warm": round(1000 / mean(warm), 2),
        "offline_total_fps": round(len(elapsed_ms) * 1000 / run_ms, 2),
        "tracks": tracks.counts(), "alerts": alerts,
    }
    evidence = json.dumps(report, ensure_ascii=False, indent=2)
    args.output.with_suffix(".json").write_text(evidence + "\n", encoding="utf-8")
    print(evidence)


if __name__ == "__main__":
    main()
