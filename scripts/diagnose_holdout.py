import cv2
import torch
import json

from pathlib import Path
from ultralytics import YOLO
from ai.detector import on_motorcycle

torch.backends.nnpack.set_flags(False)
torch.set_num_threads(4)
cv2.setNumThreads(1)

traffic = YOLO("models/rider-nano.pt")

specialized = YOLO(
    "models/candidates/helmet-compliance.onnx",
    task="detect"
)

out = Path("outputs/evaluation/holdout-diagnostic")
out.mkdir(parents=True, exist_ok=True)

videos = {
    "62-135732059.mp4": [
        0, 1, 3, 6, 7.716, 12, 18, 24
    ],
    "33397-397128345_medium.mp4": [
        0, 1, 2, 3, 4, 5
    ]
}

reports = []

for name, timestamps in videos.items():

    cap = cv2.VideoCapture(
        str(Path("samples/holdout") / name)
    )

    fps = cap.get(cv2.CAP_PROP_FPS)

    if not cap.isOpened() or fps <= 0:
        raise RuntimeError(name)

    for seconds in timestamps:

        index = round(seconds * fps)

        cap.set(cv2.CAP_PROP_POS_FRAMES, index)
        ok, frame = cap.read()

        if not ok:
            continue

        prefix = f"{Path(name).stem}-{index}"

        cv2.imwrite(
            str(out / f"{prefix}-original.jpg"),
            frame
        )

        report = {
            "video": name,
            "frame": index,
            "seconds": seconds
        }

        print(f"\n===== {name} | {seconds}s =====")

        for size in (416, 640):

            result = traffic.predict(
                frame,
                imgsz=size,
                conf=0.15,
                classes=[0, 1, 3],
                device="cpu",
                verbose=False
            )[0]

            detections = []

            for box in result.boxes:

                detections.append({
                    "class": result.names[int(box.cls.item())],
                    "confidence": round(float(box.conf.item()), 3),
                    "box": [
                        round(x)
                        for x in box.xyxy[0].tolist()
                    ]
                })

            people = [
                d for d in detections
                if d["class"] == "person"
            ]

            motos = [
                d for d in detections
                if d["class"] == "motorcycle"
            ]

            matched = [
                p for p in people
                if any(
                    on_motorcycle(p["box"], m["box"])
                    for m in motos
                )
            ]

            report[f"coco_{size}"] = {
                "people": len(people),
                "motorcycles": len(motos),
                "associated_riders": len(matched),
                "detections": detections
            }

            print(
                f"COCO {size}:",
                f"People={len(people)}",
                f"Motos={len(motos)}",
                f"Associated={len(matched)}"
            )

            cv2.imwrite(
                str(out / f"{prefix}-coco-{size}.jpg"),
                result.plot()
            )

        result = specialized.predict(
            frame,
            imgsz=768,
            conf=0.25,
            classes=[0, 1, 3],
            device="cpu",
            verbose=False
        )[0]

        detections = []

        for box in result.boxes:

            detections.append({
                "class": result.names[int(box.cls.item())],
                "confidence": round(float(box.conf.item()), 3),
                "box": [
                    round(x)
                    for x in box.xyxy[0].tolist()
                ]
            })

        report["specialized"] = detections

        print(
            "V2:",
            [(d["class"], d["confidence"])
             for d in detections]
        )

        cv2.imwrite(
            str(out / f"{prefix}-v2.jpg"),
            result.plot()
        )

        reports.append(report)

    cap.release()

(out / "diagnostic.json").write_text(
    json.dumps(reports, indent=2)
)

print("\n===== DIAGNOSTIC COMPLETE =====")
print("Frames tested:", len(reports))
