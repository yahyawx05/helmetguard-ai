import cv2
import torch
from pathlib import Path
from ultralytics import YOLO
from ai.detector import head_distance

torch.backends.nnpack.set_flags(False)
torch.set_num_threads(4)

rider = YOLO("models/rider-nano.pt")
helmet = YOLO("models/helmet-small.pt")

root = Path("outputs/evaluation/v2/calibration/review")
out = Path("outputs/evaluation/v3/roi")

out.mkdir(parents=True, exist_ok=True)

patterns = [
    "test-multiple-*-original.jpg",
    "demo-sans-casque-*-original.jpg",
    "test-14014214-*-original.jpg"
]

for pattern in patterns:
    for path in sorted(root.glob(pattern)):

        image = cv2.imread(str(path))

        if image is None:
            continue

        h, w = image.shape[:2]
        annotated = image.copy()

        people = rider.predict(
            image,
            imgsz=640,
            conf=0.35,
            classes=[0],
            device="cpu",
            verbose=False
        )[0]

        print(f"\n===== {path.name} =====")
        print("Persons:", len(people.boxes))

        for i, box in enumerate(people.boxes, 1):

            x1, y1, x2, y2 = map(
                int, box.xyxy[0].tolist()
            )

            bw = x2 - x1
            bh = y2 - y1

            if bw <= 0 or bh <= 0:
                continue

            a = max(0, x1 - int(bw * 0.15))
            b = max(0, y1 - int(bh * 0.10))
            c = min(w, x2 + int(bw * 0.15))
            d = min(h, y1 + int(bh * 0.65))

            crop = image[b:d, a:c]

            if crop.size == 0:
                continue

            result = helmet.predict(
                crop,
                imgsz=640,
                conf=0.25,
                device="cpu",
                verbose=False
            )[0]

            candidates = []

            for head in result.boxes:

                hx1, hy1, hx2, hy2 = map(
                    int, head.xyxy[0].tolist()
                )

                coords = (
                    a + hx1, b + hy1,
                    a + hx2, b + hy2
                )

                if head_distance(
                    (x1, y1, x2, y2), coords
                ) is None:
                    continue

                label = result.names[int(head.cls.item())]
                score = float(head.conf.item())

                candidates.append((score, label, coords))

            if candidates:

                score, label, coords = max(
                    candidates, key=lambda item: item[0]
                )

                print(
                    f"Person {i}: {label} "
                    f"confidence={score:.3f}"
                )

                color = (
                    (0, 255, 0)
                    if label == "With Helmet"
                    else (0, 0, 255)
                )

                cv2.rectangle(
                    annotated,
                    coords[:2],
                    coords[2:],
                    color, 3
                )

            else:

                label = "UNKNOWN"
                score = 0
                color = (0, 165, 255)

                print(f"Person {i}: UNKNOWN")

            cv2.rectangle(
                annotated,
                (x1, y1), (x2, y2),
                color, 2
            )

            cv2.putText(
                annotated,
                f"P{i}: {label} {score:.2f}",
                (x1, max(25, y1 - 8)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7, color, 2
            )

            cv2.imwrite(
                str(out / f"{path.stem}-person-{i}.jpg"),
                result.plot()
            )

        cv2.imwrite(
            str(out / f"{path.stem}-result.jpg"),
            annotated
        )

print("\n===== ROI TEST COMPLETE =====")
