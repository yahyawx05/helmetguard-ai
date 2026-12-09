import cv2
import json
from pathlib import Path
from collections import Counter

ROOT = Path("datasets/custom")
IMAGES = ROOT / "images"
LABELS = ROOT / "labels"
STATE = ROOT / "review-status.json"

LABELS.mkdir(parents=True, exist_ok=True)

classes = {
    0: ("BikeWithRider", (255, 140, 0)),
    1: ("NoHelmet", (0, 0, 255)),
    2: ("Helmet", (0, 220, 0))
}

status = (
    json.loads(STATE.read_text())
    if STATE.exists() else {}
)

images = sorted(IMAGES.glob("*.jpg"))
window = "HelmetGuard V4 Annotation"

cv2.namedWindow(window, cv2.WINDOW_AUTOSIZE)


def annotate(path, index):

    image = cv2.imread(str(path))

    if image is None:
        raise RuntimeError(path)

    h, w = image.shape[:2]
    scale = min(1, 1200 / w, 680 / h)

    W = max(1, round(w * scale))
    H = max(1, round(h * scale))

    preview = cv2.resize(image, (W, H))

    header = 65
    boxes = []
    selected = 0
    start = None
    end = None

    def position(x, y):
        return (
            max(0, min(W, x)),
            max(0, min(H, y - header))
        )

    def mouse(event, x, y, flags, param):

        nonlocal start, end

        if event == cv2.EVENT_LBUTTONDOWN:

            if y < header:
                return

            start = position(x, y)
            end = start

        elif event == cv2.EVENT_MOUSEMOVE:

            if start is not None:
                end = position(x, y)

        elif event == cv2.EVENT_LBUTTONUP:

            if start is None:
                return

            end = position(x, y)

            x1, x2 = sorted((start[0], end[0]))
            y1, y2 = sorted((start[1], end[1]))

            if x2-x1 >= 3 and y2-y1 >= 3:
                boxes.append(
                    (selected, x1, y1, x2, y2)
                )

            start = None
            end = None

    cv2.setMouseCallback(window, mouse)

    while True:

        canvas = cv2.copyMakeBorder(
            preview.copy(),
            header, 0, 0, 0,
            cv2.BORDER_CONSTANT,
            value=(24, 24, 24)
        )

        name, color = classes[selected]

        cv2.putText(
            canvas,
            f"{index}/{len(images)} | {path.name}",
            (10, 22),
            cv2.FONT_HERSHEY_SIMPLEX,
            .48, (255, 255, 255), 1
        )

        cv2.putText(
            canvas,
            f"Class: {selected} - {name} | Boxes: {len(boxes)}",
            (10, 48),
            cv2.FONT_HERSHEY_SIMPLEX,
            .50, color, 1
        )

        for cls, x1, y1, x2, y2 in boxes:

            label, box_color = classes[cls]

            cv2.rectangle(
                canvas,
                (x1, y1 + header),
                (x2, y2 + header),
                box_color, 2
            )

            cv2.putText(
                canvas, label,
                (x1, max(header + 12, y1 + header - 5)),
                cv2.FONT_HERSHEY_SIMPLEX,
                .45, box_color, 1
            )

        if start is not None and end is not None:

            cv2.rectangle(
                canvas,
                (start[0], start[1] + header),
                (end[0], end[1] + header),
                color, 2
            )

        cv2.imshow(window, canvas)

        key = cv2.waitKey(20) & 0xFF

        if key in (ord("0"), ord("1"), ord("2")):
            selected = key - ord("0")

        elif key == ord("u") and boxes:
            boxes.pop()

        elif key == ord("c"):
            boxes.clear()

        elif key == ord("s") and boxes:

            lines = []

            for cls, x1, y1, x2, y2 in boxes:

                xc = (x1+x2) / (2*W)
                yc = (y1+y2) / (2*H)
                bw = (x2-x1) / W
                bh = (y2-y1) / H

                lines.append(
                    f"{cls} {xc:.8f} {yc:.8f} "
                    f"{bw:.8f} {bh:.8f}"
                )

            return "reviewed", lines

        elif key == ord("z") and not boxes:
            return "negative", []

        elif key == ord("e"):
            return "excluded", []

        elif key == ord("n"):
            return "skipped", []

        elif key in (ord("q"), 27):
            return "quit", []


try:

    for index, path in enumerate(images, 1):

        if path.name in status:
            continue

        decision, lines = annotate(path, index)

        if decision == "quit":
            break

        if decision == "skipped":
            continue

        if decision in ("reviewed", "negative"):

            (LABELS / f"{path.stem}.txt").write_text(
                "\n".join(lines) + ("\n" if lines else "")
            )

        status[path.name] = decision

        STATE.write_text(
            json.dumps(status, indent=2)
        )

        print(
            path.name,
            decision,
            "boxes:", len(lines),
            flush=True
        )

finally:

    cv2.destroyAllWindows()

print("===== ANNOTATION PROGRESS =====")
print(dict(Counter(status.values())))
print("Pending:", len(images) - len(status))
