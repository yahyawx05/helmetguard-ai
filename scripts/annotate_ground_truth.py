import argparse
import csv
import json
from pathlib import Path

import cv2

parser = argparse.ArgumentParser()
parser.add_argument("scenario", choices=["casque", "sans-casque"])
args = parser.parse_args()

root = Path("outputs/evaluation/ground-truth") / args.scenario
images = sorted(root.glob("frame-*.png"))

if not images:
    raise SystemExit("No images found.")

state_path = root / "annotation-state.json"
csv_path = root / "annotations.csv"
frames_path = root / "evaluated-frames.txt"

state = (
    json.loads(state_path.read_text())
    if state_path.exists()
    else {}
)

COLORS = {
    "helmet": (70, 220, 70),
    "no_helmet": (60, 60, 240),
}

WINDOW = "HelmetGuard AI - Ground Truth"

index = 0
selected_class = "helmet"
drag_start = None
drag_end = None

image = None
frame = None
entry = None

scale_x = 1
scale_y = 1

display_w = 0
display_h = 0

HEADER = 90


def save():
    temporary = state_path.with_suffix(".tmp")
    temporary.write_text(
        json.dumps(state, indent=2),
        encoding="utf-8"
    )
    temporary.replace(state_path)

    reviewed = sorted(
        int(key)
        for key, value in state.items()
        if value["status"] == "reviewed"
    )

    with csv_path.open(
        "w", newline="", encoding="utf-8"
    ) as file:
        writer = csv.writer(file)
        writer.writerow([
            "frame", "class", "x1", "y1", "x2", "y2"
        ])

        for number in reviewed:
            for box in state[str(number)]["boxes"]:
                writer.writerow([
                    number,
                    box["class"],
                    *box["xyxy"]
                ])

    frames_path.write_text(
        "".join(f"{number}\n" for number in reviewed)
    )

    excluded = sum(
        value["status"] == "excluded"
        for value in state.values()
    )

    print(
        f"Saved: {len(reviewed)}/{len(images)} reviewed, "
        f"{excluded} excluded"
    )


def load_frame():
    global image, frame, entry
    global scale_x, scale_y, display_w, display_h
    global drag_start, drag_end

    path = images[index]
    frame = int(path.stem.split("-")[-1])
    image = cv2.imread(str(path))

    if image is None:
        raise RuntimeError(f"Cannot read {path}")

    height, width = image.shape[:2]

    scale = min(1050 / width, 650 / height, 1)

    display_w = max(1, int(width * scale))
    display_h = max(1, int(height * scale))

    scale_x = display_w / width
    scale_y = display_h / height

    entry = state.setdefault(
        str(frame),
        {"status": "pending", "boxes": []}
    )

    drag_start = None
    drag_end = None


def render():
    canvas = cv2.resize(
        image,
        (display_w, display_h)
    )

    for number, box in enumerate(entry["boxes"], 1):
        x1, y1, x2, y2 = box["xyxy"]

        p1 = (
            int(x1 * scale_x),
            int(y1 * scale_y)
        )

        p2 = (
            int(x2 * scale_x),
            int(y2 * scale_y)
        )

        color = COLORS[box["class"]]

        cv2.rectangle(canvas, p1, p2, color, 2)

        cv2.putText(
            canvas,
            f"{number}: {box['class']}",
            (p1[0], max(15, p1[1] - 5)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45, color, 2
        )

    canvas = cv2.copyMakeBorder(
        canvas,
        HEADER, 0, 0, 0,
        cv2.BORDER_CONSTANT,
        value=(30, 30, 30)
    )

    if drag_start is not None and drag_end is not None:
        cv2.rectangle(
            canvas,
            drag_start,
            drag_end,
            COLORS[selected_class],
            2
        )

    lines = [
        f"{args.scenario} | Frame {frame}",
        f"Image {index + 1}/{len(images)} | "
        f"{entry['status']} | Boxes: {len(entry['boxes'])}",
        f"Class: {selected_class}",
        "H/N: Class  U: Undo  D: Validate/Next",
        "A: Back  X: Exclude  S: Save  Q: Quit"
    ]

    for i, line in enumerate(lines):
        cv2.putText(
            canvas,
            line,
            (5, 15 + i * 17),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.36,
            (240, 240, 240),
            1
        )

    cv2.imshow(WINDOW, canvas)


def mouse(event, x, y, flags, userdata):
    global drag_start, drag_end

    if event == cv2.EVENT_LBUTTONDOWN:
        if y < HEADER:
            return

        drag_start = (x, y)
        drag_end = (x, y)

    elif event == cv2.EVENT_MOUSEMOVE:
        if drag_start is not None:
            drag_end = (x, y)

    elif event == cv2.EVENT_LBUTTONUP:
        if drag_start is None:
            return

        sx, sy = drag_start
        height, width = image.shape[:2]

        x1 = round(min(sx, x) / scale_x)
        x2 = round(max(sx, x) / scale_x)

        y1 = round((min(sy, y) - HEADER) / scale_y)
        y2 = round((max(sy, y) - HEADER) / scale_y)

        x1 = max(0, min(width, x1))
        x2 = max(0, min(width, x2))
        y1 = max(0, min(height, y1))
        y2 = max(0, min(height, y2))

        if x2 - x1 >= 3 and y2 - y1 >= 3:
            entry["boxes"].append({
                "class": selected_class,
                "xyxy": [x1, y1, x2, y2]
            })
            entry["status"] = "pending"
            save()

        drag_start = None
        drag_end = None


# Resume at the first pending image.
for i, path in enumerate(images):
    number = str(int(path.stem.split("-")[-1]))

    if state.get(number, {}).get("status") not in (
        "reviewed", "excluded"
    ):
        index = i
        break

cv2.namedWindow(WINDOW, cv2.WINDOW_AUTOSIZE)
cv2.setMouseCallback(WINDOW, mouse)

load_frame()

try:
    while True:
        render()

        key = cv2.waitKey(25) & 0xFF

        if key == ord("h"):
            selected_class = "helmet"

        elif key == ord("n"):
            selected_class = "no_helmet"

        elif key == ord("u"):
            if entry["boxes"]:
                entry["boxes"].pop()
                entry["status"] = "pending"
                save()

        elif key == ord("d"):
            entry["status"] = "reviewed"
            save()

            if index < len(images) - 1:
                index += 1
                load_frame()
            else:
                print("Last image reviewed.")
                print("Press Q to finish.")

        elif key == ord("a"):
            if index > 0:
                index -= 1
                load_frame()

        elif key == ord("x"):
            entry["status"] = "excluded"
            save()

            if index < len(images) - 1:
                index += 1
                load_frame()

        elif key == ord("s"):
            save()

        elif key in (ord("q"), 27):
            break

        if cv2.getWindowProperty(
            WINDOW, cv2.WND_PROP_VISIBLE
        ) < 1:
            break

finally:
    save()
    cv2.destroyAllWindows()

print("Annotations:", csv_path)
print("Reviewed frames:", frames_path)
print("Resume state:", state_path)
