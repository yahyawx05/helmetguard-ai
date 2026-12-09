import cv2
import json
import zipfile
import shutil
import random
import argparse
import tempfile
import numpy as np
import xml.etree.ElementTree as ET

from pathlib import Path
from collections import defaultdict, Counter

parser = argparse.ArgumentParser()
parser.add_argument("--pilot", action="store_true")
args = parser.parse_args()

RAW = Path("datasets/raw/ridesafe")

VIDEO_ZIP = RAW / "videoset1_videos_part1.zip"
XML_ZIP = RAW / "videoset1_xml_annots_with_rider_motor_poly.zip"

OUT = Path(
    "datasets/processed/ridesafe-pilot"
    if args.pilot
    else "datasets/processed/ridesafe-yolo"
)

LIMIT = 8 if args.pilot else 60

for folder in ("images", "labels", "preview"):
    (OUT / folder).mkdir(parents=True, exist_ok=True)

CLASSES = {
    0: "BikeWithRider",
    1: "NoHelmet",
    2: "Helmet"
}

COLORS = {
    0: (255, 160, 0),
    1: (0, 0, 255),
    2: (0, 255, 0)
}

cv2.setNumThreads(2)

stats = Counter()
manifest = []
reports = []

def attr(box, name):
    value = box.findtext(
        f"attribute[@name='{name}']",
        default="-1"
    )
    try:
        return int(float(value))
    except (ValueError, TypeError):
        return -1


def coordinates(box, w, h):
    x1 = max(0, float(box.attrib["xtl"]))
    y1 = max(0, float(box.attrib["ytl"]))
    x2 = min(w, float(box.attrib["xbr"]))
    y2 = min(h, float(box.attrib["ybr"]))

    if x2 <= x1 or y2 <= y1:
        return None

    return (x1, y1, x2, y2)


def convert_frame(objects):

    motors = defaultdict(list)
    riders = defaultdict(list)
    heads = []

    for label, box, association in objects:

        if box is None:
            return None

        if label == "motorcycle":
            if association < 0:
                return None
            motors[association].append(box)

        elif label == "rider":
            if association < 0:
                return None
            riders[association].append(box)

        elif label == "helmet":
            heads.append((2, box))

        elif label == "no_helmet":
            heads.append((1, box))

    # Reject incomplete or ambiguous rider associations.
    if set(riders) != set(motors):
        return None

    if not motors or not heads:
        return None

    combined = []

    for association in motors:

        if len(motors[association]) != 1:
            return None

        boxes = motors[association] + riders[association]

        combined.append((0, (
            min(b[0] for b in boxes),
            min(b[1] for b in boxes),
            max(b[2] for b in boxes),
            max(b[3] for b in boxes)
        )))

    return combined + heads


with zipfile.ZipFile(VIDEO_ZIP) as vz, \
     zipfile.ZipFile(XML_ZIP) as xz:

    videos = {
        Path(n).stem: n
        for n in vz.namelist()
        if n.lower().endswith(".mp4")
    }

    xmls = {
        Path(n).stem: n
        for n in xz.namelist()
        if n.lower().endswith(".xml")
    }

    matched = sorted(set(videos) & set(xmls))

    print("Matching videos and XML files:", len(matched))

    if not matched:
        raise RuntimeError("No matching files")

    if args.pilot:
        random.Random(42).shuffle(matched)
        matched = matched[:4]

    for index, name in enumerate(matched, 1):

        print(
            f"\n[{index}/{len(matched)}] {name}",
            flush=True
        )

        root = ET.fromstring(xz.read(xmls[name]))

        w = int(root.findtext(".//original_size/width"))
        h = int(root.findtext(".//original_size/height"))

        stop = int(root.findtext(".//stop_frame", "1495"))

        frame_objects = defaultdict(list)
        incomplete = set()

        for track in root.findall("track"):

            label = track.get("label")

            if label not in (
                "rider", "motorcycle",
                "helmet", "no_helmet"
            ):
                continue

            boxes = sorted(
                track.findall("box"),
                key=lambda b: int(b.get("frame"))
            )

            for j, box in enumerate(boxes):

                frame = int(box.get("frame"))

                if box.get("outside") == "1":
                    continue

                next_frame = (
                    int(boxes[j+1].get("frame"))
                    if j+1 < len(boxes)
                    else stop + 5
                )

                # Do not use frames requiring interpolation.
                incomplete.update(
                    range(frame + 5, next_frame, 5)
                )

                association = -1

                if label == "rider":
                    association = attr(box, "association_id")
                    if association < 0:
                        association = attr(track, "association_id")

                elif label == "motorcycle":
                    association = attr(box, "motor_track_id")
                    if association < 0:
                        association = attr(track, "motor_track_id")

                frame_objects[frame].append((
                    label,
                    coordinates(box, w, h),
                    association
                ))

        candidates = {}

        for frame, objects in frame_objects.items():

            if frame in incomplete:
                continue

            annotations = convert_frame(objects)

            if annotations:
                candidates[frame] = annotations

        valid = sorted(candidates)

        if not valid:
            print("No fully associated frames")
            reports.append({
                "video": name,
                "saved": 0,
                "reason": "No fully associated frames"
            })
            continue

        selected = [
            valid[i]
            for i in np.linspace(
                0, len(valid)-1,
                min(LIMIT, len(valid)),
                dtype=int
            )
        ]

        saved = 0

        with tempfile.TemporaryDirectory() as temp:

            path = Path(temp) / "video.mp4"

            with vz.open(videos[name]) as source, \
                 path.open("wb") as destination:
                shutil.copyfileobj(source, destination)

            cap = cv2.VideoCapture(str(path))

            total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            vw = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            vh = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

            if (
                not cap.isOpened()
                or total <= stop
                or min(vw, vh) <= 0
                or abs(vw/vh - w/h) > 0.02
            ):
                print("Frame count or resolution mismatch")
                cap.release()
                reports.append({
                    "video": name,
                    "saved": 0,
                    "reason": "Video metadata mismatch"
                })
                continue

            for frame in selected:

                cap.set(cv2.CAP_PROP_POS_FRAMES, frame)

                ok, image = cap.read()

                if not ok:
                    continue

                ih, iw = image.shape[:2]

                scale = min(1, 1280/max(ih, iw))

                W = round(iw*scale)
                H = round(ih*scale)

                image = cv2.resize(
                    image, (W, H),
                    interpolation=cv2.INTER_AREA
                )

                filename = f"{name}-{frame:06d}"

                lines = []
                preview = image.copy()

                for cls, box in candidates[frame]:

                    x1, y1, x2, y2 = box

                    xc = (x1+x2)/(2*w)
                    yc = (y1+y2)/(2*h)
                    bw = (x2-x1)/w
                    bh = (y2-y1)/h

                    lines.append(
                        f"{cls} {xc:.8f} {yc:.8f} "
                        f"{bw:.8f} {bh:.8f}"
                    )

                    stats[CLASSES[cls]] += 1

                    a = (round(x1/w*W), round(y1/h*H))
                    b = (round(x2/w*W), round(y2/h*H))

                    cv2.rectangle(
                        preview, a, b, COLORS[cls], 2
                    )

                    cv2.putText(
                        preview, CLASSES[cls],
                        (a[0], max(15, a[1]-4)),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.45, COLORS[cls], 1
                    )

                if not cv2.imwrite(
                    str(OUT/"images"/f"{filename}.jpg"),
                    image,
                    [cv2.IMWRITE_JPEG_QUALITY, 90]
                ):
                    raise RuntimeError("Image write failed")

                (OUT/"labels"/f"{filename}.txt").write_text(
                    "\n".join(lines) + "\n"
                )

                if args.pilot or saved < 2:
                    cv2.imwrite(
                        str(OUT/"preview"/f"{filename}.jpg"),
                        preview
                    )

                manifest.append({
                    "image": filename + ".jpg",
                    "source_video": name,
                    "source_frame": frame
                })

                saved += 1

            cap.release()

        reports.append({
            "video": name,
            "valid_frames": len(valid),
            "saved": saved
        })

        print("Valid frames:", len(valid))
        print("Saved:", saved, flush=True)

        (OUT/"manifest.json").write_text(
            json.dumps(manifest, indent=2)
        )

        (OUT/"conversion-report.json").write_text(
            json.dumps(reports, indent=2)
        )

print("\n===== CONVERSION COMPLETE =====")
print("Images:", len(manifest))
print("Annotations:", dict(stats))
print("Output:", OUT)

(OUT/"summary.json").write_text(json.dumps({
    "images": len(manifest),
    "annotations": dict(stats),
    "videos": reports
}, indent=2))
