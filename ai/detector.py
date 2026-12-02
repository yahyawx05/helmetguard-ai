from dataclasses import dataclass
from enum import StrEnum

import cv2


class HelmetStatus(StrEnum):
    HELMET = "helmet"
    NO_HELMET = "no_helmet"
    UNKNOWN = "unknown"


@dataclass(frozen=True)
class Detection:
    track_id: int | None
    xyxy: tuple[int, int, int, int]
    helmet_status: HelmetStatus
    confidence: float


LABELS = {
    HelmetStatus.HELMET: ("CASQUE", (109, 222, 64)),
    HelmetStatus.NO_HELMET: ("SANS CASQUE", (101, 108, 249)),
    HelmetStatus.UNKNOWN: ("INDETERMINE", (50, 173, 255)),
}


class YoloDetector:
    def __init__(self, model_path, device, image_size, threads, rider_model=None):
        import torch
        from ultralytics import YOLO

        # Disable NNPACK on CPU to support virtualized environments.
        if str(device).lower() == "cpu":
            torch.backends.nnpack.set_flags(False)

        torch.set_num_threads(threads)
        self.model = YOLO(str(model_path), task="detect")
        self.riders = YOLO(str(rider_model), task="detect") if rider_model is not None else None
        aliases = {"withhelmet": HelmetStatus.HELMET, "withouthelmet": HelmetStatus.NO_HELMET}
        self.classes = {}
        for class_id, name in self.model.names.items():
            normalized = "".join(c for c in name.lower() if c.isalnum())
            if normalized in aliases:
                self.classes[class_id] = aliases[normalized]
        if set(self.classes.values()) != set(aliases.values()):
            raise ValueError("Le modèle doit exposer With Helmet et Without Helmet.")
        self.options = {
            "device": device, "imgsz": image_size, "conf": 0.10, "iou": 0.45,
            "classes": sorted(self.classes), "agnostic_nms": True, "verbose": False,
        }
        self.tracking = {"persist": True, "tracker": "bytetrack.yaml"}

    def infer(self, image):
        if self.riders is None:
            boxes = self.model.track(image, **self.options, **self.tracking)[0].boxes
            return self._helmet_detections(boxes)
        traffic = self.riders.track(
            image, device=self.options["device"], imgsz=416, classes=[0, 3],
            conf=0.15, verbose=False, **self.tracking,
        )[0].boxes
        if traffic is None or len(traffic) == 0:
            return []
        boxes = traffic.xyxy.int().cpu().tolist()
        labels = traffic.cls.int().cpu().tolist()
        scores = traffic.conf.cpu().tolist()
        ids = traffic.id.int().cpu().tolist() if traffic.id is not None else [None] * len(boxes)
        motorcycles = [box for box, label in zip(boxes, labels) if label == 3]
        people = [
            (track_id, tuple(box), float(score))
            for track_id, box, label, score in zip(ids, boxes, labels, scores)
            if label == 0 and any(on_motorcycle(box, motorcycle) for motorcycle in motorcycles)
        ]
        if not people:
            return []
        head_boxes = self.model.predict(image, **self.options)[0].boxes
        return associate_heads(people, self._helmet_detections(head_boxes))

    def _helmet_detections(self, boxes):
        if boxes is None or len(boxes) == 0:
            return []
        coords = boxes.xyxy.int().cpu().tolist()
        classes = boxes.cls.int().cpu().tolist()
        scores = boxes.conf.cpu().tolist()
        ids = boxes.id.int().cpu().tolist() if boxes.id is not None else [None] * len(coords)
        return [
            Detection(track_id, tuple(box), self.classes[class_id], float(score))
            for track_id, box, class_id, score in zip(ids, coords, classes, scores)
        ]


def on_motorcycle(person, motorcycle):
    px1, py1, px2, py2 = person
    bx1, by1, bx2, by2 = motorcycle
    width, height = px2 - px1, py2 - py1
    center_x = (px1 + px2) / 2
    overlap = min(px2, bx2) - max(px1, bx1)
    lower_start = py1 + 0.40 * height
    return (width > 0 and height > 0 and bx1 - 0.08 * width <= center_x <= bx2 + 0.08 * width
            and overlap >= 0.30 * min(width, bx2 - bx1)
            and min(py2 + 0.16 * height, by2) - max(lower_start, by1) >= 0.10 * height)


def head_distance(person, head):
    px1, py1, px2, py2 = person
    hx1, hy1, hx2, hy2 = head
    width, height = px2 - px1, py2 - py1
    x = ((hx1 + hx2) / 2 - px1) / width
    y = ((hy1 + hy2) / 2 - py1) / height
    if not (-0.06 <= x <= 1.06 and -0.12 <= y <= 0.50):
        return None
    if hx2 - hx1 > 1.05 * width or hy2 - hy1 > 0.62 * height:
        return None
    return abs(x - 0.5) + 1.4 * abs(y - 0.17)


def associate_heads(people, heads):
    matches = [[] for _ in people]
    for head in heads:
        choices = []
        for index, (_, person, _) in enumerate(people):
            distance = head_distance(person, head.xyxy)
            if distance is not None:
                choices.append((distance, index))
        choices.sort()
        if choices and (len(choices) == 1 or choices[1][0] - choices[0][0] >= 0.12):
            matches[choices[0][1]].append(head)

    detections = []
    for (track_id, box, rider_score), candidates in zip(people, matches):
        candidates.sort(key=lambda head: head.confidence, reverse=True)
        best = candidates[0] if candidates else None
        if best and any(head.helmet_status != best.helmet_status and
                        best.confidence - head.confidence < 0.15 for head in candidates[1:]):
            best = None
        status = best.helmet_status if best else HelmetStatus.UNKNOWN
        detections.append(Detection(track_id, box, status, best.confidence if best else rider_score))
    return detections


def annotate(image, detection, status):
    label, color = LABELS[status]
    height, width = image.shape[:2]
    x1, y1, x2, y2 = detection.xyxy
    x1, x2 = max(0, x1), min(width - 1, x2)
    y1, y2 = max(0, y1), min(height - 1, y2)
    cv2.rectangle(image, (x1, y1), (x2, y2), color, 2)
    prefix = f"#{detection.track_id} " if detection.track_id is not None else ""
    caption = f"{prefix}{label} {detection.confidence:.0%}"
    (text_width, _), _ = cv2.getTextSize(caption, cv2.FONT_HERSHEY_SIMPLEX, 0.46, 1)
    text_y = min(height - 3, max(17, y1 - 4))
    text_x = max(0, min(x1, width - text_width - 7))
    cv2.rectangle(image, (text_x, text_y - 15), (text_x + text_width + 7, text_y + 4), color, -1)
    cv2.putText(image, caption, (text_x + 3, text_y), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (15, 20, 25), 1, cv2.LINE_AA)
