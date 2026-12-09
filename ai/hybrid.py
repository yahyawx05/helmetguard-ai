"""Experimental fusion: ONNX-only head observations cannot create road alerts."""
from collections import defaultdict
from dataclasses import dataclass

import cv2

from ai.detector import Detection, HelmetStatus, head_distance


@dataclass(frozen=True)
class UnverifiedHead:
    detection: Detection
    rider_hint: bool = False


def valid(box):
    return box[2] > box[0] and box[3] > box[1]


def unique_match(box, people):
    choices = []
    for i, person in enumerate(people):
        if valid(person):
            distance = head_distance(person, box)
            if distance is not None:
                choices.append((distance, i))
    choices.sort()
    if choices and (len(choices) == 1 or choices[1][0] - choices[0][0] >= 0.12):
        return choices[0][1]
    return None


def fuse(people, heads, rider_boxes=()):
    people = [p for p in people if valid(p.xyxy)]
    matches = defaultdict(list)
    unverified = []
    for head in heads:
        if not valid(head.xyxy):
            continue
        index = unique_match(head.xyxy, [p.xyxy for p in people])
        if index is None:
            unverified.append(UnverifiedHead(head, unique_match(head.xyxy, rider_boxes) is not None))
        else:
            matches[index].append(head)
    fused = []
    for i, person in enumerate(people):
        status = person.helmet_status if person.confidence >= 0.45 else HelmetStatus.UNKNOWN
        confidence = person.confidence
        candidates = matches[i]
        labels = {h.helmet_status for h in candidates}
        if len(labels) > 1:
            status = HelmetStatus.UNKNOWN
        elif labels:
            best = max(candidates, key=lambda h: h.confidence)
            if status == HelmetStatus.UNKNOWN:
                status, confidence = best.helmet_status, best.confidence
            elif status != best.helmet_status:
                status = HelmetStatus.UNKNOWN
        fused.append(Detection(person.track_id, person.xyxy, status, confidence))
    return fused, unverified


class HybridDetector:
    def __init__(self, v1, model_path, device):
        from ultralytics import YOLO
        self.v1 = v1
        self.v2 = YOLO(str(model_path), task="detect")
        self.device = device
        self.unverified_heads = []

    def infer(self, image):
        people = self.v1.infer(image)
        result = self.v2.predict(image, imgsz=768, conf=0.25, classes=[0, 1, 3], device=self.device, verbose=False)[0]
        heads, riders = [], []
        for box in result.boxes:
            label = result.names[int(box.cls.item())]
            confidence = float(box.conf.item())
            coords = tuple(round(x) for x in box.xyxy[0].tolist())
            if not valid(coords):
                continue
            if label == "Rider" and confidence >= 0.30:
                riders.append(coords)
            elif label == "Helmet" and confidence >= 0.45:
                heads.append(Detection(None, coords, HelmetStatus.HELMET, confidence))
            elif label == "NoHelmet" and confidence >= 0.70:
                heads.append(Detection(None, coords, HelmetStatus.NO_HELMET, confidence))
        fused, self.unverified_heads = fuse(people, heads, riders)
        return fused


def annotate_unverified(image, item):
    head = item.detection
    x1, y1, x2, y2 = head.xyxy
    h, w = image.shape[:2]
    x1, y1, x2, y2 = max(0, x1), max(0, y1), min(w-1, x2), min(h-1, y2)
    if x2 <= x1 or y2 <= y1:
        return
    color = (255, 180, 0)
    label = "CASQUE" if head.helmet_status == HelmetStatus.HELMET else "SANS CASQUE"
    context = "RIDER V2 ?" if item.rider_hint else "CONTEXTE ?"
    text = f"{label} {head.confidence:.0%} | {context}"
    cv2.rectangle(image, (x1, y1), (x2, y2), color, 2)
    (tw, _), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, .46, 1)
    x = max(0, min(x1, w - tw - 4))
    y = min(h-3, max(16, y1-4))
    cv2.rectangle(image, (x, y-15), (min(w-1, x+tw+4), y+3), color, -1)
    cv2.putText(image, text, (x+2, y), cv2.FONT_HERSHEY_SIMPLEX, .46, (15,20,25), 1, cv2.LINE_AA)
