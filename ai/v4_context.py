from ai.v4 import V4Detector
from ai.detector import Detection, HelmetStatus
from ai.hybrid import UnverifiedHead


def area(b):
    return max(0, b[2]-b[0]) * max(0, b[3]-b[1])


def overlap_fraction(a, b):
    w = max(0, min(a[2], b[2])-max(a[0], b[0]))
    h = max(0, min(a[3], b[3])-max(a[1], b[1]))
    return w*h/max(area(a), 1)


def head_matches_group(head, group):
    x1, y1, x2, y2 = group
    w, h = x2-x1, y2-y1

    if w <= 0 or h <= 0:
        return False

    cy = (head[1]+head[3])/2

    return (
        overlap_fraction(head, group) >= 0.60
        and cy <= y1+0.65*h
        and head[2]-head[0] <= 0.75*w
        and head[3]-head[1] <= 0.65*h
    )


def vehicle_matches_group(vehicle, group):
    x1, y1, x2, y2 = group
    w, h = x2-x1, y2-y1

    cy = (vehicle[1]+vehicle[3])/2

    return (
        overlap_fraction(vehicle, group) >= 0.55
        and cy >= y1+0.25*h
        and vehicle[2]-vehicle[0] >= 0.20*w
        and vehicle[3]-vehicle[1] >= 0.15*h
    )


class V4ContextDetector(V4Detector):

    def infer(self, image):

        self.unverified_heads = []

        if self.riders is None:
            return super().infer(image)

        options = dict(self.options)
        options["classes"] = [0, 1, 2]

        boxes = self.model.track(
            image,
            **options,
            **self.tracking
        )[0].boxes

        if boxes is None or len(boxes) == 0:
            return []

        coords = boxes.xyxy.int().cpu().tolist()
        labels = boxes.cls.int().cpu().tolist()
        scores = boxes.conf.cpu().tolist()

        ids = (
            boxes.id.int().cpu().tolist()
            if boxes.id is not None
            else [None]*len(coords)
        )

        groups = [
            b for b, c, s in zip(coords, labels, scores)
            if c == 0 and s >= 0.35 and area(b) > 0
        ]

        heads = [
            Detection(
                tid,
                tuple(b),
                self.classes[c],
                float(s)
            )
            for tid, b, c, s in zip(
                ids, coords, labels, scores
            )
            if c in (1, 2) and area(b) > 0
        ]

        if not heads:
            return []

        if not groups:
            self.unverified_heads = [
                UnverifiedHead(head) for head in heads
            ]
            return []

        traffic = self.riders.predict(
            image,
            device=self.options["device"],
            imgsz=640,
            classes=[1, 3],
            conf=0.25,
            verbose=False
        )[0].boxes

        motorcycles = []
        bicycles = []

        if traffic is not None:

            for box in traffic:

                cls = int(box.cls.item())
                xyxy = tuple(
                    round(v) for v in box.xyxy[0].tolist()
                )

                if cls == 3:
                    motorcycles.append(xyxy)
                elif cls == 1:
                    bicycles.append(xyxy)

        detections = []

        for head in heads:

            candidates = [
                group for group in groups
                if head_matches_group(head.xyxy, group)
            ]

            if not candidates:

                self.unverified_heads.append(
                    UnverifiedHead(head)
                )
                continue

            verified = []
            ambiguous = False

            for group in candidates:

                motor = any(
                    vehicle_matches_group(v, group)
                    for v in motorcycles
                )

                bicycle = any(
                    vehicle_matches_group(v, group)
                    for v in bicycles
                )

                if bicycle:
                    ambiguous = True

                if motor and not bicycle:
                    verified.append(group)

            status = HelmetStatus.UNKNOWN

            # Confirm road context before classifying a rider.
            if len(verified) == 1 and not ambiguous:

                threshold = (
                    0.65
                    if head.helmet_status == HelmetStatus.NO_HELMET
                    else 0.45
                )

                if head.confidence >= threshold:
                    status = head.helmet_status

            detections.append(
                Detection(
                    head.track_id,
                    head.xyxy,
                    status,
                    head.confidence
                )
            )

        return detections
