from ai.detector import (
    YoloDetector,
    HelmetStatus,
    on_motorcycle,
    associate_heads,
)


class V4Detector(YoloDetector):

    def __init__(
        self,
        model_path,
        device,
        image_size,
        threads,
        rider_model=None
    ):
        import torch
        from ultralytics import YOLO

        if str(device).lower() == "cpu":
            torch.backends.nnpack.set_flags(False)

        torch.set_num_threads(threads)

        self.model = YOLO(str(model_path), task="detect")

        expected = {
            0: "BikeWithRider",
            1: "NoHelmet",
            2: "Helmet"
        }

        if self.model.names != expected:
            raise ValueError("Unexpected V4 class mapping")

        self.riders = (
            YOLO(str(rider_model), task="detect")
            if rider_model is not None
            else None
        )

        self.classes = {
            1: HelmetStatus.NO_HELMET,
            2: HelmetStatus.HELMET
        }

        self.options = {
            "device": device,
            "imgsz": image_size,
            "conf": 0.25,
            "iou": 0.45,
            "classes": [1, 2],
            "agnostic_nms": False,
            "verbose": False
        }

        self.tracking = {
            "persist": True,
            "tracker": "bytetrack.yaml"
        }

    def infer(self, image):

        if self.riders is None:

            boxes = self.model.track(
                image,
                **self.options,
                **self.tracking
            )[0].boxes

            return self._helmet_detections(boxes)

        traffic = self.riders.track(
            image,
            device=self.options["device"],
            imgsz=640,
            classes=[0, 1, 3],
            conf=0.20,
            verbose=False,
            **self.tracking
        )[0].boxes

        if traffic is None or len(traffic) == 0:
            return []

        boxes = traffic.xyxy.int().cpu().tolist()
        labels = traffic.cls.int().cpu().tolist()
        scores = traffic.conf.cpu().tolist()

        ids = (
            traffic.id.int().cpu().tolist()
            if traffic.id is not None
            else [None] * len(boxes)
        )

        motorcycles = [
            box for box, cls in zip(boxes, labels)
            if cls == 3
        ]

        bicycles = [
            box for box, cls in zip(boxes, labels)
            if cls == 1
        ]

        people = []

        for track_id, box, cls, score in zip(
            ids, boxes, labels, scores
        ):

            if cls != 0:
                continue

            if box[2] <= box[0] or box[3] <= box[1]:
                continue

            motorcycle_match = any(
                on_motorcycle(box, motor)
                for motor in motorcycles
            )

            bicycle_match = any(
                on_motorcycle(box, bicycle)
                for bicycle in bicycles
            )

            if motorcycle_match and not bicycle_match:

                people.append((
                    track_id,
                    tuple(box),
                    float(score)
                ))

        if not people:
            return []

        heads = self.model.predict(
            image,
            **self.options
        )[0].boxes

        return associate_heads(
            people,
            self._helmet_detections(heads)
        )
