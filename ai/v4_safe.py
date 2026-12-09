from dataclasses import replace

from ai.detector import HelmetStatus
from ai.v4 import V4Detector


class V4SafeDetector(V4Detector):

    NO_HELMET_THRESHOLD = 0.70

    def infer(self, image):
        detections = super().infer(image)

        return [
            replace(
                d,
                helmet_status=HelmetStatus.UNKNOWN
            )
            if (
                d.helmet_status == HelmetStatus.NO_HELMET
                and d.confidence < self.NO_HELMET_THRESHOLD
            )
            else d
            for d in detections
        ]
