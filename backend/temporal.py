from dataclasses import dataclass, field
from datetime import datetime, timezone
from statistics import mean
from uuid import uuid4

from ai.detector import HelmetStatus


@dataclass
class Track:
    status: HelmetStatus = HelmetStatus.UNKNOWN
    candidate: HelmetStatus = HelmetStatus.UNKNOWN
    scores: list[float] = field(default_factory=list)
    first_at: float = 0
    last_frame: int = -2


class TrackState:
    def __init__(self, session_id, threshold, confirm_frames, allow_alerts=True):
        self.session_id = session_id
        self.threshold = threshold
        self.confirm_frames = confirm_frames
        self.allow_alerts = allow_alerts
        self.tracks = {}
        self.alerted = set()

    def observe(self, detection, frame_no, now, source_ms):
        status = detection.helmet_status
        track_id = detection.track_id
        if track_id is None:
            return HelmetStatus.UNKNOWN, None
        track = self.tracks.setdefault(track_id, Track())
        if track.last_frame == frame_no:
            return track.status, None
        if detection.confidence < self.threshold or status == HelmetStatus.UNKNOWN:
            track.candidate = HelmetStatus.UNKNOWN
            track.last_frame = frame_no
            return HelmetStatus.UNKNOWN, None
        if track.candidate != status or track.last_frame != frame_no - 1:
            track.candidate = status
            track.scores = []
            track.first_at = now
        track.last_frame = frame_no
        if len(track.scores) < self.confirm_frames:
            track.scores.append(detection.confidence)
        if len(track.scores) < self.confirm_frames:
            return HelmetStatus.UNKNOWN, None
        track.status = status
        if not self.allow_alerts or status != HelmetStatus.NO_HELMET or track_id in self.alerted:
            return status, None
        self.alerted.add(track_id)
        return status, {
            "event_id": str(uuid4()),
            "timestamp": datetime.now(timezone.utc).isoformat(timespec="milliseconds"),
            "session_id": self.session_id,
            "track_id": track_id,
            "helmet_status": status.value,
            "confidence": round(mean(track.scores), 4),
            "event_type": "no_helmet_confirmed",
            "source_ms": round(source_ms),
            "confirmation_ms": round((now - track.first_at) * 1000, 1),
        }

    def counts(self):
        counts = dict.fromkeys(HelmetStatus, 0)
        for track in self.tracks.values():
            counts[track.status] += 1
        helmet = counts[HelmetStatus.HELMET]
        no_helmet = counts[HelmetStatus.NO_HELMET]
        known = helmet + no_helmet
        return {
            "total": sum(counts.values()),
            "helmet": helmet,
            "no_helmet": no_helmet,
            "unknown": counts[HelmetStatus.UNKNOWN],
            "compliance_pct": round(100 * helmet / known, 1) if known else None,
            "alerts": len(self.alerted),
        }
