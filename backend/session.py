import logging
import math
from collections import deque
from pathlib import Path
from threading import Event, Lock, Thread
from time import perf_counter
from uuid import uuid4

import cv2

from ai.detector import YoloDetector, annotate
from ai.hybrid import HybridDetector, annotate_unverified
from backend.temporal import TrackState

ACTIVE = {"starting", "running", "stopping"}
LOG = logging.getLogger(__name__)


def initial_stats():
    return {
        "total": 0, "helmet": 0, "no_helmet": 0, "unknown": 0, "alerts": 0,
        "unverified_heads": 0, "compliance_pct": None, "frames_processed": 0, "source_ms": 0, "source_fps": None,
        "fps": None, "inference_ms": None, "frame_publish_ms": None, "alert_display_ms": None,
    }


class SessionConflict(Exception):
    pass


class Session:
    def __init__(self, settings, store, detector_factory=YoloDetector):
        self.settings = settings
        self.store = store
        self.detector_factory = detector_factory
        self.lock = Lock()
        self.thread = None
        self.cancel = Event()
        self.revision = 0
        self._clear()

    def _clear(self):
        self.status = "idle"
        self.session_id = None
        self.source_name = None
        self.mode = self.settings.default_mode
        self.error = None
        self.stats = initial_stats()
        self.events = deque(maxlen=100)
        self.pending = {}
        self.awareness_until = 0
        self.jpeg = None
        self.frame_number = 0
        self.revision += 1

    def start(self, source, source_name, mode=None):
        with self.lock:
            if self.status in ACTIVE:
                raise SessionConflict("Une session est déjà active.")
            self._clear()
            self.session_id = str(uuid4())
            self.source_name = source_name
            self.mode = mode or self.settings.default_mode
            self.status = "starting"
            self.cancel = Event()
            self.thread = Thread(target=self._run, args=(source, self.cancel), daemon=True)
            self.thread.start()
            return self.session_id

    def stop(self):
        with self.lock:
            if self.status in {"starting", "running"}:
                self.status = "stopping"
                self.cancel.set()
                self.revision += 1

    def reset(self):
        with self.lock:
            if self.status in ACTIVE:
                raise SessionConflict("Arrêtez la session avant de la réinitialiser.")
            self._clear()

    def close(self):
        self.stop()
        if self.thread is not None:
            self.thread.join(timeout=7)

    def snapshot(self):
        with self.lock:
            return {
                "type": "snapshot", "revision": self.revision, "session_id": self.session_id,
                "state": self.status, "source": self.source_name, "mode": self.mode, "stats": self.stats.copy(),
                "recent_events": list(self.events), "error": self.error,
                "frame_available": self.jpeg is not None,
                "awareness": {
                    "active": (self.status in {"running", "completed"} and perf_counter() < self.awareness_until),
                    "seconds": self.settings.awareness_seconds,
                },
            }

    def frame(self):
        with self.lock:
            return self.session_id, self.frame_number, self.status, self.jpeg

    def acknowledge(self, event_id):
        with self.lock:
            started = self.pending.pop(event_id, None)
            if started is not None:
                self.stats["alert_display_ms"] = round((perf_counter() - started) * 1000, 1)
                self.revision += 1

    def _run(self, source, cancel):
        capture = None
        failure = None
        try:
            if not self.settings.model_present(self.mode):
                raise ValueError("Poids YOLO introuvables. Lancez scripts/get_assets.py.")
            capture = cv2.VideoCapture(str(source) if isinstance(source, Path) else source)
            success, image = capture.read()
            if not capture.isOpened() or not success:
                raise ValueError("La source ne contient aucune image vidéo lisible.")
            fps = capture.get(cv2.CAP_PROP_FPS)
            is_file = isinstance(source, Path)
            valid_fps = math.isfinite(fps) and 1 <= fps <= 240
            fps = fps if valid_fps else 25.0
            detector = self.detector_factory(
                self.settings.model, self.settings.device,
                640 if self.mode == "helmet_regions" else self.settings.image_size,
                self.settings.torch_threads,
                None if self.mode == "helmet_regions" else self.settings.rider_model,
            )
            if self.mode == "hybrid":
                detector = HybridDetector(detector, self.settings.hybrid_model, self.settings.device)
            if cancel.is_set():
                return
            tracks = TrackState(self.session_id, self.settings.confidence, self.settings.confirm_frames,
                                allow_alerts=self.mode != "helmet_regions")
            with self.lock:
                if cancel.is_set():
                    return
                self.status = "running"
                self.stats["source_fps"] = round(fps, 2) if valid_fps else None
                self.revision += 1

            origin = perf_counter()
            timing_window = deque(maxlen=30)
            frame_no = 1
            while success and not cancel.is_set():
                source_ms = (frame_no - 1) * self.settings.stride * 1000 / fps
                if is_file and cancel.wait(max(0, origin + source_ms / 1000 - perf_counter())):
                    break
                captured = perf_counter()
                if not is_file:
                    source_ms = (captured - origin) * 1000
                detections = detector.infer(image)
                inference_done = perf_counter()
                alerts = []
                for detection in detections:
                    status, alert = tracks.observe(detection, frame_no, inference_done, source_ms)
                    annotate(image, detection, status)
                    if alert is not None:
                        self.store.save(alert)
                        alerts.append(alert)
                unverified = getattr(detector, "unverified_heads", ())
                for head in unverified:
                    annotate_unverified(image, head)
                height, width = image.shape[:2]
                longest_edge = max(width, height)
                if longest_edge > 1280:
                    scale = 1280 / longest_edge
                    image = cv2.resize(image, (round(width * scale), round(height * scale)), interpolation=cv2.INTER_AREA)
                ok, jpeg_data = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 82])
                if not ok:
                    raise RuntimeError("Échec d’encodage du flux annoté.")
                jpeg = jpeg_data.tobytes()
                counts = tracks.counts()
                if self.mode == "helmet_regions":
                    counts["compliance_pct"] = None
                counts["unverified_heads"] = len(unverified)
                with self.lock:
                    published = perf_counter()
                    timing_window.append(published)
                    measured_fps = (len(timing_window) - 1) / (published - timing_window[0]) if len(timing_window) > 1 else None
                    self.stats.update(counts, frames_processed=frame_no, source_ms=round(source_ms),
                                      fps=round(measured_fps, 1) if measured_fps is not None else None,
                                      inference_ms=round((inference_done - captured) * 1000, 1),
                                      frame_publish_ms=round((published - captured) * 1000, 1))
                    self.jpeg = jpeg
                    self.frame_number = frame_no
                    for alert in alerts:
                        if len(self.events) == self.events.maxlen:
                            self.pending.pop(self.events[-1]["event_id"], None)
                        self.events.appendleft(alert)
                        self.pending[alert["event_id"]] = inference_done
                        self.awareness_until = published + self.settings.awareness_seconds
                    self.revision += 1
                for _ in range(self.settings.stride - 1):
                    if not capture.grab():
                        break
                if cancel.is_set():
                    break
                success, image = capture.read()
                frame_no += 1
            if not is_file and not cancel.is_set():
                raise ValueError("Le flux webcam s’est interrompu.")
        except ValueError as error:
            failure = str(error)
        except Exception:
            LOG.exception("Erreur pendant le traitement vidéo")
            failure = "Le moteur vidéo a échoué. Consultez le terminal du serveur."
        finally:
            if capture is not None:
                capture.release()
            if isinstance(source, Path):
                try:
                    source.unlink(missing_ok=True)
                except OSError:
                    LOG.exception("Impossible de supprimer la vidéo temporaire")
            with self.lock:
                self.error = failure
                self.status = "error" if failure else "stopped" if cancel.is_set() else "completed"
                self.revision += 1
