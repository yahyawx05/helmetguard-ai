from dataclasses import replace
from time import monotonic, sleep
from uuid import uuid4

import cv2
import numpy as np
from fastapi.testclient import TestClient

from ai.detector import Detection, HelmetStatus, associate_heads, on_motorcycle
from backend.config import Settings
from backend.main import create_app
from backend.temporal import TrackState


def test_temporal_confirmation_and_deduplication():
    track = Detection(7, (1, 1, 15, 15), HelmetStatus.NO_HELMET, 0.9)
    uncertain = replace(track, confidence=0.2)
    states = TrackState(str(uuid4()), 0.45, 3)
    for frame in (1, 2):
        assert states.observe(track, frame, frame / 10, frame * 100) == (HelmetStatus.UNKNOWN, None)
    assert states.observe(uncertain, 3, 0.3, 300) == (HelmetStatus.UNKNOWN, None)
    assert states.observe(track, 4, 0.4, 400)[1] is None
    assert states.observe(track, 5, 0.5, 500)[1] is None
    status, event = states.observe(track, 6, 0.6, 600)
    assert status == HelmetStatus.NO_HELMET
    assert event["track_id"] == 7 and event["confirmation_ms"] == 200.0
    assert states.observe(track, 7, 0.7, 700)[1] is None
    states.observe(replace(uncertain, track_id=8), 7, 0.7, 700)
    assert states.counts() == {
        "total": 2, "helmet": 0, "no_helmet": 1, "unknown": 1,
        "compliance_pct": 0.0, "alerts": 1,
    }


def test_rider_and_head_are_associated_once():
    first = (1, (0, 0, 50, 100), 0.9)
    second = (2, (20, 0, 70, 100), 0.8)
    assert on_motorcycle(first[1], (0, 55, 85, 115))
    assert not on_motorcycle(first[1], (75, 55, 100, 95))
    ambiguous = Detection(None, (29, 8, 41, 23), HelmetStatus.NO_HELMET, 0.9)
    assert all(d.helmet_status == HelmetStatus.UNKNOWN for d in associate_heads([first, second], [ambiguous]))
    distinct = replace(ambiguous, xyxy=(17, 8, 32, 23))
    one, two = associate_heads([first, second], [distinct])
    assert one.helmet_status == HelmetStatus.NO_HELMET
    assert two.helmet_status == HelmetStatus.UNKNOWN


class TestDetector:
    __test__ = False

    def __init__(self, *_):
        pass

    def infer(self, _):
        return [
            Detection(5, (12, 14, 48, 60), HelmetStatus.NO_HELMET, 0.91),
            Detection(6, (63, 14, 95, 60), HelmetStatus.HELMET, 0.92),
            Detection(7, (4, 4, 9, 9), HelmetStatus.HELMET, 0.21),
        ]


def fixture_inputs(tmp_path):
    model = tmp_path / "fixture.pt"
    model.touch()
    path = tmp_path / "fixture.mp4"
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 10, (100, 80))
    if not writer.isOpened():
        raise RuntimeError("Le codec de test OpenCV est indisponible.")
    for _ in range(15):
        writer.write(np.zeros((80, 100, 3), np.uint8))
    writer.release()
    settings = Settings(
        model=model,
        rider_model=model,
        hybrid_model=tmp_path / "missing-hybrid.onnx",
        data=tmp_path / "data",
        stride=2,
    )
    return settings, {"file": ("fixture.mp4", path.read_bytes())}


def wait_until(client, states):
    deadline = monotonic() + 4
    while monotonic() < deadline:
        snapshot = client.get("/api/stats").json()
        if snapshot["state"] in states:
            return snapshot
        sleep(0.03)
    raise AssertionError(f"État attendu parmi {states}, dernier état : {snapshot['state']}")


def test_upload_video_ws_and_history(tmp_path):
    settings, fixture = fixture_inputs(tmp_path)
    app = create_app(settings, TestDetector)
    with TestClient(app) as client, client.websocket_connect("/ws/live") as ws:
        assert ws.receive_json()["state"] == "idle"
        response = client.post("/api/session/start", files=fixture)
        assert response.status_code == 202
        session_id = response.json()["session_id"]
        assert client.post("/api/session/start", files=fixture).status_code == 409
        assert client.post("/api/session/reset").status_code == 409
        snapshot = ws.receive_json()
        while not snapshot["recent_events"]:
            assert snapshot["state"] not in {"completed", "error"}
            snapshot = ws.receive_json()
        assert snapshot["awareness"]["active"]
        assert snapshot["stats"]["compliance_pct"] == 50
        assert snapshot["stats"]["unknown"] == 1
        event_id = snapshot["recent_events"][0]["event_id"]
        ws.send_json({"type": "event_displayed", "event_id": event_id})
        done = wait_until(client, {"completed"})
        assert done["stats"]["alerts"] == 1
        assert done["stats"]["fps"] > 0
        assert done["stats"]["alert_display_ms"] is not None
        archive = client.get("/api/events", params={"session_id": session_id}).json()["events"]
        assert [event["event_id"] for event in archive] == [event_id]
        stream = client.get("/api/video", params={"session_id": session_id})
        assert stream.headers["content-type"].startswith("multipart/x-mixed-replace")
        assert b"\xff\xd8" in stream.content
        assert client.post("/api/session/reset").json()["state"] == "idle"
        assert client.get("/api/events").json()["events"] == archive
        assert not list(settings.data.glob("upload-*"))
    with TestClient(create_app(settings, TestDetector)) as restarted:
        assert restarted.get("/api/events").json()["events"] == archive


def test_invalid_source_and_stop(tmp_path):
    settings, fixture = fixture_inputs(tmp_path)
    with TestClient(create_app(settings, TestDetector)) as client:
        assert client.post("/api/session/start").status_code == 400
        assert client.post("/api/session/start", files={"file": ("file.txt", b"x")}).status_code == 415
        assert client.post("/api/session/start", files={"file": ("bad.mp4", b"x")}).status_code == 202
        assert wait_until(client, {"error"})["error"]
        assert client.post("/api/session/start", files=fixture).status_code == 202
        wait_until(client, {"running"})
        client.post("/api/session/stop")
        assert wait_until(client, {"stopped"})["state"] == "stopped"
        assert client.post("/api/session/reset").json()["state"] == "idle"


def test_head_mode_never_saves_road_alerts(tmp_path):
    settings, fixture = fixture_inputs(tmp_path)
    with TestClient(create_app(settings, TestDetector)) as client:
        assert client.get("/health").json()["modes"]["helmet_regions"]
        assert client.post("/api/session/start?mode=helmet_regions", files=fixture).status_code == 202
        done = wait_until(client, {"completed"})
        assert done["mode"] == "helmet_regions"
        assert done["stats"]["no_helmet"] == 1
        assert done["stats"]["alerts"] == 0
        assert done["stats"]["compliance_pct"] is None
        assert client.get("/api/events").json()["events"] == []
        assert client.post("/api/session/start?mode=invalid", files=fixture).status_code == 422
        assert client.post("/api/session/start?mode=hybrid", files=fixture).status_code == 503
        assert not list(settings.data.glob("upload-*"))



def test_hybrid_mode_unverified_heads_do_not_create_alerts(tmp_path, monkeypatch):
    from ai.hybrid import UnverifiedHead
    import backend.session as sessions

    settings, fixture = fixture_inputs(tmp_path)
    monkeypatch.setattr(Settings, "modes", lambda self: {
        "riders": True, "hybrid": True, "helmet_regions": True,
    })

    class FakeHybrid:
        def __init__(self, *_):
            self.unverified_heads = []

        def infer(self, _):
            self.unverified_heads = [UnverifiedHead(
                Detection(None, (12, 14, 30, 32), HelmetStatus.NO_HELMET, .95), True
            )]
            return []

    monkeypatch.setattr(sessions, "HybridDetector", FakeHybrid)
    with TestClient(create_app(settings, TestDetector)) as client:
        assert client.post("/api/session/start?mode=hybrid", files=fixture).status_code == 202
        done = wait_until(client, {"completed"})
        assert done["mode"] == "hybrid"
        assert done["stats"]["unverified_heads"] == 1
        assert done["stats"]["total"] == done["stats"]["alerts"] == 0
        assert client.get("/api/events").json()["events"] == []
