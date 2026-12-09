import asyncio
import logging
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal
from uuid import UUID, uuid4

from fastapi import FastAPI, File, HTTPException, Query, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles
from starlette.concurrency import run_in_threadpool

from ai.detector import YoloDetector
from backend.config import Settings
from backend.session import ACTIVE, Session, SessionConflict
from backend.store import EventStore

FRONTEND = Path(__file__).resolve().parents[1] / "frontend"
VIDEO_EXTENSIONS = {".mp4", ".mov", ".avi", ".mkv", ".webm", ".ogv"}
LOG = logging.getLogger(__name__)


def create_app(settings=None, detector_factory=YoloDetector):
    settings = settings or Settings.from_env()

    @asynccontextmanager
    async def lifespan(app):
        settings.data.mkdir(parents=True, exist_ok=True)
        app.state.store = EventStore(settings.data / "events.sqlite3")
        app.state.session = Session(settings, app.state.store, detector_factory)
        yield
        await run_in_threadpool(app.state.session.close)

    app = FastAPI(title="HelmetGuard AI", version="0.1.0", lifespan=lifespan)
    app.mount("/assets", StaticFiles(directory=FRONTEND), name="assets")

    @app.get("/", include_in_schema=False)
    def dashboard():
        return FileResponse(FRONTEND / "index.html")

    @app.get("/health")
    def health():
        return {"status": "ok", "model_present": settings.model_present(),
                "camera_configured": settings.camera_index is not None, "device": settings.device,
                "mode": settings.default_mode, "modes": settings.modes()}

    @app.get("/api/stats")
    def stats():
        return app.state.session.snapshot()

    @app.get("/api/events")
    def events(limit: int = Query(30, ge=1, le=100), session_id: UUID | None = None):
        return {"events": app.state.store.list(limit, str(session_id) if session_id else None)}

    @app.post("/api/session/start", status_code=202)
    async def start(file: UploadFile | None = File(None),
                    mode: Literal["riders", "hybrid", "helmet_regions"] | None = Query(None)):
        mode = mode or settings.default_mode
        if file is None:
            if mode != "riders":
                raise HTTPException(400, "La webcam est réservée au mode temps réel.")
            if settings.camera_index is None:
                raise HTTPException(400, "Sélectionnez une vidéo ou configurez HG_CAMERA.")
            return start_session(settings.camera_index, "Webcam locale", mode)

        original_name = (file.filename or "").replace("\\", "/").rsplit("/", 1)[-1]
        extension = Path(original_name).suffix.lower()
        if extension not in VIDEO_EXTENSIONS:
            await file.close()
            raise HTTPException(415, "Format vidéo non accepté.")
        path = settings.data / f"upload-{uuid4()}{extension}"
        started = False
        try:
            await run_in_threadpool(copy_upload, file.file, path, settings.upload_mb * 1024 * 1024)
            response = start_session(path, original_name[:150], mode)
            started = True
            return response
        finally:
            await file.close()
            if not started:
                path.unlink(missing_ok=True)

    def start_session(source, source_name, mode):
        if not settings.model_present(mode):
            raise HTTPException(503, "Poids YOLO introuvables. Lancez scripts/get_assets.py.")
        try:
            session_id = app.state.session.start(source, source_name, mode)
        except SessionConflict as error:
            raise HTTPException(409, str(error)) from error
        return {"session_id": session_id}

    @app.post("/api/session/stop")
    def stop():
        app.state.session.stop()
        return app.state.session.snapshot()

    @app.post("/api/session/reset")
    def reset():
        try:
            app.state.session.reset()
        except SessionConflict as error:
            raise HTTPException(409, str(error)) from error
        return app.state.session.snapshot()

    @app.get("/api/frame", include_in_schema=False)
    def last_frame(session_id: UUID):
        current, _, _, jpeg = app.state.session.frame()
        if current != str(session_id) or jpeg is None:
            raise HTTPException(404, "Image indisponible.")
        return Response(jpeg, media_type="image/jpeg", headers={"Cache-Control": "no-store"})

    @app.get("/api/video")
    async def video(session_id: UUID):
        session = app.state.session
        if session.frame()[0] != str(session_id):
            raise HTTPException(404, "Session introuvable.")

        async def frames():
            previous = 0
            while True:
                current, number, state, jpeg = session.frame()
                if current != str(session_id):
                    break
                if number != previous and jpeg is not None:
                    previous = number
                    yield b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + jpeg + b"\r\n"
                if state not in ACTIVE:
                    break
                await asyncio.sleep(0.035)

        return StreamingResponse(frames(), media_type="multipart/x-mixed-replace; boundary=frame",
                                 headers={"Cache-Control": "no-store"})

    @app.websocket("/ws/live")
    async def live(socket: WebSocket):
        await socket.accept()
        previous = None
        delivered = set()
        current_session = None
        try:
            while True:
                snapshot = app.state.session.snapshot()
                fingerprint = (snapshot["revision"], snapshot["awareness"]["active"])
                if current_session != snapshot["session_id"]:
                    delivered.clear()
                    current_session = snapshot["session_id"]
                if fingerprint != previous:
                    await socket.send_json(snapshot)
                    delivered.update(event["event_id"] for event in snapshot["recent_events"])
                    previous = fingerprint
                try:
                    message = await asyncio.wait_for(socket.receive_json(), timeout=0.1)
                except TimeoutError:
                    continue
                event_id = message.get("event_id") if isinstance(message, dict) else None
                if isinstance(event_id, str) and message.get("type") == "event_displayed" and event_id in delivered:
                    delivered.remove(event_id)
                    app.state.session.acknowledge(event_id)
        except (WebSocketDisconnect, ValueError):
            return

    return app


def copy_upload(source, path, maximum):
    size = 0
    with path.open("xb") as destination:
        while chunk := source.read(1024 * 1024):
            size += len(chunk)
            if size > maximum:
                raise HTTPException(413, "La vidéo dépasse la taille maximale configurée.")
            destination.write(chunk)
    if not size:
        raise HTTPException(400, "La vidéo est vide.")


app = create_app()
