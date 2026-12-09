from backend.main import create_app
from backend.config import Settings
from ai.v4_context import V4ContextDetector


def create_preview():
    return create_app(
        Settings.from_env(),
        detector_factory=V4ContextDetector
    )
