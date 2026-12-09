from backend.main import create_app
from backend.config import Settings
from ai.v4_safe import V4SafeDetector


def create_final():
    return create_app(
        Settings.from_env(),
        detector_factory=V4SafeDetector
    )
