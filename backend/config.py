import os
from importlib.util import find_spec
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Settings:
    model: Path = Path("models/helmet-small.pt")
    rider_model: Path | None = Path("models/rider-nano.pt")
    data: Path = Path("data")
    device: str = "cpu"
    image_size: int = 640
    stride: int = 3
    confidence: float = 0.45
    confirm_frames: int = 3
    upload_mb: int = 150
    torch_threads: int = 4
    camera_index: int | None = None
    awareness_seconds: int = 8
    hybrid_model: Path = Path("models/candidates/helmet-compliance.onnx")

    @classmethod
    def from_env(cls):
        camera = os.getenv("HG_CAMERA")
        rider_model = os.getenv("HG_RIDER_MODEL", "models/rider-nano.pt")
        settings = cls(
            model=Path(os.getenv("HG_MODEL", "models/helmet-small.pt")),
            rider_model=Path(rider_model) if rider_model else None,
            data=Path(os.getenv("HG_DATA", "data")),
            device=os.getenv("HG_DEVICE", "cpu"),
            image_size=int(os.getenv("HG_IMGSZ", "640")),
            stride=int(os.getenv("HG_STRIDE", "3")),
            confidence=float(os.getenv("HG_THRESHOLD", "0.45")),
            confirm_frames=int(os.getenv("HG_CONFIRM_FRAMES", "3")),
            upload_mb=int(os.getenv("HG_UPLOAD_MB", "150")),
            torch_threads=int(os.getenv("HG_TORCH_THREADS", "4")),
            camera_index=None if not camera else int(camera),
            awareness_seconds=int(os.getenv("HG_AWARENESS_SECONDS", "8")),
            hybrid_model=Path(os.getenv("HG_HYBRID_MODEL", "models/candidates/helmet-compliance.onnx")),
        )
        if not 0.10 <= settings.confidence <= 1:
            raise ValueError("HG_THRESHOLD doit être compris entre 0.10 et 1.")
        if min(settings.stride, settings.upload_mb, settings.torch_threads, settings.awareness_seconds) < 1:
            raise ValueError("Les paramètres de fréquence, capacité et durée doivent être positifs.")
        if settings.confirm_frames < 2:
            raise ValueError("HG_CONFIRM_FRAMES doit être supérieur ou égal à 2.")
        if settings.image_size < 128 or settings.image_size % 32:
            raise ValueError("HG_IMGSZ doit être un multiple de 32 et valoir au moins 128.")
        if settings.camera_index is not None and settings.camera_index < 0:
            raise ValueError("HG_CAMERA doit être un indice positif ou nul.")
        return settings

    @property
    def default_mode(self):
        return "riders" if self.rider_model is not None else "helmet_regions"

    def modes(self):
        head = self.model.is_file()
        riders = head and self.rider_model is not None and self.rider_model.is_file()
        hybrid = riders and self.hybrid_model.is_file() and all(find_spec(n) is not None for n in ("onnxruntime", "onnx"))
        return {"riders": riders, "hybrid": hybrid, "helmet_regions": head}

    def model_present(self, mode=None):
        return self.modes().get(mode or self.default_mode, False)
