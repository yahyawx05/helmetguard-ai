import argparse
import hashlib
import shutil
from pathlib import Path
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parents[1]
ASSETS = {
    "small": (
        "models/helmet-small.pt",
        "https://huggingface.co/nnsohamnn/helmet-detection-yolo11/resolve/main/yolov11s%2880%20epochs%29.pt",
        "511e40f72464ec997f40e083368b6dc2abc97bf34cfeaee7e065b9c57c12b01b",
    ),
    "medium": (
        "models/helmet-medium.pt",
        "https://huggingface.co/nnsohamnn/helmet-detection-yolo11/resolve/main/yolov11m%28100epochs%29.pt",
        "5769c45395a73739cb35cf28ed16e5d0acc3a0c90e1fac588fdb8a7403b3a930",
    ),
    "riders": (
        "models/rider-nano.pt",
        "https://github.com/ultralytics/assets/releases/download/v8.3.0/yolo11n.pt",
        "0ebbc80d4a7680d14987a577cd21342b65ecfd94632bd9a8da63ae6417644ee1",
    ),
    "saigon": (
        "samples/saigon.webm",
        "https://upload.wikimedia.org/wikipedia/commons/c/c6/Saigon_traffic-oVbn3HeLDA0.webm",
        "a132616757361db084f10de228163d2d75ed93c9fd5fc1e28ef942e74c01ae5f",
    ),
    "hanoi": (
        "samples/hanoi.ogv",
        "https://upload.wikimedia.org/wikipedia/commons/c/c4/Hanoi_traffic.ogv",
        "37c5cee5c687bbdf6d20cf754e1d1fbbc4e4f2368bd63fa321aae727e2996778",
    ),
}


def checksum(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def download(key):
    relative_path, url, expected = ASSETS[key]
    path = ROOT / relative_path
    if path.is_file() and checksum(path) == expected:
        print(f"Vérifié · {path.name} · {expected}")
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(f".{path.name}.part")
    try:
        request = Request(url, headers={"User-Agent": "HelmetGuard AI academic demo/0.1"})
        with urlopen(request, timeout=60) as remote, partial.open("wb") as local:
            shutil.copyfileobj(remote, local)
        actual = checksum(partial)
        if actual != expected:
            raise RuntimeError(f"Somme de contrôle inattendue pour {key} : {actual}")
        partial.replace(path)
        print(f"Téléchargé · {path.name} · {actual}")
    finally:
        partial.unlink(missing_ok=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Télécharger les poids ou la vidéo en vérifiant SHA-256.")
    parser.add_argument("--model", choices=["small", "medium", "none"], default="small")
    parser.add_argument("--sample", choices=["saigon", "hanoi", "none"], default="none")
    parser.add_argument("--head-only", action="store_true", help="Ne pas télécharger YOLO11n COCO.")
    args = parser.parse_args()
    for asset in (args.model, args.sample):
        if asset != "none":
            download(asset)
    if args.model != "none" and not args.head_only:
        download("riders")
