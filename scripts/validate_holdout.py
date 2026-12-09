import httpx
import json
import csv
import time
from pathlib import Path

BASE = "http://127.0.0.1:8001"
SOURCE = Path("samples/holdout")
OUTPUT = Path("outputs/evaluation/holdout")

OUTPUT.mkdir(parents=True, exist_ok=True)

extensions = {".mp4", ".mov", ".avi", ".mkv", ".webm", ".ogv"}

videos = sorted(
    p for p in SOURCE.iterdir()
    if p.is_file() and p.suffix.lower() in extensions
)

if not videos:
    raise SystemExit("No videos in samples/holdout")

results = []

with httpx.Client(base_url=BASE, timeout=120) as client:

    health = client.get("/health")
    health.raise_for_status()

    for i, video in enumerate(videos, 1):

        print(f"\n===== {i}/{len(videos)} : {video.name} =====")

        start = time.monotonic()

        with video.open("rb") as f:

            response = client.post(
                "/api/session/start",
                params={"mode": "hybrid"},
                files={"file": (video.name, f)}
            )

        response.raise_for_status()
        session_id = response.json()["session_id"]

        observations = []

        while True:

            response = client.get("/api/stats")
            response.raise_for_status()

            snapshot = response.json()

            if snapshot["session_id"] != session_id:
                raise RuntimeError("Unexpected session")

            observations.append(snapshot)

            if snapshot["state"] == "completed":
                break

            if snapshot["state"] in ("error", "stopped"):
                raise RuntimeError(str(snapshot))

            if time.monotonic() - start > 300:
                client.post("/api/session/stop")
                raise TimeoutError(video.name)

            time.sleep(0.5)

        response = client.get(
            "/api/events",
            params={
                "session_id": session_id,
                "limit": 100
            }
        )

        response.raise_for_status()
        events = response.json()["events"]

        s = snapshot["stats"]

        row = {
            "video": video.name,
            "frames": s["frames_processed"],
            "total": s["total"],
            "helmet": s["helmet"],
            "no_helmet": s["no_helmet"],
            "unknown": s["unknown"],
            "max_unverified_heads": max(
                x["stats"].get("unverified_heads", 0)
                for x in observations
            ),
            "alerts": s["alerts"],
            "stored_events": len(events),
            "fps": s["fps"],
            "duration_seconds": round(
                time.monotonic() - start, 2
            )
        }

        results.append(row)

        (OUTPUT / f"{video.name}.json").write_text(
            json.dumps({
                "result": row,
                "snapshot": snapshot,
                "observations": observations,
                "events": events
            }, indent=2)
        )

        with (OUTPUT / "summary.csv").open("w", newline="") as f:
            writer = csv.DictWriter(
                f, fieldnames=list(results[0])
            )
            writer.writeheader()
            writer.writerows(results)

        print(json.dumps(row, indent=2))

print("\n===== HOLDOUT TEST COMPLETE =====")
print("Videos tested:", len(results))
