import json
import statistics
import time
from pathlib import Path

import cv2
import numpy as np

from grounder import VisionGrounder
from runner import run_pipeline
from segmenter_tracker import SegmenterTracker, extract_mask_geometry


def test_mask_geometry():
    mask = np.zeros((480, 640), dtype=np.uint8)
    center = (310, 215)
    size = (120, 44)
    angle_deg = 32.0
    box = cv2.boxPoints((center, size, angle_deg))
    cv2.fillPoly(mask, [np.int32(np.round(box))], 255)

    geom = extract_mask_geometry(mask)
    assert geom is not None
    cx, cy = geom["centroid_px"]
    assert abs(cx - center[0]) < 1.5, f"cx mismatch: {cx}"
    assert abs(cy - center[1]) < 1.5, f"cy mismatch: {cy}"
    expected_area = size[0] * size[1]
    assert abs(geom["area_px"] - expected_area) / expected_area < 0.03, f"area mismatch: {geom['area_px']}"
    assert abs(geom["orientation_deg"] - angle_deg) < 2.0, f"angle mismatch: {geom['orientation_deg']}"
    print(f"[PASS] Mask geometry unit test: centroid=({cx}, {cy}), area={geom['area_px']}, angle={geom['orientation_deg']} deg")


def make_test_video(path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(path), fourcc, 30.0, (640, 480))
    for i in range(90):
        frame = np.full((480, 640, 3), (38, 42, 48), dtype=np.uint8)
        # Distractor blue box on right
        cv2.rectangle(frame, (470, 300), (540, 370), (200, 80, 30), -1)
        # Target red rotated mug/block absent during frames 35..54
        if not (35 <= i <= 54):
            cx = int(120 + i * 4.0)
            cy = int(240 + 40 * np.sin(i * 0.1))
            box = cv2.boxPoints(((cx, cy), (80, 42), 25.0))
            cv2.fillPoly(frame, [np.int32(np.round(box))], (25, 30, 225))
        writer.write(frame)
    writer.release()


def test_end_to_end_and_absence():
    sample_video = Path("candidate/vision/out/sample_test.mp4")
    make_test_video(sample_video)
    tracks_file = run_pipeline(
        prompt="the red object near the left edge",
        video=str(sample_video),
        out_dir="candidate/vision/out",
        offline=True,
        preview=False,
    )
    records = [json.loads(line) for line in tracks_file.read_text(encoding="utf-8").splitlines()]
    assert len(records) == 90
    early_track = any(r["status"] == "TRACKING" and r["area_px"] > 0 for r in records[:30])
    lost_seen = any(r["status"] == "LOST" and r["area_px"] == 0 for r in records[35:55])
    reacquired = any(r["status"] == "TRACKING" and r["area_px"] > 0 for r in records[60:])
    assert early_track and lost_seen and reacquired, "Failed TRACKING -> LOST -> TRACKING check"
    assert Path("candidate/vision/out/annotated.mp4").exists()
    print("[PASS] End-to-end video test: verified TRACKING -> LOST (area=0) -> TRACKING re-acquisition")


def benchmark_fps():
    frame = np.full((480, 640, 3), (38, 42, 48), dtype=np.uint8)
    cv2.rectangle(frame, (180, 180), (260, 240), (25, 30, 225), -1)
    tracker = SegmenterTracker(grounder=VisionGrounder(force_offline=True))
    latencies_ms = []
    try:
        for i in range(120):
            t0 = time.perf_counter()
            tracker.process_frame(frame, i * 33.3, "the red object")
            latencies_ms.append((time.perf_counter() - t0) * 1000.0)
    finally:
        tracker.close()

    avg_ms = statistics.mean(latencies_ms)
    p95_ms = sorted(latencies_ms)[int(0.95 * len(latencies_ms))]
    fps = 1000.0 / avg_ms
    assert fps >= 15.0, f"FPS too low: {fps:.1f}"
    print(f"[PASS] CPU Benchmark (120 frames, 640x480): avg={avg_ms:.2f} ms | p95={p95_ms:.2f} ms | sustained={fps:.1f} FPS")


if __name__ == "__main__":
    test_mask_geometry()
    test_end_to_end_and_absence()
    benchmark_fps()
