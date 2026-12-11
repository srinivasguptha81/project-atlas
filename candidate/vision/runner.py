import argparse
import json
import math
import os
import time
from pathlib import Path
from typing import Iterator, Tuple

import cv2
import numpy as np

from grounder import VisionGrounder
from segmenter_tracker import SegmenterTracker


def load_dotenv(env_path: Path) -> None:
    if not env_path.exists():
        return
    for line in env_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


def iter_video_frames(video_path: str) -> Tuple[Iterator[Tuple[np.ndarray, float]], float]:
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {video_path}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0

    def _gen():
        idx = 0
        try:
            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                ts_ms = (idx / fps) * 1000.0
                yield frame, ts_ms
                idx += 1
        finally:
            cap.release()

    return _gen(), fps


def iter_live_frames(source: str, max_frames: int = 300) -> Tuple[Iterator[Tuple[np.ndarray, float]], float]:
    p = Path(source)
    if p.is_dir():
        files = sorted([f for f in p.iterdir() if f.suffix.lower() in (".png", ".jpg", ".jpeg", ".bmp")])
        if not files:
            raise RuntimeError(f"No image frames found in {source}")

        def _dir_gen():
            t0 = time.perf_counter()
            for f in files:
                img = cv2.imread(str(f))
                if img is not None:
                    yield img, (time.perf_counter() - t0) * 1000.0

        return _dir_gen(), 30.0

    cam_idx = int(source) if source.isdigit() else source
    cap = cv2.VideoCapture(cam_idx)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open live source: {source}")

    def _cam_gen():
        t0 = time.perf_counter()
        count = 0
        try:
            while count < max_frames:
                ok, frame = cap.read()
                if not ok:
                    break
                yield frame, (time.perf_counter() - t0) * 1000.0
                count += 1
        finally:
            cap.release()

    return _cam_gen(), 30.0


def draw_overlay(frame: np.ndarray, res: dict) -> np.ndarray:
    vis = frame.copy()
    h, w = vis.shape[:2]
    mask = res.get("_mask_work")
    if mask is not None:
        if mask.shape[:2] != (h, w):
            mask = cv2.resize(mask, (w, h), interpolation=cv2.INTER_NEAREST)
        overlay = vis.copy()
        overlay[mask > 0] = (0, 220, 120)
        vis = cv2.addWeighted(overlay, 0.35, vis, 0.65, 0)
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(vis, contours, -1, (0, 255, 160), 2)

    if res["bbox"] is not None:
        x, y, bw, bh = res["bbox"]
        cv2.rectangle(vis, (x, y), (x + bw, y + bh), (255, 200, 0), 2)

    if res["centroid_px"] is not None:
        cx, cy = int(round(res["centroid_px"][0])), int(round(res["centroid_px"][1]))
        cv2.drawMarker(vis, (cx, cy), (0, 0, 255), cv2.MARKER_CROSS, 18, 2)
        if res["orientation_deg"] is not None:
            rad = math.radians(res["orientation_deg"])
            ex = int(round(cx + 45 * math.cos(rad)))
            ey = int(round(cy + 45 * math.sin(rad)))
            cv2.arrowedLine(vis, (cx, cy), (ex, ey), (255, 0, 255), 2, tipLength=0.25)

    color = (0, 200, 0) if res["status"] == "TRACKING" else ((0, 180, 255) if res["status"] == "REACQUIRING" else (0, 0, 255))
    cv2.putText(vis, f"{res['status']} | {res['fps_instant']:.1f} FPS", (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.75, color, 2)
    return vis


def run_pipeline(prompt: str, video: str = None, live: str = None, out_dir: str = "candidate/vision/out", offline: bool = False, preview: bool = False) -> Path:
    load_dotenv(Path(__file__).parent / ".env")
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    if video:
        frame_iter, fps = iter_video_frames(video)
    elif live is not None:
        frame_iter, fps = iter_live_frames(live)
    else:
        raise ValueError("Provide either --video or --live")

    tracker = SegmenterTracker(grounder=VisionGrounder(force_offline=offline))
    tracks_file = out_path / "tracks.jsonl"
    video_out = out_path / "annotated.mp4"
    writer = None

    try:
        with tracks_file.open("w", encoding="utf-8") as f:
            for frame, ts_ms in frame_iter:
                res = tracker.process_frame(frame, ts_ms, prompt)
                vis = draw_overlay(frame, res)

                if writer is None:
                    h, w = vis.shape[:2]
                    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
                    writer = cv2.VideoWriter(str(video_out), fourcc, fps, (w, h))
                writer.write(vis)

                if preview:
                    cv2.imshow("ATLAS Level 3 Vision", vis)
                    if cv2.waitKey(1) & 0xFF == 27:
                        break

                serializable = {k: v for k, v in res.items() if k != "_mask_work"}
                f.write(json.dumps(serializable) + "\n")
    finally:
        tracker.close()
        if writer is not None:
            writer.release()
        if preview:
            cv2.destroyAllWindows()

    return tracks_file


def main() -> None:
    ap = argparse.ArgumentParser(description="ATLAS Level 3 Prompt-Driven Segmentation & Localization")
    ap.add_argument("--prompt", required=True, help="Plain-English object description")
    ap.add_argument("--video", help="Path to input video file")
    ap.add_argument("--live", help="Camera index (e.g. 0), stream URL, or directory of frames")
    ap.add_argument("--out-dir", default="candidate/vision/out", help="Output directory")
    ap.add_argument("--offline", action="store_true", help="Force offline local grounding")
    ap.add_argument("--preview", action="store_true", help="Show live preview window")
    args = ap.parse_args()
    run_pipeline(args.prompt, args.video, args.live, args.out_dir, args.offline, args.preview)


if __name__ == "__main__":
    main()
