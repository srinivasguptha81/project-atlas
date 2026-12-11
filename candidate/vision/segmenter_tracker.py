import math
import time
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np

from grounder import AsyncGrounder, GroundingResult, VisionGrounder


def extract_mask_geometry(mask: np.ndarray) -> Optional[Dict[str, Any]]:
    """Compute centroid, tight AABB, principal-axis angle, and area directly from binary mask."""
    h, w = mask.shape[:2]
    m = cv2.moments(mask, binaryImage=True)
    area_px = int(round(m["m00"]))
    if area_px <= 0:
        return None

    cx = m["m10"] / m["m00"]
    cy = m["m01"] / m["m00"]

    # Principal-axis orientation from central second-order moments
    mu20 = m["mu20"]
    mu02 = m["mu02"]
    mu11 = m["mu11"]
    angle_rad = 0.5 * math.atan2(2.0 * mu11, mu20 - mu02)
    orientation_deg = math.degrees(angle_rad)

    x, y, bw, bh = cv2.boundingRect(mask)
    return {
        "centroid_px": [round(cx, 2), round(cy, 2)],
        "centroid_norm": [round(cx / w, 5), round(cy / h, 5)],
        "bbox": [int(x), int(y), int(bw), int(bh)],
        "orientation_deg": round(orientation_deg, 2),
        "area_px": area_px,
        "area_pct": round(100.0 * area_px / float(h * w), 3),
    }


class SegmenterTracker:
    """High-FPS local segmentation, morphological cleaning, and tracking pipeline."""

    def __init__(
        self,
        grounder: Optional[VisionGrounder] = None,
        work_width: int = 640,
        refresh_interval_ms: float = 2000.0,
        reacquire_interval_ms: float = 350.0,
        lost_patience: int = 3,
    ) -> None:
        self.grounder = grounder or VisionGrounder()
        self.async_grounder = AsyncGrounder(self.grounder)
        self.work_width = work_width
        self.refresh_interval_ms = refresh_interval_ms
        self.reacquire_interval_ms = reacquire_interval_ms
        self.lost_patience = lost_patience

        self._kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        self._frame_idx = 0
        self._last_ground_submit_ms = -1e9
        self._last_vlm_ts_ms: Optional[float] = None
        self._hsv_ranges: Optional[List[Tuple[Tuple[int, int, int], Tuple[int, int, int]]]] = None
        self._target_hist: Optional[np.ndarray] = None
        self._prev_centroid: Optional[Tuple[float, float]] = None
        self._prev_bbox: Optional[Tuple[int, int, int, int]] = None
        self._miss_count = 0
        self._status = "REACQUIRING"

    def close(self) -> None:
        self.async_grounder.close()

    def _apply_grounding(self, g: GroundingResult, frame_bgr: np.ndarray) -> None:
        self._last_vlm_ts_ms = g.timestamp_ms
        if g.hsv_ranges:
            self._hsv_ranges = g.hsv_ranges
        if not g.found or not g.bbox_norm:
            return

        h, w = frame_bgr.shape[:2]
        nx, ny, nw, nh = g.bbox_norm
        x = max(0, min(w - 1, int(nx * w)))
        y = max(0, min(h - 1, int(ny * h)))
        bw = max(4, min(w - x, int(nw * w)))
        bh = max(4, min(h - y, int(nh * h)))
        self._prev_bbox = (x, y, bw, bh)
        self._prev_centroid = (x + bw * 0.5, y + bh * 0.5)

        roi = frame_bgr[y : y + bh, x : x + bw]
        if roi.size > 0:
            hsv_roi = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
            hist = cv2.calcHist([hsv_roi], [0, 1], None, [18, 16], [0, 180, 0, 256])
            cv2.normalize(hist, hist, 0, 255, cv2.NORM_MINMAX)
            self._target_hist = hist

    def _segment_local(self, frame_bgr: np.ndarray) -> Optional[np.ndarray]:
        h, w = frame_bgr.shape[:2]
        hsv = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2HSV)

        if self._hsv_ranges:
            raw_mask = np.zeros((h, w), dtype=np.uint8)
            for lo, hi in self._hsv_ranges:
                raw_mask |= cv2.inRange(hsv, np.array(lo, dtype=np.uint8), np.array(hi, dtype=np.uint8))
        elif self._target_hist is not None:
            bp = cv2.calcBackProject([hsv], [0, 1], self._target_hist, [0, 180, 0, 256], 1.0)
            _, raw_mask = cv2.threshold(bp, 40, 255, cv2.THRESH_BINARY)
        else:
            return None

        # Restrict to search window when tracking smoothly
        if self._prev_bbox is not None and self._status == "TRACKING":
            px, py, pw, ph = self._prev_bbox
            pad_x = max(50, pw * 2)
            pad_y = max(50, ph * 2)
            x0, y0 = max(0, px - pad_x), max(0, py - pad_y)
            x1, y1 = min(w, px + pw + pad_x), min(h, py + ph + pad_y)
            win = np.zeros_like(raw_mask)
            win[y0:y1, x0:x1] = raw_mask[y0:y1, x0:x1]
            raw_mask = win

        # Morphological cleaning
        cleaned = cv2.morphologyEx(raw_mask, cv2.MORPH_OPEN, self._kernel)
        cleaned = cv2.morphologyEx(cleaned, cv2.MORPH_CLOSE, self._kernel)

        num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(cleaned)
        min_area = max(50, int(0.0004 * h * w))
        max_jump = 0.35 * math.hypot(w, h)

        best_idx = -1
        best_score = -1.0
        for i in range(1, num_labels):
            area = int(stats[i, cv2.CC_STAT_AREA])
            if area < min_area:
                continue
            cx, cy = float(centroids[i][0]), float(centroids[i][1])
            if self._prev_centroid is not None and self._status == "TRACKING":
                dist = math.hypot(cx - self._prev_centroid[0], cy - self._prev_centroid[1])
                if dist > max_jump:
                    continue
                score = area / (1.0 + 0.05 * dist)
            else:
                score = float(area)
            if score > best_score:
                best_score = score
                best_idx = i

        if best_idx < 0:
            return None

        out_mask = np.zeros((h, w), dtype=np.uint8)
        out_mask[labels == best_idx] = 255
        return out_mask

    def process_frame(self, frame: np.ndarray, timestamp_ms: float, description: str) -> Dict[str, Any]:
        t0 = time.perf_counter()
        orig_h, orig_w = frame.shape[:2]

        # Scale working frame for consistent high FPS on CPU
        if orig_w > self.work_width:
            scale = self.work_width / float(orig_w)
            work = cv2.resize(frame, (self.work_width, int(round(orig_h * scale))))
        else:
            scale = 1.0
            work = frame

        # Sync latest async grounding result without blocking
        latest_g = self.async_grounder.get_latest()
        if latest_g is not None and (self._last_vlm_ts_ms is None or latest_g.timestamp_ms > self._last_vlm_ts_ms):
            self._apply_grounding(latest_g, work)

        # Trigger async grounding on startup, periodic keyframes, or re-acquisition
        need_startup = self._last_vlm_ts_ms is None
        need_refresh = (timestamp_ms - self._last_ground_submit_ms) >= self.refresh_interval_ms
        need_reacquire = (
            self._status != "TRACKING"
            and (timestamp_ms - self._last_ground_submit_ms) >= self.reacquire_interval_ms
        )
        if need_startup or need_refresh or need_reacquire:
            if self.async_grounder.submit(work, description, timestamp_ms):
                self._last_ground_submit_ms = timestamp_ms

        # On frame 0 in offline mode, ensure immediate initialization if background hasn't finished
        if self._frame_idx == 0 and self._hsv_ranges is None and self._target_hist is None:
            g0 = self.grounder.ground(work, description, timestamp_ms)
            self._apply_grounding(g0, work)

        mask_work = self._segment_local(work)
        geom = extract_mask_geometry(mask_work) if mask_work is not None else None

        if geom is None:
            self._miss_count += 1
            if self._miss_count >= self.lost_patience:
                self._status = "LOST"
                self._prev_centroid = None
                self._prev_bbox = None
            else:
                self._status = "REACQUIRING"

            dt_s = max(1e-6, time.perf_counter() - t0)
            result = {
                "frame_idx": self._frame_idx,
                "timestamp_ms": round(timestamp_ms, 2),
                "status": self._status,
                "centroid_px": None,
                "centroid_norm": None,
                "bbox": None,
                "orientation_deg": None,
                "area_px": 0,
                "area_pct": 0.0,
                "fps_instant": round(1.0 / dt_s, 1),
                "vlm_sync_age_ms": round(timestamp_ms - self._last_vlm_ts_ms, 2) if self._last_vlm_ts_ms is not None else None,
                "_mask_work": None,
            }
            self._frame_idx += 1
            return result

        self._miss_count = 0
        self._status = "TRACKING"
        self._prev_centroid = (geom["centroid_px"][0], geom["centroid_px"][1])
        self._prev_bbox = tuple(geom["bbox"])

        # Map coordinates back to original resolution if scaled
        inv = 1.0 / scale
        cx_orig = round(geom["centroid_px"][0] * inv, 2)
        cy_orig = round(geom["centroid_px"][1] * inv, 2)
        bx, by, bw, bh = geom["bbox"]
        bbox_orig = [int(round(bx * inv)), int(round(by * inv)), int(round(bw * inv)), int(round(bh * inv))]
        area_orig = int(round(geom["area_px"] * inv * inv))

        dt_s = max(1e-6, time.perf_counter() - t0)
        result = {
            "frame_idx": self._frame_idx,
            "timestamp_ms": round(timestamp_ms, 2),
            "status": self._status,
            "centroid_px": [cx_orig, cy_orig],
            "centroid_norm": geom["centroid_norm"],
            "bbox": bbox_orig,
            "orientation_deg": geom["orientation_deg"],
            "area_px": area_orig,
            "area_pct": geom["area_pct"],
            "fps_instant": round(1.0 / dt_s, 1),
            "vlm_sync_age_ms": round(timestamp_ms - self._last_vlm_ts_ms, 2) if self._last_vlm_ts_ms is not None else None,
            "_mask_work": mask_work,
        }
        self._frame_idx += 1
        return result
