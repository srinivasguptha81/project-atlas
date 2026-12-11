import base64
import json
import os
import queue
import re
import threading
import time
import urllib.request
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np


COLOR_RANGES_HSV = {
    "red": [((0, 90, 70), (10, 255, 255)), ((170, 90, 70), (180, 255, 255))],
    "orange": [((11, 100, 80), (24, 255, 255))],
    "yellow": [((25, 90, 80), (36, 255, 255))],
    "green": [((37, 60, 50), (85, 255, 255))],
    "cyan": [((86, 60, 60), (102, 255, 255))],
    "blue": [((103, 70, 50), (130, 255, 255))],
    "purple": [((131, 60, 50), (165, 255, 255))],
    "silver": [((0, 0, 140), (180, 45, 240))],
    "white": [((0, 0, 200), (180, 40, 255))],
    "black": [((0, 0, 0), (180, 255, 50))],
}


@dataclass
class GroundingResult:
    found: bool
    bbox_norm: Optional[List[float]]  # [x, y, w, h] in [0, 1]
    hsv_ranges: Optional[List[Tuple[Tuple[int, int, int], Tuple[int, int, int]]]]
    label: str
    timestamp_ms: float
    source: str


def _parse_prompt_colors(prompt: str) -> List[str]:
    lower = prompt.lower()
    return [c for c in COLOR_RANGES_HSV if re.search(rf"\b{c}\b", lower)]


def _parse_region_hint(prompt: str) -> Optional[str]:
    lower = prompt.lower()
    if "left" in lower:
        return "left"
    if "right" in lower:
        return "right"
    if "top" in lower or "upper" in lower:
        return "top"
    if "bottom" in lower or "lower" in lower:
        return "bottom"
    return None


class VisionGrounder:
    """Pluggable VLM/LLM grounder with live REST API and offline fallback."""

    def __init__(self, force_offline: bool = False) -> None:
        self.api_url = os.environ.get("VISION_API_URL", "").strip()
        self.api_key = os.environ.get("VISION_API_KEY", "").strip()
        self.model = os.environ.get("VISION_MODEL", "gpt-4o-mini").strip()
        self.offline = force_offline or not (self.api_url and self.api_key)

    def ground(self, frame_bgr: np.ndarray, prompt: str, timestamp_ms: float) -> GroundingResult:
        if not self.offline:
            try:
                return self._ground_live_api(frame_bgr, prompt, timestamp_ms)
            except Exception as exc:
                print(f"[VisionGrounder] Live API fallback ({exc}); using local grounder.")
        return self._ground_offline(frame_bgr, prompt, timestamp_ms)

    def _ground_live_api(self, frame_bgr: np.ndarray, prompt: str, timestamp_ms: float) -> GroundingResult:
        h, w = frame_bgr.shape[:2]
        scale = min(1.0, 512.0 / max(h, w))
        small = cv2.resize(frame_bgr, (int(w * scale), int(h * scale))) if scale < 1.0 else frame_bgr
        ok, buf = cv2.imencode(".jpg", small, [cv2.IMWRITE_JPEG_QUALITY, 80])
        if not ok:
            raise RuntimeError("JPEG encode failed")
        b64 = base64.b64encode(buf.tobytes()).decode("ascii")

        sys_prompt = (
            'Locate the object matching the user description. Return ONLY strict JSON: '
            '{"found": true/false, "bbox_norm": [x, y, w, h]} with normalized [0,1] coords.'
        )

        if "generativelanguage.googleapis.com" in self.api_url:
            url = self.api_url
            if "key=" not in url:
                sep = "&" if "?" in url else "?"
                url = f"{url}{sep}key={self.api_key}"
            payload = {
                "contents": [{
                    "parts": [
                        {"text": f"{sys_prompt}\nTarget: {prompt}"},
                        {"inline_data": {"mime_type": "image/jpeg", "data": b64}},
                    ]
                }]
            }
            headers = {"Content-Type": "application/json"}
        else:
            url = self.api_url
            payload = {
                "model": self.model,
                "messages": [
                    {"role": "system", "content": sys_prompt},
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": f"Target: {prompt}"},
                            {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}},
                        ],
                    },
                ],
                "temperature": 0.0,
                "max_tokens": 150,
            }
            headers = {
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self.api_key}",
            }

        req = urllib.request.Request(
            url,
            data=json.dumps(payload).encode("utf-8"),
            headers=headers,
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=8.0) as resp:
            raw = json.loads(resp.read().decode("utf-8"))

        if "candidates" in raw:
            text = raw["candidates"][0]["content"]["parts"][0]["text"]
        else:
            text = raw["choices"][0]["message"]["content"]

        match = re.search(r"\{.*\}", text, re.DOTALL)
        if not match:
            raise ValueError(f"Non-JSON VLM response: {text[:120]}")
        parsed = json.loads(match.group(0))
        found = bool(parsed.get("found", False))
        bbox = parsed.get("bbox_norm")
        colors = _parse_prompt_colors(prompt)
        ranges = [r for c in colors for r in COLOR_RANGES_HSV[c]] if colors else None
        return GroundingResult(
            found=found and isinstance(bbox, list) and len(bbox) == 4,
            bbox_norm=bbox if found else None,
            hsv_ranges=ranges,
            label=prompt,
            timestamp_ms=timestamp_ms,
            source="live_api",
        )

    def _ground_offline(self, frame_bgr: np.ndarray, prompt: str, timestamp_ms: float) -> GroundingResult:
        h, w = frame_bgr.shape[:2]
        hsv = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2HSV)
        colors = _parse_prompt_colors(prompt)
        ranges = [r for c in colors for r in COLOR_RANGES_HSV[c]] if colors else []

        if ranges:
            mask = np.zeros((h, w), dtype=np.uint8)
            for lo, hi in ranges:
                mask |= cv2.inRange(hsv, np.array(lo, dtype=np.uint8), np.array(hi, dtype=np.uint8))
        else:
            # Saliency fallback: foreground objects with saturation or contrast against median background
            sat = hsv[:, :, 1]
            _, mask = cv2.threshold(sat, 55, 255, cv2.THRESH_BINARY)

        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)

        num_labels, _, stats, centroids = cv2.connectedComponentsWithStats(mask)
        hint = _parse_region_hint(prompt)
        best_idx = -1
        best_score = -1.0
        min_area = max(60, int(0.0005 * h * w))

        for i in range(1, num_labels):
            area = int(stats[i, cv2.CC_STAT_AREA])
            if area < min_area:
                continue
            cx, cy = centroids[i]
            score = float(area)
            if hint == "left":
                score *= max(0.1, 1.5 - (cx / w))
            elif hint == "right":
                score *= max(0.1, 0.5 + (cx / w))
            elif hint == "top":
                score *= max(0.1, 1.5 - (cy / h))
            elif hint == "bottom":
                score *= max(0.1, 0.5 + (cy / h))
            if score > best_score:
                best_score = score
                best_idx = i

        if best_idx < 0:
            return GroundingResult(
                found=False,
                bbox_norm=None,
                hsv_ranges=ranges or None,
                label=prompt,
                timestamp_ms=timestamp_ms,
                source="offline",
            )

        x, y, bw, bh = [int(stats[best_idx, k]) for k in (
            cv2.CC_STAT_LEFT, cv2.CC_STAT_TOP, cv2.CC_STAT_WIDTH, cv2.CC_STAT_HEIGHT
        )]
        return GroundingResult(
            found=True,
            bbox_norm=[x / w, y / h, bw / w, bh / h],
            hsv_ranges=ranges or None,
            label=prompt,
            timestamp_ms=timestamp_ms,
            source="offline",
        )


class AsyncGrounder:
    """Non-blocking background worker for VLM/LLM grounding."""

    def __init__(self, grounder: VisionGrounder) -> None:
        self.grounder = grounder
        self._req_q: queue.Queue = queue.Queue(maxsize=1)
        self._lock = threading.Lock()
        self._latest: Optional[GroundingResult] = None
        self._busy = False
        self._stop = False
        self._thread = threading.Thread(target=self._worker, daemon=True)
        self._thread.start()

    def submit(self, frame_bgr: np.ndarray, prompt: str, timestamp_ms: float) -> bool:
        if self._busy or self._req_q.full():
            return False
        self._req_q.put((frame_bgr.copy(), prompt, timestamp_ms))
        return True

    def get_latest(self) -> Optional[GroundingResult]:
        with self._lock:
            return self._latest

    def _worker(self) -> None:
        while not self._stop:
            try:
                frame, prompt, ts = self._req_q.get(timeout=0.05)
            except queue.Empty:
                continue
            self._busy = True
            try:
                res = self.grounder.ground(frame, prompt, ts)
                with self._lock:
                    self._latest = res
            finally:
                self._busy = False

    def close(self) -> None:
        self._stop = True
        self._thread.join(timeout=1.0)
