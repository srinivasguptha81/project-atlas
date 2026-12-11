# Level 3 Engineering Questionnaire

### 1. Hybrid Architecture & Sampling Rate
**Question:** How did you decouple slow plain-English VLM/LLM grounding from your fast per-frame segmentation loop, and what sustained FPS / p95 frame latency did you measure?

**Answer:** VisionGrounder runs inside a non-blocking background worker (AsyncGrounder thread + maxsize=1 queue) triggered on startup, periodic 2.0 s keyframes, and REACQUIRING/LOST transitions, while SegmenterTracker.process_frame() runs local HSV/histogram segmentation and contour tracking synchronously on every frame without waiting on network calls. On 120 640x480 CPU frames, the pipeline measured 252.1 FPS sustained (avg = 3.97 ms, p95 = 5.21 ms).

### 2. Mask Image Processing
**Question:** What morphological cleaning and geometric calculations (centroid, orientation angle, area, jitter filtering) do you run on the binary segmentation mask, and how did you verify their accuracy?

**Answer:** Each raw binary mask undergoes MORPH_OPEN and MORPH_CLOSE with a 5x5 elliptical kernel, followed by connectedComponentsWithStats to discard noise below min_area and select the best component near the previous centroid. From the cleaned binary mask directly, extract_mask_geometry() computes area_px, area_pct, centroid_px / centroid_norm, tight bbox, and orientation_deg via central second-order moments (0.5 * atan2(2*mu11, mu20 - mu02)), verified on a synthetic rotated shape (centroid=(310.01, 214.99), angle=31.51 deg vs 32.0 deg).

### 3. Failure & Re-Acquisition Handling
**Question:** How does your pipeline detect drift or object absence (LOST) without hallucinating a mask, and how does it re-acquire cleanly when the object returns?

**Answer:** Candidates jumping farther than 0.35 * frame_diagonal in a single frame are rejected to prevent noise teleports, and missing detections transition TRACKING -> REACQUIRING and after lost_patience = 3 frames to LOST with area_px = 0 and bbox = None (zero hallucinated mask). While non-tracking, AsyncGrounder re-queries every 350 ms so the object is re-acquired cleanly upon re-entry, verified end-to-end on sample_test.mp4.

### 4. Live API Readiness
**Question:** How should the evaluator plug in their live API key, plain-English prompt, and unseen video or frame stream right now, and what edge case could still challenge your pipeline?

**Answer:** Set VISION_API_URL, VISION_API_KEY, and VISION_MODEL in candidate/vision/.env (or environment variables) and run py candidate/vision/runner.py --prompt "<description>" --video <path> or --live <camera_or_dir>. A cluttered scene containing multiple identically colored objects with heavy motion blur or rapid lighting shifts could still challenge the local HSV/histogram propagation between periodic VLM keyframes.
