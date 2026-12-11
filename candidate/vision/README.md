# ATLAS Level 3 — Live Prompt-Driven Object Segmentation & Localization

## Setup
```bash
py -m pip install -r candidate/vision/requirements.txt
VISION_API_URL=https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-flash:generateContent
VISION_API_KEY=api-key-here
VISION_MODEL=gemini-2.5-flash
py candidate/vision/runner.py --prompt "the red coffee mug near the left edge" --video path/to/video.mp4
py candidate/vision/runner.py --prompt "the silver wrench" --live 0 --preview
py candidate/vision/test_and_benchmark.py
