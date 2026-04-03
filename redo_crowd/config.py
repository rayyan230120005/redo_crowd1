# config.py
# Central configuration file — tweak these values without touching core logic

# ──────────────────────────────────────────────
# YOLO Detection Settings
# ──────────────────────────────────────────────

# YOLOv8 model size: 'yolov8n' (nano/fastest) → 'yolov8s' → 'm' → 'l' → 'x' (most accurate)
YOLO_MODEL = "yolov8n.pt"

# Confidence threshold: detections below this are ignored
# 0.3 = more detections (some false positives), 0.6 = fewer but more reliable
CONFIDENCE_THRESHOLD = 0.4

# COCO dataset class ID for "person" — don't change this
PERSON_CLASS_ID = 0

# ──────────────────────────────────────────────
# Video / Stream Settings
# ──────────────────────────────────────────────

# For webcam: use integer index (0 = default cam, 1 = external)
# For YouTube: paste the full URL as a string
DEFAULT_SOURCE = "https://www.youtube.com/watch?v=P0wNIsAjht8"

# Resize frame before processing — smaller = faster, larger = more accurate
FRAME_WIDTH = 1280
FRAME_HEIGHT = 720

# How many frames to skip between detections (0 = every frame)
FRAME_SKIP = 2

# ──────────────────────────────────────────────
# Grid Settings (for Steps 2–5)
# ──────────────────────────────────────────────

GRID_COLS = 16
GRID_ROWS = 9

# ──────────────────────────────────────────────
# Output Settings
# ──────────────────────────────────────────────

OUTPUT_DIR = "output"
SAVE_OUTPUT_VIDEO = False
OUTPUT_VIDEO_NAME = "crowd_output.mp4"

# ──────────────────────────────────────────────
# Gradio Server Settings
# ──────────────────────────────────────────────

# Port the Gradio web UI will run on — open http://localhost:7860 in your browser
GRADIO_PORT = 7860

# share=True creates a public tunnel URL (useful if you want to demo remotely)
# Keep False for local use — it's faster and doesn't need internet
GRADIO_SHARE = False