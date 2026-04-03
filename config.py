# config.py
# Central configuration file — tweak these values without touching core logic

# ──────────────────────────────────────────────
# YOLO Detection Settings
# ──────────────────────────────────────────────

# YOLOv8 model size: 'yolov8n' (nano/fastest) → 'yolov8s' → 'm' → 'l' → 'x' (most accurate)
# For dense crowd scenes with distant people, 'yolov8s' is a good balance.
YOLO_MODEL = "yolov8s.pt"

# Confidence threshold for standard (full-frame) detection.
CONFIDENCE_THRESHOLD = 0.35

# COCO dataset class ID for "person" — don't change this.
PERSON_CLASS_ID = 0

# ──────────────────────────────────────────────
# Resolution Decoupling
# ──────────────────────────────────────────────
# KEY IDEA: We separate DISPLAY resolution from INFERENCE resolution.
# YOLO only sees the smaller INFERENCE frame — this is the main FPS lever.
# The browser/user sees the full DISPLAY frame with boxes scaled back up.
# So you get high-quality visuals but fast detection. Win-win.

# What the user sees in the browser
FRAME_WIDTH  = 1280
FRAME_HEIGHT = 720

# What YOLO actually processes — smaller = much faster
# 640x360 is the sweet spot: YOLO was trained on 640px images, so this is native
INFERENCE_WIDTH  = 640
INFERENCE_HEIGHT = 360

# ──────────────────────────────────────────────
# SAHI Tiled Inference Settings
# ──────────────────────────────────────────────
# SAHI slices the frame into overlapping tiles so distant/small people
# appear "zoomed in" from YOLO's perspective — massively improves recall
# for crowds where people are far from the camera.

# Toggle SAHI on or off — turn off if CPU can't keep up, use full-frame only
USE_SAHI = True

# Each tile is this fraction of the INFERENCE frame size.
# 0.5 = tiles are 50% of the frame width/height → 4 tiles + overlaps
# Smaller slices = better small-object detection but more inference calls
SAHI_SLICE_HEIGHT = 0.5
SAHI_SLICE_WIDTH  = 0.5

# Overlap ratio between adjacent tiles — prevents people on tile borders
# from being missed. 0.2 = 20% overlap between tiles.
SAHI_OVERLAP_RATIO = 0.2

# Confidence threshold specifically for SAHI tile detections.
# Can be slightly lower than the full-frame threshold since tiles give
# the model a "closer look" and tend to produce cleaner detections.
SAHI_CONFIDENCE = 0.3

# IOU threshold for merging duplicate detections across tile boundaries.
# Two boxes are considered duplicates if their overlap exceeds this value.
SAHI_IOU_THRESH = 0.5

# ──────────────────────────────────────────────
# Frame Skipping
# ──────────────────────────────────────────────

# Run YOLO every (FRAME_SKIP + 1) frames, reuse last result on skipped frames.
# 0 = every frame (slowest, most accurate)
# 2 = every 3rd frame (good balance)
# 4 = every 5th frame (fast, slight lag on sudden crowd changes)
FRAME_SKIP = 1

# ──────────────────────────────────────────────
# Grid Settings (for Steps 2–5)
# ──────────────────────────────────────────────

GRID_COLS = 16
GRID_ROWS = 9

# ──────────────────────────────────────────────
# YouTube / Stream Settings
# ──────────────────────────────────────────────

# How many times to attempt reconnecting if the YouTube stream drops
YOUTUBE_MAX_RECONNECTS = 5

# Seconds to wait between reconnect attempts
YOUTUBE_RECONNECT_DELAY = 3.0

# ──────────────────────────────────────────────
# Output Settings
# ──────────────────────────────────────────────

OUTPUT_DIR = "output"
SAVE_OUTPUT_VIDEO = False
OUTPUT_VIDEO_NAME = "crowd_output.mp4"

# ──────────────────────────────────────────────
# Gradio Server Settings
# ──────────────────────────────────────────────

GRADIO_PORT  = 7860
GRADIO_SHARE = False