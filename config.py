# config.py — central configuration for all steps

# ──────────────────────────────────────────────
# YOLO Detection
# ──────────────────────────────────────────────
YOLO_MODEL            = "yolov8s.pt"
CONFIDENCE_THRESHOLD  = 0.35
PERSON_CLASS_ID       = 0

# ──────────────────────────────────────────────
# Resolution Decoupling
# ──────────────────────────────────────────────
FRAME_WIDTH      = 1280
FRAME_HEIGHT     = 720
INFERENCE_WIDTH  = 640
INFERENCE_HEIGHT = 360

# ──────────────────────────────────────────────
# SAHI Tiled Inference
# ──────────────────────────────────────────────
USE_SAHI           = True
SAHI_SLICE_HEIGHT  = 0.5
SAHI_SLICE_WIDTH   = 0.5
SAHI_OVERLAP_RATIO = 0.2
SAHI_CONFIDENCE    = 0.3
SAHI_IOU_THRESH    = 0.5

# ──────────────────────────────────────────────
# Frame Skipping
# ──────────────────────────────────────────────
FRAME_SKIP = 1

# ──────────────────────────────────────────────
# Grid (shared by density, heatmap, force field)
# ──────────────────────────────────────────────
GRID_COLS = 16
GRID_ROWS = 9

# ──────────────────────────────────────────────
# Heatmap
# ──────────────────────────────────────────────
HEATMAP_SIGMA        = 1.2
HEATMAP_ALPHA        = 0.55
HEATMAP_COLORMAP     = 'COLORMAP_JET'
HEATMAP_BLUR_UPSCALE = True

# ──────────────────────────────────────────────
# Top-Down View
# ──────────────────────────────────────────────

# Output canvas size for the bird's-eye view panel in the UI.
TOPVIEW_WIDTH  = 640
TOPVIEW_HEIGHT = 360

# If True, the top-down view activates immediately at startup using the
# four corners of the full camera frame as reference points — no clicking
# required. The entire scene area is visible in the bird's-eye panel from
# frame one.
#
# Set to False if you want manual calibration instead — you'll need to
# capture a frame and click 4 ground-plane reference points in the UI.
# Manual calibration gives more accurate spatial proportions for cameras
# mounted at a strong horizontal angle.
#
#   True  → whole area visible immediately, slight perspective approximation
#   False → accurate proportions after 4-point manual calibration
TOPVIEW_AUTO_CALIBRATE = True

# ──────────────────────────────────────────────
# Force Field
# ──────────────────────────────────────────────

# Multiplier applied to gradient values before rendering arrows.
# Higher = longer, more visible arrows. Tune based on your grid size.
FORCE_MAGNITUDE_SCALE = 5.0

# Cells with normalised density below this threshold get zero force.
# Prevents noisy phantom forces in empty regions of the frame.
FORCE_MIN_DENSITY_THRESHOLD = 0.05

# Density of force arrows — 1 = every cell, 2 = every other cell.
FORCE_ARROW_STRIDE = 2

# Arrow colour in BGR (default: bright cyan-yellow — distinct from heatmap)
FORCE_ARROW_COLOR = (255, 220, 0)

# Resultant (whole-scene) arrow colour
FORCE_RESULTANT_COLOR = (0, 0, 255)   # red

# Magnitude threshold above which a cell is considered "at risk".
# Used in Step 5 propagation. 0.5 = top 50% of force magnitude.
FORCE_CRITICAL_THRESHOLD = 0.5

# ──────────────────────────────────────────────
# Default UI toggle states
# ──────────────────────────────────────────────
DEFAULT_SHOW_HEATMAP      = True
DEFAULT_SHOW_GRID_OVERLAY = False
DEFAULT_SHOW_BOXES        = True
DEFAULT_SHOW_ANCHORS      = False
DEFAULT_SHOW_STATS        = True
DEFAULT_SHOW_FORCES       = True
DEFAULT_SHOW_TOPVIEW      = True

# ──────────────────────────────────────────────
# YouTube / RTSP
# ──────────────────────────────────────────────
YOUTUBE_MAX_RECONNECTS  = 5
YOUTUBE_RECONNECT_DELAY = 3.0

# ──────────────────────────────────────────────
# Output
# ──────────────────────────────────────────────
OUTPUT_DIR        = "output"
SAVE_OUTPUT_VIDEO = False
OUTPUT_VIDEO_NAME = "crowd_output.mp4"

# ──────────────────────────────────────────────
# Gradio
# ──────────────────────────────────────────────
GRADIO_PORT  = 7860
GRADIO_SHARE = False