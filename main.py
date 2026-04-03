# main.py — Step 4: Top-Down View + Force Field
#
# Two panels now render simultaneously:
#   LEFT/MAIN  — camera view with heatmap + force arrows overlaid
#   BOTTOM-RIGHT corner — bird's-eye top-down panel with its own heatmap + arrows
#
# Calibration flow:
#   AUTO  (TOPVIEW_AUTO_CALIBRATE=True in config.py):
#       Top-down view activates immediately at startup. No user action needed.
#       The entire camera frame is used as the ground reference rectangle.
#
#   MANUAL (TOPVIEW_AUTO_CALIBRATE=False in config.py):
#       1. Click "Capture Frame" to freeze the current frame
#       2. Click 4 points on the frozen frame (TL→TR→BR→BL of any floor rectangle)
#       3. Click "Apply Calibration" — the top-down view activates immediately
#       4. Click "Reset Calibration" at any time to redo

import cv2
import time
import os
import sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import gradio as gr

from config import (
    FRAME_WIDTH, FRAME_HEIGHT, FRAME_SKIP,
    TOPVIEW_WIDTH, TOPVIEW_HEIGHT, TOPVIEW_AUTO_CALIBRATE,
    OUTPUT_DIR, GRADIO_PORT, GRADIO_SHARE,
    DEFAULT_SHOW_HEATMAP, DEFAULT_SHOW_GRID_OVERLAY, DEFAULT_SHOW_BOXES,
    DEFAULT_SHOW_ANCHORS, DEFAULT_SHOW_STATS, DEFAULT_SHOW_FORCES,
    DEFAULT_SHOW_TOPVIEW, GRID_ROWS, GRID_COLS, FORCE_CRITICAL_THRESHOLD
)
from detectors.yolo_detector import PersonDetector
from analysis.density import DensityCalculator
from analysis.heatmap import HeatmapGenerator
from analysis.topview import TopViewTransformer, build_topdown_density_grid
from analysis.force_field import ForceFieldCalculator
from visualization.overlay import (
    draw_person_boxes, draw_anchor_points, draw_density_grid,
    draw_density_stats, draw_force_stats, draw_force_arrows,
    draw_topdown_panel, draw_count_panel, draw_frame_info,
)


# ── Global singletons ──────────────────────────────────────────────────────
print("[Init] Loading YOLO model...")
detector     = PersonDetector()
density_calc = DensityCalculator()
heatmap_gen  = HeatmapGenerator()
force_calc   = ForceFieldCalculator()
topview      = TopViewTransformer()

# ── Auto-calibration — the two new lines ──────────────────────────────────
# If TOPVIEW_AUTO_CALIBRATE is True, we set the homography right now using
# the full camera frame corners. This means the bird's-eye panel is active
# from the very first frame — no user clicks required. The entire scene area
# becomes visible in the top-down panel immediately.
if TOPVIEW_AUTO_CALIBRATE:
    topview.auto_calibrate()

os.makedirs(OUTPUT_DIR, exist_ok=True)

# Shared state for manual calibration (modified by UI callbacks)
_calibration_points: list = []
_frozen_frame = None   # frame captured for calibration clicks


# ── Source helpers ─────────────────────────────────────────────────────────

def determine_source(source_input: str):
    s = source_input.strip()
    if s.isdigit():
        return int(s), 'webcam', f'Webcam [{s}]'
    lower = s.lower()
    if 'youtube.com' in lower or 'youtu.be' in lower:
        return s, 'youtube', 'YouTube'
    if lower.startswith('rtsp://'):
        return s, 'rtsp', 'RTSP Camera'
    return s, 'file', 'Video File'


def open_capture(source, source_type: str):
    if source_type == 'webcam':
        from sources.webcam_source import open_webcam_capture
        return open_webcam_capture(camera_index=source)
    elif source_type == 'youtube':
        from sources.youtube_source import open_youtube_capture
        return open_youtube_capture(youtube_url=source)
    else:
        cap = cv2.VideoCapture(source)
        if source_type == 'rtsp':
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        if not cap.isOpened():
            raise RuntimeError(f"Could not open: {source}")
        return cap


# ── Main stream generator ──────────────────────────────────────────────────

def stream_video(source_input, show_heatmap, show_grid, show_boxes,
                 show_anchors, show_stats, show_forces, show_topview):
    """
    Generator that yields (annotated_frame_rgb, status_str) per frame.

    The pipeline per frame is:
      detect → density → heatmap → force field (camera view)
                                 → warp frame  → top-down density
                                               → top-down heatmap
                                               → top-down force field
      then render all layers in order onto the annotated frame.
    """
    global _frozen_frame

    try:
        source, source_type, source_label = determine_source(source_input)
        cap = open_capture(source, source_type)
    except Exception as e:
        yield None, f"❌ Error opening source: {e}"
        return

    frame_number        = 0
    last_boxes          = []
    last_density_result = density_calc.compute([])
    last_heatmap_result = heatmap_gen.generate(last_density_result['count_grid'])
    last_force_result   = force_calc.compute(last_heatmap_result['normalised'])
    last_stats          = density_calc.get_density_stats(last_density_result)

    # Top-down state — initialised to a black canvas until first warp
    last_topview_bgr     = np.zeros((TOPVIEW_HEIGHT, TOPVIEW_WIDTH, 3), dtype=np.uint8)
    last_topview_heatmap = None
    last_topview_force   = None

    fps_display     = 0.0
    fps_start_time  = time.time()
    fps_frame_count = 0

    print(f"[Stream] Started: {source_label}")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame_number    += 1
        fps_frame_count += 1
        frame = cv2.resize(frame, (FRAME_WIDTH, FRAME_HEIGHT))

        # Store latest frame so the calibration "Capture Frame" button works
        _frozen_frame = frame.copy()

        # ── Analysis pipeline (every N frames) ────────────────────────────
        if frame_number % (FRAME_SKIP + 1) == 0 or frame_number == 1:
            last_boxes, _       = detector.detect(frame)
            last_density_result = density_calc.compute(last_boxes)
            last_stats          = density_calc.get_density_stats(last_density_result)
            last_heatmap_result = heatmap_gen.generate(last_density_result['count_grid'])

            # Camera-view force field
            last_force_result = force_calc.compute(last_heatmap_result['normalised'])

            # Top-down view — warp the frame, then run the full pipeline on it.
            # When auto-calibrated, topview.calibrated is True from startup so
            # this branch runs immediately on the very first detection frame.
            if topview.calibrated:
                last_topview_bgr = topview.warp_frame(frame)

                # Transform anchor points into top-down space and build a
                # fresh density grid from their new positions
                td_anchors    = topview.transform_anchors(last_density_result['anchors'])
                td_count_grid = build_topdown_density_grid(td_anchors, GRID_ROWS, GRID_COLS)

                # Run heatmap + force field on the top-down density grid —
                # same pipeline as the camera view, different coordinate space
                td_heatmap_res       = heatmap_gen.generate(td_count_grid)
                last_topview_heatmap = td_heatmap_res['heatmap_bgr']
                last_topview_force   = force_calc.compute(td_heatmap_res['normalised'])
            else:
                # Not yet calibrated — show the "click 4 points" placeholder
                last_topview_bgr     = topview.warp_frame(frame)
                last_topview_heatmap = None
                last_topview_force   = None

        # ── FPS calculation ───────────────────────────────────────────────
        if fps_frame_count >= 30:
            elapsed         = time.time() - fps_start_time
            fps_display     = fps_frame_count / elapsed
            fps_frame_count = 0
            fps_start_time  = time.time()

        # ── Rendering — layer order is intentional ────────────────────────
        annotated = frame.copy()

        # Show calibration overlay only during manual calibration
        if _calibration_points or (not topview.calibrated):
            annotated = topview.draw_calibration_overlay(annotated, _calibration_points)

        if show_heatmap:
            annotated = heatmap_gen.blend_onto_frame(
                annotated, last_heatmap_result['heatmap_bgr']
            )
        if show_grid:
            annotated = draw_density_grid(
                annotated, last_density_result, density_calc,
                show_counts=True, show_grid_lines=True
            )
        if show_boxes:
            annotated = draw_person_boxes(annotated, last_boxes)
        if show_anchors:
            annotated = draw_anchor_points(annotated, last_density_result['anchors'])
        if show_forces:
            annotated = draw_force_arrows(annotated, last_force_result, density_calc)

        # Bird's-eye panel composited into the bottom-right corner
        if show_topview:
            annotated = draw_topdown_panel(
                annotated,
                last_topview_bgr,
                last_topview_heatmap,
                last_topview_force if topview.calibrated else None,
                show_heatmap=show_heatmap
            )

        # UI info panels — always rendered on top of everything else
        annotated = draw_count_panel(
            annotated, last_density_result['total_people'], fps_display
        )
        if show_stats:
            annotated = draw_density_stats(annotated, last_stats)
            annotated = draw_force_stats(annotated, last_force_result)
        annotated = draw_frame_info(annotated, frame_number, source_label)

        critical = force_calc.get_critical_cells(last_force_result, FORCE_CRITICAL_THRESHOLD)
        yield cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB), (
            f"▶ {source_label}  |  Frame: {frame_number}  |  "
            f"People: {last_density_result['total_people']}  |  "
            f"Peak: {last_stats['max_density']}  |  "
            f"Critical cells: {len(critical)}  |  "
            f"Net force: {last_force_result['resultant_deg']:.0f}°  |  "
            f"FPS: {fps_display:.1f}"
        )

    cap.release()
    yield None, f"✅ Stream ended after {frame_number} frames."


# ── Calibration callbacks ──────────────────────────────────────────────────

def capture_frame_for_calibration():
    """Returns the latest video frame as a Gradio Image for point clicking."""
    global _frozen_frame
    if _frozen_frame is None:
        return None, "Start the stream first, then capture a frame."
    return cv2.cvtColor(_frozen_frame, cv2.COLOR_BGR2RGB), \
           "Frame captured. Click 4 points: TL → TR → BR → BL"


def add_calibration_point(evt: gr.SelectData):
    """Called when the user clicks on the captured calibration frame."""
    global _calibration_points
    if len(_calibration_points) >= 4:
        img = cv2.cvtColor(_frozen_frame, cv2.COLOR_BGR2RGB) \
              if _frozen_frame is not None else None
        return img, "Already have 4 points. Click Apply or Reset."

    x, y = evt.index[0], evt.index[1]
    _calibration_points.append((float(x), float(y)))

    overlay = _frozen_frame.copy() if _frozen_frame is not None else \
              np.zeros((FRAME_HEIGHT, FRAME_WIDTH, 3), dtype=np.uint8)
    overlay = topview.draw_calibration_overlay(overlay, _calibration_points)

    n      = len(_calibration_points)
    labels = ["TL", "TR", "BR", "BL"]
    msg    = (f"Point {n}/4 ({labels[n-1]}) at ({int(x)}, {int(y)}). "
              + (f"Click {labels[n]} next." if n < 4
                 else "Ready — click Apply Calibration."))

    return cv2.cvtColor(overlay, cv2.COLOR_BGR2RGB), msg


def apply_calibration():
    global _calibration_points
    if len(_calibration_points) != 4:
        return f"Need 4 points, have {len(_calibration_points)}. Keep clicking."
    topview.set_source_points(_calibration_points)
    _calibration_points = []
    return "✅ Manual calibration applied! Top-down view is now active."


def reset_calibration():
    global _calibration_points
    _calibration_points = []
    # If auto-calibrate is on, go back to auto instead of uncalibrated
    if TOPVIEW_AUTO_CALIBRATE:
        topview.auto_calibrate()
        return "🔄 Reset to auto-calibration (full frame view)."
    topview.reset()
    return "🔄 Calibration reset. Capture a new frame and click 4 points."


# ── Gradio UI ──────────────────────────────────────────────────────────────

with gr.Blocks(title="Crowd Management System", theme=gr.themes.Soft()) as demo:

    gr.Markdown("""
    # 🚶 Crowd Management System
    ### Step 4 — Force Field + Bird's-Eye View
    The system now shows **force vectors** (pressure direction/magnitude per cell)
    and a **top-down bird's-eye view** with its own heatmap and force field.
    The top-down view activates automatically — the entire scene is visible
    immediately. Use manual calibration for more spatial accuracy if needed.
    """)

    with gr.Row():
        # ── Controls column ───────────────────────────────────────────────
        with gr.Column(scale=1):
            source_box = gr.Textbox(
                label="Video Source", value="0",
                placeholder="0 | YouTube URL | rtsp://..."
            )

            gr.Markdown("**Visual layers**")
            show_heatmap = gr.Checkbox(label="🌡 Heatmap",         value=DEFAULT_SHOW_HEATMAP)
            show_grid    = gr.Checkbox(label="📊 Discrete grid",    value=DEFAULT_SHOW_GRID_OVERLAY)
            show_boxes   = gr.Checkbox(label="📦 Person boxes",     value=DEFAULT_SHOW_BOXES)
            show_anchors = gr.Checkbox(label="📍 Anchor points",    value=DEFAULT_SHOW_ANCHORS)
            show_forces  = gr.Checkbox(label="➡ Force arrows",      value=DEFAULT_SHOW_FORCES)
            show_stats   = gr.Checkbox(label="📈 Stats panels",     value=DEFAULT_SHOW_STATS)
            show_topview = gr.Checkbox(label="🗺 Bird's-eye panel", value=DEFAULT_SHOW_TOPVIEW)

            start_btn = gr.Button("▶ Start Stream", variant="primary")
            stop_btn  = gr.Button("⏹ Stop",         variant="stop")

            gr.Markdown("---\n**Manual Calibration** *(optional — for precise proportions)*")
            gr.Markdown(
                "1. Start stream  \n"
                "2. Click **Capture Frame**  \n"
                "3. Click 4 floor corners (TL→TR→BR→BL)  \n"
                "4. Click **Apply Calibration**"
            )
            capture_btn = gr.Button("📷 Capture Frame")
            apply_btn   = gr.Button("✅ Apply Calibration", variant="primary")
            reset_btn   = gr.Button("🔄 Reset to Auto")
            calib_msg   = gr.Textbox(label="Calibration status", interactive=False)

        # ── Video output column ───────────────────────────────────────────
        with gr.Column(scale=3):
            video_out  = gr.Image(
                label="Live Feed (camera view + bird's-eye panel)",
                streaming=True, height=540
            )
            status_box = gr.Textbox(label="Status", interactive=False, max_lines=1)

            gr.Markdown("**Calibration frame** — click 4 points below if doing manual calibration:")
            calib_frame = gr.Image(label="Click points here", height=360,
                                   interactive=False)

    # ── Event wiring ───────────────────────────────────────────────────────
    start_btn.click(
        fn=stream_video,
        inputs=[source_box, show_heatmap, show_grid, show_boxes,
                show_anchors, show_stats, show_forces, show_topview],
        outputs=[video_out, status_box],
        show_progress=False
    )
    capture_btn.click(fn=capture_frame_for_calibration,
                      outputs=[calib_frame, calib_msg])
    calib_frame.select(fn=add_calibration_point,
                       outputs=[calib_frame, calib_msg])
    apply_btn.click(fn=apply_calibration,   outputs=[calib_msg])
    reset_btn.click(fn=reset_calibration,   outputs=[calib_msg])


if __name__ == "__main__":
    print(f"\n{'='*60}")
    print(f"  Crowd Management System — Step 4: Force Field + Top-Down View")
    print(f"  UI at http://localhost:{GRADIO_PORT}")
    print(f"{'='*60}\n")
    demo.launch(server_port=GRADIO_PORT, share=GRADIO_SHARE, inbrowser=True)