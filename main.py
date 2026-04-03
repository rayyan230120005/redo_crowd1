# main.py
# Entry point for the Crowd Management System — Gradio web UI version
# Step 2 additions: DensityCalculator is instantiated alongside the detector,
# and each frame now goes through compute() before being passed to the overlay.
#
# Usage:
#   python main.py
#   Open http://localhost:7860, type a source, click Start Stream.

import cv2
import time
import os
import sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import gradio as gr

from config import (
    FRAME_WIDTH, FRAME_HEIGHT, FRAME_SKIP,
    OUTPUT_DIR, GRADIO_PORT, GRADIO_SHARE
)
from detectors.yolo_detector import PersonDetector
from analysis.density import DensityCalculator
from visualization.overlay import (
    draw_person_boxes,
    draw_anchor_points,
    draw_density_grid,
    draw_density_stats,
    draw_count_panel,
    draw_frame_info,
)


# ── Global instances — loaded once at startup ──────────────────────────────
print("[Init] Loading YOLO model...")
detector    = PersonDetector()

print("[Init] Setting up density calculator...")
density_calc = DensityCalculator()

os.makedirs(OUTPUT_DIR, exist_ok=True)


def determine_source(source_input: str):
    source_input = source_input.strip()
    if source_input.isdigit():
        return int(source_input), 'webcam', f'Webcam [{source_input}]'
    url_lower = source_input.lower()
    if 'youtube.com' in url_lower or 'youtu.be' in url_lower:
        return source_input, 'youtube', 'YouTube'
    if url_lower.startswith('rtsp://'):
        return source_input, 'rtsp', 'RTSP Camera'
    return source_input, 'file', 'Video File'


def open_capture(source, source_type: str) -> cv2.VideoCapture:
    if source_type == 'webcam':
        from sources.webcam_source import open_webcam_capture
        return open_webcam_capture(camera_index=source)
    elif source_type == 'youtube':
        from sources.youtube_source import open_youtube_capture
        return open_youtube_capture(youtube_url=source)
    else:
        # Handles RTSP, local files, and any other FFmpeg-compatible source
        cap = cv2.VideoCapture(source)
        if source_type == 'rtsp':
            # Keep buffer minimal for RTSP — reduces latency from IP cameras
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        if not cap.isOpened():
            raise RuntimeError(f"Could not open source: {source}")
        return cap


def stream_video(source_input: str, show_anchors: bool, show_grid: bool,
                 show_counts: bool, show_stats: bool):
    """
    Generator function that Gradio calls repeatedly to get frames.
    Each yield pushes (annotated_frame_rgb, status_string) to the browser.

    The density pipeline adds two steps to the Step 1 loop:
        1. density_calc.compute(boxes) → density_result dict
        2. density_calc.get_density_stats(density_result) → stats dict
    Then the overlay functions consume those dicts to draw the grid/stats.
    The rest of the loop is identical to Step 1.
    """
    try:
        source, source_type, source_label = determine_source(source_input)
        cap = open_capture(source, source_type)
    except Exception as e:
        yield None, f"❌ Error opening source: {e}"
        return

    frame_number       = 0
    last_boxes         = []
    last_density_result = density_calc.compute([])   # empty initial result
    last_stats         = density_calc.get_density_stats(last_density_result)
    fps_display        = 0.0
    fps_start_time     = time.time()
    fps_frame_count    = 0

    print(f"[Stream] Started: {source_label}")

    while True:
        ret, frame = cap.read()
        if not ret:
            print("[Stream] Stream ended or read error.")
            break

        frame_number    += 1
        fps_frame_count += 1

        frame = cv2.resize(frame, (FRAME_WIDTH, FRAME_HEIGHT))

        # ── Detection + Density (run together every N frames) ──────────────
        # Density is derived purely from YOLO boxes, so it makes sense to
        # recompute it only when we have fresh detections — no point running
        # the density math on stale boxes we already processed last frame.
        if frame_number % (FRAME_SKIP + 1) == 0 or frame_number == 1:
            last_boxes, _ = detector.detect(frame)

            # Step 2: convert boxes → density grid in one call
            last_density_result = density_calc.compute(last_boxes)
            last_stats = density_calc.get_density_stats(last_density_result)

        # ── FPS calculation ────────────────────────────────────────────────
        if fps_frame_count >= 30:
            elapsed     = time.time() - fps_start_time
            fps_display = fps_frame_count / elapsed
            fps_frame_count = 0
            fps_start_time  = time.time()

        # ── Drawing ────────────────────────────────────────────────────────
        # Order matters: density grid goes first (background layer),
        # then person boxes on top, then UI panels on top of everything.
        annotated = frame.copy()

        if show_grid:
            annotated = draw_density_grid(
                annotated, last_density_result, density_calc,
                show_counts=show_counts,
                show_grid_lines=True
            )

        annotated = draw_person_boxes(annotated, last_boxes)

        if show_anchors:
            annotated = draw_anchor_points(annotated, last_density_result['anchors'])

        annotated = draw_count_panel(annotated, last_density_result['total_people'], fps_display)

        if show_stats:
            annotated = draw_density_stats(annotated, last_stats)

        annotated = draw_frame_info(annotated, frame_number, source_label)

        # BGR → RGB for Gradio/browser
        annotated_rgb = cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB)

        status = (
            f"▶ {source_label}  |  Frame: {frame_number}  |  "
            f"People: {last_density_result['total_people']}  |  "
            f"Peak cell: {last_stats['max_density']}  |  "
            f"Occupied: {last_stats['occupied_cells']}/{last_stats['total_cells']} cells  |  "
            f"FPS: {fps_display:.1f}"
        )

        yield annotated_rgb, status

    cap.release()
    print(f"[Stream] Finished after {frame_number} frames.")
    yield None, f"✅ Stream ended after {frame_number} frames."


# ── Gradio UI ──────────────────────────────────────────────────────────────
with gr.Blocks(title="Crowd Management System", theme=gr.themes.Soft()) as demo:

    gr.Markdown("""
    # 🚶 Crowd Management System
    ### Step 2 — Population Density Grid
    The camera view is divided into a **16 × 9 grid**. Each cell is colour-coded
    by how many people are detected inside it:
    🔵 empty → 🟢 low → 🟡 medium → 🔴 high density.
    """)

    with gr.Row():
        # ── Left column: controls ──────────────────────────────────────────
        with gr.Column(scale=1):
            source_box = gr.Textbox(
                label="Video Source",
                value="0",
                placeholder="0 for webcam, YouTube URL, or rtsp://...",
                info="Webcam index, YouTube URL, RTSP stream, or local file path"
            )

            gr.Markdown("**Display options**")
            show_grid    = gr.Checkbox(label="Show density grid",   value=True)
            show_counts  = gr.Checkbox(label="Show cell counts",    value=True)
            show_anchors = gr.Checkbox(label="Show anchor points",  value=False)
            show_stats   = gr.Checkbox(label="Show stats panel",    value=True)

            start_btn = gr.Button("▶ Start Stream", variant="primary")
            stop_btn  = gr.Button("⏹ Stop", variant="stop")

            gr.Markdown("""
            **Grid legend**
            - Each cell shows the number of people inside it
            - Colour: blue=low, green=medium, yellow=high, red=critical
            - Anchor dots (optional) show foot-position of each person
            """)

        # ── Right column: video + status ───────────────────────────────────
        with gr.Column(scale=3):
            video_out  = gr.Image(label="Live Feed", streaming=True, height=540)
            status_box = gr.Textbox(label="Status", interactive=False, max_lines=1)

    start_btn.click(
        fn=stream_video,
        inputs=[source_box, show_anchors, show_grid, show_counts, show_stats],
        outputs=[video_out, status_box],
        show_progress=False
    )


if __name__ == "__main__":
    print(f"\n{'='*55}")
    print(f"  Crowd Management System — Step 2: Density Grid")
    print(f"  UI at http://localhost:{GRADIO_PORT}")
    print(f"{'='*55}\n")

    demo.launch(server_port=GRADIO_PORT, share=GRADIO_SHARE, inbrowser=True)