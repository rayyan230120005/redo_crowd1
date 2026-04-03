# main.py
# Entry point for the Crowd Management System — Gradio web UI version
#
# Instead of cv2.imshow(), we use Gradio's streaming interface.
# The browser at http://localhost:7860 becomes your display window.
#
# How Gradio streaming works:
#   - gr.Interface wraps a Python GENERATOR function (one that uses `yield`)
#   - Each time the generator yields a frame (as a numpy array or PIL image),
#     Gradio pushes it to the browser's video element via a websocket
#   - The browser updates in real time — no polling, no page refreshes
#
# Usage:
#   python main.py
#   Then open http://localhost:7860 in your browser and click "Start Stream"
#
# Controls:
#   - Source input box: type a YouTube URL or leave as "0" for webcam
#   - Stop button in Gradio UI stops the stream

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
from visualization.overlay import draw_person_boxes, draw_count_panel, draw_frame_info


# ── Global detector instance ───────────────────────────────────────────────
# We load YOLO once at startup, not inside the streaming function.
# If it were inside the function, it would reload the model weights every time
# the user clicks "Start" — that's a 2-3 second freeze each time.
print("[Init] Loading YOLO model at startup...")
detector = PersonDetector()
os.makedirs(OUTPUT_DIR, exist_ok=True)


def determine_source(source_input: str):
    """
    Parses the user's source input string from the Gradio text box.
    "0", "1", etc.  → integer webcam index
    YouTube URL     → string passed to yt-dlp
    Anything else   → treated as a local file path
    """
    source_input = source_input.strip()

    # If it's a digit, it's a webcam index
    if source_input.isdigit():
        return int(source_input), 'webcam', f'Webcam [{source_input}]'

    url_lower = source_input.lower()
    if 'youtube.com' in url_lower or 'youtu.be' in url_lower:
        return source_input, 'youtube', 'YouTube'

    return source_input, 'file', 'Video File'


def open_capture(source, source_type: str) -> cv2.VideoCapture:
    """Opens the right kind of capture based on what the user typed."""
    if source_type == 'webcam':
        from sources.webcam_source import open_webcam_capture
        return open_webcam_capture(camera_index=source)
    elif source_type == 'youtube':
        from sources.youtube_source import open_youtube_capture
        return open_youtube_capture(youtube_url=source)
    else:
        cap = cv2.VideoCapture(source)
        if not cap.isOpened():
            raise RuntimeError(f"Could not open: {source}")
        return cap


def stream_video(source_input: str):
    """
    This is the GENERATOR function that Gradio calls when the user clicks Run.
    
    The key concept: Python generators use `yield` instead of `return`.
    When Gradio calls this function, it doesn't get a single value back —
    it gets an iterator. Every time the generator yields a frame, Gradio
    immediately sends that frame to the browser. The function keeps running
    (and yielding) until the video ends or the user stops it.
    
    Think of it like a factory conveyor belt: the generator keeps producing
    frames, and Gradio keeps shipping them to the browser in real time.
    
    Yields:
        tuple of (annotated_frame_rgb, status_string)
        Gradio maps these to the Image output and Textbox output respectively.
    """
    # ── Parse source ───────────────────────────────────────────────────────
    try:
        source, source_type, source_label = determine_source(source_input)
        cap = open_capture(source, source_type)
    except Exception as e:
        # If something goes wrong opening the source, yield an error message
        # and stop — the generator exits cleanly
        yield None, f"❌ Error opening source: {e}"
        return

    frame_number = 0
    last_boxes = []
    last_count = 0
    fps_display = 0.0
    fps_start_time = time.time()
    fps_frame_count = 0

    print(f"[Stream] Started: {source_label}")

    # ── Frame loop ─────────────────────────────────────────────────────────
    while True:
        ret, frame = cap.read()

        if not ret:
            print("[Stream] Stream ended or frame read failed.")
            break

        frame_number += 1
        fps_frame_count += 1

        # Resize to target resolution
        frame = cv2.resize(frame, (FRAME_WIDTH, FRAME_HEIGHT))

        # Run YOLO every (FRAME_SKIP + 1) frames, reuse last result otherwise
        if frame_number % (FRAME_SKIP + 1) == 0 or frame_number == 1:
            last_boxes, last_count = detector.detect(frame)

        # Recalculate FPS every 30 frames
        if fps_frame_count >= 30:
            elapsed = time.time() - fps_start_time
            fps_display = fps_frame_count / elapsed
            fps_frame_count = 0
            fps_start_time = time.time()

        # Draw all overlays on a copy of the frame
        annotated = frame.copy()
        annotated = draw_person_boxes(annotated, last_boxes)
        annotated = draw_count_panel(annotated, last_count, fps_display)
        annotated = draw_frame_info(annotated, frame_number, source_label)

        # IMPORTANT: OpenCV uses BGR color order, but Gradio/browsers expect RGB.
        # Without this conversion, all reds become blues and vice versa.
        annotated_rgb = cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB)

        # Build a status string for the info textbox
        status = (
            f"▶ {source_label}  |  "
            f"Frame: {frame_number}  |  "
            f"People detected: {last_count}  |  "
            f"FPS: {fps_display:.1f}"
        )

        # Yield the frame + status — Gradio immediately pushes both to the browser
        yield annotated_rgb, status

    # Stream ended — clean up
    cap.release()
    print(f"[Stream] Finished after {frame_number} frames.")
    yield None, f"✅ Stream ended after {frame_number} frames."


# ── Build the Gradio UI ────────────────────────────────────────────────────
# gr.Blocks gives us full layout control (vs gr.Interface which is more rigid)
with gr.Blocks(title="Crowd Management System", theme=gr.themes.Soft()) as demo:

    gr.Markdown("""
    # 🚶 Crowd Management System
    ### Step 1 — Person Detection via YOLOv8
    Enter a video source below and click **Start Stream** to begin.
    """)

    with gr.Row():
        with gr.Column(scale=1):
            # Input controls on the left
            source_box = gr.Textbox(
                label="Video Source",
                value="0",
                placeholder='0 for webcam, or paste a YouTube URL',
                info='Webcam index (0, 1, 2...) or a full YouTube URL'
            )
            start_btn = gr.Button("▶ Start Stream", variant="primary")
            stop_btn  = gr.Button("⏹ Stop", variant="stop")

            gr.Markdown("""
            **Tips:**
            - `0` = your default webcam
            - `1` = second camera (e.g. USB cam)
            - YouTube URL = live or recorded video
            """)

        with gr.Column(scale=3):
            # Video output takes up most of the screen
            video_out = gr.Image(
                label="Live Feed",
                streaming=True,          # tells Gradio this updates in real time
                show_label=True,
                height=540
            )
            status_box = gr.Textbox(
                label="Status",
                interactive=False,       # read-only display
                max_lines=1
            )

    # Wire up the Start button to the generator function
    # `stream=True` is what tells Gradio to call next() on the generator repeatedly
    start_btn.click(
        fn=stream_video,
        inputs=[source_box],
        outputs=[video_out, status_box],
        show_progress=False
    )


# ── Launch ────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    print(f"\n{'='*55}")
    print(f"  Crowd Management System — Step 1: Detection")
    print(f"  Opening browser UI at http://localhost:{GRADIO_PORT}")
    print(f"{'='*55}\n")

    demo.launch(
        server_port=GRADIO_PORT,
        share=GRADIO_SHARE,
        # Gradio auto-opens the browser on Windows/Mac:
        inbrowser=True
    )