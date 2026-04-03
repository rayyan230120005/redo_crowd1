# visualization/overlay.py
# All drawing logic lives here — keeps main.py clean and readable
#
# Design principle: this module ONLY draws on frames. It never modifies
# any data or runs any analysis. Pure visual output.

import cv2
import numpy as np


# ── Color constants in BGR (OpenCV uses BGR, not RGB) ──────────────────────
COLOR_BOX         = (0, 255, 0)      # Green bounding boxes around people
COLOR_BOX_HIGH    = (0, 0, 255)      # Red boxes when crowd is dense (future use)
COLOR_TEXT_BG     = (0, 0, 0)        # Black background behind text for readability
COLOR_TEXT        = (255, 255, 255)  # White text
COLOR_COUNT_BG    = (30, 30, 30)     # Dark gray for the count panel


def draw_person_boxes(frame: np.ndarray, boxes: list[list[int]]) -> np.ndarray:
    """
    Draws a bounding box around each detected person.
    
    Each box is [x1, y1, x2, y2] where (x1,y1) is top-left and (x2,y2) is
    bottom-right. We also draw a small 'P' label above each box so you can
    tell at a glance that these are person detections.
    """
    for i, (x1, y1, x2, y2) in enumerate(boxes):
        # Draw the rectangle
        cv2.rectangle(frame, (x1, y1), (x2, y2), COLOR_BOX, thickness=2)

        # Small label above the box — "P" for person
        label = "P"
        label_size, baseline = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        label_y = max(y1 - 5, label_size[1])  # Make sure label doesn't go off-screen

        # Draw a small filled rectangle behind the label for readability
        cv2.rectangle(
            frame,
            (x1, label_y - label_size[1] - 3),
            (x1 + label_size[0], label_y + baseline),
            COLOR_BOX,
            thickness=cv2.FILLED
        )
        cv2.putText(
            frame, label,
            (x1, label_y - 2),
            cv2.FONT_HERSHEY_SIMPLEX, 0.5,
            COLOR_TEXT_BG, thickness=1
        )

    return frame


def draw_count_panel(frame: np.ndarray, count: int, fps: float = 0.0) -> np.ndarray:
    """
    Draws a heads-up display panel in the top-left corner showing:
    - Current person count (large, prominent)
    - Current FPS (smaller, below count)
    
    The dark background behind the text makes it readable on any background.
    """
    h, w = frame.shape[:2]

    # Panel dimensions
    panel_w, panel_h = 260, 75
    padding = 10

    # Draw semi-transparent dark panel background
    overlay = frame.copy()
    cv2.rectangle(overlay, (padding, padding), (padding + panel_w, padding + panel_h), COLOR_COUNT_BG, cv2.FILLED)
    # Blend the overlay with the original so it's semi-transparent (α=0.75)
    cv2.addWeighted(overlay, 0.75, frame, 0.25, 0, frame)

    # Large count text
    count_text = f"People: {count}"
    cv2.putText(
        frame, count_text,
        (padding + 10, padding + 38),
        cv2.FONT_HERSHEY_SIMPLEX, 1.0,
        COLOR_TEXT, thickness=2
    )

    # Smaller FPS text below
    fps_text = f"FPS: {fps:.1f}"
    cv2.putText(
        frame, fps_text,
        (padding + 10, padding + 62),
        cv2.FONT_HERSHEY_SIMPLEX, 0.55,
        (180, 180, 180), thickness=1   # Dimmer gray — less important info
    )

    return frame


def draw_frame_info(frame: np.ndarray, frame_number: int, source_label: str) -> np.ndarray:
    """
    Draws source label (e.g., 'Webcam' or 'YouTube') and frame number
    in the bottom-right corner — handy for debugging and recordings.
    """
    h, w = frame.shape[:2]
    info_text = f"{source_label} | Frame #{frame_number}"
    text_size, _ = cv2.getTextSize(info_text, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1)
    
    x = w - text_size[0] - 12
    y = h - 12
    
    # Shadow for readability
    cv2.putText(frame, info_text, (x + 1, y + 1), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 1)
    cv2.putText(frame, info_text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (200, 200, 200), 1)
    
    return frame