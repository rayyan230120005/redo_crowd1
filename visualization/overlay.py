# visualization/overlay.py
# All drawing logic — person boxes, count panel, frame info, and density grid.
#
# Design principle: this module ONLY draws. It never modifies data or runs
# analysis. Everything it needs is passed in as arguments.

import cv2
import numpy as np
from config import GRID_ROWS, GRID_COLS


# ── Color constants (BGR — OpenCV uses Blue, Green, Red order) ─────────────
COLOR_BOX      = (0, 255, 0)       # Green bounding boxes
COLOR_TEXT     = (255, 255, 255)   # White text
COLOR_COUNT_BG = (30, 30, 30)      # Dark panel background


def draw_person_boxes(frame: np.ndarray, boxes: list) -> np.ndarray:
    """Draws a green bounding box and 'P' label for each detected person."""
    for (x1, y1, x2, y2) in boxes:
        cv2.rectangle(frame, (x1, y1), (x2, y2), COLOR_BOX, thickness=2)

        label = "P"
        label_size, baseline = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        label_y = max(y1 - 5, label_size[1])

        cv2.rectangle(
            frame,
            (x1, label_y - label_size[1] - 3),
            (x1 + label_size[0], label_y + baseline),
            COLOR_BOX, cv2.FILLED
        )
        cv2.putText(frame, label, (x1, label_y - 2),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1)
    return frame


def draw_anchor_points(frame: np.ndarray, anchors: list) -> np.ndarray:
    """
    Draws a small dot at each person's anchor point (bottom-center of box).
    Useful for debugging: lets you visually confirm that anchor points are
    landing on the ground plane rather than floating mid-body.
    Dots are cyan so they're distinct from the green bounding boxes.
    """
    for (ax, ay) in anchors:
        cv2.circle(frame, (int(ax), int(ay)), radius=4,
                   color=(255, 255, 0), thickness=-1)   # filled cyan dot
    return frame


def draw_density_grid(frame: np.ndarray, density_result: dict,
                      calculator, show_counts: bool = True,
                      show_grid_lines: bool = True) -> np.ndarray:
    """
    Draws the population density grid as a colour-coded overlay on the frame.

    Each cell is filled with a semi-transparent colour that maps to its
    normalised density value (0.0 = empty/blue → 1.0 = packed/red).
    We use the classic cold-to-hot colormap: blue → cyan → green → yellow → red.
    This is the same scale used in thermal imaging and weather radar — most
    people intuitively read red as "hot/dangerous" and blue as "cool/safe",
    which maps perfectly onto crowd density.

    The cell count (number of people) is printed inside each occupied cell
    so operators can read exact values at a glance.

    Args:
        frame           — the BGR display frame to draw on (modified in place)
        density_result  — the dict returned by DensityCalculator.compute()
        calculator      — the DensityCalculator instance (for cell pixel bounds)
        show_counts     — if True, prints the person count inside each cell
        show_grid_lines — if True, draws thin grid lines between cells
    """
    count_grid   = density_result['count_grid']
    density_grid = density_result['density_grid']

    # We draw on a separate overlay image and blend it with the frame.
    # This gives us the semi-transparent effect (cells show through to the
    # video underneath) without permanently altering the pixel values.
    overlay = frame.copy()

    for row in range(GRID_ROWS):
        for col in range(GRID_COLS):
            density_val = float(density_grid[row, col])
            count_val   = int(count_grid[row, col])

            # Only colour cells that have at least one person — empty cells
            # stay transparent so the video background remains visible
            if density_val > 0:
                # Map density (0→1) to a BGR colour using OpenCV's built-in
                # COLORMAP_JET: 0.0=blue (cool/safe), 1.0=red (hot/danger)
                # We convert the scalar to a 1×1 image, apply the colormap,
                # then extract the resulting BGR colour.
                scalar = np.array([[[ density_val * 255 ]]], dtype=np.uint8)
                coloured = cv2.applyColorMap(scalar, cv2.COLORMAP_JET)
                cell_colour = tuple(int(c) for c in coloured[0, 0])

                x1, y1, x2, y2 = calculator.get_cell_pixel_bounds(row, col)
                cv2.rectangle(overlay, (x1, y1), (x2, y2), cell_colour, cv2.FILLED)

    # Blend: 40% overlay colour, 60% original video frame.
    # Alpha=0.4 is the sweet spot — dense enough to read the heatmap clearly
    # but transparent enough to still see the people underneath.
    cv2.addWeighted(overlay, 0.4, frame, 0.6, 0, frame)

    # ── Grid lines ─────────────────────────────────────────────────────────
    # Draw thin white lines to delineate cells. We draw these AFTER blending
    # so they sit on top of the colour fill and remain sharp.
    if show_grid_lines:
        h, w = frame.shape[:2]
        cell_w = w / GRID_COLS
        cell_h = h / GRID_ROWS
        line_colour = (80, 80, 80)   # dark grey — visible but not distracting

        for c in range(1, GRID_COLS):
            x = int(c * cell_w)
            cv2.line(frame, (x, 0), (x, h), line_colour, 1)

        for r in range(1, GRID_ROWS):
            y = int(r * cell_h)
            cv2.line(frame, (0, y), (w, y), line_colour, 1)

    # ── Cell count labels ──────────────────────────────────────────────────
    # Print the person count in the centre of each occupied cell.
    # We use a small font and shadow for readability on any background colour.
    if show_counts:
        for row in range(GRID_ROWS):
            for col in range(GRID_COLS):
                count_val = int(count_grid[row, col])
                if count_val == 0:
                    continue   # skip empty cells to reduce visual clutter

                x1, y1, x2, y2 = calculator.get_cell_pixel_bounds(row, col)
                cx = (x1 + x2) // 2
                cy = (y1 + y2) // 2

                label = str(count_val)
                font       = cv2.FONT_HERSHEY_SIMPLEX
                font_scale = 0.55
                thickness  = 2

                text_size, _ = cv2.getTextSize(label, font, font_scale, thickness)
                tx = cx - text_size[0] // 2
                ty = cy + text_size[1] // 2

                # Dark shadow first, then white text on top
                cv2.putText(frame, label, (tx + 1, ty + 1), font,
                            font_scale, (0, 0, 0), thickness)
                cv2.putText(frame, label, (tx, ty), font,
                            font_scale, COLOR_TEXT, thickness - 1)

    return frame


def draw_density_stats(frame: np.ndarray, stats: dict) -> np.ndarray:
    """
    Draws a compact stats panel in the bottom-left corner showing:
        - Number of occupied cells and percentage
        - Mean density and peak (max) density
        - Mean people per occupied cell

    This gives the operator a quick quantitative read on the crowd state
    without having to count individual cells visually.
    """
    h, w = frame.shape[:2]

    lines = [
        f"Cells occupied: {stats['occupied_cells']}/{stats['total_cells']} "
        f"({stats['occupancy_pct']:.0f}%)",
        f"Mean density:   {stats['mean_density']:.3f}  |  "
        f"Peak cell: {stats['max_density']} people",
        f"Avg per occupied cell: {stats['mean_per_occupied']:.1f}",
    ]

    font       = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 0.48
    thickness  = 1
    padding    = 8
    line_h     = 20

    panel_w = 430
    panel_h = len(lines) * line_h + padding * 2
    x0 = padding
    y0 = h - panel_h - padding

    # Semi-transparent dark background behind the stats text
    overlay = frame.copy()
    cv2.rectangle(overlay, (x0, y0), (x0 + panel_w, y0 + panel_h),
                  (20, 20, 20), cv2.FILLED)
    cv2.addWeighted(overlay, 0.7, frame, 0.3, 0, frame)

    for i, line in enumerate(lines):
        ty = y0 + padding + (i + 1) * line_h - 4
        cv2.putText(frame, line, (x0 + padding, ty),
                    font, font_scale, COLOR_TEXT, thickness)

    return frame


def draw_count_panel(frame: np.ndarray, count: int, fps: float = 0.0) -> np.ndarray:
    """People count + FPS panel in the top-left corner."""
    padding  = 10
    panel_w  = 260
    panel_h  = 75

    overlay = frame.copy()
    cv2.rectangle(overlay, (padding, padding),
                  (padding + panel_w, padding + panel_h), COLOR_COUNT_BG, cv2.FILLED)
    cv2.addWeighted(overlay, 0.75, frame, 0.25, 0, frame)

    cv2.putText(frame, f"People: {count}", (padding + 10, padding + 38),
                cv2.FONT_HERSHEY_SIMPLEX, 1.0, COLOR_TEXT, 2)
    cv2.putText(frame, f"FPS: {fps:.1f}", (padding + 10, padding + 62),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (180, 180, 180), 1)
    return frame


def draw_frame_info(frame: np.ndarray, frame_number: int,
                    source_label: str) -> np.ndarray:
    """Source label and frame counter in the bottom-right corner."""
    h, w = frame.shape[:2]
    info_text = f"{source_label} | Frame #{frame_number}"
    text_size, _ = cv2.getTextSize(info_text, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1)
    x = w - text_size[0] - 12
    y = h - 12
    cv2.putText(frame, info_text, (x + 1, y + 1),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 1)
    cv2.putText(frame, info_text, (x, y),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, (200, 200, 200), 1)
    return frame