# visualization/overlay.py
# All drawing logic — bounding boxes, density grid, heatmap, force arrows,
# top-down panel, stats panels. Pure drawing — no analysis logic here.

import cv2
import numpy as np
from config import (
    GRID_ROWS, GRID_COLS, FRAME_WIDTH, FRAME_HEIGHT,
    TOPVIEW_WIDTH, TOPVIEW_HEIGHT,
    FORCE_ARROW_STRIDE, FORCE_ARROW_COLOR, FORCE_RESULTANT_COLOR
)

# ── Colour constants (BGR) ─────────────────────────────────────────────────
COLOR_BOX      = (0, 255, 0)
COLOR_TEXT     = (255, 255, 255)
COLOR_COUNT_BG = (30, 30, 30)


# ── Person boxes ───────────────────────────────────────────────────────────

def draw_person_boxes(frame: np.ndarray, boxes: list) -> np.ndarray:
    for (x1, y1, x2, y2) in boxes:
        cv2.rectangle(frame, (x1, y1), (x2, y2), COLOR_BOX, 2)
        label = "P"
        ls, bl = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        ly = max(y1 - 5, ls[1])
        cv2.rectangle(frame, (x1, ly-ls[1]-3), (x1+ls[0], ly+bl), COLOR_BOX, cv2.FILLED)
        cv2.putText(frame, label, (x1, ly-2), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0,0,0), 1)
    return frame


def draw_anchor_points(frame: np.ndarray, anchors: list) -> np.ndarray:
    for (ax, ay) in anchors:
        cv2.circle(frame, (int(ax), int(ay)), 4, (255, 255, 0), -1)
    return frame


# ── Discrete density grid ──────────────────────────────────────────────────

def draw_density_grid(frame: np.ndarray, density_result: dict,
                      calculator, show_counts=True,
                      show_grid_lines=True) -> np.ndarray:
    count_grid   = density_result['count_grid']
    density_grid = density_result['density_grid']
    overlay = frame.copy()

    for row in range(GRID_ROWS):
        for col in range(GRID_COLS):
            dv = float(density_grid[row, col])
            if dv > 0:
                scalar   = np.array([[[dv * 255]]], dtype=np.uint8)
                coloured = cv2.applyColorMap(scalar, cv2.COLORMAP_JET)
                colour   = tuple(int(c) for c in coloured[0, 0])
                x1, y1, x2, y2 = calculator.get_cell_pixel_bounds(row, col)
                cv2.rectangle(overlay, (x1, y1), (x2, y2), colour, cv2.FILLED)

    cv2.addWeighted(overlay, 0.4, frame, 0.6, 0, frame)

    if show_grid_lines:
        h, w = frame.shape[:2]
        cw, ch = w / GRID_COLS, h / GRID_ROWS
        for c in range(1, GRID_COLS):
            cv2.line(frame, (int(c*cw), 0), (int(c*cw), h), (80,80,80), 1)
        for r in range(1, GRID_ROWS):
            cv2.line(frame, (0, int(r*ch)), (w, int(r*ch)), (80,80,80), 1)

    if show_counts:
        for row in range(GRID_ROWS):
            for col in range(GRID_COLS):
                cv = int(count_grid[row, col])
                if cv == 0:
                    continue
                x1, y1, x2, y2 = calculator.get_cell_pixel_bounds(row, col)
                cx, cy = (x1+x2)//2, (y1+y2)//2
                label = str(cv)
                ts, _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2)
                tx, ty = cx - ts[0]//2, cy + ts[1]//2
                cv2.putText(frame, label, (tx+1, ty+1),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0,0,0), 2)
                cv2.putText(frame, label, (tx, ty),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.55, COLOR_TEXT, 1)
    return frame


# ── Force field arrows ─────────────────────────────────────────────────────

def draw_force_arrows(frame: np.ndarray, force_result: dict,
                      calculator) -> np.ndarray:
    """
    Renders the force field as a grid of arrows, one per cell (or every
    FORCE_ARROW_STRIDE cells for less clutter).

    Arrow properties:
      - Direction: points in the direction of net pressure force (away from density)
      - Length: proportional to normalised force magnitude
      - Colour: uniform FORCE_ARROW_COLOR (cyan-yellow) for individual cells
      - Thickness scales slightly with magnitude for visual emphasis

    We also draw the scene-level RESULTANT force as a large red arrow in the
    centre of the frame — this is the single most important indicator of where
    the crowd as a whole is being pushed.

    cv2.arrowedLine draws a line with an arrowhead at the tip. The tipLength
    parameter controls the arrowhead size as a fraction of the line length —
    0.3 means the head is 30% of the shaft length.
    """
    force_x   = force_result['force_x']
    force_y   = force_result['force_y']
    magnitude = force_result['magnitude']   # normalised 0→1

    cell_w = FRAME_WIDTH  / GRID_COLS
    cell_h = FRAME_HEIGHT / GRID_ROWS

    # Maximum arrow length in pixels (scales with cell size)
    max_arrow_len = min(cell_w, cell_h) * 0.85

    for row in range(0, GRID_ROWS, FORCE_ARROW_STRIDE):
        for col in range(0, GRID_COLS, FORCE_ARROW_STRIDE):
            mag = float(magnitude[row, col])
            if mag < 0.05:          # skip negligible forces
                continue

            # Centre pixel of this cell
            cx = int((col + 0.5) * cell_w)
            cy = int((row + 0.5) * cell_h)

            # Arrow tip = centre + force direction scaled by magnitude
            fx = float(force_x[row, col])
            fy = float(force_y[row, col])
            # Normalise direction vector so magnitude controls length, not gradient scale
            norm = np.sqrt(fx**2 + fy**2) + 1e-8
            dx = fx / norm * mag * max_arrow_len
            dy = fy / norm * mag * max_arrow_len

            tip_x = int(cx + dx)
            tip_y = int(cy + dy)

            # Clamp tip to frame bounds
            tip_x = max(0, min(FRAME_WIDTH  - 1, tip_x))
            tip_y = max(0, min(FRAME_HEIGHT - 1, tip_y))

            thickness = max(1, int(mag * 3))
            cv2.arrowedLine(frame, (cx, cy), (tip_x, tip_y),
                            FORCE_ARROW_COLOR, thickness, tipLength=0.35)

    # ── Resultant (whole-scene) arrow ──────────────────────────────────────
    # Drawn from the frame centre, scaled to be clearly visible
    rx = force_result['resultant_x']
    ry = force_result['resultant_y']
    rmag = force_result['resultant_mag']

    if rmag > 1e-3:
        fcx, fcy = FRAME_WIDTH // 2, FRAME_HEIGHT // 2
        rnorm = np.sqrt(rx**2 + ry**2) + 1e-8
        scale = min(80, max(30, rmag * 15))   # cap arrow length 30–80px
        rtip_x = int(fcx + (rx / rnorm) * scale)
        rtip_y = int(fcy + (ry / rnorm) * scale)

        # Draw a filled circle at origin so the resultant is obvious
        cv2.circle(frame, (fcx, fcy), 6, FORCE_RESULTANT_COLOR, -1)
        cv2.arrowedLine(frame, (fcx, fcy), (rtip_x, rtip_y),
                        FORCE_RESULTANT_COLOR, 3, tipLength=0.25)

        # Label with direction angle
        deg = force_result['resultant_deg']
        label = f"Net: {deg:.0f}°"
        cv2.putText(frame, label, (fcx + 10, fcy - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, FORCE_RESULTANT_COLOR, 2)

    return frame


# ── Top-down view panel ────────────────────────────────────────────────────

def draw_topdown_panel(main_frame: np.ndarray,
                       topview_bgr: np.ndarray,
                       topview_heatmap: np.ndarray,
                       topview_force_result: dict | None,
                       show_heatmap: bool = True) -> np.ndarray:
    """
    Composites the top-down view into a panel in the bottom-right corner
    of the main frame, with a thin border and label.

    We blend the warped camera image with the heatmap overlay so operators
    can see both the real floor texture AND the density field simultaneously.
    Optionally overlays force arrows on the top-down view too.

    The panel is sized to TOPVIEW_WIDTH × TOPVIEW_HEIGHT and placed at the
    bottom-right with a small margin — it sits above the frame info text.
    """
    h, w = main_frame.shape[:2]
    panel_w, panel_h = TOPVIEW_WIDTH, TOPVIEW_HEIGHT

    # Make sure the panel fits
    margin = 10
    px1 = w - panel_w - margin
    py1 = h - panel_h - margin - 25   # 25px room for frame info at bottom
    px2 = px1 + panel_w
    py2 = py1 + panel_h

    if px1 < 0 or py1 < 0:
        return main_frame   # frame too small — skip panel

    # Build the panel image
    panel = cv2.resize(topview_bgr, (panel_w, panel_h))

    if show_heatmap and topview_heatmap is not None:
        hm_resized = cv2.resize(topview_heatmap, (panel_w, panel_h))
        panel = cv2.addWeighted(hm_resized, 0.55, panel, 0.45, 0)

    # Draw force arrows on the top-down panel if available
    if topview_force_result is not None:
        panel = _draw_topview_arrows(panel, topview_force_result)

    # Border around the panel
    cv2.rectangle(panel, (0, 0), (panel_w-1, panel_h-1), (180, 180, 180), 2)

    # Label bar at top of panel
    cv2.rectangle(panel, (0, 0), (panel_w, 22), (30, 30, 30), cv2.FILLED)
    cv2.putText(panel, "Bird's-Eye View", (6, 16),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, COLOR_TEXT, 1)

    # Composite panel onto main frame
    main_frame[py1:py2, px1:px2] = panel
    return main_frame


def _draw_topview_arrows(panel: np.ndarray, force_result: dict) -> np.ndarray:
    """Draws force arrows scaled to the top-down panel dimensions."""
    force_x   = force_result['force_x']
    force_y   = force_result['force_y']
    magnitude = force_result['magnitude']

    rows, cols = force_x.shape
    cell_w = TOPVIEW_WIDTH  / cols
    cell_h = TOPVIEW_HEIGHT / rows
    max_len = min(cell_w, cell_h) * 0.8

    for row in range(0, rows, FORCE_ARROW_STRIDE):
        for col in range(0, cols, FORCE_ARROW_STRIDE):
            mag = float(magnitude[row, col])
            if mag < 0.08:
                continue
            cx = int((col + 0.5) * cell_w)
            cy = int((row + 0.5) * cell_h)
            fx, fy = float(force_x[row, col]), float(force_y[row, col])
            norm = np.sqrt(fx**2 + fy**2) + 1e-8
            tip_x = int(cx + fx/norm * mag * max_len)
            tip_y = int(cy + fy/norm * mag * max_len)
            tip_x = max(0, min(TOPVIEW_WIDTH  - 1, tip_x))
            tip_y = max(0, min(TOPVIEW_HEIGHT - 1, tip_y))
            cv2.arrowedLine(panel, (cx, cy), (tip_x, tip_y),
                            FORCE_ARROW_COLOR, 1, tipLength=0.35)
    return panel


# ── Stats panels ───────────────────────────────────────────────────────────

def draw_force_stats(frame: np.ndarray, force_result: dict) -> np.ndarray:
    """Compact force field stats in a small panel below the density stats."""
    h, w = frame.shape[:2]
    deg  = force_result['resultant_deg']
    mag  = force_result['resultant_mag']

    # Convert angle to compass direction label
    compass = _deg_to_compass(deg)

    lines = [
        f"Resultant force: {mag:.3f}  |  Direction: {deg:.1f}° ({compass})",
    ]

    font, fs, th = cv2.FONT_HERSHEY_SIMPLEX, 0.48, 1
    pad, lh = 8, 20
    panel_w, panel_h = 430, len(lines) * lh + pad * 2
    x0 = pad
    y0 = h - panel_h - pad - 65   # sit above the density stats panel

    overlay = frame.copy()
    cv2.rectangle(overlay, (x0, y0), (x0+panel_w, y0+panel_h), (20,20,20), cv2.FILLED)
    cv2.addWeighted(overlay, 0.7, frame, 0.3, 0, frame)

    for i, line in enumerate(lines):
        ty = y0 + pad + (i+1)*lh - 4
        cv2.putText(frame, line, (x0+pad, ty), font, fs, COLOR_TEXT, th)
    return frame


def _deg_to_compass(deg: float) -> str:
    """Converts an angle in degrees to a compass direction string."""
    deg = deg % 360
    dirs = ["E","NE","N","NW","W","SW","S","SE","E"]
    # Each compass direction spans 45°, starting from East (0°)
    idx = int((deg + 22.5) / 45) % 8
    return dirs[idx]


def draw_density_stats(frame: np.ndarray, stats: dict) -> np.ndarray:
    h, w = frame.shape[:2]
    lines = [
        f"Cells occupied: {stats['occupied_cells']}/{stats['total_cells']} "
        f"({stats['occupancy_pct']:.0f}%)",
        f"Mean density: {stats['mean_density']:.3f}  |  "
        f"Peak cell: {stats['max_density']} people",
        f"Avg per occupied cell: {stats['mean_per_occupied']:.1f}",
    ]
    font, fs, th = cv2.FONT_HERSHEY_SIMPLEX, 0.48, 1
    pad, lh = 8, 20
    panel_w = 430
    panel_h = len(lines) * lh + pad * 2
    x0 = pad
    y0 = h - panel_h - pad

    overlay = frame.copy()
    cv2.rectangle(overlay, (x0, y0), (x0+panel_w, y0+panel_h), (20,20,20), cv2.FILLED)
    cv2.addWeighted(overlay, 0.7, frame, 0.3, 0, frame)

    for i, line in enumerate(lines):
        ty = y0 + pad + (i+1)*lh - 4
        cv2.putText(frame, line, (x0+pad, ty), font, fs, COLOR_TEXT, th)
    return frame


def draw_count_panel(frame: np.ndarray, count: int, fps: float = 0.0) -> np.ndarray:
    pad, pw, ph = 10, 260, 75
    overlay = frame.copy()
    cv2.rectangle(overlay, (pad, pad), (pad+pw, pad+ph), COLOR_COUNT_BG, cv2.FILLED)
    cv2.addWeighted(overlay, 0.75, frame, 0.25, 0, frame)
    cv2.putText(frame, f"People: {count}", (pad+10, pad+38),
                cv2.FONT_HERSHEY_SIMPLEX, 1.0, COLOR_TEXT, 2)
    cv2.putText(frame, f"FPS: {fps:.1f}", (pad+10, pad+62),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (180,180,180), 1)
    return frame


def draw_frame_info(frame: np.ndarray, frame_number: int, source_label: str) -> np.ndarray:
    h, w = frame.shape[:2]
    text = f"{source_label} | Frame #{frame_number}"
    ts, _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1)
    x, y = w - ts[0] - 12, h - 12
    cv2.putText(frame, text, (x+1, y+1), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0,0,0), 1)
    cv2.putText(frame, text, (x, y),     cv2.FONT_HERSHEY_SIMPLEX, 0.45, (200,200,200), 1)
    return frame