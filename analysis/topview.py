# analysis/topview.py
# Homographic projection — transforms camera-view frames and anchor points
# into a bird's-eye top-down map using a perspective warp matrix.
#
# Core concept:
#   A camera projects 3D → 2D, discarding depth information and distorting
#   spatial relationships via perspective. A homography is the inverse of that
#   projection for a FLAT PLANE (the ground). By defining four points that are
#   coplanar in reality (e.g. corners of a floor tile or a rectangular room),
#   we can compute a 3×3 matrix H such that:
#       point_topdown = H @ point_camera
#   After this transform, equal distances in the top-down image correspond to
#   equal distances on the real ground plane — no more perspective distortion.
#
# Two calibration modes:
#   AUTO  — uses the four corners of the full camera frame as source points.
#            Works immediately with no user interaction. Best for cameras
#            pointing mostly downward or when a rough approximation is fine.
#   MANUAL — user clicks 4 points on a known ground rectangle for accuracy.
#            Best for angled cameras where perspective distortion is strong.

import cv2
import numpy as np
from config import TOPVIEW_WIDTH, TOPVIEW_HEIGHT, FRAME_WIDTH, FRAME_HEIGHT


class TopViewTransformer:
    """
    Manages the homographic transformation between camera view and top-down view.

    State machine:
        UNCALIBRATED  — no source points set yet, warp unavailable
        CALIBRATED    — homography matrix computed, warp available

    For manual calibration the 4 source points should be clicked in ORDER:
        top-left → top-right → bottom-right → bottom-left
    They should mark the corners of any known rectangle on the ground plane.
    """

    # Destination rectangle in top-down space — we warp the source quad
    # onto this full rectangle, stretching it to fill the output canvas.
    _DST_POINTS = np.array([
        [0,              0             ],   # top-left
        [TOPVIEW_WIDTH,  0             ],   # top-right
        [TOPVIEW_WIDTH,  TOPVIEW_HEIGHT],   # bottom-right
        [0,              TOPVIEW_HEIGHT],   # bottom-left
    ], dtype=np.float32)

    def __init__(self):
        self.H          = None
        self.H_inv      = None
        self.src_points = None
        self.calibrated = False
        self.mode       = 'uncalibrated'   # 'auto' | 'manual' | 'uncalibrated'

        print(f"[TopView] Output canvas: {TOPVIEW_WIDTH}×{TOPVIEW_HEIGHT}px")
        print("[TopView] Awaiting calibration (auto or manual)")

    # ── Calibration ───────────────────────────────────────────────────────

    def auto_calibrate(self):
        """
        Calibrates using the four corners of the full camera frame as source
        points. This tells the homography: "treat the entire camera frame as
        if it were a flat rectangle viewed from directly above."

        The result is a stretched top-down approximation of the full scene.
        It works well when the camera has a mostly downward angle. For cameras
        mounted at a sharp horizontal angle the warp will look skewed, but it
        still shows the entire area without requiring any user interaction.

        Think of it like unfolding a piece of paper that's been tilted toward
        you — you're essentially flattening the perspective back to a rectangle.
        The corners of the camera frame become the corners of the top-down canvas.
        """
        # Full frame corners in camera pixel space: TL, TR, BR, BL
        src = np.array([
            [0,            0           ],   # top-left
            [FRAME_WIDTH,  0           ],   # top-right
            [FRAME_WIDTH,  FRAME_HEIGHT],   # bottom-right
            [0,            FRAME_HEIGHT],   # bottom-left
        ], dtype=np.float32)

        self.src_points = src
        self.H     = cv2.getPerspectiveTransform(src, self._DST_POINTS)
        self.H_inv = cv2.getPerspectiveTransform(self._DST_POINTS, src)
        self.calibrated = True
        self.mode = 'auto'

        print("[TopView] Auto-calibrated using full frame corners.")

    def set_source_points(self, points: list):
        """
        Manual calibration — receives 4 (x, y) pixel coordinates from the
        camera view and computes the homography matrix from them.

        Args:
            points: list of 4 (x, y) tuples in camera-frame pixel space,
                    in order: top-left, top-right, bottom-right, bottom-left
        """
        if len(points) != 4:
            raise ValueError(f"Need exactly 4 points, got {len(points)}")

        self.src_points = np.array(points, dtype=np.float32)
        self.H     = cv2.getPerspectiveTransform(self.src_points, self._DST_POINTS)
        self.H_inv = cv2.getPerspectiveTransform(self._DST_POINTS, self.src_points)
        self.calibrated = True
        self.mode = 'manual'

        print(f"[TopView] Manually calibrated with points: {points}")

    def reset(self):
        """Clears calibration — user can re-click new reference points."""
        self.H = self.H_inv = self.src_points = None
        self.calibrated = False
        self.mode = 'uncalibrated'
        print("[TopView] Calibration reset.")

    # ── Transformation ────────────────────────────────────────────────────

    def warp_frame(self, frame: np.ndarray) -> np.ndarray:
        """
        Applies the perspective warp to produce a bird's-eye view image.

        cv2.warpPerspective applies H to every pixel using backward mapping —
        for each output pixel it traces back through H_inv to find the
        corresponding source pixel and samples it with INTER_LINEAR interpolation.
        BORDER_CONSTANT fills any uncovered area with black.
        """
        if not self.calibrated:
            # Return a black canvas with an "uncalibrated" message
            canvas = np.zeros((TOPVIEW_HEIGHT, TOPVIEW_WIDTH, 3), dtype=np.uint8)
            cv2.putText(canvas, "Click 4 points to calibrate",
                        (20, TOPVIEW_HEIGHT // 2), cv2.FONT_HERSHEY_SIMPLEX,
                        0.7, (100, 100, 100), 2)
            return canvas

        return cv2.warpPerspective(
            frame, self.H,
            (TOPVIEW_WIDTH, TOPVIEW_HEIGHT),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=(0, 0, 0)
        )

    def transform_anchors(self, anchors: list) -> list:
        """
        Maps foot-position anchor points from camera space to top-down space
        using the same homography H that warps the image, so a person's dot
        in the top-down view lands exactly where their feet appear in the
        warped image.

        Points that transform outside the canvas bounds are filtered out —
        they were outside the calibrated ground region anyway.
        """
        if not self.calibrated or not anchors:
            return []

        pts = np.array(anchors, dtype=np.float32).reshape(-1, 1, 2)
        transformed = cv2.perspectiveTransform(pts, self.H).reshape(-1, 2)

        result = []
        for (x, y) in transformed:
            if 0 <= x <= TOPVIEW_WIDTH and 0 <= y <= TOPVIEW_HEIGHT:
                result.append((float(x), float(y)))
        return result

    def draw_calibration_overlay(self, frame: np.ndarray,
                                 clicked_points: list) -> np.ndarray:
        """
        Draws the calibration UI on top of the camera frame — circles at each
        clicked point, connecting lines, numbered labels, and an instruction
        message so the user knows exactly what to do next.
        """
        frame  = frame.copy()
        colors = [(0,255,255), (0,200,255), (0,100,255), (255,100,0)]
        labels = ["1:TL", "2:TR", "3:BR", "4:BL"]

        for i, pt in enumerate(clicked_points):
            x, y = int(pt[0]), int(pt[1])
            cv2.circle(frame, (x, y), 8, colors[i], -1)
            cv2.putText(frame, labels[i], (x+10, y-10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, colors[i], 2)

        if len(clicked_points) >= 2:
            for i in range(len(clicked_points) - 1):
                p1 = (int(clicked_points[i][0]),   int(clicked_points[i][1]))
                p2 = (int(clicked_points[i+1][0]), int(clicked_points[i+1][1]))
                cv2.line(frame, p1, p2, (255, 255, 0), 2)
            if len(clicked_points) == 4:
                p1 = (int(clicked_points[3][0]), int(clicked_points[3][1]))
                p2 = (int(clicked_points[0][0]), int(clicked_points[0][1]))
                cv2.line(frame, p1, p2, (255, 255, 0), 2)

        remaining = 4 - len(clicked_points)
        msg = (f"Click {remaining} more point(s): {labels[len(clicked_points)]}"
               if remaining > 0 else "✓ Calibrated — click Reset to redo")
        cv2.putText(frame, msg, (15, 35), cv2.FONT_HERSHEY_SIMPLEX,
                    0.7, (255, 255, 255), 2)
        return frame


def build_topdown_density_grid(transformed_anchors: list,
                                grid_rows: int, grid_cols: int) -> np.ndarray:
    """
    Builds a count grid from top-down anchor points — identical logic to
    DensityCalculator.compute() but works in the top-down coordinate space
    rather than the camera-view space.

    Returns a (grid_rows × grid_cols) int32 count array that can be fed
    directly into HeatmapGenerator.generate() to produce a top-down heatmap.
    """
    count_grid = np.zeros((grid_rows, grid_cols), dtype=np.int32)
    if not transformed_anchors:
        return count_grid

    cell_w = TOPVIEW_WIDTH  / grid_cols
    cell_h = TOPVIEW_HEIGHT / grid_rows

    for (x, y) in transformed_anchors:
        col = int(x / cell_w)
        row = int(y / cell_h)
        col = max(0, min(col, grid_cols - 1))
        row = max(0, min(row, grid_rows - 1))
        count_grid[row, col] += 1

    return count_grid