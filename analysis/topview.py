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
# Usage flow:
#   1. User clicks 4 points in the camera view (any flat rectangle on the floor)
#   2. TopViewTransformer.set_source_points() stores them
#   3. compute_homography() calculates H
#   4. Every frame: warp_frame() gives the bird's-eye image
#              and transform_anchors() maps foot-positions to top-down space

import cv2
import numpy as np
from config import TOPVIEW_WIDTH, TOPVIEW_HEIGHT


class TopViewTransformer:
    """
    Manages the homographic transformation between camera view and top-down view.

    State machine:
        UNCALIBRATED  — no source points set yet, warp unavailable
        CALIBRATED    — homography matrix computed, warp available

    The 4 source points should be clicked in ORDER:
        top-left → top-right → bottom-right → bottom-left
    (like drawing a quadrilateral clockwise from the top-left corner)
    They should mark the corners of any known rectangle on the ground plane —
    a floor tile, a mat, a painted box, or the corners of the camera's field
    of view if the camera is pointing straight down.
    """

    # Destination rectangle in top-down space — we warp the source quad
    # onto this full rectangle, stretching it to fill the output canvas.
    # This gives maximum resolution regardless of the source quad's shape.
    _DST_POINTS = np.array([
        [0,              0             ],   # top-left
        [TOPVIEW_WIDTH,  0             ],   # top-right
        [TOPVIEW_WIDTH,  TOPVIEW_HEIGHT],   # bottom-right
        [0,              TOPVIEW_HEIGHT],   # bottom-left
    ], dtype=np.float32)

    def __init__(self):
        self.H          = None          # 3×3 homography matrix
        self.H_inv      = None          # inverse — for mapping back if needed
        self.src_points = None          # 4 user-clicked points in camera space
        self.calibrated = False

        print(f"[TopView] Output canvas: {TOPVIEW_WIDTH}×{TOPVIEW_HEIGHT}px")
        print("[TopView] Awaiting calibration points (4 clicks in camera view)")

    # ── Calibration ───────────────────────────────────────────────────────

    def set_source_points(self, points: list[tuple[float, float]]):
        """
        Receives 4 (x, y) pixel coordinates from the camera view,
        computes the homography matrix, and marks the transformer as calibrated.

        Args:
            points: list of 4 (x, y) tuples in camera-frame pixel space,
                    in order: top-left, top-right, bottom-right, bottom-left
        """
        if len(points) != 4:
            raise ValueError(f"Need exactly 4 points, got {len(points)}")

        self.src_points = np.array(points, dtype=np.float32)

        # cv2.getPerspectiveTransform computes the exact 3×3 matrix that maps
        # our 4 source points to the 4 destination corners. It's a closed-form
        # solution — given 4 point correspondences, the homography is unique.
        self.H     = cv2.getPerspectiveTransform(self.src_points, self._DST_POINTS)
        self.H_inv = cv2.getPerspectiveTransform(self._DST_POINTS, self.src_points)

        self.calibrated = True
        print(f"[TopView] Calibrated with points: {points}")

    def reset(self):
        """Clears calibration — user can re-click new reference points."""
        self.H = self.H_inv = self.src_points = None
        self.calibrated = False
        print("[TopView] Calibration reset.")

    # ── Transformation ────────────────────────────────────────────────────

    def warp_frame(self, frame: np.ndarray) -> np.ndarray:
        """
        Applies the perspective warp to produce a bird's-eye view image.

        cv2.warpPerspective applies the homography H to every pixel in the
        source frame using backward mapping — for each output pixel, it traces
        back through H_inv to find the corresponding source pixel and samples
        it. INTER_LINEAR interpolation gives smooth results.

        BORDER_CONSTANT fills any area outside the warped region with black.
        This happens at the edges of the output canvas where the source image
        doesn't cover (common when the source quad is smaller than the frame).
        """
        if not self.calibrated:
            # Return a black canvas with "uncalibrated" message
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

    def transform_anchors(self, anchors: list[tuple[float, float]]) -> list[tuple[float, float]]:
        """
        Maps foot-position anchor points from camera space to top-down space.

        We use the same homography H that warps the image. This ensures that
        a person's anchor dot in the top-down view lands at exactly the same
        position as their feet appear in the warped image.

        The math: for each point p = (x, y), compute H @ [x, y, 1]ᵀ, then
        divide by the third (homogeneous) coordinate w to get the final (x', y').
        This division by w is the "perspective divide" — it's what makes the
        math work for projective transformations.

        Points that transform outside the canvas bounds are filtered out
        (they were outside the calibrated ground region anyway).
        """
        if not self.calibrated or not anchors:
            return []

        pts = np.array(anchors, dtype=np.float32).reshape(-1, 1, 2)
        transformed = cv2.perspectiveTransform(pts, self.H)
        transformed = transformed.reshape(-1, 2)

        result = []
        for (x, y) in transformed:
            # Only keep points that fall within the top-down canvas
            if 0 <= x <= TOPVIEW_WIDTH and 0 <= y <= TOPVIEW_HEIGHT:
                result.append((float(x), float(y)))
        return result

    def draw_calibration_overlay(self, frame: np.ndarray,
                                 clicked_points: list) -> np.ndarray:
        """
        Draws the calibration UI on top of the camera frame:
        - Circles at each clicked point
        - Lines connecting them to show the selected quadrilateral
        - Numbered labels so the user knows the click order
        """
        frame = frame.copy()
        colors = [(0,255,255), (0,200,255), (0,100,255), (255,100,0)]  # distinct per corner
        labels = ["1:TL", "2:TR", "3:BR", "4:BL"]

        for i, pt in enumerate(clicked_points):
            x, y = int(pt[0]), int(pt[1])
            cv2.circle(frame, (x, y), 8, colors[i], -1)
            cv2.putText(frame, labels[i], (x + 10, y - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, colors[i], 2)

        # Draw connecting lines once we have 2+ points
        if len(clicked_points) >= 2:
            for i in range(len(clicked_points) - 1):
                p1 = (int(clicked_points[i][0]),   int(clicked_points[i][1]))
                p2 = (int(clicked_points[i+1][0]), int(clicked_points[i+1][1]))
                cv2.line(frame, p1, p2, (255, 255, 0), 2)
            # Close the quad when all 4 points are placed
            if len(clicked_points) == 4:
                p1 = (int(clicked_points[3][0]), int(clicked_points[3][1]))
                p2 = (int(clicked_points[0][0]), int(clicked_points[0][1]))
                cv2.line(frame, p1, p2, (255, 255, 0), 2)

        # Instruction text
        remaining = 4 - len(clicked_points)
        msg = (f"Click {remaining} more point(s): {labels[len(clicked_points)]}"
               if remaining > 0 else "✓ Calibrated — click Reset to redo")
        cv2.putText(frame, msg, (15, 35), cv2.FONT_HERSHEY_SIMPLEX,
                    0.7, (255, 255, 255), 2)
        return frame


def build_topdown_density_grid(transformed_anchors: list[tuple[float, float]],
                                grid_rows: int, grid_cols: int) -> np.ndarray:
    """
    Builds a count grid from top-down anchor points.
    Identical logic to DensityCalculator.compute() but works on the
    top-down coordinate space rather than camera-view space.

    Returns a (grid_rows × grid_cols) int32 count array.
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