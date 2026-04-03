# detectors/yolo_detector.py
# Core person detection using YOLOv8
#
# How YOLO works (quick mental model):
# The model divides each frame into a grid, predicts bounding boxes and
# class probabilities for each cell, then applies Non-Maximum Suppression
# (NMS) to remove overlapping boxes. We filter to class_id=0 (person) only.

import cv2
import numpy as np
from ultralytics import YOLO
from config import YOLO_MODEL, CONFIDENCE_THRESHOLD, PERSON_CLASS_ID


class PersonDetector:
    """
    Wraps YOLOv8 inference and exposes a clean detect() interface.
    
    On first instantiation, YOLOv8 will auto-download the model weights
    (~6MB for nano) if they're not already cached locally.
    """

    def __init__(self):
        print(f"[YOLO] Loading model: {YOLO_MODEL}")
        self.model = YOLO(YOLO_MODEL)
        print(f"[YOLO] Model loaded. Running on: {self._get_device()}")

    def _get_device(self) -> str:
        """Reports whether YOLO is using GPU or CPU — useful for debugging perf."""
        import torch
        return "GPU (CUDA)" if torch.cuda.is_available() else "CPU"

    def detect(self, frame: np.ndarray) -> tuple[list[list[int]], int]:
        """
        Runs YOLO inference on a single BGR frame (standard OpenCV format).
        
        Returns:
            boxes   — list of [x1, y1, x2, y2] bounding boxes for each detected person
            count   — total number of people detected in this frame
        
        The 'verbose=False' flag suppresses YOLO's per-frame console output,
        which would otherwise flood the terminal during video processing.
        """
        results = self.model(
            frame,
            conf=CONFIDENCE_THRESHOLD,
            classes=[PERSON_CLASS_ID],   # Only detect people — ignore cars, dogs, etc.
            verbose=False
        )

        boxes = []

        # results[0] contains detections for our single frame
        # .boxes holds all bounding box data; we iterate and extract coordinates
        for box in results[0].boxes:
            x1, y1, x2, y2 = box.xyxy[0].tolist()   # xyxy = top-left, bottom-right corners
            boxes.append([int(x1), int(y1), int(x2), int(y2)])

        return boxes, len(boxes)

    def detect_with_confidence(self, frame: np.ndarray) -> tuple[list[dict], int]:
        """
        Extended version that also returns confidence scores per detection.
        Useful for debugging or filtering further downstream.
        
        Returns list of dicts: {'box': [x1,y1,x2,y2], 'conf': float}
        """
        results = self.model(
            frame,
            conf=CONFIDENCE_THRESHOLD,
            classes=[PERSON_CLASS_ID],
            verbose=False
        )

        detections = []
        for box in results[0].boxes:
            x1, y1, x2, y2 = box.xyxy[0].tolist()
            confidence = float(box.conf[0])
            detections.append({
                'box': [int(x1), int(y1), int(x2), int(y2)],
                'conf': round(confidence, 3)
            })

        return detections, len(detections)