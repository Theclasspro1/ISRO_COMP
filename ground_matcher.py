"""
nav/ground_matcher.py
Compares downward camera feed against a preloaded reference image.
Uses ORB feature matching. Returns a confidence score 0-1.
"""

import cv2
import numpy as np
import logging
import os
from dataclasses import dataclass
from config import REFERENCE_IMG_PATH, MATCH_THRESHOLD

log = logging.getLogger("matcher")


@dataclass
class MatchResult:
    confidence: float = 0.0
    matched:    bool  = False
    match_x:    float = 0.0   # pixel location in reference where match found
    match_y:    float = 0.0


class GroundMatcher:
    """
    Loads a reference aerial/satellite image at startup.
    Each call to check() runs ORB matching against the current camera frame.
    """

    def __init__(self):
        self._orb = cv2.ORB_create(nfeatures=500)
        self._bf  = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
        self._ref_kp   = None
        self._ref_desc = None
        self._ref_img  = None
        self._ready    = False

        self._load_reference()

    def _load_reference(self):
        if not os.path.exists(REFERENCE_IMG_PATH):
            log.warning(
                f"Reference image not found at '{REFERENCE_IMG_PATH}'. "
                "Ground matching disabled — drone will search full pattern."
            )
            return

        img = cv2.imread(REFERENCE_IMG_PATH, cv2.IMREAD_GRAYSCALE)
        if img is None:
            log.error("Failed to load reference image")
            return

        self._ref_img  = img
        self._ref_kp, self._ref_desc = self._orb.detectAndCompute(img, None)
        self._ready = True
        log.info(
            f"Reference loaded: {REFERENCE_IMG_PATH} | "
            f"{len(self._ref_kp)} keypoints extracted"
        )

    def check(self, frame_bgr: np.ndarray) -> MatchResult:
        """
        Compare a camera frame against the reference.
        Returns MatchResult. confidence=0 if no reference loaded.
        """
        result = MatchResult()

        if not self._ready or frame_bgr is None or frame_bgr.size == 0:
            return result

        gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
        kp, desc = self._orb.detectAndCompute(gray, None)

        if desc is None or len(kp) < 10:
            return result

        try:
            matches = self._bf.match(self._ref_desc, desc)
        except cv2.error:
            return result

        if not matches:
            return result

        # Sort by distance, keep best 20%
        matches = sorted(matches, key=lambda m: m.distance)
        good    = matches[:max(1, len(matches) // 5)]

        # Confidence: ratio of good matches to total keypoints
        confidence = len(good) / max(len(self._ref_kp), 1)
        confidence = min(1.0, confidence * 5.0)   # scale so 20% match = 1.0

        result.confidence = confidence
        result.matched    = confidence >= MATCH_THRESHOLD

        if result.matched:
            # Approximate match location in reference
            ref_pts = np.float32([self._ref_kp[m.queryIdx].pt for m in good])
            result.match_x = float(ref_pts[:, 0].mean())
            result.match_y = float(ref_pts[:, 1].mean())
            log.info(f"Ground match! confidence={confidence:.2f} at ({result.match_x:.0f}, {result.match_y:.0f})px")

        return result