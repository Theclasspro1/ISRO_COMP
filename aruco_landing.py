"""
nav/aruco_landing.py
Detects ArUco marker on base station from downward camera feed.
Guides drone to align and descend precisely onto the dock.
"""

import cv2
import cv2.aruco as aruco
import numpy as np
import logging
import math
from dataclasses import dataclass
from typing import Optional, Tuple
from config import (
    ARUCO_DICT, ARUCO_MARKER_ID, ARUCO_MARKER_SIZE,
    DOCK_ALIGN_THRESH, DOCK_DESCENT_SPEED
)

log = logging.getLogger("aruco")


# Camera intrinsics - calibrate for real hardware
# These are approximate values for a 640x480 90° FOV camera
_FX = 320.0   # focal length x (pixels)
_FY = 320.0   # focal length y
_CX = 320.0   # principal point x
_CY = 240.0   # principal point y

CAMERA_MATRIX = np.array([
    [_FX, 0.0, _CX],
    [0.0, _FY, _CY],
    [0.0, 0.0, 1.0]
], dtype=np.float32)

DIST_COEFFS = np.zeros((4, 1), dtype=np.float32)   # assume no distortion in sim


def _get_aruco_dict():
    """Get ArUco dictionary - handles both old and new OpenCV ArUco API."""
    dict_map = {
        "DICT_4X4_50"  : aruco.DICT_4X4_50,
        "DICT_4X4_100" : aruco.DICT_4X4_100,
        "DICT_6X6_250" : aruco.DICT_6X6_250,
    }
    dict_id = dict_map.get(ARUCO_DICT, aruco.DICT_4X4_50)
    try:
        # OpenCV 4.7+ API
        return aruco.getPredefinedDictionary(dict_id)
    except AttributeError:
        return aruco.Dictionary_get(dict_id)


def _get_aruco_detector():
    try:
        params = aruco.DetectorParameters()
        dictionary = _get_aruco_dict()
        return aruco.ArucoDetector(dictionary, params)
    except AttributeError:
        return None   # fallback to old API


_ARUCO_DICT     = _get_aruco_dict()
_ARUCO_DETECTOR = _get_aruco_detector()
_ARUCO_PARAMS   = aruco.DetectorParameters_create() if _ARUCO_DETECTOR is None else None


@dataclass
class MarkerDetection:
    detected:    bool  = False
    marker_id:   int   = -1
    offset_x:    float = 0.0   # metres: positive = marker is to the RIGHT of camera center
    offset_y:    float = 0.0   # metres: positive = marker is FORWARD of camera center
    distance_z:  float = 0.0   # metres below drone
    yaw_error:   float = 0.0   # radians: rotation needed to align heading


class ArucoLandingGuide:
    """
    Processes camera frames to detect ArUco markers.
    Returns velocity corrections to align the drone above the marker.
    """

    def __init__(self):
        self._last_detection = MarkerDetection()
        self._detection_count = 0
        log.info(f"ArucoLandingGuide ready — watching for marker ID {ARUCO_MARKER_ID}")

    def process_frame(self, img_bgr: np.ndarray, altitude_m: float) -> MarkerDetection:
        """
        img_bgr: downward-facing camera image (BGR, 640x480)
        altitude_m: current altitude above ground (positive metres)
        Returns MarkerDetection with pixel-to-metre converted offsets.
        """
        result = MarkerDetection()

        if img_bgr is None or img_bgr.size == 0:
            return result

        gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)

        # Detect markers
        if _ARUCO_DETECTOR is not None:
            corners, ids, _ = _ARUCO_DETECTOR.detectMarkers(gray)
        else:
            corners, ids, _ = aruco.detectMarkers(gray, _ARUCO_DICT, parameters=_ARUCO_PARAMS)

        if ids is None:
            self._last_detection = result
            return result

        # Find our specific marker
        for i, mid in enumerate(ids.flatten()):
            if mid != ARUCO_MARKER_ID:
                continue

            # Pose estimation
            rvecs, tvecs, _ = aruco.estimatePoseSingleMarkers(
                [corners[i]], ARUCO_MARKER_SIZE, CAMERA_MATRIX, DIST_COEFFS
            )
            tvec = tvecs[0][0]   # [x_cam, y_cam, z_cam] in camera frame
            rvec = rvecs[0][0]

            # Camera frame → body frame
            # AirSim front_center camera: X=right, Y=down, Z=forward
            # We want body frame: X=forward, Y=left
            # tvec from ArUco: x=right, y=down, z=forward (camera convention)
            offset_right   = tvec[0]   # positive = marker is to right
            offset_forward = tvec[2]   # positive = marker is forward

            # Convert camera pixel offset to body-frame metres
            # (tvec is already in metres if ARUCO_MARKER_SIZE is in metres)
            result.detected   = True
            result.marker_id  = int(mid)
            result.offset_x   = offset_right     # body Y axis (right = positive)
            result.offset_y   = offset_forward   # body X axis (forward = positive)
            result.distance_z = float(altitude_m)

            # Yaw error from rotation vector
            rot_mat, _ = cv2.Rodrigues(rvec)
            yaw_err = math.atan2(rot_mat[1, 0], rot_mat[0, 0])
            result.yaw_error = yaw_err

            self._detection_count += 1

            if self._detection_count % 10 == 0:
                log.info(
                    f"ArUco ID={mid} | offset=({offset_right:.2f}, {offset_forward:.2f})m "
                    f"| alt={altitude_m:.2f}m | yaw_err={math.degrees(yaw_err):.1f}°"
                )
            break

        self._last_detection = result
        return result

    def get_velocity_correction(self, det: MarkerDetection, gain: float = 0.5
                                ) -> Tuple[float, float, float]:
        """
        Given a MarkerDetection, return (vx, vy, yaw_rate) body-frame corrections
        to centre the drone over the marker.
        gain: proportional gain (tune lower if oscillating)
        """
        if not det.detected:
            return 0.0, 0.0, 0.0

        vx       = np.clip(det.offset_y * gain, -0.5, 0.5)   # forward/back
        vy       = np.clip(det.offset_x * gain, -0.5, 0.5)   # left/right
        yaw_rate = np.clip(math.degrees(det.yaw_error) * 0.5, -15.0, 15.0)

        return float(vx), float(vy), float(yaw_rate)

    def is_aligned(self, det: MarkerDetection) -> bool:
        """True when drone is close enough above marker to begin final descent."""
        if not det.detected:
            return False
        pos_err = math.sqrt(det.offset_x**2 + det.offset_y**2)
        return pos_err < DOCK_ALIGN_THRESH

    def draw_debug(self, img_bgr: np.ndarray, det: MarkerDetection) -> np.ndarray:
        """Draw overlay on image for debugging."""
        out = img_bgr.copy()
        h, w = out.shape[:2]
        cx, cy = w // 2, h // 2

        # Crosshair
        cv2.line(out, (cx - 20, cy), (cx + 20, cy), (0, 255, 0), 1)
        cv2.line(out, (cx, cy - 20), (cx, cy + 20), (0, 255, 0), 1)

        if det.detected:
            # Show offset arrow
            arrow_x = cx + int(det.offset_x * 100)
            arrow_y = cy - int(det.offset_y * 100)
            cv2.arrowedLine(out, (cx, cy), (arrow_x, arrow_y), (0, 100, 255), 2)
            cv2.putText(out,
                f"ID={det.marker_id} Δ({det.offset_x:.2f},{det.offset_y:.2f})m",
                (10, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 100), 1)
            aligned_txt = "ALIGNED" if self.is_aligned(det) else "ALIGNING..."
            cv2.putText(out, aligned_txt,
                (10, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                (0, 255, 0) if self.is_aligned(det) else (0, 165, 255), 1)
        else:
            cv2.putText(out, "SEARCHING FOR MARKER",
                (10, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 100, 255), 1)

        return out