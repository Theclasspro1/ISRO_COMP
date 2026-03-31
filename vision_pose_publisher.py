"""
comms/vision_pose_publisher.py
Publishes SLAM pose to ArduCopter via MAVLink.

ArduCopter accepts external position via:
  - VISION_POSITION_DELTA  (preferred: sends delta pose between frames)
  - ATT_POS_MOCAP          (absolute pose, used as fallback)

EK3_SRC1_POSXY must be set to 6 (ExternalNav) for ArduCopter to fuse this.
We set it to 0 (none) by default and only enable ExternalNav once SLAM
has accumulated enough keyframes to be trustworthy (confidence > 0.5).
"""

import time
import math
import threading
import logging
import numpy as np
from pymavlink import mavutil

log = logging.getLogger("vision_pub")


class VisionPosePublisher:
    """
    Reads pose from LidarSLAM and publishes to ArduCopter at 15Hz.
    Uses VISION_POSITION_DELTA for incremental updates (more stable
    than absolute pose when SLAM drift is small per step).
    Also sends ATT_POS_MOCAP at 2Hz as an absolute anchor.
    """

    def __init__(self, mav_conn, slam_ref):
        self._conn         = mav_conn
        self._slam         = slam_ref
        self._running      = False
        self._thread       = None
        self._prev_pose    = None
        self._prev_ts      = None
        self._ekf_switched = False   # track if we've enabled EK3 ExternalNav
        log.info("VisionPosePublisher initialised (ArduCopter)")

    def start(self):
        self._running = True
        self._thread  = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()
        log.info("Vision pose publisher started at 15Hz")

    def stop(self):
        self._running = False
        if self._thread:
            self._thread.join(timeout=2.0)

    def _loop(self):
        interval    = 1.0 / 15   # 15Hz
        mocap_every = 7          # send absolute pose every 7 ticks (~2Hz)
        tick        = 0

        while self._running:
            try:
                pose = self._slam.get_pose()
                conf = self._slam.get_confidence()
                now  = time.time()

                # Once SLAM is confident, switch EK3 to use external nav
                if not self._ekf_switched and conf > 0.5:
                    self._enable_ekf_externalnav()
                    self._ekf_switched = True

                # Send delta pose every tick
                if self._prev_pose is not None and self._prev_ts is not None:
                    dt = now - self._prev_ts
                    self._send_vision_delta(pose, self._prev_pose, dt, conf)

                # Send absolute pose every mocap_every ticks
                if tick % mocap_every == 0:
                    self._send_mocap_absolute(pose)

                self._prev_pose = pose
                self._prev_ts   = now
                tick += 1

            except Exception as e:
                log.warning(f"Vision publish error: {e}")

            time.sleep(interval)

    def _send_vision_delta(self, curr, prev, dt, confidence):
        """
        VISION_POSITION_DELTA: incremental pose change since last frame.
        ArduCopter EKF3 integrates these for smooth position tracking.
        """
        dx  = curr.x - prev.x
        dy  = curr.y - prev.y
        dz  = curr.z - prev.z
        dyaw = curr.yaw - prev.yaw

        # Wrap yaw delta to ±π
        while dyaw >  math.pi: dyaw -= 2 * math.pi
        while dyaw < -math.pi: dyaw += 2 * math.pi

        # Position confidence → lower confidence_level = ArduCopter trusts less
        conf_level = max(0, min(100, int(confidence * 100)))

        time_usec = int(time.time() * 1e6)

        self._conn.mav.vision_position_delta_send(
            time_usec,
            int(dt * 1e6),        # time_delta_usec
            [0.0, 0.0, dyaw],     # angle_delta [roll, pitch, yaw]
            [dx, dy, dz],         # position_delta [x, y, z] metres
            float(conf_level)     # confidence 0-100
        )

    def _send_mocap_absolute(self, pose):
        """
        ATT_POS_MOCAP: absolute pose as anchor to prevent drift accumulation.
        Sent at low rate so it doesn't fight with delta updates.
        """
        # Quaternion from yaw only (roll=pitch=0 for level hover assumption)
        half_yaw = pose.yaw / 2.0
        q = [
            math.cos(half_yaw),   # w
            0.0,                  # x
            0.0,                  # y
            math.sin(half_yaw),   # z
        ]

        time_usec = int(time.time() * 1e6)

        self._conn.mav.att_pos_mocap_send(
            time_usec,
            q,
            float(pose.x),
            float(pose.y),
            float(pose.z),
            # 21-element covariance (upper triangle), NaN = unknown
            [float('nan')] * 21
        )

    def _enable_ekf_externalnav(self):
        """
        Switch EK3_SRC1_POSXY to 6 (ExternalNav) once SLAM is confident.
        Before this point ArduCopter flies with no horizontal position source.
        """
        log.info("SLAM confidence > 0.5 — switching EK3 to ExternalNav position source")
        params = {
            "EK3_SRC1_POSXY": 6,   # 6 = ExternalNav
            "EK3_SRC1_VELXY": 6,   # 6 = ExternalNav velocity
        }
        from pymavlink import mavutil
        for name, value in params.items():
            self._conn.mav.param_set_send(
                self._conn.target_system,
                self._conn.target_component,
                name.encode("utf-8"),
                float(value),
                mavutil.mavlink.MAV_PARAM_TYPE_REAL32
            )
            time.sleep(0.1)
        log.info("EK3 ExternalNav enabled")