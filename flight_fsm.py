"""
mission/flight_fsm.py
Central flight state machine.
States: PREFLIGHT → TAKEOFF → SEARCH → INSPECT → RTH → DOCK → LAND → DONE
RC override can interrupt any state except LAND/DONE.
All failsafes are checked every tick and can force state transitions.
"""

import time
import math
import logging
import threading
import numpy as np
from enum import Enum, auto
from typing import Optional

import airsim

from config import (
    TAKEOFF_ALT, CRUISE_SPEED, SLOW_SPEED, RETURN_SPEED,
    SEARCH_SPEED, CRUISE_ALT, MAX_YAW_RATE,
    DOCK_DESCENT_SPEED, INSPECT_ALT, INSPECT_CIRCLES, INSPECT_RADIUS,
    BATTERY_RTH_PCT, PREFLIGHT_LIDAR_MIN_POINTS,
    PREFLIGHT_CAM_CHECK, PREFLIGHT_IMU_SETTLE_S,
    OBS_STOP_DIST, OBS_WARN_DIST, VEHICLE_NAME, LIDAR_NAME,
    CAM_FORWARD, CAM_DOWNWARD
)
from failsafe import FailsafeManager, FailsafeLevel
from lidar_slam import LidarSLAM
from search_pattern import SearchExecutor
from aruco_landing import ArucoLandingGuide, MarkerDetection
from ground_matcher import GroundMatcher

log = logging.getLogger("fsm")


class State(Enum):
    PREFLIGHT = auto()
    TAKEOFF   = auto()
    SEARCH    = auto()
    INSPECT   = auto()
    RTH       = auto()
    DOCK      = auto()
    LAND      = auto()
    DONE      = auto()
    RC_MANUAL = auto()   # RC override active
    EMERGENCY = auto()   # crash guard / unrecoverable


class FlightFSM:
    """
    Orchestrates the full mission. Call .run() to start the blocking mission loop.
    """

    def __init__(self, client: airsim.MultirotorClient, mav_conn=None):
        self.client     = client
        self.mav_conn   = mav_conn   # MAVLink connection for ArduCopter commands
        self.slam       = LidarSLAM()
        self.failsafe   = FailsafeManager()
        self.aruco      = ArucoLandingGuide()
        self.matcher    = GroundMatcher()
        self.searcher:  Optional[SearchExecutor] = None

        self.state       = State.PREFLIGHT
        self._prev_state = None
        self._running    = True
        self._lock       = threading.Lock()

        self._inspect_circles_done = 0
        self._inspect_angle        = 0.0
        self._inspect_target       = None

        self._rc_override  = False
        self._last_rc_tick = time.time()

        # Telemetry log for CSV
        self.telem_log = []

        log.info("FlightFSM initialised")

    # ── MAIN LOOP ─────────────────────────────────────────────────────────────

    def run(self):
        """Blocking mission loop. Returns when state == DONE."""
        log.info("Mission loop starting")
        last_time = time.time()

        while self._running:
            now = time.time()
            dt  = now - last_time
            last_time = now

            # ── 1. SENSOR READ ────────────────────────────────────────────────
            lidar_data  = self._get_lidar()
            cam_scene   = self._get_camera(CAM_FORWARD,   airsim.ImageType.Scene)
            cam_down    = self._get_camera(CAM_DOWNWARD,  airsim.ImageType.Scene)
            state_px4   = self.client.getMultirotorState()
            kin         = state_px4.kinematics_estimated
            yaw         = airsim.to_eularian_angles(kin.orientation)[2]
            pos         = kin.position
            bat_pct     = self.failsafe.get_battery_pct()

            # ── 2. SLAM UPDATE ────────────────────────────────────────────────
            if lidar_data and len(lidar_data.point_cloud) > 0:
                self.slam.update(lidar_data.point_cloud, yaw, pos.z_val, dt)

            pose        = self.slam.get_pose()
            obs_dist    = self.slam.get_obstacle_dist()

            # ── 3. FAILSAFE CHECK ─────────────────────────────────────────────
            self.failsafe.update_position(pose.x, pose.y)
            self.failsafe.update_battery(bat_pct)
            fs = self.failsafe.check()

            new_state = self._apply_failsafe(fs)
            if new_state and new_state != self.state:
                self._transition(new_state, reason=str(fs))

            # ── 4. RC OVERRIDE CHECK (MAVLink mode + keyboard) ────────────────
            # ArduCopter GUIDED mode (4) = our script in control
            # Any other pilot-selectable mode = RC override active
            if self.mav_conn:
                msg = self.mav_conn.recv_match(type='HEARTBEAT', blocking=False)
                if msg and hasattr(msg, 'custom_mode'):
                    ardu_mode = msg.custom_mode
                    # STABILIZE=0, ACRO=1, ALT_HOLD=2, AUTO=3, LOITER=5
                    # CIRCLE=7, SPORT=16, DRIFT=11 — all mean pilot has control
                    pilot_modes = {0, 1, 2, 5, 7, 8, 11, 16, 17}
                    if ardu_mode in pilot_modes:
                        if not self._rc_override:
                            self._rc_override = True
                            log.warning(f"RC OVERRIDE: ArduCopter mode={ardu_mode}")
                    elif ardu_mode == 4:   # GUIDED = our control
                        if self._rc_override:
                            self._rc_override = False
                            log.info("GUIDED mode restored — resuming autonomous")

            if self._rc_override and self.state not in (State.LAND, State.DONE, State.EMERGENCY):
                if self.state != State.RC_MANUAL:
                    self._transition(State.RC_MANUAL, reason="RC override engaged")

            # ── 5. STATE MACHINE TICK ─────────────────────────────────────────
            self._tick_state(pose, obs_dist, bat_pct, cam_scene, cam_down, yaw, dt)

            # ── 6. TELEMETRY ──────────────────────────────────────────────────
            self._log_telem(pose, obs_dist, bat_pct)

            # ── 7. DISPLAY ────────────────────────────────────────────────────
            self._update_display(cam_scene)

            # Done check
            if self.state == State.DONE:
                log.info("Mission complete. Exiting loop.")
                break

            time.sleep(0.05)   # ~20 Hz loop

    # ── STATE TICK ────────────────────────────────────────────────────────────

    def _tick_state(self, pose, obs_dist, bat_pct, cam_scene, cam_down, yaw, dt):
        s = self.state

        if s == State.PREFLIGHT:
            self._do_preflight()

        elif s == State.TAKEOFF:
            self._do_takeoff(pose)

        elif s == State.SEARCH:
            self._do_search(pose, obs_dist, bat_pct, cam_scene)

        elif s == State.INSPECT:
            self._do_inspect(pose, obs_dist, cam_scene)

        elif s == State.RTH:
            self._do_rth(pose, obs_dist)

        elif s == State.DOCK:
            self._do_dock(pose, cam_down)

        elif s == State.LAND:
            self._do_land()

        elif s == State.RC_MANUAL:
            self._do_rc_manual()

        elif s == State.EMERGENCY:
            self._do_emergency()

    # ── INDIVIDUAL STATE HANDLERS ─────────────────────────────────────────────

    def _do_preflight(self):
        log.info("PREFLIGHT: waiting for EKF to settle...")
        time.sleep(PREFLIGHT_IMU_SETTLE_S)

        # Arm via MAVLink (ArduCopter) with retry
        armed = False
        for attempt in range(10):
            try:
                # ArduCopter: arm via MAVLink command_long
                if self.mav_conn:
                    self.mav_conn.mav.command_long_send(
                        self.mav_conn.target_system,
                        self.mav_conn.target_component,
                        400,   # MAV_CMD_COMPONENT_ARM_DISARM
                        0,
                        1,     # 1=arm
                        21196, # force arm magic number
                        0, 0, 0, 0, 0
                    )
                    time.sleep(1.0)
                # Also arm via AirSim API
                self.client.armDisarm(True, VEHICLE_NAME)
                armed = True
                log.info(f"Armed on attempt {attempt + 1}")
                break
            except Exception as e:
                log.warning(f"Arm attempt {attempt + 1} failed: {e} — retrying in 2s")
                time.sleep(2.0)

        if not armed:
            log.error("PREFLIGHT FAIL: could not arm after 10 attempts")
            self._transition(State.EMERGENCY, reason="Arm failed")
            return

        self.failsafe.set_armed(True)

        # LiDAR check
        lidar = self._get_lidar()
        if lidar is None or len(lidar.point_cloud) < PREFLIGHT_LIDAR_MIN_POINTS * 3:
            log.error("PREFLIGHT FAIL: LiDAR not returning enough points")
            self._transition(State.EMERGENCY, reason="LiDAR preflight fail")
            return

        # Camera check
        if PREFLIGHT_CAM_CHECK:
            img = self._get_camera(CAM_FORWARD, airsim.ImageType.Scene)
            if img is None or img.size == 0:
                log.error("PREFLIGHT FAIL: Camera not responding")
                self._transition(State.EMERGENCY, reason="Camera preflight fail")
                return

        # Set home
        state = self.client.getMultirotorState(vehicle_name=VEHICLE_NAME)
        p = state.kinematics_estimated.position
        self.slam.set_home(p.x_val, p.y_val, p.z_val)
        self.failsafe.set_home(p.x_val, p.y_val)

        self.searcher = SearchExecutor(home_x=p.x_val, home_y=p.y_val)

        log.info("PREFLIGHT: all checks passed")
        self._transition(State.TAKEOFF, reason="Preflight OK")

    def _do_takeoff(self, pose):
        log.info(f"TAKEOFF: climbing to {abs(TAKEOFF_ALT)}m...")
        self.client.takeoffAsync().join()
        # Move to cruise altitude
        self.client.moveToZAsync(TAKEOFF_ALT, 1.0).join()
        log.info("TAKEOFF complete")
        self._transition(State.SEARCH, reason="At cruise altitude")

    def _do_search(self, pose, obs_dist, bat_pct, cam_scene):
        # Battery check for RTH trigger
        if bat_pct <= BATTERY_RTH_PCT:
            self._transition(State.RTH, reason=f"Battery {bat_pct:.1f}% — planned RTH")
            return

        # Search pattern tick
        still_searching, target = self.searcher.tick(pose.x, pose.y)
        if not still_searching:
            log.info("Search pattern complete, returning home")
            self._transition(State.RTH, reason="Pattern complete")
            return

        # Obstacle avoidance during search
        if obs_dist < OBS_STOP_DIST:
            self._avoid_obstacle(pose)
            return

        speed = SLOW_SPEED if obs_dist < OBS_WARN_DIST else SEARCH_SPEED

        # Fly toward next waypoint
        self._fly_to_local(target[0], target[1], CRUISE_ALT, speed, pose)

        # Ground matching on camera feed
        if cam_scene is not None and cam_scene.size > 0:
            match = self.matcher.check(cam_scene)
            if match.confidence > 0.75:
                self._inspect_target = (pose.x, pose.y)
                self._transition(State.INSPECT, reason=f"Ground match {match.confidence:.2f}")

        log.debug(
            f"SEARCH | wp={self.searcher.current_idx}/{len(self.searcher.waypoints)} "
            f"| obs={obs_dist:.1f}m | bat={bat_pct:.1f}%"
        )

    def _do_inspect(self, pose, obs_dist, cam_scene):
        """Orbit the matched point at low altitude to confirm match."""
        if self._inspect_target is None:
            self._transition(State.SEARCH, reason="No inspect target")
            return

        tx, ty = self._inspect_target

        # Descend to inspect altitude first
        self.client.moveToZAsync(INSPECT_ALT, 0.5).join()

        # Orbit: compute next point on circle
        self._inspect_angle += 0.05   # radians per tick
        orbit_x = tx + INSPECT_RADIUS * math.cos(self._inspect_angle)
        orbit_y = ty + INSPECT_RADIUS * math.sin(self._inspect_angle)

        self._fly_to_local(orbit_x, orbit_y, INSPECT_ALT, SLOW_SPEED, pose)

        # Count circles
        if self._inspect_angle >= 2 * math.pi * (self._inspect_circles_done + 1):
            self._inspect_circles_done += 1
            log.info(f"Inspection circle {self._inspect_circles_done}/{INSPECT_CIRCLES}")

            if self._inspect_circles_done >= INSPECT_CIRCLES:
                log.info("Inspection complete — images stored locally")
                self._inspect_circles_done = 0
                self._inspect_angle = 0.0
                self._transition(State.SEARCH, reason="Inspection done")
                return

    def _do_rth(self, pose, obs_dist):
        """Return to home using SLAM pose, with obstacle avoidance."""
        home = self.slam.home
        dx = home.x - pose.x
        dy = home.y - pose.y
        dist_home = math.sqrt(dx**2 + dy**2)

        log.debug(f"RTH | dist_to_home={dist_home:.1f}m | obs={obs_dist:.1f}m")

        if dist_home < 1.5:
            log.info("Home reached — transitioning to DOCK")
            self._transition(State.DOCK, reason="Home reached")
            return

        if obs_dist < OBS_STOP_DIST:
            self._avoid_obstacle(pose)
            return

        speed = SLOW_SPEED if obs_dist < OBS_WARN_DIST else RETURN_SPEED
        self._fly_to_local(home.x, home.y, CRUISE_ALT, speed, pose)

    def _do_dock(self, pose, cam_down):
        """
        ArUco-guided precision landing on base station.
        Phase 1: hover and yaw-scan to find marker
        Phase 2: align horizontally above marker
        Phase 3: slow descent to dock contact
        """
        if cam_down is None or cam_down.size == 0:
            log.warning("DOCK: no downward camera image, holding position")
            return

        altitude = abs(self.slam.get_pose().z)
        det = self.aruco.process_frame(cam_down, altitude)

        if not det.detected:
            # Hover and yaw-scan slowly to find marker
            self.client.moveByVelocityBodyFrameAsync(0, 0, 0, 0.1,
                yaw_mode=airsim.YawMode(True, 15.0)).join()
            return

        if not self.aruco.is_aligned(det):
            # Align horizontally above marker
            vx, vy, yaw_r = self.aruco.get_velocity_correction(det)
            self.client.moveByVelocityBodyFrameAsync(vx, vy, 0, 0.1,
                yaw_mode=airsim.YawMode(True, yaw_r)).join()
            return

        # Aligned — descend slowly
        log.info(f"DOCK: aligned, descending at {DOCK_DESCENT_SPEED} m/s")
        self.client.moveByVelocityBodyFrameAsync(0, 0, DOCK_DESCENT_SPEED, 0.1,
            yaw_mode=airsim.YawMode(False, 0)).join()

        # Detect landing (altitude < 0.15m above ground)
        if altitude < 0.15:
            log.info("DOCK: contact confirmed — transitioning to LAND")
            self._transition(State.LAND, reason="Dock contact")

    def _do_land(self):
        log.info("LAND: landing...")
        self.client.landAsync(vehicle_name=VEHICLE_NAME).join()
        # Disarm via MAVLink
        if self.mav_conn:
            self.mav_conn.mav.command_long_send(
                self.mav_conn.target_system,
                self.mav_conn.target_component,
                400, 0, 0, 21196, 0, 0, 0, 0, 0  # disarm
            )
        self.client.armDisarm(False, VEHICLE_NAME)
        self.client.enableApiControl(False, VEHICLE_NAME)
        self._transition(State.DONE, reason="Landed and disarmed")

    def _do_rc_manual(self):
        """
        RC manual override is active.
        Script yields control — PX4 handles RC inputs directly.
        We monitor for override release (keyboard 'r' in sim).
        """
        log.debug("RC_MANUAL: waiting for override release")
        if not self._rc_override:
            log.info("RC override released — resuming autonomous")
            resume_state = self._prev_state if self._prev_state not in (
                None, State.RC_MANUAL, State.LAND, State.DONE, State.EMERGENCY
            ) else State.SEARCH
            if self.searcher is not None:
                self.searcher.skip_to_nearest(
                    self.slam.pose.x, self.slam.pose.y
                )
            self._transition(resume_state, reason="RC released")

    def _do_emergency(self):
        log.critical("EMERGENCY: attempting immediate land")
        try:
            self.client.landAsync(vehicle_name=VEHICLE_NAME).join()
            self.client.armDisarm(False, VEHICLE_NAME)
        except Exception as e:
            log.critical(f"Emergency land failed: {e}")
        self._transition(State.DONE, reason="Emergency handled")

    # ── HELPERS ───────────────────────────────────────────────────────────────

    def _fly_to_local(self, tx: float, ty: float, tz: float, speed: float, pose):
        """
        Issue a single velocity command toward a local (x,y,z) target.
        Converts world-frame direction to body-frame velocity.
        """
        dx = tx - pose.x
        dy = ty - pose.y
        dist = math.sqrt(dx**2 + dy**2)

        if dist < 0.3:
            return

        # World frame unit vector
        ux = dx / dist
        uy = dy / dist

        # Rotate to body frame (yaw)
        c = math.cos(-pose.yaw)
        s = math.sin(-pose.yaw)
        bvx = ux * c - uy * s
        bvy = ux * s + uy * c

        vx = bvx * min(speed, dist)
        vy = bvy * min(speed, dist)

        # Altitude correction
        current_z = self.slam.get_pose().z
        vz = (tz - current_z) * 0.5
        vz = np.clip(vz, -1.0, 1.0)

        # Yaw toward target
        desired_yaw = math.degrees(math.atan2(dy, dx))
        yaw_err = desired_yaw - math.degrees(pose.yaw)
        # Normalise to ±180
        while yaw_err > 180:  yaw_err -= 360
        while yaw_err < -180: yaw_err += 360
        yaw_rate = np.clip(yaw_err * 0.5, -MAX_YAW_RATE, MAX_YAW_RATE)

        self.client.moveByVelocityBodyFrameAsync(
            float(vx), float(vy), float(vz), 0.1,
            yaw_mode=airsim.YawMode(True, yaw_rate)
        ).join()

    def _avoid_obstacle(self, pose):
        """Simple spin-in-place avoidance: yaw until obstacle clears."""
        log.warning(f"Obstacle within {OBS_STOP_DIST}m — spinning to avoid")
        self.client.moveByVelocityBodyFrameAsync(
            -0.3, 0, 0, 0.2,
            yaw_mode=airsim.YawMode(True, MAX_YAW_RATE)
        ).join()

    def _apply_failsafe(self, fs) -> Optional[State]:
        """Map failsafe level to state transition. Returns new state or None."""
        if fs.level == FailsafeLevel.NONE:
            return None
        if fs.level in (FailsafeLevel.BATTERY_RTH, FailsafeLevel.FORCE_RTH,
                        FailsafeLevel.GEOFENCE, FailsafeLevel.RC_LOSS,
                        FailsafeLevel.BATTERY_LOW, FailsafeLevel.BATTERY_CRIT):
            return State.RTH
        if fs.level in (FailsafeLevel.BATTERY_EMRG, FailsafeLevel.CRASH_GUARD):
            return State.EMERGENCY
        return None

    def _transition(self, new_state: State, reason: str = ""):
        if new_state == self.state:
            return
        log.info(f"STATE: {self.state.name} → {new_state.name} | {reason}")
        self._prev_state = self.state
        self.state = new_state

    # ── SENSOR HELPERS ────────────────────────────────────────────────────────

    def _get_lidar(self):
        try:
            return self.client.getLidarData(LIDAR_NAME, VEHICLE_NAME)
        except Exception as e:
            log.warning(f"LiDAR read error: {e}")
            return None

    def _get_camera(self, cam_name: str, img_type) -> np.ndarray:
        try:
            responses = self.client.simGetImages([
                airsim.ImageRequest(cam_name, img_type, False, False)
            ], VEHICLE_NAME)
            if not responses:
                return None
            r = responses[0]
            img1d = np.frombuffer(r.image_data_uint8, dtype=np.uint8)
            return img1d.reshape(r.height, r.width, 3) if img1d.size > 0 else None
        except Exception as e:
            log.warning(f"Camera read error ({cam_name}/{img_type}): {e}")
            return None

    # ── TELEMETRY / DISPLAY ───────────────────────────────────────────────────

    def _log_telem(self, pose, obs_dist, bat_pct):
        entry = {
            "ts"         : int(time.time() * 1000),
            "state"      : self.state.name,
            "bat_pct"    : round(bat_pct, 2),
            "rel_x"      : round(pose.x, 3),
            "rel_y"      : round(pose.y, 3),
            "rel_z"      : round(pose.z, 3),
            "yaw_deg"    : round(math.degrees(pose.yaw), 1),
            "obs_dist"   : round(obs_dist, 2),
            "slam_conf"  : round(self.slam.get_confidence(), 3),
            "search_pct" : round(self.searcher.progress_pct(), 1) if self.searcher else 0.0,
        }
        self.telem_log.append(entry)

        # Print to console at ~2 Hz (every 10 ticks at 20Hz)
        if len(self.telem_log) % 10 == 0:
            print(
                f"\r[{self.state.name:10s}] bat={bat_pct:5.1f}% "
                f"pos=({pose.x:6.1f},{pose.y:6.1f}) "
                f"obs={obs_dist:5.1f}m "
                f"conf={self.slam.get_confidence():.2f}   ",
                end=""
            )

    def _update_display(self, cam_scene):
        import cv2
        if cam_scene is not None and cam_scene.size > 0:
            cv2.imshow("Forward View", cam_scene)
        map_img = self.slam.get_map_img()
        cv2.imshow("SLAM Map", map_img)
        cv2.waitKey(1)

    # ── RC OVERRIDE (called from keyboard handler in main.py) ─────────────────

    def engage_rc_override(self):
        self._rc_override = True
        log.warning("RC OVERRIDE ENGAGED")

    def release_rc_override(self):
        self._rc_override = False
        log.info("RC override released")

    def stop(self):
        self._running = False