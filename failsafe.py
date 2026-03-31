"""
failsafe/failsafe_manager.py
Monitors all safety conditions for ArduCopter SITL.
ArduCopter uses different param names from PX4 — completely rewritten.
"""

import time
import math
import threading
import logging
from enum import IntEnum
from config import (
    BATTERY_RTH_PCT, BATTERY_FORCE_RTH_PCT, BATTERY_WARN_PCT,
    BATTERY_CRIT_PCT, BATTERY_EMERGENCY_PCT,
    GEOFENCE_RADIUS, RC_LOSS_TIMEOUT_S, SIM_MODE,
    SIM_BATTERY_DRAIN, SIM_BATTERY_RATE
)

log = logging.getLogger("failsafe")


class FailsafeLevel(IntEnum):
    NONE         = 0
    BATTERY_RTH  = 1
    FORCE_RTH    = 2
    GEOFENCE     = 3
    RC_LOSS      = 4
    BATTERY_LOW  = 5
    BATTERY_CRIT = 6
    BATTERY_EMRG = 7
    CRASH_GUARD  = 8


class FailsafeStatus:
    def __init__(self, level: FailsafeLevel, message: str):
        self.level   = level
        self.message = message
        self.ts      = time.time()

    def __repr__(self):
        return f"[{self.level.name}] {self.message}"


class FailsafeManager:

    def __init__(self):
        self._lock           = threading.Lock()
        self._battery_pct    = 100.0
        self._home_x         = 0.0
        self._home_y         = 0.0
        self._pos_x          = 0.0
        self._pos_y          = 0.0
        self._rc_last_seen   = time.time()
        self._rc_active      = True
        self._imu_accel_g    = 0.0
        self._armed          = False
        self._sim_start_time = time.time()
        log.info("FailsafeManager initialised (ArduCopter)")

    def update_battery(self, pct: float):
        with self._lock:
            self._battery_pct = pct

    def update_position(self, x: float, y: float):
        with self._lock:
            self._pos_x = x
            self._pos_y = y

    def set_home(self, x: float, y: float):
        with self._lock:
            self._home_x = x
            self._home_y = y

    def update_rc(self, signal_present: bool):
        with self._lock:
            if signal_present:
                self._rc_last_seen = time.time()
            self._rc_active = signal_present

    def update_imu(self, accel_g: float):
        with self._lock:
            self._imu_accel_g = accel_g

    def set_armed(self, armed: bool):
        with self._lock:
            self._armed = armed

    def get_battery_pct(self) -> float:
        if SIM_MODE and SIM_BATTERY_DRAIN:
            elapsed = time.time() - self._sim_start_time
            pct = max(0.0, 100.0 - elapsed * SIM_BATTERY_RATE)
            with self._lock:
                self._battery_pct = pct
            return pct
        with self._lock:
            return self._battery_pct

    def check(self) -> FailsafeStatus:
        bat = self.get_battery_pct()
        with self._lock:
            dx     = self._pos_x - self._home_x
            dy     = self._pos_y - self._home_y
            dist   = math.sqrt(dx*dx + dy*dy)
            rc_age = time.time() - self._rc_last_seen
            armed  = self._armed
            accel  = self._imu_accel_g

        status = FailsafeStatus(FailsafeLevel.NONE, "Nominal")

        if BATTERY_FORCE_RTH_PCT < bat <= BATTERY_RTH_PCT:
            status = FailsafeStatus(FailsafeLevel.BATTERY_RTH,
                f"Battery {bat:.1f}% — planned RTH")
        if BATTERY_WARN_PCT < bat <= BATTERY_FORCE_RTH_PCT:
            status = FailsafeStatus(FailsafeLevel.FORCE_RTH,
                f"Battery {bat:.1f}% — forcing RTH")
        if dist > GEOFENCE_RADIUS:
            status = FailsafeStatus(FailsafeLevel.GEOFENCE,
                f"Geofence breached at {dist:.1f}m")
        if rc_age > RC_LOSS_TIMEOUT_S and not self._rc_active:
            status = FailsafeStatus(FailsafeLevel.RC_LOSS,
                f"RC lost for {rc_age:.1f}s")
        if BATTERY_CRIT_PCT < bat <= BATTERY_WARN_PCT:
            status = FailsafeStatus(FailsafeLevel.BATTERY_LOW,
                f"Battery LOW {bat:.1f}%")
        if BATTERY_EMERGENCY_PCT < bat <= BATTERY_CRIT_PCT:
            status = FailsafeStatus(FailsafeLevel.BATTERY_CRIT,
                f"Battery CRITICAL {bat:.1f}%")
        if bat <= BATTERY_EMERGENCY_PCT:
            status = FailsafeStatus(FailsafeLevel.BATTERY_EMRG,
                f"Battery EMERGENCY {bat:.1f}% — land NOW")
        if armed and accel > 8.0:
            status = FailsafeStatus(FailsafeLevel.CRASH_GUARD,
                f"High-G {accel:.1f}g — crash guard")

        if status.level != FailsafeLevel.NONE:
            log.warning(str(status))
        return status

    @staticmethod
    def push_ardupilot_params(mav_conn):
        """
        Push ArduCopter V4.6.x params via MAVLink at startup.
        ARMING_CHECK=0 is sim-only — set to 1 on real hardware.
        """
        from pymavlink import mavutil

        params = {
            # GPS-denied EKF3 setup
            "EK3_ENABLE"        : 1,
            "EK3_SRC1_POSXY"    : 0,   # 0=none, script provides XY via vision
            "EK3_SRC1_VELXY"    : 0,
            "EK3_SRC1_POSZ"     : 1,   # 1=baro
            "EK3_SRC1_VELZ"     : 0,
            "EK3_SRC1_YAW"      : 1,   # 1=compass
            "AHRS_EKF_TYPE"     : 3,   # use EKF3

            # Arming — disable checks for sim, re-enable for hardware
            "ARMING_CHECK"      : 0,

            # Compass
            "COMPASS_ENABLE"    : 1,
            "COMPASS_USE"       : 1,
            "COMPASS_USE2"      : 0,
            "COMPASS_USE3"      : 0,

            # Battery failsafe (ArduCopter param names)
            "BATT_MONITOR"      : 4,
            "BATT_CAPACITY"     : 4000,
            "BATT_LOW_VOLT"     : 14.0,
            "BATT_CRT_VOLT"     : 13.2,
            "BATT_FS_LOW_ACT"   : 2,   # 2=RTL
            "BATT_FS_CRT_ACT"   : 1,   # 1=Land

            # Disable RC and GCS failsafes in sim
            "FS_THR_ENABLE"     : 0,
            "FS_GCS_ENABLE"     : 0,

            # Geofence off until flying works
            "FENCE_ENABLE"      : 0,
            "FENCE_TYPE"        : 2,
            "FENCE_RADIUS"      : 250,
            "FENCE_ACTION"      : 1,

            # Terrain off
            "TERRAIN_ENABLE"    : 0,
        }

        log.info("Pushing ArduCopter params via MAVLink...")
        for name, value in params.items():
            mav_conn.mav.param_set_send(
                mav_conn.target_system,
                mav_conn.target_component,
                name.encode("utf-8"),
                float(value),
                mavutil.mavlink.MAV_PARAM_TYPE_REAL32
            )
            time.sleep(0.05)
        log.info("ArduCopter params pushed.")