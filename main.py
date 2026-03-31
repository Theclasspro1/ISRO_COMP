"""
main.py — ISRO Drone Simulation (ArduCopter)
Run: python main.py

ArduCopter SITL connection:
  - AirSim connects to ArduCopter via UDP 9002/9003 (set in settings.json)
  - Our script connects via MAVLink UDP 14550
  - Mission Planner also connects on 14550 (ArduCopter broadcasts to all)

Keyboard controls (simulation):
  Q = engage RC override (manual)
  R = release override (resume autonomous)
  Ctrl+C = emergency stop
"""

import os
import sys
import time
import logging
import threading
import pandas as pd
import cv2
import airsim
from pymavlink import mavutil

from config import (
    MAVLINK_UDP, LOG_DIR, IMG_DIR, MAP_DIR,
    VEHICLE_NAME, SIM_MODE
)
from failsafe import FailsafeManager
from flight_fsm import FlightFSM
from vision_pose_publisher import VisionPosePublisher

# ── LOGGING ───────────────────────────────────────────────────────────────────
os.makedirs(LOG_DIR, exist_ok=True)
os.makedirs(IMG_DIR, exist_ok=True)
os.makedirs(MAP_DIR, exist_ok=True)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    handlers=[
        logging.FileHandler(os.path.join(LOG_DIR, "mission.log")),
        logging.StreamHandler(sys.stdout),
    ]
)
log = logging.getLogger("main")


def connect_mavlink():
    """
    Listen for ArduCopter SITL MAVLink on UDP 14551.
    SITL sends to this port via --out=udp:127.0.0.1:14551
    Mission Planner separately receives on 14550.
    """
    log.info("Waiting for MAVLink on udp:0.0.0.0:14551...")
    try:
        conn = mavutil.mavlink_connection(
            "udpin:0.0.0.0:14551",
            source_system=255,
            dialect="ardupilotmega"
        )
        conn.wait_heartbeat(timeout=30)
        log.info(
            f"MAVLink connected — "
            f"system {conn.target_system}, component {conn.target_component}"
        )
        return conn
    except Exception as e:
        log.warning(f"MAVLink connection failed: {e}. Continuing without GCS link.")
        return None


def connect_airsim():
    """Connect to AirSim. ArduCopter vehicle name is 'Copter'."""
    log.info("Connecting to AirSim...")
    client = airsim.MultirotorClient()
    client.confirmConnection()
    client.enableApiControl(True, VEHICLE_NAME)
    log.info("AirSim connected. API control enabled.")
    return client


def set_guided_mode(mav_conn):
    """
    Set ArduCopter to GUIDED mode — equivalent to PX4 offboard.
    Our Python script commands are only accepted in GUIDED mode.
    """
    if not mav_conn:
        return
    # ArduCopter mode number for GUIDED = 4
    mav_conn.mav.set_mode_send(
        mav_conn.target_system,
        mavutil.mavlink.MAV_MODE_FLAG_CUSTOM_MODE_ENABLED,
        4   # GUIDED
    )
    log.info("ArduCopter set to GUIDED mode")
    time.sleep(0.5)


def keyboard_thread(fsm: FlightFSM):
    if not SIM_MODE:
        return
    log.info("Keyboard: Q=override, R=release, Ctrl+C=stop")

    if sys.platform == "win32":
        import msvcrt
        while fsm._running:
            if msvcrt.kbhit():
                ch = msvcrt.getch().lower()
                if ch == b'q':
                    fsm.engage_rc_override()
                    print("\n[RC] Override ENGAGED")
                elif ch == b'r':
                    fsm.release_rc_override()
                    print("\n[RC] Override RELEASED")
            time.sleep(0.05)
    else:
        import select, tty, termios
        fd  = sys.stdin.fileno()
        old = termios.tcgetattr(fd)
        try:
            tty.setraw(fd)
            while fsm._running:
                if select.select([sys.stdin], [], [], 0.05)[0]:
                    ch = sys.stdin.read(1).lower()
                    if ch == 'q':
                        fsm.engage_rc_override()
                        print("\n[RC] Override ENGAGED")
                    elif ch == 'r':
                        fsm.release_rc_override()
                        print("\n[RC] Override RELEASED")
        finally:
            termios.tcsetattr(fd, termios.TCSADRAIN, old)


def save_mission_data(fsm: FlightFSM):
    log.info("Saving mission data...")
    if fsm.telem_log:
        csv_path = os.path.join(LOG_DIR, f"telemetry_{int(time.time())}.csv")
        pd.DataFrame(fsm.telem_log).to_csv(csv_path, index=False)
        log.info(f"Telemetry: {csv_path}")
    map_img  = fsm.slam.get_map_img(size=800)
    map_path = os.path.join(MAP_DIR, f"final_map_{int(time.time())}.png")
    cv2.imwrite(map_path, map_img)
    log.info(f"Map: {map_path}")


def main():
    log.info("=" * 60)
    log.info("ISRO Drone — ArduCopter SITL")
    log.info("=" * 60)

    # Connect AirSim
    client = connect_airsim()

    # Connect MAVLink
    mav_conn = connect_mavlink()

    # Push ArduCopter params
    if mav_conn:
        FailsafeManager.push_ardupilot_params(mav_conn)
        set_guided_mode(mav_conn)

    # Build FSM
    fsm = FlightFSM(client, mav_conn)

    # Start vision pose publisher
    vision_pub = None
    if mav_conn:
        vision_pub = VisionPosePublisher(mav_conn, fsm.slam)
        vision_pub.start()
        log.info("Waiting 3s for EKF3 to initialise...")
        time.sleep(3.0)

    # Keyboard handler
    kb_thread = threading.Thread(target=keyboard_thread, args=(fsm,), daemon=True)
    kb_thread.start()

    print("\n" + "=" * 60)
    print("  Mission starting.")
    print("  Q = RC override  |  R = release  |  Ctrl+C = stop")
    print("=" * 60 + "\n")

    try:
        fsm.run()
    except KeyboardInterrupt:
        log.warning("Ctrl+C — emergency stop")
        fsm.stop()
        try:
            client.landAsync(vehicle_name=VEHICLE_NAME).join()
            client.armDisarm(False, VEHICLE_NAME)
            client.enableApiControl(False, VEHICLE_NAME)
        except Exception:
            pass
    finally:
        cv2.destroyAllWindows()
        if vision_pub:
            vision_pub.stop()
        save_mission_data(fsm)
        log.info("Mission ended.")


if __name__ == "__main__":
    main()