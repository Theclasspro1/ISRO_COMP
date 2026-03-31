"""
ISRO Drone Simulation - Master Configuration
All tunable parameters live here. Touch nothing else to change behaviour.
"""

# ─── AIRSIM / ARDUPILOT CONNECTION ──────────────────────────────────────────
AIRSIM_IP          = "127.0.0.1"
MAVLINK_UDP        = "udp:127.0.0.1:14551"   # our script — Mission Planner uses 14550
VEHICLE_NAME       = "Copter"                 # must match settings.json vehicle key

# ─── SENSOR NAMES (must match settings_ISRO.json) ───────────────────────────
LIDAR_NAME         = "Lidar1"
CAM_FORWARD        = "front_center"
CAM_DOWNWARD       = "downward"

# ─── LIDAR CONFIG (VLP-16 generalised) ──────────────────────────────────────
LIDAR_CHANNELS     = 16
LIDAR_VFOV_DEG     = 30.0          # ±15° vertical  (VLP-16 spec)
LIDAR_MAX_RANGE    = 20.0          # metres, reliable range
LIDAR_HZ           = 10            # rotations per second

# Channel angle map: VLP-16 vertical angles in degrees (top to bottom)
LIDAR_CHANNEL_ANGLES = [
    15.0, 13.0, 11.0, 9.0, 7.0, 5.0, 3.0, 1.0,
    -1.0, -3.0, -5.0, -7.0, -9.0, -11.0, -13.0, -15.0
]

# Channels used for obstacle detection (upper half, pointing forward/up)
OBSTACLE_CHANNELS  = list(range(0, 8))     # channels 0-7  (+15° to +1°)
# Channels used for terrain mapping (lower half, pointing down)
TERRAIN_CHANNELS   = list(range(8, 16))    # channels 8-15 (-1° to -15°)

# ─── SLAM ────────────────────────────────────────────────────────────────────
MAP_SIZE_METERS    = 500           # local map is 500×500 m
MAP_RES            = 0.2           # 20 cm per cell
GRID_SIZE          = int(MAP_SIZE_METERS / MAP_RES)
CENTER_OFFSET      = GRID_SIZE // 2

ICP_MAX_ITER       = 30            # ICP scan matching iterations
ICP_TOLERANCE      = 1e-4          # convergence threshold
ICP_MAX_CORR_DIST  = 2.0           # metres - max correspondence distance

LOOP_CLOSURE_DIST  = 3.0           # metres - if revisiting within this, do loop closure
LOOP_CLOSURE_SCORE = 0.85          # ICP fitness score threshold to accept closure

# ─── OBSTACLE AVOIDANCE ──────────────────────────────────────────────────────
OBS_STOP_DIST      = 3.0           # metres - stop and replan if obstacle within this
OBS_WARN_DIST      = 6.0           # metres - slow down
OBS_BODY_FILTER    = 0.6           # metres - ignore points closer than this (drone body)
OBS_Z_FILTER       = 0.8           # ± metres vertical slice for obstacle detection

# ─── FLIGHT PARAMETERS ───────────────────────────────────────────────────────
TAKEOFF_ALT        = -3.0          # NED: negative = up, 3m AGL
CRUISE_ALT         = -3.0
CRUISE_SPEED       = 1.5           # m/s normal cruise
SLOW_SPEED         = 0.5           # m/s near obstacles / inspection
RETURN_SPEED       = 2.0           # m/s RTH cruise
MAX_YAW_RATE       = 30.0          # deg/s

# ─── SEARCH PATTERN (boustrophedon / lawnmower) ──────────────────────────────
SEARCH_RADIUS      = 200.0         # metres from home - sim default (tune up for real)
LANE_WIDTH         = 8.0           # metres between lawnmower lanes (half LiDAR range)
SEARCH_SPEED       = 1.0           # m/s during search to give camera time to process

# ─── GROUND MATCHING ─────────────────────────────────────────────────────────
REFERENCE_IMG_PATH = "reference_map.png"   # preloaded satellite/aerial reference
MATCH_THRESHOLD    = 0.75          # ORB/SIFT match confidence to trigger inspect
INSPECT_RADIUS     = 5.0           # metres radius for confirmation circle
INSPECT_ALT        = -1.5          # NED: descend to 1.5m for close inspection
INSPECT_CIRCLES    = 2             # number of confirmation circles

# ─── ARUCO / PRECISION LANDING ───────────────────────────────────────────────
ARUCO_DICT         = "DICT_4X4_50"        # ArUco dictionary
ARUCO_MARKER_ID    = 0                    # marker ID on base station
ARUCO_MARKER_SIZE  = 0.3                  # metres - physical size
DOCK_ALIGN_THRESH  = 0.05                 # metres - position error acceptable for dock
DOCK_DESCENT_SPEED = 0.3                  # m/s slow descent during aruco lock

# ─── BATTERY / FAILSAFE ──────────────────────────────────────────────────────
BATTERY_CAPACITY_MAH   = 4000
BATTERY_RTH_PCT        = 50.0      # % - script triggers RTH
BATTERY_FORCE_RTH_PCT  = 30.0      # % - script forces RTH even mid-manoeuvre
# PX4 hardware failsafes (set via MAVLink params on startup):
BATTERY_WARN_PCT       = 15.0      # COM_LOW_BAT_ACT = warn
BATTERY_CRIT_PCT       = 10.0      # COM_LOW_BAT_ACT = RTL
BATTERY_EMERGENCY_PCT  = 5.0       # COM_LOW_BAT_ACT = land immediately

# Geofence: hard boundary in local frame (metres from home)
GEOFENCE_RADIUS    = 250.0         # if breached → RTH immediately

# RC loss timeout before script declares override
RC_LOSS_TIMEOUT_S  = 2.0

# ─── TELEMETRY (RF TX - no images ever) ─────────────────────────────────────
TELEM_HZ           = 2             # telemetry broadcast rate
TELEM_FIELDS       = [
    "timestamp", "mode", "battery_pct", "rel_x", "rel_y", "rel_z",
    "yaw_deg", "obs_dist", "slam_confidence"
]

# ─── PREFLIGHT CHECKS ────────────────────────────────────────────────────────
PREFLIGHT_LIDAR_MIN_POINTS = 100   # minimum points in first scan to pass
PREFLIGHT_CAM_CHECK        = True  # verify camera returns valid frame
PREFLIGHT_IMU_SETTLE_S     = 8.0   # seconds to wait for EKF to settle (baro+IMU needs ~8s)

# ─── LOGGING ─────────────────────────────────────────────────────────────────
LOG_DIR            = "mission_logs"
IMG_DIR            = "mission_images"    # stored locally, never transmitted
MAP_DIR            = "mission_maps"
SAVE_INTERVAL_S    = 2.0           # save images/maps every N seconds

# ─── SIMULATION FLAGS ────────────────────────────────────────────────────────
SIM_MODE           = True          # False = real hardware (disables some shortcuts)
SIM_BATTERY_DRAIN  = True          # simulate battery drain in AirSim
SIM_BATTERY_RATE   = 0.05          # % per second drain rate in sim