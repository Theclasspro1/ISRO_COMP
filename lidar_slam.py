"""
slam/lidar_slam.py
ICP-based LiDAR odometry + occupancy grid mapping with loop closure.
Replaces dead reckoning entirely. Single source of truth for pose.
"""

import math
import threading
import logging
import numpy as np
import cv2
from dataclasses import dataclass
from typing import Optional, List, Tuple
from config import (
    MAP_RES, GRID_SIZE, CENTER_OFFSET,
    ICP_MAX_ITER, ICP_TOLERANCE, ICP_MAX_CORR_DIST,
    LOOP_CLOSURE_DIST, LOOP_CLOSURE_SCORE,
    LIDAR_MAX_RANGE, OBS_BODY_FILTER, OBS_Z_FILTER,
    OBSTACLE_CHANNELS, TERRAIN_CHANNELS,
    LIDAR_CHANNELS, LIDAR_CHANNEL_ANGLES
)

log = logging.getLogger("slam")


@dataclass
class Pose:
    x:   float = 0.0
    y:   float = 0.0
    z:   float = 0.0
    yaw: float = 0.0   # radians

    def as_array(self) -> np.ndarray:
        return np.array([self.x, self.y, self.yaw])

    def distance_to(self, other: "Pose") -> float:
        return math.sqrt((self.x - other.x)**2 + (self.y - other.y)**2)


@dataclass
class KeyFrame:
    """Stored scan at a moment in time for loop closure."""
    pose:   Pose
    points: np.ndarray   # Nx2 in world frame


class LidarSLAM:
    """
    Full SLAM pipeline:
    1. Split incoming LiDAR point cloud by channel into obstacle / terrain sets
    2. Run ICP scan matching against previous scan for odometry
    3. Update occupancy grid (raycasting)
    4. Detect loop closures when revisiting known areas
    5. Expose obstacle distance and terrain height for navigation
    """

    def __init__(self):
        self._lock          = threading.Lock()
        self.pose           = Pose()
        self.home           = Pose()

        # 127=unknown, 255=free, 0=occupied
        self.grid           = np.full((GRID_SIZE, GRID_SIZE), 127, dtype=np.uint8)

        self._prev_obs_pts  = None   # previous obstacle scan (Nx2 body frame)
        self._keyframes: List[KeyFrame] = []
        self._last_kf_pose  = Pose()

        self._min_obs_dist  = LIDAR_MAX_RANGE
        self._terrain_z     = 0.0    # estimated ground height below drone
        self.confidence     = 1.0    # 0-1, drops with poor ICP fitness

        log.info("LidarSLAM initialised")

    # ── PUBLIC: update called every loop tick ─────────────────────────────────

    def update(self, raw_point_cloud: List[float], yaw_rad: float, z_ned: float, dt: float):
        """
        Main entry. raw_point_cloud is flat [x,y,z, x,y,z, ...] from AirSim.
        yaw_rad: current yaw from PX4 EKF (used as heading anchor).
        z_ned:   altitude in NED (negative = up) from PX4.
        """
        if not raw_point_cloud or len(raw_point_cloud) < 3:
            return

        pts = np.array(raw_point_cloud, dtype=np.float32).reshape(-1, 3)
        pts = self._filter_body(pts)

        obs_pts, terrain_pts = self._split_channels(pts)

        with self._lock:
            self.pose.yaw = yaw_rad
            self.pose.z   = z_ned

            # ICP odometry on obstacle channel
            if obs_pts is not None and len(obs_pts) >= 10:
                delta_x, delta_y, icp_score = self._icp_odometry(obs_pts)
                self.pose.x += delta_x
                self.pose.y += delta_y
                self.confidence = icp_score
            else:
                self.confidence = max(0.0, self.confidence - 0.01)

            # Update occupancy grid
            self._update_grid(obs_pts)

            # Terrain height estimate
            if terrain_pts is not None and len(terrain_pts) > 0:
                self._terrain_z = float(np.percentile(terrain_pts[:, 2], 10))

            # Obstacle distance
            if obs_pts is not None and len(obs_pts) > 0:
                dists = np.linalg.norm(obs_pts, axis=1)
                self._min_obs_dist = float(np.min(dists))
            else:
                self._min_obs_dist = LIDAR_MAX_RANGE

            # Store prev scan for next ICP
            self._prev_obs_pts = obs_pts

            # Loop closure check
            self._maybe_loop_closure()

    # ── PRIVATE: channel splitting ────────────────────────────────────────────

    def _filter_body(self, pts: np.ndarray) -> np.ndarray:
        """Remove drone body returns (points too close)."""
        dist = np.linalg.norm(pts[:, :2], axis=1)
        return pts[dist > OBS_BODY_FILTER]

    def _split_channels(self, pts: np.ndarray):
        """
        VLP-16 encodes channel by vertical angle of incidence.
        We approximate by Z coordinate relative to drone:
        - Points with z > -0.2m (horizontal and up) → obstacle channel
        - Points with z < -0.2m (pointing down) → terrain channel
        """
        if len(pts) == 0:
            return None, None

        obs_mask     = pts[:, 2] >= -0.2
        terrain_mask = pts[:, 2] < -0.2

        obs_pts     = pts[obs_mask][:, :2] if np.any(obs_mask) else None
        terrain_pts = pts[terrain_mask]    if np.any(terrain_mask) else None

        # Additional Z filter for obstacle channel (ignore ceiling returns)
        if obs_pts is not None:
            full_obs = pts[obs_mask]
            z_ok = np.abs(full_obs[:, 2]) < OBS_Z_FILTER
            obs_pts = full_obs[z_ok][:, :2]
            if len(obs_pts) == 0:
                obs_pts = None

        return obs_pts, terrain_pts

    # ── PRIVATE: ICP scan matching ────────────────────────────────────────────

    def _icp_odometry(self, curr_pts: np.ndarray) -> Tuple[float, float, float]:
        """
        Simplified 2D ICP between previous scan and current scan.
        Returns (delta_x, delta_y, fitness_score).
        fitness_score is 0-1, higher = better match.
        """
        if self._prev_obs_pts is None or len(self._prev_obs_pts) < 10:
            return 0.0, 0.0, 0.5

        src = curr_pts.copy()
        dst = self._prev_obs_pts.copy()

        # Subsample for speed (max 200 points each)
        if len(src) > 200:
            idx = np.random.choice(len(src), 200, replace=False)
            src = src[idx]
        if len(dst) > 200:
            idx = np.random.choice(len(dst), 200, replace=False)
            dst = dst[idx]

        tx, ty = 0.0, 0.0
        prev_err = float('inf')

        for iteration in range(ICP_MAX_ITER):
            # Find nearest neighbours (brute force, fine for 200 pts)
            diffs     = src[:, np.newaxis, :] - dst[np.newaxis, :, :]  # NxMx2
            distances = np.linalg.norm(diffs, axis=2)                   # NxM
            nn_idx    = np.argmin(distances, axis=1)
            nn_dists  = distances[np.arange(len(src)), nn_idx]

            # Filter by max correspondence distance
            valid = nn_dists < ICP_MAX_CORR_DIST
            if np.sum(valid) < 5:
                break

            src_v = src[valid]
            dst_v = dst[nn_idx[valid]]

            # Compute translation (rotation handled by yaw from EKF)
            mean_src = src_v.mean(axis=0)
            mean_dst = dst_v.mean(axis=0)
            delta     = mean_dst - mean_src
            src       = src + delta
            tx       += delta[0]
            ty       += delta[1]

            # Check convergence
            err = nn_dists[valid].mean()
            if abs(prev_err - err) < ICP_TOLERANCE:
                break
            prev_err = err

        # Fitness: fraction of points with good correspondence
        if self._prev_obs_pts is not None and len(self._prev_obs_pts) > 0:
            diffs     = src[:, np.newaxis, :] - dst[np.newaxis, :, :]
            distances = np.linalg.norm(diffs, axis=2)
            nn_dists  = distances.min(axis=1)
            fitness   = float(np.mean(nn_dists < 1.0))
        else:
            fitness = 0.5

        # Clamp large jumps (likely bad match) - max 0.5m per tick
        tx = np.clip(tx, -0.5, 0.5)
        ty = np.clip(ty, -0.5, 0.5)

        return float(tx), float(ty), fitness

    # ── PRIVATE: occupancy grid update ───────────────────────────────────────

    def _update_grid(self, obs_pts: Optional[np.ndarray]):
        """Raycast from drone position to each obstacle point, marking free/occupied."""
        drone_gx = int(self.pose.x / MAP_RES) + CENTER_OFFSET
        drone_gy = int(self.pose.y / MAP_RES) + CENTER_OFFSET

        if obs_pts is None:
            # No obstacles: cast a ray forward to clear some space
            fwd_x = self.pose.x + 5.0 * math.cos(self.pose.yaw)
            fwd_y = self.pose.y + 5.0 * math.sin(self.pose.yaw)
            fwd_gx = int(fwd_x / MAP_RES) + CENTER_OFFSET
            fwd_gy = int(fwd_y / MAP_RES) + CENTER_OFFSET
            cv2.line(self.grid, (drone_gx, drone_gy), (fwd_gx, fwd_gy), 255, 1)
            return

        # Rotate obstacle points to world frame
        c = math.cos(self.pose.yaw)
        s = math.sin(self.pose.yaw)
        rot = np.array([[c, -s], [s, c]])
        world_pts = obs_pts @ rot.T
        world_pts[:, 0] += self.pose.x
        world_pts[:, 1] += self.pose.y

        grid_pts = ((world_pts / MAP_RES) + CENTER_OFFSET).astype(int)

        for gp in grid_pts:
            if 0 <= gp[0] < GRID_SIZE and 0 <= gp[1] < GRID_SIZE:
                # Draw free-space ray
                cv2.line(self.grid, (drone_gx, drone_gy), (gp[0], gp[1]), 255, 1)
                # Mark wall as occupied (note: grid is [row,col] = [y,x])
                gx_c = np.clip(gp[0], 0, GRID_SIZE - 1)
                gy_c = np.clip(gp[1], 0, GRID_SIZE - 1)
                self.grid[gy_c, gx_c] = 0

    # ── PRIVATE: loop closure ─────────────────────────────────────────────────

    def _maybe_loop_closure(self):
        """
        If drone is within LOOP_CLOSURE_DIST of a past keyframe,
        run ICP against that keyframe's scan and apply correction.
        """
        # Store keyframe every 5m of travel
        if self.pose.distance_to(self._last_kf_pose) > 5.0 and self._prev_obs_pts is not None:
            self._keyframes.append(KeyFrame(
                pose=Pose(self.pose.x, self.pose.y, self.pose.z, self.pose.yaw),
                points=self._prev_obs_pts.copy()
            ))
            self._last_kf_pose = Pose(self.pose.x, self.pose.y, self.pose.z, self.pose.yaw)

        if len(self._keyframes) < 3 or self._prev_obs_pts is None:
            return

        # Check all keyframes except the last 3 (those are current neighbourhood)
        for kf in self._keyframes[:-3]:
            dist = self.pose.distance_to(kf.pose)
            if dist < LOOP_CLOSURE_DIST:
                dx, dy, score = self._icp_against(self._prev_obs_pts, kf.points, kf.pose)
                if score > LOOP_CLOSURE_SCORE:
                    # Apply correction: move pose toward keyframe
                    correction_weight = 0.3
                    self.pose.x += dx * correction_weight
                    self.pose.y += dy * correction_weight
                    log.info(f"Loop closure applied: Δ({dx:.2f}, {dy:.2f}) score={score:.2f}")
                break

    def _icp_against(self, curr_pts: np.ndarray, ref_pts: np.ndarray, ref_pose: "Pose") -> Tuple[float, float, float]:
        """
        Estimate correction by comparing scan centroids.
        Returns (dx, dy, score) in local frame.
        Score 0-1: higher = more confident correction.
        """
        if len(curr_pts) == 0 or len(ref_pts) == 0:
            return 0.0, 0.0, 0.0

        c_curr = curr_pts.mean(axis=0)
        c_ref  = ref_pts.mean(axis=0)
        dx = float(c_ref[0] - c_curr[0])
        dy = float(c_ref[1] - c_curr[1])
        shift = math.sqrt(dx**2 + dy**2)

        # Score: small shift means scans agree well → high confidence
        score = 0.9 if shift < 1.0 else (0.6 if shift < 2.0 else 0.2)
        return dx, dy, score

    # ── PUBLIC: getters ───────────────────────────────────────────────────────

    def get_pose(self) -> Pose:
        with self._lock:
            return Pose(self.pose.x, self.pose.y, self.pose.z, self.pose.yaw)

    def get_obstacle_dist(self) -> float:
        with self._lock:
            return self._min_obs_dist

    def get_terrain_z(self) -> float:
        with self._lock:
            return self._terrain_z

    def get_confidence(self) -> float:
        with self._lock:
            return self.confidence

    def set_home(self, x: float, y: float, z: float):
        with self._lock:
            self.home = Pose(x, y, z, 0.0)
            log.info(f"Home set to ({x:.2f}, {y:.2f}, {z:.2f})")

    def get_map_img(self, size: int = 600) -> np.ndarray:
        """Returns a resized coloured occupancy grid for display."""
        with self._lock:
            img = cv2.cvtColor(self.grid, cv2.COLOR_GRAY2BGR)

            # Draw home (green cross)
            hx = int(self.home.x / MAP_RES) + CENTER_OFFSET
            hy = int(self.home.y / MAP_RES) + CENTER_OFFSET
            cv2.drawMarker(img, (hx, hy), (0, 200, 0), cv2.MARKER_CROSS, 12, 2)

            # Draw drone (red dot)
            dx = int(self.pose.x / MAP_RES) + CENTER_OFFSET
            dy = int(self.pose.y / MAP_RES) + CENTER_OFFSET
            cv2.circle(img, (dx, dy), 4, (0, 0, 255), -1)

            # Draw heading arrow
            hx2 = dx + int(8 * math.cos(self.pose.yaw))
            hy2 = dy + int(8 * math.sin(self.pose.yaw))
            cv2.arrowedLine(img, (dx, dy), (hx2, hy2), (0, 0, 255), 1, tipLength=0.4)

            # Keyframe dots (blue)
            for kf in self._keyframes:
                kx = int(kf.pose.x / MAP_RES) + CENTER_OFFSET
                ky = int(kf.pose.y / MAP_RES) + CENTER_OFFSET
                cv2.circle(img, (kx, ky), 2, (180, 100, 0), -1)

            # Crop to relevant area and resize
            cx, cy = CENTER_OFFSET, CENTER_OFFSET
            half   = min(150, size // 2)
            x0, y0 = max(0, cy - half), max(0, cx - half)
            x1, y1 = min(GRID_SIZE, cy + half), min(GRID_SIZE, cx + half)
            crop   = img[x0:x1, y0:y1]

            return cv2.resize(crop, (size, size), interpolation=cv2.INTER_NEAREST)