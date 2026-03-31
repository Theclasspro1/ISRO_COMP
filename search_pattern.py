"""
nav/search_pattern.py
Generates a boustrophedon (lawnmower) search pattern in the SLAM local frame.
All waypoints are (x, y) relative to home — no GPS involved.
"""

import math
import logging
import numpy as np
from typing import List, Tuple, Optional
from config import SEARCH_RADIUS, LANE_WIDTH

log = logging.getLogger("search")

Waypoint = Tuple[float, float]


def generate_lawnmower(
    radius: float = SEARCH_RADIUS,
    lane_width: float = LANE_WIDTH,
    home_x: float = 0.0,
    home_y: float = 0.0
) -> List[Waypoint]:
    """
    Generate a complete lawnmower pattern within a circular boundary.
    Returns list of (x, y) waypoints in SLAM local frame.

    Pattern: sweep left-to-right across Y, then step up in X, reverse direction.
    Circle boundary clips lanes so we don't fly outside the search area.

    Visual (top view, H=home at center):

        ←─────────────────────────────┐
        │                             │
        └─────────────────────────────→
        ←─────────────────────────────┐
                        H
        │                             │
        └─────────────────────────────→
    """
    waypoints: List[Waypoint] = []

    # Number of lanes spanning the full diameter
    n_lanes = int(math.ceil(2 * radius / lane_width))

    # Start at bottom of the circle
    x_start = home_x - radius
    direction = 1  # 1 = left to right, -1 = right to left

    for i in range(n_lanes + 1):
        x = x_start + i * lane_width

        # Half-chord at this x position (how far left/right we can go within circle)
        dx = x - home_x
        if abs(dx) > radius:
            continue  # outside circle, skip this lane
        half_chord = math.sqrt(max(0.0, radius**2 - dx**2))

        y_left  = home_y - half_chord
        y_right = home_y + half_chord

        if direction == 1:
            waypoints.append((x, y_left))
            waypoints.append((x, y_right))
        else:
            waypoints.append((x, y_right))
            waypoints.append((x, y_left))

        direction *= -1  # reverse for next lane

    log.info(
        f"Lawnmower generated: {len(waypoints)} waypoints, "
        f"radius={radius}m, lane_width={lane_width}m"
    )
    return waypoints


def next_waypoint_in_pattern(
    waypoints: List[Waypoint],
    current_idx: int,
    pos_x: float,
    pos_y: float,
    arrival_radius: float = 2.0
) -> Tuple[int, Waypoint]:
    """
    Given current position, return the next unvisited waypoint.
    Skips any waypoints already within arrival_radius (handles resumed missions).
    Returns (new_idx, waypoint).
    """
    idx = current_idx
    while idx < len(waypoints):
        wp = waypoints[idx]
        dist = math.sqrt((wp[0] - pos_x)**2 + (wp[1] - pos_y)**2)
        if dist > arrival_radius:
            return idx, wp
        idx += 1  # already there, advance

    return idx, None  # pattern complete


def estimate_battery_for_pattern(
    waypoints: List[Waypoint],
    speed: float,
    battery_pct_available: float,
    drain_rate_pct_per_s: float
) -> Tuple[int, float]:
    """
    Given battery available and drain rate, estimate how many waypoints
    can be reached before hitting the RTH trigger.
    Returns (max_waypoint_idx, estimated_remaining_pct_at_that_point).
    """
    remaining = battery_pct_available
    total_dist = 0.0

    for i in range(1, len(waypoints)):
        dx = waypoints[i][0] - waypoints[i-1][0]
        dy = waypoints[i][1] - waypoints[i-1][1]
        seg_dist = math.sqrt(dx**2 + dy**2)
        seg_time = seg_dist / max(speed, 0.1)
        seg_drain = seg_time * drain_rate_pct_per_s
        remaining -= seg_drain
        total_dist += seg_dist

        if remaining <= 0:
            return i, 0.0

    return len(waypoints) - 1, remaining


class SearchExecutor:
    """
    Stateful search executor. Holds the waypoint list and current progress.
    Call .tick() each loop iteration to get the current target and whether
    we should be in search mode or done.
    """

    def __init__(self, radius: float = SEARCH_RADIUS, lane_width: float = LANE_WIDTH,
                 home_x: float = 0.0, home_y: float = 0.0):
        self.waypoints   = generate_lawnmower(radius, lane_width, home_x, home_y)
        self.current_idx = 0
        self.complete    = False
        self._home_x     = home_x
        self._home_y     = home_y
        log.info(f"SearchExecutor ready: {len(self.waypoints)} waypoints")

    def tick(self, pos_x: float, pos_y: float, arrival_radius: float = 2.0
             ) -> Tuple[bool, Optional[Tuple[float, float]]]:
        """
        Returns (still_searching, current_target_waypoint).
        If still_searching is False, pattern is complete → FSM should RTH.
        """
        if self.complete:
            return False, None

        self.current_idx, wp = next_waypoint_in_pattern(
            self.waypoints, self.current_idx, pos_x, pos_y, arrival_radius
        )

        if wp is None:
            self.complete = True
            log.info("Search pattern complete")
            return False, None

        return True, wp

    def progress_pct(self) -> float:
        if not self.waypoints:
            return 100.0
        return 100.0 * self.current_idx / len(self.waypoints)

    def skip_to_nearest(self, pos_x: float, pos_y: float):
        """Resume from nearest waypoint (e.g. after RC override returns control)."""
        best_idx = self.current_idx
        best_dist = float('inf')
        for i in range(self.current_idx, len(self.waypoints)):
            wp = self.waypoints[i]
            d = math.sqrt((wp[0]-pos_x)**2 + (wp[1]-pos_y)**2)
            if d < best_dist:
                best_dist = d
                best_idx = i
        self.current_idx = best_idx
        log.info(f"Resumed search from waypoint {best_idx} ({best_dist:.1f}m away)")