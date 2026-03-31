## 1. Allow Arming without GPS (Essential)
# param set COM_ARM_WO_GPS 1

# # 2. Disable RC Loss Failsafe (Since you use Python API, not a real Remote)
# param set NAV_RCL_ACT 0

# # 3. Disable Data Link Loss Failsafe (Prevents auto-landing if API lags)
# param set NAV_DLL_ACT 0

# # 4. Decrease required GPS count to 0 (Just to be safe)
# param set EKF2_GPS_CHECK 0


# # 1. Require GPS to Arm (Safety default)
# param set COM_ARM_WO_GPS 0

# # 2. Set RC Loss to "Return to Launch" (Safety default)
# param set NAV_RCL_ACT 2

# # 3. Reset Data Link Failsafe (Optional, usually 0 is fine in Sim)
# param set NAV_DLL_ACT 0

# # 4. Reset GPS Checks
# param set EKF2_GPS_CHECK 256

import airsim
import cv2
import numpy as np
import os
import pandas as pd
import time
import threading
import math
import msvcrt 

# --- CONFIGURATION ---
# Use Absolute Paths to guarantee saving works
BASE_DIR = os.path.abspath("px4_mission_data")
IMG_FOLDER = os.path.join(BASE_DIR, "images")
MAP_FOLDER = os.path.join(BASE_DIR, "maps")
CSV_PATH = os.path.join(BASE_DIR, "telemetry.csv")

# Map Settings
MAP_SIZE_METERS = 80       # Large 80x80m area
MAP_RES = 0.1              # 10cm resolution
GRID_SIZE = int(MAP_SIZE_METERS / MAP_RES)
CENTER_OFFSET = GRID_SIZE // 2

# Flight Settings
MIN_DIST = 2.0             # Obstacle Stop Distance
CRUISE_SPEED = 1.0         # Normal Speed
RETURN_SPEED = 1.5         # Return Speed
SAFE_Z_FILTER = 0.8        # +/- 0.8m Vertical Slice (Ignores floor, catches walls)
LIDAR_MAX_RANGE = 20.0     # Max reliable range (used for clearing empty space)

# Ensure folders exist
os.makedirs(IMG_FOLDER, exist_ok=True)
os.makedirs(MAP_FOLDER, exist_ok=True)
print(f"Saving data to: {BASE_DIR}")

class DroneSlam:
    def __init__(self):
        self.lock = threading.Lock()
        self.running = True
        self.est_x = 0.0
        self.est_y = 0.0
        self.est_yaw = 0.0
        self.home_x = 0.0
        self.home_y = 0.0
        
        # 127 = Gray (Unknown), 255 = White (Free), 0 = Black (Occupied)
        self.occupancy_grid = np.full((GRID_SIZE, GRID_SIZE), 127, dtype=np.uint8)

    def set_home(self, x, y):
        self.home_x = x
        self.home_y = y

    def update_slam(self, lidar_data, vx, vy, yaw, dt):
        with self.lock:
            # 1. Update Position (Dead Reckoning)
            c, s = math.cos(self.est_yaw), math.sin(self.est_yaw)
            self.est_x += (vx * c - vy * s) * dt
            self.est_y += (vx * s + vy * c) * dt
            self.est_yaw = yaw 

            # 2. Get Grid Coordinates of Drone
            drone_gx = int(self.est_x / MAP_RES) + CENTER_OFFSET
            drone_gy = int(self.est_y / MAP_RES) + CENTER_OFFSET

            # 3. Process Lidar
            if lidar_data is None: return
            points = np.array(lidar_data.point_cloud, dtype=np.float32).reshape((-1, 3))
            
            # --- CRITICAL FILTERING ---
            # Remove drone body (X < 0.5)
            # Remove floor/ceiling (abs(Z) > SAFE_Z_FILTER)
            valid_mask = (points[:, 0] > 0.5) & (np.abs(points[:, 2]) < SAFE_Z_FILTER)
            valid_points = points[valid_mask]

            # 4. DRAWING THE MAP (Raycasting Logic)
            # Create a rotation matrix for the points
            rot_matrix = np.array([
                [math.cos(self.est_yaw), -math.sin(self.est_yaw)],
                [math.sin(self.est_yaw),  math.cos(self.est_yaw)]
            ])

            if len(valid_points) > 0:
                # Rotate points to World Frame
                global_xy = np.dot(valid_points[:, :2], rot_matrix.T)
                global_xy[:, 0] += self.est_x
                global_xy[:, 1] += self.est_y

                # Convert to Grid Indices
                grid_pts = ((global_xy / MAP_RES) + CENTER_OFFSET).astype(int)

                # Draw "Free Space" Rays (From Drone -> Obstacle)
                # We draw White Lines (255) to clear the fog
                for pt in grid_pts:
                    # Check bounds
                    if 0 <= pt[0] < GRID_SIZE and 0 <= pt[1] < GRID_SIZE:
                        cv2.line(self.occupancy_grid, (drone_gx, drone_gy), (pt[0], pt[1]), 255, 1)
                        # Mark the Wall itself as Black (0)
                        self.occupancy_grid[pt[1], pt[0]] = 0
            else:
                # If no obstacles, clear space in front of us (Simulate Infinite Range)
                # Cast a ray 5 meters ahead just to clear the map
                fake_x = self.est_x + 5.0 * math.cos(self.est_yaw)
                fake_y = self.est_y + 5.0 * math.sin(self.est_yaw)
                fake_gx = int(fake_x / MAP_RES) + CENTER_OFFSET
                fake_gy = int(fake_y / MAP_RES) + CENTER_OFFSET
                cv2.line(self.occupancy_grid, (drone_gx, drone_gy), (fake_gx, fake_gy), 255, 1)

    def get_map_img(self):
        with self.lock:
            img = cv2.cvtColor(self.occupancy_grid, cv2.COLOR_GRAY2BGR)
            
            # Draw Drone (Red Dot)
            dx = int(self.est_x / MAP_RES) + CENTER_OFFSET
            dy = int(self.est_y / MAP_RES) + CENTER_OFFSET
            cv2.circle(img, (dx, dy), 3, (0, 0, 255), -1) 
            
            # Draw Home (Green X)
            hx = int(self.home_x / MAP_RES) + CENTER_OFFSET
            hy = int(self.home_y / MAP_RES) + CENTER_OFFSET
            cv2.drawMarker(img, (hx, hy), (0, 255, 0), cv2.MARKER_CROSS, 10, 2)
            
            return img

def slam_thread_loop(slam_obj):
    while slam_obj.running:
        time.sleep(0.05)

# --- MAIN ---
client = airsim.MultirotorClient()
client.confirmConnection()
client.enableApiControl(True)
client.armDisarm(True)

print("Taking off...")
client.takeoffAsync().join()

# Initialize SLAM
slam = DroneSlam()
# Set Home to current estimated position (usually 0,0,0 at start)
state_start = client.getMultirotorState()
slam.set_home(state_start.kinematics_estimated.position.x_val, 
              state_start.kinematics_estimated.position.y_val)

mapper_thread = threading.Thread(target=slam_thread_loop, args=(slam,))
mapper_thread.start()

mission_log = []
last_time = time.time()
mode = "EXPLORE" # Modes: EXPLORE, RETURN, LAND

try:
    print(f"Mission Started. Home Set at ({slam.home_x:.1f}, {slam.home_y:.1f})")
    print("Press 'q' to Return Home & Land.")
    
    while True:
        loop_start = time.time()
        dt = loop_start - last_time
        last_time = loop_start
        
        # 1. SENSORS
        lidar_data = client.getLidarData("Lidar1")
        responses = client.simGetImages([airsim.ImageRequest("front_center", airsim.ImageType.Scene, False, False)])
        state = client.getMultirotorState()
        kinematics = state.kinematics_estimated
        
        # 2. IMAGE
        if len(responses) > 0:
            rgb_raw = responses[0]
            img1d = np.frombuffer(rgb_raw.image_data_uint8, dtype=np.uint8)
            rgb_img = img1d.reshape(rgb_raw.height, rgb_raw.width, 3)
        else:
            rgb_img = np.zeros((480, 640, 3), dtype=np.uint8)

        # 3. OBSTACLE DISTANCE (Using 99 logic corrected)
        points = np.array(lidar_data.point_cloud, dtype=np.float32).reshape((-1, 3))
        min_obs_dist = LIDAR_MAX_RANGE # Default to Max Range (Clear)
        
        if len(points) > 0:
            mask = (points[:, 0] > 0.5) & (np.abs(points[:, 2]) < SAFE_Z_FILTER)
            front_points = points[mask]
            if len(front_points) > 0:
                min_obs_dist = np.min(np.linalg.norm(front_points, axis=1))

        # 4. FLIGHT STATE MACHINE
        vx, vy, vz = 0, 0, 0
        yaw_rate = 0
        
        # Height Control (Always Active)
        vz = (-2.0 - kinematics.position.z_val) * 1.0 # Target -2m
        
        if mode == "EXPLORE":
            if min_obs_dist < MIN_DIST:
                print(f"OBSTACLE ({min_obs_dist:.1f}m)! AVOIDING...", end='\r')
                vx = 0.0
                yaw_rate = 30 # Spin
            else:
                print(f"EXPLORING. Dist: {min_obs_dist:.1f}m      ", end='\r')
                vx = CRUISE_SPEED
                yaw_rate = 0

        elif mode == "RETURN":
            # Calculate vector to home
            dx = slam.home_x - slam.est_x
            dy = slam.home_y - slam.est_y
            dist_to_home = math.sqrt(dx*dx + dy*dy)
            
            print(f"RETURNING HOME. Dist: {dist_to_home:.1f}m", end='\r')
            
            if dist_to_home < 1.0:
                print("\nHome Reached. Landing...")
                mode = "LAND"
            else:
                # Rotate Velocity vector to Body Frame
                # We need to fly towards (dx, dy) in World Frame
                # Drone Yaw is slam.est_yaw
                c = math.cos(-slam.est_yaw)
                s = math.sin(-slam.est_yaw)
                
                body_vx = dx * c - dy * s
                body_vy = dx * s + dy * c
                
                # Normalize and scale
                mag = math.sqrt(body_vx**2 + body_vy**2)
                if mag > 0:
                    vx = (body_vx / mag) * RETURN_SPEED
                    vy = (body_vy / mag) * RETURN_SPEED

        elif mode == "LAND":
            client.landAsync().join()
            break # Exit Loop

        # Execute Move
        client.moveByVelocityBodyFrameAsync(vx, vy, vz, 0.1, 
            yaw_mode=airsim.YawMode(True, yaw_rate)).join()

        # 5. SLAM UPDATE
        slam.update_slam(lidar_data, kinematics.linear_velocity.x_val, kinematics.linear_velocity.y_val, 
                         airsim.to_eularian_angles(kinematics.orientation)[2], dt)

        # 6. VISUALS & SAVE
        map_img = slam.get_map_img()
        cv2.imshow("Pilot View", rgb_img)
        cv2.imshow("Occupancy Grid", map_img)
        
        # Save every 50th frame (~2 secs) to save space
        if int(time.time() * 10) % 20 == 0:
            ts = int(time.time() * 1000)
            cv2.imwrite(os.path.join(IMG_FOLDER, f"img_{ts}.png"), rgb_img)
            cv2.imwrite(os.path.join(MAP_FOLDER, f"map_{ts}.png"), map_img)

        mission_log.append({
            "timestamp": int(time.time()*1000), 
            "x": slam.est_x, "y": slam.est_y, 
            "obs_dist": min_obs_dist,
            "mode": mode
        })

        # Input Handling
        if msvcrt.kbhit() and msvcrt.getch() == b'q':
            if mode == "EXPLORE":
                print("\nReturn to Home Triggered!")
                mode = "RETURN"

        if cv2.waitKey(1) & 0xFF == ord('q'):
             if mode == "EXPLORE":
                print("\nReturn to Home Triggered!")
                mode = "RETURN"

except KeyboardInterrupt:
    print("\nEmergency Stop.")

finally:
    slam.running = False
    mapper_thread.join()
    
    # Save Final Data
    print(f"Saving Mission CSV to {CSV_PATH}...")
    pd.DataFrame(mission_log).to_csv(CSV_PATH, index=False)
    
    cv2.imwrite(os.path.join(MAP_FOLDER, "FINAL_MAP.png"), slam.occupancy_grid)
    
    client.armDisarm(False)
    client.enableApiControl(False)
    cv2.destroyAllWindows()