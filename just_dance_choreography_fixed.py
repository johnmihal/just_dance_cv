import json
import cv2
import mediapipe as mp
import numpy as np
from pathlib import Path
from collections import deque
import time

mp_pose = mp.solutions.pose
mp_connections = mp_pose.POSE_CONNECTIONS

POSE_DIR = Path("./collected_poses")  # folder with saved poses
POSE_DURATION = 5.0  # seconds per pose

# ----------------------
# Helper functions
# ----------------------

def load_poses(folder):
    """Load all JSON poses in folder, sorted by name"""
    poses = []
    for path in sorted(folder.glob("*.json")):
        data = json.load(open(path))
        poses.append(np.array(data['landmarks']))
    return poses

def normalize_pose(arr):
    """Center at hips and scale by shoulder distance"""
    L_SHOULDER, R_SHOULDER = 11, 12
    L_HIP, R_HIP = 23, 24
    mid_hip = (arr[L_HIP] + arr[R_HIP]) / 2.0
    arr_c = arr - mid_hip
    shoulder_dist = np.linalg.norm(arr[L_SHOULDER] - arr[R_SHOULDER])
    # fixed scale; assume dancer stays roughly same distance
    scale = shoulder_dist if shoulder_dist > 1e-6 else 1.0
    return arr_c / scale

def landmarks_to_array(landmarks):
    return np.array([[lm.x, lm.y] for lm in landmarks])

def pose_distance(a, b):
    return float(np.mean(np.linalg.norm(a - b, axis=1)))

def distance_to_score(dist, max_good=0.12, max_bad=0.5):
    if dist <= max_good:
        return 100
    if dist >= max_bad:
        return 0
    return int(100 * (1 - (dist - max_good) / (max_bad - max_good)))

def draw_skeleton_fixed_scale(img, pose_arr, color=(255,0,0), thickness=8, joint_radius=12, alpha=1.0):
    """Draw skeleton with fixed scale, ignoring rotation distortions"""
    h, w = img.shape[:2]
    scale = 0.1 * h  # fixed scale regardless of shoulder distance

    px = (pose_arr[:,0] * scale) + w // 2
    py = (pose_arr[:,1] * scale) + h // 2
    points = list(zip(px.astype(int), py.astype(int)))

    overlay = img.copy()
    for start, end in mp_pose.POSE_CONNECTIONS:
        cv2.line(overlay, points[start], points[end], color, thickness)
    for x, y in points:
        cv2.circle(overlay, (x, y), joint_radius, color, -1)

    cv2.addWeighted(overlay, alpha, img, 1-alpha, 0, img)
    return img


# ----------------------
# Main
# ----------------------

def main():
    poses = load_poses(POSE_DIR)
    if not poses:
        print("No poses found in ./collected_poses")
        return
    poses_norm = [normalize_pose(p) for p in poses]

    cap = cv2.VideoCapture(0)
    pose_index = 0
    last_switch = time.time()
    smooth_buffer = deque(maxlen=4)

    with mp_pose.Pose(min_detection_confidence=0.5, min_tracking_confidence=0.5) as pose:
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break
            frame = cv2.flip(frame, 1)
            img_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = pose.process(img_rgb)

            # Switch pose every POSE_DURATION seconds
            if time.time() - last_switch > POSE_DURATION:
                pose_index = (pose_index + 1) % len(poses_norm)
                last_switch = time.time()

            target_pose = poses_norm[pose_index]

            score = None
            if results.pose_landmarks:
                arr = landmarks_to_array(results.pose_landmarks.landmark)
                arr_norm = normalize_pose(arr)
                smooth_buffer.append(arr_norm)
                avg_norm = np.mean(np.stack(smooth_buffer), axis=0)

                # Draw target ghost (blue, semi-transparent)
                draw_skeleton_fixed_scale(frame, target_pose, color=(255, 0, 0), thickness=8, alpha=0.5, joint_radius=12)
                # Draw live pose (green)
                draw_skeleton_fixed_scale(frame, avg_norm, color=(0, 255, 0), thickness=8, alpha=1.0, joint_radius=12)

                # Compute score
                dist = pose_distance(avg_norm, target_pose)
                score = distance_to_score(dist)
                cv2.putText(frame, f"Score: {score}", (30, 50),
                            cv2.FONT_HERSHEY_SIMPLEX, 1.4, (0, 255, 0), 3)
            else:
                cv2.putText(frame, "No person detected", (30, 50),
                            cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 255), 2)

            # Pose number and timer
            cv2.putText(frame, f"Pose {pose_index + 1}/{len(poses_norm)}", (30, 100),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.2, (255, 255, 255), 2)
            cv2.putText(frame, f"Time: {int(POSE_DURATION - (time.time() - last_switch))}", (30, 140),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.2, (255, 255, 255), 2)

            cv2.imshow("JustDance Choreography - Fixed", frame)

            if cv2.waitKey(1) & 0xFF == 27:
                break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
