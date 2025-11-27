import json
import cv2
import mediapipe as mp
import numpy as np
from collections import deque

mp_pose = mp.solutions.pose
mp_drawing = mp.solutions.drawing_utils
mp_connections = mp_pose.POSE_CONNECTIONS

# ----------------------
# Helper functions
# ----------------------

def landmarks_to_array(landmarks):
    return np.array([[lm.x, lm.y] for lm in landmarks])


def normalize_pose(arr):
    # Center on hips, scale by shoulder distance
    L_SHOULDER, R_SHOULDER = 11, 12
    L_HIP, R_HIP = 23, 24
    mid_hip = (arr[L_HIP] + arr[R_HIP]) / 2.0
    arr_c = arr - mid_hip
    shoulder_dist = np.linalg.norm(arr[L_SHOULDER] - arr[R_SHOULDER])
    scale = shoulder_dist if shoulder_dist > 1e-6 else 1.0
    return arr_c / scale


def pose_distance(a, b):
    return float(np.mean(np.linalg.norm(a - b, axis=1)))


def distance_to_score(dist, max_good=0.12, max_bad=0.5):
    if dist <= max_good:
        return 100
    if dist >= max_bad:
        return 0
    return int(100 * (1 - (dist - max_good) / (max_bad - max_good)))


def load_target_pose(path):
    j = json.load(open(path, 'r'))
    return np.array(j['landmarks'])


def draw_skeleton(img, pose_arr, color=(255, 0, 0), thickness=2, alpha=1.0):
    """
    Draw pose skeleton on image, properly scaled and centered.
    """
    h, w = img.shape[:2]

    # Scale: make skeleton ~60% of image height
    scale = 0.1 * h  # adjust this for zoom in/out

    # Convert normalized coordinates (centered at 0) to pixels
    px = (pose_arr[:, 0] * scale) + w // 2
    py = (pose_arr[:, 1] * scale) + h // 2

    points = list(zip(px.astype(int), py.astype(int)))

    overlay = img.copy()

    # Draw connections
    for start, end in mp_connections:
        cv2.line(overlay, points[start], points[end], color, thickness)

    # Draw joints
    for x, y in points:
        cv2.circle(overlay, (x, y), 5, color, -1)

    # Blend for transparency
    cv2.addWeighted(overlay, alpha, img, 1 - alpha, 0, img)
    return img

# ----------------------
# Main
# ----------------------

def main(target_pose_json='pose_right_arm_up.json'):
    target = load_target_pose(target_pose_json)
    target_norm = normalize_pose(target)

    cap = cv2.VideoCapture(0)
    with mp_pose.Pose(min_detection_confidence=0.5, min_tracking_confidence=0.5) as pose:
        smooth_buffer = deque(maxlen=4)

        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break

            frame = cv2.flip(frame, 1)  # mirror
            img_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = pose.process(img_rgb)

            # Draw target pose (ghost dancer)
            ghost_img = frame.copy()
            draw_skeleton(ghost_img, target_norm, color=(255, 0, 0), thickness=3, alpha=0.5)
            cv2.putText(ghost_img, "TARGET", (20, 40),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.2, (255, 255, 255), 2)

            score = None
            if results.pose_landmarks:
                arr = landmarks_to_array(results.pose_landmarks.landmark)
                arr_norm = normalize_pose(arr)
                smooth_buffer.append(arr_norm)
                avg_norm = np.mean(np.stack(smooth_buffer), axis=0)

                # Draw user skeleton
                draw_skeleton(ghost_img, avg_norm, color=(0, 255, 0), thickness=2, alpha=1.0)

                # Compute score
                dist = pose_distance(avg_norm, target_norm)
                score = distance_to_score(dist)
                cv2.putText(ghost_img, f"Score: {score}", (30, 80),
                            cv2.FONT_HERSHEY_SIMPLEX, 1.4, (0, 255, 0), 3)
                cv2.putText(ghost_img, f"Dist: {dist:.3f}", (30, 120),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
            else:
                cv2.putText(ghost_img, "No person detected", (30, 80),
                            cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 255), 2)

            cv2.imshow('JustDanceCV - Ghost Dancer', ghost_img)

            if cv2.waitKey(1) & 0xFF == 27:
                break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == '__main__':
    main('collected_poses/pose_0.json')
