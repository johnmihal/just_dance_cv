import cv2
import json
import mediapipe as mp
import numpy as np
from pathlib import Path

mp_pose = mp.solutions.pose
mp_drawing = mp.solutions.drawing_utils
mp_connections = mp_pose.POSE_CONNECTIONS

SAVE_DIR = Path("./collected_poses")
SAVE_DIR.mkdir(exist_ok=True)

def landmarks_to_array(landmarks):
    return np.array([[lm.x, lm.y] for lm in landmarks])

def normalize_pose(arr):
    """Center at hips and scale by shoulder distance"""
    L_SHOULDER, R_SHOULDER = 11, 12
    L_HIP, R_HIP = 23, 24
    mid_hip = (arr[L_HIP] + arr[R_HIP]) / 2.0
    arr_c = arr - mid_hip
    shoulder_dist = np.linalg.norm(arr[L_SHOULDER] - arr[R_SHOULDER])
    scale = shoulder_dist if shoulder_dist > 1e-6 else 1.0
    return arr_c / scale

def draw_skeleton(img, pose_arr, color=(0, 255, 0), thickness=2):
    h, w = img.shape[:2]
    scale = 0.1 * h  # adjust so full body fits nicely
    px = (pose_arr[:, 0] * scale) + w // 2
    py = (pose_arr[:, 1] * scale) + h // 2
    points = list(zip(px.astype(int), py.astype(int)))

    overlay = img.copy()
    for start, end in mp_connections:
        cv2.line(overlay, points[start], points[end], color, thickness)
    for x, y in points:
        cv2.circle(overlay, (x, y), 5, color, -1)
    cv2.addWeighted(overlay, 1.0, img, 0.0, 0, img)
    return img

def main():
    cap = cv2.VideoCapture(0)
    pose_counter = 0

    with mp_pose.Pose(min_detection_confidence=0.5, min_tracking_confidence=0.5) as pose:
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break
            frame = cv2.flip(frame, 1)
            img_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = pose.process(img_rgb)

            if results.pose_landmarks:
                arr = landmarks_to_array(results.pose_landmarks.landmark)
                arr_norm = normalize_pose(arr)
                draw_skeleton(frame, arr_norm, color=(0, 255, 0), thickness=2)

            cv2.putText(frame, "Press SPACE to capture pose, ESC to exit",
                        (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255,255,255), 2)

            cv2.imshow("Collect Poses", frame)
            key = cv2.waitKey(1) & 0xFF
            if key == 27:  # ESC
                break
            elif key == 32:  # SPACE
                save_path = SAVE_DIR / f"pose_{pose_counter}.json"
                json_data = {"landmarks": arr_norm.tolist()}
                with open(save_path, "w") as f:
                    json.dump(json_data, f, indent=2)
                print(f"Saved pose {pose_counter} to {save_path}")
                pose_counter += 1

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
