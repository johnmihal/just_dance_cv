# just_dance_cv_mvp.py
import json
import time
import math
from collections import deque
import numpy as np
import cv2
import mediapipe as mp

mp_pose = mp.solutions.pose
mp_drawing = mp.solutions.drawing_utils

# --- Helpers: landmarks -> numpy array Nx2 where N = 33 (MediaPipe)
def landmarks_to_array(landmarks):
    arr = np.array([[lm.x, lm.y] for lm in landmarks])  # normalized coords (0..1)
    return arr  # shape (33,2)

# center on mid-hip and scale by shoulder width (or hip-to-shoulder)
def normalize_pose(arr):
    # indices from MediaPipe Pose
    L_SHOULDER, R_SHOULDER = 11, 12
    L_HIP, R_HIP = 23, 24

    # compute mid-hip as origin
    mid_hip = (arr[L_HIP] + arr[R_HIP]) / 2.0
    arr_c = arr - mid_hip

    # scale by shoulder distance (avoid zero)
    shoulder_dist = np.linalg.norm(arr[L_SHOULDER] - arr[R_SHOULDER])
    scale = shoulder_dist if shoulder_dist > 1e-6 else 1.0

    arr_norm = arr_c / scale
    return arr_norm

# compute a simple symmetric distance between two poses (mean L2 over visible joints)
def pose_distance(a, b, visible_mask=None):
    # a, b are (N,2)
    if visible_mask is None:
        visible_mask = np.ones(len(a), dtype=bool)
    diffs = a[visible_mask] - b[visible_mask]
    dists = np.linalg.norm(diffs, axis=1)
    return float(np.mean(dists))

# map distance to score 0..100 (tunable)
def distance_to_score(dist, max_good=0.12, max_bad=0.5):
    # <= max_good => 100, >= max_bad => 0, linear in between
    if dist <= max_good:
        return 100
    if dist >= max_bad:
        return 0
    return int(100 * (1 - (dist - max_good) / (max_bad - max_good)))

# load a single target pose JSON with list of [x,y] length 33
def load_target_pose(path):
    j = json.load(open(path, 'r'))
    arr = np.array(j['landmarks'])  # shape (33,2)
    return arr

# --- Main
def main(target_pose_json=None):
    target_norm = None
    if target_pose_json:
        target = load_target_pose(target_pose_json)
        target_norm = normalize_pose(target)

    cap = cv2.VideoCapture(0)
    with mp_pose.Pose(min_detection_confidence=0.5, min_tracking_confidence=0.5) as pose:
        # smoothing for last N normalized poses to reduce jitter
        smooth_buffer = deque(maxlen=4)
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break
            img = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            img.flags.writeable = False
            results = pose.process(img)
            img.flags.writeable = True
            img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)

            score = None
            if results.pose_landmarks:
                arr = landmarks_to_array(results.pose_landmarks.landmark)
                arr_norm = normalize_pose(arr)
                smooth_buffer.append(arr_norm)
                avg_norm = np.mean(np.stack(smooth_buffer), axis=0)

                # draw skeleton
                mp_drawing.draw_landmarks(img, results.pose_landmarks, mp_pose.POSE_CONNECTIONS)

                if target_norm is not None:
                    dist = pose_distance(avg_norm, target_norm)
                    score = distance_to_score(dist)
                    cv2.putText(img, f"Score: {score}", (30,50), cv2.FONT_HERSHEY_SIMPLEX, 1.4, (0,255,0), 3)
                    cv2.putText(img, f"Dist: {dist:.3f}", (30,90), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255,255,255), 2)
            else:
                cv2.putText(img, "No person detected", (30,50), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0,0,255), 2)

            cv2.imshow('JustDance-CV-MVP', img)
            if cv2.waitKey(1) & 0xFF == 27:
                break
    cap.release()
    cv2.destroyAllWindows()

if __name__ == '__main__':
    # Example usage: create a JSON file `target_pose.json` with:
    # {"landmarks": [[x0,y0], [x1,y1], ..., [x32,y32]] }
    # You can capture target poses by recording a teacher/dancer once and saving the landmark arrays.
    main(target_pose_json='target_pose.json')
