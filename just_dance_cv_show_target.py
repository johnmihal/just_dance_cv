import json
import cv2
import mediapipe as mp
import numpy as np
from collections import deque

mp_pose = mp.solutions.pose
mp_drawing = mp.solutions.drawing_utils
mp_styles = mp.solutions.drawing_styles


def landmarks_to_array(landmarks):
    return np.array([[lm.x, lm.y] for lm in landmarks])


def normalize_pose(arr):
    L_SHOULDER, R_SHOULDER = 11, 12
    L_HIP, R_HIP = 23, 24
    mid_hip = (arr[L_HIP] + arr[R_HIP]) / 2.0
    arr_c = arr - mid_hip
    shoulder_dist = np.linalg.norm(arr[L_SHOULDER] - arr[R_SHOULDER])
    scale = shoulder_dist if shoulder_dist > 1e-6 else 1.0
    return arr_c / scale


def pose_distance(a, b):
    diffs = a - b
    dists = np.linalg.norm(diffs, axis=1)
    return float(np.mean(dists))


def distance_to_score(dist, max_good=0.12, max_bad=0.5):
    if dist <= max_good:
        return 100
    if dist >= max_bad:
        return 0
    return int(100 * (1 - (dist - max_good) / (max_bad - max_good)))


def load_target_pose(path):
    j = json.load(open(path, 'r'))
    return np.array(j['landmarks'])


def draw_pose(img, pose_arr, color=(255, 0, 0)):
    """
    Draw a pose skeleton scaled to the image size.
    pose_arr: normalized pose (-0.5..0.5 or 0..1)
    """
    h, w = img.shape[:2]

    # Convert normalized landmarks to pixel coordinates
    # We'll assume pose_arr is in approx [-0.5..0.5] for x,y after normalization
    # Scale to half image height (so person fits) and center horizontally & vertically
    px = (pose_arr[:, 0] + 0.5) * w   # shift -0.5..0.5 -> 0..1 -> pixels
    py = (pose_arr[:, 1] + 0.5) * h

    for x, y in zip(px, py):
        cv2.circle(img, (int(x), int(y)), 5, color, -1)



def main(target_pose_json='pose_tpose.json'):
    target = load_target_pose(target_pose_json)
    target_norm = normalize_pose(target)

    cap = cv2.VideoCapture(0)
    with mp_pose.Pose(min_detection_confidence=0.5, min_tracking_confidence=0.5) as pose:
        smooth_buffer = deque(maxlen=4)

        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break

            # Mirror for intuitive movement
            frame = cv2.flip(frame, 1)
            img_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = pose.process(img_rgb)
            score = None

            if results.pose_landmarks:
                arr = landmarks_to_array(results.pose_landmarks.landmark)
                arr_norm = normalize_pose(arr)
                smooth_buffer.append(arr_norm)
                avg_norm = np.mean(np.stack(smooth_buffer), axis=0)
                dist = pose_distance(avg_norm, target_norm)
                score = distance_to_score(dist)

                mp_drawing.draw_landmarks(
                    frame,
                    results.pose_landmarks,
                    mp_pose.POSE_CONNECTIONS,
                    landmark_drawing_spec=mp_styles.get_default_pose_landmarks_style()
                )

                cv2.putText(frame, f"Score: {score}", (30, 50),
                            cv2.FONT_HERSHEY_SIMPLEX, 1.4, (0, 255, 0), 3)
                cv2.putText(frame, f"Dist: {dist:.3f}", (30, 90),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
            else:
                cv2.putText(frame, "No person detected", (30, 50),
                            cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 255), 2)

            # Make a side window showing the target pose
            # h, w = frame.shape[:2]
            # target_img = np.ones((h, w, 3), dtype=np.uint8) * 30
            # draw_pose(target_img, target_norm, color=(255, 0, 0),
            #           offset=(w // 2, h // 2), scale=w // 4)
            # cv2.putText(target_img, "TARGET", (20, 40),
            #             cv2.FONT_HERSHEY_SIMPLEX, 1.2, (255, 255, 255), 2)

            # combined = np.hstack((frame, target_img))

            target_img = frame.copy()  # same size as webcam frame
            draw_pose(target_img, target_norm, color=(255,0,255))  # pink or blue dots
            cv2.putText(target_img, "TARGET", (20, 40),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.2, (255, 255, 255), 2)
            combined = np.hstack((frame, target_img))

            cv2.imshow('JustDanceCV: You (Left) vs Target (Right)', combined)

            if cv2.waitKey(1) & 0xFF == 27:
                break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == '__main__':
    main('target_pose.json')
