"""
MediaPipe Pose Landmarker — VS Code / local Python demo
=======================================================
Modes:
  python pose_landmark_detection.py              -> static image mode
  python pose_landmark_detection.py --webcam     -> live webcam stream mode
  python pose_landmark_detection.py --image path/to/your_image.jpg

Requirements:
  pip install mediapipe opencv-python numpy
"""

import argparse
import os
import sys
import time
import urllib.error
import urllib.request

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks import python
from mediapipe.tasks.python import vision


# Model from the MediaPipe Pose Landmarker model bundle.
MODEL_NAME = "pose_landmarker.task"
MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/pose_landmarker/"
    "pose_landmarker_full/float16/1/pose_landmarker_full.task"
)


def download_file(url, filename, label):
    if os.path.exists(filename):
        return

    print(f"Downloading {label}: {filename} ...")
    try:
        request = urllib.request.Request(
            url,
            headers={"User-Agent": "Mozilla/5.0"},
        )
        with urllib.request.urlopen(request) as response, open(filename, "wb") as file:
            file.write(response.read())
    except urllib.error.URLError as exc:
        print(f"Error: Could not download {label} from {url}")
        if label == "sample image":
            print("You can still run the demo with your own image:")
            print("  python pose_landmark_detection.py --image path/to/your_photo.jpg")
            print("Or use your webcam:")
            print("  python pose_landmark_detection.py --webcam")
        raise SystemExit(1) from exc
    print(f"{label.capitalize()} downloaded.")


def download_model():
    download_file(MODEL_URL, MODEL_NAME, "model")


# Browser-friendly sample image from Wikimedia Commons.
POSE_IMAGE_URL = "https://commons.wikimedia.org/wiki/Special:FilePath/Yoga_Pose.jpg?width=960"
POSE_IMAGE_NAME = "pose_sample.jpg"


# MediaPipe Pose has 33 landmarks.
POSE_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 7),
    (0, 4), (4, 5), (5, 6), (6, 8),
    (9, 10),
    (11, 12), (11, 13), (13, 15), (15, 17), (15, 19), (15, 21), (17, 19),
    (12, 14), (14, 16), (16, 18), (16, 20), (16, 22), (18, 20),
    (11, 23), (12, 24), (23, 24),
    (23, 25), (25, 27), (27, 29), (27, 31), (29, 31),
    (24, 26), (26, 28), (28, 30), (28, 32), (30, 32),
]


def draw_landmarks_on_image(rgb_image, detection_result):
    annotated = np.copy(rgb_image)
    h, w = annotated.shape[:2]

    for pose_landmarks in detection_result.pose_landmarks:
        points = []
        for lm in pose_landmarks:
            x = int(lm.x * w)
            y = int(lm.y * h)
            visibility = getattr(lm, "visibility", 1.0)
            points.append((x, y, visibility))

        for start, end in POSE_CONNECTIONS:
            if start >= len(points) or end >= len(points):
                continue
            x1, y1, v1 = points[start]
            x2, y2, v2 = points[end]
            if v1 > 0.35 and v2 > 0.35:
                cv2.line(annotated, (x1, y1), (x2, y2), (0, 255, 0), 2, cv2.LINE_AA)

        for x, y, visibility in points:
            if visibility > 0.35:
                cv2.circle(annotated, (x, y), 4, (255, 80, 0), -1, cv2.LINE_AA)
                cv2.circle(annotated, (x, y), 5, (255, 255, 255), 1, cv2.LINE_AA)

    return annotated


def save_segmentation_mask(detection_result, out_path="pose_segmentation_mask.jpg"):
    if not detection_result.segmentation_masks:
        return None

    mask = detection_result.segmentation_masks[0].numpy_view()
    mask = np.squeeze(mask)
    visualized_mask = (mask * 255).astype(np.uint8)
    cv2.imwrite(out_path, visualized_mask)
    return out_path


def print_pose_summary(detection_result):
    poses = detection_result.pose_landmarks
    if not poses:
        print("No poses detected.")
        return

    print(f"Detected {len(poses)} pose(s).")
    for pose_index, landmarks in enumerate(poses, start=1):
        print(f"  Pose {pose_index}: {len(landmarks)} landmarks")
        nose = landmarks[0]
        left_shoulder = landmarks[11]
        right_shoulder = landmarks[12]
        print(f"    Nose: x={nose.x:.3f}, y={nose.y:.3f}, visibility={nose.visibility:.3f}")
        print(f"    Left shoulder: x={left_shoulder.x:.3f}, y={left_shoulder.y:.3f}")
        print(f"    Right shoulder: x={right_shoulder.x:.3f}, y={right_shoulder.y:.3f}")

    if detection_result.pose_world_landmarks:
        print("World landmarks are available in meters relative to the pose center.")


def create_image_landmarker():
    base_options = python.BaseOptions(model_asset_path=MODEL_NAME)
    options = vision.PoseLandmarkerOptions(
        base_options=base_options,
        running_mode=vision.RunningMode.IMAGE,
        num_poses=2,
        output_segmentation_masks=True,
    )
    return vision.PoseLandmarker.create_from_options(options)


def run_image_mode(image_path=None):
    download_model()

    if image_path is None:
        download_file(POSE_IMAGE_URL, POSE_IMAGE_NAME, "sample image")
        image_path = POSE_IMAGE_NAME

    print(f"Running pose landmark detection on: {image_path}")

    with create_image_landmarker() as landmarker:
        mp_image = mp.Image.create_from_file(image_path)
        result = landmarker.detect(mp_image)

    print_pose_summary(result)

    if not result.pose_landmarks:
        return

    annotated_rgb = draw_landmarks_on_image(mp_image.numpy_view(), result)
    annotated_bgr = cv2.cvtColor(annotated_rgb, cv2.COLOR_RGB2BGR)

    out_path = "pose_landmarks_output.jpg"
    cv2.imwrite(out_path, annotated_bgr)
    print(f"Annotated image saved to: {out_path}")

    mask_path = save_segmentation_mask(result)
    if mask_path:
        print(f"Segmentation mask saved to: {mask_path}")

    cv2.imshow("Pose Landmark Detection - press any key to close", annotated_bgr)
    cv2.waitKey(0)
    cv2.destroyAllWindows()


def run_webcam_mode():
    download_model()
    print("Starting webcam... Press 'q' to quit.")

    latest_result = {"value": None}

    def result_callback(result, output_image, timestamp_ms):
        latest_result["value"] = result

    base_options = python.BaseOptions(model_asset_path=MODEL_NAME)
    options = vision.PoseLandmarkerOptions(
        base_options=base_options,
        running_mode=vision.RunningMode.LIVE_STREAM,
        num_poses=2,
        result_callback=result_callback,
    )

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Error: Could not open webcam.")
        sys.exit(1)

    with vision.PoseLandmarker.create_from_options(options) as landmarker:
        while True:
            ret, frame = cap.read()
            if not ret:
                print("Failed to read frame from webcam.")
                break

            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
            timestamp_ms = int(time.time() * 1000)

            landmarker.detect_async(mp_image, timestamp_ms)

            result = latest_result["value"]
            if result is not None and result.pose_landmarks:
                annotated = draw_landmarks_on_image(rgb_frame, result)
                display = cv2.cvtColor(annotated, cv2.COLOR_RGB2BGR)
                cv2.putText(display, f"Poses: {len(result.pose_landmarks)}", (10, 30),
                            cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
            else:
                display = frame
                cv2.putText(display, "No pose detected", (10, 30),
                            cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)

            cv2.imshow("Pose Landmarker - press 'q' to quit", display)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

    cap.release()
    cv2.destroyAllWindows()
    print("Webcam closed.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="MediaPipe Pose Landmarker local VS Code demo")
    parser.add_argument("--webcam", action="store_true", help="Run in live webcam mode")
    parser.add_argument("--image", type=str, default=None, help="Path to an image file")
    args = parser.parse_args()

    if args.webcam:
        run_webcam_mode()
    else:
        run_image_mode(image_path=args.image)
