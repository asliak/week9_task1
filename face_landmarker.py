"""
MediaPipe Face Landmarker — VS Code / local Python demo
=======================================================
Modes:
  python face_landmarker.py              → static image mode (downloads a sample)
  python face_landmarker.py --webcam     → live webcam stream mode
  python face_landmarker.py --image path/to/your_image.jpg

Requirements:
  pip install mediapipe opencv-python numpy
"""

import argparse
import os
import sys
import urllib.error
import urllib.request

import cv2
import numpy as np
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

# ── Model ─────────────────────────────────────────────────────────────────────
MODEL_NAME = "face_landmarker.task"
MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/face_landmarker/"
    "face_landmarker/float16/1/face_landmarker.task"
)

def download_model():
    if not os.path.exists(MODEL_NAME):
        print(f"Downloading model: {MODEL_NAME} ...")
        urllib.request.urlretrieve(MODEL_URL, MODEL_NAME)
        print("Model downloaded.")


# ── Drawing — manual implementation (no mp.solutions needed) ──────────────────
FACE_OVAL     = [10,338,297,332,284,251,389,356,454,323,361,288,397,365,379,378,400,377,152,148,176,149,150,136,172,58,132,93,234,127,162,21,54,103,67,109]
LIPS_OUTER    = [61,146,91,181,84,17,314,405,321,375,291,61]
LIPS_INNER    = [78,191,80,81,82,13,312,311,310,415,308,78]
LEFT_EYE      = [263,249,390,373,374,380,381,382,362,263]
RIGHT_EYE     = [33,7,163,144,145,153,154,155,133,33]
LEFT_EYEBROW  = [336,296,334,293,300,276,283,282,295,285]
RIGHT_EYEBROW = [70,63,105,66,107,55,65,52,53,46]
LEFT_IRIS     = [474,475,476,477,474]
RIGHT_IRIS    = [469,470,471,472,469]

def draw_connection(image, landmarks, indices, color, thickness=1):
    h, w = image.shape[:2]
    pts = [(int(landmarks[i].x * w), int(landmarks[i].y * h))
           for i in indices if i < len(landmarks)]
    for i in range(len(pts) - 1):
        cv2.line(image, pts[i], pts[i+1], color, thickness, cv2.LINE_AA)

def draw_landmarks_on_image(rgb_image, detection_result):
    """Draw face landmarks without using mp.solutions."""
    annotated = np.copy(rgb_image)
    h, w = annotated.shape[:2]

    for face_landmarks in detection_result.face_landmarks:
        lms = face_landmarks

        # All 478 dots (small grey)
        for lm in lms:
            cv2.circle(annotated, (int(lm.x * w), int(lm.y * h)), 1, (180, 180, 180), -1)

        # Key contours with distinct colours
        draw_connection(annotated, lms, FACE_OVAL,      (0, 255, 0),   1)   # green
        draw_connection(annotated, lms, LIPS_OUTER,     (0, 128, 255), 1)   # orange
        draw_connection(annotated, lms, LIPS_INNER,     (0, 100, 200), 1)
        draw_connection(annotated, lms, LEFT_EYE,       (255, 100, 0), 1)   # blue
        draw_connection(annotated, lms, RIGHT_EYE,      (255, 100, 0), 1)
        draw_connection(annotated, lms, LEFT_EYEBROW,   (0, 255, 255), 1)   # yellow
        draw_connection(annotated, lms, RIGHT_EYEBROW,  (0, 255, 255), 1)
        draw_connection(annotated, lms, LEFT_IRIS,      (255, 0, 255), 1)   # magenta
        draw_connection(annotated, lms, RIGHT_IRIS,     (255, 0, 255), 1)

    return annotated


# ── Static image mode ─────────────────────────────────────────────────────────
FACE_IMAGE_URL  = "https://storage.googleapis.com/mediapipe-assets/portrait.jpg"
FACE_IMAGE_NAME = "portrait.jpg"

def run_image_mode(image_path=None):
    download_model()

    if image_path is None:
        if not os.path.exists(FACE_IMAGE_NAME):
            print(f"Downloading sample image: {FACE_IMAGE_NAME} ...")
            try:
                urllib.request.urlretrieve(FACE_IMAGE_URL, FACE_IMAGE_NAME)
            except urllib.error.URLError as exc:
                print(f"Error: Could not download the sample image from {FACE_IMAGE_URL}")
                print("Try running with your own image instead:")
                print("  python face_landmarker.py --image path/to/your_photo.jpg")
                raise SystemExit(1) from exc
        image_path = FACE_IMAGE_NAME

    print(f"Running face landmark detection on: {image_path}")

    base_options = python.BaseOptions(model_asset_path=MODEL_NAME)
    options = vision.FaceLandmarkerOptions(
        base_options=base_options,
        output_face_blendshapes=True,
        output_facial_transformation_matrixes=True,
        num_faces=2,
        running_mode=vision.RunningMode.IMAGE,
    )

    with vision.FaceLandmarker.create_from_options(options) as landmarker:
        mp_image = mp.Image.create_from_file(image_path)
        result = landmarker.detect(mp_image)

    if not result.face_landmarks:
        print("No faces detected in the image.")
        return

    print(f"Detected {len(result.face_landmarks)} face(s).")
    for i, face in enumerate(result.face_landmarks):
        print(f"  Face {i+1}: {len(face)} landmarks")

    if result.face_blendshapes:
        print("\nTop 5 blendshapes for face 1:")
        top5 = sorted(result.face_blendshapes[0], key=lambda b: b.score, reverse=True)[:5]
        for b in top5:
            print(f"  {b.category_name}: {b.score:.3f}")

    annotated_rgb = draw_landmarks_on_image(mp_image.numpy_view(), result)
    annotated_bgr = cv2.cvtColor(annotated_rgb, cv2.COLOR_RGB2BGR)

    cv2.imshow("Face Landmark Detection — press any key to close", annotated_bgr)
    cv2.waitKey(0)
    cv2.destroyAllWindows()

    out_path = "face_landmarks_output.jpg"
    cv2.imwrite(out_path, annotated_bgr)
    print(f"\nAnnotated image saved to: {out_path}")


# ── Live webcam stream mode ───────────────────────────────────────────────────
def run_webcam_mode():
    download_model()
    print("Starting webcam... Press 'q' to quit.")

    latest_result = {"value": None}

    def result_callback(result, output_image, timestamp_ms):
        latest_result["value"] = result

    base_options = python.BaseOptions(model_asset_path=MODEL_NAME)
    options = vision.FaceLandmarkerOptions(
        base_options=base_options,
        output_face_blendshapes=True,
        num_faces=2,
        running_mode=vision.RunningMode.LIVE_STREAM,
        result_callback=result_callback,
    )

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Error: Could not open webcam.")
        sys.exit(1)

    with vision.FaceLandmarker.create_from_options(options) as landmarker:
        frame_idx = 0
        while True:
            ret, frame = cap.read()
            if not ret:
                print("Failed to read frame from webcam.")
                break

            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)

            timestamp_ms = int(cap.get(cv2.CAP_PROP_POS_MSEC))
            timestamp_ms = max(timestamp_ms, frame_idx)
            frame_idx += 1

            landmarker.detect_async(mp_image, timestamp_ms)

            if latest_result["value"] is not None and latest_result["value"].face_landmarks:
                annotated = draw_landmarks_on_image(rgb_frame, latest_result["value"])
                display = cv2.cvtColor(annotated, cv2.COLOR_RGB2BGR)
                n = len(latest_result["value"].face_landmarks)
                cv2.putText(display, f"Faces: {n}", (10, 30),
                            cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
            else:
                display = frame
                cv2.putText(display, "No face detected", (10, 30),
                            cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)

            cv2.imshow("Face Landmarker — press 'q' to quit", display)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

    cap.release()
    cv2.destroyAllWindows()
    print("Webcam closed.")


# ── Entry point ───────────────────────────────────────────────────────────────
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="MediaPipe Face Landmarker (local VS Code demo)")
    parser.add_argument("--webcam", action="store_true", help="Run in live webcam mode")
    parser.add_argument("--image", type=str, default=None, help="Path to an image file")
    args = parser.parse_args()

    if args.webcam:
        run_webcam_mode()
    else:
        run_image_mode(image_path=args.image)
