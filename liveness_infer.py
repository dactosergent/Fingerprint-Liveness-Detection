"""
liveness_infer.py
------------------
Script 3: Single image / webcam inference tool for the Fingerprint PAD module.

Loads the trained model weights and the calibrated threshold (T_target), then
either:
  - classifies a single image file as LIVE or SPOOF with a confidence score, or
  - (bonus) runs real-time predictions from a connected webcam.

Usage:
    python liveness_infer.py --image path/to/finger.jpg
    python liveness_infer.py --webcam
"""

import argparse
import json
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from liveness_train import build_liveness_model, data_transforms, get_device


def load_model_and_threshold(model_path="models/liveness_model.pth",
                              threshold_path="models/threshold_config.json",
                              device=None):
    device = device or get_device()
    model = build_liveness_model(pretrained=False)
    model.load_state_dict(torch.load(model_path, map_location=device))
    model = model.to(device)
    model.eval()

    threshold = 0.5
    if Path(threshold_path).exists():
        with open(threshold_path, "r") as f:
            cfg = json.load(f)
        threshold = cfg.get("threshold", 0.5)
    else:
        print(f"WARNING: '{threshold_path}' not found. Falling back to threshold=0.5 "
              f"(run liveness_eval.py first to calibrate a proper threshold).")

    return model, threshold, device


def predict_image(model, threshold, device, image: Image.Image):
    """
    Accepts a PIL image, performs preprocessing (resize, normalize), computes the
    liveness probability score, and returns (decision, confidence_pct, live_prob).
    """
    transform = data_transforms['val_test']
    tensor = transform(image.convert("RGB")).unsqueeze(0).to(device)

    with torch.no_grad():
        outputs = model(tensor)
        probs = F.softmax(outputs, dim=1)
        live_prob = probs[0, 0].item()  # class 0 = LIVE

    decision = "LIVE" if live_prob >= threshold else "SPOOF"
    confidence = (live_prob if decision == "LIVE" else (1 - live_prob)) * 100.0
    return decision, confidence, live_prob


def predict_image_path(model, threshold, device, image_path: str):
    image = Image.open(image_path)
    return predict_image(model, threshold, device, image)

def draw_decision_overlay(frame, decision, confidence, live_prob, threshold, infer_ms, color):
    """Draws a LIVE (checkmark)/SPOOF (cross) badge + confidence overlay on the frame."""
    h, w = frame.shape[:2]
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, 0), (w, 90), (30, 30, 30), thickness=-1)
    cv2.addWeighted(overlay, 0.55, frame, 0.45, 0, frame)

    center = (45, 45)
    radius = 28
    cv2.circle(frame, center, radius, color, thickness=-1)
    cv2.circle(frame, center, radius, (255, 255, 255), thickness=2)

    if decision == "LIVE":
        cv2.line(frame, (32, 46), (42, 58), (255, 255, 255), 4)
        cv2.line(frame, (42, 58), (60, 32), (255, 255, 255), 4)
    else:
        cv2.line(frame, (30, 30), (60, 60), (255, 255, 255), 4)
        cv2.line(frame, (60, 30), (30, 60), (255, 255, 255), 4)

    label = f"{decision}  ({confidence:.1f}% confidence)"
    cv2.putText(frame, label, (85, 38), cv2.FONT_HERSHEY_SIMPLEX, 0.85, color, 2)
    cv2.putText(frame, f"score={live_prob:.2f}  thr={threshold:.2f}  {infer_ms:.0f} ms",
                (85, 68), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1)

def open_webcam(max_index=3):
    backends = [cv2.CAP_DSHOW, cv2.CAP_MSMF, cv2.CAP_ANY]
    for index in range(max_index):
        for backend in backends:
            cap = cv2.VideoCapture(index, backend)
            if cap.isOpened():
                return cap, index, backend
            cap.release()
    return None, None, None


def run_webcam(model, threshold, device):
    """Bonus: real-time predictions from a connected webcam using OpenCV."""
    cap, index, backend = open_webcam()
    if cap is None or not cap.isOpened():
        print("ERROR: Could not open any webcam (tried indices 0-2 with DirectShow/MSMF/default backends).")
        print("Check that no other application (Zoom, Teams, camera app) is currently using the webcam,")
        print("and that your OS camera privacy settings allow this app to access it.")
        return
    print(f"Opened webcam at index {index}.")

    print("Webcam liveness check running. Press 'q' to quit.")
    last_infer_time = 0.0

    while True:
        ret, frame = cap.read()
        if not ret:
            print("ERROR: Failed to read frame from webcam.")
            break

        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        pil_image = Image.fromarray(rgb_frame)

        start = time.time()
        decision, confidence, live_prob = predict_image(model, threshold, device, pil_image)
        last_infer_time = (time.time() - start) * 1000.0

        color = (0, 200, 0) if decision == "LIVE" else (0, 0, 255)  # BGR
        draw_decision_overlay(frame, decision, confidence, live_prob, threshold, last_infer_time, color)

        cv2.imshow("Fingerprint Liveness Check (PAD)", frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()


def main():
    parser = argparse.ArgumentParser(description="Run liveness (PAD) inference on an image or webcam feed.")
    parser.add_argument("--image", type=str, default=None, help="Path to a single image file.")
    parser.add_argument("--webcam", action="store_true", help="Run real-time inference from a webcam (bonus).")
    parser.add_argument("--model_path", type=str, default="models/liveness_model.pth")
    parser.add_argument("--threshold_path", type=str, default="models/threshold_config.json")
    args = parser.parse_args()

    if not args.image and not args.webcam:
        parser.error("Provide either --image <path> or --webcam.")

    model, threshold, device = load_model_and_threshold(args.model_path, args.threshold_path)
    print(f"Loaded model on {device}. Calibrated threshold = {threshold:.2f}")

    if args.image:
        decision, confidence, live_prob = predict_image_path(model, threshold, device, args.image)
        print(f"\nImage: {args.image}")
        print(f"  Decision   : {decision}")
        print(f"  Confidence : {confidence:.2f}%")
        print(f"  Raw score  : {live_prob:.4f} (probability of LIVE)")

    if args.webcam:
        run_webcam(model, threshold, device)


if __name__ == "__main__":
    main()
