import argparse
import cv2
import numpy as np
import pandas as pd
from ultralytics import YOLO

LOCAL_WEIGHTS   = "best.pt"
TAG_CONF_HIGH   = 0.5
TAG_CONF_LOW    = 0.3
OCCLUSION_GRACE = 10


def load_model():
    return YOLO(LOCAL_WEIGHTS)


def detect_tag_roboflow(frame, model):
    """
    Run local YOLOv8 model on the full frame.
    Returns list of dicts: {x_center, y_center, confidence, bbox} for each tag found.
    """
    h, w = frame.shape[:2]
    results = model(frame, verbose=False, conf=TAG_CONF_LOW)
    detections = []
    for box in results[0].boxes:
        conf = float(box.conf[0])
        x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
        detections.append({
            "x_center": round(((x1 + x2) / 2) / w, 4),
            "y_center": round(((y1 + y2) / 2) / h, 4),
            "confidence": round(conf, 4),
            "bbox": (max(0, x1), max(0, y1), min(w, x2), min(h, y2)),
        })
    return detections


def detect_tag_fallback(frame):
    """
    HSV white-patch fallback. Returns list of dicts: {x_center, y_center, confidence, bbox}.
    Used when Roboflow returns no predictions.
    """
    h, w = frame.shape[:2]
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, (0, 0, 180), (180, 60, 255))
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    detections = []
    frame_area = h * w
    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area < 0.001 * frame_area or area > 0.05 * frame_area:
            continue
        x, y, bw, bh = cv2.boundingRect(cnt)
        aspect = bw / bh if bh > 0 else 0
        if 1.2 <= aspect <= 4.0:
            cx = x + bw / 2
            cy = y + bh / 2
            detections.append({
                "x_center": round(cx / w, 4),
                "y_center": round(cy / h, 4),
                "confidence": round(TAG_CONF_LOW, 4),
                "bbox": (x, y, x + bw, y + bh),
            })
    return detections


def annotate_frame(frame, detections, frame_id, is_staff):
    """Draws tag detections on frame. Green box if staff present."""
    color = (0, 255, 0) if is_staff else (255, 255, 255)
    for d in detections:
        x1, y1, x2, y2 = d["bbox"]
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
        label = f"Staff ({d['confidence']:.2f}) xy({d['x_center']:.2f},{d['y_center']:.2f})"
        cv2.putText(frame, label, (x1, max(y1 - 8, 12)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
    cv2.putText(frame, f"Frame {frame_id}", (10, 25),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
    return frame


def main(input_path="sample.mp4", output_video="output.mp4", output_csv="staff_detections.csv"):
    cap = cv2.VideoCapture(input_path)
    if not cap.isOpened():
        raise FileNotFoundError(f"Cannot open video: {input_path}")

    fps    = cap.get(cv2.CAP_PROP_FPS)
    width  = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total  = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    writer = cv2.VideoWriter(
        output_video, cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height)
    )

    client = load_model()

    # Occlusion grace state: frames_since_last_detection
    grace_counter = 0
    last_detections = []
    records = []

    frame_id = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            break

        detections = detect_tag_roboflow(frame, client)

        if detections:
            grace_counter = 0
            last_detections = detections
        else:
            grace_counter += 1
            if grace_counter <= OCCLUSION_GRACE:
                detections = last_detections  # carry forward
            else:
                last_detections = []

        is_staff_present = bool(detections)

        if is_staff_present:
            for d in detections:
                records.append({
                    "frame_id": frame_id,
                    "x_center": d["x_center"],
                    "y_center": d["y_center"],
                    "bbox_x1": d["bbox"][0],
                    "bbox_y1": d["bbox"][1],
                    "bbox_x2": d["bbox"][2],
                    "bbox_y2": d["bbox"][3],
                    "confidence": d["confidence"],
                })

        annotated = annotate_frame(frame, detections if is_staff_present else [], frame_id, is_staff_present)
        writer.write(annotated)
        frame_id += 1

        if frame_id % 50 == 0:
            print(f"  Processed {frame_id}/{total} frames...")

    cap.release()
    writer.release()

    df = pd.DataFrame(records)
    df.to_csv(output_csv, index=False)

    staff_frames = df["frame_id"].nunique() if not df.empty else 0
    first_frame  = int(df["frame_id"].min()) if not df.empty else -1

    print(f"\n=== Results ===")
    print(f"Total frames:        {frame_id}")
    print(f"Frames with staff:   {staff_frames} ({100*staff_frames/max(frame_id,1):.1f}%)")
    print(f"Staff first seen:    frame {first_frame}")
    print(f"CSV saved to:        {output_csv}")
    print(f"Video saved to:      {output_video}")


# --- TEST BLOCK ---
def _test_detect_tag_fallback():
    # White rectangle on dark background — fallback should fire
    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    frame[200:230, 100:180] = 255  # white rectangle, aspect ~2.67
    result = detect_tag_fallback(frame)
    assert len(result) > 0, f"Expected fallback detections for white patch, got {result}"
    print("test_detect_tag_fallback_white_patch: PASS")

    # All-black frame — fallback should return nothing
    black = np.zeros((480, 640, 3), dtype=np.uint8)
    result2 = detect_tag_fallback(black)
    assert len(result2) == 0, f"Expected no fallback detections for black frame, got {result2}"
    print("test_detect_tag_fallback_black: PASS")


def _test_annotate_frame():
    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    detections = [{"x_center": 0.5, "y_center": 0.5, "confidence": 0.85, "bbox": (100, 100, 200, 150)}]
    out = annotate_frame(frame.copy(), detections, frame_id=42, is_staff=True)
    assert out.shape == frame.shape, "annotate_frame must return same-size frame"
    print("test_annotate_frame: PASS")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--test",         action="store_true",            help="Run unit tests")
    parser.add_argument("--input",        default="sample.mp4",           help="Input video path")
    parser.add_argument("--output-video", default="output.mp4",           help="Annotated video output")
    parser.add_argument("--output-csv",   default="staff_detections.csv", help="CSV output")
    args = parser.parse_args()

    if args.test:
        _test_detect_tag_fallback()
        _test_annotate_frame()
    else:
        main(
            input_path=args.input,
            output_video=args.output_video,
            output_csv=args.output_csv,
        )
