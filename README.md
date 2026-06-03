# Staff Detection System

Detects staff members in top-down 3D sensor video by identifying their **name tag badges** using a fine-tuned YOLOv8n model. Outputs staff XY floor coordinates per frame as CSV and an annotated video.

## Demo

| Input (top-down view) | Output (annotated) |
|---|---|
| `sample.mp4` | `output.mp4` — green bounding box + XY coords |

**Results on sample.mp4:** 457 / 1341 frames with staff detected (34.1%) · mAP50: **0.969**

## How It Works

```
sample.mp4 → YOLOv8n (best.pt) → Occlusion Grace → staff_detections.csv
                                                   → output.mp4
```

1. Each frame is passed to a locally-run YOLOv8n model trained to detect name tag badges
2. If a badge is found → frame is tagged as staff, XY centroid is recorded
3. Occlusion grace window (10 frames) prevents flickering when badge is briefly hidden
4. Outputs normalized XY coordinates (0.0–1.0) independent of resolution

> **Why badge detection instead of person detection?**
> The camera is top-down/overhead — standard person detectors (COCO-trained) fail on this view. Badges are visible and consistent from any angle.

## Quick Start

```bash
# 1. Clone and set up
git clone https://github.com/<your-username>/footfall-staff-detection.git
cd footfall-staff-detection
python -m venv .venv
.venv/Scripts/activate        # Windows
# source .venv/bin/activate   # Mac/Linux
pip install -r requirements.txt

# 2. Run on your video
python detect_staff.py --input sample.mp4 --output-video output.mp4 --output-csv staff_detections.csv
```

## Output

**`staff_detections.csv`**
| frame_id | x_center | y_center | bbox_x1 | bbox_y1 | bbox_x2 | bbox_y2 | confidence |
|---|---|---|---|---|---|---|---|
| 335 | 0.1234 | 0.4821 | 50 | 210 | 168 | 320 | 0.74 |

**`output.mp4`** — annotated video with green bounding boxes, XY coordinates, and frame counter overlay.

## Model

- **Architecture:** YOLOv8n (nano)
- **Training dataset:** [Roboflow staff-tag-detection v1](https://universe.roboflow.com/shanahan-suresh1-gmail-com/staff-tag-detection) — 2,790 train / 200 val / 199 test images
- **Training:** Google Colab T4 GPU · 50 epochs · ~20 minutes
- **Performance:** mAP50 = **0.969** · Precision = 0.932 · Recall = 0.949 · Inference = 5.1ms/frame (GPU)

To retrain: use `train_colab.ipynb` on Google Colab with your own dataset.

## Requirements

```
ultralytics~=8.2
inference-sdk~=0.9
opencv-python~=4.9
numpy~=1.26
pandas~=2.2
```

## File Structure

```
footfall-staff-detection/
├── detect_staff.py       # Main pipeline script
├── best.pt               # Trained YOLOv8n weights
├── train_colab.ipynb     # Colab notebook for retraining
├── requirements.txt      # Python dependencies
├── documentation.html    # Solution documentation (open in browser)
├── sample.mp4            # Sample input video
└── image1/2/3.png        # Reference images
```
