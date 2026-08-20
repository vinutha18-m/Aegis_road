"""
Fig 5.4 – REAL YOLOv8 inference on actual ESP32-captured images.
Runs yolov8n.pt (or best.pt if trained) on every image in ESP32_images/
and saves annotated frames with genuine bounding boxes and confidence scores.

Usage:
    python test_yolo_real.py
    python test_yolo_real.py --model best.pt --conf 0.20
"""

import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np

try:
    from ultralytics import YOLO
except ImportError:
    print("ERROR: ultralytics not installed.  Run:  pip install ultralytics")
    sys.exit(1)


def run_real_inference(model_path: str, image_dir: str,
                       conf_thresh: float, out_dir: str) -> list:
    model = YOLO(model_path)
    print(f"Model loaded: {model_path}")

    img_dir = Path(image_dir)
    images  = sorted(img_dir.glob("*.jpg")) + sorted(img_dir.glob("*.png"))
    if not images:
        print(f"No images found in {img_dir}")
        sys.exit(1)

    Path(out_dir).mkdir(exist_ok=True)
    records = []

    for img_path in images:
        # Skip zero-byte or unreadable images
        if img_path.stat().st_size == 0:
            print(f"  {img_path.name:40s}  SKIPPED (0 bytes)")
            continue

        t0  = time.perf_counter()
        try:
            res = model(str(img_path), conf=conf_thresh, verbose=False)
        except Exception as e:
            print(f"  {img_path.name:40s}  SKIPPED (inference error: {e})")
            continue
        elapsed_ms = (time.perf_counter() - t0) * 1000

        boxes_info = []
        annotated  = res[0].plot()          # YOLO built-in annotated frame

        for box in res[0].boxes:
            x1, y1, x2, y2 = [float(v) for v in box.xyxy[0]]
            conf  = float(box.conf[0])
            cls_i = int(box.cls[0])
            name  = model.names.get(cls_i, str(cls_i))
            boxes_info.append({
                "label": name, "conf": round(conf, 3),
                "x1": round(x1), "y1": round(y1),
                "x2": round(x2), "y2": round(y2),
            })

        out_path = Path(out_dir) / img_path.name
        cv2.imwrite(str(out_path), annotated)

        record = {
            "image":      img_path.name,
            "detections": len(boxes_info),
            "boxes":      boxes_info,
            "infer_ms":   round(elapsed_ms, 1),
        }
        records.append(record)
        det_str = f"{len(boxes_info)} detection(s)" if boxes_info else "no detection"
        print(f"  {img_path.name:40s}  {det_str:20s}  {elapsed_ms:.1f} ms")

    return records


def plot_fig54(records: list, out_dir: str,
               out_fig: str = "fig5_4_yolo_detections.png"):
    annotated_paths = [
        Path(out_dir) / r["image"]
        for r in records
        if (Path(out_dir) / r["image"]).exists()
    ]

    if not annotated_paths:
        print("No annotated images to plot.")
        return

    n     = min(len(annotated_paths), 4)
    cols  = 2
    rows  = (n + 1) // 2

    plt.rcParams.update({
        "figure.facecolor": "#0f172a", "axes.facecolor": "#0f172a",
        "text.color": "#e2e8f0",
    })

    fig, axes = plt.subplots(rows, cols, figsize=(12, 5.5 * rows))
    axes = np.array(axes).flatten()

    for i, (ap, rec) in enumerate(zip(annotated_paths[:n], records[:n])):
        img_bgr = cv2.imread(str(ap))
        if img_bgr is None:
            axes[i].set_visible(False)
            continue
        img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        axes[i].imshow(img_rgb)
        det = rec["detections"]
        inf = rec["infer_ms"]
        axes[i].set_title(
            f"Sample {i+1}: {rec['image']}\n"
            f"{det} detection(s)  |  inference {inf:.0f} ms",
            fontsize=9, color="#94a3b8", pad=6,
        )
        axes[i].axis("off")

    for j in range(n, len(axes)):
        axes[j].set_visible(False)

    model_label = records[0].get("model", "YOLOv8") if records else "YOLOv8"
    fig.suptitle(
        "Fig 5.4 – Real YOLOv8 Detection Output: ESP32 Pothole Frames\n"
        "(Bounding boxes from actual model inference — not synthetic)",
        fontsize=11, y=1.01,
    )
    fig.tight_layout()
    fig.savefig(out_fig, dpi=180, facecolor=fig.get_facecolor(), bbox_inches="tight")
    plt.close(fig)
    print(f"\n[OK] Figure saved: {out_fig}")


def print_summary(records: list):
    total  = len(records)
    with_d = sum(1 for r in records if r["detections"] > 0)
    avg_ms = sum(r["infer_ms"] for r in records) / total if total else 0
    all_conf = [b["conf"] for r in records for b in r["boxes"]]

    print("\n" + "="*50)
    print("  REAL YOLO INFERENCE SUMMARY")
    print("="*50)
    print(f"  Images processed     : {total}")
    print(f"  Images with detection: {with_d} / {total}")
    print(f"  Avg inference time   : {avg_ms:.1f} ms / image")
    if all_conf:
        print(f"  Confidence  mean/min : {sum(all_conf)/len(all_conf):.3f} / {min(all_conf):.3f}")
    print("="*50)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model",     default="best.pt" if Path("best.pt").exists() else "yolov8n.pt")
    parser.add_argument("--images",    default="ESP32_images")
    parser.add_argument("--conf",      type=float, default=0.20)
    parser.add_argument("--out_dir",   default="yolo_real_detections")
    parser.add_argument("--out_fig",   default="fig5_4_yolo_detections.png")
    args = parser.parse_args()

    print(f"\nRunning real YOLOv8 inference\n"
          f"  model  : {args.model}\n"
          f"  images : {args.images}\n"
          f"  conf   : {args.conf}\n")

    records = run_real_inference(args.model, args.images, args.conf, args.out_dir)

    for r in records:
        r["model"] = args.model

    Path("yolo_real_results.json").write_text(json.dumps(records, indent=2))
    print("[OK] Raw results saved: yolo_real_results.json")

    print_summary(records)
    plot_fig54(records, args.out_dir, args.out_fig)
