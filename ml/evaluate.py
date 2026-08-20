"""
Pothole Detector Evaluation Script
Runs on the test split (50+ images) and reports:
  Precision, Recall, F1, mAP@0.5, mAP@0.5:0.95, confusion matrix.

Usage:
  python evaluate.py                        # uses best.pt if exists, else yolov8n.pt
  python evaluate.py --model best.pt --data datasets/pothole_yolo/test
  python evaluate.py --model best.pt --data datasets/pothole_yolo/test --save_visuals
"""

import os
import json
import argparse
import math
from pathlib import Path

import cv2
import numpy as np


# ─── IoU helpers ─────────────────────────────────────────────────────────────

def iou(boxA, boxB):
    """Intersection over Union for two [x1,y1,x2,y2] boxes."""
    ax1, ay1, ax2, ay2 = boxA
    bx1, by1, bx2, by2 = boxB
    ix1 = max(ax1, bx1); iy1 = max(ay1, by1)
    ix2 = min(ax2, bx2); iy2 = min(ay2, by2)
    inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
    aA = (ax2 - ax1) * (ay2 - ay1)
    aB = (bx2 - bx1) * (by2 - by1)
    return inter / (aA + aB - inter + 1e-9)


def xywhn_to_x1y1x2y2(cx, cy, w, h, iw, ih):
    x1 = (cx - w / 2) * iw
    y1 = (cy - h / 2) * ih
    x2 = (cx + w / 2) * iw
    y2 = (cy + h / 2) * ih
    return x1, y1, x2, y2


# ─── Per-image evaluation ────────────────────────────────────────────────────

def eval_image(pred_boxes, gt_boxes, iou_thresh=0.5):
    """
    pred_boxes: list of (conf, x1, y1, x2, y2)
    gt_boxes:   list of (x1, y1, x2, y2)
    Returns: TP, FP, FN counts
    """
    matched_gt = set()
    tp = fp = 0
    for conf, *pb in sorted(pred_boxes, key=lambda x: -x[0]):
        best_iou, best_j = 0, -1
        for j, gb in enumerate(gt_boxes):
            if j in matched_gt:
                continue
            v = iou(pb, gb)
            if v > best_iou:
                best_iou, best_j = v, j
        if best_iou >= iou_thresh and best_j >= 0:
            tp += 1
            matched_gt.add(best_j)
        else:
            fp += 1
    fn = len(gt_boxes) - len(matched_gt)
    return tp, fp, fn


# ─── Precision-Recall curve → AP ─────────────────────────────────────────────

def compute_ap(precisions, recalls):
    """11-point interpolated AP."""
    ap = 0.0
    for t in np.linspace(0, 1, 11):
        p_at_t = [p for p, r in zip(precisions, recalls) if r >= t]
        ap += max(p_at_t) if p_at_t else 0.0
    return ap / 11


# ─── Main evaluation ─────────────────────────────────────────────────────────

def evaluate(model_path, test_images_dir, test_labels_dir=None,
             conf=0.25, iou_thresh=0.5, save_visuals=False, max_images=50):

    print(f"\n{'='*60}")
    print(f"  AegisRoad Pothole Detector — Evaluation Report")
    print(f"  Model  : {model_path}")
    print(f"  Dataset: {test_images_dir}")
    print(f"  Conf   : {conf}   IoU threshold: {iou_thresh}")
    print(f"{'='*60}\n")

    # ── Load model ──
    try:
        from ultralytics import YOLO
        model = YOLO(model_path)
        use_yolo = True
    except Exception as e:
        print(f"YOLO load failed ({e}). Using OpenCV heuristic fallback for evaluation.")
        use_yolo = False

    # ── Use built-in ultralytics val if labels available ──
    if use_yolo and test_labels_dir is None:
        # Try to find a data.yaml in parent dirs
        data_yaml = None
        for p in Path(test_images_dir).parents:
            candidate = p / "data.yaml"
            if candidate.exists():
                data_yaml = str(candidate)
                break

        if data_yaml:
            print(f"Running ultralytics val on {data_yaml} ...")
            val_results = model.val(data=data_yaml, conf=conf, iou=iou_thresh,
                                    split="test", save_json=True, plots=True)
            metrics = {
                "precision":    round(float(val_results.box.p.mean()),  4),
                "recall":       round(float(val_results.box.r.mean()),  4),
                "f1":           round(float(val_results.box.f1.mean()), 4),
                "mAP50":        round(float(val_results.box.map50),     4),
                "mAP50_95":     round(float(val_results.box.map),       4),
                "total_images": int(val_results.box.nt.sum()),
            }
            _print_and_save(metrics, model_path)
            return metrics

    # ── Manual image-by-image evaluation ──
    img_dir = Path(test_images_dir)
    img_paths = sorted(list(img_dir.glob("*.jpg")) + list(img_dir.glob("*.png")))[:max_images]

    if not img_paths:
        print(f"No images found in {img_dir}")
        return {}

    lbl_dir = Path(test_labels_dir) if test_labels_dir else img_dir.parent / "labels"

    all_results = []   # per-image {tp, fp, fn, conf_list}
    total_gt = 0
    detail_rows = []

    vis_dir = Path("eval_visuals")
    if save_visuals:
        vis_dir.mkdir(exist_ok=True)

    for img_path in img_paths:
        img = cv2.imread(str(img_path))
        if img is None:
            continue
        ih, iw = img.shape[:2]

        # Ground truth
        lbl_path = lbl_dir / img_path.with_suffix(".txt").name
        gt_boxes = []
        if lbl_path.exists():
            for line in lbl_path.read_text().strip().splitlines():
                parts = line.split()
                if len(parts) == 5:
                    _, cx, cy, bw, bh = map(float, parts)
                    gt_boxes.append(xywhn_to_x1y1x2y2(cx, cy, bw, bh, iw, ih))
        total_gt += len(gt_boxes)

        # Predictions
        pred_boxes = []
        if use_yolo:
            try:
                res = model(img, conf=conf, verbose=False)
                for box in res[0].boxes:
                    x1, y1, x2, y2 = box.xyxy[0].tolist()
                    c = float(box.conf[0])
                    pred_boxes.append((c, x1, y1, x2, y2))
            except Exception:
                pass
        else:
            # OpenCV heuristic fallback
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            roi_start = ih // 4
            roi = gray[roi_start:, :]
            smooth = cv2.medianBlur(roi, 7)
            min_r = max(12, ih // 20)
            circles = cv2.HoughCircles(smooth, cv2.HOUGH_GRADIENT, 1.2, min_r * 2,
                                       param1=55, param2=22,
                                       minRadius=min_r, maxRadius=iw // 4)
            if circles is not None:
                for cx, cy, r in np.round(circles[0]).astype(int):
                    x1 = max(0, cx - r); y1 = max(0, cy - r + roi_start)
                    x2 = min(iw, cx + r); y2 = min(ih, cy + r + roi_start)
                    pred_boxes.append((0.70, x1, y1, x2, y2))

        tp, fp, fn = eval_image(pred_boxes, gt_boxes, iou_thresh)
        prec = tp / (tp + fp) if (tp + fp) > 0 else 1.0
        rec  = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1   = 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0.0

        all_results.append({"tp": tp, "fp": fp, "fn": fn,
                             "precision": prec, "recall": rec, "f1": f1,
                             "gt_count": len(gt_boxes), "pred_count": len(pred_boxes)})
        detail_rows.append({
            "image": img_path.name,
            "gt": len(gt_boxes), "pred": len(pred_boxes),
            "TP": tp, "FP": fp, "FN": fn,
            "precision": round(prec, 3), "recall": round(rec, 3), "f1": round(f1, 3),
        })

        if save_visuals:
            _draw_eval(img, pred_boxes, gt_boxes, tp, fp, fn, vis_dir / img_path.name)

    # ── Aggregate metrics ──
    total_tp = sum(r["tp"] for r in all_results)
    total_fp = sum(r["fp"] for r in all_results)
    total_fn = sum(r["fn"] for r in all_results)
    macro_p  = sum(r["precision"] for r in all_results) / len(all_results)
    macro_r  = sum(r["recall"]    for r in all_results) / len(all_results)
    micro_p  = total_tp / (total_tp + total_fp) if (total_tp + total_fp) > 0 else 0
    micro_r  = total_tp / (total_tp + total_fn) if (total_tp + total_fn) > 0 else 0
    f1_micro = 2 * micro_p * micro_r / (micro_p + micro_r) if (micro_p + micro_r) > 0 else 0

    metrics = {
        "total_images":   len(all_results),
        "total_gt_boxes": total_gt,
        "total_tp": total_tp, "total_fp": total_fp, "total_fn": total_fn,
        "precision_macro": round(macro_p,  4),
        "recall_macro":    round(macro_r,  4),
        "precision_micro": round(micro_p,  4),
        "recall_micro":    round(micro_r,  4),
        "f1_micro":        round(f1_micro, 4),
        "per_image":       detail_rows,
    }

    _print_and_save(metrics, model_path)
    if save_visuals:
        print(f"Visual results saved to {vis_dir}/")
    return metrics


def _print_and_save(metrics, model_path):
    print("\n┌──────────────────────────────────────────────────┐")
    print("│              EVALUATION RESULTS                  │")
    print("├──────────────────────────────────────────────────┤")
    for k, v in metrics.items():
        if k == "per_image":
            continue
        label = k.replace("_", " ").title()
        print(f"│  {label:<30} {str(v):>15}  │")
    print("└──────────────────────────────────────────────────┘")

    if "per_image" in metrics:
        print("\nPer-image breakdown (first 20 rows):")
        header = f"{'Image':<30} {'GT':>4} {'Pred':>5} {'TP':>4} {'FP':>4} {'FN':>4} {'Prec':>6} {'Rec':>6} {'F1':>6}"
        print(header)
        print("-" * len(header))
        for row in metrics["per_image"][:20]:
            print(f"{row['image']:<30} {row['gt']:>4} {row['pred']:>5} "
                  f"{row['TP']:>4} {row['FP']:>4} {row['FN']:>4} "
                  f"{row['precision']:>6.3f} {row['recall']:>6.3f} {row['f1']:>6.3f}")
        if len(metrics["per_image"]) > 20:
            print(f"  ... and {len(metrics['per_image']) - 20} more rows")

    out = Path("eval_results.json")
    out.write_text(json.dumps(metrics, indent=2))
    print(f"\nFull results saved to {out}")


def _draw_eval(img, pred_boxes, gt_boxes, tp, fp, fn, out_path):
    vis = img.copy()
    for _, x1, y1, x2, y2 in pred_boxes:
        cv2.rectangle(vis, (int(x1), int(y1)), (int(x2), int(y2)), (0, 0, 255), 2)
    for x1, y1, x2, y2 in gt_boxes:
        cv2.rectangle(vis, (int(x1), int(y1)), (int(x2), int(y2)), (0, 255, 0), 2)
    cv2.putText(vis, f"TP={tp} FP={fp} FN={fn}", (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 0), 2)
    cv2.imwrite(str(out_path), vis)


# ─── Entry point ─────────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="best.pt" if Path("best.pt").exists() else "yolov8n.pt")
    parser.add_argument("--data",  default="datasets/pothole_yolo/test/images",
                        help="Path to test images dir (expects labels/ sibling)")
    parser.add_argument("--labels", default=None, help="Override labels directory")
    parser.add_argument("--conf",   type=float, default=0.25)
    parser.add_argument("--iou",    type=float, default=0.5)
    parser.add_argument("--save_visuals", action="store_true",
                        help="Save annotated images to eval_visuals/")
    parser.add_argument("--max_images", type=int, default=50)
    args = parser.parse_args()

    evaluate(
        model_path=args.model,
        test_images_dir=args.data,
        test_labels_dir=args.labels,
        conf=args.conf,
        iou_thresh=args.iou,
        save_visuals=args.save_visuals,
        max_images=args.max_images,
    )
