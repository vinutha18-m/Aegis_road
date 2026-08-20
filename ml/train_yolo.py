"""
YOLOv8 Pothole Detector Training Script
Uses the public RDD2022 (Road Damage Detection Dataset 2022) — India split.
Potholes are class D40 in RDD2022.

Usage:
  pip install ultralytics roboflow gdown
  python train_yolo.py                  # trains 50 epochs
  python train_yolo.py --epochs 100     # more epochs
  python train_yolo.py --source roboflow --api_key YOUR_KEY  # Roboflow dataset
"""

import os
import sys
import shutil
import argparse
import zipfile
import json
from pathlib import Path

# ─── Dataset download helpers ────────────────────────────────────────────────

def download_rdd2022_india(dest="datasets/rdd2022"):
    """
    Download RDD2022 India split from the official GitHub release.
    ~300 MB. Contains ~10k images with D40 (pothole) annotations.
    """
    import urllib.request

    dest = Path(dest)
    dest.mkdir(parents=True, exist_ok=True)

    url = "https://github.com/sekilab/RoadDamageDetector/releases/download/dataset3/RDD2022_India.zip"
    zip_path = dest / "RDD2022_India.zip"

    if not zip_path.exists():
        print(f"Downloading RDD2022 India dataset (~300 MB)...")
        urllib.request.urlretrieve(url, zip_path)
        print("Download complete.")

    extract_path = dest / "RDD2022_India"
    if not extract_path.exists():
        print("Extracting...")
        with zipfile.ZipFile(zip_path, "r") as z:
            z.extractall(dest)
        print("Extracted.")

    return str(extract_path)


def download_roboflow_pothole(api_key, dest="datasets/roboflow_pothole"):
    """
    Download pothole dataset from Roboflow Universe (requires free API key).
    Dataset: roboflow-100 / pothole-detection-system (665 images, labeled)
    Sign up free at roboflow.com to get your key.
    """
    from roboflow import Roboflow
    rf = Roboflow(api_key=api_key)
    project = rf.workspace("roboflow-100").project("pothole-detection-system")
    version = project.version(1)
    dataset = version.download("yolov8", location=dest)
    return dataset.location


# ─── Dataset YAML builder ────────────────────────────────────────────────────

def build_rdd2022_yaml(dataset_root, yaml_path="datasets/pothole_rdd.yaml"):
    """
    Convert RDD2022 XML annotations to YOLOv8 format and write data.yaml.
    Only keeps D40 (pothole) class.
    """
    import xml.etree.ElementTree as ET
    import random

    dataset_root = Path(dataset_root)
    img_src      = dataset_root / "train" / "images"
    ann_src      = dataset_root / "train" / "annotations" / "xmls"

    if not img_src.exists():
        raise FileNotFoundError(f"Images not found at {img_src}")

    out_base    = Path("datasets/pothole_yolo")
    for split in ("train", "val", "test"):
        (out_base / split / "images").mkdir(parents=True, exist_ok=True)
        (out_base / split / "labels").mkdir(parents=True, exist_ok=True)

    imgs = sorted(img_src.glob("*.jpg"))
    random.seed(42)
    random.shuffle(imgs)
    n = len(imgs)
    splits = {
        "train": imgs[:int(n * 0.70)],
        "val":   imgs[int(n * 0.70):int(n * 0.85)],
        "test":  imgs[int(n * 0.85):],
    }

    print(f"Converting {n} images (D40=pothole only)...")
    kept = 0
    for split_name, split_imgs in splits.items():
        for img_path in split_imgs:
            xml_path = ann_src / img_path.with_suffix(".xml").name
            if not xml_path.exists():
                continue
            tree = ET.parse(xml_path)
            root = tree.getroot()
            size = root.find("size")
            iw   = int(size.find("width").text)
            ih   = int(size.find("height").text)

            labels = []
            for obj in root.findall("object"):
                name = obj.find("name").text.strip()
                if name != "D40":          # only potholes
                    continue
                bnd = obj.find("bndbox")
                xmin = float(bnd.find("xmin").text)
                ymin = float(bnd.find("ymin").text)
                xmax = float(bnd.find("xmax").text)
                ymax = float(bnd.find("ymax").text)
                cx = (xmin + xmax) / 2 / iw
                cy = (ymin + ymax) / 2 / ih
                bw = (xmax - xmin) / iw
                bh = (ymax - ymin) / ih
                labels.append(f"0 {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}")

            if not labels:
                continue

            shutil.copy(img_path, out_base / split_name / "images" / img_path.name)
            lbl_file = out_base / split_name / "labels" / img_path.with_suffix(".txt").name
            lbl_file.write_text("\n".join(labels))
            kept += 1

    print(f"Kept {kept} images with pothole annotations.")

    yaml_content = f"""path: {out_base.resolve()}
train: train/images
val:   val/images
test:  test/images

nc: 1
names: ['pothole']
"""
    Path(yaml_path).write_text(yaml_content)
    print(f"Wrote {yaml_path}")
    return yaml_path


# ─── Training ─────────────────────────────────────────────────────────────────

def train(yaml_path, epochs=50, imgsz=640, batch=16, device="cpu"):
    from ultralytics import YOLO

    print(f"\nTraining YOLOv8n for {epochs} epochs on {yaml_path} ...")
    model = YOLO("yolov8n.pt")
    results = model.train(
        data=yaml_path,
        epochs=epochs,
        imgsz=imgsz,
        batch=batch,
        device=device,
        project="pothole_runs",
        name="exp",
        exist_ok=True,
        patience=15,         # early stop if no improvement for 15 epochs
        save=True,
        plots=True,
    )

    best_pt = Path("pothole_runs/exp/weights/best.pt")
    if best_pt.exists():
        shutil.copy(best_pt, "best.pt")
        print(f"\nSaved best.pt  (mAP50={results.results_dict.get('metrics/mAP50(B)', 0):.3f})")
    else:
        print("Warning: best.pt not found after training.")

    return results


# ─── Entry point ──────────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--source",    choices=["rdd2022", "roboflow"], default="rdd2022",
                        help="Dataset source (default: rdd2022 — no API key required)")
    parser.add_argument("--api_key",   default=None,
                        help="Roboflow API key (only needed if --source roboflow)")
    parser.add_argument("--epochs",    type=int, default=50)
    parser.add_argument("--imgsz",     type=int, default=640)
    parser.add_argument("--batch",     type=int, default=16)
    parser.add_argument("--device",    default="0" if os.name != "nt" else "cpu",
                        help="cuda device or 'cpu'")
    args = parser.parse_args()

    if args.source == "rdd2022":
        raw_path  = download_rdd2022_india()
        yaml_path = build_rdd2022_yaml(raw_path)
    else:
        if not args.api_key:
            sys.exit("--api_key required for --source roboflow")
        rf_path   = download_roboflow_pothole(args.api_key)
        yaml_path = str(Path(rf_path) / "data.yaml")

    train(yaml_path, epochs=args.epochs, imgsz=args.imgsz,
          batch=args.batch, device=args.device)
