#python -m uvicorn server:app --host 127.0.0.1 --port 8000 --reload
#

# npmuild  
# vercel                   
#vercel --prod
from fastapi import FastAPI, UploadFile, File, Query, Request, Form, HTTPException
from fastapi.responses import JSONResponse, HTMLResponse
from fastapi.staticfiles import StaticFiles
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import numpy as np
import cv2
import sqlite3
import time


import os
import math
import pickle
import json
import subprocess
import sys
import concurrent.futures
import base64
import requests
from datetime import datetime
from html import escape as html_escape

# ════════════════════════════════════════════════════
# CONDITIONAL IMPORTS & FALLBACKS (YOLO, GROQ, GEMINI)
# ════════════════════════════════════════════════════
try:
    from ultralytics import YOLO
    HAS_YOLO = True
    print("YOLO library found successfully.")
except ImportError:
    HAS_YOLO = False
    print("Warning: 'ultralytics' library not installed. YOLO object detection will use mock fallback.")

try:
    from groq import Groq
    HAS_GROQ = True
    print("Groq library found successfully.")
except ImportError:
    HAS_GROQ = False
    print("Warning: 'groq' library not installed. Groq LLM reports will use offline template logic.")

try:
    import PIL.Image
    HAS_GEMINI = True
except ImportError:
    HAS_GEMINI = False
    print("Warning: 'Pillow' not installed. Run: pip install Pillow")

try:
    import depth_estimator
    HAS_DEPTH = depth_estimator.HAS_DEPTH_LIBS
    print(f"Depth estimation backend: {depth_estimator.backend_name()}")
except ImportError as e:
    HAS_DEPTH = False
    depth_estimator = None
    print(f"Warning: depth_estimator unavailable ({e}). "
          "Pothole depth falls back to the width-ratio heuristic.")

# ════════════════════════════════════════════════════
# CAMERA GEOMETRY
# ════════════════════════════════════════════════════
# Assumed dashcam/phone mount height above the road and horizontal field of
# view. Both the pixel→cm conversion and the depth model's ray-to-normal
# correction key off these, so they live in one place rather than being
# redeclared per endpoint.
MOUNT_H_CM  = 150.0
CAM_FOV_DEG = 66.0

# Initialize FastAPI App
app = FastAPI(title="AegisRoad Combined Analytics & Mapping Server")

# Create directories
os.makedirs("ESP32_images", exist_ok=True)
os.makedirs("static", exist_ok=True)

# Mount filesystems
app.mount("/images", StaticFiles(directory="ESP32_images"), name="ESP32_images")
app.mount("/static", StaticFiles(directory="static"), name="static")

# CORS Configuration
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ════════════════════════════════════════════════════
# GROQ AI CLIENT INITIALIZATION
# ════════════════════════════════════════════════════
# Set GROQ_API_KEY in the environment (see .env.example). The key that used to be
# hardcoded here has been removed and should be treated as compromised — rotate it.
GROQ_API_KEY = os.environ.get("GROQ_API_KEY", "")

# Groq decommissioned every Llama model this project used — llama-3.3-70b-versatile
# and llama-3.1-8b-instant both return 404 now, which silently killed EVERY LLM
# feature: advisories, route checks and alerts all failed and returned None.
# Verified available on this account: openai/gpt-oss-120b, openai/gpt-oss-20b,
# groq/compound, groq/compound-mini, qwen/qwen3.6-27b.
GROQ_MODEL          = os.environ.get("GROQ_MODEL", "openai/gpt-oss-120b")
GROQ_MODEL_FALLBACK = os.environ.get("GROQ_MODEL_FALLBACK", "openai/gpt-oss-20b")

groq_client = None

if HAS_GROQ:
    try:
        groq_client = Groq(api_key=GROQ_API_KEY)
    except Exception as e:
        print(f"Error configuring Groq client: {e}")
        groq_client = None


def groq_chat(prompt, max_tokens=90, temperature=0.5):
    """
    Single entry point for every Groq call in this file.

    Previously each site hardcoded its own model name, so when Groq retired the
    Llama models all five went dead independently and each one just logged and
    returned None. Routing through here means a retired model is one constant to
    change, and the fallback keeps advisories alive if the primary is pulled.

    Returns the reply text, or None if Groq is unreachable — callers must have a
    deterministic answer ready for that case, never an empty advisory.
    """
    if not groq_client:
        return None

    for model in (GROQ_MODEL, GROQ_MODEL_FALLBACK):
        if not model:
            continue
        try:
            completion = groq_client.chat.completions.create(
                model=model,
                messages=[{"role": "user", "content": prompt}],
                temperature=temperature,
                max_tokens=max_tokens,
            )
            return completion.choices[0].message.content.strip()
        except Exception as e:
            print(f"Groq call failed on '{model}': {str(e)[:120]}")

    return None

# ════════════════════════════════════════════════════
# OPENROUTER VISION CLIENT INITIALIZATION
# ════════════════════════════════════════════════════
OPENROUTER_API_KEY   = os.environ.get("OPENROUTER_API_KEY", "")
OPENROUTER_MODEL     = "google/gemini-3.1-flash-lite-image"   # swap to any vision model on openrouter.ai
OPENROUTER_API_URL   = "https://openrouter.ai/api/v1/chat/completions"

if OPENROUTER_API_KEY:
    print(f"OpenRouter vision ready — model: {OPENROUTER_MODEL}")
    HAS_GEMINI = True
else:
    print("Warning: OPENROUTER_API_KEY not set. Run: set OPENROUTER_API_KEY=sk-or-...")
    HAS_GEMINI = False

# ════════════════════════════════════════════════════
# YOLO MODEL LOAD
# ════════════════════════════════════════════════════
# Road-damage classes this app understands. Anything the weights report outside
# this set (e.g. the 80 COCO classes in stock yolov8n.pt) is ignored.
ROAD_DAMAGE_CLASSES = {"pothole", "crack", "flood", "debris", "broken_surface"}

yolo_model = None
yolo_class_names = {}      # class_id -> name, straight from the loaded weights
yolo_has_road_classes = False
yolo_trained_classes = set()   # road-damage classes present in the loaded weights

if HAS_YOLO:
    try:
        if os.path.exists("best.pt"):
            yolo_model = YOLO("best.pt")
            print("Loaded best.pt weights.")
        else:
            yolo_model = YOLO("yolov8n.pt")
            print("Loaded yolov8n.pt fallback weights.")
    except Exception as e:
        print(f"Error loading YOLO model: {e}")
        yolo_model = None

if yolo_model is not None:
    # Don't assume class 0 is 'pothole' — different training runs order classes
    # differently (train-8: pothole first; train-10+: crack first).
    yolo_class_names = {int(k): str(v) for k, v in yolo_model.names.items()}
    # The road-damage classes these particular weights were actually trained on.
    # Detection of anything in here belongs to YOLO; the vision LLM is only
    # consulted for hazard types outside it.
    yolo_trained_classes = {
        n.lower() for n in yolo_class_names.values()
        if n.lower() in ROAD_DAMAGE_CLASSES
    }
    yolo_has_road_classes = bool(yolo_trained_classes)
    print(f"YOLO classes: {yolo_class_names}")
    if not yolo_has_road_classes:
        print("Warning: loaded YOLO weights have no road-damage classes — "
              "YOLO detection disabled. Put trained best.pt in ml/ to enable it.")

# ════════════════════════════════════════════════════
# TELEMETRY RANDOM FOREST MODEL LOAD
# ════════════════════════════════════════════════════
MODEL_PATH = "model.pkl"
METRICS_PATH = "metrics.json"
rf_model = None
rf_metrics = None

def load_rf_model():
    global rf_model, rf_metrics
    if os.path.exists(MODEL_PATH):
        try:
            with open(MODEL_PATH, "rb") as f:
                rf_model = pickle.load(f)
            print("RandomForest model loaded successfully.")
        except Exception as e:
            print(f"Error loading RandomForest model: {e}")
            rf_model = None
    if os.path.exists(METRICS_PATH):
        try:
            with open(METRICS_PATH, "r") as f:
                rf_metrics = json.load(f)
            print("RandomForest metrics loaded successfully.")
        except Exception as e:
            print(f"Error loading RandomForest metrics: {e}")
            rf_metrics = None

load_rf_model()

# ════════════════════════════════════════════════════
# SQLITE DATABASE SCHEMA & SEEDING (Hazards, Flood Indexes)
# ════════════════════════════════════════════════════
DB_PATH = "roads.db"
conn = sqlite3.connect(DB_PATH, check_same_thread=False)
cursor = conn.cursor()

# Potholes / Road Blocks DB Table
cursor.execute("""
CREATE TABLE IF NOT EXISTS potholes (
    id        INTEGER PRIMARY KEY AUTOINCREMENT,
    lat       REAL,
    lon       REAL,
    severity  TEXT,
    condition TEXT DEFAULT 'pothole',
    message   TEXT,
    image     TEXT,
    depth_cm  REAL DEFAULT 0,
    width_cm  REAL DEFAULT 0,
    volume_cm3 REAL DEFAULT 0,
    reports   INTEGER DEFAULT 1,
    timestamp INTEGER,
    expires_at INTEGER
)
""")

# Permanent maintenance log.
#
# Separate from `potholes` on purpose: that table drives the live driver map and
# its rows expire after 12h, which is right for "is this hazard there now?" but
# wrong for "what still needs repairing?". Rows here never expire and are written
# even when the upload carries no GPS, so browser uploads are still actionable.
cursor.execute("""
CREATE TABLE IF NOT EXISTS road_conditions (
    id             INTEGER PRIMARY KEY AUTOINCREMENT,
    lat            REAL,
    lon            REAL,
    condition      TEXT NOT NULL,
    severity       TEXT NOT NULL,
    severity_score REAL DEFAULT 0,
    width_cm       REAL DEFAULT 0,
    depth_cm       REAL DEFAULT 0,
    detection_count INTEGER DEFAULT 1,
    message        TEXT,
    image          TEXT,
    place          TEXT,
    source         TEXT DEFAULT 'camera',
    status         TEXT DEFAULT 'OPEN',
    detected_at    INTEGER,
    resolved_at    INTEGER
)
""")
cursor.execute("CREATE INDEX IF NOT EXISTS idx_rc_status ON road_conditions(status)")
cursor.execute("CREATE INDEX IF NOT EXISTS idx_rc_condition ON road_conditions(condition)")

# Migration for DBs created before `place` existed.
cursor.execute("PRAGMA table_info(road_conditions)")
if "place" not in {c[1] for c in cursor.fetchall()}:
    cursor.execute("ALTER TABLE road_conditions ADD COLUMN place TEXT")
conn.commit()

# Repair work orders — one row per hazard the Camera Analyser finds.
#
# `road_conditions` keeps one summary row per upload (worst hazard only), which is
# right for the backlog map but can't answer "who is fixing pothole #2?". A crew is
# assigned per defect, so each detection gets its own row here with the place it was
# found, when it was found, what it is, how bad it is, and how soon it must be fixed.
cursor.execute("""
CREATE TABLE IF NOT EXISTS repair_tasks (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    place           TEXT,
    lat             REAL,
    lon             REAL,
    detected_at     INTEGER NOT NULL,
    condition       TEXT NOT NULL,
    severity        TEXT NOT NULL,
    severity_score  REAL DEFAULT 0,
    width_cm        REAL DEFAULT 0,
    depth_cm        REAL DEFAULT 0,
    volume_litres   REAL DEFAULT 0,
    repair_timeline TEXT,
    recommendation  TEXT,
    assigned_to     TEXT,
    assigned_at     INTEGER,
    status          TEXT DEFAULT 'UNASSIGNED',
    image           TEXT
)
""")
cursor.execute("CREATE INDEX IF NOT EXISTS idx_rt_status ON repair_tasks(status)")
cursor.execute("CREATE INDEX IF NOT EXISTS idx_rt_assignee ON repair_tasks(assigned_to)")
conn.commit()

# Road conditions worth recording for repair. A clean road is not an incident,
# so anything not in this set is never written to the maintenance log.
HAZARD_CONDITIONS = {"pothole", "flood", "crack", "broken_surface", "debris"}


def reverse_geocode(lat, lon):
    """Human-readable place for a GPS fix, via OpenStreetMap Nominatim.

    Best-effort only — the maintenance log must still record the hazard if this
    is slow or unreachable, so every failure returns None rather than raising.
    """
    if lat is None or lon is None:
        return None
    try:
        resp = requests.get(
            "https://nominatim.openstreetmap.org/reverse",
            params={"lat": lat, "lon": lon, "format": "json", "zoom": 16},
            headers={"User-Agent": "AegisRoad/1.0 (road maintenance logger)"},
            timeout=6,
        )
        resp.raise_for_status()
        data = resp.json()
        addr = data.get("address", {})
        parts = [
            addr.get("road") or addr.get("neighbourhood"),
            addr.get("suburb") or addr.get("city_district"),
            addr.get("city") or addr.get("town") or addr.get("village"),
        ]
        named = [p for p in parts if p]
        return ", ".join(named) if named else data.get("display_name")
    except Exception as e:
        print(f"Reverse geocode failed: {e}")
        return None

# Satellite Elevation & Flood Vulnerability Map Table
cursor.execute("""
CREATE TABLE IF NOT EXISTS flood_vulnerability (
    id                 INTEGER PRIMARY KEY AUTOINCREMENT,
    road_name          TEXT,
    lat                REAL,
    lon                REAL,
    elevation_m        REAL,
    drainage_index     REAL, -- 0.0 (Worst) to 1.0 (Best)
    historic_floods    INTEGER,
    blockage_likelihood REAL -- 0.0 to 1.0
)
""")
conn.commit()

# Seed flood-prone coordinate locations if empty
cursor.execute("SELECT COUNT(*) FROM flood_vulnerability")
if cursor.fetchone()[0] == 0:
    seed_data = [
        ("Cubbon Underpass", 12.9745, 77.5992, 5.2, 0.12, 14, 0.90), # Low elevation, bad drainage
        ("Ulsoor Lake Ring Road", 12.9818, 77.6152, 8.5, 0.28, 5, 0.40),
        ("Silk Board Underpass Junction", 12.9172, 77.6228, 6.0, 0.15, 22, 0.95),
        ("Outer Ring Road Dip", 12.9556, 77.6402, 6.2, 0.18, 12, 0.85),
        ("Majestic Low-pass", 12.9782, 77.5695, 4.8, 0.10, 18, 0.95),
        ("High-ground Bypass", 12.9865, 77.5880, 24.5, 0.85, 0, 0.05) # Safe road
    ]
    cursor.executemany("""
        INSERT INTO flood_vulnerability 
        (road_name, lat, lon, elevation_m, drainage_index, historic_floods, blockage_likelihood)
        VALUES (?,?,?,?,?,?,?)
    """, seed_data)
    conn.commit()
    print("Database seeded with flood vulnerability and satellite history data.")

# ════════════════════════════════════════════════════
# GLOBALS & PYDANTIC MODELS
# ════════════════════════════════════════════════════
latest_location = {"lat": 12.9716, "lon": 77.5946}
latest_depth = 5.0

class TelemetryData(BaseModel):
    vibration_x: float
    vibration_y: float
    vibration_z: float
    speed: float
    wetness: float
    temperature: float
    roughness_index: float

class RouteNode(BaseModel):
    lat: float
    lng: float

class RouteCheckRequest(BaseModel):
    route: list[RouteNode]
    weather: str # "Sunny", "Rainy", "Snowy"

# ════════════════════════════════════════════════════
# HELPERS
# ════════════════════════════════════════════════════
def haversine(lat1, lon1, lat2, lon2):
    R = 6371000 # Earth radius in meters
    lat1, lon1, lat2, lon2 = map(math.radians, [lat1, lon1, lat2, lon2])
    dlat = lat2 - lat1
    dlon = lon2 - lon1
    a = math.sin(dlat/2)**2 + math.cos(lat1)*math.cos(lat2)*math.sin(dlon/2)**2
    return R * 2 * math.atan2(math.sqrt(a), math.sqrt(1-a))

def is_ahead(prev_lat, prev_lon, curr_lat, curr_lon, tgt_lat, tgt_lon):
    mv = (curr_lat - prev_lat, curr_lon - prev_lon)
    tv = (tgt_lat  - curr_lat, tgt_lon  - curr_lon)
    return mv[0]*tv[0] + mv[1]*tv[1] > 0

def severity_from_depth(depth):
    if depth > 15: return "CRITICAL"
    if depth > 8:  return "SEVERE"
    if depth > 3:  return "MEDIUM"
    return "MINOR"

def map_color(severity):
    return {
        "CRITICAL": "#ef4444", # Red
        "SEVERE":   "#f97316", # Orange
        "MEDIUM":   "#eab308", # Amber
        "MINOR":    "#10b981", # Emerald
    }.get(severity, "#10b981")

def vehicle_safety(severity):
    rules = {
        "CRITICAL": {"scooty":"danger", "car":"danger",  "truck":"caution"},
        "SEVERE":   {"scooty":"danger", "car":"caution", "truck":"caution"},
        "MEDIUM":   {"scooty":"caution","car":"safe",    "truck":"safe"},
        "MINOR":    {"scooty":"safe",   "car":"safe",    "truck":"safe"},
    }
    vs = rules.get(severity, rules["MINOR"])
    return {
        "scooty": vs["scooty"],
        "car":    vs["car"],
        "truck":  vs["truck"],
    }

def estimate_width_cm(yolo_result, mount_height_cm=150):
    if not yolo_result or len(yolo_result[0].boxes) == 0:
        return 20.0 # Default mock width
    boxes = yolo_result[0].boxes
    areas = [(b.xywh[0][2] * b.xywh[0][3]).item() for b in boxes]
    largest = boxes[areas.index(max(areas))]
    pixel_width = largest.xywh[0][2].item()
    image_width = yolo_result[0].orig_shape[1]
    fov_deg = 66.0
    fov_rad = math.radians(fov_deg)
    real_fov_cm = 2 * mount_height_cm * math.tan(fov_rad / 2)
    return round((pixel_width / image_width) * real_fov_cm, 1)

def estimate_volume_cm3(depth_cm, width_cm):
    return round(depth_cm * width_cm * width_cm, 1)

# ════════════════════════════════════════════════════
# AI ALERT GENERATION (GROQ LLM)
# ════════════════════════════════════════════════════
def generate_alert(depth, detections=1, vehicle_type="car"):
    severity = severity_from_depth(depth)
    reason = {
        "CRITICAL": "Extremely deep — risk of suspension damage and loss of control.",
        "SEVERE":   "Deep pothole affects vehicle stability significantly.",
        "MEDIUM":   "Moderate damage — caution required.",
        "MINOR":    "Road condition looks acceptable."
    }.get(severity, "Road anomaly detected.")
    
    vehicle_advice = {
        "bike":  "Reduce speed immediately. Two-wheelers risk skidding.",
        "car":   "Slow down. Avoid sudden braking.",
        "truck": "Heavy vehicle impact. Reduce speed carefully.",
    }.get(vehicle_type, "Drive carefully.")

    explanation = f"{severity}: {reason} {vehicle_advice}"

    if groq_client:
        try:
            completion = groq_client.chat.completions.create(
                model=GROQ_MODEL,
                messages=[
                    {
                        "role": "user",
                        "content": (
                            f"Road hazard detected. Type: Pothole, Depth: {depth:.1f}cm, "
                            f"Severity: {severity}, Vehicle: {vehicle_type}. "
                            f"Write a professional driver alert in under 30 words."
                        )
                    }
                ],
                temperature=0.7,
                max_tokens=60
            )
            explanation = completion.choices[0].message.content.strip()
        except Exception as e:
            print("Groq AI Error:", e)

    return {
        "severity":      severity,
        "color":         map_color(severity),
        "condition":     "pothole",
        "depth_cm":      round(depth, 1),
        "reason":        reason,
        "vehicle_type":  vehicle_type,
        "explanation":   explanation,
        "advice":        explanation,
        "safe_to_move":  "danger" if severity in ["CRITICAL","SEVERE"] else "caution",
        "vehicle_advice": vehicle_advice,
        "simple_alert":  f"{severity} pothole ahead ({depth:.1f} cm)",
    }

# ════════════════════════════════════════════════════
# HELPERS: Multi-method road hazard detectors
# ════════════════════════════════════════════════════

def image_features(img):
    """Extract measurable image properties for LLM context."""
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    h, w = img.shape[:2]
    road = gray[h // 3:, :]
    edges = cv2.Canny(road, 40, 120)
    edge_density   = float(np.sum(edges > 0)) / edges.size
    brightness_std = float(road.std())
    # Bright circular spots = water-filled potholes
    _, bright = cv2.threshold(road, 210, 255, cv2.THRESH_BINARY)
    bright_ratio = float(np.sum(bright > 0)) / bright.size
    return {
        "edge_density":   round(edge_density, 3),     # high = rough/cracked surface
        "brightness_std": round(brightness_std, 1),   # high = uneven lighting/holes
        "bright_spot_ratio": round(bright_ratio, 3),  # high = water-filled potholes
    }


def _dedup(candidates):
    """Remove overlapping bounding boxes, keep highest confidence."""
    out = []
    for c in sorted(candidates, key=lambda x: -x[4]):
        bx, by, bw, bh, conf = c
        cx, cy = bx + bw / 2, by + bh / 2
        if not any(
            abs(cx - (fx + fw / 2)) < max(bw, fw) * 0.55 and
            abs(cy - (fy + fh / 2)) < max(bh, fh) * 0.55
            for fx, fy, fw, fh, _ in out
        ):
            out.append(c)
    return out[:4]


def detect_potholes_cv(img):
    """Two-pass detector:
    Pass 1 – Hough Circles:  catches water-filled (bright-center) potholes.
    Pass 2 – Dark contours:  catches dry/shadowed potholes.
    """
    h, w = img.shape[:2]
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    roi_start = h // 4          # focus on lower 75% of frame
    roi = gray[roi_start:, :]
    roi_h, roi_w = roi.shape
    candidates = []

    # ── Pass 1: Hough Circles (bright-center / water-filled potholes) ──
    smooth = cv2.medianBlur(roi, 7)
    min_r = max(12, roi_h // 20)
    max_r = min(roi_h // 3, roi_w // 3)
    circles = cv2.HoughCircles(
        smooth, cv2.HOUGH_GRADIENT, dp=1.2, minDist=min_r * 2,
        param1=55, param2=22, minRadius=min_r, maxRadius=max_r
    )
    if circles is not None:
        for cx, cy, r in np.round(circles[0]).astype(int):
            x1 = max(0, cx - r); y1 = max(0, cy - r)
            x2 = min(roi_w, cx + r); y2 = min(roi_h, cy + r)
            inner = float(roi[y1:y2, x1:x2].mean()) if (x2 > x1 and y2 > y1) else 128
            # Outer ring for contrast check
            ox1 = max(0, cx - r - r // 2); oy1 = max(0, cy - r - r // 2)
            ox2 = min(roi_w, cx + r + r // 2); oy2 = min(roi_h, cy + r + r // 2)
            outer = float(roi[oy1:oy2, ox1:ox2].mean()) if (ox2 > ox1 and oy2 > oy1) else 128
            contrast = abs(inner - outer)
            if contrast < 18:     # not enough contrast vs surroundings
                continue
            bx = max(0, cx - r)
            by_f = max(0, cy - r) + roi_start
            bw = min(roi_w - bx, 2 * r)
            bh = min(roi_h - (cy - r), 2 * r)
            if bw > roi_w * 0.58:  # too wide → flood, not pothole
                continue
            conf = min(0.58 + contrast / 200, 0.95)
            candidates.append((bx, by_f, bw, bh, conf))

    # ── Pass 2: Dark contour detection (dry / shadowed potholes) ──
    blurred = cv2.GaussianBlur(roi, (15, 15), 0)
    _, thresh = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    k = np.ones((5, 5), np.uint8)
    thresh = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, k)
    thresh = cv2.morphologyEx(thresh, cv2.MORPH_OPEN, k)
    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    roi_area = roi_h * roi_w
    img_mean = float(gray.mean())

    for cnt in sorted(contours, key=cv2.contourArea, reverse=True)[:6]:
        area = cv2.contourArea(cnt)
        if area < roi_area * 0.003 or area > roi_area * 0.22:
            continue
        perim = cv2.arcLength(cnt, True)
        if perim == 0:
            continue
        circ = 4 * math.pi * area / (perim * perim)
        if circ < 0.18:
            continue
        bx, by, bw, bh = cv2.boundingRect(cnt)
        asp = bw / bh if bh > 0 else 1.0
        if asp < 0.30 or asp > 3.0:
            continue
        if bw > roi_w * 0.58:
            continue
        by_f = by + roi_start
        rmean = float(gray[by_f:by_f + bh, bx:bx + bw].mean()) if bh > 0 and bw > 0 else img_mean
        if rmean > img_mean * 0.84:  # not dark enough
            continue
        conf = min(0.50 + circ * 0.40, 0.92)
        candidates.append((bx, by_f, bw, bh, conf))

    return _dedup(candidates)


def detect_flood_cv(img):
    """Returns (is_flood, bbox) for large-scale water coverage.
    Water-filled potholes on a textured road are NOT floods."""
    h, w = img.shape[:2]
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    hsv  = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)

    # Sanity gate: every water cue below is really an "absence of structure" test,
    # so a blank, fogged, or synthetic frame satisfies all of them without
    # containing any water — and was being reported as a CRITICAL flood.
    # Real photographs measure ~0.15-0.32 here; blank frames sit near 0.01.
    frame_edges = cv2.Canny(gray, 40, 120)
    if float(np.sum(frame_edges > 0)) / float(gray.size) < 0.05:
        return False, {}

    roi_start = h // 4
    roi_gray = gray[roi_start:, :]
    roi_hsv  = hsv[roi_start:, :]
    roi_area = float(roi_gray.shape[0] * roi_gray.shape[1])

    # High edge density → road surface/texture visible → potholes, not flood
    edges = cv2.Canny(roi_gray, 40, 120)
    edge_density = float(np.sum(edges > 0)) / roi_area
    if edge_density > 0.065:
        return False, {}

    # Water: low saturation, relatively uniform brightness
    low_sat       = roi_hsv[:, :, 1] < 65
    low_sat_ratio = float(np.sum(low_sat)) / roi_area
    brightness_std = float(roi_gray.std())

    blurred = cv2.GaussianBlur(roi_gray, (21, 21), 0)
    _, thresh = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    k = np.ones((11, 11), np.uint8)
    thresh = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, k)
    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    for cnt in sorted(contours, key=cv2.contourArea, reverse=True)[:3]:
        area = cv2.contourArea(cnt)
        if area < roi_area * 0.22:
            continue
        perim = cv2.arcLength(cnt, True)
        if perim == 0:
            continue
        circ = 4 * math.pi * area / (perim * perim)
        if circ > 0.38:        # floods are NOT circular
            continue
        bx, by, bw, bh = cv2.boundingRect(cnt)
        if bw < w * 0.42:      # must span most of frame width
            continue
        by_f = by + roi_start
        return True, {"x": float(bx), "y": float(by_f), "w": float(bw), "h": float(bh)}

    # Uniform low-saturation = still water covering the road.
    # The lower bound matters as much as the upper one: a blank, fogged, or
    # badly overexposed frame is also uniform and desaturated, and without a
    # floor it was being reported as a CRITICAL flood. Real standing water still
    # carries ripples and reflections, so it sits above this floor.
    if low_sat_ratio > 0.52 and 14.0 < brightness_std < 32.0:
        return True, {"x": 0.0, "y": float(roi_start), "w": float(w), "h": float(h - roi_start)}

    return False, {}


_GEMINI_PROMPT = """
You are an expert road safety AI. Analyze this road image and find EVERY road hazard.

CRITICAL: You MUST return a separate entry for EACH individual pothole — even small, partial, or water-filled ones. Do NOT group multiple potholes into one box. Count carefully; this road may have 5, 10, or more potholes.

Return ONLY valid JSON (no markdown fences, no extra text):
{
  "hazard_type": "pothole" | "flood" | "crack" | "debris" | "clear",
  "overall_risk": "SAFE" | "CAUTION" | "DANGER" | "CRITICAL",
  "detections": [
    {
      "type": "pothole",
      "severity": "LOW" | "MEDIUM" | "HIGH" | "CRITICAL",
      "bbox": { "cx": 0.45, "cy": 0.60, "w": 0.18, "h": 0.14 },
      "estimated_diameter_cm": 30,
      "confidence": 0.87
    }
  ],
  "advisory": "2-sentence plain-text safety advisory for drivers. No markdown.",
  "detection_count": 8
}

Rules:
- bbox is normalized 0–1 (cx/cy = centre of box, w/h = size relative to image dimensions)
- Each pothole = one entry. Never combine multiple into a single large bbox.
- Water-filled potholes = type "pothole", NOT "flood"
- Flood = only when continuous water covers the FULL road width with no visible road texture
- Clear undamaged road = detections:[], overall_risk:"SAFE"
- Estimate diameter_cm using context: lane markings ≈ 100cm wide, car tyre ≈ 60cm
- detection_count must equal the length of the detections array
"""


def _iou_raw(a, b):
    ax1, ay1 = a["bbox"]["x"], a["bbox"]["y"]
    ax2, ay2 = ax1 + a["bbox"]["w"], ay1 + a["bbox"]["h"]
    bx1, by1 = b["bbox"]["x"], b["bbox"]["y"]
    bx2, by2 = bx1 + b["bbox"]["w"], by1 + b["bbox"]["h"]
    ix = max(0, min(ax2, bx2) - max(ax1, bx1))
    iy = max(0, min(ay2, by2) - max(ay1, by1))
    inter = ix * iy
    union = (ax2-ax1)*(ay2-ay1) + (bx2-bx1)*(by2-by1) - inter
    return inter / (union + 1e-6)


def _merge_raw_boxes(*box_lists, iou_thresh=0.40):
    """
    Merge detections from multiple sources (YOLO, Gemini, OpenCV).
    Keeps the highest-confidence box when two overlap above iou_thresh.
    Priority order: YOLO > Gemini > OpenCV (pass lists in that order).
    """
    all_boxes = []
    for boxes in box_lists:
        all_boxes.extend(boxes)
    all_boxes.sort(key=lambda b: b["confidence"], reverse=True)
    kept = []
    for box in all_boxes:
        if not any(_iou_raw(box, k) > iou_thresh for k in kept):
            kept.append(box)
    return kept


def gemini_detect(img):
    """
    Uses OpenRouter vision model to detect road hazards.
    Returns parsed dict or None on failure.
    """
    if not OPENROUTER_API_KEY:
        return None
    try:
        _, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 85])
        b64 = base64.b64encode(buf).decode("utf-8")

        payload = {
            "model": OPENROUTER_MODEL,
            "temperature": 0.1,
            "max_tokens": 3000,
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "image_url",
                            "image_url": {"url": f"data:image/jpeg;base64,{b64}"},
                        },
                        {"type": "text", "text": _GEMINI_PROMPT},
                    ],
                }
            ],
        }
        headers = {
            "Authorization": f"Bearer {OPENROUTER_API_KEY}",
            "Content-Type": "application/json",
        }
        resp = requests.post(OPENROUTER_API_URL, json=payload, headers=headers, timeout=30)
        resp.raise_for_status()
        text = resp.json()["choices"][0]["message"]["content"].strip()

        if "```" in text:
            text = text.split("```json")[-1].split("```")[0].strip()
            if not text:
                text = text.split("```")[-2].strip()
        return json.loads(text)
    except Exception as e:
        print(f"OpenRouter detection error: {e}")
        return None


def classify_road_condition(detections, overall_risk, feat=None):
    """
    Describe the road surface from the detections alone — no network, no LLM.

    The advisory used to be the only place a scan said anything about road
    condition, and it came from Groq. When Groq retired the model the call
    returned None and the response carried ai_advisory: null, so a successful
    scan reported no condition at all. Condition is core output, not a nice-to-
    have, so it is computed locally and always present; the LLM only adds
    phrasing on top.

    Returns (condition_label, summary_sentence).
    """
    hazards = [d for d in detections if d["class_name"] in HAZARD_CONDITIONS]

    if any(d["class_name"] == "flood" for d in detections):
        return "FLOODED", ("Standing water covers the carriageway. "
                           "The surface underneath cannot be assessed.")

    if not hazards:
        # No boxes is not automatically a good road — the texture metrics can
        # still say the surface is breaking up below detection threshold.
        if feat and feat.get("edge_density", 0) > 0.08:
            return "ROUGH", ("No distinct potholes found, but the surface shows "
                             "heavy cracking and an irregular texture.")
        return "GOOD", "Road surface appears intact, with no hazards detected."

    counts = {}
    for d in hazards:
        counts[d["class_name"]] = counts.get(d["class_name"], 0) + 1
    parts = ", ".join(f"{n} {c}{'s' if n > 1 else ''}" for c, n in sorted(counts.items()))

    worst = max(hazards, key=lambda d: d["severity_score"])
    label = {
        "CRITICAL": "SEVERELY DAMAGED",
        "DANGER":   "DAMAGED",
        "CAUTION":  "FAIR",
        "SAFE":     "GOOD",
    }.get(overall_risk, "DAMAGED")

    summary = (f"Surface carries {parts}. Worst is a {worst['width_cm']}cm-wide "
               f"{worst['class_name']} rated {worst['severity']}.")
    return label, summary


def groq_advisory(detections, overall_risk, feat=None):
    """Groq LLM advisory — uses image features when detections are empty."""
    if not groq_client:
        return None
    try:
        classes = {d["class_name"] for d in detections}
        if "flood" in classes:
            prompt = (
                "A road camera detected severe flooding covering the road surface. "
                "Overall risk: CRITICAL. "
                "Write a 2-sentence safety advisory for drivers. No markdown."
            )
        elif detections:
            summary = "; ".join(
                f"Pothole #{d['id']}: {d['width_cm']}cm wide, {d['depth_cm']}cm deep, severity={d['severity']}"
                for d in detections
            )
            prompt = (
                f"Road inspection: {len(detections)} pothole(s) found. Details: {summary}. "
                f"Overall risk: {overall_risk}. "
                "Write a specific 2-sentence safety advisory for drivers. No markdown."
            )
        elif feat:
            # No detections but image features suggest possible hazard
            edge_note = "high edge density suggesting cracked/damaged surface" if feat["edge_density"] > 0.08 else "low edge density"
            bright_note = "bright circular spots suggesting water-filled potholes" if feat["bright_spot_ratio"] > 0.04 else "no bright anomalies"
            std_note = f"brightness variation={feat['brightness_std']:.0f}"
            prompt = (
                f"Road camera scan: {edge_note}, {bright_note}, {std_note}. "
                "Based on these image metrics, write a 1-sentence road condition advisory for drivers. No markdown."
            )
        else:
            prompt = "Road camera scan shows a clear, smooth road surface with no hazards detected. Write a 1-sentence all-clear advisory. No markdown."

        return groq_chat(prompt, max_tokens=90, temperature=0.5)
    except Exception as e:
        print(f"Groq advisory error: {e}")
        return None


# ════════════════════════════════════════════════════
# ENDPOINT: Camera Analyser image detection
# ════════════════════════════════════════════════════
@app.post("/detect-image")
async def detect_image(
    file: UploadFile = File(...),
    lat: float = Form(None),
    lon: float = Form(None),
):
    start_ms = time.time() * 1000

    contents = await file.read()
    np_arr = np.frombuffer(contents, np.uint8)
    img = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)

    if img is None:
        raise HTTPException(status_code=400, detail="Invalid image file")

    img_h, img_w = img.shape[:2]
    advisory    = None

    # ── Run all three detectors concurrently ──
    # Gemini takes ~5–15s (network); OpenCV is instant; YOLO is <1s.
    # Fire Gemini + OpenCV in parallel so they don't add serially.
    def _run_yolo():
        boxes = []
        if not yolo_model:
            return boxes
        if not yolo_has_road_classes:
            return boxes          # stock COCO weights — nothing useful to report
        try:
            results = yolo_model(img, conf=0.25, verbose=False)
            for box in results[0].boxes:
                class_id = int(box.cls[0])
                name = yolo_class_names.get(class_id, "").lower()
                # Report the class the model actually predicted. Previously this
                # was hardcoded to "pothole", so a crack was logged as a pothole.
                if name not in ROAD_DAMAGE_CLASSES:
                    continue
                x_c, y_c, bw, bh = box.xywh[0].tolist()
                boxes.append({
                    "bbox": {"x": x_c - bw/2, "y": y_c - bh/2, "w": bw, "h": bh},
                    "confidence": float(box.conf[0]),
                    "pixel_w": bw,
                    "class_name": name,
                    "gemini_severity": None,
                    "gemini_diameter": None,
                })
        except Exception as e:
            print(f"YOLO error: {e}")
        return boxes

    def _run_cv():
        boxes = []
        for bx, by, bw, bh, conf in detect_potholes_cv(img):
            boxes.append({
                "bbox": {"x": float(bx), "y": float(by), "w": float(bw), "h": float(bh)},
                "confidence": conf,
                "pixel_w": float(bw),
                "class_name": "pothole",
                "gemini_severity": None,
                "gemini_diameter": None,
            })
        return boxes

    # Depth Anything runs on the whole frame once, independent of the boxes, so
    # it joins the same fan-out instead of waiting for detection to finish.
    def _run_depth():
        if not HAS_DEPTH or depth_estimator is None:
            return None
        return depth_estimator.depth_map_cm(img, mount_h_cm=MOUNT_H_CM)

    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
        f_yolo   = ex.submit(_run_yolo)
        f_gemini = ex.submit(gemini_detect, img)
        f_cv     = ex.submit(_run_cv)
        f_depth  = ex.submit(_run_depth)
        yolo_boxes   = f_yolo.result()
        gemini_data  = f_gemini.result()
        cv_boxes     = f_cv.result()
        depth_map    = f_depth.result()

    # Convert Gemini detections to raw_box format
    gemini_boxes = []
    if gemini_data:
        advisory = gemini_data.get("advisory")
        for det in gemini_data.get("detections", []):
            bx = det.get("bbox", {})
            cx = float(bx.get("cx", 0.5))
            cy = float(bx.get("cy", 0.6))
            bw = float(bx.get("w",  0.2))
            bh = float(bx.get("h",  0.15))
            px = bw * img_w
            gemini_boxes.append({
                "bbox": {
                    "x": (cx - bw/2) * img_w,
                    "y": (cy - bh/2) * img_h,
                    "w": px, "h": bh * img_h,
                },
                "confidence": float(det.get("confidence", 0.80)),
                "pixel_w": px,
                "class_name": det.get("type", "pothole"),
                "gemini_severity": det.get("severity"),
                "gemini_diameter": det.get("estimated_diameter_cm"),
            })

    # Restrict Gemini to the classes YOLO was never trained on. A VLM regresses
    # box coordinates poorly and its detection count drifts between runs, so a
    # non-overlapping Gemini "pothole" used to enter the results as a real one
    # even though best.pt — trained for exactly that class — did not see it.
    # Flood and debris have no trained detector, so there Gemini is all we have.
    gemini_novel = [
        b for b in gemini_boxes
        if b["class_name"].lower() not in yolo_trained_classes
    ]
    if yolo_trained_classes and len(gemini_novel) < len(gemini_boxes):
        print(f"Gemini: dropped {len(gemini_boxes) - len(gemini_novel)} box(es) "
              f"in YOLO-trained classes {sorted(yolo_trained_classes)}.")

    # Merge: YOLO (highest trust) > Gemini > OpenCV; deduplicate overlapping boxes
    # Pass in priority order so higher-confidence YOLO boxes suppress duplicates
    raw_boxes = _merge_raw_boxes(yolo_boxes, gemini_novel, cv_boxes, iou_thresh=0.25)

    print(f"Detection counts — YOLO:{len(yolo_boxes)} Gemini:{len(gemini_novel)} CV:{len(cv_boxes)} Merged:{len(raw_boxes)}")

    # ── Flood check — runs unconditionally ──
    # This used to run only when nothing else was detected, which was backwards:
    # ripples and reflections on standing water fool the OpenCV blob detector into
    # reporting "potholes", so the flood check was skipped on exactly the images
    # that needed it most. A flooded road is the finding — once flood is confirmed
    # it overrides those phantom boxes instead of competing with them.
    full_frame_bbox = {"x": 0.0, "y": float(img_h // 4), "w": float(img_w), "h": float(img_h * 3 // 4)}

    is_flood, flood_bbox = False, {}
    if any(b["class_name"] == "flood" for b in yolo_boxes + gemini_boxes):
        is_flood, flood_bbox = True, full_frame_bbox          # trusted detector said flood
    elif gemini_data and gemini_data.get("hazard_type") == "flood":
        is_flood, flood_bbox = True, full_frame_bbox
    else:
        is_flood, flood_bbox = detect_flood_cv(img)

    if is_flood and raw_boxes:
        print(f"Flood detected — suppressing {len(raw_boxes)} phantom box(es) from water texture.")

    # ── 5. Build structured detections list ──
    SEV_TIMELINE = {
        "CRITICAL": ("Emergency intervention needed immediately.", "Within 24 hours"),
        "HIGH":     ("Urgent repair required.", "Within 1 week"),
        "MEDIUM":   ("Schedule repair in next maintenance cycle.", "2–4 weeks"),
        "LOW":      ("Monitor and schedule routine maintenance.", "Within 3 months"),
    }
    mount_h_cm = MOUNT_H_CM
    fov_cm     = 2 * mount_h_cm * math.tan(math.radians(CAM_FOV_DEG) / 2)

    if is_flood:
        detections   = [{
            "id": 1, "class_name": "flood", "confidence": 0.88,
            "bbox": flood_bbox, "width_cm": 0, "length_cm": 0, "depth_cm": 0,
            "depth_source": "n/a", "size_source": "n/a", "volume_litres": 0,
            "severity": "CRITICAL", "severity_score": 95.0,
            "recommendation": "Do NOT drive through. Turn back — flooded roads can sweep away vehicles.",
            "repair_timeline": "Road closed until water recedes",
        }]
        overall_risk = "CRITICAL"
    else:
        detections = []
        for i, rd in enumerate(raw_boxes):
            # Size. Preferred path is pinhole against the MEASURED distance to
            # the box; the old fixed-span formula assumed the road sat at the
            # camera mount height, which made every pothole in a normal road
            # photo come out the same implausible 5-8cm. Gemini's
            # estimated_diameter_cm used to override all of this, which let an
            # LLM's eyeball beat an actual computation — it is now last resort.
            sized = None
            if (depth_map is not None and depth_estimator is not None
                    and depth_estimator.SIZE_FROM_DEPTH):
                sized = depth_estimator.metric_size_cm(
                    depth_map, rd["bbox"], img_w, img_h,
                    fov_deg=CAM_FOV_DEG, mount_h_cm=mount_h_cm,
                )

            if sized is not None:
                width_cm, length_cm = sized
                size_source = depth_estimator.backend_name()
            else:
                width_cm  = round((rd["pixel_w"] / img_w) * fov_cm, 1)
                length_cm = round((rd["bbox"]["h"] / img_w) * fov_cm, 1)
                size_source = "fixed-span-fallback"
                if width_cm <= 0 and rd["gemini_diameter"]:
                    width_cm = float(rd["gemini_diameter"])

            # Depth Anything V2 measures the depression against the surrounding
            # road plane. Everything before this reported width * 0.35, so depth
            # carried no information width didn't already have.
            measured_depth = None
            if depth_map is not None and depth_estimator is not None:
                measured_depth = depth_estimator.measure_depression(
                    depth_map, rd["bbox"], img_w, img_h, mount_h_cm=mount_h_cm
                )

            if measured_depth is not None:
                depth_cm     = measured_depth
                depth_source = depth_estimator.backend_name()
            else:
                # No depth model, or the plane fit was not trustworthy for this
                # box. Fall back to the original heuristic and say so.
                depth_cm     = round(width_cm * 0.35, 1)
                depth_source = "width-ratio-fallback"

            r_cm     = width_cm / 2
            vol_l    = round(math.pi * r_cm * r_cm * depth_cm / 1000, 2)

            # Use Gemini's severity label when available
            if rd["gemini_severity"] in SEV_TIMELINE:
                sev = rd["gemini_severity"]
                rec, tl = SEV_TIMELINE[sev]
                score = {"CRITICAL": 90, "HIGH": 70, "MEDIUM": 45, "LOW": 20}[sev]
            elif depth_cm > 15:
                sev, score, rec, tl = "CRITICAL", min(85 + (depth_cm-15)*1.5, 100), *SEV_TIMELINE["CRITICAL"]
            elif depth_cm > 8:
                sev, score, rec, tl = "HIGH", 60 + (depth_cm-8)*3.5, *SEV_TIMELINE["HIGH"]
            elif depth_cm > 3:
                sev, score, rec, tl = "MEDIUM", 30 + (depth_cm-3)*6, *SEV_TIMELINE["MEDIUM"]
            else:
                sev, score, rec, tl = "LOW", depth_cm*10, *SEV_TIMELINE["LOW"]

            detections.append({
                "id": i + 1,
                "class_name": rd.get("class_name", "pothole"),
                "confidence": round(rd["confidence"], 3),
                "bbox": rd["bbox"],
                "width_cm": width_cm,
                "length_cm": length_cm,
                "depth_cm": depth_cm,
                # Which estimator produced these figures, so a reading is always
                # traceable to its method rather than looking equally authoritative.
                "depth_source": depth_source,
                "size_source": size_source,
                "volume_litres": vol_l,
                "severity": sev,
                "severity_score": round(float(score), 1),
                "recommendation": rec,
                "repair_timeline": tl,
            })

        sevs = {d["severity"] for d in detections}
        if "CRITICAL" in sevs:   overall_risk = "CRITICAL"
        elif "HIGH" in sevs:     overall_risk = "DANGER"
        elif "MEDIUM" in sevs:   overall_risk = "CAUTION"
        else:                    overall_risk = "SAFE"

    inference_ms = round((time.time() * 1000) - start_ms, 1)

    # ── 6. Road condition + advisory ──
    # Condition is computed locally first so it is present on every scan, even
    # with no API keys and no network. The LLM advisory is phrasing layered on
    # top; when it is unavailable the deterministic summary stands in for it,
    # rather than the response carrying a null advisory as it did before.
    feat = image_features(img)
    road_condition, condition_summary = classify_road_condition(
        detections, overall_risk, feat
    )

    if not advisory:
        advisory = groq_advisory(detections, overall_risk, feat)
    if not advisory:
        advisory = condition_summary

    # ── 5. Persist ──
    # Maintenance log first: it records every bad road condition (flood, pothole,
    # crack, broken surface) whether or not the upload carried GPS, so nothing
    # actionable is silently dropped.
    # A clean road is not an incident — nothing is written for it. Only genuine
    # hazards (pothole, flood, broken surface, crack, debris) reach the log.
    hazards = [d for d in detections if d["class_name"] in HAZARD_CONDITIONS]
    log_image = None
    if hazards:
        worst_any = max(hazards, key=lambda d: d["severity_score"])
        log_image = f"detect_{int(time.time())}.jpg"
        cv2.imwrite(os.path.join("ESP32_images", log_image), img)
        # One geocode lookup per upload — it's a network round trip, and every
        # hazard in this frame shares the same location.
        place      = reverse_geocode(lat, lon)
        detected_at = int(time.time())
        cursor.execute(
            """INSERT INTO road_conditions
               (lat, lon, condition, severity, severity_score, width_cm, depth_cm,
                detection_count, message, image, place, source, status, detected_at)
               VALUES (?,?,?,?,?,?,?,?,?,?,?,?,'OPEN',?)""",
            (lat, lon, worst_any["class_name"], worst_any["severity"],
             worst_any["severity_score"], worst_any["width_cm"], worst_any["depth_cm"],
             len(hazards),
             f"{len(hazards)} {worst_any['class_name']}(s). {worst_any['recommendation']}",
             f"images/{log_image}", place, "camera", detected_at)
        )

        # One work order per hazard, so each can be assigned to a different person.
        # The id goes back to the browser as `task_id` — that's what the Assign
        # button on each detection card posts to.
        for d in hazards:
            cursor.execute(
                """INSERT INTO repair_tasks
                   (place, lat, lon, detected_at, condition, severity, severity_score,
                    width_cm, depth_cm, volume_litres, repair_timeline, recommendation,
                    status, image)
                   VALUES (?,?,?,?,?,?,?,?,?,?,?,?,'UNASSIGNED',?)""",
                (place, lat, lon, detected_at, d["class_name"], d["severity"],
                 d["severity_score"], d["width_cm"], d["depth_cm"], d["volume_litres"],
                 d["repair_timeline"], d["recommendation"], f"images/{log_image}")
            )
            d["task_id"] = cursor.lastrowid
            d["place"]   = place
        conn.commit()
    else:
        print("Road looks clear — nothing written to the maintenance log.")

    # Live driver map — needs GPS to be placeable, and expires after 12h.
    if lat is not None and lon is not None and hazards:
        worst = max(hazards, key=lambda d: d["severity_score"])
        cond = worst["class_name"]
        db_sev = {"CRITICAL": "CRITICAL", "HIGH": "SEVERE", "MEDIUM": "MEDIUM", "LOW": "MINOR"}.get(worst["severity"], "MINOR")
        image_name = log_image

        cursor.execute(
            "SELECT id, reports FROM potholes WHERE ABS(lat-?) < 0.0003 AND ABS(lon-?) < 0.0003",
            (lat, lon)
        )
        existing = cursor.fetchone()
        msg = f"Camera detection: {len(hazards)} {cond}(s). {worst['recommendation']}"
        if existing:
            cursor.execute(
                "UPDATE potholes SET reports=?, severity=?, condition=?, message=?, depth_cm=?, width_cm=?, timestamp=?, expires_at=? WHERE id=?",
                (existing[1] + 1, db_sev, cond, msg, worst["depth_cm"], worst["width_cm"],
                 int(time.time()), int(time.time()) + 12 * 3600, existing[0])
            )
        else:
            cursor.execute(
                """INSERT INTO potholes (lat, lon, severity, condition, message, image,
                   depth_cm, width_cm, volume_cm3, reports, timestamp, expires_at)
                   VALUES (?,?,?,?,?,?,?,?,?,?,?,?)""",
                (lat, lon, db_sev, cond, msg, f"images/{image_name}",
                 worst["depth_cm"], worst["width_cm"], worst["volume_litres"] * 1000,
                 1, int(time.time()), int(time.time()) + 12 * 3600)
            )
        conn.commit()

    return {
        "success": True,
        "total_detections": len(detections),
        "detections": detections,
        "overall_risk": overall_risk,
        # Always present, computed without any API call.
        "road_condition": road_condition,
        "condition_summary": condition_summary,
        "inference_time_ms": inference_ms,
        "ai_advisory": advisory,
        # Which estimator produced the depth figures in this response. "disabled"
        # or "unavailable" means every depth_cm is the width-ratio fallback.
        "depth_backend": depth_estimator.backend_name() if depth_estimator else "unavailable",
        "timestamp": datetime.now().isoformat(),
    }


# ════════════════════════════════════════════════════
# ENDPOINTS: ESP32 CORRELATION & UPLOADS
# ════════════════════════════════════════════════════
@app.post("/upload")
async def upload_image(request: Request):
    global latest_location, latest_depth
    contents = await request.body()
    if not contents:
        return JSONResponse({"error": "empty body"}, status_code=400)

    # Decode raw bytes (ESP32 Raw JPG stream)
    np_arr = np.frombuffer(contents, np.uint8)
    img = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)

    if img is None:
        return JSONResponse({"error": "invalid image bytes"}, status_code=400)

    detections = 0
    width_cm = 25.0 # Default mock
    annotated = img.copy()

    # YOLO inference
    if yolo_model:
        try:
            results = yolo_model(img)
            annotated = results[0].plot()
            detections = len(results[0].boxes)
            width_cm = estimate_width_cm(results)
        except Exception as e:
            print(f"YOLO inference error: {e}")

    depth = latest_depth
    lat = latest_location["lat"]
    lon = latest_location["lon"]

    # Calculate metrics
    volume_cm3 = estimate_volume_cm3(depth, width_cm)
    alert = generate_alert(depth, detections, vehicle_type="bike")
    severity = alert["severity"]

    # Save Output annotated Image
    image_name = f"out_{int(time.time())}.jpg"
    image_path = os.path.join("ESP32_images", image_name)
    cv2.imwrite(image_path, annotated)
    print(f"Inference output saved to: {image_path}")

    # Check for close reports (duplicate suppression)
    cursor.execute("""
        SELECT id, reports FROM potholes
        WHERE ABS(lat - ?) < 0.0003 AND ABS(lon - ?) < 0.0003
    """, (lat, lon))
    existing = cursor.fetchone()

    if existing:
        cursor.execute("""
            UPDATE potholes
            SET reports=?, severity=?, message=?, image=?,
                depth_cm=?, timestamp=?, expires_at=?
            WHERE id=?
        """, (
            existing[1] + 1, severity,
            alert["explanation"],
            f"images/{image_name}",
            depth,
            int(time.time()),
            int(time.time()) + 6 * 3600,
            existing[0]
        ))
    else:
        cursor.execute("""
            INSERT INTO potholes
            (lat, lon, severity, condition, message, image, depth_cm, width_cm, volume_cm3, reports, timestamp, expires_at)
            VALUES (?,?,?,?,?,?,?,?,?,?,?,?)
        """, (
            lat, lon, severity, "pothole",
            alert["explanation"],
            f"images/{image_name}",
            depth, width_cm, volume_cm3, 1,
            int(time.time()),
            int(time.time()) + 6 * 3600
        ))
    conn.commit()

    return {"status": "ok", "alert": alert, "width_cm": width_cm, "volume_cm3": volume_cm3}

@app.post("/report")
async def report(
    photo: UploadFile = File(...),
    lat: float = Form(...),
    lng: float = Form(...),
    depth_cm: float = Form(...),
    sensor_severity: str = Form(...),
    source: str = Form(...),
    condition: str = Form("pothole")
):
    cond = condition.strip().lower()
    if cond not in HAZARD_CONDITIONS:
        raise HTTPException(
            status_code=400,
            detail=f"Unknown condition '{condition}'. Expected one of: {sorted(HAZARD_CONDITIONS)}."
        )

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    image_name = f"report_{timestamp}.jpg"
    image_path = os.path.join("ESP32_images", image_name)

    contents = await photo.read()
    with open(image_path, "wb") as f:
        f.write(contents)

    severity = sensor_severity.upper()
    color = map_color(severity)
    msg = f"Manual report via {source}. Depth: {depth_cm}cm."
    now = int(time.time())
    place = reverse_geocode(lat, lng)

    # Live driver map (expires in 12h)
    cursor.execute("""
        INSERT INTO potholes
        (lat, lon, severity, condition, message, image, depth_cm, reports, timestamp, expires_at)
        VALUES (?,?,?,?,?,?,?,?,?,?)
    """, (lat, lng, severity, cond, msg, f"images/{image_name}", depth_cm, 1, now, now + 12 * 3600))

    # Maintenance log (permanent) — manual reports need repairing just as much
    # as detected ones, so they belong in the same backlog.
    severity_score = {"CRITICAL": 95.0, "SEVERE": 75.0, "HIGH": 70.0,
                      "MEDIUM": 45.0, "MINOR": 20.0, "LOW": 20.0}.get(severity, 45.0)
    cursor.execute("""
        INSERT INTO road_conditions
        (lat, lon, condition, severity, severity_score, width_cm, depth_cm,
         detection_count, message, image, place, source, status, detected_at)
        VALUES (?,?,?,?,?,?,?,?,?,?,?,?,'OPEN',?)
    """, (lat, lng, cond, severity, severity_score, 0, depth_cm, 1,
          msg, f"images/{image_name}", place, source, now))
    conn.commit()

    return {
        "status": "success",
        "image": f"images/{image_name}",
        "condition": cond,
        "severity": severity,
        "place": place,
        "color": color
    }

# ════════════════════════════════════════════════════
# ENDPOINT: Fetch conditions for Maps Dashboard
# ════════════════════════════════════════════════════
@app.get("/conditions")
def get_conditions():
    now = int(time.time())
    cursor.execute("""
        SELECT id, lat, lon, severity, condition, message, image,
               depth_cm, reports, timestamp
        FROM potholes
        WHERE expires_at > ? OR expires_at IS NULL
        ORDER BY timestamp DESC
    """, (now,))
    rows = cursor.fetchall()

    return [
        {
            "id":             r[0],
            "lat":            r[1],
            "lng":            r[2],
            "lon":            r[2],
            "severity":       r[3],
            "condition":      r[4] or "pothole",
            "description":    r[5],
            "photo_url":      f"http://127.0.0.1:8000/images/{os.path.basename(r[6])}" if r[6] else None,
            "image":          f"http://127.0.0.1:8000/{r[6]}" if r[6] else None,
            "depth_cm":       r[7],
            "reports":        r[8],
            "created_at":     time.strftime('%Y-%m-%dT%H:%M:%S', time.localtime(r[9])),
            "color":          map_color(r[3]),
            "vehicle_safety": vehicle_safety(r[3]),
        }
        for r in rows
    ]

@app.get("/data")
def get_data():
    return get_conditions()

@app.get("/stats")
def stats():
    cursor.execute("SELECT severity, COUNT(*) FROM potholes GROUP BY severity")
    return {r[0]: r[1] for r in cursor.fetchall()}

@app.post("/conditions/{id}/upvote")
def upvote_pothole(id: int):
    cursor.execute("UPDATE potholes SET reports = reports + 1, expires_at = ? WHERE id = ?", (int(time.time()) + 12 * 3600, id))
    conn.commit()
    return {"status": "success"}

@app.post("/conditions/{id}/clear")
def clear_pothole(id: int):
    cursor.execute("SELECT reports FROM potholes WHERE id = ?", (id,))
    row = cursor.fetchone()
    if row:
        reports = row[0]
        if reports <= 1:
            # Expire immediately
            cursor.execute("UPDATE potholes SET expires_at = ? WHERE id = ?", (int(time.time()) - 1, id))
        else:
            cursor.execute("UPDATE potholes SET reports = reports - 1 WHERE id = ?", (id,))
        conn.commit()
    return {"status": "success"}

# ════════════════════════════════════════════════════
# ENDPOINT: Google Maps Route Hazard Checker & AI Planner
# ════════════════════════════════════════════════════
@app.post("/route-check")
async def check_route_hazards(req: RouteCheckRequest):
    weather = req.weather
    nodes = req.route
    
    if len(nodes) < 2:
        return {"hazards": [], "summary": "Route too short to evaluate.", "groq_advice": ""}
        
    potholes_found = []
    floods_found = []
    
    # 1. Check for potholes close to route nodes
    cursor.execute("SELECT id, lat, lon, severity, condition, message, depth_cm FROM potholes")
    potholes_db = cursor.fetchall()
    
    # Simple proximity check: for each pothole, see if it is within 60 meters of any route node
    checked_potholes = set()
    for p_id, p_lat, p_lon, p_sev, p_cond, p_msg, p_depth in potholes_db:
        for node in nodes:
            dist = haversine(node.lat, node.lng, p_lat, p_lon)
            if dist < 60 and p_id not in checked_potholes:
                checked_potholes.add(p_id)
                potholes_found.append({
                    "id": p_id,
                    "lat": p_lat,
                    "lng": p_lon,
                    "type": "pothole",
                    "severity": p_sev,
                    "depth_cm": p_depth,
                    "color": map_color(p_sev),
                    "description": p_msg
                })
                break

    # 2. Check for Flood Vulnerable segments (Satellite elevation checks)
    cursor.execute("SELECT road_name, lat, lon, elevation_m, drainage_index, historic_floods, blockage_likelihood FROM flood_vulnerability")
    flood_db = cursor.fetchall()
    
    for name, f_lat, f_lon, elev, drainage, hist, blockage in flood_db:
        for node in nodes:
            dist = haversine(node.lat, node.lng, f_lat, f_lon)
            if dist < 120: # Wider range for corridors
                # Evaluate active flooding risk based on weather
                is_active_flood = False
                color = "#10b981" # Green
                risk_level = "Low"
                description = f"Elevation: {elev}m, Drainage Index: {drainage*100:.0f}%. Dry and clear."
                
                if weather == "Rainy" and drainage < 0.3:
                    is_active_flood = True
                    color = "#ef4444" # Critical
                    risk_level = "Critical"
                    description = f"SATELLITE WARNING: Active flooding predicted! Elevation: {elev}m, Drainage: {drainage*100:.0f}%. Historic floods count: {hist} times. Likely blocked."
                elif weather == "Rainy" and drainage < 0.6:
                    is_active_flood = True
                    color = "#f97316" # Severe
                    risk_level = "High"
                    description = f"SATELLITE WARNING: High flooding risk under rain! Elevation: {elev}m, Drainage: {drainage*100:.0f}%. Potential waterlogging."
                elif weather == "Snowy":
                    is_active_flood = True
                    color = "#ef4444"
                    risk_level = "Critical"
                    description = f"SATELLITE WARNING: Ice accumulation and freezing risk. Blockage risk: {blockage*100:.0f}%."

                floods_found.append({
                    "road_name": name,
                    "lat": f_lat,
                    "lng": f_lon,
                    "type": "flood" if is_active_flood else "susceptibility",
                    "elevation_m": elev,
                    "drainage_index": drainage,
                    "historic_floods": hist,
                    "blockage_likelihood": blockage,
                    "color": color,
                    "risk_level": risk_level,
                    "description": description,
                    "is_active": is_active_flood
                })
                break

    # 3. Request Customized Groq AI Alert summary
    active_hazards = potholes_found + [f for f in floods_found if f["is_active"]]
    num_potholes = len(potholes_found)
    num_floods = len([f for f in floods_found if f["is_active"]])
    
    summary_text = f"Route analysis: Found {num_potholes} potholes and {num_floods} active flooding hazards under current {weather} weather."
    
    ai_advice = "Normal driving conditions apply. Maintain standard distance."
    if num_potholes > 0 or num_floods > 0 or weather != "Sunny":
        ai_advice = (
            f"Caution: Path contains {num_potholes} potholes. "
            f"Weather is {weather}. High water accumulation potential detected at low-lying regions. "
            f"Drive slowly and maintain traction control."
        )
        
        if groq_client:
            try:
                prompt_details = (
                    f"A driver planned a route in Bangalore. Current weather is {weather}.\n"
                    f"Route contains: {num_potholes} potholes (depths: {[p['depth_cm'] for p in potholes_found]})\n"
                    f"Satellite history checks show {num_floods} flood zones are active.\n"
                    f"Vulnerability data: {[f['road_name'] + ' drainage=' + str(f['drainage_index']) for f in floods_found]}\n"
                    f"Draft a customized, highly specific hazard advisory for the driver dashboard. "
                    f"Be direct, tell them which regions are flooded/blocked, and keep it under 50 words."
                )
                completion = groq_client.chat.completions.create(
                    model=GROQ_MODEL,
                    messages=[{"role": "user", "content": prompt_details}],
                    temperature=0.6,
                    max_tokens=100
                )
                ai_advice = completion.choices[0].message.content.strip()
            except Exception as e:
                print("Groq Route Advice Error:", e)

    return {
        "potholes": potholes_found,
        "flood_segments": floods_found,
        "summary": summary_text,
        "groq_advice": ai_advice
    }

# ════════════════════════════════════════════════════
# AI ASSISTANT CHAT BOT (GROQ LLM)
# ════════════════════════════════════════════════════
@app.post("/chat")
async def chat(request: Request):
    body = await request.json()
    question = body.get("question", "")

    # Fetch recent database markers to give the bot local context
    cursor.execute("SELECT severity, condition, message, depth_cm FROM potholes ORDER BY timestamp DESC LIMIT 5")
    recent = cursor.fetchall()
    context = "\n".join([f"- {r[1]} ({r[0]}, Depth: {r[3]}cm): {r[2]}" for r in recent]) or "No recent reports."

    answer = f"I see you asked: '{question}'. Groq client is currently operating in offline fallback. No anomalies detected nearby."
    
    if groq_client:
        try:
            response = groq_client.chat.completions.create(
                model=GROQ_MODEL,
                messages=[
                    {
                        "role": "system",
                        "content": (
                            "You are AegisRoad AI, a road safety navigator. "
                            "Answer questions about potholes, floods, and road hazards concisely. "
                            f"Current local road conditions:\n{context}"
                        )
                    },
                    {"role": "user", "content": question}
                ],
                temperature=0.5,
                max_tokens=150
            )
            answer = response.choices[0].message.content.strip()
        except Exception as e:
            print("Groq Chat Error:", e)
            answer = f"AI chat failed to respond: {e}"
            
    return {"answer": answer}

# ════════════════════════════════════════════════════
# ENDPOINT: Mobile / Vehicle Telemetry triggers
# ════════════════════════════════════════════════════
@app.get("/check")
def check_danger(
    lat:      float = Query(...),
    lon:      float = Query(...),
    prev_lat: float = Query(...),
    prev_lon: float = Query(...)
):
    cursor.execute("""
        SELECT lat, lon, severity, image, timestamp, message
        FROM potholes
    """)
    rows = cursor.fetchall()
    alerts = []
    now = time.time()

    for r in rows:
        p_lat, p_lon, severity, image, ts, message = r
        if now - ts > 7 * 24 * 3600: continue # Skip old reports
        dist = haversine(lat, lon, p_lat, p_lon)
        if dist > 100: continue # within 100m
        if not is_ahead(prev_lat, prev_lon, lat, lon, p_lat, p_lon): continue
        if severity not in ["SEVERE", "CRITICAL"]: continue
        
        alerts.append({
            "severity": severity,
            "distance": int(dist),
            "image":    f"/{image}" if image else None,
            "message":  message or f"{severity} pothole ahead"
        })

    if alerts:
        alerts.sort(key=lambda x: x["distance"])
        return {"alert": "⚠ Dangerous road ahead", "details": alerts}
    return {"alert": None}

@app.get("/set-location")
def set_location(lat: float, lon: float):
    global latest_location
    latest_location = {"lat": lat, "lon": lon}
    return {"status": "ok", "location": latest_location}

@app.get("/set-depth")
def set_depth(depth: float):
    global latest_depth
    latest_depth = depth
    return {"status": "ok", "depth": depth}

# ════════════════════════════════════════════════════
# CLASSIFIER / RANDOM FOREST BACKEND MERGE
# ════════════════════════════════════════════════════
@app.post("/predict")
def predict_telemetry(data: TelemetryData):
    global rf_model
    if rf_model is None:
        load_rf_model()
    if rf_model is None:
        raise HTTPException(status_code=503, detail="RF Model not loaded. Train it first.")
        
    features = [[
        data.vibration_x,
        data.vibration_y,
        data.vibration_z,
        data.speed,
        data.wetness,
        data.temperature,
        data.roughness_index
    ]]
    
    try:
        prediction = rf_model.predict(features)[0]
        probabilities = rf_model.predict_proba(features)[0]
        classes_list = list(rf_model.classes_)
        prob_dict = {cls: float(prob) for cls, prob in zip(classes_list, probabilities)}
        
        # Freezing rain overrides to Ice/Snow
        if data.temperature <= 0.0 and data.wetness >= 75.0 and prediction != "Icy / Snow":
            prediction = "Icy / Snow"
            prob_dict = {cls: 0.0 for cls in classes_list}
            prob_dict["Icy / Snow"] = 1.0
            
        # Match colors to frontend severity indicator
        severity_map = {
            "Smooth (Dry)":   {"level": "Low",      "color": "#10b981", "bg_color": "rgba(16, 185, 129, 0.15)", "explanation": "Optimal driving conditions. Road is dry and smooth. Maintain normal cruising speeds."},
            "Smooth (Wet)":   {"level": "Moderate", "color": "#eab308", "bg_color": "rgba(234, 179, 8, 0.15)", "explanation": "Wet pavement detected. Hydroplaning risk is elevated. Increase following distance by 2x."},
            "Rough / Gravel": {"level": "Moderate", "color": "#f97316", "bg_color": "rgba(249, 115, 22, 0.15)", "explanation": "Rough gravel path detected. High friction variance. Limit speeds below 50 km/h."},
            "Potholes":       {"level": "High",     "color": "#ef4444", "bg_color": "rgba(239, 68, 68, 0.15)",  "explanation": "Severe vertical telemetry spikes indicating road potholes. Reduce speed instantly."},
            "Icy / Snow":     {"level": "Critical", "color": "#b91c1c", "bg_color": "rgba(185, 28, 28, 0.15)",  "explanation": "Freezing conditions and high wetness. Severe icing hazard. Slow down below 30 km/h."}
        }
        
        return {
            "prediction": prediction,
            "probabilities": prob_dict,
            "severity": severity_map.get(prediction, {"level": "Unknown", "color": "#6b7280", "bg_color": "rgba(107, 114, 128, 0.15)", "explanation": "Unknown road signature."})
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Inference error: {str(e)}")

@app.get("/metrics")
def get_metrics():
    global rf_metrics
    if rf_metrics is None:
        load_rf_model()
    if rf_metrics is None:
        raise HTTPException(status_code=404, detail="RandomForest metrics not found. Please train model.")
    return rf_metrics

@app.post("/retrain")
def retrain():
    try:
        subprocess.run([sys.executable, "generate_data.py"], check=True)
        subprocess.run([sys.executable, "train.py"], check=True)
        load_rf_model()
        return {"status": "success", "accuracy": rf_metrics["accuracy"] if rf_metrics else None}
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Model retraining failed: {str(e)}")

@app.get("/maintenance-report")
def maintenance_report(status: str = "OPEN", limit: int = 200):
    """Road conditions needing repair, for the maintenance backlog.

    Unlike /conditions (live driver map, 12h expiry) these rows never expire —
    a pothole doesn't stop needing repair because half a day passed.
    Pass status=ALL to include already-resolved items.
    """
    where, params = "", []
    if status.upper() != "ALL":
        where, params = "WHERE status = ?", [status.upper()]

    cursor.execute(f"""
        SELECT id, lat, lon, condition, severity, severity_score, width_cm, depth_cm,
               detection_count, message, image, place, source, status, detected_at, resolved_at
        FROM road_conditions {where}
        ORDER BY detected_at DESC, severity_score DESC
        LIMIT ?
    """, (*params, limit))

    cols = ["id", "lat", "lon", "condition", "severity", "severity_score", "width_cm",
            "depth_cm", "detection_count", "message", "image", "place", "source", "status",
            "detected_at", "resolved_at"]
    items = []
    for r in cursor.fetchall():
        row = dict(zip(cols, r))
        row["detected_at_iso"] = (
            time.strftime("%Y-%m-%dT%H:%M:%S", time.localtime(row["detected_at"]))
            if row["detected_at"] else None
        )
        row["has_location"] = row["lat"] is not None and row["lon"] is not None
        items.append(row)

    # Totals come from the whole table, not just this page of results.
    cursor.execute("SELECT condition, COUNT(*) FROM road_conditions WHERE status='OPEN' GROUP BY condition")
    by_condition = {c: n for c, n in cursor.fetchall()}
    cursor.execute("SELECT severity, COUNT(*) FROM road_conditions WHERE status='OPEN' GROUP BY severity")
    by_severity = {s: n for s, n in cursor.fetchall()}

    return {
        "generated_at": datetime.now().isoformat(),
        "open_total": sum(by_condition.values()),
        "by_condition": by_condition,
        "by_severity": by_severity,
        "items": items,
    }


@app.post("/maintenance/{item_id}/resolve")
def resolve_maintenance(item_id: int):
    """Mark a road condition as repaired."""
    cursor.execute("SELECT status FROM road_conditions WHERE id = ?", (item_id,))
    row = cursor.fetchone()
    if not row:
        raise HTTPException(status_code=404, detail=f"No road condition with id {item_id}.")
    cursor.execute(
        "UPDATE road_conditions SET status='RESOLVED', resolved_at=? WHERE id=?",
        (int(time.time()), item_id)
    )
    conn.commit()
    return {"id": item_id, "status": "RESOLVED"}


REPAIR_TASK_COLS = [
    "id", "place", "lat", "lon", "detected_at", "condition", "severity",
    "severity_score", "width_cm", "depth_cm", "volume_litres", "repair_timeline",
    "recommendation", "assigned_to", "assigned_at", "status", "image",
]


def _repair_task_row(r):
    """DB row → API dict, with unix stamps rendered for display."""
    row = dict(zip(REPAIR_TASK_COLS, r))
    for field in ("detected_at", "assigned_at"):
        ts = row[field]
        row[f"{field}_iso"] = (
            time.strftime("%Y-%m-%dT%H:%M:%S", time.localtime(ts)) if ts else None
        )
    return row


@app.get("/repair-tasks")
def list_repair_tasks(status: str = "ALL", assignee: str = None, limit: int = 200):
    """Work orders raised by the Camera Analyser, newest first.

    Filter by status (UNASSIGNED / ASSIGNED / DONE, or ALL) and/or assignee.
    """
    where, params = [], []
    if status.upper() != "ALL":
        where.append("status = ?"); params.append(status.upper())
    if assignee:
        where.append("assigned_to = ?"); params.append(assignee)
    clause = f"WHERE {' AND '.join(where)}" if where else ""

    cursor.execute(
        f"SELECT {', '.join(REPAIR_TASK_COLS)} FROM repair_tasks {clause} "
        f"ORDER BY detected_at DESC, severity_score DESC LIMIT ?",
        (*params, limit)
    )
    items = [_repair_task_row(r) for r in cursor.fetchall()]

    cursor.execute("SELECT status, COUNT(*) FROM repair_tasks GROUP BY status")
    return {
        "generated_at": datetime.now().isoformat(),
        "by_status": {s: n for s, n in cursor.fetchall()},
        "items": items,
    }


class AssignRequest(BaseModel):
    assignee: str = ""


@app.post("/repair-tasks/{task_id}/assign")
def assign_repair_task(task_id: int, req: AssignRequest):
    """Assign a work order to a person — or clear it with an empty name."""
    cursor.execute("SELECT id FROM repair_tasks WHERE id = ?", (task_id,))
    if not cursor.fetchone():
        raise HTTPException(status_code=404, detail=f"No repair task with id {task_id}.")

    name = (req.assignee or "").strip()
    if name:
        cursor.execute(
            "UPDATE repair_tasks SET assigned_to=?, assigned_at=?, status='ASSIGNED' WHERE id=?",
            (name, int(time.time()), task_id)
        )
    else:
        cursor.execute(
            "UPDATE repair_tasks SET assigned_to=NULL, assigned_at=NULL, status='UNASSIGNED' WHERE id=?",
            (task_id,)
        )
    conn.commit()

    cursor.execute(
        f"SELECT {', '.join(REPAIR_TASK_COLS)} FROM repair_tasks WHERE id = ?", (task_id,)
    )
    return _repair_task_row(cursor.fetchone())


@app.post("/repair-tasks/{task_id}/done")
def complete_repair_task(task_id: int):
    """Mark a work order as repaired."""
    cursor.execute("SELECT id FROM repair_tasks WHERE id = ?", (task_id,))
    if not cursor.fetchone():
        raise HTTPException(status_code=404, detail=f"No repair task with id {task_id}.")
    cursor.execute("UPDATE repair_tasks SET status='DONE' WHERE id=?", (task_id,))
    conn.commit()
    return {"id": task_id, "status": "DONE"}


# ════════════════════════════════════════════════════
# DATABASE BROWSER (HTML) — /db
# ════════════════════════════════════════════════════
# The JSON routes are for the dashboard to consume; this is for a human to read.
# Same data, rendered column-wise so roads.db can be inspected without installing
# a SQLite GUI.

# Unix-seconds columns, rendered as dates instead of raw integers.
DB_TIME_COLS = {"timestamp", "expires_at", "detected_at", "resolved_at", "assigned_at"}

# Colour cues so severity is scannable down the column.
DB_BADGES = {
    "CRITICAL": "#ef4444", "SEVERE": "#f97316", "HIGH": "#f97316",
    "MEDIUM": "#f59e0b", "MINOR": "#f59e0b", "LOW": "#10b981",
    "OPEN": "#f59e0b", "UNASSIGNED": "#94a3b8", "ASSIGNED": "#3b82f6",
    "DONE": "#10b981", "RESOLVED": "#10b981",
}

DB_CSS = """
:root { color-scheme: dark; }
body { margin:0; padding:28px; background:#020617; color:#e2e8f0;
       font-family:"Segoe UI",system-ui,sans-serif; font-size:13px; }
h1 { font-size:20px; margin:0 0 4px; }
.sub { color:#64748b; font-size:12px; margin:0 0 20px; }
nav { display:flex; flex-wrap:wrap; gap:8px; margin-bottom:22px; }
nav a { padding:7px 14px; border-radius:8px; text-decoration:none; font-size:12px;
        background:rgba(255,255,255,.05); color:#cbd5e1; border:1px solid rgba(255,255,255,.09); }
nav a:hover { background:rgba(59,130,246,.16); border-color:rgba(59,130,246,.4); }
nav a.on { background:rgba(59,130,246,.22); border-color:#3b82f6; color:#fff; font-weight:600; }
nav a .n { color:#64748b; margin-left:6px; }
.wrap { overflow-x:auto; border:1px solid rgba(255,255,255,.09); border-radius:10px; }
table { border-collapse:collapse; width:100%; white-space:nowrap; }
th { position:sticky; top:0; background:#0f172a; text-align:left; padding:9px 13px;
     font-size:11px; text-transform:uppercase; letter-spacing:.05em; color:#94a3b8;
     border-bottom:1px solid rgba(255,255,255,.12); }
td { padding:8px 13px; border-bottom:1px solid rgba(255,255,255,.05); }
tr:nth-child(even) td { background:rgba(255,255,255,.018); }
tr:hover td { background:rgba(59,130,246,.07); }
.num { text-align:right; font-family:Consolas,monospace; }
.null { color:#475569; font-style:italic; }
.badge { padding:2px 9px; border-radius:20px; font-size:11px; font-weight:700; }
.empty { padding:40px; text-align:center; color:#64748b; }
"""


def _db_tables():
    cursor.execute(
        "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%' ORDER BY name"
    )
    return [r[0] for r in cursor.fetchall()]


def _db_cell(col, val):
    """One <td>, formatted for the column's kind."""
    if val is None or val == "":
        return '<td class="null">null</td>'
    if col in DB_TIME_COLS:
        try:
            stamp = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(int(val)))
            return f'<td class="num">{stamp}</td>'
        except (TypeError, ValueError):
            pass
    text = html_escape(str(val))
    colour = DB_BADGES.get(str(val).upper())
    if colour:
        return f'<td><span class="badge" style="background:{colour}22;color:{colour}">{text}</span></td>'
    if isinstance(val, (int, float)):
        return f'<td class="num">{text}</td>'
    return f"<td>{text}</td>"


def _db_nav(active=None):
    links = []
    for t in _db_tables():
        cursor.execute(f"SELECT COUNT(*) FROM [{t}]")
        n = cursor.fetchone()[0]
        cls = ' class="on"' if t == active else ""
        links.append(f'<a href="/db/{t}"{cls}>{t}<span class="n">{n}</span></a>')
    return f"<nav>{''.join(links)}</nav>"


@app.get("/db-tables")
def db_tables_json():
    """Every table in roads.db with its row count — drives the dashboard's table picker."""
    tables = []
    for t in _db_tables():
        cursor.execute(f"SELECT COUNT(*) FROM [{t}]")
        tables.append({"name": t, "rows": cursor.fetchone()[0]})
    return {"tables": tables}


@app.get("/db-tables/{table}")
def db_table_json(table: str, limit: int = 500):
    """One table as columns + rows, for rendering column-wise in the dashboard."""
    # Same guard as the HTML view: only names SQLite itself reports are ever
    # interpolated into the query.
    if table not in _db_tables():
        raise HTTPException(status_code=404, detail=f"No table named {table!r} in roads.db.")

    cursor.execute(f"PRAGMA table_info([{table}])")
    cols = [c[1] for c in cursor.fetchall()]
    order = "ORDER BY id DESC" if "id" in cols else ""
    cursor.execute(
        f"SELECT {', '.join(f'[{c}]' for c in cols)} FROM [{table}] {order} LIMIT ?", (limit,)
    )
    cursor_rows = [list(r) for r in cursor.fetchall()]

    cursor.execute(f"SELECT COUNT(*) FROM [{table}]")
    return {
        "table": table,
        "columns": cols,
        # Which columns hold unix seconds, so the browser can render them as dates.
        "time_columns": [c for c in cols if c in DB_TIME_COLS],
        "total_rows": cursor.fetchone()[0],
        "rows": cursor_rows,
    }


@app.get("/db", response_class=HTMLResponse)
def db_index():
    """Pick a table to browse."""
    return f"""<!doctype html><meta charset="utf-8"><title>roads.db</title><style>{DB_CSS}</style>
    <h1>roads.db</h1>
    <p class="sub">{DB_PATH} · pick a table</p>
    {_db_nav()}"""


@app.get("/db/{table}", response_class=HTMLResponse)
def db_table(table: str, limit: int = 500):
    """One table, newest rows first, rendered column-wise."""
    # Table names can't be parameterised in SQL, so only ones SQLite itself
    # reports are ever interpolated — an arbitrary path segment never reaches
    # the query.
    if table not in _db_tables():
        raise HTTPException(status_code=404, detail=f"No table named {table!r} in roads.db.")

    cursor.execute(f"PRAGMA table_info([{table}])")
    cols = [c[1] for c in cursor.fetchall()]
    order = "ORDER BY id DESC" if "id" in cols else ""
    cursor.execute(f"SELECT {', '.join(f'[{c}]' for c in cols)} FROM [{table}] {order} LIMIT ?", (limit,))
    rows = cursor.fetchall()

    if rows:
        head = "".join(f"<th>{html_escape(c)}</th>" for c in cols)
        body = "".join(
            "<tr>" + "".join(_db_cell(c, v) for c, v in zip(cols, r)) + "</tr>" for r in rows
        )
        grid = f'<div class="wrap"><table><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table></div>'
    else:
        grid = '<div class="wrap"><p class="empty">This table is empty.</p></div>'

    return f"""<!doctype html><meta charset="utf-8"><title>{html_escape(table)} · roads.db</title>
    <style>{DB_CSS}</style>
    <h1>{html_escape(table)}</h1>
    <p class="sub">{len(rows)} row(s) shown · newest first · limit {limit}</p>
    {_db_nav(table)}
    {grid}"""


class AdvisoryRequest(BaseModel):
    detections: list = []
    overall_risk: str = "SAFE"

@app.post("/advisory")
def advisory(req: AdvisoryRequest):
    """Groq safety advisory for the Camera Analyser.

    The frontend used to call an LLM API directly from the browser, which meant
    the key would have been readable by anyone who opened devtools. The key stays
    here now; the browser only ever talks to this route.
    """
    if not groq_client:
        raise HTTPException(status_code=503, detail="Groq advisory unavailable — client not configured.")

    text = groq_advisory(req.detections, req.overall_risk)
    if not text:
        raise HTTPException(status_code=502, detail="Groq advisory generation failed.")
    return {"advisory": text}

class PreferenceRequest(BaseModel):
    query: str

@app.post("/parse-preferences")
async def parse_preferences(req: PreferenceRequest):
    query = req.query.lower()
    categories = {
        "hotels": False,
        "petrol": False,
        "hospitals": False,
        "temples": False,
        "ev_charging": False
    }
    
    # Try using Groq if available
    if HAS_GROQ and groq_client:
        try:
            prompt = (
                f"Analyze the following user query for travel preferences: '{req.query}'. "
                "Classify which of these categories are desired (set to true/false): "
                "'hotels', 'petrol', 'hospitals', 'temples', 'ev_charging'. "
                "Respond ONLY with a valid JSON object matching this schema, without markdown formatting or extra text: "
                "{\n"
                "  \"hotels\": boolean,\n"
                "  \"petrol\": boolean,\n"
                "  \"hospitals\": boolean,\n"
                "  \"temples\": boolean,\n"
                "  \"ev_charging\": boolean\n"
                "}"
            )
            completion = groq_client.chat.completions.create(
                model=GROQ_MODEL,
                messages=[{"role": "user", "content": prompt}],
                temperature=0.0,
                max_tokens=60
            )
            response_text = completion.choices[0].message.content.strip()
            print("GROQ RAW OUTPUT:", repr(response_text))
            # Clean possible markdown wrapping
            if response_text.startswith("```json"):
                response_text = response_text.split("```json")[1].split("```")[0].strip()
            elif response_text.startswith("```"):
                response_text = response_text.split("```")[1].split("```")[0].strip()
            
            parsed = json.loads(response_text)
            for k in categories:
                if k in parsed:
                    categories[k] = bool(parsed[k])
            return categories
        except Exception as e:
            print("Groq parsing error, falling back to keyword matching:", e)

    # Fallback keyword matching
    if any(kw in query for kw in ["hotel", "restaurant", "food", "stay", "resort", "motel", "cafe", "lodging"]):
        categories["hotels"] = True
    if any(kw in query for kw in ["petrol", "fuel", "diesel", "gas station", "bunk", "refuel", "pump"]):
        categories["petrol"] = True
    if any(kw in query for kw in ["hospital", "medical", "doctor", "clinic", "health", "pharmacy", "care"]):
        categories["hospitals"] = True
    if any(kw in query for kw in ["temple", "church", "mosque", "shrine", "god", "worship", "temples"]):
        categories["temples"] = True
    if any(kw in query for kw in ["ev", "charge", "charger", "charging", "battery", "tesla", "electric"]):
        categories["ev_charging"] = True
        
    return categories


@app.get("/")
def home():
    return {
        "message": "AegisRoad Combined ML & Mapping API Server is running",
        "database": "SQLite Connected",
        "yolo_loaded": yolo_model is not None,
        "groq_loaded": groq_client is not None,
        "rf_loaded": rf_model is not None
    }

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("server:app", host="0.0.0.0", port=8000, reload=True)
