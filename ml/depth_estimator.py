"""
Monocular depth estimation for pothole measurement.

Before this module, pothole depth was `width_cm * 0.35` — a fixed ratio, so a
30cm pothole was ALWAYS reported as 10.5cm deep. Severity thresholds keyed off
that number, which made the whole severity ladder a restatement of width.

Two backends are available, selected by the DEPTH_BACKEND env var:

  depth_anything  (default)  Depth Anything V2, metric-outdoor Small (ViT-S).
                             Outputs true metres. This is the production path.

  midas                      MiDaS / DPT-hybrid. Outputs RELATIVE inverse depth
                             with no metric scale, so it has to be anchored (see
                             _midas_depth_map). Kept as a comparison baseline for
                             evaluation — it is the predecessor of Depth Anything
                             and is not recommended for runtime use.

  none                       Skip neural depth entirely; caller falls back to the
                             old width-ratio heuristic.

Both are lazy-loaded on first use, so selecting one never pays for the other.
"""

import os
import math
import threading

import numpy as np

try:
    import torch
    from transformers import AutoImageProcessor, AutoModelForDepthEstimation
    HAS_DEPTH_LIBS = True
except ImportError:
    HAS_DEPTH_LIBS = False
    print("Warning: torch/transformers not installed. Neural depth disabled. "
          "Run: pip install transformers timm")


DEPTH_BACKEND = os.environ.get("DEPTH_BACKEND", "depth_anything").lower()

MODEL_IDS = {
    "depth_anything": "depth-anything/Depth-Anything-V2-Metric-Outdoor-Small-hf",
    "midas":          "Intel/dpt-hybrid-midas",
}

# A pothole shallower than this is inside the model's noise floor; deeper than
# this is almost certainly a plane-fit failure (kerb, shadow, vehicle in frame)
# rather than road damage. Outside the range we hand back None and the caller
# keeps its geometric estimate.
MIN_PLAUSIBLE_DEPTH_CM = 0.5
MAX_PLAUSIBLE_DEPTH_CM = 40.0

# A depression must exceed this multiple of the reference surface's own residual
# spread to count as measured. Reporting anything below it would dress up plane-
# fit noise as a depth reading.
DEPTH_SNR_MIN = 1.5

# Whether metric_size_cm() may replace the legacy fixed-span width/length.
# Off by default: it depends on the depth map's ABSOLUTE scale being right, and
# on road photos framed differently from Depth Anything's driving-scene training
# that scale can land far enough out to produce metre-wide "potholes". Depth
# measurement itself is gated by DEPTH_SNR_MIN and is safe to leave on, because
# it only uses depth DIFFERENCES across a small patch. Set SIZE_FROM_DEPTH=1
# once you have calibrated against a photo containing a known-size object.
SIZE_FROM_DEPTH = os.environ.get("SIZE_FROM_DEPTH", "0") == "1"

_models = {}                 # backend -> (processor, model)
_load_lock = threading.Lock()   # endpoints are served by multi-threaded uvicorn


def _get_model(backend):
    """Load and cache a depth backend. Returns (processor, model) or None."""
    if not HAS_DEPTH_LIBS or backend not in MODEL_IDS:
        return None

    if backend in _models:
        return _models[backend]

    # Two concurrent uploads on a cold server would otherwise both download and
    # instantiate the weights.
    with _load_lock:
        if backend in _models:
            return _models[backend]
        model_id = MODEL_IDS[backend]
        # Try the local cache first. from_pretrained otherwise contacts the Hub
        # to check for updates on EVERY cold start, which blocks the first scan
        # for as long as that call takes — and hangs outright behind a firewall
        # or a slow link. Only reach for the network when nothing is cached.
        for local_only in (True, False):
            try:
                if not local_only:
                    print(f"Downloading depth model '{model_id}' (first run only)…")
                processor = AutoImageProcessor.from_pretrained(
                    model_id, local_files_only=local_only
                )
                model = AutoModelForDepthEstimation.from_pretrained(
                    model_id, local_files_only=local_only
                )
                model.eval()
                _models[backend] = (processor, model)
                print(f"Depth backend '{backend}' ready"
                      f"{' (from local cache)' if local_only else ''}.")
                break
            except Exception as e:
                if local_only:
                    continue          # not cached yet — fall through to download
                print(f"Failed to load depth backend '{backend}': {e}")
                _models[backend] = None

    return _models[backend]


def _raw_depth_map(img_bgr, backend):
    """Run the network. Returns a float32 HxW array, or None on failure."""
    loaded = _get_model(backend)
    if loaded is None:
        return None
    processor, model = loaded

    try:
        # cv2 is BGR, the processors want RGB. A ::-1 slice would give a
        # negative-stride view, which torch refuses to convert to a tensor.
        img_rgb = np.ascontiguousarray(img_bgr[:, :, ::-1])
        inputs = processor(images=img_rgb, return_tensors="pt")
        with torch.no_grad():
            outputs = model(**inputs)

        # Networks predict at their own internal resolution — resample back so
        # bbox pixel coordinates from YOLO index the map directly.
        depth = torch.nn.functional.interpolate(
            outputs.predicted_depth.unsqueeze(1),
            size=img_bgr.shape[:2],
            mode="bicubic",
            align_corners=False,
        ).squeeze()
        return depth.cpu().numpy().astype(np.float32)
    except Exception as e:
        print(f"Depth inference error ({backend}): {e}")
        return None


def _midas_depth_map(img_bgr, mount_h_cm):
    """
    MiDaS emits relative INVERSE depth (large = near) on an arbitrary scale, so
    it cannot be read as centimetres the way Depth Anything metric can.

    We invert it to a pseudo-distance and anchor the scale on the assumption the
    rest of this codebase already makes: the road surface sits at the camera
    mount height along the view ray (server.py derives fov_cm the same way). The
    frame's median pseudo-distance is taken as road surface and scaled to that.

    This is an approximation and the reason MiDaS is a comparison baseline here,
    not the production backend.
    """
    inv = _raw_depth_map(img_bgr, "midas")
    if inv is None:
        return None

    # Guard the near-zero tail: sky and blown-out pixels sit at inv ~ 0 and would
    # otherwise blow up to enormous distances and wreck the median anchor.
    inv = np.clip(inv, np.percentile(inv, 1.0), None)
    pseudo = 1.0 / (inv + 1e-6)

    median = float(np.median(pseudo))
    if median <= 0:
        return None
    return (pseudo * (mount_h_cm / median)).astype(np.float32)


def depth_map_cm(img_bgr, mount_h_cm=150.0, backend=None):
    """
    Produce a depth map in CENTIMETRES, or None if depth is unavailable.

    Values are distance along the view ray from the camera, not height above
    ground — measure_depression() handles that conversion.
    """
    backend = (backend or DEPTH_BACKEND).lower()

    if backend == "none":
        return None
    if backend == "midas":
        return _midas_depth_map(img_bgr, mount_h_cm)

    metres = _raw_depth_map(img_bgr, "depth_anything")
    if metres is None:
        return None
    return metres * 100.0


def _fit_plane(us, vs, ds):
    """
    Robust least-squares fit d = a*u + b*v + c over the sampled pixels.

    A flat road under perspective produces a depth field close to linear in
    image coordinates over a SMALL neighbourhood — the linearity breaks down
    fast as the patch grows, because true depth goes as 1/v down the frame.
    That is why callers must keep the ring tight (see _ring_pad).

    Kerbs, vehicles and the pothole's own rim sit in the ring as outliers and
    would drag an ordinary lstsq off the road plane, so this fits once, trims
    points beyond 2.5 MAD, and refits.

    Returns (a, b, c, rms) — rms being the residual spread of the surviving
    ring points, i.e. how flat the reference surface actually was. Returns None
    if the sample is degenerate.
    """
    if len(ds) < 12:
        return None

    A = np.stack([us, vs, np.ones_like(us)], axis=1)
    try:
        coeffs, *_ = np.linalg.lstsq(A, ds, rcond=None)
    except np.linalg.LinAlgError:
        return None

    resid = ds - A @ coeffs
    mad = float(np.median(np.abs(resid - np.median(resid))))
    if mad > 0:
        keep = np.abs(resid - np.median(resid)) <= 2.5 * mad
        if keep.sum() >= 12:
            try:
                coeffs, *_ = np.linalg.lstsq(A[keep], ds[keep], rcond=None)
                resid = ds[keep] - A[keep] @ coeffs
            except np.linalg.LinAlgError:
                pass

    rms = float(np.sqrt(np.mean(resid ** 2)))
    return coeffs[0], coeffs[1], coeffs[2], rms


def _ring_pad(px):
    """
    How far around a box to sample road for the plane fit.

    Proportional padding alone is wrong: a 200px box grown by 60% pulls in a
    huge span of the frame, where the perspective depth field is nowhere near
    planar and the fit collapses. Capped in absolute pixels so the reference
    stays local regardless of box size.
    """
    return int(min(max(0.6 * px, 8), 48))


def measure_depression(depth_cm, bbox, img_w, img_h, mount_h_cm=150.0):
    """
    Measure how far the surface inside `bbox` sits below the road plane around it.

    The road immediately surrounding a pothole is the only reliable reference for
    what the surface *would* be — absolute depth values carry the camera's
    distance to the whole scene, which tells us nothing about the damage.

      1. sample a ring of road around the box and fit it as a plane
      2. compare pixels inside the box against that plane
      3. take a high percentile of the shortfall, so a few bad pixels can't
         set the depth but a genuinely deep centre still registers
      4. rotate the along-ray measurement onto the road normal

    Returns depth in cm, or None when the result isn't trustworthy.
    """
    if depth_cm is None:
        return None

    x, y, w, h = bbox["x"], bbox["y"], bbox["w"], bbox["h"]
    x0, y0 = int(max(0, x)), int(max(0, y))
    x1, y1 = int(min(img_w, x + w)), int(min(img_h, y + h))
    if x1 - x0 < 4 or y1 - y0 < 4:
        return None

    # Outer ring: the box grown by _ring_pad, minus the box itself. Wide enough
    # to sit on undamaged tarmac, tight enough that the plane assumption holds.
    pad_x, pad_y = _ring_pad(x1 - x0), _ring_pad(y1 - y0)
    rx0, ry0 = max(0, x0 - pad_x), max(0, y0 - pad_y)
    rx1, ry1 = min(img_w, x1 + pad_x), min(img_h, y1 + pad_y)

    region = depth_cm[ry0:ry1, rx0:rx1]
    if region.size == 0:
        return None

    vv, uu = np.mgrid[ry0:ry1, rx0:rx1]
    inside = (uu >= x0) & (uu < x1) & (vv >= y0) & (vv < y1)
    ring = ~inside

    # Depth models emit NaN/inf on saturated pixels; they'd poison the lstsq.
    valid = np.isfinite(region)
    ring_sel = ring & valid
    if ring_sel.sum() < 12:
        return None

    plane = _fit_plane(
        uu[ring_sel].astype(np.float32),
        vv[ring_sel].astype(np.float32),
        region[ring_sel].astype(np.float32),
    )
    if plane is None:
        return None
    a, b, c, ring_rms = plane

    # Erode the box before sampling: the boundary straddles the pothole rim,
    # where depth transitions steeply and the model is least reliable.
    ex, ey = int(0.15 * (x1 - x0)), int(0.15 * (y1 - y0))
    core = (uu >= x0 + ex) & (uu < x1 - ex) & (vv >= y0 + ey) & (vv < y1 - ey)
    core_sel = core & valid
    if core_sel.sum() < 8:
        core_sel = inside & valid
        if core_sel.sum() < 8:
            return None

    u_c = uu[core_sel].astype(np.float32)
    v_c = vv[core_sel].astype(np.float32)
    predicted = a * u_c + b * v_c + c
    # Positive residual = surface is FURTHER from the camera than the road plane,
    # i.e. a depression rather than a bump.
    residual = region[core_sel].astype(np.float32) - predicted

    along_ray_cm = float(np.percentile(residual, 90))
    if along_ray_cm <= 0:
        return None

    # Only believe a depression that clearly rises above how noisy the reference
    # surface itself was. Without this, road texture and model noise on a flat
    # patch get reported as a measured pothole depth — a confident-looking number
    # with nothing behind it.
    if along_ray_cm < DEPTH_SNR_MIN * ring_rms:
        return None

    # The ray hits the road at an angle, so it overstates vertical depth. For a
    # camera mount_h above the road looking at a point r away along the ray,
    # cos(angle to the road normal) = mount_h / r.
    surface_r = float(np.median(region[ring_sel]))
    cos_theta = 1.0 if surface_r <= mount_h_cm else mount_h_cm / surface_r
    depth = along_ray_cm * cos_theta

    if not math.isfinite(depth):
        return None
    if depth < MIN_PLAUSIBLE_DEPTH_CM or depth > MAX_PLAUSIBLE_DEPTH_CM:
        return None
    return round(depth, 1)


def metric_size_cm(depth_cm, bbox, img_w, img_h, fov_deg=66.0, mount_h_cm=150.0):
    """
    Real-world width and along-road length of a box, in cm, using the measured
    distance to it.

    The pre-existing formula scaled every box against a single fixed span
    (2 * mount_h * tan(fov/2), about 195cm across the whole frame). That assumes
    the road sits at the camera's mount height, which only holds looking almost
    straight down — in a normal road photo the surface runs from a few metres to
    tens of metres away, so everything came out the same implausible size.

    With a metric depth map the honest pinhole relation is available:
        size = pixel_size * distance / focal_length_px

    Length is additionally divided by cos(theta) because an oblique view
    compresses the along-road dimension.

    Returns (width_cm, length_cm), or None when depth is unavailable.
    """
    surface_r = surface_distance_cm(depth_cm, bbox, img_w, img_h)
    if surface_r is None or surface_r <= 0:
        return None

    focal_px = (img_w / 2.0) / math.tan(math.radians(fov_deg) / 2.0)
    width = bbox["w"] * surface_r / focal_px
    length = bbox["h"] * surface_r / focal_px

    cos_theta = 1.0 if surface_r <= mount_h_cm else mount_h_cm / surface_r
    if cos_theta > 1e-3:
        length = length / cos_theta

    if not (math.isfinite(width) and math.isfinite(length)):
        return None
    # A single pothole wider than a carriageway, or longer than a bus, means the
    # depth or the FOV assumption is wrong — clamp rather than emit nonsense.
    return round(min(width, 600.0), 1), round(min(length, 1200.0), 1)


def surface_distance_cm(depth_cm, bbox, img_w, img_h):
    """
    Median along-ray distance to the road around a box.

    Used to correct along-road length for foreshortening — a pothole 5m away is
    squashed into far fewer pixels vertically than the same pothole up close.
    """
    if depth_cm is None:
        return None

    x, y, w, h = bbox["x"], bbox["y"], bbox["w"], bbox["h"]
    x0, y0 = int(max(0, x)), int(max(0, y))
    x1, y1 = int(min(img_w, x + w)), int(min(img_h, y + h))
    if x1 - x0 < 2 or y1 - y0 < 2:
        return None

    region = depth_cm[y0:y1, x0:x1]
    finite = region[np.isfinite(region)]
    if finite.size == 0:
        return None
    return float(np.median(finite))


def backend_name():
    """Reported in the API response so results are traceable to their source."""
    if not HAS_DEPTH_LIBS:
        return "unavailable"
    if DEPTH_BACKEND == "none":
        return "disabled"
    return DEPTH_BACKEND
