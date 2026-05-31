import csv
import os
import select
import sys
import termios
import time
import tty
from collections import Counter

import cv2
import numpy as np
from ultralytics import YOLO
from Focuser import Focuser

try:
    from sklearn.mixture import GaussianMixture
    from scipy.stats import chi2
    from scipy.spatial.distance import pdist
    _GMM_AVAILABLE = True
except ImportError:
    _GMM_AVAILABLE = False

overall_start_time = time.time()

EXPERIMENT_INTERVALS = [15, 30, 45, 60]
TRIALS_PER_INTERVAL = 4
CAPTURE_DURATION_SEC = 60

WIDTH = 1920
HEIGHT = 1080
FRAMERATE = 60

I2C_BUS = 10
FIXED_FOCUS = 270

gst_pipeline = (
    f"nvarguscamerasrc sensor-id=0 ! "
    f"video/x-raw(memory:NVMM), width={WIDTH}, height={HEIGHT}, framerate={FRAMERATE}/1 ! "
    f"nvvidconv ! "
    f"queue ! "
    f"video/x-raw, format=BGRx ! "
    f"videoconvert ! "
    f"appsink drop=true sync=false"
)

MODEL_PATH = "yolo11m-seg_custom_ondrone.pt"
CONF_THRESHOLD = 0.7

FX_PX, FY_PX = 1530.28801788549, 1527.35743462994
CX_PX, CY_PX = 961.555352498397, 556.565976956028

DIST_COEFFS = np.array([0.035818311428784, -0.191273218987006, 0.0, 0.0, 0.0], dtype=np.float32)
CAMERA_MATRIX = np.float32([[FX_PX, 0, CX_PX], [0, FY_PX, CY_PX], [0, 0, 1]])

P_INV_MAP = {
    "ATTACHMENT": np.float64([
        [-0.000008753990903, 0.000668857562404,  -0.173214617809868],  # P_INV at 600mm
        [-0.000655732261455,  0.000002662009572, 0.720397858424738],
        [-0.000000039489401, 0.000000111604457,  0.001840719427648]
    ]),
    "UMBRELLA": np.float64([
        [-0.000009336301860, 0.000670185727077, -0.188339623286598],  # P_INV at 620mm
        [-0.000655368329364, 0.000001584485156,  0.701289378931022],
        [-0.000000037597673, 0.000000117953363, 0.001705105585199]
    ]),
    "SLIPPERS": np.float64([
        [-0.000009653634007, 0.000671025531711, -0.184980559946442],  # P_INV at 640mm
        [-0.000655793819105, 0.000002722581675, 0.706450446256508],
        [-0.000000040904492, 0.000000117529097, 0.001650423380517]
    ]),
}
DEFAULT_P_INV = P_INV_MAP["ATTACHMENT"]

MASK_OPEN_KERNEL = 5
MASK_CLOSE_KERNEL = 7
MIN_OBJECT_AREA_PX = 1000
VALID_EXTS = (".jpg", ".jpeg", ".png", ".bmp", ".tiff")

WIDTH_NUM_BINS = 60
WIDTH_TOP_K = 6
WIDTH_LOCAL_OFFSETS = (-1, 0, 1)

CLASS_GEOMETRY_MAP = {
    "UMBRELLA": {"geometry_type": "cylindrical", "height_assumption": "width = height"},
    "SLIPPERS": {"geometry_type": "rectangular", "height_assumption": "N/A"},
}
DEFAULT_GEOMETRY = {"geometry_type": "unknown", "height_assumption": "N/A"}

ENABLE_CLASS_AMBIGUITY_CHECK = True
CLASS_DOMINANCE_THRESHOLD = 0.60

GMM_K_MAX = 2
GMM_CONFIDENCE = 0.90
GMM_SEP_THRESHOLD = 1.5  # min normalised distance between component means to accept k>1

BASE_NAME = "geometric_measurement"
_data_root = "data"
os.makedirs(_data_root, exist_ok=True)
_existing = set(os.listdir(_data_root))

FRAME_INTERVAL = None
dataset_name = None
for _trial in range(1, TRIALS_PER_INTERVAL + 1):
    for _interval in EXPERIMENT_INTERVALS:
        _candidate = f"{BASE_NAME}_int{_interval}_trial{_trial}"
        if _candidate not in _existing:
            dataset_name = _candidate
            FRAME_INTERVAL = _interval
            break
    if dataset_name is not None:
        break

if dataset_name is None:
    print(
        f"[ERROR] All {len(EXPERIMENT_INTERVALS) * TRIALS_PER_INTERVAL} experiment "
        f"slots are filled under '{_data_root}/'. Delete or rename a folder to redo a run.",
        flush=True,
    )
    sys.exit(1)

BASE_DIR = os.path.join(_data_root, dataset_name)
DIR_NAMES = ["raw_images", "undistorted_images", "images", "detections", "masks", "segmentations", "results"]
RAW_DIR, UNDISTORTED_DIR, IMAGES_DIR, DETECTIONS_DIR, MASKS_DIR, SEGS_DIR, RESULTS_DIR = [
    os.path.join(BASE_DIR, d) for d in DIR_NAMES
]
MEAS_VIS_DIR = os.path.join(RESULTS_DIR, "measurement_visualizations")

CSV_HEADER = [
    "image_number", "object_class", "projection_matrix_used", "gmm_filter",
    "length_px", "width_px",
    "length_mm", "width_mm", "height_mm", "area_of_mask_px2",
    "area_of_object_mm2"
]

log = lambda msg: print(msg, flush=True)

def clean_mask(mask):
    k_open = np.ones((MASK_OPEN_KERNEL,) * 2, np.uint8)
    k_close = np.ones((MASK_CLOSE_KERNEL,) * 2, np.uint8)
    return cv2.morphologyEx(cv2.morphologyEx(mask, cv2.MORPH_OPEN, k_open), cv2.MORPH_CLOSE, k_close)

def largest_contour(binary_mask, min_area=MIN_OBJECT_AREA_PX):
    contours, _ = cv2.findContours(binary_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not contours:
        return None
    cnt = max(contours, key=cv2.contourArea)
    return cnt if cv2.contourArea(cnt) >= min_area else None

def get_geometry_info(class_name):
    return CLASS_GEOMETRY_MAP.get(class_name, DEFAULT_GEOMETRY.copy()) if class_name else DEFAULT_GEOMETRY.copy()

def infer_object_class(result, class_names):
    if result.boxes is None or len(result.boxes) == 0:
        return None, {}, {}
    class_scores, class_counts = {}, {}
    for i in range(len(result.boxes)):
        cls_id = int(result.boxes.cls[i].item())
        conf = float(result.boxes.conf[i].item())
        name = class_names[cls_id] if isinstance(class_names, list) else class_names.get(cls_id, str(cls_id))
        class_scores[name] = class_scores.get(name, 0.0) + conf
        class_counts[name] = class_counts.get(name, 0) + 1
    sorted_scores = sorted(class_scores.items(), key=lambda x: x[1], reverse=True)
    top_class, top_score = sorted_scores[0]
    total_score = sum(class_scores.values())
    if ENABLE_CLASS_AMBIGUITY_CHECK and total_score > 0 and top_score / total_score < CLASS_DOMINANCE_THRESHOLD:
        return "ambiguous", class_scores, class_counts
    return top_class, class_scores, class_counts

def pixel_to_world(u, v, p_inv):
    pt = p_inv @ np.float64([u, v, 1.0])
    pt /= pt[2]
    return float(pt[0]), float(pt[1])

def pixels_to_world_dist(p1, p2, p_inv):
    w1 = pixel_to_world(p1[0], p1[1], p_inv)
    w2 = pixel_to_world(p2[0], p2[1], p_inv)
    return w1, w2, float(np.hypot(w2[0] - w1[0], w2[1] - w1[1]))

def pca_best_fit_axis(points):
    pts = np.float64(points)
    if len(pts) < 2:
        return None, None
    center = pts.mean(axis=0)
    cov = np.cov((pts - center).T)
    eigvals, eigvecs = np.linalg.eigh(cov)
    axis = eigvecs[:, np.argmax(eigvals)]
    n = np.linalg.norm(axis)
    return (None, None) if n <= 1e-12 else (center.astype(np.float32), (axis / n).astype(np.float32))

def perpendicular_axis(axis):
    a = np.float64(axis)
    n = np.linalg.norm(a)
    if n <= 1e-12:
        return None
    a /= n
    return np.float32([-a[1], a[0]])

def longest_inmask_segment(binary_mask, center, axis, overshoot=2.0):
    h, w = binary_mask.shape[:2]
    center, axis = np.float64(center), np.float64(axis)
    n = np.linalg.norm(axis)
    if n <= 1e-12:
        return None, None, None
    axis /= n

    diag = np.hypot(w, h)
    num_samples = max(int(3.0 * diag), 800)
    ts = np.linspace(-overshoot * diag, overshoot * diag, num_samples)
    pts = center + ts[:, None] * axis

    xs, ys = np.rint(pts[:, 0]).astype(np.int32), np.rint(pts[:, 1]).astype(np.int32)
    valid = (xs >= 0) & (xs < w) & (ys >= 0) & (ys < h)

    inside = np.zeros(len(ts), dtype=np.uint8)
    inside[valid] = (binary_mask[ys[valid], xs[valid]] > 0).astype(np.uint8)
    if inside.sum() == 0:
        return None, None, None

    diff = np.diff(np.pad(inside, 1, mode="constant").astype(np.int32))
    starts, ends = np.where(diff == 1)[0], np.where(diff == -1)[0] - 1
    if len(starts) == 0:
        return None, None, None

    k = int(np.argmax(ends - starts))
    p1, p2 = pts[starts[k]], pts[ends[k]]
    return p1.astype(np.float32), p2.astype(np.float32), float(np.linalg.norm(p2 - p1))

def max_width_hybrid(binary_mask, center, major_axis, minor_axis, contour_points):
    pts = np.float64(contour_points)
    center_d, u, v = np.float64(center), np.float64(major_axis), np.float64(minor_axis)
    u /= np.linalg.norm(u)
    v /= np.linalg.norm(v)

    rel = pts - center_d
    t_vals, s_vals = rel @ u, rel @ v

    t_min, t_max = float(t_vals.min()), float(t_vals.max())
    if abs(t_max - t_min) < 1e-9:
        return None

    edges = np.linspace(t_min, t_max, WIDTH_NUM_BINS + 1)
    bin_width = edges[1] - edges[0]

    bin_idx = np.clip(((t_vals - t_min) / bin_width).astype(int), 0, WIDTH_NUM_BINS - 1)
    bin_max_s = np.full(WIDTH_NUM_BINS, -np.inf)
    bin_min_s = np.full(WIDTH_NUM_BINS, np.inf)
    bin_count = np.zeros(WIDTH_NUM_BINS, dtype=int)

    np.maximum.at(bin_max_s, bin_idx, s_vals)
    np.minimum.at(bin_min_s, bin_idx, s_vals)
    np.add.at(bin_count, bin_idx, 1)

    bin_widths = np.where(bin_count >= 2, bin_max_s - bin_min_s, -1.0)
    bin_centers = 0.5 * (edges[:-1] + edges[1:])

    top_indices = np.argsort(bin_widths)[::-1][:WIDTH_TOP_K]
    top_indices = top_indices[bin_widths[top_indices] > 0]
    if len(top_indices) == 0:
        return None

    u_norm = np.float64(major_axis) / np.linalg.norm(major_axis)
    best, best_width_px = None, -1.0
    tested = set()

    for i in top_indices:
        for off in WIDTH_LOCAL_OFFSETS:
            t = float(bin_centers[i] + off * bin_width)
            key = round(t, 6)
            if key in tested:
                continue
            tested.add(key)
            sweep_center = center_d + t * u_norm
            p1, p2, wpx = longest_inmask_segment(binary_mask, sweep_center, minor_axis)
            if p1 is not None and wpx > best_width_px:
                best_width_px = wpx
                best = {"width_endpoints_px": (p1, p2), "width_px": float(wpx),
                        "width_center_px": sweep_center.astype(np.float32)}
    return best

def bbox_occupancy_area(binary_mask, length_mm, width_mm, length_px, width_px):
    ys, xs = np.where(binary_mask > 0)
    if len(xs) == 0:
        return None
    x_min, x_max, y_min, y_max = xs.min(), xs.max(), ys.min(), ys.max()
    oriented_bbox_area_px = float(length_px * width_px)
    if oriented_bbox_area_px <= 0:
        return None
    mask_area_px = float(np.count_nonzero(binary_mask))
    occupancy = mask_area_px / oriented_bbox_area_px
    return {
        "mask_area_px": mask_area_px, "bbox_area_px": oriented_bbox_area_px,
        "occupancy": occupancy, "area_mm2": float(length_mm * width_mm * occupancy),
        "bbox_px": (int(x_min), int(y_min), int(x_max - x_min + 1), int(y_max - y_min + 1))
    }

def measure_mask_projective(binary_mask, p_inv):
    cnt = largest_contour(binary_mask)
    if cnt is None:
        return None

    contour_pts = cnt.reshape(-1, 2).astype(np.float32)
    center_px, major_axis = pca_best_fit_axis(contour_pts)
    if center_px is None:
        return None
    minor_axis = perpendicular_axis(major_axis)
    if minor_axis is None:
        return None

    p1_len, p2_len, length_px = longest_inmask_segment(binary_mask, center_px, major_axis)
    if p1_len is None:
        return None

    width_result = max_width_hybrid(binary_mask, center_px, major_axis, minor_axis, contour_pts)
    if width_result is None:
        return None

    p1_wid, p2_wid = width_result["width_endpoints_px"]
    len_w1, len_w2, length_mm = pixels_to_world_dist(p1_len, p2_len, p_inv)
    wid_w1, wid_w2, width_mm = pixels_to_world_dist(p1_wid, p2_wid, p_inv)

    area = bbox_occupancy_area(binary_mask, length_mm, width_mm, length_px, width_result["width_px"])
    if area is None:
        return None

    return {
        "contour": cnt,
        "length_endpoints_px": (p1_len, p2_len), "length_endpoints_world": (len_w1, len_w2),
        "length_px": float(length_px), "length_mm": length_mm,
        "width_endpoints_px": (p1_wid, p2_wid), "width_endpoints_world": (wid_w1, wid_w2),
        "width_px": width_result["width_px"], "width_mm": width_mm,
        "width_center_px": width_result["width_center_px"],
        "line_center_px": center_px, "major_axis_px": major_axis, "minor_axis_px": minor_axis,
        **area
    }

def draw_measurement_visual(image_bgr, meas, object_class, geometry_info, title_text=None):
    vis = image_bgr.copy()
    p1l, p2l = [tuple(np.round(p).astype(int)) for p in meas["length_endpoints_px"]]
    p1w, p2w = [tuple(np.round(p).astype(int)) for p in meas["width_endpoints_px"]]
    ctr = tuple(np.round(meas["line_center_px"]).astype(int))
    wctr = tuple(np.round(meas["width_center_px"]).astype(int))
    x, y, w, h = meas["bbox_px"]

    cv2.drawContours(vis, [meas["contour"]], -1, (255, 0, 0), 2)
    cv2.rectangle(vis, (x, y), (x + w - 1, y + h - 1), (0, 255, 0), 2)
    cv2.line(vis, p1l, p2l, (0, 0, 255), 2)
    cv2.circle(vis, p1l, 5, (0, 255, 255), -1); cv2.circle(vis, p2l, 5, (0, 255, 255), -1)
    cv2.line(vis, p1w, p2w, (255, 255, 0), 2)
    cv2.circle(vis, p1w, 5, (0, 255, 0), -1); cv2.circle(vis, p2w, 5, (0, 255, 0), -1)
    cv2.circle(vis, wctr, 4, (255, 255, 0), -1); cv2.circle(vis, ctr, 4, (0, 255, 0), -1)

    y0 = 25
    lines = [f"Class={object_class}", f"Geometry={geometry_info['geometry_type']}"]
    if title_text:
        lines += title_text.split("\n")
    for line in lines:
        cv2.putText(vis, line, (10, y0), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 255), 2, cv2.LINE_AA)
        y0 += 25
    return vis

def fmt_scores(d):
    return "; ".join(f"{k}:{v:.4f}" for k, v in sorted(d.items(), key=lambda x: -x[1])) if d else ""

def fmt_counts(d):
    return "; ".join(f"{k}:{v}" for k, v in sorted(d.items(), key=lambda x: -x[1])) if d else ""

def gmm_anomaly_filter(measurements):
    lines = []
    n = len(measurements)
    all_valid = np.ones(n, dtype=bool)

    if not _GMM_AVAILABLE:
        lines.append("[GMM] sklearn/scipy not installed — skipping anomaly filter, keeping all points")
        return all_valid, 0, lines, None

    if n < 4:
        lines.append(f"[GMM] Only {n} measurements — too few for GMM, keeping all points")
        return all_valid, 0, lines, None

    X = np.array([[m["length_mm"], m["width_mm"]] for m in measurements], dtype=np.float64)
    X_mean, X_std = X.mean(axis=0), X.std(axis=0)
    if np.any(X_std == 0):
        lines.append("[GMM] Zero std on a dimension — skipping anomaly filter")
        return all_valid, 0, lines, None
    X_norm = (X - X_mean) / X_std

    lines.append(f"[GMM] Fitting GMMs k=1..{GMM_K_MAX} on {n} measurements...")
    bic_vals, models = [], []
    for k in range(1, GMM_K_MAX + 1):
        try:
            gm = GaussianMixture(n_components=k, covariance_type="full", n_init=5, random_state=42)
            gm.fit(X_norm)
            bic_vals.append(gm.bic(X_norm))
            models.append(gm)
            lines.append(f"[GMM]   k={k}: BIC={bic_vals[-1]:.2f}")
        except Exception as exc:
            bic_vals.append(np.inf)
            models.append(None)
            lines.append(f"[GMM]   k={k}: fit failed ({exc})")

    sorted_idx = np.argsort(bic_vals)
    best_gm, best_k = None, 1
    for si in sorted_idx:
        k = si + 1
        gm = models[si]
        if gm is None:
            continue
        if k == 1:
            best_k, best_gm = 1, gm
            lines.append("[GMM]   Selected k=1")
            break
        bic_improvement = bic_vals[0] - bic_vals[si]
        lines.append(f"[GMM]   k={k}: BIC improvement over k=1={bic_improvement:.2f}")
        if bic_improvement < 10:
            lines.append(f"[GMM]   k={k}: BIC improvement too small, skipping")
            continue
        sep = float(pdist(gm.means_).min())
        lines.append(f"[GMM]   k={k}: min normalised separation={sep:.3f}")
        if sep >= GMM_SEP_THRESHOLD:
            best_k, best_gm = k, gm
            lines.append(f"[GMM]   Selected k={k} (components distinct)")
            break
        lines.append(f"[GMM]   k={k}: components too similar, skipping")

    if best_gm is None:
        best_gm, best_k = models[0], 1

    # Valid component = largest mixing weight (most representative cluster)
    valid_comp = int(np.argmax(best_gm.weights_))
    mu_orig = best_gm.means_ * X_std + X_mean
    for i in range(best_k):
        lines.append(f"[GMM]   Component {i} mean: length={mu_orig[i,0]:.2f}mm  width={mu_orig[i,1]:.2f}mm"
                     + ("  ← valid" if i == valid_comp else ""))

    cluster_idx = best_gm.predict(X_norm)
    mu_v = best_gm.means_[valid_comp]
    sigma_v = best_gm.covariances_[valid_comp]
    try:
        sigma_inv = np.linalg.inv(sigma_v)
    except np.linalg.LinAlgError:
        lines.append("[GMM] Singular covariance — keeping all points")
        return all_valid, best_k, lines, None

    diff = X_norm - mu_v
    d2 = np.einsum("ij,jk,ik->i", diff, sigma_inv, diff)
    threshold = chi2.ppf(GMM_CONFIDENCE, df=2)
    is_valid = (cluster_idx == valid_comp) & (d2 <= threshold)

    n_kept = int(is_valid.sum())
    valid_mean = mu_orig[valid_comp]
    lines.append(f"[GMM] chi2 threshold (conf={GMM_CONFIDENCE}, df=2): {threshold:.4f}")
    lines.append(f"[GMM] In valid cluster: {int((cluster_idx==valid_comp).sum())}  "
                 f"Kept after Mahalanobis: {n_kept}/{n} ({100*n_kept/n:.1f}%)  "
                 f"Excluded: {n - n_kept}")
    return is_valid, best_k, lines, valid_mean

log(f"[INFO] Experiment slot: FRAME_INTERVAL={FRAME_INTERVAL}, dataset_name={dataset_name}")
log(f"[INFO] Preparing output folders for dataset: {dataset_name}")
for folder in [RAW_DIR, UNDISTORTED_DIR, IMAGES_DIR, DETECTIONS_DIR, MASKS_DIR, SEGS_DIR, RESULTS_DIR, MEAS_VIS_DIR]:
    os.makedirs(folder, exist_ok=True)

csv_path = os.path.join(RESULTS_DIR, f"{dataset_name}_measurements.csv")
with open(csv_path, "w", newline="") as f:
    csv.writer(f).writerow(CSV_HEADER)

successful_measurements, csv_rows = [], []

log("[INFO] Opening camera using GStreamer...")
cap = cv2.VideoCapture(gst_pipeline, cv2.CAP_GSTREAMER)
if not cap.isOpened():
    log("[ERROR] Could not open camera using GStreamer.")
    sys.exit(1)

focuser = Focuser(I2C_BUS)
focuser.set(Focuser.OPT_FOCUS, FIXED_FOCUS)
log(f"[INFO] Focus set to {FIXED_FOCUS}, waiting for lens to settle...")

FOCUS_SETTLE_SEC = 2.0
settle_start = time.time()
settle_frames = 0

while time.time() - settle_start < FOCUS_SETTLE_SEC:
    ret, frame = cap.read()
    if not ret:
        log("[ERROR] Camera stream failed during focus settling.")
        cap.release()
        sys.exit(1)
    settle_frames += 1

log(f"[INFO] Focus locked at {FIXED_FOCUS} (drained {settle_frames} frames over {FOCUS_SETTLE_SEC}s)")

frame_count, saved_count = 0, 0
capture_start_time = time.time()

_stdin_is_tty = sys.stdin.isatty()
_old_term_settings = None
if _stdin_is_tty:
    _stdin_fd = sys.stdin.fileno()
    _old_term_settings = termios.tcgetattr(_stdin_fd)
    tty.setcbreak(_stdin_fd)
    log(f"[INFO] Starting GStreamer capture for {CAPTURE_DURATION_SEC} seconds... (press ESC to abort)")
else:
    log(f"[INFO] Starting GStreamer capture for {CAPTURE_DURATION_SEC} seconds... (no TTY, ESC abort disabled)")

try:
    while True:
        ret, frame = cap.read()
        if not ret:
            log("[INFO] Camera stream ended or frame grab failed.")
            break

        elapsed_time = time.time() - capture_start_time
        if elapsed_time >= CAPTURE_DURATION_SEC:
            log("[INFO] Capture duration reached.")
            break

        if frame_count % FRAME_INTERVAL == 0:
            cv2.imwrite(os.path.join(RAW_DIR, f"{saved_count + 1:02d}.jpg"), frame)
            saved_count += 1
            log(f"[EXTRACT] Saved frame {saved_count:02d} from source frame index {frame_count}")

        frame_count += 1

        if _stdin_is_tty and select.select([sys.stdin], [], [], 0)[0]:
            if sys.stdin.read(1) == "\x1b":
                log("[INFO] ESC pressed. Stopping extraction.")
                break
finally:
    if _old_term_settings is not None:
        termios.tcsetattr(_stdin_fd, termios.TCSADRAIN, _old_term_settings)

cap.release()

log(f"[INFO] Total source frames read : {frame_count}")
log(f"[INFO] Total extracted images   : {saved_count}")

raw_files = sorted(f for f in os.listdir(RAW_DIR) if f.lower().endswith(VALID_EXTS))
if not raw_files:
    log(f"[ERROR] No valid raw images found in {RAW_DIR}. Exiting.")
    sys.exit(1)

log(f"[INFO] Found {len(raw_files)} raw images in {RAW_DIR}")

log(f"[INFO] Undistorting {len(raw_files)} raw images...")
_sample  = cv2.imread(os.path.join(RAW_DIR, raw_files[0]))
_h, _w = _sample.shape[:2]
_new_cam, _ = cv2.getOptimalNewCameraMatrix(CAMERA_MATRIX, DIST_COEFFS, (_w, _h), 1, (_w, _h))
_map1, _map2 = cv2.initUndistortRectifyMap(CAMERA_MATRIX, DIST_COEFFS, None, _new_cam, (_w, _h), cv2.CV_16SC2)
for fname in raw_files:
    img = cv2.imread(os.path.join(RAW_DIR, fname))
    if img is not None:
        cv2.imwrite(os.path.join(UNDISTORTED_DIR, fname), cv2.remap(img, _map1, _map2, cv2.INTER_LINEAR))

undist_files = sorted(f for f in os.listdir(UNDISTORTED_DIR) if f.lower().endswith(VALID_EXTS))
if not undist_files:
    log("[ERROR] No valid undistorted images found. Exiting."); sys.exit(1)

log(f"[INFO] Default (ATTACHMENT) inverse projection matrix:\n{DEFAULT_P_INV}")
log(f"[INFO] Loaded P_INV for classes: {list(P_INV_MAP.keys())}")

log(f"[INFO] Loading YOLO model: {MODEL_PATH}")
model = YOLO(MODEL_PATH)
class_names = model.names
log(f"[INFO] Model classes: {class_names}")
log(f"[INFO] Processing {len(undist_files)} undistorted images...")

log("[INFO] Pre-scanning all images to determine dominant object class...")
_yolo_cache = {}
_class_votes = []
for _fname in undist_files:
    _img = cv2.imread(os.path.join(UNDISTORTED_DIR, _fname))
    if _img is None:
        _yolo_cache[_fname] = None
        continue
    _res = model.predict(_img, conf=CONF_THRESHOLD, retina_masks=True, verbose=False)[0]
    _cls, _scores, _counts = infer_object_class(_res, class_names)
    _yolo_cache[_fname] = (_res, _cls, _scores, _counts)
    if _cls and _cls != "ambiguous":
        _class_votes.append(_cls)

if _class_votes:
    _tally = Counter(_class_votes)
    dominant_class = _tally.most_common(1)[0][0]
    log(f"[INFO] Class vote tally: {dict(_tally)}")
else:
    dominant_class = "ATTACHMENT"
    log("[WARN] No unambiguous class votes found; defaulting to ATTACHMENT")

p_inv_global = P_INV_MAP.get(dominant_class, DEFAULT_P_INV)
p_inv_class_name = dominant_class if dominant_class in P_INV_MAP else f"DEFAULT (ATTACHMENT)"
log(f"[INFO] Dominant class: {dominant_class} — using P_INV '{p_inv_class_name}' for ALL frames")

for idx, fname in enumerate(undist_files, 1):
    base = os.path.splitext(fname)[0]
    log(f"\n{'─'*50}\n[PROCESS] ({idx}/{len(undist_files)}) {fname}")

    img_bgr = cv2.imread(os.path.join(UNDISTORTED_DIR, fname))
    if img_bgr is None:
        log(f"[WARN] Failed to read: {fname}"); continue

    cv2.imwrite(os.path.join(IMAGES_DIR, f"{base}.jpg"), img_bgr)

    _cached = _yolo_cache.get(fname)
    if _cached is None:
        log(f"[WARN] No cached YOLO result for: {fname}"); continue
    result, obj_class, scores, counts = _cached
    height, width = img_bgr.shape[:2]

    detection_vis = result.plot()
    cv2.imwrite(os.path.join(DETECTIONS_DIR, f"{base}_detection.jpg"), detection_vis)
    cv2.imwrite(os.path.join(SEGS_DIR, f"{base}_segmentation.jpg"), detection_vis)

    if not result.boxes or len(result.boxes) == 0:
        log(f"[STATUS] {base}: no_detection"); continue
    if not result.masks or len(result.masks.data) == 0:
        log(f"[STATUS] {base}: no_mask"); continue

    log(f"[YOLO] Detections: {len(result.boxes)}, Masks: {len(result.masks.data)}")

    geo = get_geometry_info(obj_class)

    log(f"[P_INV] Using P_INV for dominant class: {dominant_class} (projection_matrix_used='{p_inv_class_name}')")
    log(f"[YOLO] Class={obj_class}, Scores=[{fmt_scores(scores)}], Counts=[{fmt_counts(counts)}], Geo={geo['geometry_type']}")

    masks_np = result.masks.data.cpu().numpy().astype(np.uint8)
    if masks_np.shape[1:] != (height, width):
        masks_np = np.stack([
            cv2.resize(m, (width, height), interpolation=cv2.INTER_NEAREST)
            for m in masks_np
        ])
    binary_mask = (masks_np.max(axis=0) * 255).astype(np.uint8)
    binary_mask = clean_mask(binary_mask)
    cv2.imwrite(os.path.join(MASKS_DIR, f"{base}.png"), binary_mask)

    meas = measure_mask_projective(binary_mask, p_inv_global)
    if meas is None:
        log(f"[STATUS] {base}: no_valid_object_contour")
        continue

    shape_assumption = geo["geometry_type"]
    height_assumption = geo["height_assumption"]
    height_mm = meas["width_mm"] if shape_assumption == "cylindrical" else None

    title = (f"L={meas['length_mm']:.4f} mm\nW={meas['width_mm']:.4f} mm\n"
             f"H={'N/A' if height_mm is None else f'{height_mm:.4f} mm'}\n"
             f"A={meas['area_mm2']:.4f} mm^2")
    vis = draw_measurement_visual(img_bgr, meas, obj_class, geo, title_text=title)
    cv2.imwrite(os.path.join(MEAS_VIS_DIR, f"{base}_measurement.jpg"), vis)

    csv_rows.append([
        base,
        obj_class or "",
        p_inv_class_name,
        "",  # gmm_filter — filled after GMM runs
        f"{meas['length_px']:.4f}",
        f"{meas['width_px']:.4f}",
        f"{meas['length_mm']:.4f}",
        f"{meas['width_mm']:.4f}",
        f"{height_mm:.4f}" if height_mm is not None else "N/A",
        f"{meas['mask_area_px']:.4f}",
        f"{meas['area_mm2']:.4f}"
    ])
    successful_measurements.append({
        "object_class": obj_class, "geometry_type": shape_assumption,
        "height_assumption": height_assumption,
        "length_mm": meas["length_mm"], "width_mm": meas["width_mm"],
        "height_mm": height_mm, "area_mm2": meas["area_mm2"]
    })
    log(f"[OK] {base}: Class={obj_class}, Shape={shape_assumption}, HeightRule={height_assumption}, "
        f"L={meas['length_mm']:.4f}mm, W={meas['width_mm']:.4f}mm, "
        f"H={'N/A' if height_mm is None else f'{height_mm:.4f}'}mm, "
        f"A={meas['area_mm2']:.4f}mm², Occ={meas['occupancy']:.4f}")

elapsed = time.time() - overall_start_time

# ── GMM anomaly filter ─────────────────────────────────────────────────────
log("\n[INFO] Running GMM anomaly filter on collected measurements...")
gmm_valid, gmm_k, gmm_log, gmm_valid_mean = gmm_anomaly_filter(successful_measurements)
for line in gmm_log:
    log(line)

for i, row in enumerate(csv_rows):
    row[3] = "included" if gmm_valid[i] else "excluded"

with open(csv_path, "a", newline="") as f:
    writer = csv.writer(f)
    writer.writerows(csv_rows)
    if gmm_valid_mean is not None:
        writer.writerow(["gmm_valid_comp_mean", "", "", "", "", "",
                         f"{gmm_valid_mean[0]:.4f}", f"{gmm_valid_mean[1]:.4f}", "", "", ""])
    writer.writerow(["total_runtime_s", f"{elapsed:.2f}", "", "", "", "", "", "", "", "", ""])

print("\n================ FINAL RESULT ================", flush=True)

if successful_measurements:
    filtered = [m for m, ok in zip(successful_measurements, gmm_valid) if ok]
    summary_src = filtered if filtered else successful_measurements
    if not filtered:
        log("[WARN] GMM filter excluded all points — summary computed from unfiltered data")

    lengths = [m["length_mm"] for m in summary_src]
    widths  = [m["width_mm"]  for m in summary_src]
    heights = [m["height_mm"] for m in summary_src if m["height_mm"] is not None]
    areas   = [m["area_mm2"]  for m in summary_src]

    class_tally  = Counter(m["object_class"] or "unknown" for m in summary_src)
    dominant_class = class_tally.most_common(1)[0][0]
    dominant_geo = get_geometry_info(dominant_class)

    print(f"Frames measured    : {len(successful_measurements)}", flush=True)
    print(f"GMM k selected     : {gmm_k}", flush=True)
    print(f"GMM kept / excluded: {len(filtered)} / {len(successful_measurements) - len(filtered)}", flush=True)
    if gmm_valid_mean is not None:
        print(f"GMM valid comp mean: length={gmm_valid_mean[0]:.4f} mm  width={gmm_valid_mean[1]:.4f} mm", flush=True)
    print(f"Dominant class     : {dominant_class}", flush=True)
    print(f"Generalized shape  : {dominant_geo['geometry_type']}", flush=True)
    print(f"Height assumption  : {dominant_geo['height_assumption']}", flush=True)
    print(f"Length             : {np.mean(lengths):.4f} mm", flush=True)
    print(f"Width              : {np.mean(widths):.4f} mm", flush=True)
    if dominant_geo['geometry_type'] == "cylindrical" and heights:
        print(f"Height             : {np.mean(heights):.4f} mm", flush=True)
    else:
        print(f"Height             : N/A", flush=True)
    print(f"Area               : {np.mean(areas):.4f} mm^2", flush=True)
else:
    print("No valid measurements obtained.", flush=True)

print(f"Overall runtime    : {elapsed:.2f} s", flush=True)
print("==============================================\n", flush=True)