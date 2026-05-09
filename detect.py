import os
import cv2
import uuid
import numpy as np
from collections import Counter
from ultralytics import YOLO

# ── Model cache ──────────────────────────────────────────────────────────────
# We keep both models loaded so switching between them is instant.
_model_cache = {}

def _get_model(model_name: str) -> YOLO:
    if model_name not in _model_cache:
        _model_cache[model_name] = YOLO(f'{model_name}.pt')
    return _model_cache[model_name]


# ── Per-class colour ──────────────────────────────────────────────────────────
def _class_color(label: str):
    """Return a stable BGR colour for a given class label."""
    h = hash(label) % 360
    # Convert HSV → BGR so every class gets a visually distinct hue
    hsv = np.uint8([[[h // 2, 220, 220]]])   # H in [0,179] for OpenCV
    bgr = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)[0][0]
    return (int(bgr[0]), int(bgr[1]), int(bgr[2]))


# ── Detection history (in-memory, last 20 runs) ───────────────────────────────
detection_history = []   # each entry is a dict

def _add_to_history(entry: dict):
    detection_history.insert(0, entry)
    if len(detection_history) > 20:
        detection_history.pop()


# ── Main detection function ───────────────────────────────────────────────────
def detect_objects(source, filename, prompt, confidence=0.25, model_name='yolov5s'):
    """
    source      : local filepath or image URL
    filename    : used for naming output files
    prompt      : comma-separated object labels to filter (empty = show all)
    confidence  : minimum confidence threshold (0.0 – 1.0)
    model_name  : 'yolov5s' (fast) or 'yolov5m' (accurate)

    Returns
    -------
    prompt_img_path, all_img_path, heatmap_img_path,
    labels_found, label_counts, conf_scores
    """
    model = _get_model(model_name)

    # Run inference
    results = model(source, conf=confidence)[0]

    # Load image
    if source.startswith('http://') or source.startswith('https://'):
        image = results.orig_img
    else:
        image = cv2.imread(source)
        if image is None:
            raise ValueError("Could not read image. File may be corrupted or unsupported.")

    h, w = image.shape[:2]
    image_all    = image.copy()
    image_prompt = image.copy()

    # Heatmap accumulator (float32 so we can blend many boxes without clipping)
    heatmap_acc = np.zeros((h, w), dtype=np.float32)

    labels_found = []
    conf_scores  = []          # all per-box confidence values (for histogram)
    prompts = [p.strip().lower() for p in prompt.split(',')] if prompt else []

    for box in results.boxes:
        x1, y1, x2, y2 = map(int, box.xyxy[0])
        label = model.names[int(box.cls[0])]
        conf  = float(box.conf[0])
        color = _class_color(label)
        display = f"{label} {conf:.2f}"

        conf_scores.append(round(conf, 3))

        # ── All-detections image (per-class colour) ──
        cv2.rectangle(image_all, (x1, y1), (x2, y2), color, 2)
        cv2.putText(image_all, display, (x1, max(y1 - 10, 10)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.75, color, 2)

        # ── Prompt-filtered image ──
        is_match = not prompts or any(p in label.lower() for p in prompts)
        if is_match:
            cv2.rectangle(image_prompt, (x1, y1), (x2, y2), color, 2)
            cv2.putText(image_prompt, display, (x1, max(y1 - 10, 10)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.75, color, 2)
            labels_found.append(label)

        # ── Heatmap: add a filled rectangle weighted by confidence ──
        heatmap_acc[y1:y2, x1:x2] += conf

    # ── Build heatmap image ──────────────────────────────────────────────────
    if heatmap_acc.max() > 0:
        norm = (heatmap_acc / heatmap_acc.max() * 255).astype(np.uint8)
    else:
        norm = heatmap_acc.astype(np.uint8)

    heatmap_color = cv2.applyColorMap(norm, cv2.COLORMAP_JET)
    # Blend 50/50 with original so structure is still visible
    heatmap_img = cv2.addWeighted(image, 0.5, heatmap_color, 0.5, 0)

    # ── Save outputs ─────────────────────────────────────────────────────────
    unique_id  = uuid.uuid4().hex[:8]
    base_name  = os.path.splitext(filename)[0]

    prompt_img_name  = f'prompt_{unique_id}_{base_name}.jpg'
    all_img_name     = f'all_{unique_id}_{base_name}.jpg'
    heatmap_img_name = f'heat_{unique_id}_{base_name}.jpg'

    out_dir = 'static/outputs'
    cv2.imwrite(os.path.join(out_dir, prompt_img_name),  image_prompt)
    cv2.imwrite(os.path.join(out_dir, all_img_name),     image_all)
    cv2.imwrite(os.path.join(out_dir, heatmap_img_name), heatmap_img)

    # ── Clean up upload ───────────────────────────────────────────────────────
    if not source.startswith('http'):
        try:
            os.remove(source)
        except Exception:
            pass

    # ── Count labels ─────────────────────────────────────────────────────────
    label_counts = dict(Counter(labels_found))

    # ── Record history entry ─────────────────────────────────────────────────
    _add_to_history({
        'prompt':      prompt or '(all)',
        'model':       model_name,
        'confidence':  confidence,
        'label_counts': label_counts,
        'total':       len(labels_found),
        'prompt_img':  f'/static/outputs/{prompt_img_name}',
        'all_img':     f'/static/outputs/{all_img_name}',
        'heatmap_img': f'/static/outputs/{heatmap_img_name}',
    })

    return (
        f'/static/outputs/{prompt_img_name}',
        f'/static/outputs/{all_img_name}',
        f'/static/outputs/{heatmap_img_name}',
        labels_found,
        label_counts,
        conf_scores,
    )