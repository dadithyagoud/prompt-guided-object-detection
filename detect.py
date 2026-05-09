import os
import cv2
import uuid
from collections import Counter
from ultralytics import YOLO

# Load model once at startup, not on every request
model = YOLO('yolov5s.pt')


def detect_objects(source, filename, prompt, confidence=0.25):
    """
    source     : local filepath or image URL
    filename   : used for naming output files
    prompt     : comma-separated object labels to filter (empty = show all)
    confidence : minimum confidence threshold (0.0 - 1.0)
    """

    # Run inference — YOLO accepts both file paths and URLs directly
    results = model(source, conf=confidence)[0]

    # If source is a URL, use the image YOLO already loaded internally
    if source.startswith('http://') or source.startswith('https://'):
        image = results.orig_img
    else:
        image = cv2.imread(source)
        if image is None:
            raise ValueError("Could not read image. File may be corrupted or unsupported.")

    image_all = image.copy()
    image_prompt = image.copy()

    labels_found = []
    prompts = [p.strip().lower() for p in prompt.split(',')] if prompt else []

    for box in results.boxes:
        x1, y1, x2, y2 = map(int, box.xyxy[0])
        label = model.names[int(box.cls[0])]
        conf = float(box.conf[0])
        display = f"{label} {conf:.2f}"

        # Draw all detections on image_all
        cv2.rectangle(image_all, (x1, y1), (x2, y2), (255, 0, 0), 2)
        cv2.putText(image_all, display, (x1, y1 - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 0, 0), 2)

        # Draw only prompt-matching detections on image_prompt
        if not prompts or any(p in label.lower() for p in prompts):
            cv2.rectangle(image_prompt, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(image_prompt, display, (x1, y1 - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)
            labels_found.append(label)

    # Use a unique name to avoid collisions between uploads
    unique_id = uuid.uuid4().hex[:8]
    base_name = os.path.splitext(filename)[0]
    prompt_img_name = f'prompt_{unique_id}_{base_name}.jpg'
    all_img_name = f'all_{unique_id}_{base_name}.jpg'

    cv2.imwrite(os.path.join('static/outputs', prompt_img_name), image_prompt)
    cv2.imwrite(os.path.join('static/outputs', all_img_name), image_all)

    # Clean up uploaded file after processing (skip for URLs)
    if not source.startswith('http'):
        try:
            os.remove(source)
        except Exception:
            pass

    # Count how many of each label were found e.g. {'car': 3, 'person': 2}
    label_counts = dict(Counter(labels_found))

    return (
        f'/static/outputs/{prompt_img_name}',
        f'/static/outputs/{all_img_name}',
        labels_found,
        label_counts
    )