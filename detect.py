import os
import cv2
import torch

def detect_objects(filepath, filename, prompt):
    # Load pretrained YOLOv5s model
    model = torch.hub.load('ultralytics/yolov5', 'yolov5s', pretrained=True)
    results = model(filepath)

    # Get detection results as a pandas DataFrame
    df = results.pandas().xyxy[0]

    # Load original image
    image = cv2.imread(filepath)

    # Create two copies of the image
    image_all = image.copy()
    image_prompt = image.copy()

    # Draw all detections on image_all
    for _, row in df.iterrows():
        x1, y1, x2, y2 = map(int, [row['xmin'], row['ymin'], row['xmax'], row['ymax']])
        label = row['name']
        cv2.rectangle(image_all, (x1, y1), (x2, y2), (255, 0, 0), 2)
        cv2.putText(image_all, label, (x1, y1 - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 0, 0), 2)

    # Filter detections based on user prompt (e.g., "car")
    filtered = df[df['name'].str.lower() == prompt] if prompt else df

    # Draw only prompt-specified objects on image_prompt
    for _, row in filtered.iterrows():
        x1, y1, x2, y2 = map(int, [row['xmin'], row['ymin'], row['xmax'], row['ymax']])
        label = row['name']
        cv2.rectangle(image_prompt, (x1, y1), (x2, y2), (0, 255, 0), 2)
        cv2.putText(image_prompt, label, (x1, y1 - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)

    # Prepare output file paths
    prompt_img_name = f'prompt_{filename}'
    all_img_name = f'all_{filename}'
    prompt_img_path = os.path.join('static/outputs', prompt_img_name)
    all_img_path = os.path.join('static/outputs', all_img_name)

    # Save images
    cv2.imwrite(prompt_img_path, image_prompt)
    cv2.imwrite(all_img_path, image_all)

    # Return paths in URL-accessible format
    return f'/static/outputs/{prompt_img_name}', f'/static/outputs/{all_img_name}', filtered['name'].tolist()
