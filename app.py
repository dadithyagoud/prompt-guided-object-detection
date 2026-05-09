from flask import Flask, render_template, request
import os
from detect import detect_objects, detection_history

app = Flask(__name__)

UPLOAD_FOLDER = 'uploads'
OUTPUT_FOLDER = 'static/outputs'
ALLOWED_EXTENSIONS = {'jpg', 'jpeg', 'png'}

app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER

os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(OUTPUT_FOLDER, exist_ok=True)


def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS


@app.route('/', methods=['GET', 'POST'])
def index():
    if request.method == 'POST':
        prompt     = request.form.get('prompt', '').strip().lower()
        confidence = float(request.form.get('confidence', 0.25))
        image_url  = request.form.get('image_url', '').strip()
        model_name = request.form.get('model', 'yolov5s')   # NEW: model selector

        # --- URL input path ---
        if image_url:
            try:
                prompt_img, all_img, heatmap_img, labels, label_counts, conf_scores = detect_objects(
                    image_url, 'url_input.jpg', prompt, confidence, model_name
                )
            except Exception as e:
                return render_template('index.html', error=f"Detection failed: {str(e)}")

        # --- File upload path ---
        else:
            if 'image' not in request.files or request.files['image'].filename == '':
                return render_template('index.html', error="Please upload an image or provide a URL.")

            file = request.files['image']

            if not allowed_file(file.filename):
                return render_template('index.html', error="Only JPG and PNG images are supported.")

            filepath = os.path.join(app.config['UPLOAD_FOLDER'], file.filename)
            file.save(filepath)

            try:
                prompt_img, all_img, heatmap_img, labels, label_counts, conf_scores = detect_objects(
                    filepath, file.filename, prompt, confidence, model_name
                )
            except Exception as e:
                return render_template('index.html', error=f"Detection failed: {str(e)}")

        no_results = prompt != '' and len(labels) == 0

        return render_template('result.html',
                               prompt=prompt,
                               labels=labels,
                               label_counts=label_counts,
                               conf_scores=conf_scores,
                               prompt_img=prompt_img,
                               all_img=all_img,
                               heatmap_img=heatmap_img,
                               no_results=no_results,
                               confidence=confidence,
                               model_name=model_name)

    return render_template('index.html', error=None)


@app.route('/history')
def history():
    return render_template('history.html', history=detection_history)


if __name__ == '__main__':
    app.run(host='0.0.0.0', port=7860)