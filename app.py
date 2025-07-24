from flask import Flask, render_template, request, redirect
import os
from detect import detect_objects

app = Flask(__name__)

UPLOAD_FOLDER = 'uploads'
OUTPUT_FOLDER = 'static/outputs'
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER

os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(OUTPUT_FOLDER, exist_ok=True)

@app.route('/', methods=['GET', 'POST'])
def index():
    if request.method == 'POST':
        if 'image' not in request.files or request.files['image'].filename == '':
            return redirect(request.url)

        file = request.files['image']
        prompt = request.form.get('prompt', '').strip().lower()

        filepath = os.path.join(app.config['UPLOAD_FOLDER'], file.filename)
        file.save(filepath)

        image_filename = file.filename
        prompt_img, all_img, labels = detect_objects(filepath, image_filename, prompt)

        return render_template('result.html', 
                               prompt=prompt, 
                               labels=labels, 
                               prompt_img=prompt_img, 
                               all_img=all_img)

    return render_template('index.html')

if __name__ == '__main__':
    app.run(debug=True)
