Prompt-Guided Object Detection

This is a web-based application that uses a YOLO object detection model to detect and label objects in uploaded images, guided by text prompts entered by the user.

Features:
- Upload images through a simple interface
- Enter prompts like "car" or "traffic lights" etc.
- Uses YOLO for backend object detection logic
- Frontend built using HTML templates (landing and result pages)

Technologies Used:
- Python
- YOLO (via PyTorch)
- Flask (for backend)
- HTML/CSS

Installation:
1. Clone this repository:
   git clone https://github.com/adithya-damagari/prompt-guided-object-detection.git
   cd prompt-guided-object-detection

2. Create and activate a virtual environment:
   python -m venv venv
   source venv/bin/activate    (or use venv\Scripts\activate on Windows)

3. Install dependencies:
   pip install -r requirements.txt

Running the App:
1. Run the Flask app:
   python app.py

2. Open your browser and go to:
   http://localhost:5000

3. Upload an image and enter your prompt to see detection results.

Project Structure:
- app.py        : main Flask application
- detect.py     : object detection logic using YOLO
- templates/    : HTML templates for landing and result pages
- static/       : (optional) static files like CSS or JS
- requirements.txt : Python dependencies

License:
This project is licensed under the MIT License.

Acknowledgements:
- Ultralytics YOLO
- Flask and PyTorch communities
