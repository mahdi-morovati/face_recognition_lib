# app.py
import os
from flask import Flask, render_template, request, redirect, url_for
import cv2
import face_recognition
import pickle
from werkzeug.utils import secure_filename
import subprocess
import sys  # اضافه شد

app = Flask(__name__)
UPLOAD_FOLDER = "static/uploads/"
app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER

# لود داده‌های آموزش‌دیده
with open("encodings.pickle", "rb") as f:
    data = pickle.load(f)


@app.route("/")
def index():
    return render_template("index.html")

@app.route("/open_webcam")
def open_webcam():
    # مسیر دقیق پایتون محیط مجازی را می‌گیریم
    python_path = sys.executable

    # اجرای اسکریپت وبکم با همان پایتون محیط مجازی
    subprocess.Popen([python_path, "webcam.py"])

    return redirect(url_for("index"))

@app.route("/upload", methods=["POST"])
def upload():
    if "file" not in request.files:
        return redirect(request.url)
    file = request.files["file"]
    if file.filename == "":
        return redirect(request.url)

    filename = secure_filename(file.filename)
    filepath = os.path.join(app.config["UPLOAD_FOLDER"], filename)
    file.save(filepath)

    # تشخیص چهره
    image = cv2.imread(filepath)
    rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    boxes = face_recognition.face_locations(rgb, model='hog')
    encodings = face_recognition.face_encodings(rgb, boxes)

    names = []
    for encoding in encodings:
        matches = face_recognition.compare_faces(data["encodings"], encoding, tolerance=0.5)
        name = "Unknown"
        if True in matches:
            matchedIdxs = [i for (i, b) in enumerate(matches) if b]
            counts = {}
            for i in matchedIdxs:
                name = data["names"][i]
                counts[name] = counts.get(name, 0) + 1
            name = max(counts, key=counts.get)
        names.append(name)

    # کشیدن نام روی تصویر
    for ((top, right, bottom, left), name) in zip(boxes, names):
        cv2.rectangle(image, (left, top), (right, bottom), (0, 255, 0), 2)
        cv2.putText(image, name, (left, top - 10), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0, 255, 0), 2)

    result_file = "result_" + filename
    result_path = os.path.join(app.config["UPLOAD_FOLDER"], result_file)
    cv2.imwrite(result_path, image)

    return render_template("result.html", result_image='static/uploads/' + result_file, names=names)


if __name__ == "__main__":
    # Debug را True نگذارید مگر در زمان توسعه
    app.run(debug=False, host='0.0.0.0')
