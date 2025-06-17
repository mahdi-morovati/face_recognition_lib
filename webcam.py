# webcam.py
import face_recognition
import cv2
import pyttsx3
import pickle

# خواندن چهره‌های از پیش ثبت‌شده
with open("encodings.pickle", "rb") as f:
    data = pickle.load(f)

# تنظیم موتور صوت
engine = pyttsx3.init()

# استفاده از دوربین پیش‌فرض (مثلاً DroidCam: معمولا شماره 1)
cap = cv2.VideoCapture(1)

print("DroidCam فعال شد")

while True:
    ret, frame = cap.read()
    if not ret:
        break

    # تشخیص چهره
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    boxes = face_recognition.face_locations(rgb)
    encodings = face_recognition.face_encodings(rgb, boxes)

    names = []

    for encoding in encodings:
        matches = face_recognition.compare_faces(data["encodings"], encoding)
        name = "Unknown"

        if True in matches:
            matchedIdxs = [i for (i, b) in enumerate(matches) if b]
            counts = {}
            for i in matchedIdxs:
                name = data["names"][i]
                counts[name] = counts.get(name, 0) + 1
            name = max(counts, key=counts.get)

        names.append(name)
        print("شناسایی شد :", name)
        engine.say(f'{name} شناسایی شد')
        engine.runAndWait()

    # رسم کادر دور چهره
    for ((top, right, bottom, left), name) in zip(boxes, names):
        cv2.rectangle(frame, (left, top), (right, bottom), (0, 255, 0), 2)
        cv2.putText(frame, name, (left, top - 10), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0, 255, 0), 2)

    # نمایش نتیجه
    cv2.imshow("DroidCam - face recognition", frame)

    if cv2.waitKey(1) == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()
