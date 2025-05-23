# recognize_faces_image.py
import face_recognition
import pickle
import cv2
import sys

# لود فایل کدینگ
with open("encodings.pickle", "rb") as f:
    data = pickle.load(f)

# بارگذاری عکس تست
image_path = ".\dataset\Mahdi_Morovati\Mahdi_Morovati_0001.jpg"  # این مسیر رو به عکس مورد نظرت تغییر بده
image = cv2.imread(image_path)
rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

# پیدا کردن چهره‌ها
boxes = face_recognition.face_locations(rgb, model="hog")
encodings = face_recognition.face_encodings(rgb, boxes)

# نام‌گذاری چهره‌ها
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

# نمایش نتایج
for ((top, right, bottom, left), name) in zip(boxes, names):
    cv2.rectangle(image, (left, top), (right, bottom), (0, 255, 0), 2)
    cv2.putText(image, name, (left, top - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0, 255, 0), 2)

cv2.imshow("Image", image)
cv2.waitKey(0)
cv2.destroyAllWindows()
