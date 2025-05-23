# recognize_faces_live.py
import cv2
import face_recognition
import pickle

# لود داده‌های آموزش‌دیده
with open("encodings.pickle", "rb") as f:
    data = pickle.load(f)

# راه‌اندازی وب‌کم
video_stream = cv2.VideoCapture(0)

print("[INFO] Starting video stream. Press 'q' to exit.")

while True:
    ret, frame = video_stream.read()
    if not ret:
        break

    # تغییر اندازه برای افزایش سرعت
    small_frame = cv2.resize(frame, (0, 0), fx=0.25, fy=0.25)
    rgb_small = cv2.cvtColor(small_frame, cv2.COLOR_BGR2RGB)

    boxes = face_recognition.face_locations(rgb_small, model="hog")
    encodings = face_recognition.face_encodings(rgb_small, boxes)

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

    for ((top, right, bottom, left), name) in zip(boxes, names):
        # بازگرداندن سایز به حالت واقعی
        top *= 4
        right *= 4
        bottom *= 4
        left *= 4

        cv2.rectangle(frame, (left, top), (right, bottom), (0, 255, 0), 2)
        cv2.putText(frame, name, (left, top - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0, 255, 0), 2)

    cv2.imshow("Live Face Recognition", frame)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

video_stream.release()
cv2.destroyAllWindows()
