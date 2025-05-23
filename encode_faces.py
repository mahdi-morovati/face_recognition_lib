# encode_faces.py
import os
import pickle
import cv2
import face_recognition

dataset_path = "dataset"
encoding_file = "encodings.pickle"

known_encodings = []
known_names = []

print("[INFO] Scanning dataset...")

for person_name in os.listdir(dataset_path):
    person_dir = os.path.join(dataset_path, person_name)
    if not os.path.isdir(person_dir):
        continue

    for filename in os.listdir(person_dir):
        image_path = os.path.join(person_dir, filename)
        image = cv2.imread(image_path)
        if image is None:
            continue

        rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        boxes = face_recognition.face_locations(rgb, model="hog")
        encodings = face_recognition.face_encodings(rgb, boxes)

        for encoding in encodings:
            known_encodings.append(encoding)
            known_names.append(person_name)

print(f"[INFO] Found {len(known_encodings)} face encodings.")
print("[INFO] Saving to pickle file...")

with open(encoding_file, "wb") as f:
    pickle.dump({"encodings": known_encodings, "names": known_names}, f)

print("[INFO] Done.")
