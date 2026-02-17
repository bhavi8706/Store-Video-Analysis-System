import os
import cv2
from ultralytics import YOLO

# Loading YOLO face detection model
model = YOLO("models\yolo-face.pt")

# Input/output paths
input_folder = "outputs/frames"
output_folder = "extracted_faces"
os.makedirs(output_folder, exist_ok=True)

# Loop over each image
for img_name in os.listdir(input_folder):
    if not img_name.lower().endswith(('.jpg', '.jpeg', '.png')):
        continue

    img_path = os.path.join(input_folder, img_name)
    img = cv2.imread(img_path)

    if img is None:
        print(f"[Warning] Skipping unreadable file: {img_name}")
        continue

    # Detect faces using YOLO
    results = model(img, conf=0.4)[0]  # Adjust confidence threshold if needed

    if not results.boxes:
        print(f"[Info] No face found in {img_name}")
        continue

    for i, box in enumerate(results.boxes):
        x1, y1, x2, y2 = map(int, box.xyxy[0])
        face_crop = img[y1:y2, x1:x2]

        face_filename = f"{os.path.splitext(img_name)[0]}_face_{i+1}.jpg"
        cv2.imwrite(os.path.join(output_folder, face_filename), face_crop)

    print(f"[Done] Faces extracted from {img_name}")
