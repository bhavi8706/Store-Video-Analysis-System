import os
import cv2
import csv
from ultralytics import YOLO

# Load YOLOv11 Face Detector
yolo_model = YOLO("models/yolov11-face.pt")

# Load Age and Gender Models
age_net = cv2.dnn.readNetFromCaffe("models/age_deploy.prototxt", "models/age_net.caffemodel")
gender_net = cv2.dnn.readNetFromCaffe("models/gender_deploy.prototxt", "models/gender_net.caffemodel")

# Age & Gender Classifications
AGE_CLASSES = ['(0-2)(4-6)', '(8-12)', '(15-20)', '(25-32)', '(38-43)', '(48-53)', '(60-100)']
GENDER_CLASSES = ['Male', 'Female']
MODEL_MEAN_VALUES = (104, 117, 123)

# Input and Output Paths
input_folder = "extracted_faces"
output_folder = "outputs/annotated"
csv_output = "outputs/results.csv"
os.makedirs(output_folder, exist_ok=True)

# CSV Header
with open(csv_output, mode='w', newline='') as file:
    writer = csv.writer(file)
    writer.writerow(["Image", "Face_Index", "Gender", "Age"])

# Process each image
for image_name in os.listdir(input_folder):
    image_path = os.path.join(input_folder, image_name)
    img = cv2.imread(image_path)
    if img is None:
        print(f"Skipping {image_name} (could not load)")
        continue

    results = yolo_model(img, verbose=False)[0]

    for i, box in enumerate(results.boxes):
        x1, y1, x2, y2 = map(int, box.xyxy[0])

        # Crop face
        face_img = img[max(0, y1):min(y2, img.shape[0]), max(0, x1):min(x2, img.shape[1])]
        if face_img.size == 0:
            continue

        # Preprocess for DNNs
        blob = cv2.dnn.blobFromImage(face_img, 1.0, (227, 227), MODEL_MEAN_VALUES, swapRB=False)

        # Gender
        gender_net.setInput(blob)
        gender_preds = gender_net.forward()
        gender = GENDER_CLASSES[gender_preds[0].argmax()]

        # Age
        age_net.setInput(blob)
        age_preds = age_net.forward()
        age = AGE_CLASSES[age_preds[0].argmax()]

        # Annotate
        label = f"{gender}, {age}"
        cv2.rectangle(img, (x1, y1), (x2, y2), (0, 255, 0), 2)
        cv2.putText(img, label, (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)

        # Log to CSV
        with open(csv_output, mode='a', newline='') as file:
            writer = csv.writer(file)
            writer.writerow([image_name, i + 1, gender, age])

    # Save annotated image
    output_path = os.path.join(output_folder, image_name)
    cv2.imwrite(output_path, img)
    print(f"Processed: {image_name}")

print("All images processed. Results saved in 'outputs/results.csv'")
