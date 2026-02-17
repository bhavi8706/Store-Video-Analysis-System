import os
import cv2
import csv
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models, transforms
from PIL import Image

# Emotion labels
emotion_labels = ['Angry', 'Disgust', 'Fear', 'Happy', 'Sad', 'Surprise', 'Neutral']

# Use pretrained resnet18
model = models.resnet18(weights='IMAGENET1K_V1')  # No more "pretrained=True"
model.fc = nn.Linear(model.fc.in_features, len(emotion_labels))
model.eval()

# You can skip loading weights unless you've fine-tuned it before
# model.load_state_dict(torch.load("your_finetuned_emotion_model.pt"))

# Transform
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406],
                         [0.229, 0.224, 0.225])
])

# Paths
faces_folder = "extracted_faces"
output_folder = "outputs/emotions"
os.makedirs(output_folder, exist_ok=True)
output_csv = os.path.join(output_folder, "emotions_results.csv")

# Run on all images
with open(output_csv, mode='w', newline='') as file:
    writer = csv.writer(file)
    writer.writerow(['Image', 'Predicted Emotion'])

    for image_name in os.listdir(faces_folder):
        if not image_name.lower().endswith(('.jpg', '.jpeg', '.png')):
            continue

        image_path = os.path.join(faces_folder, image_name)
        image = cv2.imread(image_path)
        if image is None:
            print(f"[ERROR] Cannot read {image_name}")
            continue

        try:
            pil_img = Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
            input_tensor = transform(pil_img).unsqueeze(0)

            with torch.no_grad():
                output = model(input_tensor)
                prediction = F.softmax(output, dim=1)
                emotion_idx = torch.argmax(prediction).item()
                emotion = emotion_labels[emotion_idx]

            # Save results
            writer.writerow([image_name, emotion])

            annotated = image.copy()
            cv2.putText(annotated, emotion, (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 0, 0), 2)
            cv2.imwrite(os.path.join(output_folder, image_name), annotated)
            print(f"[OK] {image_name}: {emotion}")

        except Exception as e:
            print(f"[ERROR] Failed on {image_name}: {e}")
