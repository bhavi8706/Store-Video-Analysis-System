
# 🏬 Store Video Analysis System

An AI-powered video analytics system that detects faces from store surveillance videos and predicts **age, gender, and emotion** using deep learning models.

This system helps retail businesses analyze customer demographics and behavioral patterns using Computer Vision.

---

## 🚀 Features

- 🎥 Extract frames from video input
- 🧠 Face detection using YOLO (Ultralytics)
- 👤 Age prediction
- 🚻 Gender classification
- 🙂 Emotion detection
- 📊 Structured output generation
- ⚡ Near real-time processing capability

---

## 🛠️ Tech Stack

- Python
- OpenCV
- Ultralytics YOLO
- CNN (Convolutional Neural Networks)
- Caffe Model (.caffemodel)
- NumPy
- Pandas

---

## 🏗️ System Workflow

1. Input store surveillance video
2. Extract frames
3. Detect faces using YOLO
4. Crop detected faces
5. Predict:
   - Age
   - Gender
   - Emotion
6. Display and store results

---

## 📂 Project Structure

```
Store-Video-Analysis-System/
│
├── src/
├── models/
├── output/
├── requirements.txt
├── README.md
└── .gitignore
```

---

## 📦 Installation

### 1️⃣ Clone the repository

```bash
git clone https://github.com/yourusername/Store-Video-Analysis-System.git
cd Store-Video-Analysis-System
```

### 2️⃣ Install dependencies

```bash
pip install -r requirements.txt
```

---

## 🧠 Model Information
[https://drive.google.com/drive/u/0/folders/1sv3ocYA9s3hIY9Kd-5IHzjplfi25kfWu]

This project uses:

- Ultralytics YOLO for face detection
- Pretrained CNN model for age prediction
- Pretrained / custom model for gender and emotion classification

⚠️ Trained model weights are NOT included in this repository due to GitHub file size limitations.

Download model files from:
(Add your Google Drive / Hugging Face link here)

After downloading, place them inside:

```
models/
```

---

## 📊 Output

- Annotated video frames
- Age group prediction
- Gender prediction
- Emotion detection
- Structured logs (optional CSV output)

---

## 💼 Real-World Applications

- Retail customer analytics
- Store engagement tracking
- Demographic analysis
- Smart surveillance systems
- Behavioral pattern monitoring

---

## 🔮 Future Improvements

- Real-time analytics dashboard
- Heatmap visualization
- Customer counting system
- Cloud deployment (AWS / GCP)
- Model performance optimization

---

## 👨‍💻 Author

Bhavjaldeep Singh  
B.E. Computer Science Engineering  
Chandigarh University  

---

## ⭐ If you found this project useful, consider giving it a star!

