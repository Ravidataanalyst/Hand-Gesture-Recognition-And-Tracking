# ✋ Hand Gesture Recognition and Tracking

A real-time Hand Gesture Recognition and Tracking system built using Deep Learning and Computer Vision techniques. This project leverages a pre-trained MobileNet model to detect and classify hand gestures efficiently.

---

## 🚀 Project Overview

This system captures hand gestures using a webcam and processes them using a trained deep learning model to recognize different gestures in real time.

It can be used in:
- Human-Computer Interaction (HCI)
- Virtual control systems
- Accessibility tools
- Gesture-based automation

---

## 🧠 Tech Stack

- Python
- TensorFlow / Keras
- OpenCV
- Flask (for web interface)
- MobileNet (Transfer Learning)

---

## 📂 Project Structure
Hand-Gesture-Recognition-And-Tracking/
│── app.py
│── gesture.py
│── predict.py
│── hand_gesture_mobilenet_final.h5
│
├── templates/
│ └── index.html
│
├── hagrid-sample-120k-384p/
├── MNIST/
│
└── README.md


---

## ⚙️ Features

- Real-time gesture detection
- Pre-trained MobileNet model for accuracy
- Webcam-based tracking
- Flask web interface
- Lightweight and fast inference

---

## 🧪 How It Works

1. Capture live video using OpenCV
2. Detect hand region
3. Preprocess image
4. Pass to trained MobileNet model
5. Predict gesture
6. Display result in real-time

---

## ▶️ Run the Project

### Step 1: Clone Repository

```bash
git clone https://github.com/YOUR_USERNAME/Hand-Gesture-Recognition-And-Tracking.git
cd Hand-Gesture-Recognition-And-Tracking

Step 2: Install Dependencies
pip install -r requirements.txt

Step 3: Run Application
python app.py

📊 Model Info
Architecture: MobileNet
Format: .h5
Trained on gesture dataset (Hagrid / custom)

🔐 Future Improvements
Add more gesture classes
Improve accuracy with larger dataset
Deploy on cloud (AWS / GCP)
Add UI enhancements

👨‍💻 Author

Ravi
AI & Data Science Student
linkedin: https://www.linkedin.com/in/ravi-kumar-26ab08302/
mail : divyachannnn1234@gmail.com
