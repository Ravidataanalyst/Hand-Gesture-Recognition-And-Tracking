import os
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"

import cv2
import numpy as np
import tensorflow as tf
import mediapipe as mp

# Load the trained model
model = tf.keras.models.load_model('hand_gesture_mobilenet_final.h5')

gesture_labels = ['ok', 'peace', 'stop', 'like', 'dislike', 'no', 'yes']  # Update based on your dataset classes

# MediaPipe setup
mp_drawing = mp.solutions.drawing_utils
mp_hands_module = mp.solutions.hands
mp_hands = mp_hands_module.Hands(static_image_mode=False, max_num_hands=1, min_detection_confidence=0.7)

def predict_gesture(frame):
    image = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = mp_hands.process(image)

    if results.multi_hand_landmarks:
        for hand_landmarks in results.multi_hand_landmarks:
            mp_drawing.draw_landmarks(frame, hand_landmarks, mp_hands_module.HAND_CONNECTIONS)

            # Prepare landmarks for prediction
            landmark_array = np.array([[lm.x, lm.y, lm.z] for lm in hand_landmarks.landmark]).flatten()
            landmark_array = np.expand_dims(landmark_array, axis=0)

            if landmark_array.shape[1] != 63:
                return "none", (0, 0)

            try:
                prediction = model.predict(landmark_array)[0]
                gesture = gesture_labels[np.argmax(prediction)]

                # Get index fingertip coordinates (landmark 8)
                h, w, _ = frame.shape
                index_finger = hand_landmarks.landmark[8]
                x = int(index_finger.x * w)
                y = int(index_finger.y * h)

                return gesture, (x, y)

            except Exception as e:
                print(f"Prediction error: {e}")
                return "none", (0, 0)

    return "none", (0, 0)
