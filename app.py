from flask import Flask, render_template, Response
import cv2
from predict import predict_gesture
import numpy as np
import time
import atexit

app = Flask(__name__)
cap = cv2.VideoCapture(0)

draw_mode = False
canvas = np.zeros((480, 640, 3), dtype=np.uint8)

def generate_frames():
    global draw_mode, canvas

    while True:
        success, frame = cap.read()
        if not success:
            break

        frame = cv2.flip(frame, 1)
        gesture, (x, y) = predict_gesture(frame)

        if gesture == "peace":
            draw_mode = True
        elif gesture == "stop":
            draw_mode = False
        elif gesture == "ok":
            canvas = np.zeros_like(canvas)

        if draw_mode:
            cv2.circle(canvas, (x, y), 5, (0, 255, 0), -1)

        frame = cv2.add(frame, canvas)
        _, buffer = cv2.imencode('.jpg', frame)
        frame = buffer.tobytes()

        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + frame + b'\r\n')

        time.sleep(0.01)

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/video')
def video():
    return Response(generate_frames(), mimetype='multipart/x-mixed-replace; boundary=frame')

@atexit.register
def cleanup():
    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    app.run(debug=True)
