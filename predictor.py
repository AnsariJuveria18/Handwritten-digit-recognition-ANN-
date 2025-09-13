# webcam_digit_recognition.py

import numpy as np
import cv2
from tensorflow.keras.models import load_model

# Load model
model = load_model("model.h5")

# Start webcam
cap = cv2.VideoCapture(0)
print("Press 'q' to quit")

while True:
    ret, frame = cap.read()
    frame = cv2.flip(frame, 1)  # Flip for mirror viewq
    if not ret:
        continue

    # Draw rectangle on screen
    cv2.rectangle(frame, (100, 100), (300, 300), (255, 0, 0), 2)
    roi = frame[100:300, 100:300]

    # Preprocessing
    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (15, 15), 0)
    _, thresh = cv2.threshold(blur, 70, 255, cv2.THRESH_BINARY_INV)  # Binarize and invert

    # Resize and reshape
    resized = cv2.resize(thresh, (28, 28))
    normalized = resized / 255.0
    reshaped = normalized.reshape(1, 28, 28)

    # Predict
    pred = model.predict(reshaped, verbose=0)
    digit = np.argmax(pred)
    confidence = np.max(pred)

    # Display prediction
    cv2.putText(frame, f'Prediction: {digit} ({confidence*100:.2f}%)',
                (80, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)

    # Display window
    cv2.imshow("Digit Recognition", frame)
    cv2.imshow("Processed Input", thresh)

    # Exit on 'q'
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()