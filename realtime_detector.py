import cv2
import numpy as np
from tensorflow.keras.models import load_model
from sklearn.preprocessing import LabelBinarizer

# Load the trained model
model = load_model("sign_language_model.h5")

# Recreate labels
labels = list("ABCDEFGHIKLMNOPQRSTUVWXY")  # J and Z are skipped
lb = LabelBinarizer()
lb.fit(range(len(labels)))

# Start webcam
cap = cv2.VideoCapture(0)
if not cap.isOpened():
    print("❌ Webcam not accessible")
    exit()
else:
    print("✅ Webcam connected")

print("Press 'q' to quit...")

while True:
    ret, frame = cap.read()
    if not ret:
        print("❌ Failed to grab frame")
        break

    # Define a square region in center
    x1, y1, x2, y2 = 100, 100, 328, 328
    roi = frame[y1:y2, x1:x2]

    # Preprocess for model
    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    resized = cv2.resize(gray, (28, 28))
    normalized = resized / 255.0
    reshaped = normalized.reshape(1, 28, 28, 1)

    # Prediction
    prediction = model.predict(reshaped)
    confidence = np.max(prediction)
    predicted_index = np.argmax(prediction)

    if confidence > 0.85:
        predicted_letter = labels[predicted_index]
    else:
        predicted_letter = "..."

    # Draw rectangle and prediction on frame
    cv2.rectangle(frame, (x1, y1), (x2, y2), (255, 0, 0), 2)
    cv2.putText(frame, f'Prediction: {predicted_letter}', (x1, y1 - 10),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

    # Show frame
    cv2.imshow("Sign Language Detector", frame)

    # Exit with 'q'
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# Clean up
cap.release()
cv2.destroyAllWindows()
