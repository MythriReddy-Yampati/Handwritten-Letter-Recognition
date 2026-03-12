import cv2
import numpy as np
from tensorflow.keras.models import load_model

print("Loading trained model...")

model = load_model("models/handwritten_letter_model.h5")


def preprocess(img):

    img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    img = cv2.bitwise_not(img)

    _, img = cv2.threshold(img, 100, 255, cv2.THRESH_BINARY)

    coords = cv2.findNonZero(img)

    if coords is None:
        return None

    x, y, w, h = cv2.boundingRect(coords)

    img = img[y:y+h, x:x+w]

    size = max(w, h)

    square = np.zeros((size, size), dtype="uint8")

    y_offset = (size - h) // 2
    x_offset = (size - w) // 2

    square[y_offset:y_offset+h, x_offset:x_offset+w] = img

    img = cv2.resize(square, (28, 28))

    img = img / 255.0

    img = img.reshape(1, 28, 28, 1)

    return img


path = input("Enter image path: ")

img = cv2.imread(path)

if img is None:
    print("Image not found.")
    exit()

processed = preprocess(img)

if processed is None:
    print("No letter detected.")
    exit()

prediction = model.predict(processed)

letter = chr(np.argmax(prediction) + 65)

print("Predicted Letter:", letter)