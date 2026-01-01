import cv2
import numpy as np
from tensorflow.keras.models import load_model
import matplotlib.pyplot as plt

# -------------------------------
# 1️⃣ Load trained model
# -------------------------------
model = load_model('saved_model/digit_model.h5')

# -------------------------------
# 2️⃣ Load custom image
# -------------------------------
img_path = r'saved_model\digit.png'  # Use raw string for Windows
img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)

if img is None:
    print("Image not found! Please save your test digit as 'digit.png'")
    exit()

# Resize to 28x28
img = cv2.resize(img, (28,28))

# Invert colors if background is white
img = 255 - img

# Normalize
img = img.astype('float32') / 255.0

# Reshape for model
img = img.reshape(1,28,28,1)

# -------------------------------
# 3️⃣ Predict
# -------------------------------
prediction = model.predict(img)
digit = np.argmax(prediction)
print(f"Predicted Digit: {digit}")

# -------------------------------
# 4️⃣ Optional: Show image
# -------------------------------
plt.imshow(img.reshape(28,28), cmap='gray')
plt.title(f"Predicted Digit: {digit}")
plt.axis('off')
plt.show()
