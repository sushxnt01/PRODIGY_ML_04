import os
import numpy as np
from PIL import Image, ImageDraw
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score
import matplotlib.pyplot as plt

# Create folders
os.makedirs("dataset/open_hand", exist_ok=True)
os.makedirs("dataset/closed_fist", exist_ok=True)

# Generate open hand image
def create_open_hand(path):
    img = Image.new("L", (64, 64), 255)
    draw = ImageDraw.Draw(img)

    # Palm
    draw.rectangle((22, 28, 42, 50), fill=100)

    # Fingers
    for i in range(5):
        x = 20 + i * 5
        draw.rectangle((x, 10, x + 3, 28), fill=100)

    img.save(path)

# Generate closed fist image
def create_closed_fist(path):
    img = Image.new("L", (64, 64), 255)
    draw = ImageDraw.Draw(img)

    draw.rectangle((18, 20, 46, 46), fill=120)

    img.save(path)

# Generate dataset
for i in range(20):
    create_open_hand(f"dataset/open_hand/open_{i}.png")
    create_closed_fist(f"dataset/closed_fist/fist_{i}.png")

# Load dataset
X = []
y = []

for file in os.listdir("dataset/open_hand"):
    img = Image.open("dataset/open_hand/" + file).resize((64, 64))
    X.append(np.array(img).flatten())
    y.append(0)

for file in os.listdir("dataset/closed_fist"):
    img = Image.open("dataset/closed_fist/" + file).resize((64, 64))
    X.append(np.array(img).flatten())
    y.append(1)

X = np.array(X)
y = np.array(y)

# Split data
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=42
)

# Train SVM model
model = SVC(kernel="linear")
model.fit(X_train, y_train)

# Predictions
y_pred = model.predict(X_test)

print("Hand Gesture Recognition Completed!")
print("Accuracy:", accuracy_score(y_test, y_pred))

# Show sample prediction
sample = X_test[0].reshape(64, 64)
prediction = model.predict([X_test[0]])[0]

label = "Open Hand" if prediction == 0 else "Closed Fist"

plt.imshow(sample, cmap="gray")
plt.title(f"Predicted Gesture: {label}")
plt.axis("off")
plt.show()