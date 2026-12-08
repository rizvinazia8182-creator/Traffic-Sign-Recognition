from pathlib import Path
import numpy as np
import torch
import matplotlib.pyplot as plt
import torch.nn as nn
# Locate the main project folder.
PROJECT_ROOT = Path(__file__).resolve().parent.parent

# Locate the prepared test dataset.
DATA_FILE = PROJECT_ROOT / "data" / "processed" / "gtsrb_split.npz"

# Locate the trained CNN model.
MODEL_FILE = PROJECT_ROOT / "models" / "gtsrb_cnn_best.pth"

# Select GPU if available; otherwise use CPU.
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

print("Selected device:", DEVICE)
# Load the prepared test images and their actual labels.
with np.load(DATA_FILE) as data:
    X_test = data["X_test"]
    y_test = data["y_test"]

# Display the dimensions of the test dataset.
print("Test images shape:", X_test.shape)
print("Test labels shape:", y_test.shape)
# Define the same CNN architecture used during training.
class TrafficSignCNN(nn.Module):

    def __init__(self, num_classes=43):
        super().__init__()

        self.features = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2)
        )

        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128 * 4 * 4, 128),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(128, num_classes)
        )

    def forward(self, x):
        x = self.features(x)
        x = self.classifier(x)
        return x
# Load the trained CNN model.
model = TrafficSignCNN(num_classes=43).to(DEVICE)

model.load_state_dict(
    torch.load(MODEL_FILE, map_location=DEVICE)
)

# Set the model to evaluation mode.
model.eval()

print("\nTrained CNN model loaded successfully.")

# Select 12 test images for prediction.
NUM_IMAGES = 12

X_sample = X_test[:NUM_IMAGES]
y_sample = y_test[:NUM_IMAGES]

# Convert images into PyTorch tensors.
# Original shape: (N, 32, 32, 3)
# CNN shape:      (N, 3, 32, 32)
images_tensor = torch.from_numpy(
    X_sample
).permute(0, 3, 1, 2).float().to(DEVICE)

# Make predictions without calculating gradients.
with torch.no_grad():
    outputs = model(images_tensor)

    probabilities = torch.softmax(outputs, dim=1)

    predicted_classes = outputs.argmax(dim=1)

    confidence_scores = probabilities.max(dim=1).values

# Move predictions to the CPU for display.
predicted_classes = predicted_classes.cpu().numpy()
confidence_scores = confidence_scores.cpu().numpy()

# Display the predictions.
plt.figure(figsize=(15, 10))

for i in range(NUM_IMAGES):

    plt.subplot(3, 4, i + 1)

    plt.imshow(X_sample[i])

    actual = int(y_sample[i])
    predicted = int(predicted_classes[i])
    confidence = confidence_scores[i] * 100

    result = "Correct" if actual == predicted else "Wrong"

    plt.title(
        f"Actual: {actual}\n"
        f"Predicted: {predicted}\n"
        f"Confidence: {confidence:.1f}%\n"
        f"{result}"
    )

    plt.axis("off")

plt.tight_layout()
plt.show()
