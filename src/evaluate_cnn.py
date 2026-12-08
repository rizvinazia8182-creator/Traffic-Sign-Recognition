import matplotlib.pyplot as plt
from torch.utils.data import TensorDataset, DataLoader
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

# Locate the main project folder.
PROJECT_ROOT = Path(__file__).resolve().parent.parent

# Locate the saved dataset and trained model.
DATA_FILE = PROJECT_ROOT / "data" / "processed" / "gtsrb_split.npz"
MODEL_FILE = PROJECT_ROOT / "models" / "gtsrb_cnn_best.pth"

# Select GPU if available; otherwise use CPU.
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

print("Selected device:", DEVICE)

# Load the test images and their actual labels.
with np.load(DATA_FILE) as data:
    X_test = data["X_test"]
    y_test = data["y_test"]

# Display the test dataset dimensions.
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

# 1. Load the trained CNN architecture.
model = TrafficSignCNN(num_classes=43).to(DEVICE)

# 2. Load the best trained model weights.
model.load_state_dict(
    torch.load(MODEL_FILE, map_location=DEVICE, weights_only=True)
)

# 3. Switch the model to evaluation mode.
model.eval()

print("\nTrained CNN model loaded successfully.")

# 4. Convert test images from NumPy arrays to PyTorch tensors.
X_test_tensor = torch.from_numpy(X_test).permute(0, 3, 1, 2).float()
y_test_tensor = torch.from_numpy(y_test).long()

# 5. Create a test dataset and DataLoader.
test_dataset = TensorDataset(X_test_tensor, y_test_tensor)

test_loader = DataLoader(
    test_dataset,
    batch_size=64,
    shuffle=False,
    num_workers=0
)

# 6. Make predictions on the test dataset.
all_predictions = []
all_labels = []

with torch.no_grad():
    for images, labels in test_loader:

        images = images.to(DEVICE)
        labels = labels.to(DEVICE)

        outputs = model(images)

        predictions = outputs.argmax(dim=1)

        all_predictions.extend(predictions.cpu().numpy())
        all_labels.extend(labels.cpu().numpy())

# 7. Calculate test accuracy.
accuracy = accuracy_score(all_labels, all_predictions)

print("\n========== TEST RESULTS ==========")
print(f"Test Accuracy: {accuracy * 100:.2f}%")

# 8. Generate a detailed classification report.
print("\nClassification Report:")

report = classification_report(
    all_labels,
    all_predictions,
    zero_division=0
)

print(report)

# Save the classification report.
OUTPUT_DIR = PROJECT_ROOT / "project_results" / "CNN_classification_results"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

with open(OUTPUT_DIR / "classification_report.txt", "w") as file:
    file.write(report)

print("Classification report saved successfully.")

# 9. Generate the confusion matrix.
cm = confusion_matrix(all_labels, all_predictions)

print("\nConfusion Matrix Shape:", cm.shape)
print("Confusion Matrix:")
print(cm)

# 10. Visualize the confusion matrix.

plt.figure(figsize=(16, 14))

plt.imshow(cm, interpolation="nearest", cmap="Blues")

plt.title("Traffic Sign Classification - Confusion Matrix")
plt.xlabel("Predicted Class")
plt.ylabel("Actual Class")

plt.colorbar()

plt.xticks(range(43), range(43), fontsize=7)
plt.yticks(range(43), range(43), fontsize=7)

plt.tight_layout()

# Save the confusion matrix image.
OUTPUT_DIR = PROJECT_ROOT / "outputs"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

plt.savefig(
    OUTPUT_DIR / "confusion_matrix.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()

print("\nConfusion matrix saved successfully.")
