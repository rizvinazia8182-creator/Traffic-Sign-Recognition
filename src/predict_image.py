
from pathlib import Path
import numpy as np
import torch
import matplotlib.pyplot as plt
import torch.nn as nn

# 1. Locate project files.
PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATA_FILE = PROJECT_ROOT / "data" / "processed" / "gtsrb_split.npz"
MODEL_FILE = PROJECT_ROOT / "models" / "gtsrb_cnn_best.pth"

# 2. Select GPU if available.
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# 3. Load one test image and its actual label.
with np.load(DATA_FILE) as data:
    X_test = data["X_test"]
    y_test = data["y_test"]

# Select an image using its index.
IMAGE_INDEX = 0

image = X_test[IMAGE_INDEX]
actual_label = int(y_test[IMAGE_INDEX])

# 4. Define the CNN architecture.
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

# 5. Load the trained model.
model = TrafficSignCNN(num_classes=43).to(DEVICE)

model.load_state_dict(
    torch.load(MODEL_FILE, map_location=DEVICE, weights_only=True)
)

model.eval()

# 6. Prepare the image for the CNN.
image_tensor = torch.from_numpy(image)
image_tensor = image_tensor.permute(2, 0, 1).float()
image_tensor = image_tensor.unsqueeze(0).to(DEVICE)

# 7. Predict the traffic sign class.
with torch.no_grad():
    outputs = model(image_tensor)

    probabilities = torch.softmax(outputs, dim=1)

    predicted_label = probabilities.argmax(dim=1).item()

    confidence = probabilities[0, predicted_label].item() * 100

# 8. Display the result.
print("Actual class:", actual_label)
print("Predicted class:", predicted_label)
print(f"Confidence: {confidence:.2f}%")

plt.imshow(image)
plt.title(
    f"Actual: {actual_label} | "
    f"Predicted: {predicted_label} | "
    f"Confidence: {confidence:.2f}%"
)

plt.axis("off")
plt.show()
