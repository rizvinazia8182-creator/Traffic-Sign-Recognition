import torch.nn as nn
from pathlib import Path
import numpy as np
import torch
import matplotlib.pyplot as plt
from PIL import Image

# Locate the main project folder.
PROJECT_ROOT = Path(__file__).resolve().parent.parent

# Locate the folder containing your own test images.
IMAGE_FOLDER = PROJECT_ROOT / "data" / "my_test_images"

# Locate the trained CNN model.
MODEL_FILE = PROJECT_ROOT / "models" / "gtsrb_cnn_best.pth"

# Select GPU if available; otherwise use CPU.
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

print("Project folder:", PROJECT_ROOT)
print("Image folder:", IMAGE_FOLDER)
print("Model file:", MODEL_FILE)
print("Selected device:", DEVICE)

# Define the same CNN architecture used during training.
class TrafficSignCNN(nn.Module):

    def __init__(self, num_classes=43):
        super().__init__()

        # Feature extraction layers.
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

        # Classification layers.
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

# Load the learned weights from the saved model file.
model.load_state_dict(
    torch.load(
        MODEL_FILE,
        map_location=DEVICE,
        weights_only=True
    )
)

# Set the model to evaluation mode.
model.eval()

print("\nTrained CNN model loaded successfully.")
# 1. Get all image files from the test folder.
image_files = []

for extension in ["*.jpg", "*.jpeg", "*.png"]:
    image_files.extend(IMAGE_FOLDER.glob(extension))

print("Number of test images:", len(image_files))


# 2. Process and predict each image.
for image_path in image_files:

    # Open the image and convert it to RGB.
    image = Image.open(image_path).convert("RGB")

    # Resize the image to 32 x 32.
    image = image.resize((32, 32))

    # Convert the image into a NumPy array.
    image_array = np.array(image)

    # Convert pixel values to the same scale used during training.
    image_array = image_array.astype(np.float32) / 255.0

    # Change image format from (Height, Width, Channels)
    # to (Channels, Height, Width).
    image_array = np.transpose(image_array, (2, 0, 1))

    # Convert NumPy array into a PyTorch tensor.
    image_tensor = torch.tensor(image_array).unsqueeze(0).to(DEVICE)

    # Ask the trained CNN to make a prediction.
    with torch.no_grad():
        output = model(image_tensor)

        # Find the class with the highest prediction score.
        predicted_class = torch.argmax(output, dim=1).item()

        # Calculate prediction confidence.
        probabilities = torch.softmax(output, dim=1)
        confidence = probabilities[0][predicted_class].item() * 100

    # Display the original image and its prediction.
    plt.figure(figsize=(5, 4))
    plt.imshow(image)
    plt.title(
        f"Predicted Class: {predicted_class}\n"
        f"Confidence: {confidence:.2f}%"
    )
    plt.axis("off")
    plt.show()

    print(
        f"Image: {image_path.name} | "
        f"Predicted Class: {predicted_class} | "
        f"Confidence: {confidence:.2f}%"
    )
    