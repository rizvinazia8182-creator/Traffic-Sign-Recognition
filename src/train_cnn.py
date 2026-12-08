
from pathlib import Path
import numpy as np
import torch

# 1. Locate the project folder
PROJECT_ROOT = Path(__file__).resolve().parent.parent

# 2. Locate the saved training, validation and test data
DATA_FILE = PROJECT_ROOT / "data" / "processed" / "gtsrb_split.npz"

# 3. Select the device for computation
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# 4. Load the saved arrays
with np.load(DATA_FILE) as data:
    X_train = data["X_train"]
    y_train = data["y_train"]
    X_val = data["X_val"]
    y_val = data["y_val"]
    X_test = data["X_test"]
    y_test = data["y_test"]

# 5. Print the dataset shapes
print("Training images:", X_train.shape)
print("Training labels:", y_train.shape)
print("Validation images:", X_val.shape)
print("Validation labels:", y_val.shape)
print("Test images:", X_test.shape)
print("Test labels:", y_test.shape)

# 6. Print the selected device
print("Selected device:", DEVICE)

if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0))



import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader

# Convert NumPy image arrays to PyTorch tensors.
# CNNs in PyTorch expect image data in (N, C, H, W) format.
X_train_tensor = torch.from_numpy(X_train).permute(0, 3, 1, 2).float()
y_train_tensor = torch.from_numpy(y_train).long()

X_val_tensor = torch.from_numpy(X_val).permute(0, 3, 1, 2).float()
y_val_tensor = torch.from_numpy(y_val).long()

X_test_tensor = torch.from_numpy(X_test).permute(0, 3, 1, 2).float()
y_test_tensor = torch.from_numpy(y_test).long()

print("\nPyTorch tensor shapes:")
print("Training:", X_train_tensor.shape)
print("Training labels:", y_train_tensor.shape)

# Create a dataset and mini-batches for training.
train_dataset = TensorDataset(X_train_tensor, y_train_tensor)
train_loader = DataLoader(
    train_dataset,
    batch_size=64,
    shuffle=True,
    num_workers=0
)

# Define the CNN architecture.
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


# Create the model and move it to the selected device.
model = TrafficSignCNN(num_classes=43).to(DEVICE)

print("\nCNN model created successfully.")
print("Model device:", next(model.parameters()).device)
print("Training batches per epoch:", len(train_loader))

# -------------------------------
# Training configuration
# -------------------------------
import copy

NUM_EPOCHS = 10
LEARNING_RATE = 0.001

# Loss function measures prediction error.
criterion = nn.CrossEntropyLoss()

# Optimizer updates model weights to reduce that error.
optimizer = torch.optim.Adam(
    model.parameters(),
    lr=LEARNING_RATE
)

best_val_accuracy = 0.0
best_model_state = None

# -------------------------------
# Training loop
# -------------------------------
for epoch in range(NUM_EPOCHS):
    model.train()

    running_loss = 0.0
    correct_train = 0
    total_train = 0

    for images, labels in train_loader:
        images = images.to(DEVICE)
        labels = labels.to(DEVICE)

        # Clear gradients from the previous batch.
        optimizer.zero_grad()

        # Forward pass: predict classes.
        outputs = model(images)

        # Calculate prediction error.
        loss = criterion(outputs, labels)

        # Backward pass: calculate gradients.
        loss.backward()

        # Update model weights.
        optimizer.step()

        running_loss += loss.item() * images.size(0)

        predictions = outputs.argmax(dim=1)
        correct_train += (predictions == labels).sum().item()
        total_train += labels.size(0)

    train_loss = running_loss / total_train
    train_accuracy = correct_train / total_train

    # -------------------------------
    # Validation
    # -------------------------------
    model.eval()

    correct_val = 0
    total_val = 0
    val_loss_sum = 0.0

    with torch.no_grad():
        for images, labels in DataLoader(
            TensorDataset(X_val_tensor, y_val_tensor),
            batch_size=64,
            shuffle=False,
            num_workers=0
        ):
            images = images.to(DEVICE)
            labels = labels.to(DEVICE)

            outputs = model(images)
            loss = criterion(outputs, labels)

            val_loss_sum += loss.item() * images.size(0)

            predictions = outputs.argmax(dim=1)
            correct_val += (predictions == labels).sum().item()
            total_val += labels.size(0)

    val_loss = val_loss_sum / total_val
    val_accuracy = correct_val / total_val

    print(
        f"Epoch [{epoch + 1}/{NUM_EPOCHS}] "
        f"Train Loss: {train_loss:.4f} "
        f"Train Accuracy: {train_accuracy:.2%} "
        f"Val Loss: {val_loss:.4f} "
        f"Val Accuracy: {val_accuracy:.2%}"
    )

    # Keep the model with the best validation accuracy.
    if val_accuracy > best_val_accuracy:
        best_val_accuracy = val_accuracy
        best_model_state = copy.deepcopy(model.state_dict())

# -------------------------------
# Save the best model
# -------------------------------
if best_model_state is not None:
    MODEL_DIR = PROJECT_ROOT / "models"
    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    MODEL_FILE = MODEL_DIR / "gtsrb_cnn_best.pth"
    torch.save(best_model_state, MODEL_FILE)

    print("\nTraining completed.")
    print(f"Best validation accuracy: {best_val_accuracy:.2%}")
    print("Saved best model to:", MODEL_FILE)
