
from ultralytics import YOLO


# Load our trained model
model = YOLO(
    "runs/detect/outputs/yolo_training/gtsdb_yolo11n-3/weights/best.pt"
)

# Location of test images
test_images = "data/detection/yolo_dataset/images/test"

# Run predictions
results = model.predict(
    source=test_images,
    imgsz=640,
    conf=0.25,
    device=0,
    save=True
)

print("Prediction completed!")
print("Number of images processed:", len(results))
