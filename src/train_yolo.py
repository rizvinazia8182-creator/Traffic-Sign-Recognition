

from ultralytics import YOLO
from multiprocessing import freeze_support


def main():

    # Load the pretrained YOLO model
    model = YOLO("yolo11n.pt")

    # Train the model
    results = model.train(
        data="data/detection/gtsdb.yaml",
        epochs=50,
        imgsz=640,
        batch=4,
        device=0,
        workers=2,
        project="outputs/yolo_training",
        name="gtsdb_yolo11n",
        patience=10,
        pretrained=True,
        plots=True,
        cache=False
    )

    print("Training completed!")


if __name__ == "__main__":
    freeze_support()
    main()
