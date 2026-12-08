
from ultralytics import YOLO
from multiprocessing import freeze_support


def main():

    # Load the best trained model
    model = YOLO(
        "runs/detect/outputs/yolo_training/gtsdb_yolo11n-3/weights/best.pt"
    )

    print("Starting YOLO model evaluation...")

    # Evaluate using the test dataset
    results = model.val(
        data="data/detection/gtsdb.yaml",
        split="test",
        imgsz=640,
        batch=4,
        device=0,
        workers=0
    )

    print("\nTEST EVALUATION COMPLETED")

    print("Precision:", results.box.mp)
    print("Recall:", results.box.mr)
    print("mAP50:", results.box.map50)
    print("mAP50-95:", results.box.map)


if __name__ == "__main__":
    freeze_support()
    main()
