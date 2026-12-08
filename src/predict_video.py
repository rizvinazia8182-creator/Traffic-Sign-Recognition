


from pathlib import Path
import cv2
from ultralytics import YOLO

# --------------------------------------------------
# 1. PROJECT PATHS
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent.parent

MODEL_PATH = (
    PROJECT_ROOT
    / "runs"
    / "detect"
    / "outputs"
    / "yolo_training"
    / "gtsdb_yolo11n-3"
    / "weights"
    / "best.pt"
)

VIDEO_FOLDER = PROJECT_ROOT / "data" / "detection" / "my_test_videos"

OUTPUT_FOLDER = PROJECT_ROOT / "runs" / "video_predictions"
OUTPUT_FOLDER.mkdir(parents=True, exist_ok=True)


# --------------------------------------------------
# 2. OFFICIAL GTSDB CLASS NAMES
# --------------------------------------------------

CLASS_NAMES = {
    0: "Speed limit 20",
    1: "Speed limit 30",
    2: "Speed limit 50",
    3: "Speed limit 60",
    4: "Speed limit 70",
    5: "Speed limit 80",
    6: "Restriction ends 80",
    7: "Speed limit 100",
    8: "Speed limit 120",
    9: "No overtaking",
    10: "No overtaking trucks",
    11: "Priority at next intersection",
    12: "Priority road",
    13: "Give way",
    14: "Stop",
    15: "No traffic both ways",
    16: "No trucks",
    17: "No entry",
    18: "Danger",
    19: "Bend left",
    20: "Bend right",
    21: "Bend",
    22: "Uneven road",
    23: "Slippery road",
    24: "Road narrows",
    25: "Construction",
    26: "Traffic signal",
    27: "Pedestrian crossing",
    28: "School crossing",
    29: "Cycles crossing",
    30: "Snow",
    31: "Animals",
    32: "Restriction ends",
    33: "Go right",
    34: "Go left",
    35: "Go straight",
    36: "Go right or straight",
    37: "Go left or straight",
    38: "Keep right",
    39: "Keep left",
    40: "Roundabout",
    41: "Restriction ends overtaking",
    42: "Restriction ends overtaking trucks"
}


# --------------------------------------------------
# 3. FIND AVAILABLE VIDEOS
# --------------------------------------------------

VIDEO_EXTENSIONS = {".mp4", ".avi", ".mov", ".mkv"}

video_files = sorted(
    file for file in VIDEO_FOLDER.iterdir()
    if file.suffix.lower() in VIDEO_EXTENSIONS
)

if not video_files:
    raise FileNotFoundError(
        f"No video files found in: {VIDEO_FOLDER}"
    )

if len(video_files) > 1:
    print("\nAvailable videos:")

    for index, video in enumerate(video_files):
        print(f"{index}: {video.name}")

    selection = int(input("\nEnter the video number to process: "))

    if selection < 0 or selection >= len(video_files):
        raise ValueError("Invalid video selection.")

    VIDEO_PATH = video_files[selection]

else:
    VIDEO_PATH = video_files[0]


# --------------------------------------------------
# 4. VIDEO PREDICTION
# --------------------------------------------------

def main():

    print("\nLoading trained YOLO model...")

    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Trained model not found: {MODEL_PATH}"
        )

    model = YOLO(str(MODEL_PATH))

    # Apply official GTSDB class names.
    model.model.names = CLASS_NAMES

    print("Model loaded successfully.")
    print("Selected video:", VIDEO_PATH.name)

    cap = cv2.VideoCapture(str(VIDEO_PATH))

    if not cap.isOpened():
        raise RuntimeError("Could not open the input video.")

    fps = cap.get(cv2.CAP_PROP_FPS)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    if fps <= 0:
        fps = 30.0

    output_path = (
        OUTPUT_FOLDER
        / f"{VIDEO_PATH.stem}_detected.mp4"
    )

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")

    writer = cv2.VideoWriter(
        str(output_path),
        fourcc,
        fps,
        (width, height)
    )

    if not writer.isOpened():
        cap.release()
        raise RuntimeError("Could not create the output video.")

    frame_count = 0
    total_detections = 0

    print("\nStarting video processing...\n")

    try:

        while True:

            success, frame = cap.read()

            if not success:
                break

            # Run YOLO object detection on the current frame.
            results = model.predict(
                source=frame,
                imgsz=640,
                conf=0.25,
                verbose=False
            )

            result = results[0]

            # Draw bounding boxes and class labels.
            annotated_frame = result.plot()

            # Count detected traffic signs.
            total_detections += len(result.boxes)

            # Save the annotated frame.
            writer.write(annotated_frame)

            frame_count += 1

            if frame_count % 100 == 0:
                print(
                    f"Processed {frame_count} / {total_frames} frames"
                )

    finally:
        cap.release()
        writer.release()

    print("\nVIDEO PROCESSING COMPLETED")
    print("--------------------------")
    print("Video:", VIDEO_PATH.name)
    print("Frames processed:", frame_count)
    print("Total detections:", total_detections)
    print("Output video:", output_path)


if __name__ == "__main__":
    main()
