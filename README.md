# Traffic Sign Recognition Using CNN and YOLO

## 1. Project Overview

This project focuses on developing a Traffic Sign Recognition system using Deep Learning and Computer Vision techniques.

The system uses two different approaches:

- **Convolutional Neural Network (CNN):** Classifies individual traffic sign images into their respective categories.
- **YOLO (You Only Look Once):** Detects and localizes multiple traffic signs in images and road traffic videos.

The project demonstrates both image classification and real-time-style object detection on traffic sign data.

## 2. Project Objectives

- Develop a CNN model for traffic sign image classification.
- Develop a YOLO-based model for traffic sign detection.
- Perform image preprocessing and dataset preparation.
- Evaluate model performance using appropriate metrics.
- Test the trained detection model on road traffic videos.
- Analyze model performance and identify limitations.

## 3. Technologies Used

- Python
- PyTorch
- Ultralytics YOLO
- OpenCV
- NumPy
- Pandas
- Matplotlib
- Scikit-learn
- Visual Studio Code

## 4. Datasets

### GTSRB – German Traffic Sign Recognition Benchmark

Used for the CNN-based traffic sign classification task.

The classification model works with 43 traffic sign categories.

### GTSDB – German Traffic Sign Detection Benchmark

Used for the YOLO-based traffic sign detection task.

Dataset annotation inspection identified:
- Total annotations: 1,213
- Unique traffic sign classes: 43

The dataset was converted into YOLO-compatible annotation format for object detection training.

**Note:** The datasets are not included in this repository. Users must obtain the datasets separately and arrange them according to the project configuration.

## 5. Project Methodology

### A. CNN – Traffic Sign Classification

The CNN model learns visual features from traffic sign images and predicts their corresponding classes.

Main stages:
1. Dataset loading
2. Image preprocessing
3. Dataset splitting
4. CNN architecture development
5. Model training
6. Model evaluation
7. Individual image prediction

### B. YOLO – Traffic Sign Detection

The YOLO model identifies traffic signs in images and predicts their bounding boxes and class labels.

Main stages:
1. GTSDB annotation inspection
2. Conversion to YOLO annotation format
3. Dataset preparation
4. YOLO model training
5. Test dataset evaluation
6. Image and video prediction

## 6. Model Evaluation Results

### A. CNN Classification Results

| Evaluation Metric | Result |
|---|---:|
| Test Accuracy | 98% |
| Macro Precision | 0.99 |
| Macro Recall | 0.98 |
| Macro F1-score | 0.98 |
| Test Images | 3,996 |
| Number of Classes | 43 |

### B. YOLO Detection Results

The trained YOLO model was evaluated on the test split of the GTSDB dataset.

| Evaluation Metric | Result |
|---|---:|
| Precision | 0.580 |
| Recall | 0.502 |
| mAP@0.5 | 0.482 |
| mAP@0.5:0.95 | 0.377 |

The YOLO results represent object detection performance and should not be directly compared with CNN classification accuracy.

## 7. Evaluation Visualizations

YOLO evaluation graphs and confusion matrices are available in:

`project_results/YOLO_evaluation_results/`

These include:
- Precision curve
- Recall curve
- Precision-Recall curve
- F1 curve
- Confusion matrix
- Normalized confusion matrix

Additional annotation visualizations are available in the `outputs` folder.

## 8. Video Prediction

The trained YOLO model was tested using road traffic videos from two different camera perspectives:

- Stationary roadside camera footage with moving traffic.
- Moving vehicle footage recorded from a dashboard camera.

The prediction script detects traffic signs across video frames and generates annotated output videos with bounding boxes, class labels and confidence scores.

The generated videos are saved under:

`runs/video_predictions/`

## 9. Project Structure

```text
Traffic_Sign_Recognition/
│
├── configs/
├── data/
│   └── detection/
│       └── gtsdb.yaml
│
├── models/
├── notebooks/
├── outputs/
├── project_results/
│   ├── CNN_classification_results/
│   └── YOLO_evaluation_results/
│
├── reports/
├── runs/
├── src/
│   ├── train_cnn.py
│   ├── evaluate_cnn.py
│   ├── train_yolo.py
│   ├── evaluate_yolo.py
│   ├── predict_image.py
│   ├── predict_video.py
│   └── other supporting scripts
│
├── test/
├── weights/
├── .gitignore
├── requirements.txt
└── yolo11n.pt
```

## 10. Installation

Clone the repository:

```bash
git clone https://github.com/rizvinazia8182-creator/Traffic-Sign-Recognition.git
```

Navigate to the project directory:

```bash
cd Traffic-Sign-Recognition
```

Create a virtual environment:

```bash
python -m venv .venv
```

Activate the environment on Windows:

```bash
.venv\Scripts\activate
```

Install the required packages:

```bash
pip install -r requirements.txt
```

Install PyTorch and TorchVision separately using the official PyTorch installation selector. Choose the appropriate installation command based on your operating system and hardware.

## 11. Running the Project

### YOLO Test Evaluation

```bash
python src/evaluate_yolo.py
```

### Video Prediction

```bash
python src/predict_video.py
```

Before running prediction, ensure that the trained YOLO weights, dataset configuration and test video files are available at the paths expected by the scripts.

The trained CNN and YOLO model weights and datasets are not included in the GitHub repository and must be obtained separately.

## 12. Limitations

- The GTSDB detection dataset contains a relatively small number of annotated instances.
- Traffic signs that are distant, blurred, partially obstructed or very small may be difficult to detect.
- Detection confidence can vary across consecutive video frames.
- The performance of the YOLO model varies across traffic sign categories.
- Further training data and additional testing would be useful to improve generalization.

## 13. Future Improvements

- Expand the training dataset with more diverse traffic environments.
- Improve detection of small and distant traffic signs.
- Experiment with larger YOLO architectures.
- Explore tracking techniques for consistent detections across video frames.
- Optimize inference speed for deployment applications.
- Develop a user-friendly interface for image and video prediction.

## 14. Conclusion

This project demonstrates two deep learning approaches to traffic sign recognition: CNN-based image classification and YOLO-based object detection.

The CNN model achieved 98% test accuracy on its classification test set. The YOLO model achieved 0.482 mAP@0.5 on the detection test set.

Video experiments further demonstrate the ability of the trained YOLO model to detect traffic signs in road footage from different camera perspectives.

The project provides a foundation for further development of intelligent traffic sign recognition systems.

## 15. Author

Traffic Sign Recognition Project

Developed as part of an MCA Artificial Intelligence and Machine Learning academic project.
