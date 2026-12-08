
import sys
import cv2
import numpy as np
import pandas as pd
import sklearn
import ultralytics
import torch

print("Python executable:", sys.executable)
print("Python version:", sys.version)
print("NumPy:", np.__version__)
print("OpenCV:", cv2.__version__)
print("Pandas:", pd.__version__)
print("Scikit-learn:", sklearn.__version__)
print("Ultralytics:", ultralytics.__version__)
print("PyTorch:", torch.__version__)

print("CUDA available:", torch.cuda.is_available())

if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0))
else:
    print("GPU not available to PyTorch")
