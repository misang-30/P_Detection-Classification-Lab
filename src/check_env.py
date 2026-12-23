import torch
import torchvision
import cv2
import numpy
import ultralytics
import yaml
import pandas
import matplotlib

print("PyTorch:", torch.__version__)
print("torchvision:", torchvision.__version__)
print("CUDA build:", torch.version.cuda)
print("CUDA available:", torch.cuda.is_available())
print("OpenCV:", cv2.__version__)
print("NumPy:", numpy.__version__)
print("Ultralytics:", ultralytics.__version__)
device = "cuda" if torch.cuda.is_available() else "cpu"
if device == "cuda":
    print("GPU:", torch.cuda.get_device_name(0))
x = torch.randn(128, 128, device=device)
print("Matrix multiplication:", (x @ x).shape, device)
print("Tensor to NumPy:", x.cpu().numpy().shape)
