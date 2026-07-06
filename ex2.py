from ultralytics import YOLO
import numpy

import ultralytics
print(ultralytics.__version__)

model = YOLO("yolov8n.pt","v8")

detection_output = model.predict(source= r"D:\DS_PRACTICE\03-07-2026\YOLO\image\business.jpg",show=True, conf=0.25,save=True)

print(detection_output)