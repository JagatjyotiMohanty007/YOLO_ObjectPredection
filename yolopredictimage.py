import ultralytics
import numpy
ultralytics.checks()


from ultralytics import YOLO
model = YOLO("yolov8n.pt")


# Image path
image_path = r"D:\DS_PRACTICE\03-07-2026\YOLO\image\business.jpg"

# Run prediction
results = model.predict(
    source=image_path,
    project=r"D:\DS_PRACTICE\03-07-2026\YOLO",
    save=True,      # Save the output image
    show=True,      # Display the result
    conf=0.25,       # Confidence threshold
    name="output"
)
# results = model.predict(
#     source=r"D:\DS_PRACTICE\03-07-2026\image\business.jpg",
#     save=True,
#     show=True,
#     conf=0.25,
#     project=r"D:\DS_PRACTICE\03-07-2026",
#     name="output"
# )

print(results)

