from ultralytics import YOLO

# Load YOLOv8 segmentation model
model = YOLO("yolo26n-seg.pt")  # Use yolov8s-seg.pt, yolov8m-seg.pt for larger models

# Train the model
results = model.train(
    data='yolo_dataset/data.yaml',
    epochs=100,
    imgsz=640,
    batch=16,
    name='yolo_seg_custom'
)
