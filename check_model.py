from ultralytics import YOLO

model = YOLO("models/pothole.pt")
print("Model classes:", model.names)
