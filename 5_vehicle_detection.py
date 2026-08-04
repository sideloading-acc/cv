# Experiment 5: Vehicle Detection Model using YOLO (pre-trained, no training needed)
import cv2
from ultralytics import YOLO

model = YOLO("yolov8n.pt")   # pre-trained on COCO dataset

# COCO vehicle class ids: 2=car, 3=motorcycle, 5=bus, 7=truck
vehicle_classes = [2, 3, 5, 7]

image = cv2.imread("vehicles.jpg")
results = model(image)

for result in results:
    for box in result.boxes:
        cls = int(box.cls[0])
        if cls in vehicle_classes:
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            label = model.names[cls]
            cv2.rectangle(image, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(image, label, (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

cv2.imshow("Vehicle Detection", image)
cv2.waitKey(0)
cv2.destroyAllWindows()
