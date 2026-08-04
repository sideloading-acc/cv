# Experiment 15: Count Vehicles in Images using YOLO
import cv2
from ultralytics import YOLO

model = YOLO("yolov8n.pt")
image = cv2.imread("vehicles.jpg")
results = model(image)

vehicle_classes = [2, 3, 5, 7]   # car, motorcycle, bus, truck
vehicle_count = 0

for result in results:
    for box in result.boxes:
        cls = int(box.cls[0])
        if cls in vehicle_classes:
            vehicle_count += 1
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            cv2.rectangle(image, (x1, y1), (x2, y2), (0, 255, 0), 2)

cv2.putText(image, f"Vehicle Count: {vehicle_count}", (20, 40),
            cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 0, 0), 2)

cv2.imshow("Vehicle Counting", image)
cv2.waitKey(0)
cv2.destroyAllWindows()