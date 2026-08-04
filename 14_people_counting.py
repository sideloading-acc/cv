# Experiment 14: People Counting Solution using YOLO
import cv2
from ultralytics import YOLO

model = YOLO("yolov8n.pt")
image = cv2.imread("people.jpg")
results = model(image)

count = 0
for result in results:
    for box in result.boxes:
        cls = int(box.cls[0])
        if cls == 0:   # class 0 = person
            count += 1
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            cv2.rectangle(image, (x1, y1), (x2, y2), (0, 255, 0), 2)

cv2.putText(image, f"People Count: {count}", (20, 40),
            cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 0, 0), 2)

cv2.imshow("People Counting", image)
cv2.waitKey(0)
cv2.destroyAllWindows()
