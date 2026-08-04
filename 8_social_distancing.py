# Experiment 8: Social Distancing Monitoring Application
import cv2
from scipy.spatial import distance

hog = cv2.HOGDescriptor()
hog.setSVMDetector(cv2.HOGDescriptor_getDefaultPeopleDetector())

image = cv2.imread("sample.jpg")
boxes, _ = hog.detectMultiScale(image, winStride=(8, 8))

centroids = [(x + w // 2, y + h // 2) for (x, y, w, h) in boxes]
violations = set()
MIN_DISTANCE = 100

for i in range(len(centroids)):
    for j in range(i + 1, len(centroids)):
        if distance.euclidean(centroids[i], centroids[j]) < MIN_DISTANCE:
            violations.add(i)
            violations.add(j)

for i, (x, y, w, h) in enumerate(boxes):
    color = (0, 0, 255) if i in violations else (0, 255, 0)
    cv2.rectangle(image, (x, y), (x + w, y + h), color, 2)

cv2.putText(image, f"Violations: {len(violations)}", (20, 30),
            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 0, 0), 2)

cv2.imshow("Social Distancing Monitoring", image)
cv2.waitKey(0)
cv2.destroyAllWindows()
