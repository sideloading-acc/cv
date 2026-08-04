# Experiment 6: Contour-Based Segmentation
import cv2

image = cv2.imread("flower.jpg")
gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
_, thresh = cv2.threshold(gray, 127, 255, cv2.THRESH_BINARY)

contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

output = image.copy()
cv2.drawContours(output, contours, -1, (0, 255, 0), 2)

cv2.imshow("Original", image)
cv2.imshow("Contour Segmentation", output)
cv2.waitKey(0)
cv2.destroyAllWindows()
