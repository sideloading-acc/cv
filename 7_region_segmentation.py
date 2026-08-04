# Experiment 7: Region-Based Segmentation (using flood fill)
import cv2
import numpy as np

image = cv2.imread("cat.jpg")
gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

seed_point = (100, 100)
mask = np.zeros((gray.shape[0] + 2, gray.shape[1] + 2), np.uint8)
floodfilled = gray.copy()

cv2.floodFill(floodfilled, mask, seed_point, 255, loDiff=20, upDiff=20)

cv2.imshow("Original", image)
cv2.imshow("Region-Based Segmentation", floodfilled)
cv2.waitKey(0)
cv2.destroyAllWindows()
