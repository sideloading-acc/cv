# Experiment 2: Creating a 3D (depth) Effect from a 2D Image
import cv2
import numpy as np

img = cv2.imread("image.jpg")
gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)   # use grayscale as a simple depth map

# Normalize depth values between 0 and 1
depth = gray.astype(np.float32) / 255.0

shift_amount = 15
h, w = gray.shape
map_x = np.tile(np.arange(w), (h, 1)).astype(np.float32)
map_y = np.tile(np.arange(h), (w, 1)).T.astype(np.float32)

# Shift each column based on its depth value
map_x = map_x + (depth * shift_amount)

shifted = cv2.remap(img, map_x, map_y, interpolation=cv2.INTER_LINEAR)

cv2.imshow("Original", img)
cv2.imshow("Depth Map", gray)
cv2.imshow("Fake 3D Shifted", shifted)

cv2.waitKey(0)
cv2.destroyAllWindows()
