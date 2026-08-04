import cv2

img = cv2.imread("images.jpg")

gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
_, binary = cv2.threshold(gray, 127, 255, cv2.THRESH_BINARY)
negative = 255 - gray
blur = cv2.GaussianBlur(img, (5, 5), 0)
rotated = cv2.rotate(img, cv2.ROTATE_90_CLOCKWISE)

cv2.imshow("Original", img)
cv2.imshow("Gray", gray)
cv2.imshow("Binary", binary)
cv2.imshow("Negative", negative)
cv2.imshow("Blur", blur)
cv2.imshow("Rotated", rotated)

cv2.waitKey(0)
cv2.destroyAllWindows()