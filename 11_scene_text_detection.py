# Experiment 11: Scene Text Detection using EasyOCR
import cv2
import easyocr

image = cv2.imread("scene-image.jpg")
reader = easyocr.Reader(["en"])
results = reader.readtext(image)

print("Detected Text:")
for (bbox, text, prob) in results:
    top_left = tuple(map(int, bbox[0]))
    bottom_right = tuple(map(int, bbox[2]))
    cv2.rectangle(image, top_left, bottom_right, (0, 255, 0), 2)
    cv2.putText(image, text, top_left, cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 0, 0), 2)
    print(text)

cv2.imshow("Scene Text Detection", image)
cv2.waitKey(0)
cv2.destroyAllWindows()
