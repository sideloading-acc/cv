# Experiment 13: Emotion Recognition through Facial Expressions
import cv2
from deepface import DeepFace

image = cv2.imread("face.jpg")
result = DeepFace.analyze(image, actions=["emotion"], enforce_detection=False)
emotion = result[0]["dominant_emotion"]

cv2.putText(image, emotion, (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
print("Detected Emotion:", emotion)

cv2.imshow("Emotion Recognition", image)
cv2.waitKey(0)
cv2.destroyAllWindows()
