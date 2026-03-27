import cv2

"""for i in range(5):
    cap = cv2.VideoCapture(i)
    if cap.isOpened():
        print(f"Camera found at index {i}")
        cap.release()
    else:
        print(f"No camera at index {i}") """

import sys
import mediapipe as mp

print("Python version:", sys.version)
print("MediaPipe file:", mp.__file__)
print("Has solutions?", hasattr(mp, "solutions"))
print("MediaPipe dir sample:", [x for x in dir(mp) if "solution" in x.lower()])

print(mp.solutions.hands)