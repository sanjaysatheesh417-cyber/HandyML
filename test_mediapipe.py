import models.mediapipe as mp

print("MediaPipe version:", mp.__version__)

print("Tasks available:", hasattr(mp, "tasks"))

print("Vision available:", hasattr(mp.tasks, "vision"))