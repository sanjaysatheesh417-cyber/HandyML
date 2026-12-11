import cv2
import mediapipe as mp
import time
import csv
import os
import joblib
from features import normalize_features
from collections import Counter, deque

PROJECT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(PROJECT_DIR, "data")
DATA_FILE = os.path.join(DATA_DIR, "gestures.csv")
os.makedirs(DATA_DIR, exist_ok=True)
print("Saving samples to:", DATA_FILE)

MODEL_FILE = os.path.join(PROJECT_DIR, "models", "gesture_model.pkl")
saved_model = joblib.load(MODEL_FILE)
model = saved_model["model"]
ACTIONS = {
    "open_palm": "Pause",
    "thumbs_up": "Confirm",
    "fist": "Stop",
}

if not os.path.exists(DATA_FILE):
    with open(DATA_FILE, 'w', newline="") as file:
        writer = csv.writer(file)
        columns = ["label"] + [f"{axis}{i}" for i in range(21) for axis in ("x","y","z")]
        writer.writerow(columns)

BaseOptions = mp.tasks.BaseOptions
HandLandmarker = mp.tasks.vision.HandLandmarker
HandLandmarkerOptions = mp.tasks.vision.HandLandmarkerOptions
VisionRunningMode = mp.tasks.vision.RunningMode

options = HandLandmarkerOptions(
    base_options = BaseOptions(
        model_asset_path="models/mediapipe/hand_landmarker.task"
    ),
    running_mode = VisionRunningMode.VIDEO,
    num_hands=1,
    min_hand_detection_confidence=0.5,
    min_hand_presence_confidence=0.5,
    min_tracking_confidence=0.5
)

HAND_CONNECTIONS = [
    (0,1), (1,2), (2,3), (3,4), (0,5), (5,6), (6,7), (7,8),
    (5,9), (9,10), (10,11), (11,12), (9,13), (13,14), (14,15), (15,16),
    (13,17), (17,18), (18,19), (19,20), (0,17)
]

def draw_landmarks(frame, landmarks):
    height, width, _ = frame.shape

    points = []

    for landmark in landmarks:
        x = int(landmark.x * width)
        y = int(landmark.y * height)

        points.append((x,y))

    for start, end in HAND_CONNECTIONS:
        cv2.line(frame, points[start], points[end], (0, 255, 0), 2)

    for point in points:
        cv2.circle(frame, point, 5, (0,0,255), -1)

cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("cannot access webcam")
    exit()

print("Hand detection started")
print("press Q to exit")

with HandLandmarker.create_from_options(options) as landmarker:

    previous_timestamp = -1

    prediction_history = deque(maxlen=7)

    last_action_gesture = None
    while True:
        ret, frame = cap.read()

        if not ret:
            print("Failed to capture frame")
            break

        frame = cv2.flip(frame, 1)

        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        mp_image = mp.Image(
            image_format=mp.ImageFormat.SRGB, data=rgb_frame
        )

        timestamp_ms = int(time.monotonic() * 1000)
        
        timestamp_ms = max(timestamp_ms, previous_timestamp + 1)

        previous_timestamp = timestamp_ms

        result = landmarker.detect_for_video(mp_image, timestamp_ms)

        if result.hand_landmarks:
            for hand_landmarks in result.hand_landmarks:
                draw_landmarks(frame, hand_landmarks)

                features = [
                    coordinate for landmark in hand_landmarks
                    for coordinate in (landmark.x, landmark.y, landmark.z)
                ]

                features = normalize_features(features)
                
                probabilities = model.predict_proba([features])[0]
                best_index = probabilities.argmax()
                confidence = probabilities[best_index]

                if confidence < 0.65:
                    prediction = "uncertain"

                else:
                    prediction = model.classes_[best_index]

                prediction_history.append(prediction)
                gesture = Counter(prediction_history).most_common(1)[0][0]

                action = ACTIONS.get(gesture, "No action")

                if gesture != last_action_gesture:
                    if action != "No action":
                        print(f"Action triggered: {action}")

                    last_action_gesture = gesture

                cv2.putText(frame, f"Gesture: {gesture}", (20, 80), cv2.FONT_HERSHEY_SIMPLEX, 1,(255, 0, 0),2)
                cv2.putText(frame, f"Action: {action}", (20, 120), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 0, 0), 2)

            cv2.putText(frame, "Hand Detected!", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1, (0,255,0), 2)

        else:
            prediction_history.clear()
            last_action_gesture = None
            cv2.putText(frame, "No hand detected", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1, (0,0,255),2)

        cv2.imshow("MediaPipe Hand Detection", frame)

        key = cv2.waitKey(1) & 0xFF

        if key == ord("s") and result.hand_landmarks:
            label = "others"
            landmarks = result.hand_landmarks[0]

            row = [label]
            for landmark in landmarks:
                row.extend([landmark.x, landmark.y, landmark.z])

            with open(DATA_FILE, 'a', newline="") as file:
                csv.writer(file).writerow(row)

            print(f"saved sample for {label}")

        if key == ord("q"):
            break

cap.release()
cv2.destroyAllWindows()

print("Hand detection stopped!!")