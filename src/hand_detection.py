import cv2
import mediapipe as mp
import time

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

            cv2.putText(frame, "Hand Detected!", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1, (0,255,0), 2)

        else:
            cv2.putText(frame, "No hand detected", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1, (0,0,255),2)

        cv2.imshow("MediaPipe Hand Detection", frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

cap.release()
cv2.destroyAllWindows()

print("Hand detection stopped!!")