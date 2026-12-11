import random
import pygame
import cv2
import mediapipe as mp
import time
import os
import joblib
from collections import Counter, deque
from features import normalize_features

pygame.init()

WIDTH, HEIGHT = 800, 450
GROUND_Y = 390
PLAYER_STANDING_HEIGHT = 55
PLAYER_DUCKING_HEIGHT = 30

screen = pygame.display.set_mode((WIDTH, HEIGHT))
pygame.display.set_caption("Gesture Runner")
clock = pygame.time.Clock()
font = pygame.font.Font(None, 36)

player = pygame.Rect(100, GROUND_Y - PLAYER_STANDING_HEIGHT, 40, PLAYER_STANDING_HEIGHT)
player_y = float(player.y)
velocity_y = 0.0

obstacles = []
spawn_timer = 0.0
spawn_delay = 1.3
score = 0.0
game_over = False

PROJECT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_FILE = os.path.join(PROJECT_DIR, "models", "gesture_model.pkl")
MODEL_ASSET = os.path.join(PROJECT_DIR, "models", "mediapipe", "hand_landmarker.task")

model = joblib.load(MODEL_FILE)["model"]

options = mp.tasks.vision.HandLandmarkerOptions(
    base_options = mp.tasks.BaseOptions(model_asset_path=MODEL_ASSET),
    running_mode = mp.tasks.vision.RunningMode.VIDEO,
    num_hands=1,
    min_hand_detection_confidence=0.5,
    min_hand_presence_confidence=0.5,
    min_tracking_confidence=0.5
)

landmarker = mp.tasks.vision.HandLandmarker.create_from_options(options)
cap = cv2.VideoCapture(0)

if not cap.isOpened():
    raise SystemExit("Cannot access webcam")

previous_timestamp = -1
prediction_history = deque(maxlen=7)
current_gesture = "none"
last_gesture = "none"

running = True

while running:
    dt = min(clock.tick(60)/1000, 0.05)

    ret, frame = cap.read()

    if ret:
        frame = cv2.flip(frame, 1)
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
        timestamp_ms = max(int(time.monotonic()*1000), previous_timestamp + 1)
        previous_timestamp = timestamp_ms

        result = landmarker.detect_for_video(mp_image, timestamp_ms)

        if result.hand_landmarks:
            landmarks = result.hand_landmarks[0]
            features = [coordinate for landmark in landmarks for coordinate in (landmark.x, landmark.y, landmark.z)]
            features = normalize_features(features)

            probabilities = model.predict_proba([features])[0]
            best_index = probabilities.argmax()
            prediction = (model.classes_[best_index] if probabilities[best_index] >= 0.65 else "uncertain")

            prediction_history.append(prediction)
            current_gesture = Counter(prediction_history).most_common(1)[0][0]
        else:
            prediction_history.clear()
            current_gesture = "none"

    if current_gesture != last_gesture:
        if (
            current_gesture == "thumbs_up" and not game_over 
            and player.bottom >= GROUND_Y
        ):
            velocity_y = -650.0

        last_gesture = current_gesture

    for event in pygame.event.get():
        if event.type == pygame.QUIT:
            running = False

        elif event.type == pygame.KEYDOWN and event.key == pygame.K_SPACE:
            if game_over:
                player = pygame.Rect(100, GROUND_Y - PLAYER_STANDING_HEIGHT, 40, PLAYER_STANDING_HEIGHT) 
                player_y = float(player.y)
                velocity_y = 0.0
                obstacles.clear()
                spawn_timer = 0.0
                score = 0.0
                game_over = False
            elif player.bottom >= GROUND_Y:
                velocity_y = -650.0

    if not game_over:
        keyboard_ducking = pygame.key.get_pressed()[pygame.K_DOWN]
        gesture_ducking = current_gesture == "fist"

        on_ground = player.bottom >= GROUND_Y and velocity_y == 0
        wants_to_duck = (keyboard_ducking or gesture_ducking) and on_ground

        new_height = (PLAYER_DUCKING_HEIGHT if wants_to_duck else PLAYER_STANDING_HEIGHT)

        if player.height != new_height and on_ground:
            player.height = new_height
            player.bottom = GROUND_Y
            player_y = float(player.y)

        velocity_y += 1700 * dt
        player_y += velocity_y * dt
        player.y = round(player_y)

        if player.bottom >= GROUND_Y:
            player.bottom = GROUND_Y
            player_y = float(player.y)
            velocity_y = 0.0

        spawn_timer += dt
        if spawn_timer >= spawn_delay:
            if random.random() < 0.35:
                obstacles.append(pygame.Rect(WIDTH, GROUND_Y - 55, 65, 18))
            else:
                obstacles.append(pygame.Rect(WIDTH, GROUND_Y - 40, 30, 40))
            spawn_timer = 0.0
            spawn_delay = random.uniform(1.0, 1.8)

        for obstacle in obstacles:
            obstacle.x -= round(350 * dt)

        obstacles = [obstacle for obstacle in obstacles if obstacle.right > 0]

        if any(player.colliderect(obstacle) for obstacle in obstacles):
            game_over = True
        else:
            score += dt

    screen.fill((235, 245, 255))
    pygame.draw.line(screen, (40, 40, 40), (0, GROUND_Y), (WIDTH, GROUND_Y), 3)
    pygame.draw.rect(screen, (40, 100, 220), player)

    for obstacle in obstacles:
        pygame.draw.rect(screen, (220, 70, 60), obstacle)

    score_text = font.render(f"Score: {int(score)}", True, (20, 20, 20))
    screen.blit(score_text, (20,20))

    gesture_text = font.render(f"Gesture: {current_gesture}", True, (20, 20, 20))
    screen.blit(gesture_text, (20, 55))

    if game_over:
        message = font.render("Game over! Press SPACE to restart", True, (20, 20, 20))
        screen.blit(message, (180, 200))

    pygame.display.flip()

cap.release()
landmarker.close()
pygame.quit()