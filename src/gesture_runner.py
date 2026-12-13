import random
import pygame
import cv2
import mediapipe as mp
import time
import os
import joblib
from collections import Counter, deque
from features import normalize_features
import sys

pygame.init()

if getattr(sys, "frozen", False):
    PROJECT_DIR = sys._MEIPASS
else:
    PROJECT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

BEST_SCORE_FILE = os.path.join(PROJECT_DIR, "best_score.txt")

try:
    with open(BEST_SCORE_FILE, "r") as file:
        best_score = int(file.read().strip() or "0")
except (FileNotFoundError, ValueError):
    best_score = 0

ASSETS_DIR = os.path.join(PROJECT_DIR, "assets")
music_path = os.path.join(ASSETS_DIR, "background_music.ogg")
SFX_DIR = os.path.join(ASSETS_DIR, "sfx")

pygame.mixer.music.load(music_path)
pygame.mixer.music.set_volume(0.3)
pygame.mixer.music.play(-1)

music_volume = 0.3
music_muted = False

pygame.mixer.music.set_volume(music_volume)
pygame.mixer.music.play(-1)

jump_sfx = pygame.mixer.Sound(os.path.join(SFX_DIR, "jump.wav"))
duck_sfx = pygame.mixer.Sound(os.path.join(SFX_DIR, "duck.wav"))
hit_sfx = pygame.mixer.Sound(os.path.join(SFX_DIR, "hit.wav"))
restart_sfx = pygame.mixer.Sound(os.path.join(SFX_DIR, "restart.wav"))
restart_sfx_volume = 0.45

jump_sfx_volume = 0.45
duck_sfx_volume = 0.35
hit_sfx_volume = 0.5

jump_sfx.set_volume(jump_sfx_volume)
duck_sfx.set_volume(duck_sfx_volume)
hit_sfx.set_volume(hit_sfx_volume)
restart_sfx.set_volume(restart_sfx_volume)

FRAME_WIDTH = 48
FRAME_HEIGHT = 64
WIDTH, HEIGHT = 800, 450
GROUND_Y = 390
PLAYER_STANDING_HEIGHT = 55
PLAYER_DUCKING_HEIGHT = 30

screen = pygame.display.set_mode((WIDTH, HEIGHT))
platform_img = pygame.image.load(os.path.join(ASSETS_DIR, "grass_platform.png")).convert()
platform_img.set_colorkey((255, 255, 255))
platform_img = platform_img.subsurface(
    pygame.Rect(0, 4, platform_img.get_width(), platform_img.get_height() - 4).copy()
)
background_layers = []

for number in range(1,5):
    path = os.path.join(ASSETS_DIR, f"background{number}.png")
    layer = pygame.image.load(path).convert_alpha()
    layer = pygame.transform.scale(layer, (WIDTH, HEIGHT))
    background_layers.append(layer)
background_speeds = [5, 12, 24, 40]
background_offsets = [0.0] * len(background_layers)

sheet_path = os.path.join(ASSETS_DIR, "obstacle_sheet.png")
obstacle_sheet = pygame.image.load(sheet_path).convert_alpha()

def crop_obstacle(x, y, width, height):
    return obstacle_sheet.subsurface(pygame.Rect(x, y, width, height).copy())

scarecrow_img = crop_obstacle(700, 220, 75, 105)
crate_img = crop_obstacle(40, 18, 50, 48)
hay_img = crop_obstacle(188, 250, 70, 42)
bush_img = crop_obstacle(350, 575, 100, 40)

def make_obstacle(image, image_size, hitbox_size, center_x, bottom_y):
    image = pygame.transform.scale(image, image_size)

    draw_rect = image.get_rect(midbottom=(center_x, bottom_y))
    hitbox = pygame.Rect(0, 0, *hitbox_size)
    hitbox.midbottom = (center_x, bottom_y)

    return {
        "image": image,
        "draw_rect": draw_rect,
        "hitbox": hitbox
    }


pygame.display.set_caption("Gesture Runner")
clock = pygame.time.Clock()
font = pygame.font.Font(None, 36)
title_font = pygame.font.Font(None, 64)

player = pygame.Rect(100, GROUND_Y - PLAYER_STANDING_HEIGHT, 40, PLAYER_STANDING_HEIGHT)
player_y = float(player.y)
velocity_y = 0.0

obstacles = []
spawn_timer = 0.0
spawn_delay = 1.3
score = 0.0
game_started = False
game_over = False
paused = False

def load_sprite_strip(filename):
    path = os.path.join(ASSETS_DIR, filename)
    sheet = pygame.image.load(path).convert_alpha()

    return [sheet.subsurface(pygame.Rect(x, 0, FRAME_WIDTH, FRAME_HEIGHT)).copy()
            for x in range(0, sheet.get_width(), FRAME_WIDTH)]

run_frames = load_sprite_strip("walk_Right_Down.png")
jump_frames = load_sprite_strip("Jump_Right_Down.png")
dash_frames = load_sprite_strip("Dash_Right_Down.png")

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
animation_time = 0.0

while running:
    dt = min(clock.tick(60)/1000, 0.05)
    animation_time += dt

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
            current_gesture == "thumbs_up" and game_started and not game_over 
            and player.bottom >= GROUND_Y
        ):
            velocity_y = -650.0
            jump_sfx.play()

        last_gesture = current_gesture

    for event in pygame.event.get():
        if event.type == pygame.QUIT:
            running = False

        elif event.type == pygame.KEYDOWN and event.key == pygame.K_SPACE:
            if not game_started:
                game_started = True
            elif game_over:
                restart_sfx.play()
                player = pygame.Rect(100, GROUND_Y - PLAYER_STANDING_HEIGHT, 40, PLAYER_STANDING_HEIGHT) 
                player_y = float(player.y)
                velocity_y = 0.0
                obstacles.clear()
                spawn_timer = 0.0
                score = 0.0
                game_over = False
            elif not paused and player.bottom >= GROUND_Y:
                velocity_y = -650.0
                jump_sfx.play()

        elif event.type == pygame.KEYDOWN and event.key == pygame.K_m:
            music_muted = not music_muted
            volume = 0.0 if music_muted else music_volume
            pygame.mixer.music.set_volume(volume)
            jump_sfx.set_volume(0.0 if music_muted else jump_sfx_volume)
            duck_sfx.set_volume(0.0 if music_muted else duck_sfx_volume)
            hit_sfx.set_volume(0.0 if music_muted else hit_sfx_volume)
            restart_sfx_volume(0.0 if music_muted else hit_sfx_volume)

        elif event.type == pygame.KEYDOWN and event.key == pygame.K_p:
            if game_started and not game_over:
                paused = not paused

                if paused:
                    pygame.mixer.music.pause()
                else:
                    pygame.mixer.music.unpause()

    if game_started and not game_over and not paused:
        for i, speed in enumerate(background_speeds):
            background_offsets[i] = (
                background_offsets[i] + speed * dt
            ) % WIDTH

        keyboard_ducking = pygame.key.get_pressed()[pygame.K_DOWN]
        gesture_ducking = current_gesture == "fist"

        on_ground = player.bottom >= GROUND_Y and velocity_y == 0
        wants_to_duck = (keyboard_ducking or gesture_ducking) and on_ground

        new_height = (PLAYER_DUCKING_HEIGHT if wants_to_duck else PLAYER_STANDING_HEIGHT)

        if player.height != new_height and on_ground:
            if new_height == PLAYER_DUCKING_HEIGHT:
                duck_sfx.play()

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
                obstacle = make_obstacle(crate_img, (56, 56), (48,18), WIDTH, GROUND_Y - 38)
            else:
                image, image_size, hitbox_size = random.choice([
                    (scarecrow_img, (60, 85), (40, 65)),
                    (hay_img, (70, 42), (55, 30)),
                    (bush_img, (75, 45), (58, 32))
                ])

                obstacle = make_obstacle(image, image_size, hitbox_size, WIDTH, GROUND_Y)
                obstacle["draw_rect"].bottom += 6
            obstacles.append(obstacle)
            spawn_timer = 0.0
            spawn_delay = random.uniform(1.0, 1.8)

        for obstacle in obstacles:
            obstacle["draw_rect"].x -= round(350 * dt)
            obstacle["hitbox"].x -= round(350 * dt)

        obstacles = [obstacle for obstacle in obstacles if obstacle["draw_rect"].right > 0]

        if any(player.colliderect(obstacle["hitbox"]) for obstacle in obstacles):
            game_over = True
            hit_sfx.play()
        else:
            score += dt
            new_score = int(score)

            if new_score > best_score:
                best_score = new_score
                with open(BEST_SCORE_FILE, "w") as file:
                    file.write(str(best_score))

    screen.fill((170, 220, 240))

    for layer, offset in zip(background_layers, background_offsets):
        x = -int(offset)
        screen.blit(layer, (x, 0))
        screen.blit(layer, (x + WIDTH, 0))

    for x in range(0, WIDTH, platform_img.get_width()):
        screen.blit(platform_img, (x, GROUND_Y))

    if player.height == PLAYER_DUCKING_HEIGHT:
        frames = dash_frames
        animation_speed = 12
    elif player.bottom < GROUND_Y:
        frames = jump_frames
        animation_speed = 10
    else:
        frames = run_frames
        animation_speed = 12

    frame_index = int(animation_time * animation_speed) % len(frames)
    frame = frames[frame_index]
    visible_area = frame.get_bounding_rect()
    visible_frame = frame.subsurface(visible_area).copy()
    scale = 1.7
    sprite = pygame.transform.scale(visible_frame, (
        int(visible_frame.get_width()*scale),
        int(visible_frame.get_height()*scale)
    ))
    sprite_rect = sprite.get_rect(midbottom=(player.centerx, player.bottom + 4))
    screen.blit(sprite, sprite_rect)

    for obstacle in obstacles:
        screen.blit(obstacle["image"], obstacle["draw_rect"])

    score_text = font.render(f"Score: {int(score)}", True, (20, 20, 20))
    screen.blit(score_text, (20,20))

    gesture_text = font.render(f"Gesture: {current_gesture}", True, (20, 20, 20))
    screen.blit(gesture_text, (20, 55))

    best_text = font.render(f"Best: {best_score}", True, (20, 20, 20))
    screen.blit(best_text, (20, 90))

    if not game_started:
        title = title_font.render("GESTURE RUNNER", True, (20, 20, 20))
        prompt = font.render("Press SPACE to start", True, (20, 20, 20))
        screen.blit(title, title.get_rect(center=(WIDTH//2, HEIGHT//2 - 30)))
        screen.blit(prompt, prompt.get_rect(center=(WIDTH//2, HEIGHT//2 + 25)))

        controls = font.render("Thumb-up: jump    Fist: duck", True, (20, 20, 20))
        keys = font.render("SPACE: start/jump P: pause M: mute", True, (20, 20, 20))
        screen.blit(controls, controls.get_rect(center = (WIDTH//2, HEIGHT//2 + 75)))
        screen.blit(keys, keys.get_rect(center=(WIDTH//2, HEIGHT//2 + 115)))

    elif game_over:
        message = font.render("Game over! Press SPACE to restart", True, (20, 20, 20))
        screen.blit(message, message.get_rect(center=(WIDTH//2, HEIGHT//2)))
    elif paused:
        message = font.render("Paused - press P to resume", True, (20, 20, 20))
        screen.blit(message, message.get_rect(center = (WIDTH//2, HEIGHT//2)))

    pygame.display.flip()

cap.release()
landmarker.close()
pygame.quit()