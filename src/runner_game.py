import random
import pygame

pygame.init()

WIDTH, HEIGHT = 800, 450
GROUND_Y = 390

screen = pygame.display.set_mode((WIDTH, HEIGHT))
pygame.display.set_caption("Gesture Runner")
clock = pygame.time.Clock()
font = pygame.font.Font(None, 36)

player = pygame.Rect(100, GROUND_Y - 55, 40, 55)
player_y = float(player.y)
velocity_y = 0.0

obstacles = []
spawn_timer = 0.0
spawn_delay = 1.3
score = 0.0
game_over = False
running = True

while running:
    dt = min(clock.tick(60)/1000, 0.05)

    for event in pygame.event.get():
        if event.type == pygame.QUIT:
            running = False

        elif event.type == pygame.KEYDOWN and event.key == pygame.K_SPACE:
            if game_over:
                player = pygame.Rect(100, GROUND_Y - 55, 40, 55)
                player_y = float(player.y)
                velocity_y = 0.0
                obstacles.clear()
                spawn_timer = 0.0
                score = 0.0
                game_over = False
            elif player.bottom >= GROUND_Y:
                velocity_y = -650.0

    if not game_over:
        velocity_y += 1700 * dt
        player_y += velocity_y * dt
        player.y = round(player_y)

        if player.bottom >= GROUND_Y:
            player.bottom = GROUND_Y
            player_y = float(player.y)
            velocity_y = 0.0

        spawn_timer += dt
        if spawn_timer >= spawn_delay:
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

    if game_over:
        message = font.render("Game over! Press SPACE to restart", True, (20, 20, 20))
        screen.blit(message, (180, 200))

    pygame.display.flip()

pygame.quit()