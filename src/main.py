import cv2
import torch
import random
import time
import argparse
import pygame
import albumentations as A
from albumentations.pytorch import ToTensorV2
from typing import Optional, Tuple
from omegaconf import OmegaConf, DictConfig
from torch import Tensor
import mediapipe as mp

# --- Constants ---
snake_block = 10
snake_speed = 15
BLACK = (0, 0, 0)
WHITE = (255, 255, 255)
RED = (255, 0, 0)
COLOR = (0, 255, 0)
FONT = cv2.FONT_HERSHEY_SIMPLEX

pygame.init()
screen = pygame.display.set_mode((600, 400))
clock = pygame.time.Clock()


class Demo:
    @staticmethod
    def preprocess(img, transform) -> Tuple[Tensor, Tuple[int, int]]:
        height, width = img.shape[0], img.shape[1]
        transformed_image = transform(image=img)
        process_image = transformed_image["image"] / 255.0
        return process_image, (width, height)

    @staticmethod
    def get_transform_for_inf(transform_config: DictConfig):
        transform_list = [getattr(A, key)(**params) for key, params in transform_config.items()]
        transform_list.append(ToTensorV2())
        return A.Compose(transform_list)

    @staticmethod
    def run(
        detector,
        transform,
        conf: DictConfig,
        num_hands: int = 2,
        threshold: float = 0.5,
        landmarks: bool = False,
    ) -> None:
        global screen

        if landmarks:
            hand = mp.solutions.hands.Hands(
                model_complexity=0, static_image_mode=False, max_num_hands=2, min_detection_confidence=0.8
            )

        cap = cv2.VideoCapture(0)
        ret, frame = cap.read()
        if not ret:
            print("Camera not available")
            return
        height, width = frame.shape[:2]

        game_over = False
        game_close = False
        x1, y1 = width // 2, height // 2
        x1_change, y1_change = 0, 0
        snake_List = []
        length_of_snake = 4
        food_x = round(random.randrange(0, width - snake_block) / 9.0) * 9.0
        food_y = round(random.randrange(0, height - snake_block) / 9.0) * 9.0

        t1 = time.time()
        cnt = 0

        while cap.isOpened() and not game_over:
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    game_over = True

            if game_close:
                screen.fill(BLACK)
                # You’d need to implement `message()`
                # message("You Lost! Press Q to Quit or C to Play Again", RED)
                pygame.display.update()
                waiting_for_key = True
                while waiting_for_key:
                    for event in pygame.event.get():
                        if event.type == pygame.KEYDOWN:
                            if event.key == pygame.K_q:
                                game_over = True
                                waiting_for_key = False
                            if event.key == pygame.K_c:
                                x1, y1 = width // 2, height // 2
                                x1_change, y1_change = 0, 0
                                snake_List = []
                                length_of_snake = 1
                                food_x = round(random.randrange(0, width - snake_block) / 9.0) * 9.0
                                food_y = round(random.randrange(0, height - snake_block) / 9.0) * 9.0
                                game_close = False
                                waiting_for_key = False

            delta = time.time() - t1
            t1 = time.time()

            ret, frame = cap.read()
            if not ret:
                break

            processed_image, size = Demo.preprocess(frame, transform)
            with torch.no_grad():
                output = detector([processed_image])[0]

            boxes = output["boxes"][:num_hands]
            scores = output["scores"][:num_hands]
            labels = output["labels"][:num_hands]

            # Gesture → Snake direction
            if len(boxes) > 0 and scores[0] > threshold:
                label = labels[0].item()
                if label == 4:  # up
                    x1_change, y1_change = 0, -snake_block
                elif label == 1:  # down
                    x1_change, y1_change = 0, snake_block
                elif label in [8, 12, 13]:  # left
                    x1_change, y1_change = -snake_block, 0
                elif label in [9, 10]:  # right
                    x1_change, y1_change = snake_block, 0

            # Move snake
            x1 += x1_change
            y1 += y1_change

            if x1 >= width or x1 < 0 or y1 >= height or y1 < 0:
                game_close = True

            screen.fill(BLACK)
            pygame.draw.rect(screen, WHITE, [food_x, food_y, snake_block, snake_block])
            snake_Head = [x1, y1]
            snake_List.append(snake_Head)
            if len(snake_List) > length_of_snake:
                del snake_List[0]

            for x in snake_List[:-1]:
                if x == snake_Head:
                    game_close = True

            for x in snake_List:
                pygame.draw.rect(screen, WHITE, [x[0], x[1], snake_block, snake_block])

            pygame.display.update()

            # Food collision
            if x1 == food_x and y1 == food_y:
                food_x = round(random.randrange(0, width - snake_block) / 9.0) * 9.0
                food_y = round(random.randrange(0, height - snake_block) / 9.0) * 9.0
                length_of_snake += 3

            fps = 1 / delta
            cv2.putText(frame, f"FPS: {fps:02.1f}, Frame: {cnt}", (30, 30), FONT, 1, COLOR, 2)
            cnt += 1

            cv2.imshow("Hand Gesture Detection", frame)
            key = cv2.waitKey(1)
            if key == ord("q"):
                game_over = True

            clock.tick(snake_speed)

        cap.release()
        cv2.destroyAllWindows()
        pygame.quit()


def parse_arguments(params: Optional[Tuple] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Demo detection...")
    parser.add_argument("-p", "--path_to_config", required=True, type=str, help="Path to config")
    parser.add_argument("-lm", "--landmarks", required=False, action="store_true", help="Use mediapipe landmarks")
    known_args, _ = parser.parse_known_args(params)
    return known_args


if __name__ == "__main__":
    args = parse_arguments()
    conf = OmegaConf.load(args.path_to_config)
    model = build_model(conf)  # <-- You must define `build_model`
    transform = Demo.get_transform_for_inf(conf.test_transforms)

    if conf.model.checkpoint is not None:
        snapshot = torch.load(conf.model.checkpoint, map_location=torch.device("cpu"))
        model.load_state_dict(snapshot["MODEL_STATE"])

    model.eval()
    if model is not None:
        Demo.run(model, transform, conf.test_transforms, num_hands=1, threshold=0.6, landmarks=args.landmarks)
