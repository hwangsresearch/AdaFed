"""
Image and sensor data transformation utilities.

Common preprocessing for converting CARLA sensor data
into model-ready tensors.
"""

import numpy as np
import torch
from torchvision import transforms
from PIL import Image


# ImageNet normalization (used by most models with ResNet/timm backbones)
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


def carla_image_to_numpy(carla_image) -> np.ndarray:
    """
    Convert a CARLA sensor.camera.rgb image to a numpy RGB array.

    Args:
        carla_image: carla.Image from the sensor callback

    Returns:
        np.ndarray of shape [H, W, 3] in RGB uint8
    """
    array = np.frombuffer(carla_image.raw_data, dtype=np.uint8)
    array = array.reshape((carla_image.height, carla_image.width, 4))
    # CARLA outputs BGRA → convert to RGB
    rgb = array[:, :, :3][:, :, ::-1].copy()
    return rgb


def numpy_to_tensor(image: np.ndarray,
                    target_size: tuple[int, int] = (256, 256),
                    normalize: bool = True) -> torch.Tensor:
    """
    Convert numpy RGB image to a normalized PyTorch tensor.

    Args:
        image: np.ndarray [H, W, 3] uint8 RGB
        target_size: (height, width) to resize to
        normalize: whether to apply ImageNet normalization

    Returns:
        torch.Tensor [1, 3, H, W] float32
    """
    pil_image = Image.fromarray(image)
    pil_image = pil_image.resize((target_size[1], target_size[0]))

    transform_list = [transforms.ToTensor()]
    if normalize:
        transform_list.append(
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD)
        )

    transform = transforms.Compose(transform_list)
    tensor = transform(pil_image)
    return tensor.unsqueeze(0)  # [1, 3, H, W]


def numpy_to_pygame_surface(image: np.ndarray, target_size: tuple[int, int] = None):
    """
    Convert numpy RGB image to a pygame.Surface for display.

    Args:
        image: np.ndarray [H, W, 3] uint8 RGB
        target_size: optional (width, height) to scale to

    Returns:
        pygame.Surface
    """
    import pygame

    # pygame expects (width, height, channels) with swapped axes
    surface = pygame.surfarray.make_surface(image.swapaxes(0, 1))
    if target_size is not None:
        surface = pygame.transform.scale(surface, target_size)
    return surface


def crop_traffic_light_region(image: np.ndarray,
                              top_ratio: float = 0.0,
                              bottom_ratio: float = 0.5,
                              left_ratio: float = 0.2,
                              right_ratio: float = 0.8) -> np.ndarray:
    """
    Crop the region of interest for traffic light detection.

    Traffic lights typically appear in the upper-center portion of the image.

    Args:
        image: np.ndarray [H, W, 3] uint8 RGB
        top_ratio, bottom_ratio: vertical crop bounds (0=top, 1=bottom)
        left_ratio, right_ratio: horizontal crop bounds (0=left, 1=right)

    Returns:
        Cropped np.ndarray [H', W', 3]
    """
    h, w = image.shape[:2]
    top = int(h * top_ratio)
    bottom = int(h * bottom_ratio)
    left = int(w * left_ratio)
    right = int(w * right_ratio)
    return image[top:bottom, left:right].copy()
