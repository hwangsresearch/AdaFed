"""
Traffic Light Detection Head and Speed Control Module.

This module provides camera-based traffic light detection.
NO CARLA GT APIs are used — all detection is purely vision-based.

Each model can either:
1. Use its own built-in traffic light detection (TransFuser, InterFuser)
2. Use the shared TrafficLightDetector head trained on this backbone's features
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from PIL import Image
from torchvision import transforms

from hete_fl.models.base_agent import TrafficLightState


class TrafficLightClassifier(nn.Module):
    """
    Traffic light state classifier based on ResNet18 backbone.

    Input: RGB image crop [B, 3, 128, 128] (or any size — AdaptiveAvgPool)
    Output: Classification logits [B, 4] (red, green, yellow, none)

    Uses pretrained ImageNet weights for strong feature extraction
    even on small datasets.
    """

    def __init__(self, num_classes: int = 4, pretrained: bool = True):
        super().__init__()
        from torchvision.models import resnet18, ResNet18_Weights

        weights = ResNet18_Weights.DEFAULT if pretrained else None
        backbone = resnet18(weights=weights)

        # Use everything except the final FC layer
        self.features = nn.Sequential(
            backbone.conv1,    # 64, /2
            backbone.bn1,
            backbone.relu,
            backbone.maxpool,  # /2
            backbone.layer1,   # 64
            backbone.layer2,   # 128
            backbone.layer3,   # 256
            backbone.layer4,   # 512
            nn.AdaptiveAvgPool2d(1),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(0.3),
            nn.Linear(512, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: [B, 3, H, W] RGB image tensor (128x128 recommended)
        Returns:
            [B, 4] logits for (red, green, yellow, none)
        """
        features = self.features(x)
        return self.classifier(features)


class TrafficLightBackboneHead(nn.Module):
    """
    Traffic light detection head that attaches to a model's backbone features.

    Instead of processing raw images, this takes intermediate feature maps
    from the driving model's backbone (e.g., ResNet) and classifies
    traffic light state. This allows the detection to share computation
    with the driving model.

    Input: Feature map [B, C, H, W] from backbone
    Output: Classification logits [B, 4]
    """

    def __init__(self, in_channels: int, num_classes: int = 4):
        super().__init__()
        self.head = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(in_channels, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Linear(128, num_classes),
        )

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return self.head(features)


class TrafficLightDetector:
    """
    Camera-based traffic light detector.

    Uses TrafficLightClassifier on cropped front camera images.
    This is the default detector for models that don't have
    built-in traffic light detection.

    NO CARLA GT APIs — pure vision only.
    """

    CLASS_NAMES = ["red", "green", "yellow", "none"]
    STATE_MAP = {
        0: TrafficLightState.RED,
        1: TrafficLightState.GREEN,
        2: TrafficLightState.YELLOW,
        3: TrafficLightState.NONE,
    }

    # Default weight path relative to project root
    DEFAULT_WEIGHT = "weights/traffic_light/tl_classifier.pth"

    def __init__(self, weight_path: str = None,
                 confidence_threshold: float = 0.7,
                 device: str = "cuda"):
        self.device = torch.device(
            device if torch.cuda.is_available() else "cpu"
        )
        self.confidence_threshold = confidence_threshold
        self.trained = False

        self.model = TrafficLightClassifier(num_classes=4)
        self.model.to(self.device)
        self.model.eval()

        # Auto-discover weights if not explicitly given
        if weight_path is None:
            import os
            project_root = os.path.abspath(
                os.path.join(os.path.dirname(__file__), "..", "..")
            )
            candidate = os.path.join(project_root, self.DEFAULT_WEIGHT)
            if os.path.isfile(candidate):
                weight_path = candidate

        if weight_path:
            state_dict = torch.load(weight_path, map_location=self.device,
                                    weights_only=True)
            self.model.load_state_dict(state_dict)
            self.trained = True

        self.transform = transforms.Compose([
            transforms.Resize((128, 128)),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225]
            ),
        ])

    @torch.no_grad()
    def detect(self, front_camera_image: np.ndarray) -> TrafficLightState:
        """
        Detect traffic light state from front camera image.

        Crops the upper portion of the image where traffic lights
        typically appear, then classifies.

        Args:
            front_camera_image: RGB [H, W, 3] uint8

        Returns:
            TrafficLightState
        """
        # Skip inference if model is untrained (random weights = garbage)
        if not self.trained:
            return TrafficLightState.NONE

        h, w = front_camera_image.shape[:2]

        # Crop upper-center region where traffic lights are visible
        # Tighter crop: top 35%, center 50% — matches training data
        top = 0
        bottom = int(h * 0.35)
        left = int(w * 0.25)
        right = int(w * 0.75)
        crop = front_camera_image[top:bottom, left:right]

        # Convert to tensor
        pil_image = Image.fromarray(crop)
        tensor = self.transform(pil_image).unsqueeze(0).to(self.device)

        # Classify
        logits = self.model(tensor)
        probs = F.softmax(logits, dim=-1)
        confidence, predicted = probs.max(dim=-1)

        if confidence.item() < self.confidence_threshold:
            return TrafficLightState.NONE

        return self.STATE_MAP.get(predicted.item(), TrafficLightState.NONE)


class SpeedController:
    """
    Determines appropriate speed based on safety rules.

    Rules (priority order):
    1. Red light detected → 0 km/h (emergency stop)
    2. Yellow light detected → 10 km/h (caution)
    3. In junction → 25 km/h (reduced speed)
    4. Normal driving → 40 km/h (max speed)
    """

    def __init__(self, max_speed: float = 40.0,
                 junction_speed: float = 25.0,
                 yellow_speed: float = 10.0):
        self.max_speed = max_speed
        self.junction_speed = junction_speed
        self.yellow_speed = yellow_speed

    def get_target_speed(self, traffic_light: TrafficLightState,
                         is_junction: bool) -> float:
        """
        Compute target speed from current conditions.

        Args:
            traffic_light: detected traffic light state (from camera)
            is_junction: whether vehicle is in/near a junction (from HD map)

        Returns:
            Target speed in km/h
        """
        if traffic_light == TrafficLightState.RED:
            return 0.0
        elif traffic_light == TrafficLightState.YELLOW:
            return self.yellow_speed
        elif is_junction:
            return self.junction_speed
        else:
            return self.max_speed
