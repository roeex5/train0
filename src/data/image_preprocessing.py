"""
Image preprocessing utilities for screenshots.

Handles resizing from 4K to model input resolution and normalization.
"""

from typing import Tuple, Optional
from PIL import Image
import numpy as np
import torch


def resize_screenshot(
    image: Image.Image,
    target_size: Tuple[int, int] = (896, 896),
    maintain_aspect_ratio: bool = False
) -> Image.Image:
    """
    Resize screenshot to target size.

    Args:
        image: PIL Image
        target_size: (width, height) tuple
        maintain_aspect_ratio: If True, resize maintaining aspect ratio and pad

    Returns:
        Resized PIL Image

    Example:
        >>> img = Image.open('screenshot.jpg')
        >>> resized = resize_screenshot(img, (896, 896))
    """
    if maintain_aspect_ratio:
        # Calculate aspect ratio
        original_width, original_height = image.size
        target_width, target_height = target_size

        # Calculate scaling factor to fit within target size
        scale = min(target_width / original_width, target_height / original_height)
        new_width = int(original_width * scale)
        new_height = int(original_height * scale)

        # Resize image
        image = image.resize((new_width, new_height), Image.Resampling.LANCZOS)

        # Create new image with padding
        new_image = Image.new('RGB', target_size, (0, 0, 0))
        paste_x = (target_width - new_width) // 2
        paste_y = (target_height - new_height) // 2
        new_image.paste(image, (paste_x, paste_y))

        return new_image
    else:
        # Direct resize (may distort aspect ratio)
        return image.resize(target_size, Image.Resampling.LANCZOS)


def load_and_preprocess_image(
    image_path: str,
    target_size: Tuple[int, int] = (896, 896),
    normalize: bool = False,
    mean: Tuple[float, float, float] = (0.485, 0.456, 0.406),
    std: Tuple[float, float, float] = (0.229, 0.224, 0.225)
) -> Image.Image:
    """
    Load and preprocess a screenshot image.

    Args:
        image_path: Path to image file
        target_size: Target (width, height)
        normalize: Whether to normalize with ImageNet stats
        mean: Normalization mean (for ImageNet: [0.485, 0.456, 0.406])
        std: Normalization std (for ImageNet: [0.229, 0.224, 0.225])

    Returns:
        Preprocessed PIL Image (or torch.Tensor if normalize=True)

    Note:
        If normalize=True, returns a torch.Tensor in CHW format.
        Otherwise, returns a PIL Image for compatibility with transformers processors.
    """
    # Load image
    image = Image.open(image_path).convert('RGB')

    # Resize
    image = resize_screenshot(image, target_size)

    if normalize:
        # Convert to tensor and normalize
        image_array = np.array(image).astype(np.float32) / 255.0
        image_tensor = torch.from_numpy(image_array).permute(2, 0, 1)  # HWC -> CHW

        # Normalize
        mean_tensor = torch.tensor(mean).view(3, 1, 1)
        std_tensor = torch.tensor(std).view(3, 1, 1)
        image_tensor = (image_tensor - mean_tensor) / std_tensor

        return image_tensor
    else:
        # Return PIL Image for transformers processors
        return image


def apply_augmentation(
    image: Image.Image,
    brightness_range: Tuple[float, float] = (0.9, 1.1),
    contrast_range: Tuple[float, float] = (0.9, 1.1),
    seed: Optional[int] = None
) -> Image.Image:
    """
    Apply conservative augmentation to image.

    Args:
        image: PIL Image
        brightness_range: (min, max) brightness factor
        contrast_range: (min, max) contrast factor
        seed: Random seed for reproducibility

    Returns:
        Augmented PIL Image

    Note:
        We use conservative augmentation to avoid invalidating coordinate labels.
        No geometric transforms (rotation, translation, etc.) are applied.
    """
    from PIL import ImageEnhance

    if seed is not None:
        np.random.seed(seed)

    # Brightness adjustment
    brightness_factor = np.random.uniform(*brightness_range)
    enhancer = ImageEnhance.Brightness(image)
    image = enhancer.enhance(brightness_factor)

    # Contrast adjustment
    contrast_factor = np.random.uniform(*contrast_range)
    enhancer = ImageEnhance.Contrast(image)
    image = enhancer.enhance(contrast_factor)

    return image


def batch_resize_images(
    image_paths: list,
    target_size: Tuple[int, int] = (896, 896),
    maintain_aspect_ratio: bool = False
) -> list:
    """
    Batch resize multiple images.

    Args:
        image_paths: List of image file paths
        target_size: Target (width, height)
        maintain_aspect_ratio: Whether to maintain aspect ratio

    Returns:
        List of resized PIL Images
    """
    images = []
    for path in image_paths:
        image = Image.open(path).convert('RGB')
        image = resize_screenshot(image, target_size, maintain_aspect_ratio)
        images.append(image)
    return images


def calculate_resize_statistics(
    original_size: Tuple[int, int],
    target_size: Tuple[int, int]
) -> dict:
    """
    Calculate statistics about image resizing.

    Args:
        original_size: (width, height) of original image
        target_size: (width, height) of target image

    Returns:
        Dictionary with resize statistics
    """
    orig_width, orig_height = original_size
    target_width, target_height = target_size

    width_scale = target_width / orig_width
    height_scale = target_height / orig_height

    return {
        'original_size': original_size,
        'target_size': target_size,
        'width_scale': width_scale,
        'height_scale': height_scale,
        'aspect_ratio_change': (target_width / target_height) / (orig_width / orig_height),
        'pixel_reduction': 1 - (target_width * target_height) / (orig_width * orig_height)
    }


class ImagePreprocessor:
    """Reusable image preprocessor with configurable settings."""

    def __init__(
        self,
        target_size: Tuple[int, int] = (896, 896),
        maintain_aspect_ratio: bool = False,
        apply_augmentation: bool = False,
        brightness_range: Tuple[float, float] = (0.9, 1.1),
        contrast_range: Tuple[float, float] = (0.9, 1.1)
    ):
        """
        Initialize preprocessor.

        Args:
            target_size: Target image size
            maintain_aspect_ratio: Whether to maintain aspect ratio
            apply_augmentation: Whether to apply augmentation
            brightness_range: Brightness factor range for augmentation
            contrast_range: Contrast factor range for augmentation
        """
        self.target_size = target_size
        self.maintain_aspect_ratio = maintain_aspect_ratio
        self.apply_augmentation = apply_augmentation
        self.brightness_range = brightness_range
        self.contrast_range = contrast_range

    def __call__(self, image_path: str) -> Image.Image:
        """
        Preprocess an image.

        Args:
            image_path: Path to image file

        Returns:
            Preprocessed PIL Image
        """
        # Load image
        image = Image.open(image_path).convert('RGB')

        # Resize
        image = resize_screenshot(
            image,
            self.target_size,
            self.maintain_aspect_ratio
        )

        # Apply augmentation if enabled
        if self.apply_augmentation:
            image = apply_augmentation(
                image,
                self.brightness_range,
                self.contrast_range
            )

        return image
