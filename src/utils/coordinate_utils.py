"""
Coordinate normalization and denormalization utilities.

Handles multi-monitor setups with negative coordinates and different display bounds.
"""

from typing import Tuple, Dict, Optional


def normalize_coordinates(
    x: float,
    y: float,
    display_bounds: Dict[str, float],
    clip: bool = True
) -> Tuple[float, float]:
    """
    Normalize absolute pixel coordinates to [0, 1] range.

    Args:
        x: Absolute x coordinate (can be negative for secondary displays)
        y: Absolute y coordinate (can be negative for secondary displays)
        display_bounds: Dictionary with keys 'x', 'y', 'width', 'height'
        clip: Whether to clip values to [0, 1] range

    Returns:
        Tuple of (x_norm, y_norm) in [0, 1] range

    Example:
        >>> display_bounds = {'x': 0, 'y': 0, 'width': 3840, 'height': 2160}
        >>> normalize_coordinates(1920, 1080, display_bounds)
        (0.5, 0.5)

        >>> # Secondary display with negative x
        >>> display_bounds = {'x': -1920, 'y': 0, 'width': 1920, 'height': 1080}
        >>> normalize_coordinates(-960, 540, display_bounds)
        (0.5, 0.5)
    """
    # Adjust for display offset
    x_adjusted = x - display_bounds['x']
    y_adjusted = y - display_bounds['y']

    # Normalize to [0, 1]
    x_norm = x_adjusted / display_bounds['width']
    y_norm = y_adjusted / display_bounds['height']

    # Optionally clip to valid range
    if clip:
        x_norm = max(0.0, min(1.0, x_norm))
        y_norm = max(0.0, min(1.0, y_norm))

    return x_norm, y_norm


def denormalize_coordinates(
    x_norm: float,
    y_norm: float,
    display_bounds: Dict[str, float]
) -> Tuple[float, float]:
    """
    Convert normalized [0, 1] coordinates back to absolute pixel coordinates.

    Args:
        x_norm: Normalized x coordinate in [0, 1]
        y_norm: Normalized y coordinate in [0, 1]
        display_bounds: Dictionary with keys 'x', 'y', 'width', 'height'

    Returns:
        Tuple of (x, y) in absolute pixel coordinates

    Example:
        >>> display_bounds = {'x': 0, 'y': 0, 'width': 3840, 'height': 2160}
        >>> denormalize_coordinates(0.5, 0.5, display_bounds)
        (1920.0, 1080.0)
    """
    # Scale to display dimensions
    x_adjusted = x_norm * display_bounds['width']
    y_adjusted = y_norm * display_bounds['height']

    # Add display offset
    x = x_adjusted + display_bounds['x']
    y = y_adjusted + display_bounds['y']

    return x, y


def calculate_pixel_distance(
    pred_x_norm: float,
    pred_y_norm: float,
    true_x_norm: float,
    true_y_norm: float,
    display_bounds: Dict[str, float]
) -> float:
    """
    Calculate Euclidean distance in pixels between normalized coordinates.

    Args:
        pred_x_norm: Predicted normalized x coordinate
        pred_y_norm: Predicted normalized y coordinate
        true_x_norm: Ground truth normalized x coordinate
        true_y_norm: Ground truth normalized y coordinate
        display_bounds: Dictionary with keys 'x', 'y', 'width', 'height'

    Returns:
        Distance in pixels
    """
    # Denormalize both predictions
    pred_x, pred_y = denormalize_coordinates(pred_x_norm, pred_y_norm, display_bounds)
    true_x, true_y = denormalize_coordinates(true_x_norm, true_y_norm, display_bounds)

    # Calculate Euclidean distance
    distance = ((pred_x - true_x) ** 2 + (pred_y - true_y) ** 2) ** 0.5

    return distance


def get_primary_display_bounds(
    event_display: Dict,
    default_resolution: Tuple[int, int] = (1920, 1080)
) -> Dict[str, float]:
    """
    Extract display bounds from event display metadata.

    Args:
        event_display: Display metadata from event JSON
        default_resolution: Default resolution if display info is missing

    Returns:
        Dictionary with display bounds
    """
    if event_display and 'bounds' in event_display:
        bounds = event_display['bounds']
        return {
            'x': float(bounds.get('x', 0)),
            'y': float(bounds.get('y', 0)),
            'width': float(bounds.get('width', default_resolution[0])),
            'height': float(bounds.get('height', default_resolution[1]))
        }

    # Fallback to default
    return {
        'x': 0.0,
        'y': 0.0,
        'width': float(default_resolution[0]),
        'height': float(default_resolution[1])
    }


def normalize_to_target_resolution(
    x_norm: float,
    y_norm: float,
    source_display_bounds: Dict[str, float],
    target_resolution: Tuple[int, int] = (1920, 1080)
) -> Tuple[float, float]:
    """
    Normalize coordinates to a target resolution (e.g., for visualization).

    This is useful when you want to visualize predictions on a different
    resolution than the original display.

    Args:
        x_norm: Normalized x coordinate in [0, 1]
        y_norm: Normalized y coordinate in [0, 1]
        source_display_bounds: Original display bounds
        target_resolution: Target (width, height)

    Returns:
        Tuple of (x_target, y_target) in target resolution coordinates
    """
    # Since coordinates are already normalized, just scale to target resolution
    x_target = x_norm * target_resolution[0]
    y_target = y_norm * target_resolution[1]

    return x_target, y_target
