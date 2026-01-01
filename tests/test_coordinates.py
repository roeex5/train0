"""
Tests for coordinate normalization utilities.
"""

import pytest
from src.utils.coordinate_utils import (
    normalize_coordinates,
    denormalize_coordinates,
    calculate_pixel_distance,
    get_primary_display_bounds
)


class TestCoordinateNormalization:
    """Test coordinate normalization functions."""

    def test_normalize_primary_display(self):
        """Test normalization on primary display."""
        display_bounds = {'x': 0, 'y': 0, 'width': 1920, 'height': 1080}

        # Center of screen
        x_norm, y_norm = normalize_coordinates(960, 540, display_bounds)
        assert abs(x_norm - 0.5) < 1e-6
        assert abs(y_norm - 0.5) < 1e-6

        # Top-left corner
        x_norm, y_norm = normalize_coordinates(0, 0, display_bounds)
        assert abs(x_norm - 0.0) < 1e-6
        assert abs(y_norm - 0.0) < 1e-6

        # Bottom-right corner
        x_norm, y_norm = normalize_coordinates(1920, 1080, display_bounds)
        assert abs(x_norm - 1.0) < 1e-6
        assert abs(y_norm - 1.0) < 1e-6

    def test_normalize_secondary_display_negative_coords(self):
        """Test normalization with negative coordinates (secondary display)."""
        # Display 117 from actual data: x=-1920, y=24, width=1920, height=1080
        display_bounds = {'x': -1920, 'y': 24, 'width': 1920, 'height': 1080}

        # Center of secondary display
        x_norm, y_norm = normalize_coordinates(-960, 564, display_bounds)
        assert abs(x_norm - 0.5) < 1e-6
        assert abs(y_norm - 0.5) < 1e-6

        # Top-left of secondary display
        x_norm, y_norm = normalize_coordinates(-1920, 24, display_bounds)
        assert abs(x_norm - 0.0) < 1e-6
        assert abs(y_norm - 0.0) < 1e-6

    def test_normalize_with_clipping(self):
        """Test that clipping works correctly."""
        display_bounds = {'x': 0, 'y': 0, 'width': 1920, 'height': 1080}

        # Out of bounds coordinate (should clip)
        x_norm, y_norm = normalize_coordinates(2500, 1500, display_bounds, clip=True)
        assert x_norm == 1.0
        assert y_norm == 1.0

        # Negative coordinate (should clip to 0)
        x_norm, y_norm = normalize_coordinates(-100, -50, display_bounds, clip=True)
        assert x_norm == 0.0
        assert y_norm == 0.0

    def test_normalize_without_clipping(self):
        """Test normalization without clipping."""
        display_bounds = {'x': 0, 'y': 0, 'width': 1920, 'height': 1080}

        # Out of bounds coordinate (should NOT clip)
        x_norm, y_norm = normalize_coordinates(2500, 1500, display_bounds, clip=False)
        assert x_norm > 1.0
        assert y_norm > 1.0


class TestCoordinateDenormalization:
    """Test coordinate denormalization functions."""

    def test_denormalize_primary_display(self):
        """Test denormalization on primary display."""
        display_bounds = {'x': 0, 'y': 0, 'width': 1920, 'height': 1080}

        # Center
        x, y = denormalize_coordinates(0.5, 0.5, display_bounds)
        assert abs(x - 960) < 1e-6
        assert abs(y - 540) < 1e-6

        # Top-left
        x, y = denormalize_coordinates(0.0, 0.0, display_bounds)
        assert abs(x - 0) < 1e-6
        assert abs(y - 0) < 1e-6

    def test_denormalize_secondary_display(self):
        """Test denormalization with negative display offset."""
        display_bounds = {'x': -1920, 'y': 24, 'width': 1920, 'height': 1080}

        # Center
        x, y = denormalize_coordinates(0.5, 0.5, display_bounds)
        assert abs(x - (-960)) < 1e-6
        assert abs(y - 564) < 1e-6

    def test_roundtrip_normalization(self):
        """Test that normalize -> denormalize is identity."""
        display_bounds = {'x': 0, 'y': 0, 'width': 3840, 'height': 2160}

        original_x, original_y = 1920, 1080

        # Normalize
        x_norm, y_norm = normalize_coordinates(original_x, original_y, display_bounds)

        # Denormalize
        x, y = denormalize_coordinates(x_norm, y_norm, display_bounds)

        assert abs(x - original_x) < 1e-6
        assert abs(y - original_y) < 1e-6


class TestPixelDistance:
    """Test pixel distance calculation."""

    def test_pixel_distance_zero(self):
        """Test distance when coordinates are identical."""
        display_bounds = {'x': 0, 'y': 0, 'width': 1920, 'height': 1080}

        distance = calculate_pixel_distance(0.5, 0.5, 0.5, 0.5, display_bounds)
        assert abs(distance - 0) < 1e-6

    def test_pixel_distance_horizontal(self):
        """Test horizontal distance."""
        display_bounds = {'x': 0, 'y': 0, 'width': 1920, 'height': 1080}

        # Predict 0.6, true 0.5 (both at y=0.5)
        # Delta x = 0.1 * 1920 = 192 pixels
        distance = calculate_pixel_distance(0.6, 0.5, 0.5, 0.5, display_bounds)
        assert abs(distance - 192) < 1e-6

    def test_pixel_distance_diagonal(self):
        """Test diagonal distance."""
        display_bounds = {'x': 0, 'y': 0, 'width': 1920, 'height': 1080}

        # Predict (0, 0), true (1, 1)
        # Distance = sqrt((1920)^2 + (1080)^2) = 2202.9
        distance = calculate_pixel_distance(0.0, 0.0, 1.0, 1.0, display_bounds)
        expected = (1920**2 + 1080**2) ** 0.5
        assert abs(distance - expected) < 1e-3


class TestDisplayBounds:
    """Test display bounds extraction."""

    def test_extract_display_bounds(self):
        """Test extracting bounds from event display metadata."""
        event_display = {
            'id': 116,
            'bounds': {
                'x': 0,
                'y': 0,
                'width': 1920,
                'height': 1080
            },
            'isPrimary': True
        }

        bounds = get_primary_display_bounds(event_display)
        assert bounds['x'] == 0.0
        assert bounds['y'] == 0.0
        assert bounds['width'] == 1920.0
        assert bounds['height'] == 1080.0

    def test_extract_display_bounds_negative_offset(self):
        """Test extracting bounds with negative offset."""
        event_display = {
            'id': 117,
            'bounds': {
                'x': -1920,
                'y': 24,
                'width': 1920,
                'height': 1080
            },
            'isPrimary': False
        }

        bounds = get_primary_display_bounds(event_display)
        assert bounds['x'] == -1920.0
        assert bounds['y'] == 24.0
        assert bounds['width'] == 1920.0
        assert bounds['height'] == 1080.0

    def test_default_display_bounds(self):
        """Test default bounds when display info is missing."""
        bounds = get_primary_display_bounds(None)
        assert bounds['x'] == 0.0
        assert bounds['y'] == 0.0
        assert bounds['width'] == 1920.0
        assert bounds['height'] == 1080.0


if __name__ == '__main__':
    pytest.main([__file__, '-v'])
