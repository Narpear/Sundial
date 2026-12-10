"""conventions.py: the one place that says what 'left' means. Everything else depends on it,
so a sign error here would silently flip every reward."""
import pytest

from sundial.data.conventions import angle_deg, angular_error_deg, light_vector, opposite


def test_light_from_left_points_left_in_image_coordinates():
    assert light_vector("left") == (-1.0, 0.0)
    assert light_vector("right") == (1.0, 0.0)
    assert light_vector(None) is None


def test_opposite():
    assert opposite("left") == "right" and opposite("right") == "left"
    with pytest.raises(ValueError):
        opposite("up")


def test_angles_use_image_coordinates_with_y_down():
    assert angle_deg((1, 0)) == 0
    assert angle_deg((0, 1)) == 90  # +y is down in an image


def test_angular_error():
    assert angular_error_deg((1, 0), (1, 0)) == 0
    assert angular_error_deg((1, 0), (-1, 0)) == pytest.approx(180)
    assert angular_error_deg((1, 0), (0, 5)) == pytest.approx(90)  # length does not matter
    with pytest.raises(ValueError):
        angular_error_deg((0, 0), (1, 0))
