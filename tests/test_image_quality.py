import cv2
import numpy as np
import pytest

from app.services.image_quality import ImageQualityError, assess_image_quality


def _text_image() -> np.ndarray:
    image = np.full((500, 900, 3), 255, dtype=np.uint8)
    for row in range(80, 450, 55):
        cv2.putText(image, "NIK 5271010101900001", (50, row), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 2)
    return image


def test_reject_blurred_image():
    blurred = cv2.GaussianBlur(_text_image(), (41, 41), 0)

    with pytest.raises(ImageQualityError) as error:
        assess_image_quality(blurred, minimum_blur_score=80, maximum_skew_degrees=7)

    assert "blurred" in error.value.problems


def test_accept_sharp_straight_image():
    quality = assess_image_quality(_text_image(), minimum_blur_score=80, maximum_skew_degrees=7)

    assert quality.blur_score >= 80
    assert quality.skew_degrees is not None
    assert abs(quality.skew_degrees) <= 7


def test_reject_skewed_image():
    image = _text_image()
    matrix = cv2.getRotationMatrix2D((450, 250), 13, 1)
    rotated = cv2.warpAffine(image, matrix, (900, 500), borderValue=(255, 255, 255))

    with pytest.raises(ImageQualityError) as error:
        assess_image_quality(rotated, minimum_blur_score=40, maximum_skew_degrees=7)

    assert "skewed" in error.value.problems
