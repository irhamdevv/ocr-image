from dataclasses import dataclass

import cv2
import numpy as np


@dataclass(frozen=True)
class ImageQuality:
    blur_score: float
    skew_degrees: float | None


class ImageQualityError(ValueError):
    def __init__(self, message: str, quality: ImageQuality, problems: list[str]):
        super().__init__(message)
        self.quality = quality
        self.problems = problems


def _estimate_skew(gray: np.ndarray) -> float | None:
    edges = cv2.Canny(gray, 50, 150, apertureSize=3)
    minimum_line = max(40, int(gray.shape[1] * 0.08))
    lines = cv2.HoughLinesP(
        edges,
        1,
        np.pi / 180,
        threshold=60,
        minLineLength=minimum_line,
        maxLineGap=20,
    )
    if lines is None:
        return None

    angles: list[float] = []
    for x1, y1, x2, y2 in lines[:, 0]:
        angle = float(np.degrees(np.arctan2(y2 - y1, x2 - x1)))
        # Normalisasi garis vertikal/horizontal ke deviasi terdekat dari sumbu.
        angle = ((angle + 45) % 90) - 45
        if abs(angle) <= 30:
            angles.append(angle)
    if len(angles) < 3:
        return None
    return round(float(np.median(angles)), 2)


def assess_image_quality(
    image: np.ndarray,
    minimum_blur_score: float,
    maximum_skew_degrees: float,
) -> ImageQuality:
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    blur_score = round(float(cv2.Laplacian(gray, cv2.CV_64F).var()), 2)
    skew_degrees = _estimate_skew(gray)
    quality = ImageQuality(blur_score=blur_score, skew_degrees=skew_degrees)

    problems: list[str] = []
    if blur_score < minimum_blur_score:
        problems.append("blurred")
    if skew_degrees is not None and abs(skew_degrees) > maximum_skew_degrees:
        problems.append("skewed")

    if problems:
        messages = []
        if "blurred" in problems:
            messages.append("gambar terlalu buram; fokuskan kamera dan ambil ulang")
        if "skewed" in problems:
            messages.append("gambar terlalu miring; sejajarkan KTP dengan bingkai kamera")
        raise ImageQualityError("; ".join(messages), quality, problems)
    return quality

