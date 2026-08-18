from dataclasses import dataclass
from functools import lru_cache
import os
from pathlib import Path
from typing import Any

import numpy as np

from app.config import get_settings


@dataclass(frozen=True)
class OcrLine:
    text: str
    confidence: float


class OcrUnavailableError(RuntimeError):
    pass


@lru_cache(maxsize=1)
def _engine() -> Any:
    settings = get_settings()
    cache_dir = Path(settings.ocr_model_cache_dir).resolve()
    cache_dir.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("PADDLE_PDX_CACHE_HOME", str(cache_dir))
    try:
        from paddleocr import PaddleOCR
    except ImportError as exc:
        raise OcrUnavailableError(
            "PaddleOCR belum terpasang. Pasang requirements-ocr.txt dan PaddlePaddle."
        ) from exc

    return PaddleOCR(
        text_detection_model_name=settings.ocr_detection_model,
        text_recognition_model_name=settings.ocr_recognition_model,
        use_doc_orientation_classify=False,
        use_doc_unwarping=False,
        use_textline_orientation=False,
        text_det_limit_side_len=settings.ocr_target_width,
        text_det_limit_type="max",
        device=settings.paddleocr_device,
    )


def warmup() -> None:
    """Load model weights before the API starts accepting requests."""
    _engine()


def recognize(image: np.ndarray) -> list[OcrLine]:
    try:
        predictions = _engine().predict(image)
    except OcrUnavailableError:
        raise
    except Exception as exc:
        raise RuntimeError("PaddleOCR gagal memproses gambar") from exc

    lines: list[OcrLine] = []
    for prediction in predictions:
        payload = prediction.json if hasattr(prediction, "json") else prediction
        if callable(payload):
            payload = payload()
        if isinstance(payload, str):
            import json

            payload = json.loads(payload)
        result = payload.get("res", payload) if isinstance(payload, dict) else {}
        texts = result.get("rec_texts", [])
        scores = result.get("rec_scores", [])
        for text, score in zip(texts, scores):
            cleaned = str(text).strip()
            if cleaned:
                lines.append(OcrLine(cleaned, max(0.0, min(1.0, float(score)))))
    return lines
