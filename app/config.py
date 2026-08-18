from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    app_env: str = "development"
    ocr_api_key: str = ""
    max_upload_mb: int = 10
    ocr_lang: str = "en"
    ocr_min_confidence: float = 0.25
    paddleocr_device: str = "cpu"
    ocr_model_cache_dir: str = ".paddleocr"
    ocr_min_blur_score: float = 80.0
    ocr_max_skew_degrees: float = 7.0
    ocr_target_width: int = 1280
    ocr_warmup_on_start: bool = True
    ocr_detection_model: str = "PP-OCRv5_mobile_det"
    ocr_recognition_model: str = "latin_PP-OCRv5_mobile_rec"

    model_config = SettingsConfigDict(env_file=".env", extra="ignore")


@lru_cache
def get_settings() -> Settings:
    return Settings()
