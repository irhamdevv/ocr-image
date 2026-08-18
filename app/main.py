import hmac
import time
from contextlib import asynccontextmanager

from anyio import to_thread
from fastapi import Depends, FastAPI, File, Header, HTTPException, UploadFile, status
from fastapi.middleware.cors import CORSMiddleware

from app.config import Settings, get_settings
from app.schemas import OcrResponse
from app.services.image_quality import ImageQualityError, assess_image_quality
from app.services.ktp_parser import parse_ktp
from app.services.ocr_engine import OcrUnavailableError, recognize, warmup
from app.services.preprocessor import InvalidImageError, decode_image, preprocess_image

@asynccontextmanager
async def lifespan(_app: FastAPI):
    settings = get_settings()
    if settings.ocr_warmup_on_start:
        await to_thread.run_sync(warmup)
    yield


app = FastAPI(
    title="KTP OCR Service",
    version="0.1.0",
    description="Service OCR lokal. Hasil selalu berupa draft dan tidak disimpan.",
    lifespan=lifespan,
)
app.add_middleware(
    CORSMiddleware,
    allow_origins=[],
    allow_credentials=False,
    allow_methods=["GET", "POST"],
    allow_headers=["Content-Type", "X-API-Key"],
)


def authorize(
    x_api_key: str | None = Header(default=None),
    settings: Settings = Depends(get_settings),
) -> None:
    if settings.ocr_api_key and not (
        x_api_key and hmac.compare_digest(x_api_key, settings.ocr_api_key)
    ):
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="API key tidak valid")


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/api/v1/ocr/ktp", response_model=OcrResponse, dependencies=[Depends(authorize)])
async def ocr_ktp(
    file: UploadFile = File(..., description="Gambar KTP JPEG, PNG, atau WebP"),
    settings: Settings = Depends(get_settings),
) -> OcrResponse:
    started = time.perf_counter()
    limit = settings.max_upload_mb * 1024 * 1024
    content = await file.read(limit + 1)
    await file.close()
    if not content:
        raise HTTPException(status_code=400, detail="File gambar kosong")
    if len(content) > limit:
        raise HTTPException(status_code=413, detail=f"Ukuran maksimum {settings.max_upload_mb} MB")

    try:
        image = await to_thread.run_sync(
            preprocess_image,
            decode_image(content),
            settings.ocr_target_width,
        )
        assess_image_quality(
            image,
            minimum_blur_score=settings.ocr_min_blur_score,
            maximum_skew_degrees=settings.ocr_max_skew_degrees,
        )
        lines = await to_thread.run_sync(recognize, image)
    except InvalidImageError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except ImageQualityError as exc:
        raise HTTPException(
            status_code=422,
            detail={
                "code": "IMAGE_QUALITY_REJECTED",
                "message": str(exc),
                "problems": exc.problems,
                "metrics": {
                    "blur_score": exc.quality.blur_score,
                    "minimum_blur_score": settings.ocr_min_blur_score,
                    "skew_degrees": exc.quality.skew_degrees,
                    "maximum_skew_degrees": settings.ocr_max_skew_degrees,
                },
            },
        ) from exc
    except OcrUnavailableError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc

    fields, validation = parse_ktp(lines, settings.ocr_min_confidence)
    elapsed = round((time.perf_counter() - started) * 1000)
    return OcrResponse(
        status="success" if validation.nik_valid and not validation.warnings else "needs_review",
        data=fields,
        validation=validation,
        requires_user_review=True,
        persisted=False,
        processing_ms=elapsed,
        processing_seconds=round(elapsed / 1000, 3),
    )
