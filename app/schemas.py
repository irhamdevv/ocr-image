from typing import Literal

from pydantic import BaseModel, Field


class OcrField(BaseModel):
    value: str | None = None
    confidence: float = Field(default=0, ge=0, le=1)


class KtpFields(BaseModel):
    nik: OcrField
    nama: OcrField
    tempat_lahir: OcrField
    tanggal_lahir: OcrField
    jenis_kelamin: OcrField
    golongan_darah: OcrField
    alamat: OcrField
    rt_rw: OcrField
    kelurahan_desa: OcrField
    kecamatan: OcrField
    agama: OcrField
    status_perkawinan: OcrField
    pekerjaan: OcrField
    kewarganegaraan: OcrField


class ValidationResult(BaseModel):
    nik_valid: bool
    warnings: list[str] = Field(default_factory=list)


class OcrResponse(BaseModel):
    status: Literal["success", "needs_review"]
    data: KtpFields
    validation: ValidationResult
    requires_user_review: Literal[True] = True
    persisted: Literal[False] = False
    processing_ms: int
    processing_seconds: float = Field(ge=0)
