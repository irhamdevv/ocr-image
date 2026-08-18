import re
from dataclasses import dataclass
from datetime import datetime

from app.schemas import KtpFields, OcrField, ValidationResult
from app.services.ocr_engine import OcrLine


LABELS = {
    "nik": (r"^N[Il1]K\b",),
    "nama": (r"^NAMA\b",),
    "lahir": (r"^TEMPAT\s*[/,]?\s*TGL\s*LAHIR\b", r"^TEMPAT.*LAHIR\b"),
    "jenis_kelamin": (r"^JENIS\s*KELAMIN\b",),
    "alamat": (r"^ALAMAT\b",),
    "rt_rw": (r"^RT\s*[/\\-]?\s*RW\b",),
    "kelurahan_desa": (r"^KEL\s*[/\\-]?\s*DESA\b", r"^KELURAHAN\b"),
    "kecamatan": (r"^KECAMATAN\b",),
    "agama": (r"^AGAMA\b",),
    "status_perkawinan": (r"^STATUS\s*PERKAWINAN\b",),
    "pekerjaan": (r"^PEKERJAAN\b",),
    "kewarganegaraan": (r"^KEWARGANEGARAAN\b",),
}


@dataclass(frozen=True)
class ParsedValue:
    value: str | None
    confidence: float


def _trim_separator(text: str) -> str:
    return re.sub(r"^[\s:;|.,-]+", "", text).strip()


def _clean_value(text: str, patterns: tuple[str, ...]) -> str:
    value = text
    for pattern in patterns:
        value = re.sub(pattern, "", value, flags=re.IGNORECASE)
    return _trim_separator(value)


def _labelled(lines: list[OcrLine], key: str) -> ParsedValue:
    patterns = LABELS[key]
    for index, line in enumerate(lines):
        if any(re.search(pattern, line.text, re.IGNORECASE) for pattern in patterns):
            value = _clean_value(line.text, patterns)
            if value:
                return ParsedValue(value, line.confidence)
            if index + 1 < len(lines):
                following = lines[index + 1]
                return ParsedValue(
                    _trim_separator(following.text),
                    min(line.confidence, following.confidence),
                )
    return ParsedValue(None, 0)


def _field(parsed: ParsedValue) -> OcrField:
    return OcrField(value=parsed.value or None, confidence=round(parsed.confidence, 4))


def _parse_nik(lines: list[OcrLine]) -> ParsedValue:
    labelled = _labelled(lines, "nik")
    candidates = [labelled] + [ParsedValue(line.text, line.confidence) for line in lines]
    for candidate in candidates:
        if not candidate.value:
            continue
        normalized = candidate.value.upper().translate(str.maketrans({"O": "0", "I": "1", "L": "1", "S": "5"}))
        digits = re.sub(r"\D", "", normalized)
        if len(digits) == 16:
            return ParsedValue(digits, candidate.confidence)
    return ParsedValue(None, 0)


def _parse_birth(lines: list[OcrLine]) -> tuple[ParsedValue, ParsedValue]:
    birth = _labelled(lines, "lahir")
    if not birth.value:
        return ParsedValue(None, 0), ParsedValue(None, 0)
    match = re.search(r"(\d{2})[-/.](\d{2})[-/.](\d{4})", birth.value)
    if not match:
        return birth, ParsedValue(None, 0)
    raw_date = match.group(0)
    place = birth.value[: match.start()].rstrip(" ,.-") or None
    try:
        iso_date = datetime.strptime(raw_date.replace("/", "-").replace(".", "-"), "%d-%m-%Y").date().isoformat()
    except ValueError:
        iso_date = None
    return ParsedValue(place, birth.confidence), ParsedValue(iso_date, birth.confidence if iso_date else 0)


def _parse_gender_and_blood(lines: list[OcrLine]) -> tuple[ParsedValue, ParsedValue]:
    combined = _labelled(lines, "jenis_kelamin")
    if not combined.value:
        return ParsedValue(None, 0), ParsedValue(None, 0)
    upper = combined.value.upper()
    gender_match = re.search(r"LAKI[\s-]*LAKI|PEREMPUAN", upper)
    blood_match = re.search(r"(?:GOL\.?\s*DARAH\s*[:;]?\s*)?(AB|A|B|O)\b", upper)
    gender = gender_match.group(0).replace(" ", "-") if gender_match else None
    blood = blood_match.group(1) if blood_match else None
    return ParsedValue(gender, combined.confidence if gender else 0), ParsedValue(blood, combined.confidence if blood else 0)


def parse_ktp(lines: list[OcrLine], minimum_confidence: float) -> tuple[KtpFields, ValidationResult]:
    nik = _parse_nik(lines)
    place, birth_date = _parse_birth(lines)
    gender, blood = _parse_gender_and_blood(lines)
    values = {
        "nik": nik,
        "nama": _labelled(lines, "nama"),
        "tempat_lahir": place,
        "tanggal_lahir": birth_date,
        "jenis_kelamin": gender,
        "golongan_darah": blood,
        "alamat": _labelled(lines, "alamat"),
        "rt_rw": _labelled(lines, "rt_rw"),
        "kelurahan_desa": _labelled(lines, "kelurahan_desa"),
        "kecamatan": _labelled(lines, "kecamatan"),
        "agama": _labelled(lines, "agama"),
        "status_perkawinan": _labelled(lines, "status_perkawinan"),
        "pekerjaan": _labelled(lines, "pekerjaan"),
        "kewarganegaraan": _labelled(lines, "kewarganegaraan"),
    }
    warnings = [f"Confidence rendah: {key}" for key, item in values.items() if item.value and item.confidence < minimum_confidence]
    if not nik.value:
        warnings.insert(0, "NIK tidak ditemukan atau bukan 16 digit")
    missing = [key for key, item in values.items() if not item.value]
    if missing:
        warnings.append("Field belum terbaca: " + ", ".join(missing))
    return KtpFields(**{key: _field(value) for key, value in values.items()}), ValidationResult(
        nik_valid=bool(nik.value and re.fullmatch(r"\d{16}", nik.value)),
        warnings=warnings,
    )
