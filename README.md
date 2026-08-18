# KTP OCR Service

Service FastAPI untuk membaca KTP dengan PaddleOCR pada server sendiri. Gambar diproses di memori dan hasil OCR **tidak pernah disimpan sebagai data final**. Respons selalu menandai bahwa hasil wajib diperiksa pengguna.

## Persyaratan

- Python 3.12 (project memakai `pyenv` 3.12.2)
- PaddlePaddle CPU (otomatis dari `requirements-ocr.txt`), atau paket GPU yang
  sesuai dengan CUDA server

## Instalasi

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements-ocr.txt
```

Untuk server NVIDIA, ganti paket `paddlepaddle` dengan `paddlepaddle-gpu`
mengikuti [panduan instalasi resmi PaddlePaddle](https://www.paddlepaddle.org.cn/install/quick).

Salin konfigurasi dan jalankan API:

```bash
cp .env.example .env
uvicorn app.main:app --reload --host 127.0.0.1 --port 8000
```

Dokumentasi interaktif tersedia di `http://127.0.0.1:8000/docs`.

Model disimpan dalam folder lokal `.paddleocr/` (diabaikan Git). Saat pertama kali
PaddleOCR dijalankan, model bawaan dapat diunduh. Untuk server produksi tanpa
akses internet, siapkan cache model tersebut saat deployment.

Sebelum OCR, service menolak gambar yang terlalu buram atau masih terlalu miring.
Ambang dapat disesuaikan melalui `OCR_MIN_BLUR_SCORE` dan
`OCR_MAX_SKEW_DEGREES`. Nilai awalnya masing-masing `80` dan `7` derajat.

Untuk mempercepat CPU, konfigurasi awal memakai detector `PP-OCRv5_mobile` dan
recognizer Latin `PP-OCRv5_mobile`, lebar gambar kerja 1280 px, serta classifier
orientasi Paddle dimatikan karena orientasi dan perspektif sudah ditangani saat
preprocessing. Model dimuat saat startup (`OCR_WARMUP_ON_START=true`), sehingga
startup lebih lama tetapi request pertama tidak menanggung waktu pemuatan model.

## Uji dengan Postman

- Method: `POST`
- URL: `http://127.0.0.1:8000/api/v1/ocr/ktp`
- Body: `form-data`
- Key: `file`, tipe **File**, lalu pilih gambar KTP
- Header opsional: `X-API-Key`, wajib jika `OCR_API_KEY` di `.env` diisi

Contoh bentuk respons:

```json
{
  "status": "needs_review",
  "data": {
    "nik": {"value": "5271010101900001", "confidence": 0.98},
    "nama": {"value": "BUDI SANTOSO", "confidence": 0.97}
  },
  "validation": {"nik_valid": true, "warnings": []},
  "requires_user_review": true,
  "persisted": false,
  "processing_ms": 1240,
  "processing_seconds": 1.24
}
```

## Batas tanggung jawab

Service ini hanya menghasilkan draft hasil OCR. Pemeriksaan duplikasi NIK dan penyimpanan pendonor dilakukan oleh Laravel setelah pengguna mengoreksi data dan menekan tombol Simpan. Jangan mencatat isi OCR atau gambar KTP ke log aplikasi.
