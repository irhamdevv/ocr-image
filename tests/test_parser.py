from app.services.ktp_parser import parse_ktp
from app.services.ocr_engine import OcrLine


def test_parse_complete_ktp():
    lines = [
        OcrLine("NIK : 5271010101900001", 0.98),
        OcrLine("Nama : BUDI SANTOSO", 0.97),
        OcrLine("Tempat/Tgl Lahir : MATARAM, 01-01-1990", 0.96),
        OcrLine("Jenis Kelamin : LAKI-LAKI Gol. Darah : O", 0.95),
        OcrLine("Alamat : JL MAJAPAHIT NO 1", 0.94),
        OcrLine("RT/RW : 001/002", 0.93),
        OcrLine("Kel/Desa : MATARAM BARAT", 0.92),
        OcrLine("Kecamatan : SELAPARANG", 0.91),
        OcrLine("Agama : ISLAM", 0.90),
        OcrLine("Status Perkawinan : KAWIN", 0.89),
        OcrLine("Pekerjaan : KARYAWAN SWASTA", 0.88),
        OcrLine("Kewarganegaraan : WNI", 0.87),
    ]

    fields, validation = parse_ktp(lines, 0.25)

    assert fields.nik.value == "5271010101900001"
    assert fields.tanggal_lahir.value == "1990-01-01"
    assert fields.jenis_kelamin.value == "LAKI-LAKI"
    assert fields.golongan_darah.value == "O"
    assert validation.nik_valid is True


def test_reject_non_16_digit_nik():
    fields, validation = parse_ktp([OcrLine("NIK: 12345", 0.99)], 0.25)

    assert fields.nik.value is None
    assert validation.nik_valid is False
    assert "NIK tidak ditemukan atau bukan 16 digit" in validation.warnings


def test_remove_separator_when_value_is_on_next_line():
    lines = [
        OcrLine("Nama", 0.99),
        OcrLine(": MIRA SETIAWAN", 0.98),
        OcrLine("Alamat", 0.97),
        OcrLine(": JL. PASTI CEPAT A7/66", 0.96),
    ]

    fields, _validation = parse_ktp(lines, 0.25)

    assert fields.nama.value == "MIRA SETIAWAN"
    assert fields.alamat.value == "JL. PASTI CEPAT A7/66"
