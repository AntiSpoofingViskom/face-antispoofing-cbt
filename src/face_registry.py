"""Penyimpanan data wajah terdaftar.

Struktur data di disk::

    data/faces/
        registry.csv                 # metadata satu baris per orang
        <slug>-<id>/
            <timestamp>-<id>.jpg     # satu foto wajah per orang

CSV memakai path relatif terhadap ``root`` supaya folder mudah dipindah atau
di-backup. Foto disimpan sebagai JPEG 224x224 hasil crop wajah.
"""
from __future__ import annotations

import csv
import os
import re
import threading
import uuid
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

COLUMNS = ["id", "nama", "label", "file_foto", "dibuat", "diubah"]
PHOTO_SIZE = 224
JPEG_QUALITY = 95

# Satu penulis cukup untuk kebutuhan aplikasi; lock menjaga penulisan CSV
# tetap utuh bila registrasi dan admin dipanggil hampir bersamaan.
_LOCK = threading.Lock()


class FaceRegistryError(Exception):
    """Kesalahan umum pada penyimpanan data wajah."""


class DuplicateNameError(FaceRegistryError):
    """Nama sudah terdaftar (perbandingan tanpa membedakan huruf besar/kecil)."""


class RecordNotFoundError(FaceRegistryError):
    """Baris data tidak ditemukan."""


def _now() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def _clean_name(nama: str) -> str:
    return " ".join(str(nama or "").split())


def _slug(nama: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "-", nama.lower()).strip("-")
    return slug or "wajah"


def _to_square(image_bgr: np.ndarray) -> np.ndarray:
    """Pad gambar menjadi persegi (tanpa distorsi) lalu resize ke PHOTO_SIZE."""
    height, width = image_bgr.shape[:2]
    side = max(height, width)
    top = (side - height) // 2
    bottom = side - height - top
    left = (side - width) // 2
    right = side - width - left
    padded = cv2.copyMakeBorder(
        image_bgr, top, bottom, left, right, cv2.BORDER_CONSTANT, value=(0, 0, 0)
    )
    return cv2.resize(padded, (PHOTO_SIZE, PHOTO_SIZE), interpolation=cv2.INTER_AREA)


@dataclass(frozen=True)
class FaceRecord:
    id: str
    nama: str
    label: str
    file_foto: str
    dibuat: str
    diubah: str


class FaceRegistry:
    """Baca/tulis ``registry.csv`` beserta file foto wajah."""

    def __init__(self, root: str | Path = "data/faces") -> None:
        self.root = Path(root)
        self.csv_path = self.root / "registry.csv"
        self.root.mkdir(parents=True, exist_ok=True)
        if not self.csv_path.exists():
            self._write_rows([])

    # -- baca ---------------------------------------------------------------
    def _read_rows(self) -> list[dict[str, str]]:
        if not self.csv_path.exists():
            return []
        with self.csv_path.open("r", encoding="utf-8-sig", newline="") as handle:
            reader = csv.DictReader(handle)
            rows = []
            for raw in reader:
                rows.append({column: str(raw.get(column) or "") for column in COLUMNS})
        return rows

    def _write_rows(self, rows: list[dict[str, str]]) -> None:
        """Tulis CSV secara atomik agar tidak korup bila proses terhenti."""
        temp_path = self.csv_path.with_suffix(".csv.tmp")
        with temp_path.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=COLUMNS)
            writer.writeheader()
            for row in rows:
                writer.writerow({column: row.get(column, "") for column in COLUMNS})
        os.replace(temp_path, self.csv_path)

    def records(self) -> list[FaceRecord]:
        return [FaceRecord(**row) for row in self._read_rows()]

    def count(self) -> int:
        return len(self._read_rows())

    def find(self, record_id: str) -> FaceRecord:
        for row in self._read_rows():
            if row["id"] == record_id:
                return FaceRecord(**row)
        raise RecordNotFoundError(f"Data wajah tidak ditemukan: {record_id}")

    def name_exists(self, nama: str, exclude_id: str | None = None) -> bool:
        target = _clean_name(nama).casefold()
        if not target:
            return False
        return any(
            row["nama"].casefold() == target and row["id"] != exclude_id
            for row in self._read_rows()
        )

    def photo_path(self, record: FaceRecord) -> Path:
        return self.root / record.file_foto

    def load_photo(self, record: FaceRecord) -> np.ndarray | None:
        path = self.photo_path(record)
        if not path.exists():
            return None
        return cv2.imread(str(path), cv2.IMREAD_COLOR)

    def to_dataframe(self) -> "object":
        """DataFrame siap tampil (kolom id, nama, label, dibuat, diubah)."""
        import pandas as pd

        rows = [
            {
                "id": row["id"],
                "nama": row["nama"],
                "label": row["label"],
                "dibuat": row["dibuat"],
                "diubah": row["diubah"],
            }
            for row in self._read_rows()
        ]
        return pd.DataFrame(rows, columns=["id", "nama", "label", "dibuat", "diubah"])

    # -- tulis --------------------------------------------------------------
    def _ensure_unique(
        self,
        nama: str,
        rows: list[dict[str, str]],
        exclude_id: str | None = None,
    ) -> None:
        target = nama.casefold()
        for row in rows:
            if row["id"] == exclude_id:
                continue
            if row["nama"].casefold() == target:
                raise DuplicateNameError(f"Nama '{nama}' sudah terdaftar.")

    def _write_photo(self, path: Path, image_bgr: np.ndarray) -> None:
        if image_bgr is None or not isinstance(image_bgr, np.ndarray) or image_bgr.size == 0:
            raise FaceRegistryError("Foto wajah tidak valid.")
        prepared = _to_square(image_bgr)
        ok, buffer = cv2.imencode(
            ".jpg", prepared, [int(cv2.IMWRITE_JPEG_QUALITY), JPEG_QUALITY]
        )
        if not ok:
            raise FaceRegistryError("Gagal meng-encode foto wajah menjadi JPEG.")
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(buffer.tobytes())

    def add(
        self,
        nama: str,
        image_bgr: np.ndarray,
        label: str | None = None,
    ) -> FaceRecord:
        cleaned = _clean_name(nama)
        if not cleaned:
            raise FaceRegistryError("Nama tidak boleh kosong.")

        with _LOCK:
            rows = self._read_rows()
            self._ensure_unique(cleaned, rows)

            record_id = uuid.uuid4().hex
            person_dir = f"{_slug(cleaned)}-{record_id[:6]}"
            filename = f"{datetime.now():%Y%m%d-%H%M%S}-{record_id[:6]}.jpg"
            relative = f"{person_dir}/{filename}"
            self._write_photo(self.root / relative, image_bgr)

            timestamp = _now()
            row = {
                "id": record_id,
                "nama": cleaned,
                "label": _clean_name(label or "") or _slug(cleaned),
                "file_foto": relative,
                "dibuat": timestamp,
                "diubah": timestamp,
            }
            rows.append(row)
            self._write_rows(rows)
            return FaceRecord(**row)

    def update(
        self,
        record_id: str,
        nama: str | None = None,
        label: str | None = None,
    ) -> FaceRecord:
        with _LOCK:
            rows = self._read_rows()
            row = next((item for item in rows if item["id"] == record_id), None)
            if row is None:
                raise RecordNotFoundError(f"Data wajah tidak ditemukan: {record_id}")

            if nama is not None:
                cleaned = _clean_name(nama)
                if not cleaned:
                    raise FaceRegistryError("Nama tidak boleh kosong.")
                if cleaned.casefold() != row["nama"].casefold():
                    self._ensure_unique(cleaned, rows, exclude_id=record_id)
                row["nama"] = cleaned

            if label is not None:
                row["label"] = _clean_name(label) or _slug(row["nama"])

            row["diubah"] = _now()
            self._write_rows(rows)
            return FaceRecord(**row)

    def replace_photo(self, record_id: str, image_bgr: np.ndarray) -> FaceRecord:
        with _LOCK:
            rows = self._read_rows()
            row = next((item for item in rows if item["id"] == record_id), None)
            if row is None:
                raise RecordNotFoundError(f"Data wajah tidak ditemukan: {record_id}")

            old_path = self.root / row["file_foto"]
            person_dir = old_path.parent
            filename = f"{datetime.now():%Y%m%d-%H%M%S}-{record_id[:6]}.jpg"
            relative = f"{person_dir.name}/{filename}"
            self._write_photo(self.root / relative, image_bgr)

            row["file_foto"] = relative
            row["diubah"] = _now()
            self._write_rows(rows)

            if old_path != self.root / relative and old_path.exists():
                old_path.unlink()
            return FaceRecord(**row)

    def delete(self, record_id: str) -> None:
        with _LOCK:
            rows = self._read_rows()
            row = next((item for item in rows if item["id"] == record_id), None)
            if row is None:
                raise RecordNotFoundError(f"Data wajah tidak ditemukan: {record_id}")

            rows = [item for item in rows if item["id"] != record_id]
            self._write_rows(rows)

            path = self.root / row["file_foto"]
            if path.exists():
                path.unlink()
            parent = path.parent
            try:
                if parent != self.root and parent.exists() and not any(parent.iterdir()):
                    parent.rmdir()
            except OSError:
                # Folder gagal dihapus bukan masalah: data utama sudah bersih.
                pass


__all__ = [
    "COLUMNS",
    "DuplicateNameError",
    "FaceRecord",
    "FaceRegistry",
    "FaceRegistryError",
    "PHOTO_SIZE",
    "RecordNotFoundError",
]
