"""Pengenalan wajah terdaftar memakai LBP uniform histogram.

Pipeline descriptor:
grayscale -> padding persegi -> 128x128 -> equalize -> LBP 8-neighbor
-> histogram 59 bin (uniform pattern) per sel pada grid 8x8.

Foto registrasi dan crop live diperlakukan sama (padding persegi), sehingga
perbedaan proporsi crop tidak lagi menurunkan skor. Saat training setiap foto
diaugmentasi (flip, gamma, kecerahan, rotasi, skala, geser) dan saat mencocokkan
probe dicoba beberapa alignment kecil; skor akhir adalah kemiripan terbaik 0..1.

Model dibangun ulang otomatis ketika ``registry.csv`` berubah.
"""
from __future__ import annotations

import threading
import time
from dataclasses import dataclass

import cv2
import numpy as np

from src.face_registry import FaceRecord, FaceRegistry

FACE_SIZE = (128, 128)
GRID = 8
CELLS = GRID * GRID
BINS = 59  # 58 uniform pattern + 1 non-uniform
DEFAULT_SIMILARITY_THRESHOLD = 0.62


@dataclass(frozen=True)
class IdentityMatch:
    record_id: str
    nama: str
    label: str
    similarity: float


def _build_uniform_table() -> np.ndarray:
    table = np.full(256, BINS - 1, dtype=np.uint8)
    index = 0
    for code in range(256):
        bits = [(code >> bit) & 1 for bit in range(8)]
        transitions = sum(bits[i] != bits[(i + 1) % 8] for i in range(8))
        if transitions <= 2:
            table[code] = index
            index += 1
    return table


_UNIFORM_TABLE = _build_uniform_table()


def _square_gray(gray: np.ndarray) -> np.ndarray:
    """Padding hitam simetris agar wajah tidak terdistorsi saat di-resize."""
    height, width = gray.shape[:2]
    side = max(height, width)
    top = (side - height) // 2
    bottom = side - height - top
    left = (side - width) // 2
    right = side - width - left
    if top or bottom or left or right:
        gray = cv2.copyMakeBorder(
            gray, top, bottom, left, right, cv2.BORDER_CONSTANT, value=0
        )
    return gray


def _normalize_gray(face_bgr: np.ndarray) -> np.ndarray:
    gray = cv2.cvtColor(face_bgr, cv2.COLOR_BGR2GRAY)
    gray = _square_gray(gray)
    return cv2.resize(gray, FACE_SIZE, interpolation=cv2.INTER_AREA)


def _transform(
    gray: np.ndarray,
    flip: bool = False,
    gamma: float | None = None,
    brighten: int = 0,
    rotate: float = 0.0,
    scale: float = 1.0,
    dx: float = 0.0,
    dy: float = 0.0,
) -> np.ndarray:
    if flip:
        gray = cv2.flip(gray, 1)
    if rotate or scale != 1.0 or dx or dy:
        center = (FACE_SIZE[0] / 2.0, FACE_SIZE[1] / 2.0)
        matrix = cv2.getRotationMatrix2D(center, rotate, scale)
        matrix[0, 2] += dx
        matrix[1, 2] += dy
        gray = cv2.warpAffine(
            gray,
            matrix,
            FACE_SIZE,
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REPLICATE,
        )
    if gamma is not None:
        inverse = 1.0 / max(gamma, 1e-6)
        table = np.array(
            [((value / 255.0) ** inverse) * 255.0 for value in range(256)],
            dtype=np.uint8,
        )
        gray = cv2.LUT(gray, table)
    if brighten:
        gray = cv2.convertScaleAbs(gray, alpha=1.0, beta=brighten)
    return cv2.equalizeHist(gray)


def _descriptor(gray: np.ndarray) -> np.ndarray:
    """LBP 8-neighbor + histogram uniform 59 bin per sel grid 8x8."""
    image = gray.astype(np.int16)
    center = image[1:-1, 1:-1]
    height, width = center.shape
    codes = np.zeros((height, width), dtype=np.uint8)

    for bit, (dy, dx) in enumerate(
        ((-1, -1), (-1, 0), (-1, 1), (0, 1), (1, 1), (1, 0), (1, -1), (0, -1))
    ):
        shifted = image[1 + dy : 1 + dy + height, 1 + dx : 1 + dx + width]
        codes |= ((shifted >= center).astype(np.uint8) << bit)

    bins = _UNIFORM_TABLE[codes]
    cell_h = height // GRID
    cell_w = width // GRID
    features = np.empty((CELLS, BINS), dtype=np.float32)
    index = 0
    for row in range(GRID):
        for col in range(GRID):
            cell = bins[
                row * cell_h : (row + 1) * cell_h,
                col * cell_w : (col + 1) * cell_w,
            ]
            histogram = np.bincount(cell.ravel(), minlength=BINS).astype(np.float32)
            total = float(histogram.sum())
            if total > 0:
                histogram /= total
            features[index] = histogram
            index += 1

    return features.reshape(-1)


# flip, gamma, brighten, rotate, scale, dx, dy
_AUGMENTATIONS = (
    (False, None, 0, 0.0, 1.0, 0, 0),
    (True, None, 0, 0.0, 1.0, 0, 0),
    (False, 0.82, 0, 0.0, 1.0, 0, 0),
    (False, 1.22, 0, 0.0, 1.0, 0, 0),
    (False, None, 22, 0.0, 1.0, 0, 0),
    (False, None, -22, 0.0, 1.0, 0, 0),
    (False, None, 0, -6.0, 1.0, 0, 0),
    (False, None, 0, 6.0, 1.0, 0, 0),
    (False, None, 0, 0.0, 0.90, 0, 0),
    (False, None, 0, 0.0, 1.10, 0, 0),
    (False, None, 0, 0.0, 1.0, 6, 0),
    (False, None, 0, 0.0, 1.0, -6, 0),
    (False, None, 0, 0.0, 1.0, 0, 6),
    (False, None, 0, 0.0, 1.0, 0, -6),
)

# (scale, dx, dy) alignment kecil saat mencocokkan wajah live.
_PROBE_ALIGNMENTS = (
    (1.00, 0, 0),
    (0.94, 0, 0),
    (1.06, 0, 0),
    (1.00, 6, 0),
    (1.00, -6, 0),
    (1.00, 0, 6),
    (1.00, 0, -6),
)


def _variants(face_bgr: np.ndarray):
    base = _normalize_gray(face_bgr)
    for flip, gamma, brighten, rotate, scale, dx, dy in _AUGMENTATIONS:
        yield _descriptor(
            _transform(base, flip, gamma, brighten, rotate, scale, dx, dy)
        )


def _probe_descriptors(face_bgr: np.ndarray):
    base = _normalize_gray(face_bgr)
    for scale, dx, dy in _PROBE_ALIGNMENTS:
        yield _descriptor(_transform(base, False, None, 0, 0.0, scale, dx, dy))


@dataclass
class _IdentityInfo:
    record_id: str
    nama: str
    label: str


class FaceIdentityRecognizer:
    """Pencocokan LBP-histogram yang selalu mengikuti isi ``registry.csv``."""

    def __init__(self, registry: FaceRegistry, refresh_interval: float = 2.0) -> None:
        self.registry = registry
        self.refresh_interval = float(refresh_interval)
        self._lock = threading.Lock()
        self._signature: object = object()
        self._templates: np.ndarray | None = None
        self._owners: list[_IdentityInfo] = []
        self._record_count = 0
        self._last_check = 0.0
        self._last_error = ""

    @property
    def available(self) -> bool:
        return True

    @property
    def last_error(self) -> str:
        return self._last_error

    @property
    def known_count(self) -> int:
        self.refresh()
        with self._lock:
            return self._record_count

    # -- training -----------------------------------------------------------
    def _signature_now(self) -> object:
        try:
            stat = self.registry.csv_path.stat()
        except OSError:
            return None
        return (stat.st_mtime_ns, stat.st_size)

    def refresh(self, force: bool = False) -> None:
        now = time.monotonic()
        if not force and now - self._last_check < self.refresh_interval:
            return
        self._last_check = now

        signature = self._signature_now()
        with self._lock:
            if signature == self._signature:
                return
        self._build(signature)

    def _build(self, signature: object) -> None:
        templates: list[np.ndarray] = []
        owners: list[_IdentityInfo] = []
        classes: dict[int, _IdentityInfo] = {}

        try:
            records: list[FaceRecord] = self.registry.records()
            for index, record in enumerate(records):
                image = self.registry.load_photo(record)
                if image is None:
                    continue
                info = _IdentityInfo(record.id, record.nama, record.label)
                classes[index] = info
                for variant in _variants(image):
                    templates.append(variant)
                    owners.append(info)

            matrix = np.vstack(templates) if templates else None
        except Exception as exc:  # pragma: no cover - tergantung environment
            with self._lock:
                self._signature = signature
                self._templates = None
                self._owners = []
                self._record_count = 0
                self._last_error = f"{type(exc).__name__}: {exc}"
            return

        with self._lock:
            self._signature = signature
            self._templates = matrix
            self._owners = owners
            self._record_count = len(classes)
            self._last_error = ""

    # -- inference ----------------------------------------------------------
    def similarity_details(self, face_bgr: np.ndarray) -> list[tuple[float, _IdentityInfo]]:
        """Semua kandidat beserta skor terbaiknya (untuk debugging/kalibrasi)."""
        if face_bgr is None:
            return []
        self.refresh()

        with self._lock:
            templates = self._templates
            owners = self._owners
        if templates is None or not owners:
            return []

        best_per_template: np.ndarray | None = None
        for probe in _probe_descriptors(face_bgr):
            scores = np.minimum(templates, probe).sum(axis=1) / float(CELLS)
            if best_per_template is None:
                best_per_template = scores
            else:
                np.maximum(best_per_template, scores, out=best_per_template)

        best_by_person: dict[str, tuple[float, _IdentityInfo]] = {}
        for score, info in zip(best_per_template.tolist(), owners):
            current = best_by_person.get(info.record_id)
            if current is None or score > current[0]:
                best_by_person[info.record_id] = (float(score), info)

        return sorted(best_by_person.values(), key=lambda item: item[0], reverse=True)

    def recognize(
        self,
        face_bgr: np.ndarray | None,
        threshold: float = DEFAULT_SIMILARITY_THRESHOLD,
    ) -> IdentityMatch | None:
        if face_bgr is None:
            return None
        details = self.similarity_details(face_bgr)
        if not details:
            return None
        score, info = details[0]
        if score < float(threshold):
            return None
        return IdentityMatch(info.record_id, info.nama, info.label, score)


__all__ = [
    "DEFAULT_SIMILARITY_THRESHOLD",
    "FaceIdentityRecognizer",
    "IdentityMatch",
]
