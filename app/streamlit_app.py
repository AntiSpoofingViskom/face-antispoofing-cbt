"""streamlit app - Web User Interface for Face Anti-Spoofing (Liveness Detection).
Jalankan dari root project::
    streamlit run app/streamlit_app.py

Alur data:
Webcam (WebRTC thread) -> FacePreprocessor (MediaPipe + 2D FFT)
-> model MobileNetV3 hasil training -> status prediksi real-time.

Catatan desain:
* Model dimuat sekali lalu di-cache oleh Streamlit (`st.cache_resource`).
* Inferensi berjalan di thread streamlit-webrtc, bukan di thread UI.
* Hasil inferensi dibagikan ke UI lewat `LiveState` yang thread-safe.
* Status panel di-refresh otomatis, sedangkan overlay pada video real-time.
* UI memakai kartu membulat, aksen hijau, dan tipografi Plus Jakarta Sans.
"""
from __future__ import annotations
import html
import importlib
import os
import sys
import threading
import time
import traceback
from collections import deque
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
import cv2
import numpy as np
import streamlit as st
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"

# ---------------------------------------------------------------------------
# Path & konfigurasi project
# ---------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import src.face_identity as _face_identity_module


def _face_identity_stamp() -> tuple[int, int]:
    path = Path(getattr(_face_identity_module, "__file__", "") or "")
    try:
        stat = path.stat()
        return (stat.st_mtime_ns, stat.st_size)
    except OSError:
        return (0, 0)


# Streamlit hanya me-reload script utama; modul lokal di src/ bisa tertinggal.
# Reload saat file berubah agar kode pengenalan terbaru selalu dipakai.
_FACE_IDENTITY_STAMP = _face_identity_stamp()
if getattr(_face_identity_module, "__app_stamp__", None) != _FACE_IDENTITY_STAMP:
    _face_identity_module = importlib.reload(_face_identity_module)
    _face_identity_module.__app_stamp__ = _FACE_IDENTITY_STAMP

DEFAULT_SIMILARITY_THRESHOLD = _face_identity_module.DEFAULT_SIMILARITY_THRESHOLD
FaceIdentityRecognizer = _face_identity_module.FaceIdentityRecognizer
IdentityMatch = _face_identity_module.IdentityMatch

from src.face_registry import (
    DuplicateNameError,
    FaceRecord,
    FaceRegistry,
    FaceRegistryError,
)
from src.model_paths import discover_model_files as _discover_model_files
from src.model_paths import resolve_default_model_path

MODELS_DIR = ROOT / "models"
# Data wajah terdaftar (CSV + foto). Folder ini di-ignore oleh Git.
FACE_REGISTRY_DIR = ROOT / "data" / "faces"
FACE_MODEL_PATH = ROOT / "blaze_face_short_range.tflite"
# Otomatis memilih *.keras terbaru bila ada, lalu model.weights.h5, lalu *.h5 lain.
DEFAULT_MODEL_PATH = resolve_default_model_path(MODELS_DIR)
DEFAULT_INPUT_SIZE = (224, 224)
# File model yang didukung (full model .keras/.h5 atau bobot .weights.h5)
SUPPORTED_MODEL_EXTENSIONS = ("*.keras", "*.h5", "*.hdf5")

# File .h5 kosong/terpotong biasanya hanya berisi header HDF5 (~1 KB).
MIN_VALID_MODEL_BYTES = 1024

# Naikkan saat struktur engine/predict berubah agar cache lama tidak dipakai.
ENGINE_VERSION = 4
# Naikkan saat logika pengenalan wajah berubah agar recognizer di-cache ulang.
RECOGNIZER_VERSION = 2



# Streamlit-WebRTC bersifat opsional: jika gagal di-import, UI otomatis
# menawarkan mode snapshot OpenCV agar aplikasi tetap bisa didemokan.
try:
    import av
    from streamlit_webrtc import VideoProcessorBase, webrtc_streamer, VideoHTMLAttributes
    WEBRTC_AVAILABLE = True
    WEBRTC_IMPORT_ERROR = ""
except Exception as exc:  # pragma: no cover - tergantung environment
    av = None  # type: ignore[assignment]
    WEBRTC_AVAILABLE = False
    WEBRTC_IMPORT_ERROR = f"{type(exc).__name__}: {exc}"

    class VideoProcessorBase:  # type: ignore[no-redef]
        """Fallback dummy base class ketika streamlit-webrtc tidak tersedia."""
        pass

    class VideoHTMLAttributes(dict):  # type: ignore[no-redef]
        pass

    def webrtc_streamer(*args: Any, **kwargs: Any) -> Any:  # type: ignore[no-redef]
        raise RuntimeError(f"streamlit-webrtc tidak tersedia: {WEBRTC_IMPORT_ERROR}")


# ---------------------------------------------------------------------------
# Data model
# ---------------------------------------------------------------------------
@dataclass
class DetectionResult:
    """Hasil satu kali inferensi pada satu frame."""
    ok: bool
    spoof_score: float = 0.0
    bbox: tuple[int, int, int, int] | None = None
    face_rgb: np.ndarray | None = None
    fft_rgb: np.ndarray | None = None
    message: str = ""
    face_bgr: np.ndarray | None = None


@dataclass
class LiveSnapshot:
    """Snapshot status yang aman dibaca oleh thread UI."""
    status: str = "WAITING"  # WAITING | REAL | SPOOF | NO_FACE | ERROR
    label: str = "Waiting for camera"
    spoof_score: float = 0.0
    confidence: float = 0.0
    fps: float = 0.0
    frame_index: int = 0
    bbox: tuple[int, int, int, int] | None = None
    message: str = "Press START to enable the camera."
    face_rgb: np.ndarray | None = None
    fft_rgb: np.ndarray | None = None
    identity_state: str = "idle"  # idle | off | empty | blocked | unknown | matched
    identity_name: str = ""
    identity_label: str = ""
    identity_similarity: float = 0.0
    updated_at: float = field(default_factory=time.time)


@dataclass
class RuntimeSettings:
    """Pengaturan yang bisa diubah user tanpa me-restart stream WebRTC."""
    threshold: float = 0.5
    smoothing: int = 7
    mirror: bool = True
    predict_interval: float = 0.20
    show_previews: bool = False
    identity_enabled: bool = True
    identity_threshold: float = DEFAULT_SIMILARITY_THRESHOLD


class LiveState:
    """State bersama antara worker WebRTC dan script thread Streamlit."""
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._snapshot = LiveSnapshot()
        self._history: deque[tuple[float, float]] = deque(maxlen=180)

    def publish(self, snapshot: LiveSnapshot, score: float | None = None) -> None:
        with self._lock:
            self._snapshot = snapshot
            if score is not None:
                self._history.append((time.time(), float(score)))

    def snapshot(self) -> LiveSnapshot:
        with self._lock:
            # Salin referensi: array numpy tidak diubah setelah dipublikasikan.
            return replace(self._snapshot)

    def history(self) -> list[tuple[float, float]]:
        with self._lock:
            return list(self._history)

    def reset(self) -> None:
        with self._lock:
            self._snapshot = LiveSnapshot()
            self._history.clear()


# ---------------------------------------------------------------------------
# Engine inferensi (frame -> FacePreprocessor -> model)
# ---------------------------------------------------------------------------
class LivenessEngine:
    """Membungkus FacePreprocessor + model Keras dari Role 2."""
    def __init__(
        self,
        model_path: str | Path,
        face_model_path: str | Path = FACE_MODEL_PATH,
        margin_ratio: float = 0.15,
    ) -> None:
        # Import lambat supaya UI tetap bisa tampil walaupun dependency bermasalah.
        import tensorflow as tf
        from src.preprocessing import FacePreprocessor

        self.model_path = Path(model_path)
        if not self.model_path.exists():
            raise FileNotFoundError(f"Model weights not found: {self.model_path}")
        if not Path(face_model_path).exists():
            raise FileNotFoundError(
                f"Face detector not found: {face_model_path}. "
                "Make sure blaze_face_short_range.tflite exists in the project root."
            )

        self.model = self._load_keras_model(self.model_path)
        self.engine_version = ENGINE_VERSION
        self.input_names = self._resolve_input_names()
        self.num_inputs = len(self.model.inputs)
        self._sizes = [self._input_size(inp) for inp in self.model.inputs]
        # Jenis tiap input ("rgb" / "fft") agar model RGB-only, FFT-only, dan
        # Dual-Stream bisa memakai pipeline yang sama.
        self._input_kinds = self._resolve_input_kinds()
        self._fft_index = self._input_kinds.index("fft") if "fft" in self._input_kinds else None
        self.stream_kind = self._resolve_stream_kind()
        self.fft_mode = self._resolve_fft_mode()

        self.preprocessor = FacePreprocessor(
            model_asset_path=str(face_model_path),
            margin_ratio=margin_ratio,
        )

        # Kompilasi inferensi ke TensorFlow Graph (tf.function) agar performa inferensi 15-20x lebih cepat
        @tf.function(reduce_retracing=True)
        def _predict_step(feed_dict: dict[str, tf.Tensor]) -> tf.Tensor:
            return self.model(feed_dict, training=False)

        self._predict_step = _predict_step
        self._warmup()

    @staticmethod
    def _load_keras_model(model_path: Path):
        import json
        import tensorflow as tf

        # File *.weights.h5 hanya berisi bobot. Jangan coba load_model()
        # karena pasti gagal dan memakan waktu; langsung susun dari config.
        weights_only = model_path.name.endswith((".weights.h5", ".weights.hdf5"))
        load_err: Exception | None = None
        if not weights_only:
            try:
                return tf.keras.models.load_model(str(model_path), compile=False)
            except Exception as err:
                load_err = err

        config_candidates = [
            model_path.parent / "config.json",
            model_path.parent / f"{model_path.stem}.config.json",
            MODELS_DIR / "config.json",
        ]
        for config_path in config_candidates:
            if not config_path.exists():
                continue
            try:
                with open(config_path, "r", encoding="utf-8") as f:
                    cfg = json.load(f)
                model = tf.keras.models.model_from_json(json.dumps(cfg))
                model.load_weights(str(model_path))
                return model
            except Exception as err:
                load_err = err
                continue

        raise load_err or RuntimeError(f"Model tidak dapat dimuat: {model_path}")

    # -- model introspection -------------------------------------------------
    def _resolve_input_names(self) -> list[str]:
        try:
            names = [str(name).split(":")[0] for name in self.model.input_names]
        except Exception:
            names = []
        if len(names) != len(self.model.inputs):
            names = [str(inp.name).split(":")[0] for inp in self.model.inputs]
        return names

    @staticmethod
    def _input_size(tensor: Any) -> tuple[int, int]:
        shape = getattr(tensor, "shape", None)
        if shape is not None and len(shape) >= 4:
            height, width = shape[1], shape[2]
            if height and width:
                return int(width), int(height)
        return DEFAULT_INPUT_SIZE

    def _resolve_fft_index(self) -> int | None:
        if self.num_inputs < 2:
            return None
        keywords = ("fft", "freq", "spectrum", "spectral")
        for index, name in enumerate(self.input_names):
            if any(keyword in name.lower() for keyword in keywords):
                return index
        # Konvensi project: input kedua adalah FFT.
        return 1

    @staticmethod
    def _stream_kind(name: str) -> str:
        """Tebak isi input dari namanya: 'fft' atau 'rgb'."""
        keywords = ("fft", "freq", "spectrum", "spectral")
        return "fft" if any(keyword in name.lower() for keyword in keywords) else "rgb"

    def _resolve_input_kinds(self) -> list[str]:
        kinds = [self._stream_kind(name) for name in self.input_names]
        # Konvensi project: bila ada dua input dan nama FFT tidak terdeteksi,
        # input kedua dianggap FFT (model Dual-Stream lama).
        if self.num_inputs >= 2 and "fft" not in kinds:
            kinds[1] = "fft"
        return kinds

    def _resolve_stream_kind(self) -> str:
        if self.num_inputs >= 2:
            return "dual"
        return self._input_kinds[0] if self._input_kinds else "rgb"

    def _resolve_fft_mode(self) -> str:
        """Pilih cara membentuk FFT sesuai model.

        Model Dual-Stream dilatih dengan ``20*log`` magnitudo, sedangkan model
        FFT-only (input tunggal bernama fft) dilatih dengan magnitudo mentah.
        Bisa dioverride lewat env ``FAS_FFT_MODE`` atau file sidecar
        ``<nama-model>.json`` berisi ``{"fft_mode": "log"|"magnitude"}``.
        """
        override = os.environ.get("FAS_FFT_MODE", "").strip().lower()
        if override in ("log", "magnitude"):
            return override

        sidecar = self.model_path.with_suffix(".json")
        if sidecar.exists() and sidecar.name != "config.json":
            try:
                import json

                with open(sidecar, "r", encoding="utf-8") as handle:
                    mode = str(json.load(handle).get("fft_mode", "")).lower()
                if mode in ("log", "magnitude"):
                    return mode
            except Exception:
                pass

        if self.num_inputs == 1 and self._input_kinds and self._input_kinds[0] == "fft":
            return "magnitude"
        return "log"

    def _size_for(self, kind: str) -> tuple[int, int]:
        for index, current in enumerate(self._input_kinds):
            if current == kind:
                return self._sizes[index]
        # Model FFT-only tidak punya input RGB; pakai ukuran input yang ada.
        return self._sizes[0] if self._sizes else DEFAULT_INPUT_SIZE

    @property
    def rgb_size(self) -> tuple[int, int]:
        return self._size_for("rgb")

    @property
    def fft_size(self) -> tuple[int, int]:
        return self._size_for("fft")

    def _warmup(self) -> None:
        """Satu inferensi dummy agar frame pertama tidak terasa lambat."""
        rgb = np.zeros((*self.rgb_size[::-1], 3), dtype=np.float32)
        fft = np.zeros((*self.fft_size[::-1], 3), dtype=np.float32)
        try:
            self._run_model(rgb, fft)
        except Exception:
            # Warmup bersifat opsional; jangan gagalkan pemuatan model.
            pass

    # -- inference -----------------------------------------------------------
    def _run_model(self, rgb: np.ndarray, fft: np.ndarray) -> float:
        import tensorflow as tf

        if len(self.input_names) == 1:
            image = fft if self._input_kinds[0] == "fft" else rgb
            model_input: Any = tf.convert_to_tensor(
                np.expand_dims(image.astype(np.float32), axis=0)
            )
        else:
            model_input = {}
            for index, name in enumerate(self.input_names):
                image = fft if self._input_kinds[index] == "fft" else rgb
                model_input[name] = tf.convert_to_tensor(
                    np.expand_dims(image.astype(np.float32), axis=0)
                )

        try:
            output = self._predict_step(model_input)
        except Exception:
            output = self.model(model_input, training=False)

        score = float(np.asarray(output).reshape(-1)[0])
        if not np.isfinite(score):
            raise ValueError("Model menghasilkan skor yang tidak valid (NaN/Inf).")
        return float(np.clip(score, 0.0, 1.0))

    def predict(self, frame_bgr: np.ndarray) -> DetectionResult:
        """Jalankan pipeline lengkap untuk satu frame BGR."""
        processed = self.preprocessor.process_frame(frame_bgr, return_bbox=True, fft_mode=self.fft_mode)
        if processed is None:
            return DetectionResult(ok=False, message="No face detected")

        face_bgr, fft_bgr, bbox = processed
        rgb = cv2.resize(face_bgr, self.rgb_size)
        rgb = cv2.cvtColor(rgb, cv2.COLOR_BGR2RGB)
        fft = cv2.resize(fft_bgr, self.fft_size)
        # FFT grayscale: konversi ini hanya menyamakan urutan channel dengan RGB.
        fft = cv2.cvtColor(fft, cv2.COLOR_BGR2RGB)

        score = self._run_model(rgb, fft)
        return DetectionResult(
            ok=True,
            spoof_score=score,
            bbox=tuple(int(v) for v in bbox),  # type: ignore[arg-type]
            face_rgb=rgb,
            fft_rgb=fft,
            message="OK",
            face_bgr=face_bgr,
        )

    # -- info untuk tab Model ------------------------------------------------
    def describe(self) -> dict[str, Any]:
        inputs = []
        for name, tensor in zip(self.input_names, self.model.inputs):
            shape = ", ".join(str(dim) for dim in tensor.shape)
            inputs.append({"name": name, "shape": shape})

        outputs = []
        for tensor in self.model.outputs:
            shape = ", ".join(str(dim) for dim in tensor.shape)
            outputs.append({"shape": shape})

        return {
            "path": str(self.model_path),
            "inputs": inputs,
            "outputs": outputs,
            "params": int(self.model.count_params()),
            "stream": {
                "dual": "dual-stream (RGB + FFT)",
                "fft": "single-stream (FFT)",
                "rgb": "single-stream (RGB)",
            }.get(self.stream_kind, "unknown"),
            "fft_mode": self.fft_mode,
        }


@st.cache_resource(show_spinner=False)
def load_engine(model_path: str, face_model_path: str, margin_ratio: float) -> LivenessEngine:
    """Cache model agar tidak dimuat ulang di setiap rerun Streamlit."""
    return LivenessEngine(model_path, face_model_path, margin_ratio)


# ---------------------------------------------------------------------------
# Snapshot helpers & overlay
# ---------------------------------------------------------------------------
def build_snapshot(
    result: DetectionResult,
    score: float,
    threshold: float,
    fps: float,
    frame_index: int,
    window: int = 1,
) -> LiveSnapshot:
    """Ubah hasil inferensi (+ skor yang sudah dihaluskan) menjadi snapshot UI."""
    if not result.ok:
        no_face = "no face detected" in result.message.lower()
        return LiveSnapshot(
            status="NO_FACE" if no_face else "ERROR",
            label="No face detected" if no_face else "Processing error",
            fps=round(fps, 1),
            frame_index=frame_index,
            message=result.message,
            face_rgb=result.face_rgb,
            fft_rgb=result.fft_rgb,
        )

    is_spoof = score >= threshold
    confidence = score * 100.0 if is_spoof else (1.0 - score) * 100.0
    label = "PALSU (SPOOF)" if is_spoof else "ASLI (BONAFIDE)"
    window_note = f"avg over {max(1, window)} frames" if window > 1 else "this frame"

    return LiveSnapshot(
        status="SPOOF" if is_spoof else "REAL",
        label=label,
        spoof_score=float(score),
        confidence=float(confidence),
        fps=round(fps, 1),
        frame_index=frame_index,
        bbox=result.bbox,
        message=f"Spoof score {score * 100:.1f}% | {window_note} | threshold {threshold * 100:.0f}%",
        face_rgb=result.face_rgb,
        fft_rgb=result.fft_rgb,
    )


def attach_identity(
    snapshot: LiveSnapshot,
    match: IdentityMatch | None,
    state: str,
) -> LiveSnapshot:
    """Salin snapshot lalu tempelkan hasil pengenalan wajah terdaftar."""
    if state == "matched" and match is not None:
        return replace(
            snapshot,
            identity_state="matched",
            identity_name=match.nama,
            identity_label=match.label,
            identity_similarity=float(match.similarity),
        )
    return replace(
        snapshot,
        identity_state=state,
        identity_name="",
        identity_label="",
        identity_similarity=0.0,
    )


def identify_snapshot(
    snapshot: LiveSnapshot,
    result: DetectionResult,
    recognizer: FaceIdentityRecognizer | None,
    settings: RuntimeSettings,
) -> LiveSnapshot:
    """Cocokkan wajah dengan data registrasi; spoof tidak diidentifikasi."""
    if snapshot.status == "SPOOF":
        return replace(snapshot, identity_state="blocked")
    if snapshot.status != "REAL":
        return replace(snapshot, identity_state="idle")
    if not settings.identity_enabled or recognizer is None or not recognizer.available:
        return replace(snapshot, identity_state="off")
    face_bgr = getattr(result, "face_bgr", None)
    if face_bgr is None:
        return replace(snapshot, identity_state="idle")

    details_method = getattr(recognizer, "similarity_details", None)
    if details_method is None:
        # Fallback untuk instance lama yang belum punya similarity_details.
        match = recognizer.recognize(face_bgr, settings.identity_threshold)
        if recognizer.known_count == 0:
            return replace(snapshot, identity_state="empty")
        return attach_identity(snapshot, match, "matched" if match is not None else "unknown")

    details = details_method(face_bgr)
    if recognizer.known_count == 0:
        return replace(snapshot, identity_state="empty")
    if not details:
        return replace(snapshot, identity_state="unknown")

    score, info = details[0]
    if score >= settings.identity_threshold:
        return replace(
            snapshot,
            identity_state="matched",
            identity_name=info.nama,
            identity_label=info.label,
            identity_similarity=float(score),
        )
    # Tetap simpan skor tertinggi agar user bisa menyetel ambang dengan tepat.
    return replace(snapshot, identity_state="unknown", identity_similarity=float(score))


def draw_overlay(
    frame_bgr: np.ndarray,
    snapshot: LiveSnapshot,
    fps: float,
    threshold: float = 0.5,
) -> np.ndarray:
    """Draw a thin terracotta bounding box and a compact label chip."""
    image = frame_bgr.copy()
    height, width = image.shape[:2]
    if height == 0 or width == 0:
        return image

    def ascii_only(text: str) -> str:
        # cv2.putText only supports ASCII characters.
        return text.encode("ascii", "ignore").decode("ascii")

    terracotta = (59, 97, 200)   # #c8613b in BGR
    charcoal = (43, 36, 32)      # #20242b in BGR
    white = (255, 255, 255)

    def chip(
        text: str,
        origin_x: int,
        origin_y: int,
        scale: float = 0.45,
        text_color: tuple[int, int, int] = charcoal,
    ) -> None:
        (text_w, text_h), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_DUPLEX, scale, 1)
        pad_x, pad_y = 9, 6
        x1 = max(0, min(origin_x, width - text_w - pad_x * 2 - 2))
        y1 = max(0, min(origin_y, height - text_h - pad_y * 2 - 2))
        x2, y2 = x1 + text_w + pad_x * 2, y1 + text_h + pad_y * 2

        cv2.rectangle(image, (x1, y1), (x2, y2), white, -1)
        cv2.rectangle(image, (x1, y1), (x2, y2), terracotta, 1, cv2.LINE_AA)
        cv2.putText(
            image,
            text,
            (x1 + pad_x, y1 + pad_y + text_h),
            cv2.FONT_HERSHEY_DUPLEX,
            scale,
            text_color,
            1,
            cv2.LINE_AA,
        )

    if snapshot.bbox is not None:
        x1, y1, x2, y2 = snapshot.bbox
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(width - 1, x2), min(height - 1, y2)
        if x2 > x1 and y2 > y1:
            cv2.rectangle(image, (x1, y1), (x2, y2), terracotta, 2, cv2.LINE_AA)
            label = ascii_only(f"{snapshot.label.upper()}  {snapshot.confidence:.0f}%")
            (chip_w, chip_h), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_DUPLEX, 0.45, 1)
            chip(label, x1, max(0, y1 - chip_h - 16))

    # Status chip di pojok kiri atas
    status = ascii_only(snapshot.label.upper())
    chip(status, 16, 16)

    # FPS badge di pojok kanan atas agar selalu tampak jelas dan tidak terpotong
    fps_val = max(0.0, fps)
    fps_text = ascii_only(f"{fps_val:.1f} FPS")
    (fps_w, fps_h), _ = cv2.getTextSize(fps_text, cv2.FONT_HERSHEY_DUPLEX, 0.40, 1)
    pad_x, pad_y = 8, 5
    x1 = max(0, width - fps_w - pad_x * 2 - 16)
    y1 = 16
    x2, y2 = x1 + fps_w + pad_x * 2, y1 + fps_h + pad_y * 2

    # Gambar kotak background putih dengan border terracotta
    cv2.rectangle(image, (x1, y1), (x2, y2), white, -1)
    cv2.rectangle(image, (x1, y1), (x2, y2), terracotta, 1, cv2.LINE_AA)
    cv2.putText(
        image,
        fps_text,
        (x1 + pad_x, y1 + pad_y + fps_h),
        cv2.FONT_HERSHEY_DUPLEX,
        0.40,
        charcoal,
        1,
        cv2.LINE_AA,
    )

    return image


# ---------------------------------------------------------------------------
# WebRTC video processor
# ---------------------------------------------------------------------------
class LivenessVideoProcessor(VideoProcessorBase):
    """Dipanggil streamlit-webrtc untuk setiap frame kamera."""
    def __init__(
        self,
        engine: LivenessEngine,
        settings: RuntimeSettings,
        state: LiveState,
        recognizer: FaceIdentityRecognizer | None = None,
    ):
        self.engine = engine
        self.settings = settings
        self.state = state
        self.recognizer = recognizer
        self._scores: deque[float] = deque(maxlen=60)
        self._frame_index = 0
        self._last_frame_at = time.perf_counter()
        self._last_predict_at = 0.0
        self._fps = 0.0
        self._snapshot = LiveSnapshot(message="Menunggu frame pertama...")

        # Worker thread inferensi asinkron agar tidak memblokir render frame video
        self._pending_frame: np.ndarray | None = None
        self._frame_lock = threading.Lock()
        self._stop_event = threading.Event()
        self._worker_thread = threading.Thread(target=self._inference_loop, daemon=True)
        self._worker_thread.start()

    def _inference_loop(self) -> None:
        """Loop latar belakang khusus inferensi model agar loop video (recv) tetap ~30 FPS."""
        while not self._stop_event.is_set():
            frame_to_process = None
            with self._frame_lock:
                if self._pending_frame is not None:
                    frame_to_process = self._pending_frame
                    self._pending_frame = None

            if frame_to_process is None:
                time.sleep(0.01)
                continue

            try:
                result = self.engine.predict(frame_to_process)
            except Exception as exc:
                self._scores.clear()
                self._snapshot = LiveSnapshot(
                    status="ERROR",
                    label="Terjadi kesalahan",
                    fps=round(self._fps, 1),
                    frame_index=self._frame_index,
                    message=f"Error inferensi: {exc}",
                )
                self.state.publish(self._snapshot)
            else:
                if result.ok:
                    self._scores.append(result.spoof_score)
                    window = max(1, int(self.settings.smoothing))
                    recent = list(self._scores)[-window:]
                    score = float(np.mean(recent))
                    self._snapshot = build_snapshot(
                        result,
                        score,
                        self.settings.threshold,
                        self._fps,
                        self._frame_index,
                        window=len(recent),
                    )
                    self._snapshot = identify_snapshot(
                        self._snapshot, result, self.recognizer, self.settings
                    )
                    self.state.publish(self._snapshot, score=score)
                else:
                    self._scores.clear()
                    self._snapshot = build_snapshot(
                        result,
                        0.0,
                        self.settings.threshold,
                        self._fps,
                        self._frame_index,
                    )
                    self.state.publish(self._snapshot)

            # Jeda antar inferensi sesuai predict_interval (default 0.15 - 0.20s)
            time.sleep(self.settings.predict_interval)

    def _update_fps(self) -> None:
        now = time.perf_counter()
        delta = now - self._last_frame_at
        self._last_frame_at = now
        if delta <= 0:
            return
        instant = 1.0 / delta
        self._fps = instant if self._fps == 0 else (0.85 * self._fps + 0.15 * instant)

    def recv(self, frame: Any) -> Any:
        image = frame.to_ndarray(format="bgr24")
        if self.settings.mirror:
            image = cv2.flip(image, 1)

        self._frame_index += 1
        self._update_fps()

        # Kirim frame ke worker hanya jika worker sedang idle (tidak menumpuk copy frame)
        if self._pending_frame is None and self._frame_lock.acquire(blocking=False):
            try:
                self._pending_frame = image.copy()
            finally:
                self._frame_lock.release()

        annotated = draw_overlay(
            image,
            self._snapshot,
            self._fps,
            threshold=self.settings.threshold,
        )
        return av.VideoFrame.from_ndarray(annotated, format="bgr24")

    def __del__(self) -> None:
        self._stop_event.set()


# ---------------------------------------------------------------------------
# UI helpers & STREAMLIT APP STYLING
# ---------------------------------------------------------------------------
def load_config() -> dict[str, Any]:
    try:
        import yaml
        with open(ROOT / "configs" / "config.yaml", "r", encoding="utf-8") as handle:
            return yaml.safe_load(handle) or {}
    except Exception:
        return {}


def discover_models() -> list[Path]:
    return _discover_model_files(MODELS_DIR)


VARIANT_LABELS = {
    "dual": "Dual-Stream (RGB+FFT)",
    "rgb": "RGB-only",
    "fft": "FFT-only",
}
VARIANT_SHORT = {"dual": "Dual-Stream", "rgb": "RGB-only", "fft": "FFT-only"}
VARIANT_ORDER = ("dual", "rgb", "fft")


def model_variant(path: Path) -> str:
    """Tebak varian model dari nama file (dual / rgb / fft)."""
    stem = Path(path).stem.lower()
    if "dual" in stem:
        return "dual"
    if "fft" in stem:
        return "fft"
    if "rgb" in stem:
        return "rgb"
    return "other"


def model_fold(path: Path) -> int | None:
    import re

    match = re.search(r"fold[_-]?(\d+)", Path(path).stem.lower())
    return int(match.group(1)) if match else None


def pick_variant_models(
    model_files: list[Path], active_path: Path | None = None
) -> dict[str, Path]:
    """Satu file .keras per varian, utamakan fold yang sama dengan model aktif."""
    active_fold = model_fold(active_path) if active_path is not None else None
    best: dict[str, tuple[tuple, Path]] = {}
    for path in model_files:
        path = Path(path)
        if path.suffix.lower() != ".keras":
            continue
        variant = model_variant(path)
        if variant not in VARIANT_SHORT:
            continue
        fold = model_fold(path)
        rank = (fold == active_fold, fold if fold is not None else -1)
        if variant not in best or rank > best[variant][0]:
            best[variant] = (rank, path)
    return {variant: item[1] for variant, item in best.items()}


def engine_badge(engine: LivenessEngine | None, model_path: Path | None = None) -> str | None:
    if engine is None:
        return None
    parts = [VARIANT_SHORT.get(engine.stream_kind, "Model")]
    fold = model_fold(model_path) if model_path is not None else None
    if fold is not None:
        parts.append(f"Fold {fold}")
    if engine.stream_kind in ("dual", "fft"):
        parts.append(f"FFT {engine.fft_mode}")
    return " \u00b7 ".join(parts)


def model_catalog(model_files: list[Path]) -> dict[str, dict[int, Path]]:
    """Kelompokkan file model menjadi ``{varian: {fold: path}}``."""
    catalog: dict[str, dict[int, Path]] = {}
    for path in model_files:
        path = Path(path)
        variant = model_variant(path)
        fold = model_fold(path)
        if variant not in VARIANT_SHORT or fold is None:
            continue
        catalog.setdefault(variant, {})[fold] = path
    return catalog


def default_variant_fold(
    catalog: dict[str, dict[int, Path]],
) -> tuple[str | None, int | None]:
    """Default: Dual-Stream, fold 6 (atau fold tertinggi yang tersedia)."""
    if not catalog:
        return None, None
    if "dual" in catalog:
        variant = "dual"
    else:
        variant = next(item for item in VARIANT_ORDER if item in catalog)
    folds = sorted(catalog[variant])
    fold = 6 if 6 in folds else folds[-1]
    return variant, fold


def render_model_selector(
    model_files: list[Path], catalog: dict[str, dict[int, Path]]
) -> Path:
    """Selector Varian + Fold di sidebar; fallback ke daftar file."""
    if catalog:
        variants = [item for item in VARIANT_ORDER if item in catalog]
        default_variant, default_fold = default_variant_fold(catalog)
        with st.container(key="model_picker"):
            col_var, col_fold = st.columns([3, 2], gap="small")
            with col_var:
                variant = st.selectbox(
                    "Varian model",
                    variants,
                    index=variants.index(default_variant),
                    format_func=lambda value: VARIANT_SHORT.get(value, value),
                    key="model_variant",
                )

            folds = sorted(catalog[variant])
            fold_index = (
                folds.index(default_fold) if default_fold in folds else len(folds) - 1
            )
            # Satu pilihan fold dipakai bersama semua varian agar perbandingan
            # tetap apple-to-apple saat varian diganti.
            stored_fold = st.session_state.get("model_fold")
            if stored_fold is not None and stored_fold not in folds:
                st.session_state["model_fold"] = folds[fold_index]
            with col_fold:
                fold = st.selectbox(
                    "Fold",
                    folds,
                    index=fold_index,
                    format_func=lambda value: f"Fold {value}",
                    key="model_fold",
                )

            path = catalog[variant][fold]
            total = sum(len(items) for items in catalog.values())
            st.caption(
                f"`{path.name}` \u00b7 {total} model \u00b7 fold {min(folds)}\u2013{max(folds)}"
            )
        return path

    if model_files:
        labels = [path.name for path in model_files]
        selected = st.selectbox("Bobot model", labels, key="model_file_fallback")
        path = model_files[labels.index(selected)]
        st.caption(f"Model: `{path}`")
        return path

    st.warning(
        "Folder `models/` kosong. Letakkan file `.keras` di dalamnya "
        "(mis. `models/dual_fold/dual_fold_6.keras`)."
    )
    raw_path = st.text_input("Path bobot", value=str(DEFAULT_MODEL_PATH))
    return resolve_path(raw_path)


def resolve_path(raw: str) -> Path:
    path = Path(raw).expanduser()
    if not path.is_absolute():
        path = ROOT / path
    return path


def get_live_state() -> LiveState:
    if "live_state" not in st.session_state:
        st.session_state.live_state = LiveState()
    return st.session_state.live_state


def get_runtime_settings(
    threshold: float,
    smoothing: int,
    mirror: bool,
    show_previews: bool,
    identity_enabled: bool = True,
    identity_threshold: float = DEFAULT_SIMILARITY_THRESHOLD,
) -> RuntimeSettings:
    """Objek setting yang persisten agar worker WebRTC melihat perubahan UI."""
    settings = st.session_state.get("runtime_settings")
    if not isinstance(settings, RuntimeSettings):
        settings = RuntimeSettings()
    st.session_state.runtime_settings = settings

    settings.threshold = float(threshold)
    settings.smoothing = int(smoothing)
    settings.mirror = bool(mirror)
    settings.show_previews = bool(show_previews)
    settings.identity_enabled = bool(identity_enabled)
    settings.identity_threshold = float(identity_threshold)
    return settings


def render_html(markup: str) -> None:
    """Render HTML/CSS tanpa memicu code block Markdown akibat indentasi."""
    cleaned = "\n".join(line.lstrip() for line in markup.strip().splitlines())
    if hasattr(st, "html"):
        st.html(cleaned)
    else:
        st.markdown(cleaned, unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# STYLE APLIKASI (kartu membulat, aksen hijau, tipografi kuat)
# ---------------------------------------------------------------------------
APP_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&family=Space+Grotesk:wght@400;500;600;700&display=swap');

:root {
    --page: #F3F5FC;
    --surface: #E5E9FB;
    --strong: #CED5F6;
    --brand: #184093;
    --brand-hover: #3D60A8;
    --secondary: #4664AA;
    --muted: #788FC3;
    --cta: #00A806;
    --cta-hover: #90E293;
    --cta-ink: #011A02;
    --hl: #FDCA4B;
    --hl-ink: #3C2E08;
    --danger: #CF3B2B;
    --danger-soft: #FDECEB;
    --white: #FFFFFF;
    --radius: 24px;
}

html, body, .stApp {
    background: var(--page) !important;
    color: var(--brand) !important;
    font-family: 'Space Grotesk', 'Helvetica Neue', Arial, sans-serif !important;
    -webkit-font-smoothing: antialiased;
    overflow-x: hidden !important;
}
.stApp :is(h1, h2, h3, h4, h5, h6) {
    font-family: 'Plus Jakarta Sans', 'Helvetica Neue', Arial, sans-serif !important;
}
[data-testid="stHeader"] { background: transparent; height: 0; pointer-events: none; }
[data-testid="stToolbar"], [data-testid="stDecoration"], [data-testid="stStatusWidget"], #MainMenu, footer {
    display: none !important;
}
/* Toolbar tetap ada agar tombol buka/tutup sidebar tidak ikut hilang. */
[data-testid="stToolbar"] {
    display: flex !important;
    visibility: hidden !important;
    pointer-events: none !important;
}
/* Sembunyikan container kosong dari st.html(APP_CSS) agar tidak menambah celah vertikal. */
[data-testid="stElementContainer"]:has(> [data-testid="stHtml"] > style:only-child) {
    display: none !important;
    margin: 0 !important;
}
[data-testid="stExpandSidebarButton"] {
    position: fixed !important;
    top: 0.78rem !important;
    left: 1.85rem !important;
    z-index: 1000000 !important;
    display: inline-flex !important;
    align-items: center !important;
    justify-content: center !important;
    width: 32px !important;
    height: 32px !important;
    min-width: 32px !important;
    padding: 0 !important;
    border: 1px solid var(--strong) !important;
    border-radius: 999px !important;
    background: var(--white) !important;
    color: var(--brand) !important;
    visibility: visible !important;
    pointer-events: auto !important;
    box-shadow: 0 2px 8px rgba(9, 31, 80, 0.14) !important;
    transition: background 0.2s ease;
}
[data-testid="stExpandSidebarButton"]:hover { background: var(--surface) !important; }
[data-testid="stExpandSidebarButton"] [data-testid="stIconMaterial"] {
    color: var(--brand) !important; font-size: 18px !important;
}
.stApp:has([data-testid="stSidebar"][data-collapsed="true"]) .app-nav {
    padding-left: 3.1rem;
}
[data-testid="stSidebarCollapseButton"],
[data-testid="stSidebarCollapseButton"] button {
    visibility: visible !important;
}
[data-testid="stSidebarCollapseButton"] button {
    width: 28px !important; height: 28px !important;
    border: 1px solid var(--strong) !important; border-radius: 999px !important;
    background: var(--white) !important;
    box-shadow: 0 2px 8px rgba(9, 31, 80, 0.10);
}
[data-testid="stSidebarCollapseButton"] button:hover { background: var(--surface) !important; }
[data-testid="stSidebarCollapseButton"] [data-testid="stIconMaterial"] {
    color: var(--brand) !important; font-size: 18px !important;
}
[data-testid="stMain"] {
    background: var(--page);
    overflow-x: hidden !important;
}
.block-container,
[data-testid="stMainBlockContainer"] {
    max-width: 1440px;
    padding: 0.45rem 1.4rem 0.4rem !important;
}

/* ---------- navbar pil ---------- */
.app-nav {
    display: flex; align-items: center; gap: 1rem;
    background: rgba(255, 255, 255, 0.97);
    border-radius: var(--radius);
    padding: 0.4rem 0.65rem 0.4rem 0.8rem;
    box-shadow: 0 6px 20px rgba(9, 31, 80, 0.11);
    margin-bottom: 0.38rem;
}
.app-brand { display: flex; align-items: center; gap: 0.52rem; min-width: 0; }
.app-logo {
    width: 28px; height: 28px; border-radius: 9px; flex: 0 0 auto;
    display: grid; place-items: center;
    background: linear-gradient(135deg, var(--brand) 10%, var(--cta) 130%);
    color: var(--white);
    font-family: 'Plus Jakarta Sans', sans-serif; font-weight: 800; font-size: 0.86rem;
}
.app-brand-name {
    font-family: 'Plus Jakarta Sans', sans-serif; font-weight: 800;
    font-size: 0.96rem; letter-spacing: -0.025em; color: var(--brand); white-space: nowrap;
}
.app-brand-sub {
    color: var(--secondary); font-size: 0.72rem; font-weight: 500;
    padding-left: 0.55rem; border-left: 1px solid var(--strong); white-space: nowrap;
}
.app-nav-meta { margin-left: auto; display: flex; align-items: center; gap: 0.35rem; }
.app-chip {
    display: inline-flex; align-items: center; gap: 0.3rem;
    background: var(--surface); color: var(--brand);
    border-radius: 999px; padding: 0.22rem 0.62rem;
    font-size: 0.66rem; font-weight: 600; white-space: nowrap;
}
.app-chip--live { background: #DFF6DF; color: #0B6B0C; }
.app-dot { width: 7px; height: 7px; border-radius: 50%; flex: 0 0 auto; background: var(--cta); }

/* ---------- hero ---------- */
.app-hero {
    display: flex; align-items: center; justify-content: space-between;
    gap: 1rem; margin: 0 0 0.32rem;
}
.app-hero-left { display: flex; align-items: center; gap: 0.65rem; flex-wrap: wrap; }
.app-tag {
    display: inline-block; border: 1px solid var(--strong); border-radius: 999px;
    padding: 0.12rem 0.55rem; background: var(--white);
    color: var(--secondary); font-size: 0.6rem; font-weight: 600;
    letter-spacing: 0.01em; white-space: nowrap;
}
.app-hero h1 {
    margin: 0;
    font-family: 'Plus Jakarta Sans', sans-serif !important;
    font-size: clamp(1.22rem, 1.7vw, 1.56rem);
    font-weight: 800; line-height: 1.08; letter-spacing: -0.03em;
    color: var(--brand);
}
.app-mark {
    background: linear-gradient(transparent 60%, var(--hl) 60%);
    padding: 0 0.12em;
}
.app-grad {
    background: linear-gradient(105deg, var(--brand) 20%, var(--cta) 105%);
    -webkit-background-clip: text; background-clip: text;
    color: transparent;
}
.app-lead {
    max-width: 350px; margin: 0;
    font-size: 0.71rem; line-height: 1.35; color: var(--secondary); font-weight: 500;
    text-align: right;
}

/* ---------- panel kamera ---------- */
.st-key-app_viewport {
    background: var(--white) !important;
    border: none !important;
    border-radius: var(--radius) !important;
    padding: 0.55rem 0.7rem 0.62rem !important;
    box-shadow: 0 16px 40px rgba(24, 64, 147, 0.09) !important;
}
.st-key-app_viewport [data-testid="stVerticalBlock"] { gap: 0.32rem; }
.st-key-app_viewport iframe {
    width: 100% !important;
    height: clamp(250px, calc(100vh - 230px), 540px) !important;
    border: 0 !important;
    border-radius: 18px !important;
    background: var(--surface) !important;
}
.st-key-app_viewport [data-testid="stIFrame"] {
    height: clamp(250px, calc(100vh - 230px), 540px) !important;
    border-radius: 18px !important;
    overflow: hidden !important;
}
.st-key-app_viewport [data-testid="stImage"] img {
    max-height: clamp(190px, calc(100vh - 295px), 440px) !important;
    width: 100% !important;
    object-fit: contain !important;
    border-radius: 14px !important;
}
.app-vp-head {
    display: flex; align-items: center; justify-content: space-between;
    gap: 0.8rem; padding: 0.02rem 0.15rem 0;
}
.app-mono {
    font-family: 'Space Grotesk', sans-serif;
    font-size: 0.61rem; font-weight: 600; letter-spacing: 0.14em;
    text-transform: uppercase; color: var(--muted);
}
.app-state {
    display: inline-flex; align-items: center; gap: 0.4rem;
    background: var(--surface); color: var(--brand);
    border-radius: 999px; padding: 0.22rem 0.6rem;
    font-size: 0.66rem; font-weight: 600; white-space: nowrap;
}
.app-state-sep { width: 1px; height: 10px; background: var(--strong); margin: 0 0.1rem; }

/* ---------- panel hasil ---------- */
.app-panel {
    background: var(--surface);
    border-radius: var(--radius);
    padding: 0.56rem 0.78rem 0.58rem;
    box-shadow: 0 2px 0 rgba(255, 255, 255, 0.65) inset;
}
.app-panel-top {
    display: flex; align-items: center; justify-content: space-between;
    gap: 0.4rem; flex-wrap: wrap;
}
.app-panel-chips {
    display: flex; align-items: center; gap: 0.3rem; flex-wrap: wrap;
}
.app-panel-top .app-chip { background: var(--white); font-size: 0.61rem; padding: 0.18rem 0.54rem; }
.app-verdict {
    display: flex; align-items: center; gap: 0.45rem;
    margin: 0.26rem 0 0.08rem;
    font-family: 'Plus Jakarta Sans', sans-serif;
    font-size: clamp(1.08rem, 1.38vw, 1.34rem);
    font-weight: 800; letter-spacing: -0.025em; line-height: 1.1;
}
.app-verdict-dot { width: 10px; height: 10px; border-radius: 50%; flex: 0 0 auto; }
.app-note {
    margin: 0 0 0.28rem; font-size: 0.69rem; line-height: 1.3;
    color: var(--secondary); font-weight: 500;
    white-space: nowrap; overflow: hidden; text-overflow: ellipsis;
}
.app-identity {
    display: flex; flex-direction: column; gap: 0.08rem;
    background: var(--white); border-radius: 15px;
    padding: 0.32rem 0.6rem 0.36rem; margin: 0 0 0.28rem;
}
.app-identity strong {
    font-family: 'Plus Jakarta Sans', sans-serif;
    font-size: 0.88rem; font-weight: 800; letter-spacing: -0.02em;
    color: var(--brand); line-height: 1.2;
}
.app-identity--match { background: #EAF7EA; border: 1px solid #BFE6C0; }
.app-identity--match strong { color: #0B6B0C; }
.app-identity-meta {
    display: flex; align-items: center; gap: 0.4rem;
    font-size: 0.64rem; color: var(--secondary); font-weight: 600;
}
.app-identity-meta .app-chip { background: var(--white); }
.app-identity-note { color: var(--secondary); font-size: 0.66rem; line-height: 1.3; font-weight: 500; }
.app-meter { height: 7px; border-radius: 999px; background: var(--white); overflow: hidden; }
.app-meter > span { display: block; height: 100%; border-radius: 999px; transition: width 0.3s ease; }
.app-meter-row {
    display: flex; justify-content: space-between; margin-top: 0.14rem;
    font-size: 0.6rem; font-weight: 600; color: var(--secondary);
}
.app-stats { display: grid; grid-template-columns: repeat(4, 1fr); gap: 0.28rem; margin-top: 0.32rem; }
.app-stat { background: var(--white); border-radius: 13px; padding: 0.3rem 0.48rem 0.32rem; min-width: 0; }
.app-stat span {
    display: block; font-size: 0.51rem; font-weight: 600; letter-spacing: 0.08em;
    text-transform: uppercase; color: var(--muted); white-space: nowrap;
}
.app-stat strong {
    display: block; margin-top: 0.04rem;
    font-family: 'Plus Jakarta Sans', sans-serif;
    font-size: 0.9rem; font-weight: 800; letter-spacing: -0.02em; color: var(--brand);
    font-variant-numeric: tabular-nums; white-space: nowrap;
}
/* ---------- grid preview kompak (RGB + FFT) ---------- */
.st-key-app_previews {
    background: var(--white) !important;
    border-radius: var(--radius) !important;
    padding: 0.5rem 0.8rem 0.85rem !important;
    box-shadow: 0 12px 30px rgba(24, 64, 147, 0.08) !important;
    margin-top: 0.05rem;
    overflow: hidden !important;
    box-sizing: border-box;
}
.st-key-app_previews [data-testid="stVerticalBlock"] { gap: 0.22rem !important; }
.st-key-app_previews [data-testid="stHorizontalBlock"] {
    gap: 0.45rem !important;
    flex-wrap: nowrap !important;
    justify-content: center !important;
    width: 100% !important;
    max-width: 100% !important;
    box-sizing: border-box;
}
/* Dua kotak selalu muat berdampingan, tidak melewati kartu, dan tidak melar. */
.st-key-app_previews [data-testid="stColumn"] {
    flex: 1 1 0 !important;
    min-width: 0 !important;
    width: auto !important;
    max-width: 240px !important;
    overflow: hidden;
}
.st-key-app_previews [data-testid="stImage"],
.st-key-app_previews [data-testid="stMarkdownContainer"] {
    max-width: 100% !important;
}
/* Netralkan offset negatif bawaan Streamlit agar kotak tidak terpotong kartu. */
.st-key-app_previews [data-testid="stMarkdownContainer"] {
    margin-bottom: 0 !important;
}
.st-key-app_previews [data-testid="stImage"] { margin: 0 !important; }
.st-key-app_previews [data-testid="stImage"] img {
    width: 100% !important;
    max-width: 100% !important;
    height: clamp(78px, calc(100vh - 545px), 150px) !important;
    object-fit: cover !important;
    border-radius: 16px !important;
    background: var(--surface);
    box-shadow: 0 2px 10px rgba(9, 31, 80, 0.08);
}
.st-key-app_previews [data-testid="stCaptionContainer"] p {
    text-align: center; margin: 0.06rem 0 0;
    font-size: 0.56rem !important; font-weight: 600 !important;
    color: var(--muted) !important; letter-spacing: 0.02em;
}
.app-prev-head { display: flex; align-items: center; justify-content: space-between; gap: 0.6rem; }
.app-thumb-empty {
    height: clamp(78px, calc(100vh - 545px), 150px);
    width: 100%;
    max-width: 100%;
    box-sizing: border-box;
    border-radius: 16px;
    background: var(--surface);
    display: grid; place-items: center;
    color: var(--muted); font-size: 0.68rem; font-weight: 600;
    letter-spacing: 0.08em;
}

/* ---------- tabs sebagai segmented pill ---------- */
.stTabs { margin-top: 0 !important; }
.stTabs [role="tablist"] {
    display: flex; gap: 0.2rem; width: max-content; background: var(--surface);
    border: none; border-radius: 999px; padding: 0.2rem;
    margin-bottom: 0.42rem;
}
.stTabs [data-testid="stTab"] {
    display: flex; align-items: center; height: auto;
    padding: 0.28rem 0.88rem; border-radius: 999px;
    background: transparent; color: var(--secondary);
    font-family: 'Plus Jakarta Sans', sans-serif; font-weight: 700; font-size: 0.76rem;
    letter-spacing: -0.01em; cursor: pointer;
}
.stTabs [data-testid="stTab"]:hover { background: rgba(255, 255, 255, 0.55); color: var(--brand); }
.stTabs [data-testid="stTab"][aria-selected="true"] {
    background: var(--white) !important; color: var(--brand) !important;
    box-shadow: 0 2px 8px rgba(10, 31, 80, 0.14);
}
.stTabs [data-testid="stTab"] p { color: inherit !important; font-weight: 700 !important; }
.stTabs .react-aria-SelectionIndicator { display: none !important; }
.stTabs [data-testid="stTabPanel"] { padding: 0 !important; }
.stTabs [data-testid="stVerticalBlock"] { gap: 0.4rem; }

/* ---------- tombol ---------- */
.stButton > button, .stDownloadButton > button {
    background: var(--cta); color: var(--cta-ink);
    border: none; border-radius: 999px;
    padding: 0.42rem 1.05rem;
    font-family: 'Plus Jakarta Sans', sans-serif; font-weight: 800; font-size: 0.78rem;
    letter-spacing: 0.01em;
    box-shadow: 0 6px 14px rgba(0, 168, 6, 0.22);
    transition: background 0.2s ease, transform 0.2s ease;
}
.stButton > button:hover, .stDownloadButton > button:hover {
    background: var(--cta-hover); color: var(--cta-ink); border: none;
}
.stButton > button:active { transform: translateY(1px); }
.stButton > button:focus:not(:active) { border: none; color: var(--cta-ink); }

/* ---------- sidebar ---------- */
[data-testid="stSidebar"] {
    background: var(--page); border-right: none;
}
/* Batasi lebar sidebar saat di-drag agar label & pilihan tetap terbaca. */
[data-testid="stSidebar"][data-collapsed="false"] {
    min-width: 264px !important;
    max-width: 372px !important;
}
/* Di sidebar sempit, Varian dan Fold otomatis turun ke baris berikutnya. */
.st-key-model_picker [data-testid="stHorizontalBlock"] {
    flex-wrap: wrap !important;
    gap: 0.4rem !important;
}
.st-key-model_picker [data-testid="stColumn"] {
    flex: 1 1 118px !important;
    min-width: 118px !important;
    width: auto !important;
    max-width: 100% !important;
}
/* Caption nama model tidak boleh menumpuk widget di bawahnya. */
.st-key-model_picker [data-testid="stElementContainer"]:has([data-testid="stCaptionContainer"]) {
    height: auto !important;
    min-height: 1rem;
}
.st-key-model_picker [data-testid="stCaptionContainer"] {
    margin-bottom: 0 !important;
}
.st-key-model_picker [data-testid="stCaptionContainer"] p {
    white-space: normal !important;
    overflow-wrap: anywhere;
    line-height: 1.3 !important;
}
[data-testid="stSidebar"] > div:first-child { background: var(--page); }
[data-testid="stSidebarHeader"] {
    height: 2.2rem !important;
    padding: 0.45rem 0.9rem 0 !important;
    margin-bottom: 0 !important;
}
[data-testid="stSidebarUserContent"] {
    padding: 0.15rem 1rem 0.7rem !important;
}
[data-testid="stSidebar"] [data-testid="stVerticalBlock"] { gap: 0.36rem !important; }
[data-testid="stSidebar"] h2 {
    font-family: 'Plus Jakarta Sans', sans-serif !important;
    font-size: 0.96rem; font-weight: 800; letter-spacing: -0.02em; color: var(--brand);
    margin: 0 0 0.1rem !important;
    padding: 0 0 0.4rem !important;
    border-bottom: 1px solid var(--strong);
}
/* Netralkan offset negatif bawaan Streamlit agar garis judul tidak menimpa label. */
[data-testid="stSidebar"] [data-testid="stHeading"] [data-testid="stMarkdownContainer"] {
    margin-bottom: 0 !important;
}
[data-testid="stSidebar"] [data-testid="stWidgetLabel"] p {
    font-family: 'Space Grotesk', sans-serif !important;
    font-size: 0.74rem; font-weight: 600; color: var(--brand);
}
[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p,
[data-testid="stSidebar"] [data-testid="stCaptionContainer"] p,
[data-testid="stSidebar"] [data-testid="stSlider"] [data-testid="stTickBar"] *,
[data-testid="stSidebar"] [data-testid="stSlider"] [data-testid="stThumbValue"] {
    font-family: 'Space Grotesk', sans-serif !important;
}
[data-testid="stSidebar"] .stButton > button { width: 100%; }
[data-testid="stSidebar"] [data-testid="stCaptionContainer"] p {
    font-size: 0.66rem; color: var(--muted); margin: 0;
}
[data-testid="stSidebar"] [data-testid="stAlert"] { border-radius: 16px; }

/* ---------- tab model ---------- */
.app-model-head { margin-bottom: 0.1rem; }
.app-model-head h2 {
    margin: 0.12rem 0 0.16rem;
    font-family: 'Plus Jakarta Sans', sans-serif !important;
    font-size: 1.2rem; font-weight: 800; letter-spacing: -0.025em; color: var(--brand);
}
.app-model-head p { margin: 0; color: var(--secondary); font-size: 0.76rem; }
[data-testid="stMetric"] {
    background: var(--white); border-radius: 18px;
    padding: 0.55rem 0.8rem 0.6rem;
    box-shadow: 0 6px 18px rgba(24, 64, 147, 0.07);
}
[data-testid="stMetricLabel"] p {
    font-size: 0.58rem !important; font-weight: 600; letter-spacing: 0.1em;
    text-transform: uppercase; color: var(--muted);
}
[data-testid="stMetricValue"] {
    font-family: 'Plus Jakarta Sans', sans-serif;
    font-size: 1.2rem; font-weight: 800; color: var(--brand); letter-spacing: -0.02em;
}
[data-testid="stDataFrame"], [data-testid="stTable"] {
    border-radius: 16px; overflow: hidden; background: var(--white);
}
[data-testid="stExpander"] details { border-radius: 16px; border-color: var(--strong); background: var(--white); }

/* ---------- registrasi & data admin ---------- */
.st-key-app_register_card, .st-key-app_register_side, .st-key-app_admin_panel {
    background: var(--white) !important;
    border: none !important;
    border-radius: var(--radius) !important;
    padding: 0.8rem 0.95rem 0.88rem !important;
    box-shadow: 0 16px 40px rgba(24, 64, 147, 0.09) !important;
}
.st-key-app_register_side { background: var(--surface) !important; }
.app-section-head h2 {
    margin: 0.1rem 0 0.15rem;
    font-family: 'Plus Jakarta Sans', sans-serif !important;
    font-size: 1.18rem; font-weight: 800; letter-spacing: -0.025em; color: var(--brand);
}
.app-section-head p { margin: 0 0 0.25rem; color: var(--secondary); font-size: 0.76rem; }
.app-name-reveal {
    display: flex; flex-direction: column; gap: 0.12rem;
    background: linear-gradient(120deg, #EAF7EA 0%, var(--white) 70%);
    border: 1px solid #BFE6C0; border-radius: 20px;
    padding: 0.7rem 0.95rem 0.8rem;
    margin: 0.3rem 0 0.45rem;
}
.app-name-reveal strong {
    font-family: 'Plus Jakarta Sans', sans-serif;
    font-size: clamp(1.25rem, 1.7vw, 1.6rem); font-weight: 800;
    letter-spacing: -0.02em; color: var(--brand);
}
.app-name-reveal span { color: var(--secondary); font-size: 0.72rem; font-weight: 500; }
.app-mini-person {
    display: flex; align-items: center; gap: 0.6rem;
    background: var(--white); border-radius: 16px; padding: 0.48rem 0.62rem;
    margin-top: 0.3rem;
}
.app-mini-person strong {
    font-family: 'Plus Jakarta Sans', sans-serif; font-size: 0.88rem;
    font-weight: 800; color: var(--brand); letter-spacing: -0.01em;
}
.app-mini-person span { display: block; color: var(--muted); font-size: 0.62rem; font-weight: 600; }

/* ---------- satu layar ---------- */
@media (min-width: 1100px) and (min-height: 600px) {
    [data-testid="stMain"] [data-testid="stVerticalBlock"] { gap: 0.45rem; }
    [data-testid="stHorizontalBlock"] { gap: 0.9rem !important; align-items: flex-start; }
}

@media (max-width: 1100px) {
    .app-hero { flex-direction: column; align-items: flex-start; gap: 0.35rem; }
    .app-lead { max-width: none; text-align: left; }
    .app-brand-sub { display: none; }
    .st-key-app_viewport iframe, .st-key-app_viewport [data-testid="stIFrame"] { height: 320px !important; }
    .app-stats { grid-template-columns: 1fr 1fr; }
}

/* Layar pendek: rapatkan hero agar seluruh workspace tetap pas satu layar. */
@media (max-height: 740px) {
    .app-lead, .app-tag { display: none; }
    .app-hero { margin: 0 0 0.22rem; }
    .app-hero h1 { font-size: 1.2rem; }
    .app-nav { margin-bottom: 0.28rem; padding-top: 0.32rem; padding-bottom: 0.32rem; }
    .stTabs [role="tablist"] { margin-bottom: 0.32rem; }
}
</style>
"""


def inject_css() -> None:
    render_html(APP_CSS)


def render_header() -> None:
    render_html(
        """
        <div class="app-nav">
            <div class="app-brand">
                <span class="app-logo">s</span>
                <span class="app-brand-name">streamlit app</span>
                <span class="app-brand-sub">face anti-spoofing</span>
            </div>
            <div class="app-nav-meta">
                <span class="app-chip">MobileNetV3</span>
                <span class="app-chip app-chip--live"><span class="app-dot"></span> WebRTC</span>
            </div>
        </div>
        <div class="app-hero">
            <div class="app-hero-left">
                <span class="app-tag">Computer vision &middot; CBT</span>
                <h1>Wajah <span class="app-mark">asli</span>, <span class="app-grad">Anti Spoofing</span></h1>
            </div>
            <p class="app-lead">
                Verifikasi liveness real-time dari webcam untuk memisahkan wajah bonafide dari spoof.
            </p>
        </div>
        """
    )


STATUS_LABEL = {
    "REAL": "Wajah asli",
    "SPOOF": "Spoof terdeteksi",
    "NO_FACE": "Tidak ada wajah",
    "ERROR": "Terjadi kesalahan",
    "WAITING": "Menunggu kamera",
}

STATUS_DOT = {
    "REAL": "#00A806",
    "SPOOF": "#CF3B2B",
    "NO_FACE": "#FDCA4B",
    "ERROR": "#CF3B2B",
    "WAITING": "#788FC3",
}

STATUS_TONE = {
    "REAL": "#184093",
    "SPOOF": "#CF3B2B",
    "NO_FACE": "#184093",
    "ERROR": "#CF3B2B",
    "WAITING": "#4664AA",
}


def _fallback_snapshot() -> LiveSnapshot:
    return LiveSnapshot(
        status="WAITING",
        label="Waiting for camera",
        message="Tekan START pada panel kamera untuk memulai deteksi.",
    )


def render_viewport_header(snapshot: LiveSnapshot | None, threshold: float) -> None:
    status = (snapshot or _fallback_snapshot()).status
    text = STATUS_LABEL.get(status, "Menunggu kamera")
    dot = STATUS_DOT.get(status, STATUS_DOT["WAITING"])
    render_html(
        f"""
        <div class="app-vp-head">
            <span class="app-mono">Live camera</span>
            <span class="app-state">
                <span class="app-dot" style="background: {dot};"></span>
                {text}
                <span class="app-state-sep"></span>
                {threshold * 100:.0f}%
            </span>
        </div>
        """
    )


def _identity_markup(snapshot: LiveSnapshot) -> str:
    state = snapshot.identity_state or "idle"
    if state == "matched":
        return f"""
        <div class="app-identity app-identity--match">
            <span class="app-mono">Identitas</span>
            <strong>{html.escape(snapshot.identity_name)}</strong>
            <div class="app-identity-meta">
                <span class="app-chip">{html.escape(snapshot.identity_label)}</span>
                <span>kemiripan {snapshot.identity_similarity * 100:.1f}%</span>
            </div>
        </div>
        """

    labels = {
        "unknown": ("Wajah tidak dikenali", "Belum terdaftar atau ambang terlalu ketat."),
        "empty": ("Belum ada data", "Daftarkan wajah di tab Registrasi."),
        "off": ("Pengenalan nonaktif", "Aktifkan di sidebar."),
        "blocked": ("Identitas tidak dicek", "Spoof terdeteksi, nama tidak ditampilkan."),
        "idle": ("Menunggu wajah", "Nama muncul saat wajah asli terdeteksi."),
    }
    title, note = labels.get(state, labels["idle"])
    if state == "unknown" and snapshot.identity_similarity > 0:
        note = f"Kemiripan tertinggi {snapshot.identity_similarity * 100:.1f}%."
    return f"""
    <div class="app-identity">
        <span class="app-mono">Identitas</span>
        <strong>{title}</strong>
        <span class="app-identity-note">{note}</span>
    </div>
    """


def render_side_panel(
    snapshot: LiveSnapshot | None,
    threshold: float,
    active: bool,
    model_badge: str | None = None,
) -> None:
    if snapshot is None or not active:
        snapshot = _fallback_snapshot()

    status = snapshot.status
    status_text = STATUS_LABEL.get(status, "Menunggu kamera")
    dot = STATUS_DOT.get(status, STATUS_DOT["WAITING"])
    tone = STATUS_TONE.get(status, STATUS_TONE["WAITING"])
    waiting = status == "WAITING"

    confidence = "--" if waiting else f"{snapshot.confidence:.1f}%"
    spoof = "--" if waiting else f"{snapshot.spoof_score * 100:.1f}%"
    width = 0.0 if waiting else min(max(snapshot.spoof_score, 0.0), 1.0) * 100
    bar = "#CF3B2B" if status == "SPOOF" else "#00A806"
    if not waiting and status != "SPOOF" and snapshot.spoof_score >= threshold * 0.75:
        bar = "#FDCA4B"

    badge_html = ""
    if model_badge:
        badge_html = f'<span class="app-chip">{html.escape(model_badge)}</span>'

    render_html(
        f"""
        <aside class="app-panel">
            <div class="app-panel-top">
                <span class="app-mono">Hasil live</span>
                <div class="app-panel-chips">
                    {badge_html}
                    <span class="app-chip">Ambang {threshold * 100:.0f}%</span>
                </div>
            </div>
            <div class="app-verdict" style="color: {tone};">
                <span class="app-verdict-dot" style="background: {dot};"></span>
                {status_text}
            </div>
            <p class="app-note">{html.escape(snapshot.message)}</p>
            {_identity_markup(snapshot)}
            <div class="app-meter" role="progressbar" aria-valuemin="0" aria-valuemax="100"
                 aria-valuenow="{width:.0f}">
                <span style="width: {width:.1f}%; background: {bar};"></span>
            </div>
            <div class="app-meter-row">
                <span>spoof {spoof}</span>
                <span>threshold {threshold * 100:.0f}%</span>
            </div>
            <div class="app-stats">
                <div class="app-stat"><span>Confidence</span><strong>{confidence}</strong></div>
                <div class="app-stat"><span>Spoof score</span><strong>{spoof}</strong></div>
                <div class="app-stat"><span>FPS</span><strong>{snapshot.fps:.1f}</strong></div>
                <div class="app-stat"><span>Frame</span><strong>{snapshot.frame_index}</strong></div>
            </div>
        </aside>
        """
    )


def render_previews(snapshot: LiveSnapshot | None) -> None:
    """Grid kompak RGB + FFT di bawah panel hasil agar tetap satu layar."""
    with st.container(key="app_previews"):
        render_html(
            """
            <div class="app-prev-head">
                <span class="app-mono">Model input</span>
                <span class="app-chip">RGB &middot; FFT</span>
            </div>
            """
        )
        col_rgb, col_fft = st.columns(2, gap="small")
        if snapshot is not None and snapshot.face_rgb is not None:
            col_rgb.image(snapshot.face_rgb, caption="RGB crop")
        else:
            col_rgb.markdown('<div class="app-thumb-empty">RGB</div>', unsafe_allow_html=True)
        if snapshot is not None and snapshot.fft_rgb is not None:
            col_fft.image(snapshot.fft_rgb, caption="FFT")
        else:
            col_fft.markdown('<div class="app-thumb-empty">FFT</div>', unsafe_allow_html=True)


def schedule_live_refresh(interval_seconds: float) -> None:
    """Refresh script berkala agar panel status mengikuti worker WebRTC."""
    try:
        from streamlit_autorefresh import st_autorefresh
        st_autorefresh(interval=int(interval_seconds * 1000), key="liveness_refresh")
        return
    except ImportError:
        pass
    # Fallback tanpa dependency tambahan: yield ke event loop lalu rerun.
    time.sleep(interval_seconds)
    st.rerun()


def render_compare_section(
    active_path: Path,
    live_state: LiveState | None,
    threshold: float,
    margin_ratio: float,
) -> None:
    """Jalankan RGB-only, FFT-only, dan Dual-Stream pada gambar yang sama."""
    st.divider()
    st.markdown("### Bandingkan model")
    st.caption(
        "Jalankan ketiga varian pada gambar yang sama. Skor >= ambang dianggap spoof."
    )

    source = st.radio(
        "Sumber gambar",
        ["Snapshot terakhir", "Unggah gambar"],
        horizontal=True,
        key="compare_source",
    )

    image_bgr: np.ndarray | None = None
    if source == "Unggah gambar":
        uploaded = st.file_uploader(
            "Pilih gambar", type=["jpg", "jpeg", "png"], key="compare_upload"
        )
        if uploaded is not None:
            buffer = np.frombuffer(uploaded.getvalue(), dtype=np.uint8)
            image_bgr = cv2.imdecode(buffer, cv2.IMREAD_COLOR)
            if image_bgr is None:
                st.error("Gambar tidak dapat dibaca.")
    else:
        snapshot = live_state.snapshot() if live_state is not None else None
        if snapshot is not None and snapshot.face_rgb is not None:
            image_bgr = cv2.cvtColor(snapshot.face_rgb, cv2.COLOR_RGB2BGR)
        else:
            st.info(
                "Belum ada snapshot. Ambil frame di tab Live viewport "
                "atau pilih 'Unggah gambar'."
            )

    if st.button("Bandingkan sekarang", type="primary", key="compare_run"):
        if image_bgr is None:
            st.warning("Pilih gambar terlebih dahulu.")
            return

        variant_models = pick_variant_models(discover_models(), active_path)
        if not variant_models:
            st.warning("Tidak ada file model .keras yang bisa dibandingkan.")
            return

        rows: list[dict[str, Any]] = []
        missing = [v for v in VARIANT_ORDER if v not in variant_models]
        with st.spinner("Menjalankan ketiga model..."):
            for variant in VARIANT_ORDER:
                path = variant_models.get(variant)
                if path is None:
                    continue
                try:
                    compared = load_engine(
                        str(path), str(FACE_MODEL_PATH), float(margin_ratio)
                    )
                    started = time.perf_counter()
                    result = compared.predict(image_bgr)
                    elapsed = (time.perf_counter() - started) * 1000
                    score = float(result.spoof_score)
                    rows.append(
                        {
                            "Model": VARIANT_SHORT[variant],
                            "File": path.name,
                            "Skor spoof": round(score, 4),
                            "Status": "Spoof" if score >= threshold else "Real",
                            "Waktu (ms)": round(elapsed, 1),
                        }
                    )
                except Exception as exc:  # pragma: no cover - tergantung model
                    rows.append(
                        {
                            "Model": VARIANT_SHORT[variant],
                            "File": path.name,
                            "Skor spoof": None,
                            "Status": f"Gagal: {exc}",
                            "Waktu (ms)": None,
                        }
                    )

        if rows:
            st.dataframe(rows, hide_index=True, use_container_width=True)
            chart_data = {
                row["Model"]: row["Skor spoof"]
                for row in rows
                if isinstance(row["Skor spoof"], float)
            }
            if chart_data:
                try:
                    import pandas as pd

                    frame = pd.DataFrame(
                        {"Skor spoof": list(chart_data.values())},
                        index=list(chart_data.keys()),
                    )
                    st.bar_chart(frame, height=220)
                except Exception:
                    pass
            st.caption(f"Ambang keputusan: {threshold * 100:.0f}%.")
        if missing:
            st.caption(
                "Belum ada model untuk: "
                + ", ".join(VARIANT_SHORT[v] for v in missing)
                + "."
            )


def render_model_tab(
    engine: LivenessEngine | None,
    engine_error: str | None,
    model_path: Path,
    live_state: LiveState | None = None,
    threshold: float = 0.5,
    margin_ratio: float = 0.15,
) -> None:
    render_html(
        """
        <div class="app-model-head">
            <span class="app-mono">Spesifikasi model</span>
            <h2>MobileNetV3 &middot; spoof classifier</h2>
            <p>Checkpoint dimuat sekali per sesi, lalu dipanggil langsung untuk setiap frame.</p>
        </div>
        """
    )
    if engine is None:
        st.warning(f"Model gagal dimuat: {engine_error or 'unknown error'}")
        st.code(str(model_path), language="text")
        return

    info = engine.describe()
    fft_mode = info.get("fft_mode", "-") if engine.stream_kind in ("dual", "fft") else "-"
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Total parameter", f"{info['params']:,}")
    col2.metric("Jumlah input", len(info["inputs"]))
    col3.metric("Jenis stream", info["stream"])
    col4.metric("Mode FFT", fft_mode)

    active_variant = model_variant(model_path)
    active_fold = model_fold(model_path)
    descriptor = VARIANT_LABELS.get(active_variant, info["stream"])
    fold_text = f" \u00b7 Fold {active_fold}" if active_fold is not None else ""
    st.caption(
        f"Model aktif: `{Path(info['path']).name}` \u00b7 {descriptor}{fold_text}"
    )

    left, right = st.columns(2)
    with left:
        st.markdown("**Input tensor**")
        st.table(info["inputs"])
    with right:
        st.markdown("**Output tensor**")
        st.table(info["outputs"])
    st.caption(f"Bobot dimuat dari: {info['path']}")

    render_compare_section(model_path, live_state, threshold, margin_ratio)


@st.cache_resource(show_spinner=False)
def get_registry() -> FaceRegistry:
    """Satu instance registry per sesi; datanya selalu dibaca ulang dari disk."""
    return FaceRegistry(FACE_REGISTRY_DIR)


@st.cache_resource(show_spinner=False)
def _build_recognizer(stamp: tuple) -> FaceIdentityRecognizer:
    """Cache dipisah per versi file agar perubahan logika langsung terpakai."""
    _ = stamp
    return FaceIdentityRecognizer(get_registry())


def get_recognizer() -> FaceIdentityRecognizer:
    return _build_recognizer((RECOGNIZER_VERSION, _FACE_IDENTITY_STAMP))


def _decode_uploaded(uploaded: Any) -> np.ndarray | None:
    if uploaded is None:
        return None
    buffer = np.frombuffer(uploaded.getvalue(), dtype=np.uint8)
    return cv2.imdecode(buffer, cv2.IMREAD_COLOR)


def _cell_text(value: Any) -> str:
    if value is None:
        return ""
    text = str(value).strip()
    return "" if text.lower() in ("nan", "none", "<na>") else text


def _face_crop(engine: LivenessEngine | None, frame_bgr: np.ndarray) -> np.ndarray | None:
    """Ambil crop wajah. Tanpa model, pakai seluruh frame agar admin tetap bisa ganti foto."""
    if engine is None:
        return frame_bgr
    processed = engine.preprocessor.process_frame(frame_bgr, return_bbox=True)
    if processed is None:
        return None
    return processed[0]


def _render_name_reveal(record: FaceRecord, photo: np.ndarray | None, score: float) -> None:
    render_html(
        f"""
        <div class="app-name-reveal">
            <span class="app-mono">Wajah terdaftar</span>
            <strong>{html.escape(record.nama)}</strong>
            <span>label {html.escape(record.label)} &middot; spoof score {score * 100:.1f}% &middot; {html.escape(record.dibuat)}</span>
        </div>
        """
    )
    if photo is not None:
        st.image(cv2.cvtColor(photo, cv2.COLOR_BGR2RGB), width=180)


def _submit_registration(
    engine: LivenessEngine,
    registry: FaceRegistry,
    nama: str,
    label: str,
    uploaded: Any,
    threshold: float,
) -> None:
    if not nama.strip():
        st.error("Isi nama terlebih dahulu.")
        return
    if uploaded is None:
        st.error("Ambil foto wajah terlebih dahulu.")
        return
    if registry.name_exists(nama):
        st.error(
            f"Nama '{nama.strip()}' sudah terdaftar. Ganti fotonya lewat tab Data Admin."
        )
        return

    frame = _decode_uploaded(uploaded)
    if frame is None:
        st.error("Foto tidak dapat dibaca. Coba ambil ulang.")
        return

    with st.status("Memproses registrasi wajah...", expanded=True) as status:
        st.write("Mendeteksi wajah...")
        processed = engine.preprocessor.process_frame(frame, return_bbox=True)
        if processed is None:
            status.update(label="Wajah tidak terdeteksi", state="error")
            st.error(
                "Wajah tidak terdeteksi. Pastikan wajah terlihat jelas dan menghadap kamera."
            )
            return
        face_bgr = processed[0]

        st.write("Memeriksa liveness...")
        result = engine.predict(frame)
        if not result.ok:
            status.update(label="Gagal memeriksa liveness", state="error")
            st.error(result.message)
            return
        score = float(result.spoof_score)
        if score >= threshold:
            status.update(label="Registrasi ditolak", state="error")
            st.error(
                f"Wajah terindikasi spoof ({score * 100:.1f}%, ambang {threshold * 100:.0f}%). "
                "Gunakan wajah asli."
            )
            return

        st.write("Menyimpan data...")
        try:
            record = registry.add(nama, face_bgr, label or None)
        except DuplicateNameError as exc:
            status.update(label="Nama sudah terdaftar", state="error")
            st.error(str(exc))
            return
        except FaceRegistryError as exc:
            status.update(label="Gagal menyimpan data", state="error")
            st.error(str(exc))
            return

        status.update(label=f"Terdaftar: {record.nama}", state="complete", expanded=False)

    st.success(f"Wajah **{record.nama}** berhasil didaftarkan.")
    _render_name_reveal(record, registry.load_photo(record), score)


def render_registration_tab(engine: LivenessEngine | None, threshold: float) -> None:
    render_html(
        """
        <div class="app-section-head">
            <span class="app-mono">Wajah baru</span>
            <h2>Tambah muka</h2>
            <p>Satu orang, satu foto. Foto wajah dipotong otomatis lalu masuk ke data admin.</p>
        </div>
        """
    )
    registry = get_registry()
    records = registry.records()
    last = records[-1] if records else None

    left, right = st.columns([5, 4], gap="medium")
    with left:
        with st.container(key="app_register_card"):
            nama = st.text_input(
                "Nama lengkap", key="reg_nama", placeholder="mis. Dean Ambrose"
            )
            label = st.text_input(
                "Label", key="reg_label", placeholder="opsional, default dari nama"
            )
            camera_on = st.toggle(
                "Aktifkan kamera registrasi",
                value=False,
                key="reg_camera_on",
                help="Hentikan kamera live (STOP) dulu agar tidak bentrok.",
            )
            uploaded = (
                st.camera_input("Ambil foto wajah", key="reg_camera")
                if camera_on
                else None
            )
            submitted = st.button(
                "Daftarkan wajah",
                key="reg_submit",
                type="primary",
                width="stretch",
                disabled=engine is None,
            )

    with right:
        with st.container(key="app_register_side"):
            render_html('<div class="app-mono">Ringkasan data</div>')
            st.metric("Wajah terdaftar", registry.count())
            if last is not None:
                render_html(
                    f"""
                    <div class="app-mini-person">
                        <div>
                            <strong>{html.escape(last.nama)}</strong>
                            <span>terakhir &middot; {html.escape(last.dibuat)}</span>
                        </div>
                    </div>
                    """
                )
                photo = registry.load_photo(last)
                if photo is not None:
                    st.image(
                        cv2.cvtColor(photo, cv2.COLOR_BGR2RGB),
                        caption=f"Terakhir: {last.nama}",
                        width=140,
                    )
            st.caption(
                "Registrasi menolak wajah yang terdeteksi spoof. "
                "Hentikan kamera live sebelum mengambil foto. "
                "Nama yang terdaftar otomatis muncul di Live viewport."
            )

    if engine is None:
        st.warning(
            "Model belum siap. Registrasi membutuhkan detektor wajah dan model liveness."
        )
        return
    if submitted:
        _submit_registration(engine, registry, nama, label, uploaded, threshold)


def render_admin_tab(engine: LivenessEngine | None) -> None:
    import pandas as pd

    registry = get_registry()
    records = registry.records()

    render_html(
        """
        <div class="app-section-head">
            <span class="app-mono">Data admin</span>
            <h2>Daftar nama terdaftar</h2>
            <p>Edit nama atau label, ganti foto, dan hapus data wajah di sini.</p>
        </div>
        """
    )

    notice = st.session_state.pop("admin_notice", None)
    if notice:
        kind, message = notice
        (st.success if kind == "success" else st.error)(message)

    if not records:
        st.info("Belum ada wajah terdaftar. Tambahkan lewat tab Registrasi.")
        return

    col_left, col_right = st.columns([6, 5], gap="medium")
    with col_left:
        col_total, col_last = st.columns(2)
        col_total.metric("Wajah terdaftar", len(records))
        latest = records[-1]
        col_last.metric("Terakhir didaftarkan", latest.nama)

        query = st.text_input("Cari nama", key="admin_search", placeholder="ketik nama...")
        needle = query.strip().casefold()
        shown = [record for record in records if needle in record.nama.casefold()] if needle else records
        if not shown:
            st.warning("Tidak ada nama yang cocok dengan pencarian.")
        else:
            table = pd.DataFrame(
                [
                    {
                        "id": record.id,
                        "nama": record.nama,
                        "label": record.label,
                        "dibuat": record.dibuat,
                        "diubah": record.diubah,
                        "hapus": False,
                    }
                    for record in shown
                ]
            )
            edited = st.data_editor(
                table,
                key="admin_table",
                hide_index=True,
                num_rows="fixed",
                height=230,
                width="stretch",
                column_config={
                    "id": None,
                    "nama": st.column_config.TextColumn("Nama", required=True),
                    "label": st.column_config.TextColumn("Label"),
                    "dibuat": st.column_config.TextColumn("Didaftarkan", disabled=True),
                    "diubah": st.column_config.TextColumn("Diubah", disabled=True),
                    "hapus": st.column_config.CheckboxColumn("Hapus"),
                },
            )

            if st.button(
                "Simpan perubahan",
                key="admin_save",
                type="primary",
                width="stretch",
            ):
                errors: list[str] = []
                changed = 0
                for _, row in edited.iterrows():
                    record_id = str(row["id"])
                    nama = _cell_text(row["nama"])
                    label = _cell_text(row["label"])
                    if bool(row["hapus"]):
                        try:
                            registry.delete(record_id)
                            changed += 1
                        except FaceRegistryError as exc:
                            errors.append(str(exc))
                        continue
                    try:
                        original = registry.find(record_id)
                    except FaceRegistryError:
                        continue
                    if nama != original.nama or label != original.label:
                        try:
                            registry.update(record_id, nama=nama, label=label)
                            changed += 1
                        except FaceRegistryError as exc:
                            errors.append(str(exc))

                if errors:
                    st.session_state["admin_notice"] = ("error", " / ".join(errors))
                if changed:
                    if not errors:
                        st.session_state["admin_notice"] = (
                            "success",
                            f"{changed} data diperbarui.",
                        )
                    st.rerun()
                elif errors:
                    st.rerun()

    with col_right:
        with st.container(key="app_admin_panel"):
            render_html(
                """
                <div class="app-section-head">
                    <span class="app-mono">Detail &amp; foto</span>
                    <h2>Kelola foto wajah</h2>
                </div>
                """
            )
            options = {f"{record.nama} — {record.label}": record.id for record in records}
            choice = st.selectbox("Pilih orang", list(options), key="admin_person")
            try:
                selected = registry.find(options[choice])
            except (FaceRegistryError, KeyError):
                st.warning("Data berubah. Silakan pilih ulang.")
                return

            col_photo, col_actions = st.columns([1, 2], gap="medium")
            with col_photo:
                photo = registry.load_photo(selected)
                if photo is not None:
                    st.image(
                        cv2.cvtColor(photo, cv2.COLOR_BGR2RGB),
                        caption=selected.nama,
                        width=150,
                    )
                else:
                    st.warning("File foto tidak ditemukan.")

            with col_actions:
                st.caption(
                    f"ID `{selected.id}` &middot; didaftarkan {selected.dibuat} "
                    f"&middot; diubah {selected.diubah}"
                )
                upload = st.file_uploader(
                    "Ganti foto wajah",
                    type=["jpg", "jpeg", "png"],
                    key="admin_photo",
                )
                replace = st.button(
                    "Simpan foto baru",
                    key="admin_photo_save",
                    disabled=upload is None,
                )
                confirm = st.checkbox(
                    "Saya yakin menghapus data ini", key="admin_delete_confirm"
                )
                remove = st.button(
                    "Hapus data", key="admin_delete", disabled=not confirm
                )

            if replace and upload is not None:
                frame = _decode_uploaded(upload)
                crop = _face_crop(engine, frame) if frame is not None else None
                if crop is None:
                    st.error("Wajah tidak terdeteksi pada foto pengganti.")
                else:
                    try:
                        registry.replace_photo(selected.id, crop)
                        st.session_state["admin_notice"] = (
                            "success",
                            f"Foto {selected.nama} diperbarui.",
                        )
                        st.rerun()
                    except FaceRegistryError as exc:
                        st.error(str(exc))

            if remove:
                try:
                    registry.delete(selected.id)
                    st.session_state["admin_notice"] = (
                        "success",
                        f"Data {selected.nama} dihapus.",
                    )
                    st.rerun()
                except FaceRegistryError as exc:
                    st.error(str(exc))


def get_engine(model_path: Path, margin_ratio: float, force_reload: bool) -> tuple[LivenessEngine | None, str | None]:
    """Muat engine sekali; simpan error agar tidak retry setiap rerun."""
    if force_reload:
        load_engine.clear()
        for key in ("engine_error_key", "engine_error_msg", "engine_error_trace"):
            if key in st.session_state:
                del st.session_state[key]

    key = f"{model_path}|{margin_ratio}"
    if not model_path.exists():
        return None, f"Model weights not found: {model_path}"
    if not FACE_MODEL_PATH.exists():
        return None, f"Face detector {FACE_MODEL_PATH.name} not found in the project root."

    size = model_path.stat().st_size
    if size < MIN_VALID_MODEL_BYTES:
        return None, (
            f"File weights {model_path.name} hanya berukuran {size:,} bytes, sehingga tidak berisi "
            "arsitektur maupun bobot (kemungkinan file terpotong). "
            "Export ulang dengan model.save(...); file MobileNetV3 seharusnya berukuran beberapa MB."
        )

    if st.session_state.get("engine_error_key") == key:
        return None, st.session_state.get("engine_error_msg")

    try:
        engine = load_engine(str(model_path), str(FACE_MODEL_PATH), float(margin_ratio))
        # Engine lama dari cache bisa berasal dari versi kode sebelumnya.
        if getattr(engine, "engine_version", 0) != ENGINE_VERSION:
            load_engine.clear()
            engine = load_engine(str(model_path), str(FACE_MODEL_PATH), float(margin_ratio))
    except Exception as exc:
        st.session_state.engine_error_key = key
        st.session_state.engine_error_msg = f"{type(exc).__name__}: {exc}"
        st.session_state.engine_error_trace = traceback.format_exc()
        return None, st.session_state.engine_error_msg

    st.session_state.engine_error_key = None
    st.session_state.engine_error_msg = None
    return engine, None


# ---------------------------------------------------------------------------
# Halaman utama
# ---------------------------------------------------------------------------
MIN_STREAMLIT_VERSION = (1, 67)


def _ensure_streamlit_version() -> None:
    """Tampilkan pesan jelas bila dijalankan dengan Streamlit yang terlalu lama."""
    raw = str(getattr(st, "__version__", "0"))
    try:
        current = tuple(int(part) for part in raw.split(".")[:2])
    except ValueError:
        current = (0, 0)
    if current >= MIN_STREAMLIT_VERSION:
        return

    required = ".".join(str(part) for part in MIN_STREAMLIT_VERSION)
    venv_python = ROOT / ".venv" / "Scripts" / "python.exe"
    st.error(
        f"Streamlit {raw} terdeteksi, sedangkan aplikasi membutuhkan "
        f"Streamlit >= {required}. Server kemungkinan dijalankan dari Python global, "
        "bukan virtualenv project."
    )
    st.code(
        f'cd "{ROOT}"\n"{venv_python}" -m streamlit run app/streamlit_app.py',
        language="powershell",
    )
    st.stop()


def main() -> None:
    st.set_page_config(
        page_title="streamlit app · Face Anti-Spoofing",
        layout="wide",
        initial_sidebar_state="expanded",
    )

    _ensure_streamlit_version()
    inject_css()
    render_header()

    config = load_config()
    preprocessing_cfg = config.get("preprocessing", {}) if isinstance(config, dict) else {}
    training_cfg = config.get("training", {}) if isinstance(config, dict) else {}

    default_threshold = float(training_cfg.get("threshold", 0.5))
    margin_ratio = float(preprocessing_cfg.get("margin_ratio", 0.15))

    model_files = discover_models()
    catalog = model_catalog(model_files)

    with st.sidebar:
        st.header("Kontrol")
        source_options = ["WebRTC (real-time)"]
        if not WEBRTC_AVAILABLE:
            source_options = ["Camera snapshot (OpenCV)"]
        else:
            source_options.append("Camera snapshot (OpenCV)")

        source = st.radio("Sumber video", source_options, index=0)

        model_path = render_model_selector(model_files, catalog)

        threshold = st.slider(
            "Ambang spoof",
            min_value=0.05,
            max_value=0.95,
            value=min(max(default_threshold, 0.05), 0.95),
            step=0.05,
            help="Skor di atas ambang dihitung sebagai spoof. Turunkan jika serangan replay lolos.",
        )

        smoothing = st.slider(
            "Smoothing (frame)",
            min_value=1,
            max_value=20,
            value=7,
            help="Moving average dari spoof score agar status tidak berkedip.",
        )

        identity_enabled = st.checkbox(
            "Kenali nama terdaftar",
            value=True,
            help="Cocokkan wajah dengan data Registrasi lalu tampilkan nama dan label.",
        )
        identity_threshold = st.slider(
            "Ambang kemiripan (%)",
            min_value=50,
            max_value=95,
            value=int(round(DEFAULT_SIMILARITY_THRESHOLD * 100)),
            step=1,
            disabled=not identity_enabled,
            help="Makin tinggi makin ketat. Turunkan jika wajah sendiri tidak dikenali.",
        )

        mirror = st.checkbox("Mirror kamera", value=True)
        show_previews = st.checkbox("Tampilkan crop & FFT", value=True)

        reload_clicked = st.button("Muat ulang model", use_container_width=True)

        if not WEBRTC_AVAILABLE:
            st.error(f"streamlit-webrtc tidak tersedia: {WEBRTC_IMPORT_ERROR}")

    engine_error: str | None = None
    engine: LivenessEngine | None = None

    if reload_clicked:
        load_engine.clear()
        for key in ("engine_error_key", "engine_error_msg", "engine_error_trace"):
            if key in st.session_state:
                del st.session_state[key]

    if model_path.exists():
        with st.spinner("Memuat model anti-spoofing..."):
            engine, engine_error = get_engine(model_path, margin_ratio, reload_clicked)
    else:
        engine_error = f"Model weights not found: {model_path}"

    model_badge = engine_badge(engine, model_path)

    settings = get_runtime_settings(
        threshold,
        smoothing,
        mirror,
        show_previews,
        identity_enabled,
        identity_threshold / 100.0,
    )
    recognizer = get_recognizer()
    live_state = get_live_state()

    if reload_clicked:
        live_state.reset()
        st.session_state.engine_generation = st.session_state.get("engine_generation", 0) + 1

    engine_generation = st.session_state.get("engine_generation", 0)

    tab_live, tab_registration, tab_admin, tab_model = st.tabs(
        ["Live viewport", "Registrasi", "Data Admin", "Model"]
    )

    with tab_live:
        left, right = st.columns([1.28, 1], gap="medium")
        display_snapshot: LiveSnapshot | None = None
        current_snapshot: LiveSnapshot | None = None
        is_live = False

        with left:
            rail_snapshot = live_state.snapshot()

            with st.container(border=False, key="app_viewport"):
                render_viewport_header(rail_snapshot, threshold)
                if source.startswith("WebRTC"):
                    if not WEBRTC_AVAILABLE:
                        st.error("Mode WebRTC tidak tersedia di environment ini.")
                    elif engine is None:
                        st.warning("Model belum siap. Perbaiki error model terlebih dahulu.")
                    else:
                        ctx = webrtc_streamer(
                            key=f"liveness-webrtc-stream-{'mirror' if mirror else 'normal'}",
                            video_processor_factory=lambda: LivenessVideoProcessor(
                                engine, settings, live_state, recognizer
                            ),
                            media_stream_constraints={
                                "video": {
                                    "width": {"ideal": 1280},
                                    "height": {"ideal": 720},
                                    "frameRate": {"ideal": 24, "max": 30},
                                },
                                "audio": False,
                            },
                            video_html_attrs=VideoHTMLAttributes(
                                autoPlay=True,
                                controls=False,
                                style={
                                    "width": "100%",
                                    "maxHeight": "calc(100vh - 58px)",
                                    "objectFit": "contain",
                                    "borderRadius": "14px",
                                },
                            ),
                            async_processing=True,
                            rtc_configuration={
                                "iceServers": [
                                    {"urls": ["stun:stun.l.google.com:19302"]},
                                    {"urls": ["stun:stun1.l.google.com:19302"]},
                                    {"urls": ["stun:stun2.l.google.com:19302"]},
                                ]
                            },
                        )
                        is_live = bool(getattr(ctx.state, "playing", False))
                        if is_live:
                            display_snapshot = live_state.snapshot()
                else:
                    if engine is None:
                        st.warning("Model belum siap. Perbaiki error model terlebih dahulu.")
                    else:
                        uploaded = st.camera_input(
                            "Ambil satu frame dari kamera (Mode snapshot OpenCV)"
                        )
                        if uploaded is not None:
                            buffer = np.frombuffer(uploaded.getvalue(), dtype=np.uint8)
                            frame_bgr = cv2.imdecode(buffer, cv2.IMREAD_COLOR)
                            if frame_bgr is None:
                                st.error("Frame kamera tidak dapat dibaca.")
                            else:
                                try:
                                    if settings.mirror:
                                        frame_bgr = cv2.flip(frame_bgr, 1)
                                    result = engine.predict(frame_bgr)
                                    display_snapshot = build_snapshot(
                                        result,
                                        result.spoof_score,
                                        settings.threshold,
                                        fps=0.0,
                                        frame_index=1,
                                        window=1,
                                    )
                                    display_snapshot = identify_snapshot(
                                        display_snapshot, result, recognizer, settings
                                    )
                                    live_state.publish(
                                        display_snapshot,
                                        score=display_snapshot.spoof_score
                                        if display_snapshot.status in ("REAL", "SPOOF")
                                        else None,
                                    )
                                    annotated = draw_overlay(
                                        frame_bgr, display_snapshot, 0.0, settings.threshold
                                    )
                                    caption = "Frame + prediction"
                                    if display_snapshot.identity_state == "matched":
                                        caption += (
                                            f" · {display_snapshot.identity_name}"
                                            f" ({display_snapshot.identity_label})"
                                        )
                                    elif display_snapshot.identity_state == "unknown":
                                        caption += " · wajah tidak dikenali"
                                    st.image(
                                        cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB),
                                        caption=caption,
                                    )
                                except Exception as exc:
                                    st.error(f"Gagal memproses frame: {exc}")

        with right:
            render_side_panel(
                display_snapshot if display_snapshot is not None else live_state.snapshot(),
                threshold,
                active=display_snapshot is not None or is_live,
                model_badge=model_badge,
            )

            preview_snapshot = display_snapshot
            if preview_snapshot is None and is_live:
                preview_snapshot = live_state.snapshot()
            if show_previews:
                render_previews(preview_snapshot)

        if source.startswith("WebRTC") and WEBRTC_AVAILABLE and engine is not None:
            if is_live:
                schedule_live_refresh(2.0)

    with tab_model:
        render_model_tab(
            engine,
            engine_error,
            model_path,
            live_state=live_state,
            threshold=threshold,
            margin_ratio=margin_ratio,
        )

    with tab_registration:
        render_registration_tab(engine, threshold)

    with tab_admin:
        render_admin_tab(engine)


if __name__ == "__main__":
    main()
