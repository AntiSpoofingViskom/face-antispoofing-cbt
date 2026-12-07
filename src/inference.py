import json
from pathlib import Path

import cv2
import numpy as np
import tensorflow as tf

from src.model_paths import resolve_default_model_path
from src.preprocessing import FacePreprocessor


class LivenessDetector:
    def __init__(self, model_path=None, face_model_path=None):
        root = Path(__file__).resolve().parents[1]
        if model_path is None:
            # Prioritas: *.keras terbaru -> model.weights.h5 -> *.h5 lain.
            model_path = resolve_default_model_path(root / "models")
        else:
            model_path = Path(model_path)
            if not model_path.is_absolute():
                model_path = root / model_path

        if face_model_path is None:
            face_model_path = root / "blaze_face_short_range.tflite"
        else:
            face_model_path = Path(face_model_path)
            if not face_model_path.is_absolute():
                face_model_path = root / face_model_path

        self.model = self._load_model(model_path)
        self.input_names = self._resolve_input_names()
        self.input_kinds = self._resolve_input_kinds()
        self.fft_mode = self._resolve_fft_mode()
        self.preprocessor = FacePreprocessor(
            model_asset_path=str(face_model_path),
            margin_ratio=0.15,
        )

        # Static graph compilation agar inferensi tidak retrace setiap frame.
        @tf.function(reduce_retracing=True)
        def _predict_step(feed):
            return self.model(feed, training=False)

        self._predict_step = _predict_step

    def _resolve_input_names(self):
        try:
            names = [str(name).split(":")[0] for name in self.model.input_names]
        except Exception:
            names = []
        if len(names) != len(self.model.inputs):
            names = [str(inp.name).split(":")[0] for inp in self.model.inputs]
        return names

    def _resolve_input_kinds(self):
        """Tentukan tiap input berisi 'rgb' atau 'fft' dari namanya."""
        keywords = ("fft", "freq", "spectrum", "spectral")
        kinds = [
            "fft" if any(keyword in str(name).lower() for keyword in keywords) else "rgb"
            for name in self.input_names
        ]
        if len(self.input_names) >= 2 and "fft" not in kinds:
            kinds[1] = "fft"
        return kinds

    def _resolve_fft_mode(self):
        """Dual-Stream memakai FFT log; FFT-only memakai magnitudo mentah."""
        import os

        override = os.environ.get("FAS_FFT_MODE", "").strip().lower()
        if override in ("log", "magnitude"):
            return override
        if len(self.input_names) == 1 and self.input_kinds[0] == "fft":
            return "magnitude"
        return "log"

    def _load_model(self, model_path: Path):
        # File *.weights.h5 hanya berisi bobot, jadi langsung ke jalur config.
        weights_only = model_path.name.endswith((".weights.h5", ".weights.hdf5"))
        load_err = None
        if not weights_only:
            try:
                return tf.keras.models.load_model(str(model_path), compile=False)
            except Exception as err:
                load_err = err

        config_candidates = [
            model_path.parent / "config.json",
            model_path.parent / f"{model_path.stem}.config.json",
            Path("models/config.json"),
        ]
        for cfg_path in config_candidates:
            if not cfg_path.exists():
                continue
            try:
                with open(cfg_path, "r", encoding="utf-8") as handle:
                    cfg = json.load(handle)
                model = tf.keras.models.model_from_json(json.dumps(cfg))
                model.load_weights(str(model_path))
                return model
            except Exception as err:
                load_err = err
                continue

        raise load_err or RuntimeError(f"Model tidak dapat dimuat: {model_path}")

    def predict(self, input_image):
        # Cek apakah input berupa teks path file atau langsung array gambar (frame)
        if isinstance(input_image, str):
            img = cv2.imread(input_image)
        else:
            img = input_image.copy()

        if img is None:
            return "Gambar tidak ditemukan", 0.0

        # Preprocessor menangani crop wajah dan ekstraksi FFT.
        result = self.preprocessor.process_frame(img, fft_mode=self.fft_mode)
        if result is None:
            return "Wajah tidak terdeteksi", 0.0

        rgb_face, fft_spectrum = result

        # Paksa ukuran gambar menjadi 224x224.
        rgb_face = cv2.resize(rgb_face, (224, 224))
        rgb_face = cv2.cvtColor(rgb_face, cv2.COLOR_BGR2RGB)
        fft_spectrum = cv2.resize(fft_spectrum, (224, 224))
        fft_spectrum = cv2.cvtColor(fft_spectrum, cv2.COLOR_BGR2RGB)

        rgb_input = tf.convert_to_tensor(np.expand_dims(rgb_face.astype(np.float32), axis=0))
        fft_input = tf.convert_to_tensor(np.expand_dims(fft_spectrum.astype(np.float32), axis=0))

        inputs = {}
        for index, name in enumerate(self.input_names):
            tensor = fft_input if self.input_kinds[index] == "fft" else rgb_input
            inputs[name] = tensor

        try:
            output = self._predict_step(inputs)
        except Exception:
            output = self.model(inputs, training=False)

        prediction = float(np.asarray(output).reshape(-1)[0])

        if prediction < 0.5:
            label = "Real (Bonafide)"
            confidence = (1.0 - prediction) * 100
        else:
            label = "Fake (Spoof)"
            confidence = prediction * 100

        return label, confidence
