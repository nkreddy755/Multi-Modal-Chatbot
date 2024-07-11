"""
image_processor.py
==================
Computer-vision pipeline for the multi-modal chatbot.

Uses:
    * OpenCV     -> reading, decoding, resizing and basic analysis of images
    * TensorFlow -> a pre-trained CNN (MobileNetV2 on ImageNet) for object
                    recognition

The processor accepts an image (file path OR raw bytes OR a NumPy array),
runs it through the CNN and returns the top predicted labels together with
a few descriptive cues (dominant colour, brightness) extracted with OpenCV.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Dict, Optional, Tuple, Union

import numpy as np

# TensorFlow / Keras and OpenCV are imported lazily so the rest of the package
# can be imported on a machine that hasn't installed the heavy CV stack yet.


@dataclass
class ImageUnderstanding:
    """Structured result of analysing a single image."""

    labels: List[Dict[str, float]] = field(default_factory=list)
    top_label: str = "unknown"
    top_confidence: float = 0.0
    width: int = 0
    height: int = 0
    brightness: float = 0.0
    dominant_color: Tuple[int, int, int] = (0, 0, 0)

    def to_dict(self) -> Dict:
        return {
            "labels": self.labels,
            "top_label": self.top_label,
            "top_confidence": round(self.top_confidence, 3),
            "width": self.width,
            "height": self.height,
            "brightness": round(self.brightness, 1),
            "dominant_color": self.dominant_color,
        }


class ImageProcessor:
    """Recognises image content with a pre-trained MobileNetV2 CNN."""

    def __init__(self, top_k: int = 3) -> None:
        self.top_k = top_k
        self._model = None          # lazy-loaded Keras model
        self._preprocess = None     # mobilenet preprocess_input
        self._decode = None         # decode_predictions
        self._input_size = (224, 224)

    # ------------------------------------------------------------------ #
    #  Lazy model loader
    # ------------------------------------------------------------------ #
    def _ensure_model(self) -> None:
        if self._model is not None:
            return
        try:
            from tensorflow.keras.applications.mobilenet_v2 import (
                MobileNetV2,
                preprocess_input,
                decode_predictions,
            )
        except ImportError as exc:  # pragma: no cover
            raise ImportError(
                "TensorFlow is not installed. Run: pip install tensorflow"
            ) from exc

        print("[ImageProcessor] Loading MobileNetV2 (first run downloads "
              "~14 MB of weights)...")
        self._model = MobileNetV2(weights="imagenet")
        self._preprocess = preprocess_input
        self._decode = decode_predictions

    # ------------------------------------------------------------------ #
    #  Image loading (OpenCV)
    # ------------------------------------------------------------------ #
    @staticmethod
    def _load_image(
        image: Union[str, bytes, np.ndarray]
    ) -> np.ndarray:
        """Return an RGB NumPy array regardless of the input form."""
        import cv2

        if isinstance(image, np.ndarray):
            img = image
        elif isinstance(image, bytes):
            arr = np.frombuffer(image, dtype=np.uint8)
            img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        elif isinstance(image, str):
            img = cv2.imread(image, cv2.IMREAD_COLOR)
        else:
            raise TypeError(f"Unsupported image type: {type(image)}")

        if img is None:
            raise ValueError("Could not decode the provided image.")

        # OpenCV loads BGR; convert to RGB for the CNN and colour analysis.
        return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    # ------------------------------------------------------------------ #
    #  Basic descriptive cues (OpenCV)
    # ------------------------------------------------------------------ #
    @staticmethod
    def _describe(rgb: np.ndarray) -> Dict:
        h, w = rgb.shape[:2]
        brightness = float(np.mean(rgb))
        # Dominant colour via a coarse average (cheap + dependency-free).
        dominant = tuple(int(c) for c in rgb.reshape(-1, 3).mean(axis=0))
        return {
            "width": w,
            "height": h,
            "brightness": brightness,
            "dominant_color": dominant,
        }

    # ------------------------------------------------------------------ #
    #  CNN inference
    # ------------------------------------------------------------------ #
    def _classify(self, rgb: np.ndarray) -> List[Dict[str, float]]:
        import cv2

        self._ensure_model()
        resized = cv2.resize(rgb, self._input_size)
        batch = np.expand_dims(resized.astype("float32"), axis=0)
        batch = self._preprocess(batch)
        preds = self._model.predict(batch, verbose=0)
        decoded = self._decode(preds, top=self.top_k)[0]
        return [
            {"label": label.replace("_", " "), "confidence": float(score)}
            for (_, label, score) in decoded
        ]

    # ------------------------------------------------------------------ #
    #  Public API
    # ------------------------------------------------------------------ #
    def analyse(
        self, image: Union[str, bytes, np.ndarray]
    ) -> ImageUnderstanding:
        rgb = self._load_image(image)
        cues = self._describe(rgb)
        labels = self._classify(rgb)

        top = labels[0] if labels else {"label": "unknown", "confidence": 0.0}
        return ImageUnderstanding(
            labels=labels,
            top_label=top["label"],
            top_confidence=top["confidence"],
            width=cues["width"],
            height=cues["height"],
            brightness=cues["brightness"],
            dominant_color=cues["dominant_color"],
        )
