"""Image decoding, model inference and class-activation heatmaps.

PyTorch is imported only when a model file exists, so the app runs without it.
"""

import io
import json
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

from .impact import CLASSES

MODEL_FILE = "helioscan.pt2"
CARD_FILE = "model_card.json"
MAX_PIXELS = 80_000_000
FORMATS = ("JPEG", "PNG", "WEBP", "BMP", "TIFF")  # JPEG also covers multi-picture (MPO) photos


class ImageError(ValueError):
    """The upload cannot be used as an image."""


class ModelUnavailable(RuntimeError):
    """The model files are missing or cannot be loaded."""


@dataclass(frozen=True)
class Prediction:
    label: str
    confidence: float
    probabilities: dict[str, float]
    needs_review: bool
    cam: np.ndarray  # raw activation map of the predicted class
    latency_ms: float


def decode_image(data: bytes) -> Image.Image:
    """Decode untrusted bytes to an upright RGB image."""
    try:
        with Image.open(io.BytesIO(data), formats=FORMATS) as image:
            # The header is parsed here, but no pixels have been decoded yet.
            if image.width * image.height > MAX_PIXELS:
                raise ImageError(f"Image is larger than {MAX_PIXELS // 1_000_000} megapixels.")
            return ImageOps.exif_transpose(image).convert("RGB")
    except ImageError:
        raise
    except Image.DecompressionBombError as exc:
        raise ImageError(f"Image is larger than {MAX_PIXELS // 1_000_000} megapixels.") from exc
    except Exception as exc:  # Pillow plugins raise many types on malformed input
        raise ImageError("Not a readable image. Use JPEG, PNG, WebP, BMP or TIFF.") from exc


def _heat_palette() -> np.ndarray:
    """256 RGBA entries: transparent, then amber, then opaque-ish red."""
    stops = [0, 96, 176, 255]
    channels = ([255, 255, 249, 220], [214, 190, 115, 38], [10, 11, 22, 38], [0, 60, 145, 190])
    return np.stack([np.interp(np.arange(256), stops, c) for c in channels], axis=1).astype(np.uint8)


HEAT_PALETTE = _heat_palette()


def render_heatmap(cam: np.ndarray, size: tuple[int, int]) -> bytes:
    """Normalise a class-activation map into a transparent PNG overlay of `size`."""
    span = float(cam.max() - cam.min())
    norm = (cam - cam.min()) / span if span > 1e-6 else np.zeros_like(cam)
    grid = Image.fromarray(norm.astype(np.float32)).resize(size, Image.Resampling.BICUBIC)
    levels = (np.asarray(grid).clip(0, 1) * 255).astype(np.uint8)
    out = io.BytesIO()
    Image.fromarray(HEAT_PALETTE[levels]).save(out, "PNG", compress_level=3)
    return out.getvalue()


def load_program(path: Path) -> Callable[[np.ndarray], tuple[np.ndarray, np.ndarray]]:
    """Return a thread-safe function: [1,3,S,S] pixels -> ([6] logits, [6,h,w] activation maps)."""
    import torch

    module = torch.export.load(str(path)).module()
    lock = threading.Lock()

    def run(pixels: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        with lock, torch.inference_mode():
            logits, cam = module(torch.from_numpy(pixels))
            return logits[0].numpy(), cam[0].numpy()

    return run


class Predictor:
    """Runs the exported PyTorch program, one image at a time."""

    def __init__(self, model_dir: Path):
        card = json.loads((model_dir / CARD_FILE).read_text(encoding="utf-8"))
        self.classes: list[str] = card["classes"]
        if tuple(self.classes) != CLASSES:
            raise ValueError("model_card.json classes do not match the application's classes")
        if card.get("resize_mode", "squash") != "squash":
            raise ValueError(f"unsupported resize_mode {card['resize_mode']!r}")
        self.name: str = card["name"]
        self.version = card["version"]
        self.input_size = int(card["input_size"])
        self.temperature = float(card["temperature"])
        self.threshold = float(card["confidence_threshold"])
        self.mean = np.asarray(card["mean"], np.float32)
        self.std = np.asarray(card["std"], np.float32)
        self._run = load_program(model_dir / MODEL_FILE)

    def info(self) -> dict:
        return {
            "name": self.name,
            "version": self.version,
            "input_size": self.input_size,
            "classes": self.classes,
            "threshold": self.threshold,
        }

    def preprocess(self, image: Image.Image) -> np.ndarray:
        size = (self.input_size, self.input_size)
        pixels = np.asarray(image.resize(size, Image.Resampling.BICUBIC), np.float32) / 255
        return ((pixels - self.mean) / self.std).transpose(2, 0, 1)[None]

    def predict(self, image: Image.Image) -> Prediction:
        start = time.perf_counter()
        logits, cam = self._run(self.preprocess(image))
        scaled = logits.astype(np.float64) / self.temperature
        probs = np.exp(scaled - scaled.max())
        probs /= probs.sum()
        top = int(probs.argmax())
        return Prediction(
            label=self.classes[top],
            confidence=float(probs[top]),
            probabilities={c: float(p) for c, p in zip(self.classes, probs)},
            needs_review=bool(probs[top] < self.threshold),
            cam=cam[top],
            latency_ms=round((time.perf_counter() - start) * 1000, 2),
        )


class ModelLoader:
    """Loads the predictor on first use, retrying until the files are available."""

    def __init__(self, model_dir: Path):
        self.model_dir = model_dir
        self._lock = threading.Lock()
        self._predictor: Predictor | None = None

    def get(self) -> Predictor:
        with self._lock:
            if self._predictor is None:
                for name in (MODEL_FILE, CARD_FILE):
                    if not (self.model_dir / name).is_file():
                        raise ModelUnavailable(
                            f"No trained model yet: models/{name} is missing. "
                            "Train the model, then try again."
                        )
                try:
                    self._predictor = Predictor(self.model_dir)
                except ImportError as exc:
                    raise ModelUnavailable(f"PyTorch is not fully installed ({exc}).") from exc
                except Exception as exc:
                    raise ModelUnavailable(f"Model could not be loaded: {exc}") from exc
            return self._predictor
