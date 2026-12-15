from __future__ import annotations

import io
from dataclasses import dataclass
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision as mp_vision
from PIL import Image, ImageOps


@dataclass
class ImageQualityResult:
    ok: bool
    width: int
    height: int
    brightness: float
    sharpness: float
    face_cropped: bool
    warnings: list[str]
    errors: list[str]


_BLAZEFACE_MODEL = Path(__file__).resolve().parent / "models" / "blaze_face_short_range.tflite"
_FACE_DETECTOR: mp_vision.FaceDetector | None = None
if _BLAZEFACE_MODEL.exists():
    _base_opts = mp_python.BaseOptions(model_asset_path=str(_BLAZEFACE_MODEL))
    _det_opts = mp_vision.FaceDetectorOptions(
        base_options=_base_opts, min_detection_confidence=0.45
    )
    _FACE_DETECTOR = mp_vision.FaceDetector.create_from_options(_det_opts)

_FACE_CASCADES = [
    cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml"),
    cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_alt2.xml"),
]


def _detect_face_mediapipe(rgb: np.ndarray) -> tuple[int, int, int, int] | None:
    if _FACE_DETECTOR is None:
        return None
    mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb))
    result = _FACE_DETECTOR.detect(mp_img)
    if not result.detections:
        return None
    best = max(
        result.detections,
        key=lambda d: d.bounding_box.width * d.bounding_box.height,
    )
    bb = best.bounding_box
    return int(bb.origin_x), int(bb.origin_y), int(bb.width), int(bb.height)


def _detect_face_haar(rgb: np.ndarray) -> tuple[int, int, int, int] | None:
    h, w = rgb.shape[:2]
    scale = min(1.0, 640.0 / max(w, h))
    small_w, small_h = max(1, int(w * scale)), max(1, int(h * scale))
    small_gray = cv2.cvtColor(
        cv2.resize(rgb, (small_w, small_h), interpolation=cv2.INTER_AREA),
        cv2.COLOR_RGB2GRAY,
    )
    small_gray = cv2.equalizeHist(small_gray)

    for cascade in _FACE_CASCADES:
        if cascade.empty():
            continue
        detected = cascade.detectMultiScale(
            small_gray,
            scaleFactor=1.1,
            minNeighbors=4,
            minSize=(max(40, int(small_w * 0.12)), max(40, int(small_h * 0.12))),
        )
        if len(detected) > 0:
            fx, fy, fw, fh = max(detected, key=lambda b: int(b[2]) * int(b[3]))
            return (
                int(fx / scale),
                int(fy / scale),
                int(fw / scale),
                int(fh / scale),
            )
    return None


def crop_to_face(img: Image.Image) -> tuple[Image.Image, bool]:
    """Detect the largest face and crop tightly to remove areas outside the face."""
    rgb = np.asarray(img)
    h, w = rgb.shape[:2]

    box = _detect_face_mediapipe(rgb) or _detect_face_haar(rgb)
    if box is None:
        return img, False

    fx, fy, fw, fh = box
    pad_x = int(fw * 0.06)
    pad_top = int(fh * 0.18)
    pad_bottom = int(fh * 0.06)

    x1 = max(0, fx - pad_x)
    y1 = max(0, fy - pad_top)
    x2 = min(w, fx + fw + pad_x)
    y2 = min(h, fy + fh + pad_bottom)

    if (x2 - x1) < 100 or (y2 - y1) < 100:
        return img, False

    return img.crop((x1, y1, x2, y2)), True


def check_image_quality(image_bytes: bytes) -> tuple[Image.Image, ImageQualityResult]:
    """Load an uploaded selfie, fix EXIF orientation, crop to face, and check quality."""
    img = Image.open(io.BytesIO(image_bytes))
    img = ImageOps.exif_transpose(img).convert("RGB")
    img, face_cropped = crop_to_face(img)
    width, height = img.size

    warnings: list[str] = []
    errors: list[str] = []

    if min(width, height) < 180:
        errors.append(
            f"Face area resolution is too low ({width}x{height}). Please take a closer, clearer selfie."
        )

    thumb = img.copy()
    thumb.thumbnail((512, 512))
    gray = np.asarray(thumb.convert("L"), dtype=np.float32)

    brightness = float(gray.mean())
    if brightness < 45:
        errors.append("Photo is too dark. Please move to natural daylight or a well-lit room.")
    elif brightness < 75:
        warnings.append("Lighting is a little dim—natural daylight gives the most accurate results.")
    elif brightness > 225:
        warnings.append("Photo is slightly overexposed—avoid harsh direct flash or bright backlight.")

    lap = (
        -4.0 * gray[1:-1, 1:-1]
        + gray[:-2, 1:-1]
        + gray[2:, 1:-1]
        + gray[1:-1, :-2]
        + gray[1:-1, 2:]
    )
    sharpness = float(lap.var())
    if sharpness < 18.0:
        warnings.append("Photo looks slightly soft/blurry—hold the camera steady and tap to focus.")

    return img, ImageQualityResult(
        ok=len(errors) == 0,
        width=width,
        height=height,
        brightness=round(brightness, 1),
        sharpness=round(sharpness, 1),
        face_cropped=face_cropped,
        warnings=warnings,
        errors=errors,
    )
