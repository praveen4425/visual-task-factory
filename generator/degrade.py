"""
Image degradation module simulating real-world phone scans.
Provides 4 reproducible degradation levels (0 to 3).
"""

import io
from typing import Optional
import numpy as np
from PIL import Image, ImageEnhance, ImageFilter


def _apply_shadow(img: Image.Image, rng: np.random.RandomState) -> Image.Image:
    """Simulate uneven mobile phone lighting/shadow across the document."""
    w, h = img.size
    arr = np.array(img, dtype=np.float32)
    corner = rng.choice([0, 1, 2, 3])
    x = np.linspace(0, 1, w)
    y = np.linspace(0, 1, h)
    xx, yy = np.meshgrid(x, y)
    if corner == 0:
        grad = xx + yy
    elif corner == 1:
        grad = (1 - xx) + yy
    elif corner == 2:
        grad = xx + (1 - yy)
    else:
        grad = (1 - xx) + (1 - yy)
    grad = grad / grad.max()

    shadow_factor = 0.58 + 0.42 * grad
    shadow_factor = np.expand_dims(shadow_factor, axis=2)
    arr = np.clip(arr * shadow_factor, 0, 255).astype(np.uint8)
    return Image.fromarray(arr)


def _apply_fold_line(img: Image.Image, rng: np.random.RandomState) -> Image.Image:
    """Simulate a realistic paper crease/fold line across the page."""
    w, h = img.size
    arr = np.array(img, dtype=np.float32)
    fold_y = int(h * rng.uniform(0.38, 0.62))

    for dy in range(-4, 5):
        y = np.clip(fold_y + dy, 0, h - 1)
        if dy <= 0:
            factor = 1.0 - 0.28 * np.exp(-abs(dy) / 1.5)
        else:
            factor = 1.0 + 0.18 * np.exp(-abs(dy) / 1.5)
        arr[y, :, :] = np.clip(arr[y, :, :] * factor, 0, 255)

    return Image.fromarray(arr.astype(np.uint8))


def _jpeg_compress(img: Image.Image, quality: int) -> Image.Image:
    """Apply lossy JPEG compression and reload."""
    buf = io.BytesIO()
    img.convert("RGB").save(buf, format="JPEG", quality=quality)
    buf.seek(0)
    return Image.open(buf).copy()


def degrade(image: Image.Image, level: int = 0, seed: Optional[int] = 42) -> Image.Image:
    """
    Degrade a document image according to severity level (0 to 3).
    - Level 0: Clean
    - Level 1: Slight blur + small rotation
    - Level 2: Shadow + stronger blur + JPEG compression
    - Level 3: Low light + fold line + heavy compression
    Fully deterministic when seed is provided.
    """
    if level == 0:
        return image.copy()

    actual_seed = seed if seed is not None else 42
    rng = np.random.RandomState(actual_seed)
    result = image.convert("RGB")

    if level == 1:
        # Slight rotation (-1.5 to +1.5 deg)
        angle = float(rng.uniform(-1.5, 1.5))
        result = result.rotate(
            angle, resample=Image.Resampling.BILINEAR, expand=False, fillcolor=(255, 255, 255)
        )
        # Slight blur
        blur_radius = float(rng.uniform(0.7, 1.0))
        result = result.filter(ImageFilter.GaussianBlur(radius=blur_radius))
        return result

    elif level == 2:
        # Moderate rotation (-2.0 to +2.0 deg)
        angle = float(rng.uniform(-2.0, 2.0))
        result = result.rotate(
            angle, resample=Image.Resampling.BILINEAR, expand=False, fillcolor=(255, 255, 255)
        )
        # Uneven lighting shadow
        result = _apply_shadow(result, rng)
        # Stronger blur
        blur_radius = float(rng.uniform(1.3, 1.7))
        result = result.filter(ImageFilter.GaussianBlur(radius=blur_radius))
        # Medium JPEG compression
        quality = int(rng.uniform(44, 52))
        result = _jpeg_compress(result, quality=quality)
        return result

    elif level == 3:
        # Slightly wider rotation (-2.5 to +2.5 deg)
        angle = float(rng.uniform(-2.5, 2.5))
        result = result.rotate(
            angle, resample=Image.Resampling.BILINEAR, expand=False, fillcolor=(240, 240, 240)
        )
        # Low light / underexposure
        brightness_factor = float(rng.uniform(0.72, 0.78))
        result = ImageEnhance.Brightness(result).enhance(brightness_factor)
        # Fold crease across document
        result = _apply_fold_line(result, rng)
        # Blur
        blur_radius = float(rng.uniform(1.6, 2.2))
        result = result.filter(ImageFilter.GaussianBlur(radius=blur_radius))
        # Subtle camera sensor noise
        arr = np.array(result, dtype=np.float32)
        noise = rng.normal(0, 5.0, arr.shape)
        arr = np.clip(arr + noise, 0, 255).astype(np.uint8)
        result = Image.fromarray(arr)
        # Heavy JPEG compression
        quality = int(rng.uniform(22, 28))
        result = _jpeg_compress(result, quality=quality)
        return result

    else:
        raise ValueError(f"Unknown degradation level {level}. Supported levels are 0, 1, 2, 3.")
