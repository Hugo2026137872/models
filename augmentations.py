"""On-the-fly full-RGB paper & whiteboard augmentations + color-preserving photo cleaning."""

import io
import random
from typing import Tuple

import cv2
import numpy as np
from PIL import Image


def _ensure_rgb(img: np.ndarray) -> np.ndarray:
    if img.ndim == 2:
        return cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)
    if img.ndim == 3 and img.shape[2] == 1:
        return cv2.cvtColor(img[:, :, 0], cv2.COLOR_GRAY2RGB)
    if img.ndim == 3 and img.shape[2] == 4:
        return img[:, :, :3]
    return img


def _border_median_rgb(img_rgb: np.ndarray) -> Tuple[int, int, int]:
    h, w = img_rgb.shape[:2]
    b = max(1, min(2, h // 8, w // 8))
    strips = [
        img_rgb[:b, :, :].reshape(-1, 3),
        img_rgb[h - b :, :, :].reshape(-1, 3),
        img_rgb[:, :b, :].reshape(-1, 3),
        img_rgb[:, w - b :, :].reshape(-1, 3),
    ]
    border_px = np.concatenate(strips, axis=0)
    med = np.median(border_px, axis=0)
    return int(med[0]), int(med[1]), int(med[2])


def resize_pad_rgb(img_rgb: np.ndarray, target_h: int = 128, target_w: int = 512) -> np.ndarray:
    """Aspect-preserving resize + centered border-median RGB padding to (target_h, target_w, 3)."""
    rgb = _ensure_rgb(img_rgb)
    h, w = rgb.shape[:2]
    scale = min(target_w / max(w, 1), target_h / max(h, 1))
    new_w = max(1, min(target_w, int(round(w * scale))))
    new_h = max(1, min(target_h, int(round(h * scale))))

    interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_CUBIC
    resized = cv2.resize(rgb, (new_w, new_h), interpolation=interp)

    bg_color = _border_median_rgb(resized)
    canvas = np.empty((target_h, target_w, 3), dtype=np.uint8)
    canvas[:, :] = bg_color

    y0 = (target_h - new_h) // 2
    x0 = (target_w - new_w) // 2
    canvas[y0 : y0 + new_h, x0 : x0 + new_w] = resized
    return canvas


def clean_photo_rgb(img_rgb: np.ndarray) -> np.ndarray:
    """Flatten uneven illumination while preserving ink/marker colors, then loosely crop to ink."""
    rgb = _ensure_rgb(img_rgb)
    h, w = rgb.shape[:2]
    max_side = max(h, w)
    if max_side > 1024:
        scale = 1024.0 / max_side
        rgb = cv2.resize(
            rgb,
            (max(1, int(w * scale)), max(1, int(h * scale))),
            interpolation=cv2.INTER_AREA,
        )
        h, w = rgb.shape[:2]

    small_h, small_w = max(16, h // 4), max(16, w // 4)
    small = cv2.resize(rgb, (small_w, small_h), interpolation=cv2.INTER_AREA)
    ksize = max(15, (min(small_h, small_w) // 10) | 1)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ksize, ksize))

    bg_channels = []
    sigma = max(3.0, ksize * 0.25)
    for c in range(3):
        closed = cv2.morphologyEx(small[:, :, c], cv2.MORPH_CLOSE, kernel)
        blurred = cv2.GaussianBlur(closed, (0, 0), sigmaX=sigma)
        bg_channels.append(cv2.resize(blurred, (w, h), interpolation=cv2.INTER_LINEAR))
    bg = np.stack(bg_channels, axis=-1).astype(np.float32)

    norm = np.clip((rgb.astype(np.float32) / np.maximum(bg, 1.0)) * 255.0, 0.0, 255.0)

    # Ink strength via min-channel so blue/red/green whiteboard markers stay strong
    ink = 255.0 - norm.min(axis=-1)
    p995 = float(np.percentile(ink, 99.5))
    if 15.0 < p995 < 210.0:
        gain = min(1.8, 230.0 / p995)
        norm = np.clip(255.0 - (255.0 - norm) * gain, 0.0, 255.0)

    cleaned = norm.astype(np.uint8)

    margin_y = max(2, int(h * 0.04))
    margin_x = max(2, int(w * 0.04))
    ink_cleaned = 255.0 - cleaned.min(axis=-1).astype(np.float32)
    inner_ink = ink_cleaned[margin_y : h - margin_y, margin_x : w - margin_x]
    if inner_ink.size > 0:
        thresh = max(28.0, 0.25 * float(np.percentile(inner_ink, 99.0)))
        mask = (inner_ink > thresh).astype(np.uint8)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
        ys, xs = np.where(mask > 0)
        area_frac = len(xs) / max(inner_ink.size, 1)
        if len(xs) > 10 and 0.002 <= area_frac <= 0.95:
            y0 = max(0, int(ys.min()) + margin_y - max(8, int((ys.max() - ys.min()) * 0.14)))
            y1 = min(h, int(ys.max()) + 1 + margin_y + max(8, int((ys.max() - ys.min()) * 0.14)))
            x0 = max(0, int(xs.min()) + margin_x - max(8, int((xs.max() - xs.min()) * 0.10)))
            x1 = min(w, int(xs.max()) + 1 + margin_x + max(8, int((xs.max() - xs.min()) * 0.10)))
            cleaned = cleaned[y0:y1, x0:x1]

    return cleaned


def _apply_geometry_rgb(img_rgb: np.ndarray, max_angle: float = 5.0, max_persp: float = 0.04) -> np.ndarray:
    h, w = img_rgb.shape[:2]
    border_val = _border_median_rgb(img_rgb)
    out = img_rgb

    if random.random() < 0.75:
        angle = random.uniform(-max_angle, max_angle)
        scale = random.uniform(0.90, 1.06)
        mat = cv2.getRotationMatrix2D((w * 0.5, h * 0.5), angle, scale)
        out = cv2.warpAffine(
            out,
            mat,
            (w, h),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=border_val,
        )

    if max_persp > 0 and random.random() < 0.5:
        jx = w * random.uniform(0.005, max_persp)
        jy = h * random.uniform(0.01, max_persp * 1.5)
        src = np.float32([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]])
        dst = np.float32([
            [random.uniform(0, jx), random.uniform(0, jy)],
            [w - 1 - random.uniform(0, jx), random.uniform(0, jy)],
            [w - 1 - random.uniform(0, jx), h - 1 - random.uniform(0, jy)],
            [random.uniform(0, jx), h - 1 - random.uniform(0, jy)],
        ])
        pmat = cv2.getPerspectiveTransform(src, dst)
        out = cv2.warpPerspective(
            out,
            pmat,
            (w, h),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=border_val,
        )

    return out


def _apply_lighting_and_glare_rgb(img_rgb: np.ndarray) -> np.ndarray:
    h, w = img_rgb.shape[:2]
    out = img_rgb.astype(np.float32)

    if random.random() < 0.65:
        angle = random.uniform(0, 2 * np.pi)
        xx, yy = np.meshgrid(np.linspace(-1.0, 1.0, w), np.linspace(-1.0, 1.0, h))
        grad = (np.cos(angle) * xx + np.sin(angle) * yy)[:, :, None]
        out = out * (1.0 + random.uniform(0.08, 0.24) * grad)

    if random.random() < 0.55:
        cx = random.uniform(0.1 * w, 0.9 * w)
        cy = random.uniform(0.1 * h, 0.9 * h)
        rx = random.uniform(0.18 * w, 0.65 * w)
        ry = random.uniform(0.25 * h, 0.85 * h)
        yy, xx = np.ogrid[:h, :w]
        mask = np.exp(-0.5 * (((xx - cx) / max(rx, 1.0)) ** 2 + ((yy - cy) / max(ry, 1.0)) ** 2))[:, :, None]

        if random.random() < 0.50:
            # Soft shadow
            factor = 1.0 - random.uniform(0.12, 0.35) * mask
            out = out * factor
        else:
            # Whiteboard specular glare blending toward bright off-white
            alpha = random.uniform(0.15, 0.45) * mask
            glare_color = np.array([248.0, 248.0, 250.0], dtype=np.float32)
            out = out * (1.0 - alpha) + glare_color * alpha

    return np.clip(out, 0.0, 255.0).astype(np.uint8)


def _apply_color_and_tone_rgb(img_rgb: np.ndarray) -> np.ndarray:
    if random.random() >= 0.70:
        return img_rgb

    out = img_rgb.astype(np.float32)

    # Color-temperature / white-balance jitter (warm paper vs cool whiteboard)
    r_gain = random.uniform(0.90, 1.10)
    g_gain = random.uniform(0.95, 1.05)
    b_gain = random.uniform(0.90, 1.10)
    out *= np.array([r_gain, g_gain, b_gain], dtype=np.float32)
    out = np.clip(out, 0.0, 255.0).astype(np.uint8)

    # Mild HSV hue/saturation jitter so colored markers/pens generalize
    if random.random() < 0.35:
        hsv = cv2.cvtColor(out, cv2.COLOR_RGB2HSV).astype(np.float32)
        hsv[:, :, 0] = (hsv[:, :, 0] + random.uniform(-12.0, 12.0)) % 180.0
        hsv[:, :, 1] = np.clip(hsv[:, :, 1] * random.uniform(0.75, 1.25), 0.0, 255.0)
        out = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2RGB)

    arr = out.astype(np.float32) / 255.0
    gamma = random.uniform(0.80, 1.25)
    arr = np.power(np.clip(arr, 1e-6, 1.0), gamma)
    contrast = random.uniform(0.85, 1.18)
    brightness = random.uniform(-0.07, 0.07)
    arr = np.clip((arr - 0.5) * contrast + 0.5 + brightness, 0.0, 1.0)
    return (arr * 255.0).astype(np.uint8)


def _apply_camera_noise_rgb(img_rgb: np.ndarray) -> np.ndarray:
    out = img_rgb
    if random.random() < 0.30:
        k = random.choice([3, 5])
        out = cv2.GaussianBlur(out, (k, k), sigmaX=random.uniform(0.3, 0.9))

    if random.random() < 0.35:
        noise = np.random.normal(0.0, random.uniform(1.5, 6.0), size=out.shape)
        out = np.clip(out.astype(np.float32) + noise, 0.0, 255.0).astype(np.uint8)

    if random.random() < 0.30:
        buf = io.BytesIO()
        Image.fromarray(out, mode="RGB").save(buf, format="JPEG", quality=random.randint(55, 92))
        buf.seek(0)
        out = np.asarray(Image.open(buf).convert("RGB"), dtype=np.uint8)

    return out


class RealPhotoRGBAugmentor:
    """Full-RGB paper & whiteboard camera augmentor with optional clean-photo alignment."""

    def __init__(self, target_h: int = 128, target_w: int = 512, clean_prob: float = 0.5) -> None:
        self.target_h = target_h
        self.target_w = target_w
        self.clean_prob = clean_prob

    def __call__(self, img_rgb: np.ndarray) -> np.ndarray:
        out = _ensure_rgb(img_rgb)
        out = _apply_geometry_rgb(out, max_angle=5.0, max_persp=0.04)
        out = _apply_lighting_and_glare_rgb(out)
        out = _apply_color_and_tone_rgb(out)
        out = _apply_camera_noise_rgb(out)

        if self.clean_prob > 0.0 and random.random() < self.clean_prob:
            out = resize_pad_rgb(clean_photo_rgb(out), self.target_h, self.target_w)
        return out
