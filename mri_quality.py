"""
MRI Compatibility & Quality Control engine (ReMind v0.5).

Runs before the Pixtral semantic check (app.py's validate_mri_image), as an
independent local gate that doesn't depend on a third-party API being up.
Two deliberately separate reports:

  - QualityReport: objective, content-agnostic technical quality (corrupt
    file, too small, blank/degenerate, unusably blurry). REJECT here means
    "this file is technically unusable," regardless of content.
  - CompatibilityReport: content/protocol compatibility. status is
    INCOMPATIBLE only for the one deterministic, unambiguous signal
    available locally (strong color-channel divergence — the exact signal
    that would have caught the anime-image bug independent of Pixtral) or
    an explicit Pixtral "no". Background/border/remask/distribution-shift
    signals are always measured and reported, but never by themselves
    escalate past UNKNOWN: legitimate external MRIs can use a different
    background convention than OASIS-1's exact-zero skull-stripped slices,
    and auto-rejecting on that alone would false-reject real images.
    Plane and sequence are always UNKNOWN, with a stated reason — they are
    genuinely not determinable from a 2D PNG/JPG without DICOM/NIfTI
    acquisition metadata, so this reports that honestly rather than
    guessing (CONFIRMED exists in the enum only for a future DICOM-based
    check; no code path here can produce it).

Thresholds below are calibrated against real data, not invented — sampled
distributions (n=80 each) from:
  - OASIS-1 prepared training PNGs (data/oasis1/train/*/*.png): grayscale
    channel delta 0.0 for all samples; background zero-fraction in
    [0.506, 0.563]; border-nonzero-fraction 0.0 for all; Laplacian blur
    variance in [245, 1284]; uniform 176x176.
  - External Kaggle validation set (research/external_validation/data/
    extracted/OriginalDataset/*/*.jpg): grayscale delta 0.0 for all;
    background zero-fraction in [0.459, 0.507]; border-nonzero-fraction 0.0
    for all; blur variance in [326, 1070]; uniform 176x208.
  - The actual production bug image (a color anime upload accepted and
    classified in production before this engine existed): grayscale delta
    25.96; background zero-fraction 0.0037; border-nonzero-fraction 0.974;
    blur variance 1636.
Both real-MRI sets land cleanly together and far from the bug image on
grayscale delta and border fraction, which is what makes those two safe to
gate on; background zero-fraction overlaps across the two real sets
(0.459-0.563 combined), so it is calibrated as an advisory distribution-
shift flag with margin, never a hard gate.
"""
from dataclasses import dataclass, field
from typing import List, Tuple

import numpy as np
from PIL import Image

from training.bg_debias import BackgroundCombined

# Upload-safety bounds — checked BEFORE any pixel data is decoded (header
# read via Image.open() only gives width/height/declared-size cheaply;
# .load()/.convert()/np.array() are what actually allocate and decode
# pixel buffers, and must never run until these pass). Real calibration
# samples (OASIS-1, Kaggle) were 176x176/176x208, a few KB each — both
# bounds below leave a 100x+ margin over any legitimate use here, while
# still bounding worst case decoded-array memory to a sane single-request
# size. Pillow's own Image.MAX_IMAGE_PIXELS (~89.5 megapixels) only RAISES
# above 2x that default — between 1x-2x it only warns and still decodes,
# so an explicit, lower, enforced cap is needed; this does not replace or
# disable Pillow's own guard, it adds a tighter one in front of it.
MAX_UPLOAD_BYTES = 20 * 1024 * 1024  # 20 MB
MAX_IMAGE_PIXELS_CAP = 16_000_000  # 16 megapixels, e.g. 4000x4000

MIN_DIMENSION_PX = 64
# Near-zero only — catches blank/flat images, not legitimately soft real
# MRIs (observed real floor across both calibration sets was 245).
MIN_BLUR_VARIANCE = 15.0
# Real MRI sets: 0.0 exactly, for every sampled image. Bug image: 25.96.
GRAYSCALE_DELTA_INCOMPATIBLE = 5.0
# Observed 0.459-0.563 combined across both real sets; +margin each side.
OASIS1_ZERO_FRAC_RANGE = (0.35, 0.70)

PLANE_SEQUENCE_REASON = (
    "Невозможно определить плоскость/последовательность по 2D PNG/JPG без "
    "DICOM/NIfTI метаданных исследования."
)


@dataclass
class QualityReport:
    overall: str  # "PASS" | "REJECT"
    reasons: List[str] = field(default_factory=list)
    resolution: Tuple[int, int] = (0, 0)
    blur_score: float = 0.0


@dataclass
class CompatibilityReport:
    status: str  # "CONFIRMED" | "UNKNOWN" | "INCOMPATIBLE"
    reasons: List[str] = field(default_factory=list)
    grayscale_mean_channel_delta: float = 0.0
    background_zero_fraction: float = 0.0
    background_near_black_fraction: float = 0.0
    border_nonzero_fraction: float = 0.0
    e5c_remask_change_fraction: float = 0.0
    oasis1_distribution_shift: bool = False
    plane: str = "UNKNOWN"
    sequence: str = "UNKNOWN"
    plane_sequence_reason: str = PLANE_SEQUENCE_REASON


def _laplacian_variance(gray_arr: np.ndarray) -> float:
    try:
        import cv2
        return float(cv2.Laplacian(gray_arr, cv2.CV_64F).var())
    except ImportError:
        arr = gray_arr.astype(np.float64)
        lap = (
            -4 * arr
            + np.roll(arr, 1, axis=0) + np.roll(arr, -1, axis=0)
            + np.roll(arr, 1, axis=1) + np.roll(arr, -1, axis=1)
        )
        return float(lap.var())


def _border_nonzero_fraction(gray_arr: np.ndarray, frac_of_min_dim: float = 0.025,
                              min_border_px: int = 2) -> float:
    h, w = gray_arr.shape
    border_px = max(min_border_px, int(min(h, w) * frac_of_min_dim))
    border_px = min(border_px, h // 4 or min_border_px, w // 4 or min_border_px)
    mask = np.zeros_like(gray_arr, dtype=bool)
    mask[:border_px, :] = True
    mask[-border_px:, :] = True
    mask[:, :border_px] = True
    mask[:, -border_px:] = True
    return float((gray_arr[mask] > 0).mean())


def check_upload_safety(file_size_bytes: int, width: int, height: int) -> Tuple[bool, List[str]]:
    """Must run before any decode (image.load()/.convert()/np.array()).
    Takes plain ints — width/height come from Image.open()'s header read,
    not from decoded pixel data, so this never itself risks allocating a
    bomb. Returns (is_safe, reasons)."""
    reasons: List[str] = []
    if file_size_bytes > MAX_UPLOAD_BYTES:
        reasons.append(
            f"Файл слишком большой ({file_size_bytes / 1024 / 1024:.1f} МБ), "
            f"максимум {MAX_UPLOAD_BYTES / 1024 / 1024:.0f} МБ."
        )
    pixel_count = width * height
    if pixel_count > MAX_IMAGE_PIXELS_CAP:
        reasons.append(
            f"Разрешение изображения слишком велико ({width}x{height} = "
            f"{pixel_count / 1e6:.1f} МП), максимум "
            f"{MAX_IMAGE_PIXELS_CAP / 1e6:.0f} МП. Это может быть decompression bomb."
        )
    return (len(reasons) == 0, reasons)


def run_quality_control(image: Image.Image) -> QualityReport:
    """Objective, content-agnostic technical quality only."""
    reasons: List[str] = []
    w, h = image.size
    if w < MIN_DIMENSION_PX or h < MIN_DIMENSION_PX:
        reasons.append(
            f"Разрешение изображения слишком низкое ({w}x{h}), минимум "
            f"{MIN_DIMENSION_PX}x{MIN_DIMENSION_PX} пикселей."
        )

    gray_arr = np.array(image.convert("L"))
    if float(gray_arr.std()) < 1e-6:
        reasons.append("Изображение не содержит содержимого (однородный цвет).")

    blur_score = _laplacian_variance(gray_arr)
    if blur_score < MIN_BLUR_VARIANCE:
        reasons.append(
            f"Изображение слишком размыто или не содержит деталей "
            f"(показатель резкости {blur_score:.1f}, минимум {MIN_BLUR_VARIANCE})."
        )

    overall = "REJECT" if reasons else "PASS"
    return QualityReport(overall=overall, reasons=reasons, resolution=(w, h), blur_score=blur_score)


def run_local_compatibility_check(image: Image.Image) -> CompatibilityReport:
    """Content/protocol compatibility. Never guesses plane/sequence. Never
    escalates to INCOMPATIBLE on background/border/distribution signals
    alone — only on unambiguous color-channel divergence."""
    rgb = np.array(image.convert("RGB")).astype(np.int16)
    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    grayscale_delta = float((np.abs(r - g) + np.abs(g - b) + np.abs(r - b)).mean() / 3.0)

    gray_img = image.convert("L")
    gray_arr = np.array(gray_img)
    # Same definition training.bg_debias._brain_mask_img uses for the
    # "brain" mask (arr > 0) — background here is its exact complement.
    zero_frac = float((gray_arr == 0).mean())
    near_black_frac = float((gray_arr <= 5).mean())
    border_frac = _border_nonzero_fraction(gray_arr)

    # What the model's real eval-time preprocessing actually does to this
    # image: run the real BackgroundCombined transform (imported, not
    # reimplemented) and diff it against a plain resize at the same size.
    size = 224
    plain_resized = np.array(gray_img.resize((size, size)))
    remasked = np.array(BackgroundCombined(size=size, train=False)(gray_img))
    remask_change_fraction = float((plain_resized != remasked).mean())

    distribution_shift = not (OASIS1_ZERO_FRAC_RANGE[0] <= zero_frac <= OASIS1_ZERO_FRAC_RANGE[1])

    reasons: List[str] = []
    if grayscale_delta > GRAYSCALE_DELTA_INCOMPATIBLE:
        status = "INCOMPATIBLE"
        reasons.append(
            f"Изображение не является оттенками серого (среднее отличие каналов "
            f"{grayscale_delta:.1f}), ожидается МРТ в градациях серого."
        )
    else:
        status = "UNKNOWN"
        if distribution_shift:
            reasons.append(
                "Доля фона отличается от распределения OASIS-1 (доля нулевых "
                f"пикселей {zero_frac:.2f}, ожидается "
                f"{OASIS1_ZERO_FRAC_RANGE[0]:.2f}-{OASIS1_ZERO_FRAC_RANGE[1]:.2f}); "
                "это не блокирует анализ, но указывает на иной протокол съёмки/препроцессинга."
            )

    return CompatibilityReport(
        status=status,
        reasons=reasons,
        grayscale_mean_channel_delta=grayscale_delta,
        background_zero_fraction=zero_frac,
        background_near_black_fraction=near_black_frac,
        border_nonzero_fraction=border_frac,
        e5c_remask_change_fraction=remask_change_fraction,
        oasis1_distribution_shift=distribution_shift,
    )
