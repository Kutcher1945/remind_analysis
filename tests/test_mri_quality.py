"""
Tests for mri_quality.py (ReMind v0.5). Each case's expected outcome is
fixed here, matching the table in the approved v0.5 plan, before being run.

Real data where available (OASIS-1 training PNGs, the Kaggle external set,
and the actual production bug image that triggered this module's creation).
For categories with no real sample on disk (CT scan, a plain photo, burned-
in annotations), a synthetic stand-in with the documented statistical
signature is used and labeled as such in the test name/docstring — these
are NOT claimed to be real diagnostic images.
"""
import io
import os

import numpy as np
import pytest
from PIL import Image, ImageDraw

import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from mri_quality import (
    run_quality_control, run_local_compatibility_check, check_upload_safety,
    MAX_UPLOAD_BYTES, MAX_IMAGE_PIXELS_CAP,
)

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FIXTURES = os.path.join(os.path.dirname(os.path.abspath(__file__)), "fixtures")
REAL_OASIS1_SAMPLE = os.path.join(
    REPO_ROOT, "data", "oasis1", "train", "Very Mild Impairment", "OAS1_0335_MR1_ax90.png"
)
REAL_KAGGLE_SAMPLE_DIR = os.path.join(
    REPO_ROOT, "research", "external_validation", "data", "extracted", "OriginalDataset"
)
ANIME_BUG_IMAGE = os.path.join(FIXTURES, "non_mri_color_bug_image.png")


def _find_one_kaggle_sample():
    for root, _dirs, files in os.walk(REAL_KAGGLE_SAMPLE_DIR):
        for f in files:
            if f.lower().endswith((".jpg", ".jpeg", ".png")):
                return os.path.join(root, f)
    pytest.skip("no Kaggle external sample found on disk")


def test_real_oasis1_mri_passes_quality_and_is_unknown_not_incompatible():
    img = Image.open(REAL_OASIS1_SAMPLE)
    q = run_quality_control(img)
    c = run_local_compatibility_check(img)
    assert q.overall == "PASS"
    assert c.status == "UNKNOWN"
    assert c.plane == "UNKNOWN" and c.sequence == "UNKNOWN"


def test_real_kaggle_mri_passes_quality_and_is_unknown():
    path = _find_one_kaggle_sample()
    img = Image.open(path)
    q = run_quality_control(img)
    c = run_local_compatibility_check(img)
    assert q.overall == "PASS"
    assert c.status == "UNKNOWN"


def test_real_mri_saved_as_rgb_with_identical_channels_still_grayscale_consistent():
    gray = Image.open(REAL_OASIS1_SAMPLE).convert("L")
    rgb_dup = Image.merge("RGB", (gray, gray, gray))
    c = run_local_compatibility_check(rgb_dup)
    assert c.status == "UNKNOWN"
    assert c.grayscale_mean_channel_delta == pytest.approx(0.0, abs=1e-6)


def test_color_anime_bug_image_is_incompatible():
    img = Image.open(ANIME_BUG_IMAGE)
    c = run_local_compatibility_check(img)
    assert c.status == "INCOMPATIBLE"
    assert c.grayscale_mean_channel_delta > 5.0


def test_grayscale_version_of_anime_bug_image_is_unknown_not_incompatible():
    """Removing color removes the one local signal that caught the original
    bug — this is expected; Pixtral (not this module) is the layer that
    would need to catch grayscale non-MRI content."""
    color = Image.open(ANIME_BUG_IMAGE).convert("RGB")
    gray_as_rgb = color.convert("L").convert("RGB")
    c = run_local_compatibility_check(gray_as_rgb)
    assert c.status == "UNKNOWN"
    assert c.grayscale_mean_channel_delta == pytest.approx(0.0, abs=1e-6)


def test_synthetic_grayscale_photo_is_unknown():
    """Synthetic stand-in (not a real photo): smooth gradient + noise,
    content touching all borders, no skull-stripped-style zero background."""
    rng = np.random.default_rng(0)
    arr = (rng.normal(130, 35, size=(256, 256))).clip(0, 255).astype(np.uint8)
    img = Image.fromarray(arr, mode="L")
    q = run_quality_control(img)
    c = run_local_compatibility_check(img)
    assert q.overall == "PASS"
    assert c.status == "UNKNOWN"
    assert c.border_nonzero_fraction > 0.9


def test_synthetic_ct_scan_is_unknown_not_auto_rejected():
    """Synthetic stand-in (not a real CT scan): grayscale, bright skull ring
    at the border (CT is not skull-stripped), non-zero background — tests
    that this does not get auto-escalated to INCOMPATIBLE on background
    signals alone."""
    arr = np.full((256, 256), 40, dtype=np.uint8)
    yy, xx = np.mgrid[0:256, 0:256]
    center = 128
    dist = np.sqrt((yy - center) ** 2 + (xx - center) ** 2)
    arr[(dist > 90) & (dist < 110)] = 220  # bright skull ring
    arr[dist <= 90] = 90  # brain tissue, nonzero (not skull-stripped)
    img = Image.fromarray(arr, mode="L")
    q = run_quality_control(img)
    c = run_local_compatibility_check(img)
    assert q.overall == "PASS"
    assert c.status == "UNKNOWN"  # not INCOMPATIBLE — background differs, doesn't auto-reject


def test_mri_with_light_background_flags_distribution_shift_but_not_incompatible():
    """Derived from a real OASIS-1 image: background replaced with a light
    gray value instead of exact zero. Must NOT be auto-rejected — external
    MRIs can legitimately use a different background convention."""
    gray = np.array(Image.open(REAL_OASIS1_SAMPLE).convert("L"))
    shifted = gray.copy()
    shifted[gray == 0] = 200
    img = Image.fromarray(shifted, mode="L")
    c = run_local_compatibility_check(img)
    assert c.status == "UNKNOWN"
    assert c.oasis1_distribution_shift is True


def test_low_resolution_real_mri_rejected_on_quality():
    gray = Image.open(REAL_OASIS1_SAMPLE).convert("L")
    small = gray.resize((40, 40))
    q = run_quality_control(small)
    assert q.overall == "REJECT"
    assert any("Разрешение" in r for r in q.reasons)


def test_resolution_just_above_floor_passes():
    gray = Image.open(REAL_OASIS1_SAMPLE).convert("L")
    small = gray.resize((70, 70))
    q = run_quality_control(small)
    assert q.overall == "PASS"


def test_mri_with_burned_in_annotation_still_passes():
    """Burned-in text/markers are out of scope for v0.5 — confirms this
    doesn't accidentally trip quality or compatibility checks."""
    img = Image.open(REAL_OASIS1_SAMPLE).convert("L").copy()
    draw = ImageDraw.Draw(img)
    draw.rectangle([5, 5, 40, 15], fill=255)
    q = run_quality_control(img)
    c = run_local_compatibility_check(img)
    assert q.overall == "PASS"
    assert c.status == "UNKNOWN"


def test_real_mri_with_unusual_brightness_contrast_not_falsely_rejected():
    from PIL import ImageEnhance
    img = Image.open(REAL_OASIS1_SAMPLE).convert("L")
    brightened = ImageEnhance.Brightness(img).enhance(1.6)
    q = run_quality_control(brightened)
    c = run_local_compatibility_check(brightened)
    assert q.overall == "PASS"
    assert c.status == "UNKNOWN"


def test_solid_color_degenerate_image_rejected():
    flat = Image.fromarray(np.full((128, 128), 127, dtype=np.uint8), mode="L")
    q = run_quality_control(flat)
    assert q.overall == "REJECT"
    assert any("однородный цвет" in r for r in q.reasons)


def test_upload_safety_rejects_oversized_file():
    is_safe, reasons = check_upload_safety(MAX_UPLOAD_BYTES + 1, 176, 208)
    assert is_safe is False
    assert any("слишком большой" in r for r in reasons)


def test_upload_safety_accepts_file_at_byte_limit():
    is_safe, _ = check_upload_safety(MAX_UPLOAD_BYTES, 176, 208)
    assert is_safe is True


def test_upload_safety_rejects_decompression_bomb_dimensions():
    """Width/height from a PIL header read (no decode) claiming an enormous
    image — exactly the decompression-bomb shape: a tiny compressed file
    whose declared dimensions would blow up memory on decode. This check
    must catch it from the header alone, before any pixel data is touched."""
    huge_side = 20000  # 20000x20000 = 400 megapixels, far above the 16MP cap
    is_safe, reasons = check_upload_safety(5000, huge_side, huge_side)
    assert is_safe is False
    assert any("decompression bomb" in r for r in reasons)


def test_upload_safety_accepts_real_mri_dimensions():
    img = Image.open(REAL_OASIS1_SAMPLE)
    is_safe, reasons = check_upload_safety(os.path.getsize(REAL_OASIS1_SAMPLE), img.width, img.height)
    assert is_safe is True
    assert reasons == []


def test_upload_safety_pixel_cap_independent_of_small_file_size():
    """A small file size alone must not be trusted — PNG's compression can
    make a bomb's on-disk size tiny. Dimensions must be checked regardless
    of how small the file itself is."""
    is_safe, reasons = check_upload_safety(1024, 10000, 10000)  # 1KB file, 100MP claimed
    assert is_safe is False
    assert any("decompression bomb" in r for r in reasons)


@pytest.mark.parametrize("suffix", [".png", ".jpg"])
def test_corrupt_truncated_file_raises_on_open(suffix, tmp_path):
    """mri_quality.py operates on an already-opened PIL Image; corrupt-file
    handling itself lives in app.py's try/except around Image.open(). This
    confirms that assumption: a truncated file really does raise."""
    bad = tmp_path / f"corrupt{suffix}"
    bad.write_bytes(b"not actually an image" * 10)
    with pytest.raises(Exception):
        img = Image.open(bad)
        img.load()
