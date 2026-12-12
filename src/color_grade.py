"""Automated LUT, procedural filmic color-grading, vignette, and monochromatic grain engine."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter, ImageOps
from pillow_lut import load_cube_file

logger = logging.getLogger(__name__)

TARGET_WIDTH = 1080
TARGET_HEIGHT = 1350


@dataclass
class GradedVisual:
    """Result of studio color grading for a single 1080x1350 slide backdrop."""

    background: Image.Image
    lut_used: str | None = None
    background_path: Path | None = None


def smart_crop_resize(
    img: Image.Image,
    target_w: int = TARGET_WIDTH,
    target_h: int = TARGET_HEIGHT,
    focal_y: float = 0.42,
) -> Image.Image:
    """
    Crops an image to exact 4:5 (1080x1350) aspect ratio using slightly upper-weighted
    vertical framing and resamples with Lanczos.
    """
    transposed = ImageOps.exif_transpose(img).convert("RGB")
    src_w, src_h = transposed.size
    target_ratio = target_w / target_h
    src_ratio = src_w / max(src_h, 1)

    if abs(src_ratio - target_ratio) < 1e-4:
        cropped = transposed
    elif src_ratio > target_ratio:
        new_w = max(1, int(round(src_h * target_ratio)))
        left = max(0, (src_w - new_w) // 2)
        cropped = transposed.crop((left, 0, left + new_w, src_h))
    else:
        new_h = max(1, int(round(src_w / target_ratio)))
        max_top = max(0, src_h - new_h)
        top = int(round(max_top * np.clip(focal_y, 0.0, 1.0)))
        cropped = transposed.crop((0, top, src_w, top + new_h))

    if cropped.size != (target_w, target_h):
        # Multi-step upscale + crisp unsharp mask when enlarging smaller portrait pins
        if cropped.width < target_w or cropped.height < target_h:
            upscaled = cropped.resize((target_w, target_h), Image.Resampling.LANCZOS)
            return upscaled.filter(ImageFilter.UnsharpMask(radius=1.3, percent=85, threshold=3))
        return cropped.resize((target_w, target_h), Image.Resampling.LANCZOS)
    return cropped


def find_lut_file(luts_dir: Path, preferred_name: str = "") -> Path | None:
    """Finds a configured or first available .cube 3D LUT file inside assets/luts/."""
    if not luts_dir.exists():
        return None
    if preferred_name:
        candidate = luts_dir / preferred_name
        if candidate.is_file() and candidate.suffix.lower() == ".cube":
            return candidate
        logger.warning("Configured LUT '%s' not found in %s.", preferred_name, luts_dir)

    cubes = sorted(
        p for p in luts_dir.iterdir() if p.is_file() and p.suffix.lower() == ".cube"
    )
    return cubes[0] if cubes else None


def apply_procedural_filmic_grade(
    img: Image.Image,
    desaturation_factor: float = 0.88,
    split_tone_strength: float = 1.0,
) -> Image.Image:
    """
    Applies calibrated desaturation (0.88), filmic S-curve contrast, and
    cool-teal shadow / warm-highlight split toning.
    """
    arr = np.asarray(img.convert("RGB"), dtype=np.float32) / 255.0

    lum = (
        0.2126 * arr[:, :, 0:1]
        + 0.7152 * arr[:, :, 1:2]
        + 0.0722 * arr[:, :, 2:3]
    )
    desat = np.clip(lum + float(desaturation_factor) * (arr - lum), 0.0, 1.0)

    smoothstep = desat * desat * (3.0 - 2.0 * desat)
    scurve = 0.012 + 0.976 * (0.70 * desat + 0.30 * smoothstep)

    lum_after = (
        0.2126 * scurve[:, :, 0:1]
        + 0.7152 * scurve[:, :, 1:2]
        + 0.0722 * scurve[:, :, 2:3]
    )
    shadow_weight = (1.0 - lum_after) ** 1.6
    highlight_weight = lum_after ** 1.6

    cool_teal = np.array([-0.024, 0.010, 0.028], dtype=np.float32) * float(split_tone_strength)
    warm_gold = np.array([0.026, 0.010, -0.022], dtype=np.float32) * float(split_tone_strength)

    graded = scurve + shadow_weight * cool_teal + highlight_weight * warm_gold
    graded_u8 = (np.clip(graded, 0.0, 1.0) * 255.0).round().astype(np.uint8)
    return Image.fromarray(graded_u8, mode="RGB")


def apply_vignette_and_grain(
    img: Image.Image,
    vignette_strength: float = 0.38,
    grain_intensity: float = 0.025,
    seed: int | None = None,
) -> Image.Image:
    """Applies a smooth radial edge vignette and monochromatic film grain."""
    arr = np.asarray(img.convert("RGB"), dtype=np.float32) / 255.0
    h, w, _ = arr.shape

    if vignette_strength > 0.0:
        y = np.linspace(0.0, 1.0, h, dtype=np.float32)[:, None]
        x = np.linspace(0.0, 1.0, w, dtype=np.float32)[None, :]
        dist = np.sqrt(((x - 0.5) / 0.62) ** 2 + ((y - 0.48) / 0.65) ** 2)
        falloff = np.clip((dist - 0.35) / 0.85, 0.0, 1.0)
        smooth_falloff = falloff * falloff * (3.0 - 2.0 * falloff)
        vignette_mask = 1.0 - float(vignette_strength) * smooth_falloff
        arr = arr * vignette_mask[:, :, None]

    if grain_intensity > 0.0:
        rng = np.random.default_rng(seed)
        lum = (
            0.2126 * arr[:, :, 0:1]
            + 0.7152 * arr[:, :, 1:2]
            + 0.0722 * arr[:, :, 2:3]
        )
        midtone_mask = 0.25 + 0.75 * (4.0 * lum * (1.0 - lum))
        noise = rng.normal(0.0, float(grain_intensity), size=(h, w, 1)).astype(np.float32)
        arr = arr + noise * midtone_mask

    out_u8 = (np.clip(arr, 0.0, 1.0) * 255.0).round().astype(np.uint8)
    return Image.fromarray(out_u8, mode="RGB")


def apply_color_grade_preset(
    img: Image.Image,
    preset: str = "vivid_cinema",
    desaturation_factor: float = 1.06,
) -> Image.Image:
    """
    Applies a director-grade color preset:
      - vivid_cinema: rich contrast + cool-teal shadow / warm-gold highlight split
      - cinematic_warm: golden-amber warmth + deep contrast shadows
      - matte_storybook: muted saturation (0.76) + lifted matte blacks
      - monochrome_noir: high-contrast achromatic grayscale
    """
    if preset == "monochrome_noir":
        arr = np.asarray(img.convert("RGB"), dtype=np.float32) / 255.0
        lum = 0.2126 * arr[:, :, 0:1] + 0.7152 * arr[:, :, 1:2] + 0.0722 * arr[:, :, 2:3]
        smooth = lum * lum * (3.0 - 2.0 * lum)
        mono = np.clip(0.55 * lum + 0.45 * smooth, 0.0, 1.0)
        out = np.repeat(mono, 3, axis=-1)
        return Image.fromarray((out * 255.0).round().astype(np.uint8), mode="RGB")

    if preset == "matte_storybook":
        arr = np.asarray(img.convert("RGB"), dtype=np.float32) / 255.0
        lum = 0.2126 * arr[:, :, 0:1] + 0.7152 * arr[:, :, 1:2] + 0.0722 * arr[:, :, 2:3]
        muted = np.clip(lum + 0.76 * (arr - lum), 0.0, 1.0)
        lifted = 0.045 + 0.91 * muted
        return Image.fromarray((lifted * 255.0).round().astype(np.uint8), mode="RGB")

    if preset == "cinematic_warm":
        arr = np.asarray(img.convert("RGB"), dtype=np.float32) / 255.0
        lum = 0.2126 * arr[:, :, 0:1] + 0.7152 * arr[:, :, 1:2] + 0.0722 * arr[:, :, 2:3]
        rich = np.clip(lum + 1.04 * (arr - lum), 0.0, 1.0)
        smooth = rich * rich * (3.0 - 2.0 * rich)
        scurve = 0.65 * rich + 0.35 * smooth
        warm_shift = np.array([0.032, 0.012, -0.026], dtype=np.float32)
        graded = np.clip(scurve + (0.35 + 0.65 * lum) * warm_shift, 0.0, 1.0)
        return Image.fromarray((graded * 255.0).round().astype(np.uint8), mode="RGB")

    return apply_procedural_filmic_grade(
        img, desaturation_factor=desaturation_factor, split_tone_strength=1.0
    )


def grade_image(
    source: Image.Image | Path,
    luts_dir: Path | None = None,
    lut_filename: str = "",
    desaturation_factor: float = 1.06,
    vignette_strength: float = 0.22,
    grain_intensity: float = 0.014,
    output_path: Path | None = None,
    grain_seed: int | None = None,
    color_preset: str = "vivid_cinema",
) -> GradedVisual:
    """
    Full optical finishing pipeline:
      1. Smart 4:5 crop & Lanczos resize to 1080x1350
      2. Dynamic range normalization (autocontrast cutoff=1.0)
      3. .cube 3D LUT if found in luts_dir, else procedural filmic grade
      4. Radial vignette + monochromatic film grain
    """
    if isinstance(source, Path):
        with Image.open(source) as opened:
            working = smart_crop_resize(opened, TARGET_WIDTH, TARGET_HEIGHT)
    else:
        working = smart_crop_resize(source, TARGET_WIDTH, TARGET_HEIGHT)

    working = ImageOps.autocontrast(working, cutoff=1.0)

    lut_used: str | None = None
    lut_path = find_lut_file(luts_dir, lut_filename) if luts_dir is not None else None
    if lut_path is not None:
        try:
            lut_filter = load_cube_file(str(lut_path))
            working = working.filter(lut_filter)
            lut_used = lut_path.name
            logger.info("Applied 3D LUT '%s'.", lut_used)
        except Exception as exc:
            logger.warning(
                "Failed to load LUT '%s' (%s); falling back to procedural grade.",
                lut_path,
                exc,
            )
            working = apply_procedural_filmic_grade(
                working, desaturation_factor=desaturation_factor
            )
    else:
        working = apply_color_grade_preset(
            working,
            preset=color_preset,
            desaturation_factor=desaturation_factor,
        )

    working = apply_vignette_and_grain(
        working,
        vignette_strength=vignette_strength,
        grain_intensity=grain_intensity,
        seed=grain_seed,
    )

    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        working.save(output_path, format="PNG")

    return GradedVisual(
        background=working,
        lut_used=lut_used,
        background_path=output_path,
    )
