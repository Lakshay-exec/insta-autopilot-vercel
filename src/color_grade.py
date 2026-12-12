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


def _luma(arr: np.ndarray) -> np.ndarray:
    return 0.2126 * arr[:, :, 0:1] + 0.7152 * arr[:, :, 1:2] + 0.0722 * arr[:, :, 2:3]


def _apply_selective_vibrance(arr: np.ndarray, vibrance: float) -> np.ndarray:
    """Adjusts saturation selectively so muted tones enrich without clipping neons/skin."""
    lum = _luma(arr)
    max_c = arr.max(axis=2, keepdims=True)
    min_c = arr.min(axis=2, keepdims=True)
    chroma = max_c - min_c
    # Pixels with lower chroma get full vibrance delta; already-vivid pixels stay protected
    delta = (vibrance - 1.0) * (1.0 - np.clip(chroma * 1.15, 0.0, 0.85))
    scale = np.clip(1.0 + delta, 0.45, 1.35)
    return np.clip(lum + scale * (arr - lum), 0.0, 1.0)


def _apply_3way_color_wheels(
    arr: np.ndarray,
    shadow_rgb: tuple[float, float, float],
    midtone_rgb: tuple[float, float, float],
    highlight_rgb: tuple[float, float, float],
) -> np.ndarray:
    """Applies smooth luminance-weighted Shadows / Midtones / Highlights RGB wheels."""
    lum = _luma(arr)
    w_shadow = np.clip(1.0 - lum * 1.8, 0.0, 1.0) ** 1.4
    w_highlight = np.clip((lum - 0.35) / 0.65, 0.0, 1.0) ** 1.4
    w_mid = np.clip(4.0 * lum * (1.0 - lum), 0.0, 1.0)
    shifted = (
        arr
        + w_shadow * np.array(shadow_rgb, dtype=np.float32)
        + w_mid * np.array(midtone_rgb, dtype=np.float32)
        + w_highlight * np.array(highlight_rgb, dtype=np.float32)
    )
    return np.clip(shifted, 0.0, 1.0)


def _apply_filmic_rolloff(
    arr: np.ndarray,
    black_floor: float = 0.014,
    contrast_mix: float = 0.34,
    highlight_shoulder: float = 0.96,
) -> np.ndarray:
    """Applies matte black lift, S-curve midtone contrast, and soft highlight shoulder compression."""
    smooth = arr * arr * (3.0 - 2.0 * arr)
    curved = (1.0 - contrast_mix) * arr + contrast_mix * smooth
    # Soft highlight rolloff above 0.78 to preserve sky/neon detail
    over = np.maximum(curved - 0.78, 0.0)
    rolled = np.where(curved > 0.78, 0.78 + over * 0.74, curved)
    return np.clip(black_floor + (highlight_shoulder - black_floor) * rolled, 0.0, 1.0)


def _apply_halation_bloom(img: Image.Image, strength: float = 0.10) -> Image.Image:
    """Adds subtle cinematic highlight halation / bloom for neon and sunlit rims."""
    if strength <= 0.0:
        return img
    arr = np.asarray(img.convert("RGB"), dtype=np.float32) / 255.0
    lum = _luma(arr)
    bright_mask = np.clip((lum - 0.64) / 0.36, 0.0, 1.0)
    bright_rgb = Image.fromarray((arr * bright_mask * 255.0).round().astype(np.uint8), mode="RGB")
    glow = np.asarray(bright_rgb.filter(ImageFilter.GaussianBlur(radius=14)), dtype=np.float32) / 255.0
    blended = 1.0 - (1.0 - arr) * (1.0 - np.clip(glow * strength * 1.4, 0.0, 0.45))
    return Image.fromarray((np.clip(blended, 0.0, 1.0) * 255.0).round().astype(np.uint8), mode="RGB")


def apply_procedural_filmic_grade(
    img: Image.Image,
    desaturation_factor: float = 0.88,
    split_tone_strength: float = 1.0,
) -> Image.Image:
    """
    Applies detailed multi-stage studio color manipulation:
      selective vibrance -> filmic S-curve + highlight rolloff ->
      3-way color wheels (cool teal shadows, balanced mids, warm amber highlights) ->
      halation bloom & micro-clarity.
    """
    arr = np.asarray(img.convert("RGB"), dtype=np.float32) / 255.0
    arr = _apply_selective_vibrance(arr, float(desaturation_factor))
    arr = _apply_filmic_rolloff(arr, black_floor=0.014, contrast_mix=0.34, highlight_shoulder=0.97)
    s = float(split_tone_strength)
    arr = _apply_3way_color_wheels(
        arr,
        shadow_rgb=(-0.026 * s, 0.010 * s, 0.032 * s),
        midtone_rgb=(0.008 * s, 0.003 * s, -0.005 * s),
        highlight_rgb=(0.028 * s, 0.012 * s, -0.024 * s),
    )
    out = Image.fromarray((arr * 255.0).round().astype(np.uint8), mode="RGB")
    out = _apply_halation_bloom(out, strength=0.09)
    return out.filter(ImageFilter.UnsharpMask(radius=2.0, percent=30, threshold=4))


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
    Applies a detailed multi-stage procedural color-manipulation preset (no LUTs):
      - vivid_cinema: selective vibrance, 3-way teal/gold wheels, highlight rolloff, halation bloom
      - cinematic_warm: golden-amber midtones + deep warm shadows + soft highlight bloom
      - matte_storybook: muted painterly chroma + lifted matte blacks + warm sepia shadows
      - monochrome_noir: red-weighted silver-gelatin B&W contrast curve + subtle selenium tone
    """
    arr = np.asarray(img.convert("RGB"), dtype=np.float32) / 255.0

    if preset == "monochrome_noir":
        # Red-weighted silver-gelatin luminance for dramatic skies & crisp faces
        silver = 0.30 * arr[:, :, 0:1] + 0.59 * arr[:, :, 1:2] + 0.11 * arr[:, :, 2:3]
        silver = _apply_filmic_rolloff(silver, black_floor=0.018, contrast_mix=0.45, highlight_shoulder=0.96)
        out = np.repeat(silver, 3, axis=-1)
        # Subtle cool selenium shadow / warm paper highlight tint
        out = _apply_3way_color_wheels(
            out,
            shadow_rgb=(-0.008, -0.003, 0.010),
            midtone_rgb=(0.0, 0.0, 0.0),
            highlight_rgb=(0.010, 0.006, -0.006),
        )
        return Image.fromarray((out * 255.0).round().astype(np.uint8), mode="RGB")

    if preset == "matte_storybook":
        arr = _apply_selective_vibrance(arr, 0.78)
        arr = _apply_filmic_rolloff(arr, black_floor=0.045, contrast_mix=0.22, highlight_shoulder=0.93)
        arr = _apply_3way_color_wheels(
            arr,
            shadow_rgb=(0.014, 0.006, -0.006),
            midtone_rgb=(0.010, 0.004, -0.008),
            highlight_rgb=(0.018, 0.010, -0.014),
        )
        out_img = Image.fromarray((arr * 255.0).round().astype(np.uint8), mode="RGB")
        return _apply_halation_bloom(out_img, strength=0.07)

    if preset == "cinematic_warm":
        arr = _apply_selective_vibrance(arr, 1.08)
        arr = _apply_filmic_rolloff(arr, black_floor=0.016, contrast_mix=0.38, highlight_shoulder=0.96)
        arr = _apply_3way_color_wheels(
            arr,
            shadow_rgb=(-0.012, 0.002, 0.016),
            midtone_rgb=(0.022, 0.008, -0.016),
            highlight_rgb=(0.034, 0.015, -0.026),
        )
        out_img = Image.fromarray((arr * 255.0).round().astype(np.uint8), mode="RGB")
        out_img = _apply_halation_bloom(out_img, strength=0.11)
        return out_img.filter(ImageFilter.UnsharpMask(radius=2.0, percent=30, threshold=4))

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
