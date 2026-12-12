"""Pure Pillow 1080x1350 (4:5) editorial quote & carousel slide compositor."""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from src.color_grade import GradedVisual, TARGET_HEIGHT, TARGET_WIDTH
from src.config import Settings
from src.content_planner import PostPackage, SlideContent

logger = logging.getLogger(__name__)

# Editorial Design Tokens
SAFE_X = 84
SAFE_TOP = 76
SAFE_BOTTOM = 88
CONTENT_WIDTH = TARGET_WIDTH - (SAFE_X * 2)

COLOR_TEXT_PRIMARY = (247, 245, 240, 255)
COLOR_TEXT_SECONDARY = (247, 245, 240, 220)
COLOR_TEXT_MUTED = (247, 245, 240, 165)
COLOR_ACCENT = (228, 186, 111, 255)
COLOR_ACCENT_BG = (228, 186, 111, 36)
COLOR_ACCENT_BORDER = (228, 186, 111, 115)
COLOR_PILL_BG = (14, 17, 22, 160)
COLOR_HAIRLINE = (247, 245, 240, 52)


def _load_font(
    fonts_dir: Path,
    filename: str,
    size: int,
    weight: int | None = None,
) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    font_path = fonts_dir / filename
    if font_path.is_file():
        font = ImageFont.truetype(str(font_path), size=size)
        if weight is not None:
            try:
                font.set_variation_by_axes([weight])
            except (AttributeError, OSError, ValueError):
                pass
        return font
    logger.warning("Font '%s' not found; falling back to default bitmap font.", font_path)
    return ImageFont.load_default()


def wrap_text(
    draw: ImageDraw.ImageDraw,
    text: str,
    font: ImageFont.FreeTypeFont | ImageFont.ImageFont,
    max_width: int,
) -> list[str]:
    """Wraps text cleanly to fit within max_width pixels while preserving paragraph breaks."""
    lines: list[str] = []
    for paragraph in text.strip().splitlines():
        words = paragraph.split()
        if not words:
            if lines and lines[-1] != "":
                lines.append("")
            continue
        current = words[0]
        for word in words[1:]:
            candidate = f"{current} {word}"
            bbox = draw.textbbox((0, 0), candidate, font=font)
            if (bbox[2] - bbox[0]) <= max_width:
                current = candidate
            else:
                lines.append(current)
                current = word
        lines.append(current)
    return lines or [""]


def _draw_multiline(
    draw: ImageDraw.ImageDraw,
    xy: tuple[int, int],
    lines: list[str],
    font: ImageFont.FreeTypeFont | ImageFont.ImageFont,
    fill: tuple[int, int, int, int],
    line_height_ratio: float = 1.25,
    shadow: bool = False,
) -> int:
    """Draws wrapped lines and returns the final bottom Y coordinate."""
    x, y = xy
    sample_bbox = draw.textbbox((0, 0), "Ag", font=font)
    base_h = max(12, sample_bbox[3] - sample_bbox[1])
    step = int(round(base_h * line_height_ratio))

    for line in lines:
        if line == "":
            y += int(round(step * 0.55))
            continue
        if shadow:
            draw.text((x, y + 3), line, font=font, fill=(0, 0, 0, 120))
        draw.text((x, y), line, font=font, fill=fill)
        y += step
    return y


def _measure_multiline_height(
    draw: ImageDraw.ImageDraw,
    lines: list[str],
    font: ImageFont.FreeTypeFont | ImageFont.ImageFont,
    line_height_ratio: float = 1.25,
) -> int:
    sample_bbox = draw.textbbox((0, 0), "Ag", font=font)
    base_h = max(12, sample_bbox[3] - sample_bbox[1])
    step = int(round(base_h * line_height_ratio))
    total = 0
    for line in lines:
        total += int(round(step * 0.55)) if line == "" else step
    return total


def _band_clutter_score(img: Image.Image, y0: float, y1: float) -> float:
    """Estimates visual detail/edge clutter in a horizontal band (lower = cleaner negative space)."""
    gray = np.asarray(img.convert("L"), dtype=np.float32) / 255.0
    h = gray.shape[0]
    band = gray[int(h * y0) : int(h * y1), 96 : TARGET_WIDTH - 96]
    if band.size == 0:
        return 0.0
    gx = np.abs(np.diff(band, axis=1)).mean()
    gy = np.abs(np.diff(band, axis=0)).mean()
    return float(gx + gy)


def _pick_clean_text_position(img: Image.Image, requested_pos: str) -> str:
    """Shifts text out of busy face/subject zones into calmer negative space when needed."""
    if requested_pos not in {"upper_center", "upper_left"}:
        return requested_pos
    upper_clutter = _band_clutter_score(img, 0.22, 0.44)
    high_clutter = _band_clutter_score(img, 0.07, 0.24)
    lower_clutter = _band_clutter_score(img, 0.68, 0.88)
    # If the eye-level upper-middle band is significantly busier than top sky or lower third, move text
    if upper_clutter > 0.055:
        if high_clutter < upper_clutter * 0.72:
            return "upper_high"
        if lower_clutter < upper_clutter * 0.75:
            return "lower_left"
    return requested_pos


def _sample_zone_luminance(img: Image.Image, text_position: str) -> tuple[float, float]:
    """Returns (mean_luminance, std_dev) in the text placement zone."""
    arr = np.asarray(img.convert("RGB"), dtype=np.float32) / 255.0
    h = arr.shape[0]
    if text_position == "lower_left":
        band = arr[int(h * 0.65) : int(h * 0.90), :, :]
    elif text_position == "center_float":
        band = arr[int(h * 0.35) : int(h * 0.65), :, :]
    elif text_position == "upper_high":
        band = arr[int(h * 0.07) : int(h * 0.26), :, :]
    else:
        band = arr[int(h * 0.18) : int(h * 0.45), :, :]
    lum = 0.2126 * band[:, :, 0] + 0.7152 * band[:, :, 1] + 0.0722 * band[:, :, 2]
    return float(lum.mean()), float(lum.std())


def _apply_readability_scrim(base: Image.Image, text_position: str, dark_ink: bool) -> Image.Image:
    """
    Adaptive cinematic scrim:
      - Clean bright sky (dark_ink=True): NO dark scrim.
      - Dark/busy zone: gentle feathered scrim behind text so artwork stays vivid.
    """
    if dark_ink:
        return base.convert("RGBA")

    y = np.linspace(0.0, 1.0, TARGET_HEIGHT, dtype=np.float32)[:, None]

    if text_position == "lower_left":
        alpha = np.interp(y, [0.0, 0.48, 0.68, 0.86, 1.0], [0.0, 8.0, 65.0, 130.0, 148.0])
    elif text_position == "center_float":
        alpha = np.interp(y, [0.0, 0.25, 0.50, 0.75, 1.0], [28.0, 92.0, 118.0, 92.0, 28.0])
    else:
        alpha = np.interp(y, [0.0, 0.22, 0.40, 0.56, 1.0], [110.0, 128.0, 72.0, 8.0, 0.0])

    scrim_rgba = np.zeros((TARGET_HEIGHT, TARGET_WIDTH, 4), dtype=np.uint8)
    scrim_rgba[:, :, 0] = 6
    scrim_rgba[:, :, 1] = 8
    scrim_rgba[:, :, 2] = 14
    scrim_rgba[:, :, 3] = np.broadcast_to(alpha, (TARGET_HEIGHT, TARGET_WIDTH)).astype(np.uint8)

    scrim_img = Image.fromarray(scrim_rgba, mode="RGBA")
    return Image.alpha_composite(base.convert("RGBA"), scrim_img)


def _draw_minimal_top_bar(
    draw: ImageDraw.ImageDraw,
    accent_tag: str,
    slide_index: int,
    total_slides: int,
    mono_font: ImageFont.FreeTypeFont | ImageFont.ImageFont,
    centered_tag: bool = False,
) -> int:
    """Draws an understated, borderless editorial eyebrow and optional carousel progress."""
    tag_text = "  ".join(accent_tag.upper()) if len(accent_tag) <= 10 else accent_tag.upper()
    if centered_tag:
        bbox = draw.textbbox((0, 0), tag_text, font=mono_font)
        tw = bbox[2] - bbox[0]
        draw.text(
            ((TARGET_WIDTH - tw) // 2, SAFE_TOP + 8),
            tag_text,
            font=mono_font,
            fill=(228, 186, 111, 215),
        )
        return SAFE_TOP + 48

    draw.text((SAFE_X, SAFE_TOP + 8), tag_text, font=mono_font, fill=(228, 186, 111, 220))
    counter_text = f"{slide_index:02d} / {total_slides:02d}"
    cnt_bbox = draw.textbbox((0, 0), counter_text, font=mono_font)
    cnt_w = cnt_bbox[2] - cnt_bbox[0]
    draw.text(
        (TARGET_WIDTH - SAFE_X - cnt_w, SAFE_TOP + 8),
        counter_text,
        font=mono_font,
        fill=COLOR_TEXT_MUTED,
    )

    bottom_y = SAFE_TOP + 44
    if total_slides > 1:
        bar_y = bottom_y + 16
        gap = 10
        seg_w = (CONTENT_WIDTH - gap * (total_slides - 1)) / total_slides
        for i in range(1, total_slides + 1):
            x0 = int(round(SAFE_X + (i - 1) * (seg_w + gap)))
            x1 = int(round(x0 + seg_w))
            if i == slide_index:
                seg_color = COLOR_ACCENT
            elif i < slide_index:
                seg_color = (247, 245, 240, 145)
            else:
                seg_color = (247, 245, 240, 42)
            draw.rounded_rectangle((x0, bar_y, x1, bar_y + 3), radius=2, fill=seg_color)
        bottom_y = bar_y + 3

    return bottom_y


def _draw_bottom_bar(
    draw: ImageDraw.ImageDraw,
    brand_handle: str,
    cta_label: str,
    mono_font: ImageFont.FreeTypeFont | ImageFont.ImageFont,
) -> int:
    """Draws the footer hairline, brand handle, and right-aligned CTA cue."""
    line_y = TARGET_HEIGHT - SAFE_BOTTOM - 52
    draw.line((SAFE_X, line_y, TARGET_WIDTH - SAFE_X, line_y), fill=COLOR_HAIRLINE, width=2)

    text_y = line_y + 24
    draw.text((SAFE_X, text_y), brand_handle, font=mono_font, fill=COLOR_TEXT_MUTED)

    cta_bbox = draw.textbbox((0, 0), cta_label, font=mono_font)
    cta_w = cta_bbox[2] - cta_bbox[0]
    draw.text(
        (TARGET_WIDTH - SAFE_X - cta_w, text_y),
        cta_label,
        font=mono_font,
        fill=COLOR_ACCENT,
    )
    return line_y


def _select_font_for_style(
    fonts_dir: Path,
    style: str,
    text_len: int,
    dark_ink: bool = False,
) -> tuple[ImageFont.FreeTypeFont | ImageFont.ImageFont, float, tuple[int, int, int, int]]:
    """Returns (font, line_height_ratio, text_color) tuned for each editorial mood."""
    ink_white = (255, 255, 255, 255)
    ink_cream = (245, 241, 232, 255)
    ink_dark = (16, 18, 22, 255)

    if style == "storybook_caps":
        # Default (@thefallenpoe.t / Dg1wVxEm-Il): hand-lettered ALL-CAPS warm cream / deep charcoal
        size = 46 if text_len > 70 else (52 if text_len > 45 else 56)
        color = (34, 24, 26, 255) if dark_ink else (244, 241, 234, 255)
        return _load_font(fonts_dir, "PatrickHand-Regular.ttf", size=size), 1.32, color
    if style == "editorial_serif":
        size = 64 if text_len > 70 else (72 if text_len > 45 else 78)
        color = ink_dark if dark_ink else ink_cream
        return _load_font(fonts_dir, "InstrumentSerif-Regular.ttf", size=size), 1.12, color
    if style == "poetic_italic":
        size = 60 if text_len > 70 else (68 if text_len > 45 else 74)
        color = ink_dark if dark_ink else ink_cream
        return _load_font(fonts_dir, "CormorantGaramond-Italic.ttf", size=size, weight=600), 1.14, color
    if style == "cinematic_display":
        size = 50 if text_len > 70 else (56 if text_len > 45 else 62)
        color = ink_dark if dark_ink else (255, 252, 244, 255)
        return _load_font(fonts_dir, "Cinzel.ttf", size=size, weight=700), 1.18, color
    if style == "minimal_mono":
        size = 40 if text_len > 70 else (44 if text_len > 45 else 48)
        color = ink_dark if dark_ink else (242, 244, 248, 255)
        return _load_font(fonts_dir, "JetBrainsMono.ttf", size=size, weight=500), 1.28, color

    # Default: bold_modern (@quorazen-inspired geometric bold sans)
    size = 56 if text_len > 70 else (62 if text_len > 45 else 68)
    color = ink_dark if dark_ink else ink_white
    return _load_font(fonts_dir, "PlusJakartaSans.ttf", size=size, weight=700), 1.12, color


def render_slide_image(
    slide: SlideContent,
    visual: GradedVisual,
    settings: Settings,
    post_type: str,
    slide_index: int,
    total_slides: int,
    typography_style: str = "storybook_caps",
    text_position: str = "upper_center",
) -> Image.Image:
    """
    Composites a 1080x1350 slide with mood-matched typography, background luminance
    inversion (dark ink on bright skies), and understated bottom watermark.
    """
    if post_type == "single":
        mode = "quote"
    elif slide_index == 1:
        mode = "cover"
    else:
        mode = "reading"

    active_pos = text_position
    if mode == "reading" and text_position == "upper_center":
        active_pos = "upper_left"
    active_pos = _pick_clean_text_position(visual.background, active_pos)

    zone_lum, zone_std = _sample_zone_luminance(visual.background, active_pos)
    # Only use dark ink on genuinely clean, low-clutter bright skies (not busy bright objects)
    dark_ink = zone_lum > 0.66 and zone_std < 0.14

    canvas = _apply_readability_scrim(visual.background, text_position=active_pos, dark_ink=dark_ink)
    ui_layer = Image.new("RGBA", (TARGET_WIDTH, TARGET_HEIGHT), (0, 0, 0, 0))
    draw = ImageDraw.Draw(ui_layer)

    margin_x = 112
    max_text_w = TARGET_WIDTH - (margin_x * 2)
    clean_headline = slide.headline.strip().replace("*", "")
    if typography_style in {"cinematic_display", "storybook_caps"}:
        clean_headline = clean_headline.upper()

    headline_font, line_ratio, text_color = _select_font_for_style(
        settings.fonts_dir, typography_style, len(clean_headline), dark_ink=dark_ink
    )
    lines = wrap_text(draw, clean_headline, headline_font, max_text_w)
    block_h = _measure_multiline_height(draw, lines, headline_font, line_ratio)

    if active_pos == "lower_left":
        top_y = max(760, TARGET_HEIGHT - 175 - block_h)
        centered = False
    elif active_pos == "center_float":
        top_y = max(240, (TARGET_HEIGHT - block_h) // 2)
        centered = True
    elif active_pos == "upper_high":
        top_y = 140
        centered = text_position == "upper_center"
    else:
        top_y = max(250, min(420, int(TARGET_HEIGHT * 0.33) - block_h // 2))
        centered = active_pos == "upper_center"

    sample_bbox = draw.textbbox((0, 0), "Ag", font=headline_font)
    step = int(round(max(12, sample_bbox[3] - sample_bbox[1]) * line_ratio))

    cy = top_y
    for line in lines:
        if centered:
            lb = draw.textbbox((0, 0), line, font=headline_font)
            lw = lb[2] - lb[0]
            lx = (TARGET_WIDTH - lw) // 2
        else:
            lx = margin_x
        if not dark_ink and typography_style != "storybook_caps":
            draw.text((lx, cy + 4), line, font=headline_font, fill=(0, 0, 0, 145))
        draw.text((lx, cy), line, font=headline_font, fill=text_color)
        cy += step

    # Subtle bottom-center brand mark (like @quorazen / @myndsetmastery)
    mark_font = _load_font(settings.fonts_dir, "PlusJakartaSans.ttf", size=17, weight=500)
    mark_text = settings.brand_handle.lstrip("@")
    mb = draw.textbbox((0, 0), mark_text, font=mark_font)
    mw = mb[2] - mb[0]
    mark_color = (20, 22, 26, 130) if dark_ink else (247, 245, 240, 125)
    draw.text(((TARGET_WIDTH - mw) // 2, TARGET_HEIGHT - 96), mark_text, font=mark_font, fill=mark_color)

    return Image.alpha_composite(canvas, ui_layer).convert("RGB")


def render_post_slides(
    package: PostPackage,
    graded_visuals: list[GradedVisual],
    settings: Settings,
    output_dir: Path,
) -> list[Path]:
    """Exports all slides in a PostPackage to optimized 1080x1350 PNG files."""
    if len(package.slides) != len(graded_visuals):
        raise ValueError(
            f"Slide count ({len(package.slides)}) does not match visuals ({len(graded_visuals)})."
        )

    output_dir.mkdir(parents=True, exist_ok=True)
    exported: list[Path] = []
    total = len(package.slides)

    for idx, (slide, visual) in enumerate(zip(package.slides, graded_visuals), start=1):
        rendered = render_slide_image(
            slide=slide,
            visual=visual,
            settings=settings,
            post_type=package.post_type,
            slide_index=idx,
            total_slides=total,
            typography_style=package.typography_style,
            text_position=package.text_position,
        )
        out_path = output_dir / f"slide_{idx:02d}.png"
        rendered.save(out_path, format="PNG", optimize=True)
        exported.append(out_path)
        logger.info("Composited slide %02d/%02d -> %s", idx, total, out_path)

    return exported
