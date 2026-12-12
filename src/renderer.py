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


def _apply_readability_scrim(base: Image.Image, text_position: str) -> Image.Image:
    """
    Adaptive cinematic scrim: softly darkens only the text region ('upper_*',
    'lower_left', or 'center_float') so artwork shines in full vivid color.
    """
    y = np.linspace(0.0, 1.0, TARGET_HEIGHT, dtype=np.float32)[:, None]

    if text_position == "lower_left":
        alpha = np.interp(y, [0.0, 0.45, 0.65, 0.85, 1.0], [0.0, 10.0, 75.0, 145.0, 165.0])
    elif text_position == "center_float":
        alpha = np.interp(y, [0.0, 0.25, 0.50, 0.75, 1.0], [35.0, 105.0, 135.0, 105.0, 35.0])
    else:
        alpha = np.interp(y, [0.0, 0.24, 0.42, 0.58, 1.0], [125.0, 142.0, 82.0, 10.0, 0.0])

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
) -> tuple[ImageFont.FreeTypeFont | ImageFont.ImageFont, float, tuple[int, int, int, int]]:
    """Returns (font, line_height_ratio, text_color) tuned for each editorial mood."""
    if style == "editorial_serif":
        size = 64 if text_len > 70 else (72 if text_len > 45 else 78)
        return _load_font(fonts_dir, "InstrumentSerif-Regular.ttf", size=size), 1.12, (249, 246, 240, 255)
    if style == "poetic_italic":
        size = 60 if text_len > 70 else (68 if text_len > 45 else 74)
        return _load_font(fonts_dir, "CormorantGaramond-Italic.ttf", size=size, weight=600), 1.14, (248, 245, 238, 255)
    if style == "cinematic_display":
        size = 50 if text_len > 70 else (56 if text_len > 45 else 62)
        return _load_font(fonts_dir, "Cinzel.ttf", size=size, weight=700), 1.18, (255, 252, 244, 255)
    if style == "minimal_mono":
        size = 42 if text_len > 70 else (46 if text_len > 45 else 50)
        return _load_font(fonts_dir, "JetBrainsMono.ttf", size=size, weight=500), 1.28, (242, 244, 248, 255)

    # Default: bold_modern
    size = 56 if text_len > 70 else (62 if text_len > 45 else 66)
    return _load_font(fonts_dir, "PlusJakartaSans.ttf", size=size, weight=700), 1.16, (255, 255, 255, 255)


def render_slide_image(
    slide: SlideContent,
    visual: GradedVisual,
    settings: Settings,
    post_type: str,
    slide_index: int,
    total_slides: int,
    typography_style: str = "bold_modern",
    text_position: str = "upper_center",
) -> Image.Image:
    """
    Composites a minimalist 1080x1350 slide with mood-matched typography and adaptive scrims.
    """
    if post_type == "single":
        mode = "quote"
    elif slide_index == 1:
        mode = "cover"
    else:
        mode = "reading"

    # Slide 1 uses requested text_position; reading slides keep consistent alignment if upper_center
    active_pos = text_position
    if mode == "reading" and text_position == "upper_center":
        active_pos = "upper_left"

    canvas = _apply_readability_scrim(visual.background, text_position=active_pos)
    ui_layer = Image.new("RGBA", (TARGET_WIDTH, TARGET_HEIGHT), (0, 0, 0, 0))
    draw = ImageDraw.Draw(ui_layer)

    margin_x = 112
    max_text_w = TARGET_WIDTH - (margin_x * 2)
    clean_headline = slide.headline.strip().replace("*", "")
    if typography_style == "cinematic_display":
        clean_headline = clean_headline.upper()

    headline_font, line_ratio, text_color = _select_font_for_style(
        settings.fonts_dir, typography_style, len(clean_headline)
    )
    lines = wrap_text(draw, clean_headline, headline_font, max_text_w)
    block_h = _measure_multiline_height(draw, lines, headline_font, line_ratio)

    if active_pos == "lower_left":
        top_y = max(760, TARGET_HEIGHT - 165 - block_h)
        centered = False
    elif active_pos == "center_float":
        top_y = max(240, (TARGET_HEIGHT - block_h) // 2)
        centered = True
    else:
        top_y = max(260, min(420, int(TARGET_HEIGHT * 0.34) - block_h // 2))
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
        draw.text((lx, cy + 4), line, font=headline_font, fill=(0, 0, 0, 155))
        draw.text((lx, cy), line, font=headline_font, fill=text_color)
        cy += step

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
