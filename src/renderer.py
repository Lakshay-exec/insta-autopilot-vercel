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


def _apply_readability_scrim(base: Image.Image, mode: str) -> Image.Image:
    """Composites a smooth linear gradient readability scrim onto the 1080x1350 canvas."""
    y = np.linspace(0.0, 1.0, TARGET_HEIGHT, dtype=np.float32)[:, None]

    if mode == "reading":
        # Richer uniform scrim for multi-slide body text readability
        alpha = np.interp(y, [0.0, 0.35, 0.70, 1.0], [192.0, 165.0, 178.0, 232.0])
    elif mode == "cover":
        alpha = np.interp(y, [0.0, 0.28, 0.58, 1.0], [175.0, 82.0, 108.0, 235.0])
    else:
        # Quote card editorial scrim
        alpha = np.interp(y, [0.0, 0.26, 0.55, 1.0], [168.0, 68.0, 125.0, 240.0])

    scrim_rgba = np.zeros((TARGET_HEIGHT, TARGET_WIDTH, 4), dtype=np.uint8)
    scrim_rgba[:, :, 0] = 8
    scrim_rgba[:, :, 1] = 10
    scrim_rgba[:, :, 2] = 14
    scrim_rgba[:, :, 3] = np.broadcast_to(alpha, (TARGET_HEIGHT, TARGET_WIDTH)).astype(np.uint8)

    scrim_img = Image.fromarray(scrim_rgba, mode="RGBA")
    return Image.alpha_composite(base.convert("RGBA"), scrim_img)


def _draw_top_bar(
    draw: ImageDraw.ImageDraw,
    accent_tag: str,
    slide_index: int,
    total_slides: int,
    mono_font: ImageFont.FreeTypeFont | ImageFont.ImageFont,
) -> int:
    """Draws the top accent pill, slide counter (01 / 05), and optional carousel progress bar."""
    tag_text = accent_tag.upper()
    tag_bbox = draw.textbbox((0, 0), tag_text, font=mono_font)
    tag_w = tag_bbox[2] - tag_bbox[0]
    tag_h = tag_bbox[3] - tag_bbox[1]

    pill_h = tag_h + 24
    pill_w = tag_w + 60
    draw.rounded_rectangle(
        (SAFE_X, SAFE_TOP, SAFE_X + pill_w, SAFE_TOP + pill_h),
        radius=999,
        fill=COLOR_ACCENT_BG,
        outline=COLOR_ACCENT_BORDER,
        width=2,
    )
    dot_y = SAFE_TOP + pill_h // 2
    draw.ellipse((SAFE_X + 20, dot_y - 4, SAFE_X + 28, dot_y + 4), fill=COLOR_ACCENT)
    draw.text((SAFE_X + 38, SAFE_TOP + 10), tag_text, font=mono_font, fill=COLOR_ACCENT)

    counter_text = f"{slide_index:02d} / {total_slides:02d}"
    cnt_bbox = draw.textbbox((0, 0), counter_text, font=mono_font)
    cnt_w = cnt_bbox[2] - cnt_bbox[0]
    cnt_pill_w = cnt_w + 40
    cnt_x = TARGET_WIDTH - SAFE_X - cnt_pill_w
    draw.rounded_rectangle(
        (cnt_x, SAFE_TOP, cnt_x + cnt_pill_w, SAFE_TOP + pill_h),
        radius=999,
        fill=COLOR_PILL_BG,
        outline=COLOR_HAIRLINE,
        width=2,
    )
    draw.text(
        (cnt_x + 20, SAFE_TOP + 10),
        counter_text,
        font=mono_font,
        fill=COLOR_TEXT_SECONDARY,
    )

    bottom_y = SAFE_TOP + pill_h
    if total_slides > 1:
        bar_y = bottom_y + 24
        gap = 10
        seg_w = (CONTENT_WIDTH - gap * (total_slides - 1)) / total_slides
        for i in range(1, total_slides + 1):
            x0 = int(round(SAFE_X + (i - 1) * (seg_w + gap)))
            x1 = int(round(x0 + seg_w))
            if i == slide_index:
                seg_color = COLOR_ACCENT
            elif i < slide_index:
                seg_color = (247, 245, 240, 165)
            else:
                seg_color = (247, 245, 240, 56)
            draw.rounded_rectangle((x0, bar_y, x1, bar_y + 5), radius=3, fill=seg_color)
        bottom_y = bar_y + 5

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


def render_slide_image(
    slide: SlideContent,
    visual: GradedVisual,
    settings: Settings,
    post_type: str,
    slide_index: int,
    total_slides: int,
) -> Image.Image:
    """Composites a single 1080x1350 editorial slide using pure Pillow."""
    if post_type == "single":
        mode = "quote"
    elif slide_index == 1:
        mode = "cover"
    else:
        mode = "reading"

    canvas = _apply_readability_scrim(visual.background, mode=mode)
    ui_layer = Image.new("RGBA", (TARGET_WIDTH, TARGET_HEIGHT), (0, 0, 0, 0))
    draw = ImageDraw.Draw(ui_layer)

    serif_headline = _load_font(settings.fonts_dir, "InstrumentSerif-Regular.ttf", size=78)
    serif_numeral = _load_font(settings.fonts_dir, "InstrumentSerif-Regular.ttf", size=96)
    sans_cover = _load_font(settings.fonts_dir, "PlusJakartaSans.ttf", size=84, weight=800)
    sans_slide_h = _load_font(settings.fonts_dir, "PlusJakartaSans.ttf", size=60, weight=700)
    sans_body = _load_font(settings.fonts_dir, "PlusJakartaSans.ttf", size=34, weight=400)
    mono_ui = _load_font(settings.fonts_dir, "JetBrainsMono.ttf", size=20, weight=500)

    top_end_y = _draw_top_bar(draw, slide.accent_tag, slide_index, total_slides, mono_ui)
    cta_label = (
        "SWIPE ->"
        if mode == "cover"
        else ("SAVE FOR LATER" if slide_index == total_slides else "NEXT ->")
    )
    footer_top_y = _draw_bottom_bar(draw, settings.brand_handle, cta_label, mono_ui)

    if mode == "quote":
        headline_lines = wrap_text(draw, slide.headline, serif_headline, CONTENT_WIDTH)
        body_lines = wrap_text(draw, slide.body, sans_body, CONTENT_WIDTH - 40)
        h_height = _measure_multiline_height(draw, headline_lines, serif_headline, 1.14)
        b_height = _measure_multiline_height(draw, body_lines, sans_body, 1.42)
        block_h = 80 + h_height + 28 + b_height
        start_y = max(top_end_y + 40, footer_top_y - 56 - block_h)

        draw.text((SAFE_X, start_y), "\u201c", font=serif_numeral, fill=COLOR_ACCENT)
        next_y = _draw_multiline(
            draw,
            (SAFE_X, start_y + 72),
            headline_lines,
            serif_headline,
            COLOR_TEXT_PRIMARY,
            line_height_ratio=1.14,
            shadow=True,
        )
        _draw_multiline(
            draw,
            (SAFE_X, next_y + 24),
            body_lines,
            sans_body,
            COLOR_TEXT_SECONDARY,
            line_height_ratio=1.42,
        )

    elif mode == "cover":
        headline_lines = wrap_text(draw, slide.headline.replace("*", ""), sans_cover, CONTENT_WIDTH)
        body_lines = wrap_text(draw, slide.body, sans_body, CONTENT_WIDTH - 40)
        h_height = _measure_multiline_height(draw, headline_lines, sans_cover, 1.12)
        b_height = _measure_multiline_height(draw, body_lines, sans_body, 1.38)

        available_mid = (footer_top_y - b_height - 56) - (top_end_y + 40)
        cover_y = top_end_y + 40 + max(0, (available_mid - h_height) // 2)
        _draw_multiline(
            draw,
            (SAFE_X, cover_y),
            headline_lines,
            sans_cover,
            COLOR_TEXT_PRIMARY,
            line_height_ratio=1.12,
            shadow=True,
        )
        _draw_multiline(
            draw,
            (SAFE_X, footer_top_y - 36 - b_height),
            body_lines,
            sans_body,
            COLOR_TEXT_SECONDARY,
            line_height_ratio=1.38,
            shadow=True,
        )

    else:
        headline_lines = wrap_text(draw, slide.headline, sans_slide_h, CONTENT_WIDTH)
        body_lines = wrap_text(draw, slide.body, sans_body, CONTENT_WIDTH - 30)
        h_height = _measure_multiline_height(draw, headline_lines, sans_slide_h, 1.16)
        b_height = _measure_multiline_height(draw, body_lines, sans_body, 1.44)
        block_h = 105 + h_height + 54 + b_height
        available = footer_top_y - top_end_y
        start_y = top_end_y + max(36, (available - block_h) // 2)

        draw.text((SAFE_X, start_y), f"{slide_index:02d}", font=serif_numeral, fill=COLOR_ACCENT)
        next_y = _draw_multiline(
            draw,
            (SAFE_X, start_y + 102),
            headline_lines,
            sans_slide_h,
            COLOR_TEXT_PRIMARY,
            line_height_ratio=1.16,
            shadow=True,
        )
        rule_y = next_y + 22
        draw.rounded_rectangle((SAFE_X, rule_y, SAFE_X + 92, rule_y + 4), radius=2, fill=COLOR_ACCENT)
        _draw_multiline(
            draw,
            (SAFE_X, rule_y + 30),
            body_lines,
            sans_body,
            COLOR_TEXT_SECONDARY,
            line_height_ratio=1.44,
        )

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
        )
        out_path = output_dir / f"slide_{idx:02d}.png"
        rendered.save(out_path, format="PNG", optimize=True)
        exported.append(out_path)
        logger.info("Composited slide %02d/%02d -> %s", idx, total, out_path)

    return exported
