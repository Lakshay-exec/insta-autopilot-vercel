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

    serif_headline = _load_font(settings.fonts_dir, "InstrumentSerif-Regular.ttf", size=76)
    serif_numeral = _load_font(settings.fonts_dir, "InstrumentSerif-Regular.ttf", size=88)
    sans_cover = _load_font(settings.fonts_dir, "PlusJakartaSans.ttf", size=82, weight=800)
    sans_slide_h = _load_font(settings.fonts_dir, "PlusJakartaSans.ttf", size=60, weight=700)
    sans_body = _load_font(settings.fonts_dir, "PlusJakartaSans.ttf", size=32, weight=400)
    mono_ui = _load_font(settings.fonts_dir, "JetBrainsMono.ttf", size=19, weight=500)

    if mode == "quote":
        # Subtle editorial inner hairline frame
        draw.rectangle(
            (42, 42, TARGET_WIDTH - 42, TARGET_HEIGHT - 42),
            outline=(247, 245, 240, 26),
            width=1,
        )
        top_end_y = _draw_minimal_top_bar(
            draw, slide.accent_tag, slide_index, total_slides, mono_ui, centered_tag=True
        )
        handle_bbox = draw.textbbox((0, 0), settings.brand_handle, font=mono_ui)
        hw = handle_bbox[2] - handle_bbox[0]
        draw.text(
            ((TARGET_WIDTH - hw) // 2, TARGET_HEIGHT - SAFE_BOTTOM + 8),
            settings.brand_handle,
            font=mono_ui,
            fill=(247, 245, 240, 130),
        )

        quote_font = (
            _load_font(settings.fonts_dir, "InstrumentSerif-Regular.ttf", size=68)
            if len(slide.headline) > 75
            else serif_headline
        )
        headline_lines = wrap_text(draw, slide.headline, quote_font, CONTENT_WIDTH - 60)
        h_height = _measure_multiline_height(draw, headline_lines, quote_font, 1.15)
        body_text = slide.body.strip()
        body_lines = wrap_text(draw, body_text, sans_body, CONTENT_WIDTH - 100) if body_text else []
        b_height = _measure_multiline_height(draw, body_lines, sans_body, 1.4) if body_lines else 0

        total_block = h_height + (34 + b_height if b_height else 0)
        avail_center = top_end_y + ((TARGET_HEIGHT - SAFE_BOTTOM - 24 - top_end_y) - total_block) // 2

        sample_bbox = draw.textbbox((0, 0), "Ag", font=quote_font)
        step_h = int(round(max(12, sample_bbox[3] - sample_bbox[1]) * 1.15))
        cy = avail_center
        for line in headline_lines:
            lb = draw.textbbox((0, 0), line, font=quote_font)
            lw = lb[2] - lb[0]
            lx = (TARGET_WIDTH - lw) // 2
            draw.text((lx, cy + 3), line, font=quote_font, fill=(0, 0, 0, 125))
            draw.text((lx, cy), line, font=quote_font, fill=COLOR_TEXT_PRIMARY)
            cy += step_h

        if body_lines:
            sample_b = draw.textbbox((0, 0), "Ag", font=sans_body)
            step_b = int(round(max(12, sample_b[3] - sample_b[1]) * 1.4))
            by = cy + 30
            for line in body_lines:
                lb = draw.textbbox((0, 0), line, font=sans_body)
                lw = lb[2] - lb[0]
                lx = (TARGET_WIDTH - lw) // 2
                draw.text((lx, by), line, font=sans_body, fill=(247, 245, 240, 185))
                by += step_b

    elif mode == "cover":
        top_end_y = _draw_minimal_top_bar(draw, slide.accent_tag, slide_index, total_slides, mono_ui)
        footer_top_y = _draw_bottom_bar(draw, settings.brand_handle, "SWIPE ->", mono_ui)
        headline_lines = wrap_text(draw, slide.headline.replace("*", ""), sans_cover, CONTENT_WIDTH)
        body_lines = wrap_text(draw, slide.body, sans_body, CONTENT_WIDTH - 40) if slide.body.strip() else []
        h_height = _measure_multiline_height(draw, headline_lines, sans_cover, 1.12)
        b_height = _measure_multiline_height(draw, body_lines, sans_body, 1.38) if body_lines else 0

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
        if body_lines:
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
        top_end_y = _draw_minimal_top_bar(draw, slide.accent_tag, slide_index, total_slides, mono_ui)
        cta_label = "SAVE FOR LATER" if slide_index == total_slides else "NEXT ->"
        footer_top_y = _draw_bottom_bar(draw, settings.brand_handle, cta_label, mono_ui)
        headline_lines = wrap_text(draw, slide.headline, sans_slide_h, CONTENT_WIDTH)
        body_lines = wrap_text(draw, slide.body, sans_body, CONTENT_WIDTH - 30) if slide.body.strip() else []
        h_height = _measure_multiline_height(draw, headline_lines, sans_slide_h, 1.16)
        b_height = _measure_multiline_height(draw, body_lines, sans_body, 1.44) if body_lines else 0
        block_h = 100 + h_height + (54 + b_height if b_height else 0)
        available = footer_top_y - top_end_y
        start_y = top_end_y + max(36, (available - block_h) // 2)

        draw.text((SAFE_X, start_y), f"{slide_index:02d}", font=serif_numeral, fill=COLOR_ACCENT)
        next_y = _draw_multiline(
            draw,
            (SAFE_X, start_y + 96),
            headline_lines,
            sans_slide_h,
            COLOR_TEXT_PRIMARY,
            line_height_ratio=1.16,
            shadow=True,
        )
        if body_lines:
            rule_y = next_y + 22
            draw.rounded_rectangle((SAFE_X, rule_y, SAFE_X + 72, rule_y + 3), radius=2, fill=COLOR_ACCENT)
            _draw_multiline(
                draw,
                (SAFE_X, rule_y + 28),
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
