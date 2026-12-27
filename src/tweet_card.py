"""Pure-Pillow dark minimalist tweet-card carousel renderer (1080x1350, 4:5)."""

from __future__ import annotations

import io
import logging
from pathlib import Path

import requests
from PIL import Image, ImageDraw, ImageFont

from src.config import Settings

logger = logging.getLogger(__name__)

CANVAS_W = 1080
CANVAS_H = 1350
BG_COLOR = (0, 0, 0)
TEXT_WHITE = (255, 255, 255)
TEXT_MUTED = (113, 118, 123)
VERIFIED_BLUE = (29, 155, 240)
DOT_ACTIVE = (255, 255, 255)
DOT_INACTIVE = (82, 86, 92)


def _load_font(fonts_dir: Path, filename: str, size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    path = fonts_dir / filename
    if path.exists():
        try:
            return ImageFont.truetype(str(path), size=size)
        except Exception:
            pass
    for fallback in ("PlusJakartaSans.ttf", "JetBrainsMono.ttf", "InstrumentSerif-Regular.ttf"):
        fp = fonts_dir / fallback
        if fp.exists():
            try:
                return ImageFont.truetype(str(fp), size=size)
            except Exception:
                pass
    return ImageFont.load_default()


def _make_circular_avatar(size: int, avatar_url: str = "", display_name: str = "Z", fonts_dir: Path | None = None) -> Image.Image:
    """Downloads avatar_url into a circular crop, or renders a sleek dark matte oval/monogram avatar."""
    if avatar_url:
        try:
            resp = requests.get(avatar_url, timeout=15)
            resp.raise_for_status()
            with Image.open(io.BytesIO(resp.content)) as src:
                img = src.convert("RGB")
                w, h = img.size
                side = min(w, h)
                left = (w - side) // 2
                top = (h - side) // 2
                img = img.crop((left, top, left + side, top + side)).resize((size, size), Image.Resampling.LANCZOS)
                mask = Image.new("L", (size, size), 0)
                ImageDraw.Draw(mask).ellipse((0, 0, size - 1, size - 1), fill=255)
                out = Image.new("RGBA", (size, size), (0, 0, 0, 0))
                out.paste(img, (0, 0), mask)
                return out
        except Exception as exc:
            logger.warning("Avatar download failed (%s); using minimalist fallback avatar.", exc)

    # Sleek minimalist dark-matte blank-circle avatar with subtle rim highlight
    scale = 4
    hi = size * scale
    out = Image.new("RGBA", (hi, hi), (0, 0, 0, 0))
    draw = ImageDraw.Draw(out)
    draw.ellipse((0, 0, hi - 1, hi - 1), fill=(26, 26, 28, 255), outline=(68, 68, 72, 255), width=scale * 2)
    initial = (display_name.strip()[:1] or "Z").upper()
    font = _load_font(fonts_dir or Path("assets/fonts"), "PlusJakartaSans.ttf", int(hi * 0.44))
    bbox = draw.textbbox((0, 0), initial, font=font)
    tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
    draw.text(((hi - tw) / 2, (hi - th) / 2 - bbox[1]), initial, font=font, fill=(242, 242, 245, 255))
    return out.resize((size, size), Image.Resampling.LANCZOS)


def _draw_verified_badge(canvas: Image.Image, x: int, y: int, size: int = 44) -> None:
    """Draws a crisp X/Twitter-style blue verified checkmark badge."""
    scale = 4
    hi = size * scale
    badge = Image.new("RGBA", (hi, hi), (0, 0, 0, 0))
    d = ImageDraw.Draw(badge)
    # 8-point scalloped seal approximated via rotated rounded squares / polygon
    cx, cy = hi / 2, hi / 2
    r_outer = hi * 0.48
    r_inner = hi * 0.39
    import math
    pts = []
    for i in range(16):
        ang = (math.pi / 8) * i
        r = r_outer if i % 2 == 0 else r_inner
        pts.append((cx + r * math.cos(ang), cy + r * math.sin(ang)))
    d.polygon(pts, fill=(*VERIFIED_BLUE, 255))
    check = [
        (hi * 0.30, hi * 0.52),
        (hi * 0.44, hi * 0.66),
        (hi * 0.72, hi * 0.36),
    ]
    d.line(check, fill=(255, 255, 255, 255), width=max(2, int(hi * 0.09)), joint="curve")
    small = badge.resize((size, size), Image.Resampling.LANCZOS)
    canvas.paste(small, (x, y), small)


def _wrap_text(draw: ImageDraw.ImageDraw, text: str, font: ImageFont.ImageFont, max_width: int) -> list[str]:
    lines: list[str] = []
    for para in text.splitlines():
        words = para.strip().split()
        if not words:
            if lines:
                lines.append("")
            continue
        cur = words[0]
        for w in words[1:]:
            test = f"{cur} {w}"
            bbox = draw.textbbox((0, 0), test, font=font)
            if (bbox[2] - bbox[0]) <= max_width:
                cur = test
            else:
                lines.append(cur)
                cur = w
        lines.append(cur)
    return lines


def render_tweet_card_slide(
    text: str,
    display_name: str,
    handle: str,
    fonts_dir: Path,
    out_path: Path,
    avatar_url: str = "",
    verified: bool = True,
    slide_index: int = 0,
    slide_count: int = 1,
) -> Path:
    """Renders a single 1080x1350 dark minimalist tweet-card slide matching editorial X-carousel style."""
    canvas = Image.new("RGB", (CANVAS_W, CANVAS_H), BG_COLOR)
    draw = ImageDraw.Draw(canvas)

    margin_x = 92
    max_text_w = CANVAS_W - margin_x * 2
    clean_handle = handle if handle.startswith("@") else f"@{handle}"

    # Header sizing
    avatar_size = 152
    name_font = _load_font(fonts_dir, "PlusJakartaSans.ttf", 52)
    handle_font = _load_font(fonts_dir, "PlusJakartaSans.ttf", 40)

    # Adaptive body font size so short punchy quotes look bold & iconic
    body_text = text.strip()
    word_count = len(body_text.split())
    if word_count <= 10:
        body_size = 86
    elif word_count <= 18:
        body_size = 72
    elif word_count <= 30:
        body_size = 60
    else:
        body_size = 50
    body_font = _load_font(fonts_dir, "PlusJakartaSans.ttf", body_size)
    body_lines = _wrap_text(draw, body_text, body_font, max_text_w)
    line_h = int(body_size * 1.24)
    body_block_h = len(body_lines) * line_h

    header_to_body_gap = 62
    total_h = avatar_size + header_to_body_gap + body_block_h
    start_y = max(180, int((CANVAS_H - total_h) / 2) - 20)

    # Avatar
    avatar = _make_circular_avatar(avatar_size, avatar_url=avatar_url, display_name=display_name, fonts_dir=fonts_dir)
    canvas.paste(avatar, (margin_x, start_y), avatar)

    # Name + verified badge + @handle
    text_x = margin_x + avatar_size + 32
    name_y = start_y + 22
    draw.text((text_x, name_y), display_name, font=name_font, fill=TEXT_WHITE)
    name_bbox = draw.textbbox((text_x, name_y), display_name, font=name_font)
    if verified:
        _draw_verified_badge(canvas, name_bbox[2] + 14, name_y + 6, size=48)
    draw.text((text_x, name_y + 62), clean_handle, font=handle_font, fill=TEXT_MUTED)

    # Body text
    cur_y = start_y + avatar_size + header_to_body_gap
    for line in body_lines:
        draw.text((margin_x, cur_y), line, font=body_font, fill=TEXT_WHITE)
        cur_y += line_h

    # Subtle bottom carousel dots
    if slide_count > 1:
        dot_r = 7
        dot_gap = 26
        total_dots_w = (slide_count - 1) * dot_gap
        dx0 = (CANVAS_W - total_dots_w) // 2
        dy = CANVAS_H - 92
        for i in range(slide_count):
            cx = dx0 + i * dot_gap
            color = DOT_ACTIVE if i == slide_index else DOT_INACTIVE
            draw.ellipse((cx - dot_r, dy - dot_r, cx + dot_r, dy + dot_r), fill=color)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path, format="PNG")
    return out_path


def render_tweet_carousel(
    slides: list[str],
    display_name: str,
    handle: str,
    settings: Settings,
    output_dir: Path,
    avatar_url: str = "",
) -> list[Path]:
    """Renders a list of slide texts into 1080x1350 dark tweet-card PNGs."""
    output_dir.mkdir(parents=True, exist_ok=True)
    total = len(slides)
    paths: list[Path] = []
    for idx, line in enumerate(slides):
        out_p = output_dir / f"tweet_slide_{idx + 1:02d}.png"
        render_tweet_card_slide(
            text=line,
            display_name=display_name,
            handle=handle,
            fonts_dir=settings.fonts_dir,
            out_path=out_p,
            avatar_url=avatar_url,
            verified=True,
            slide_index=idx,
            slide_count=total,
        )
        paths.append(out_p)
    return paths
