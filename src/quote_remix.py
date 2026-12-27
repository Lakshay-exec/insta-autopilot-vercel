"""Generic Pinterest RSS quote extractor & character-styled Gemini visual remixer."""

from __future__ import annotations

import logging
import random
import re
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

import requests
from google import genai
from google.genai import types
from PIL import Image, ImageDraw, ImageFont
from pydantic import BaseModel

from src.color_grade import grade_image
from src.config import Settings
from src.image_sourcing import normalize_pinterest_rss_url

logger = logging.getLogger(__name__)

_IMG_SRC_RE = re.compile(r'<img[^>]+src="([^"]+)"', re.IGNORECASE)
_HEADERS = {"User-Agent": "Mozilla/5.0 (compatible; insta-autopilot-vercel/2.0)"}


class ExtractedQuote(BaseModel):
    is_quote: bool = True
    quote: str = ""
    credit: str = ""
    scene_prompt: str = ""
    caption: str = ""
    hashtags: list[str] = []


def _upgrade_pin_url(url: str) -> str:
    return re.sub(r"/\d+x/", "/736x/", url)


def fetch_pinterest_quote_pins(
    board_urls: list[str],
    seen_ids: set[str] | None = None,
    limit: int = 20,
) -> list[dict[str, str]]:
    """Fetches unseen pins (id, title, image_url) from one or more Pinterest board RSS feeds."""
    seen = seen_ids or set()
    pins: list[dict[str, str]] = []
    for raw_url in board_urls:
        try:
            rss_url = normalize_pinterest_rss_url(raw_url)
            resp = requests.get(rss_url, headers=_HEADERS, timeout=15)
            if not resp.ok:
                continue
            root = ET.fromstring(resp.text)
            for item in root.findall("./channel/item")[:limit]:
                guid = (item.findtext("guid") or item.findtext("link") or "").strip()
                if not guid or guid in seen:
                    continue
                title = (item.findtext("title") or "").strip()
                desc = (item.findtext("description") or "").strip()
                m = _IMG_SRC_RE.search(desc)
                img_url = _upgrade_pin_url(m.group(1)) if m else ""
                if img_url:
                    pins.append({"id": guid, "title": title, "description": desc[:400], "image_url": img_url})
        except Exception as exc:
            logger.warning("Pinterest RSS fetch failed for %s: %s", raw_url, exc)
    random.shuffle(pins)
    return pins


def extract_quote_from_pin(
    pin: dict[str, str],
    settings: Settings,
) -> ExtractedQuote | None:
    """Uses Gemini Vision to read the exact quote + optional author credit from a Pinterest pin."""
    if not settings.gemini_api_key:
        return None
    try:
        img_resp = requests.get(pin["image_url"], headers=_HEADERS, timeout=20)
        img_resp.raise_for_status()
        img_bytes = img_resp.content
    except Exception as exc:
        logger.warning("Could not download pin image: %s", exc)
        return None

    character_hint = settings.character_prompt or settings.brand_persona
    prompt = (
        "Inspect this Pinterest image carefully.\n"
        f"Context title: {pin.get('title', '')}\n"
        f"Niche: {settings.niche_name}\n"
        f"Character/Visual Style for NEW image: {character_hint}\n\n"
        "Return strict JSON:\n"
        "- is_quote: true if the image contains a meaningful quote/lesson/thought, else false.\n"
        "- quote: copy the EXACT quote text verbatim (clean punctuation, no usernames/watermarks).\n"
        "- credit: the author/speaker name ONLY if explicitly shown on the image or title (e.g. 'Marcus Aurelius'). "
        "If NO author/credit is given, return an EMPTY string ''. NEVER guess or invent an author.\n"
        "- scene_prompt: describe a brand-new, moody, cinematic editorial scene matching this quote's emotion, "
        f"featuring: {character_hint}. NO text, NO letters, NO watermark in the scene.\n"
        "- caption: 1-2 short authentic sentences expanding on the quote for Instagram.\n"
        "- hashtags: 5 relevant lowercase hashtags starting with #."
    )
    client = genai.Client(api_key=settings.gemini_api_key)
    for model_name in ("gemini-3.1-flash-lite", "gemini-2.5-flash", settings.gemini_model):
        try:
            resp = client.models.generate_content(
                model=model_name,
                contents=[
                    types.Part.from_bytes(data=img_bytes, mime_type="image/jpeg"),
                    prompt,
                ],
                config=types.GenerateContentConfig(
                    response_mime_type="application/json",
                    response_schema=ExtractedQuote,
                    temperature=0.3,
                ),
            )
            extracted = ExtractedQuote.model_validate_json(resp.text)
            if extracted.is_quote and extracted.quote.strip():
                return extracted
            return None
        except Exception as exc:
            logger.warning("Quote extract failed on %s: %s", model_name, exc)
    return None


def generate_fresh_quote(settings: Settings, recent_quotes: list[str] | None = None) -> ExtractedQuote:
    """Fallback when no Pinterest quote boards are configured yet (or all pins are seen)."""
    character_hint = settings.character_prompt or settings.brand_persona
    avoid = (recent_quotes or [])[-20:]
    prompt = (
        f"Write ONE sharp, original or classic quote for Instagram niche: {settings.niche_name}.\n"
        f"Persona: {settings.brand_persona}\n"
        f"Avoid repeating: {avoid}\n\n"
        "Return strict JSON:\n"
        "- is_quote: true\n"
        "- quote: concise, timeless 8-22 word quote.\n"
        "- credit: ONLY if quoting a real verified historical/public thinker (e.g. 'Seneca', 'Epictetus'); "
        "otherwise return '' (empty string).\n"
        f"- scene_prompt: cinematic editorial scene matching the quote featuring: {character_hint}. "
        "NO text, NO letters, NO watermark.\n"
        "- caption: 1-2 short reflective sentences.\n"
        "- hashtags: 5 relevant lowercase hashtags starting with #."
    )
    client = genai.Client(api_key=settings.gemini_api_key)
    for model_name in ("gemini-3.1-flash-lite", "gemini-2.5-flash", settings.gemini_model):
        try:
            resp = client.models.generate_content(
                model=model_name,
                contents=prompt,
                config=types.GenerateContentConfig(
                    response_mime_type="application/json",
                    response_schema=ExtractedQuote,
                    temperature=0.85,
                ),
            )
            return ExtractedQuote.model_validate_json(resp.text)
        except Exception as exc:
            logger.warning("Fresh quote generation failed on %s: %s", model_name, exc)
    raise RuntimeError("Could not generate quote with Gemini.")


def generate_character_image(scene_prompt: str, settings: Settings, dest_path: Path) -> Path:
    """Generates a brand-new editorial character image via Gemini image model."""
    character_hint = settings.character_prompt or settings.brand_persona
    full_prompt = (
        f"{scene_prompt}. {character_hint}. "
        "Photorealistic editorial photography, moody minimalist aesthetic, dramatic natural light, "
        "3:4 vertical portrait framing with clean dark upper/lower breathing room for text overlay. "
        "STRICT: ZERO text, ZERO letters, ZERO captions, ZERO logos, ZERO watermarks."
    )
    client = genai.Client(api_key=settings.gemini_api_key)
    models = list(
        dict.fromkeys([settings.gemini_imagen_model, "gemini-2.5-flash-image", "gemini-3.1-flash-image"])
    )
    last_err: Exception | None = None
    for model_name in models:
        try:
            resp = client.models.generate_content(
                model=model_name,
                contents=full_prompt,
                config=types.GenerateContentConfig(
                    response_modalities=["IMAGE"],
                    image_config=types.ImageConfig(aspect_ratio="3:4"),
                ),
            )
            for part in resp.parts or []:
                inline = getattr(part, "inline_data", None)
                if inline is not None and getattr(inline, "data", None):
                    dest_path.parent.mkdir(parents=True, exist_ok=True)
                    dest_path.write_bytes(inline.data)
                    return dest_path
        except Exception as exc:
            last_err = exc
            logger.warning("Gemini image model %s failed: %s", model_name, exc)
    raise RuntimeError(f"Gemini image generation failed across models: {last_err}")


def render_quote_overlay_slide(
    bg_image_path: Path,
    quote: str,
    credit: str,
    handle: str,
    settings: Settings,
    out_path: Path,
) -> Path:
    """Grades the generated character image to 1080x1350 and overlays the exact quote + optional credit."""
    graded_path = out_path.parent / f"{out_path.stem}_graded.png"
    grade_image(
        source=bg_image_path,
        luts_dir=settings.luts_dir,
        lut_filename=settings.lut_filename,
        desaturation_factor=settings.desaturation_factor,
        vignette_strength=settings.vignette_strength,
        grain_intensity=settings.grain_intensity,
        output_path=graded_path,
        color_preset="cinematic_warm",
    )
    with Image.open(graded_path) as base:
        canvas = base.convert("RGBA")

    w, h = canvas.size
    # Soft bottom readability gradient so white quote text always pops cleanly
    overlay = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    od = ImageDraw.Draw(overlay)
    grad_start = int(h * 0.48)
    for y in range(grad_start, h):
        ratio = (y - grad_start) / max(1, h - grad_start)
        alpha = int(205 * (ratio ** 1.35))
        od.line([(0, y), (w, y)], fill=(0, 0, 0, alpha))
    canvas = Image.alpha_composite(canvas, overlay).convert("RGB")
    draw = ImageDraw.Draw(canvas)

    margin_x = 84
    max_w = w - margin_x * 2
    q_text = quote.strip().strip('"').strip("“”")

    # Adaptive quote typography
    wc = len(q_text.split())
    font_size = 56 if wc <= 12 else (48 if wc <= 22 else 42)
    font_path = settings.fonts_dir / "InstrumentSerif-Regular.ttf"
    if not font_path.exists():
        font_path = settings.fonts_dir / "PlusJakartaSans.ttf"
    q_font = ImageFont.truetype(str(font_path), font_size) if font_path.exists() else ImageFont.load_default()

    # Word wrap
    words = q_text.split()
    lines: list[str] = []
    if words:
        cur = words[0]
        for word in words[1:]:
            test = f"{cur} {word}"
            bb = draw.textbbox((0, 0), test, font=q_font)
            if (bb[2] - bb[0]) <= max_w:
                cur = test
            else:
                lines.append(cur)
                cur = word
        lines.append(cur)

    line_h = int(font_size * 1.24)
    block_h = len(lines) * line_h
    credit_clean = credit.strip().lstrip("—-– ")
    credit_h = 56 if credit_clean else 0
    bottom_pad = 128
    start_y = h - bottom_pad - credit_h - block_h

    for line in lines:
        bb = draw.textbbox((0, 0), line, font=q_font)
        lw = bb[2] - bb[0]
        draw.text(((w - lw) / 2, start_y), line, font=q_font, fill=(255, 255, 255))
        start_y += line_h

    # Show credit ONLY if explicitly provided (leave blank when none is given!)
    if credit_clean:
        meta_path = settings.fonts_dir / "PlusJakartaSans.ttf"
        c_font = ImageFont.truetype(str(meta_path), 30) if meta_path.exists() else ImageFont.load_default()
        c_label = f"— {credit_clean}"
        cb = draw.textbbox((0, 0), c_label, font=c_font)
        draw.text(((w - (cb[2] - cb[0])) / 2, start_y + 18), c_label, font=c_font, fill=(205, 208, 214))

    # Subtle handle watermark at very bottom
    h_path = settings.fonts_dir / "JetBrainsMono.ttf"
    h_font = ImageFont.truetype(str(h_path), 24) if h_path.exists() else ImageFont.load_default()
    h_label = handle if handle.startswith("@") else f"@{handle}"
    hb = draw.textbbox((0, 0), h_label, font=h_font)
    draw.text(((w - (hb[2] - hb[0])) / 2, h - 68), h_label, font=h_font, fill=(140, 144, 150))

    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path, format="PNG")
    return out_path
