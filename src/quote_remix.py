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
    avoid = (recent_quotes or [])[-100:]
    prompt = (
        f"Write ONE sharp, original or classic quote for Instagram niche: {settings.niche_name}.\n"
        f"Persona: {settings.brand_persona}\n"
        f"Avoid repeating: {avoid}\n\n"
        "Return strict JSON:\n"
        "- is_quote: true\n"
        "- quote: concise, verified famous quote (8-22 words) from stoic, eastern, or modern philosophy / productivity thinkers — never repeat any quote in the avoid list.\n"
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


def _build_free_dark_editorial_bg(dest_path: Path, width: int = 1080, height: int = 1350) -> Path:
    """Generates a sleek dark-matte radial spotlight background locally with zero API cost."""
    import numpy as np

    y, x = np.ogrid[:height, :width]
    cx, cy = width * 0.5, height * 0.38
    dist = np.sqrt(((x - cx) / (width * 0.65)) ** 2 + ((y - cy) / (height * 0.65)) ** 2)
    spot = np.clip(1.0 - dist, 0.0, 1.0) ** 1.8
    rng = np.random.default_rng()
    grain = rng.normal(0.0, 3.2, (height, width, 1))
    base = np.zeros((height, width, 3), dtype=np.float32)
    base[:, :, 0] = 10.0 + spot * 28.0
    base[:, :, 1] = 10.0 + spot * 29.0
    base[:, :, 2] = 12.0 + spot * 34.0
    arr = np.clip(base + grain, 0, 255).astype(np.uint8)
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(arr, mode="RGB").save(dest_path, format="PNG")
    return dest_path


def _fetch_free_pollinations_image(prompt: str, dest_path: Path, width: int = 1080, height: int = 1350) -> Path | None:
    """Generates a real character-styled editorial image for free via Pollinations.ai (FLUX model, no API key)."""
    import urllib.parse

    seed = random.randint(1, 999_999_999)
    encoded = urllib.parse.quote(prompt[:520], safe="")
    url = (
        f"https://image.pollinations.ai/prompt/{encoded}"
        f"?width={width}&height={height}&nologo=true&model=flux&seed={seed}"
    )
    try:
        resp = requests.get(url, headers=_HEADERS, timeout=55)
        ctype = (resp.headers.get("Content-Type") or "").lower()
        if resp.ok and ctype.startswith("image/") and len(resp.content) > 15_000:
            dest_path.parent.mkdir(parents=True, exist_ok=True)
            dest_path.write_bytes(resp.content)
            return dest_path
        logger.warning("Pollinations returned HTTP %s (%s, %d bytes)", resp.status_code, ctype, len(resp.content))
    except Exception as exc:
        logger.warning("Pollinations image generation failed: %s", exc)
    return None


def _fetch_free_moody_bg(query: str, dest_path: Path) -> Path | None:
    """Fetches a free SFW dark/minimalist photo from Wallhaven (no API key required)."""
    short_q = " ".join(query.split()[:3]) or "dark minimalist"
    for q in (short_q, "dark minimalist statue", "black aesthetic"):
        try:
            resp = requests.get(
                "https://wallhaven.cc/api/v1/search",
                headers=_HEADERS,
                params={"q": q, "categories": "100", "purity": "100", "sorting": "favorites"},
                timeout=10,
            )
            if not resp.ok:
                continue
            items = [it for it in resp.json().get("data", []) if it.get("path")]
            if not items:
                continue
            chosen = random.choice(items[:10])
            img_resp = requests.get(chosen["path"], headers=_HEADERS, timeout=15)
            if img_resp.ok:
                dest_path.parent.mkdir(parents=True, exist_ok=True)
                dest_path.write_bytes(img_resp.content)
                return dest_path
        except Exception as exc:
            logger.debug("Free background lookup failed for '%s': %s", q, exc)
    return None


def generate_character_image(scene_prompt: str, settings: Settings, dest_path: Path) -> Path:
    """
    Tries Gemini image generation first (if billing/quota allows).
    When on the free tier (429 / limit: 0), automatically falls back to a free
    dark minimalist editorial photo or locally rendered dark-matte spotlight canvas
    so posting ALWAYS works at $0/month.
    """
    character_hint = settings.character_prompt or settings.brand_persona
    full_prompt = (
        f"{character_hint}. Scene mood: {scene_prompt}. "
        "Photorealistic editorial portrait photography, moody minimalist aesthetic, dramatic rim lighting, "
        "3:4 vertical portrait framing with clean dark lower breathing room for text overlay. "
        "STRICT: ZERO text, ZERO letters, ZERO captions, ZERO logos, ZERO watermarks."
    )
    if settings.gemini_api_key:
        client = genai.Client(api_key=settings.gemini_api_key)
        models = list(
            dict.fromkeys([settings.gemini_imagen_model, "gemini-2.5-flash-image", "gemini-3.1-flash-image"])
        )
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
                logger.warning("Gemini image model %s skipped (%s); trying next/free fallback.", model_name, str(exc)[:140])

    # Free fallback 1: Real AI character image via Pollinations.ai ($0/month, no API key)
    pollinations_bg = _fetch_free_pollinations_image(full_prompt, dest_path)
    if pollinations_bg is not None:
        return pollinations_bg

    # Free fallback 2: Wallhaven dark minimalist photography (zero API key)
    free_bg = _fetch_free_moody_bg(settings.character_prompt or "dark minimalist", dest_path)
    if free_bg is not None:
        return free_bg

    # Free fallback 3: Always-succeeds dark-matte radial spotlight canvas
    return _build_free_dark_editorial_bg(dest_path)


def render_quote_overlay_slide(
    bg_image_path: Path,
    quote: str,
    credit: str,
    handle: str,
    settings: Settings,
    out_path: Path,
) -> Path:
    """Grades the generated character image to 1080x1350 with museum-grade editorial typography."""
    graded_path = out_path.parent / f"{out_path.stem}_graded.png"
    preset = random.choice(["monochrome_noir", "matte_storybook", "cinematic_warm"])
    grade_image(
        source=bg_image_path,
        luts_dir=settings.luts_dir,
        lut_filename=settings.lut_filename,
        desaturation_factor=0.78 if preset == "cinematic_warm" else settings.desaturation_factor,
        vignette_strength=0.34,
        grain_intensity=0.022,
        output_path=graded_path,
        color_preset=preset,
    )
    with Image.open(graded_path) as base:
        canvas = base.convert("RGBA")

    w, h = canvas.size

    # Soft dual cinematic scrim: gentle top depth + smooth bottom readability fade
    overlay = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    od = ImageDraw.Draw(overlay)
    top_end = int(h * 0.16)
    for y in range(0, top_end):
        r = 1.0 - (y / max(1, top_end))
        od.line([(0, y), (w, y)], fill=(0, 0, 0, int(90 * (r ** 1.6))))
    grad_start = int(h * 0.40)
    for y in range(grad_start, h):
        ratio = (y - grad_start) / max(1, h - grad_start)
        alpha = int(228 * (ratio ** 1.45))
        od.line([(0, y), (w, y)], fill=(6, 6, 8, alpha))
    canvas = Image.alpha_composite(canvas, overlay)
    draw = ImageDraw.Draw(canvas)

    # Subtle micro-eyebrow at top (tracked minimal editorial feel)
    mono_path = settings.fonts_dir / "JetBrainsMono.ttf"
    eye_font = ImageFont.truetype(str(mono_path), 19) if mono_path.exists() else ImageFont.load_default()
    tag_src = (settings.display_name or handle.strip().lstrip("@").split(".")[0] or "NOTES").upper()
    eyebrow = f"{' '.join(tag_src)}   ·   P H I L O S O P H Y"
    eb = draw.textbbox((0, 0), eyebrow, font=eye_font)
    draw.text(((w - (eb[2] - eb[0])) / 2, 58), eyebrow, font=eye_font, fill=(220, 222, 226, 155))

    margin_x = 104
    max_w = w - margin_x * 2
    q_text = quote.strip().strip('"').strip("“”")

    # Editorial serif pairing (Cormorant Garamond Italic / Instrument Serif)
    wc = len(q_text.split())
    use_italic = (wc <= 20) and (settings.fonts_dir / "CormorantGaramond-Italic.ttf").exists()
    font_size = (64 if wc <= 12 else 54) if use_italic else (58 if wc <= 12 else (50 if wc <= 22 else 43))
    font_path = settings.fonts_dir / ("CormorantGaramond-Italic.ttf" if use_italic else "InstrumentSerif-Regular.ttf")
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

    # Opening decorative hairline + soft quote glyph
    line_h = int(font_size * 1.28)
    block_h = len(lines) * line_h
    credit_clean = credit.strip().lstrip("—-– ")
    credit_h = 74 if credit_clean else 22
    bottom_pad = 132
    start_y = h - bottom_pad - credit_h - block_h

    # Delicate horizontal accent line above quote
    rule_w = 56
    rule_y = start_y - 36
    draw.line([((w - rule_w) / 2, rule_y), ((w + rule_w) / 2, rule_y)], fill=(230, 232, 236, 130), width=1)

    for line in lines:
        bb = draw.textbbox((0, 0), line, font=q_font)
        lw = bb[2] - bb[0]
        lx = (w - lw) / 2
        # Soft drop shadow for legibility
        draw.text((lx, start_y + 2), line, font=q_font, fill=(0, 0, 0, 145))
        draw.text((lx, start_y), line, font=q_font, fill=(246, 245, 242, 255))
        start_y += line_h

    # Author credit (ONLY when explicitly provided — tracked minimalist small caps)
    if credit_clean:
        c_font = ImageFont.truetype(str(mono_path), 22) if mono_path.exists() else ImageFont.load_default()
        c_label = " ".join(credit_clean.upper())
        c_text = f"—  {c_label}"
        cb = draw.textbbox((0, 0), c_text, font=c_font)
        draw.text(((w - (cb[2] - cb[0])) / 2, start_y + 26), c_text, font=c_font, fill=(208, 210, 215, 220))

    # Minimal tracked handle at bottom
    h_font = ImageFont.truetype(str(mono_path), 20) if mono_path.exists() else ImageFont.load_default()
    h_label = handle if handle.startswith("@") else f"@{handle}"
    hb = draw.textbbox((0, 0), h_label, font=h_font)
    draw.text(((w - (hb[2] - hb[0])) / 2, h - 66), h_label, font=h_font, fill=(175, 178, 184, 165))

    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.convert("RGB").save(out_path, format="PNG")
    return out_path
