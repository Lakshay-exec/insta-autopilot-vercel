"""Background visual sourcing via Pexels, Unsplash, Gemini Imagen, or dry-run fallback."""

from __future__ import annotations

import io
import logging
import random
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable
from urllib.parse import urlparse

import feedparser
import numpy as np
import requests
from google import genai
from google.genai import types
from PIL import Image, ImageDraw
from pydantic import BaseModel, Field

from src.config import Settings

logger = logging.getLogger(__name__)


@dataclass
class SourcedImage:
    """Metadata for a sourced raw background visual before color grading."""

    path: Path
    provider: str
    source_id: str
    is_ai_generated: bool = False


def compute_image_dhash(img: Image.Image) -> str:
    """Computes a 64-bit perceptual difference hash (16-char hex) for duplicate/ban detection."""
    gray = img.convert("L").resize((9, 8), Image.Resampling.LANCZOS)
    arr = np.asarray(gray, dtype=np.int16)
    bits = (arr[:, 1:] > arr[:, :-1]).flatten()
    val = 0
    for b in bits:
        val = (val << 1) | int(bool(b))
    return f"{val:016x}"


def is_dhash_banned(
    image_source: bytes | Path | Image.Image,
    banned_hashes: set[str] | None,
    max_distance: int = 8,
) -> bool:
    """Returns True if the image visually matches any banned perceptual hash."""
    if not banned_hashes:
        return False
    try:
        if isinstance(image_source, Image.Image):
            cand_hex = compute_image_dhash(image_source)
        elif isinstance(image_source, Path):
            with Image.open(image_source) as im:
                cand_hex = compute_image_dhash(im)
        else:
            with Image.open(io.BytesIO(image_source)) as im:
                cand_hex = compute_image_dhash(im)
        cand_int = int(cand_hex, 16)
        for bh in banned_hashes:
            try:
                if (cand_int ^ int(bh, 16)).bit_count() <= max_distance:
                    return True
            except ValueError:
                continue
    except Exception:
        return False
    return False


def _download_image(url: str, dest_path: Path) -> Path:
    resp = requests.get(url, timeout=25)
    resp.raise_for_status()
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    dest_path.write_bytes(resp.content)
    return dest_path


def _fetch_pexels(
    query: str,
    api_key: str,
    dest_path: Path,
    exclude_ids: set[str],
) -> SourcedImage | None:
    if not api_key:
        return None
    resp = requests.get(
        "https://api.pexels.com/v1/search",
        headers={"Authorization": api_key},
        params={"query": query, "orientation": "portrait", "per_page": 8},
        timeout=20,
    )
    resp.raise_for_status()
    for photo in resp.json().get("photos", []):
        pid = f"pexels:{photo.get('id')}"
        if pid in exclude_ids:
            continue
        src = photo.get("src", {})
        img_url = src.get("large2x") or src.get("original") or src.get("large")
        if img_url:
            _download_image(img_url, dest_path)
            return SourcedImage(path=dest_path, provider="pexels", source_id=pid, is_ai_generated=False)
    return None


def _fetch_unsplash(
    query: str,
    access_key: str,
    dest_path: Path,
    exclude_ids: set[str],
) -> SourcedImage | None:
    if not access_key:
        return None
    resp = requests.get(
        "https://api.unsplash.com/search/photos",
        headers={"Authorization": f"Client-ID {access_key}"},
        params={"query": query, "orientation": "portrait", "per_page": 8},
        timeout=20,
    )
    resp.raise_for_status()
    for photo in resp.json().get("results", []):
        pid = f"unsplash:{photo.get('id')}"
        if pid in exclude_ids:
            continue
        urls = photo.get("urls", {})
        img_url = urls.get("regular") or urls.get("full")
        if img_url:
            _download_image(img_url, dest_path)
            return SourcedImage(path=dest_path, provider="unsplash", source_id=pid, is_ai_generated=False)
    return None


def _generate_gemini_imagen(
    prompt: str,
    api_key: str,
    model_name: str,
    dest_path: Path,
) -> SourcedImage | None:
    if not api_key:
        return None
    client = genai.Client(api_key=api_key)
    styled_prompt = (
        f"{prompt}. Editorial gaming photography, moody atmospheric lighting, "
        "no text, no watermark, no typography, high resolution."
    )
    response = client.models.generate_content(
        model=model_name,
        contents=styled_prompt,
        config=types.GenerateContentConfig(
            response_modalities=["IMAGE"],
            image_config=types.ImageConfig(aspect_ratio="3:4"),
        ),
    )
    for part in response.parts or []:
        if getattr(part, "inline_data", None):
            dest_path.parent.mkdir(parents=True, exist_ok=True)
            img = part.as_image()
            img.save(str(dest_path))
            return SourcedImage(
                path=dest_path,
                provider="gemini_image",
                source_id=f"gemini:{dest_path.stem}",
                is_ai_generated=True,
            )
    return None


class _ImagePick(BaseModel):
    selected_index: int = Field(ge=0)
    rejected_indices: list[int] = Field(default_factory=list)
    all_rejected: bool = False
    reason: str = ""


class _OrientationFix(BaseModel):
    rotation_cw_degrees: Literal[0, 90, 180, 270] = 0
    reason: str = ""


def _auto_orient_image_with_gemini(image_path: Path, api_key: str) -> None:
    """Detects sideways/upside-down images via Gemini Vision and rotates them upright."""
    if not api_key or not image_path.exists():
        return
    try:
        with Image.open(image_path) as im:
            thumb = im.convert("RGB")
            thumb.thumbnail((512, 512))
            buf = io.BytesIO()
            thumb.save(buf, format="JPEG", quality=85)
            thumb_bytes = buf.getvalue()

        client = genai.Client(api_key=api_key)
        resp = client.models.generate_content(
            model="gemini-3.5-flash-lite",
            contents=[
                (
                    "Inspect this image's orientation. Look at people's heads/bodies, gravity, "
                    "horizon, buildings, and any text. Is it upright or rotated sideways/upside down?\n"
                    "Return rotation_cw_degrees:\n"
                    "- 0 if already upright\n"
                    "- 90 if rotating 90 degrees CLOCKWISE makes it upright (currently tilted left)\n"
                    "- 180 if upside down\n"
                    "- 270 if rotating 270 degrees CLOCKWISE (90 counter-clockwise) makes it upright (currently tilted right)"
                ),
                types.Part.from_bytes(data=thumb_bytes, mime_type="image/jpeg"),
            ],
            config=types.GenerateContentConfig(
                response_mime_type="application/json",
                response_schema=_OrientationFix,
                temperature=0.0,
            ),
        )
        fix = _OrientationFix.model_validate_json(resp.text)
        if fix.rotation_cw_degrees in (90, 180, 270):
            with Image.open(image_path) as orig:
                rotated = orig.convert("RGB").rotate(-fix.rotation_cw_degrees, expand=True)
                rotated.save(image_path, format="PNG")
            logger.info(
                "Auto-rotated %s by %d deg CW (%s).",
                image_path.name,
                fix.rotation_cw_degrees,
                fix.reason[:80],
            )
    except Exception as exc:
        logger.debug("Auto-orient check skipped (%s).", exc)


def _pick_best_candidate_with_gemini(
    candidates: list[dict],
    slide_context: str,
    api_key: str,
    model_name: str,
    rejection_lessons: list[str] | None = None,
) -> int | None:
    """Uses Gemini multimodal vision to select a clean upright candidate image, or returns None if all fail quality."""
    if not api_key or not candidates:
        return 0 if candidates else None

    lessons_note = ""
    if rejection_lessons:
        lessons_note = (
            "\n4. USER FEEDBACK TO STRICTLY AVOID:\n"
            + "\n".join(f"   - {l}" for l in rejection_lessons[-8:])
            + "\n"
        )

    parts: list[types.Part | str] = [
        (
            f"You are an Instagram creative director. Inspect candidates (0 to {len(candidates) - 1}) "
            f"for this slide text and mood:\n\"{slide_context}\"\n\n"
            "STRICT QUALITY & ORIENTATION RULES:\n"
            "1. REJECT (put in rejected_indices) ANY image that is rotated 90 degrees sideways "
            "(e.g. vertical horizon, person/character lying sideways, sideways buildings/sky).\n"
            "2. REJECT ANY random anime/2D fan art, rough sketches, chibi drawings, cosplay selfies, "
            "watermarks, social media logos (Instagram/TikTok icons), phone/laptop screen photos, UI bars, or meme text.\n"
            "3. STRICTLY PREFER ultra-cinematic AAA 3D game key art, atmospheric photorealistic environments, "
            "dramatic movie-grade lighting, and clean negative space."
            f"{lessons_note}\n"
            "4. If EVERY candidate violates rules 1 or 2, set all_rejected=true.\n"
            "Return JSON with selected_index, rejected_indices, all_rejected, and reason."
        )
    ]
    loaded_indices: list[int] = []
    for idx, item in enumerate(candidates):
        thumb_bytes = item.get("_thumb_bytes")
        if thumb_bytes:
            parts.append(f"Candidate {len(loaded_indices)}:")
            parts.append(types.Part.from_bytes(data=thumb_bytes, mime_type="image/jpeg"))
            loaded_indices.append(idx)
            continue
        thumb_url = (item.get("thumbs") or {}).get("large") or (item.get("thumbs") or {}).get("small")
        if not thumb_url:
            continue
        try:
            t_resp = requests.get(thumb_url, timeout=6)
            if t_resp.ok and t_resp.content:
                parts.append(f"Candidate {len(loaded_indices)}:")
                parts.append(types.Part.from_bytes(data=t_resp.content, mime_type="image/jpeg"))
                loaded_indices.append(idx)
        except Exception:
            continue

    if not loaded_indices:
        return None

    try:
        client = genai.Client(api_key=api_key)
        # Use high-RPM flash-lite for fast per-slide vision filtering without 429s
        vision_model = "gemini-3.5-flash-lite"
        resp = client.models.generate_content(
            model=vision_model,
            contents=parts,
            config=types.GenerateContentConfig(
                response_mime_type="application/json",
                response_schema=_ImagePick,
                temperature=0.1,
            ),
        )
        pick = _ImagePick.model_validate_json(resp.text)
        if pick.all_rejected and len(pick.rejected_indices) >= len(loaded_indices):
            logger.info("Gemini Vision rejected all %d candidates (%s).", len(loaded_indices), pick.reason[:80])
            return None
        if (
            0 <= pick.selected_index < len(loaded_indices)
            and pick.selected_index not in set(pick.rejected_indices)
        ):
            chosen = loaded_indices[pick.selected_index]
            logger.info("Gemini Vision selected candidate %d (%s).", chosen, pick.reason[:100])
            return chosen
        for pos, orig_idx in enumerate(loaded_indices):
            if pos not in set(pick.rejected_indices):
                return orig_idx
    except Exception as exc:
        logger.debug("Gemini Vision image pick skipped (%s); using top candidate.", exc)
    return loaded_indices[0]


def _fetch_wallhaven_gaming(
    query: str,
    dest_path: Path,
    exclude_ids: set[str],
    gemini_api_key: str = "",
    gemini_model: str = "gemini-3.5-flash-lite",
    banned_hashes: set[str] | None = None,
) -> SourcedImage | None:
    """
    Fetches clean SFW high-res PC/console game artwork from Wallhaven and uses
    Gemini Vision to pick the best candidate matching the slide's text & framing.
    """
    visual_query = query.split("|", 1)[-1].strip()
    short_query = " ".join(visual_query.split()[:3]) or "valorant"
    game_queries = [
        short_query,
        "valorant",
        "elden ring",
        "cyberpunk 2077",
        "ghost of tsushima",
        "red dead redemption 2",
        "god of war",
        "counter strike",
        "sekiro",
    ]
    for idx_q, q in enumerate(game_queries):
        try:
            resp = requests.get(
                "https://wallhaven.cc/api/v1/search",
                headers={"User-Agent": "insta-autopilot-vercel/1.0"},
                params={
                    "q": q,
                    "categories": "110",
                    "purity": "100",
                    "sorting": "relevance" if idx_q == 0 else "favorites",
                },
                timeout=10,
            )
            if not resp.ok:
                continue
            raw_items = [
                item
                for item in resp.json().get("data", [])
                if f"wallhaven:{item.get('id')}" not in exclude_ids and item.get("path")
            ]
            if not raw_items:
                continue

            pool = raw_items[:6]
            best_idx = _pick_best_candidate_with_gemini(
                candidates=pool,
                slide_context=query,
                api_key=gemini_api_key,
                model_name=gemini_model,
            )
            if best_idx is None:
                best_idx = 0
            ordered = [pool[best_idx]] + [p for i, p in enumerate(pool) if i != best_idx]
            for item in ordered:
                wid = f"wallhaven:{item.get('id')}"
                try:
                    _download_image(item["path"], dest_path)
                    if is_dhash_banned(dest_path, banned_hashes):
                        dest_path.unlink(missing_ok=True)
                        continue
                    return SourcedImage(path=dest_path, provider="wallhaven", source_id=wid, is_ai_generated=False)
                except Exception:
                    continue
        except Exception:
            continue
    return None


def _fetch_freetogame_pc(
    dest_path: Path,
    exclude_ids: set[str],
) -> SourcedImage | None:
    """Fetches real PC game artwork from the public FreeToGame API (no key required)."""
    try:
        resp = requests.get(
            "https://www.freetogame.com/api/games",
            headers={"User-Agent": "insta-autopilot-vercel/1.0"},
            params={"platform": "pc", "category": "shooter"},
            timeout=10,
        )
        if not resp.ok:
            return None
        for game in resp.json():
            gid = f"freetogame:{game.get('id')}"
            if gid in exclude_ids:
                continue
            thumb = game.get("thumbnail")
            if not thumb:
                continue
            _download_image(thumb, dest_path)
            return SourcedImage(path=dest_path, provider="freetogame", source_id=gid, is_ai_generated=False)
    except Exception:
        return None
    return None


def create_procedural_studio_backdrop(dest_path: Path, seed: int = 42) -> SourcedImage:
    """Generates a moody editorial lighting gradient backdrop for offline dry-runs."""
    width, height = 1080, 1350
    y = np.linspace(0.0, 1.0, height, dtype=np.float32)[:, None]
    x = np.linspace(0.0, 1.0, width, dtype=np.float32)[None, :]

    rng = np.random.default_rng(seed)
    cx = 0.38 + rng.uniform(-0.1, 0.24)
    cy = 0.30 + rng.uniform(-0.08, 0.14)
    glow = np.exp(-(((x - cx) ** 2) / 0.18 + ((y - cy) ** 2) / 0.24))

    r = 26 + 98 * glow + 16 * (1.0 - y)
    g = 32 + 76 * glow + 14 * (1.0 - y)
    b = 42 + 54 * glow + 20 * y

    rgb = np.stack([r, g, b], axis=-1).clip(0, 255).astype(np.uint8)
    img = Image.fromarray(rgb, mode="RGB")
    draw = ImageDraw.Draw(img, "RGBA")
    draw.ellipse(
        (int(width * 0.18), int(height * 0.14), int(width * 0.84), int(height * 0.62)),
        outline=(230, 195, 130, 28),
        width=2,
    )

    dest_path.parent.mkdir(parents=True, exist_ok=True)
    img.save(dest_path, format="PNG")
    return SourcedImage(
        path=dest_path,
        provider="procedural_dry_run",
        source_id=f"procedural:{seed}",
        is_ai_generated=False,
    )


def _fetch_openverse_internet(
    query: str,
    dest_path: Path,
    exclude_ids: set[str],
) -> SourcedImage | None:
    """Fetches clean, high-resolution images from the public Openverse internet index (no key needed)."""
    resp = requests.get(
        "https://api.openverse.org/v1/images/",
        headers={"User-Agent": "insta-autopilot-vercel/1.0"},
        params={"q": query, "page_size": 10},
        timeout=15,
    )
    if not resp.ok:
        return None
    for item in resp.json().get("results", []):
        oid = f"openverse:{item.get('id')}"
        if oid in exclude_ids:
            continue
        width = int(item.get("width") or 0)
        height = int(item.get("height") or 0)
        img_url = item.get("url")
        if not img_url or (width and width < 700) or (height and height < 700):
            continue
        try:
            img_resp = requests.get(img_url, timeout=20, headers={"User-Agent": "insta-autopilot-vercel/1.0"})
            if not img_resp.ok or "image/" not in (img_resp.headers.get("content-type") or "").lower():
                continue
            dest_path.parent.mkdir(parents=True, exist_ok=True)
            dest_path.write_bytes(img_resp.content)
            return SourcedImage(path=dest_path, provider="openverse", source_id=oid, is_ai_generated=False)
        except Exception:
            continue
    return None


def _fetch_reddit_gaming_visual(
    query: str,
    dest_path: Path,
    exclude_ids: set[str],
) -> SourcedImage | None:
    """Fetches high-res PC/console gaming screenshots & setups from public Reddit JSON."""
    subreddits = ("VirtualPhotographers", "gamingwallpapers", "battlestations", "VALORANT")
    headers = {"User-Agent": "insta-autopilot-vercel/1.0"}
    for sub in subreddits:
        try:
            resp = requests.get(
                f"https://www.reddit.com/r/{sub}/search.json",
                headers=headers,
                params={"q": query, "restrict_sr": "on", "sort": "top", "t": "month", "limit": 8},
                timeout=12,
            )
            if not resp.ok:
                continue
            for child in resp.json().get("data", {}).get("children", []):
                post = child.get("data", {})
                if post.get("over_18") or post.get("is_video"):
                    continue
                pid = f"reddit:{post.get('id')}"
                if pid in exclude_ids:
                    continue
                img_url = str(post.get("url_overridden_by_dest") or post.get("url") or "")
                if not any(img_url.lower().endswith(ext) for ext in (".jpg", ".jpeg", ".png")):
                    continue
                _download_image(img_url, dest_path)
                return SourcedImage(path=dest_path, provider=f"reddit:r/{sub}", source_id=pid, is_ai_generated=False)
        except Exception:
            continue
    return None


def normalize_pinterest_rss_url(board_url: str) -> str:
    """Converts any Pinterest board URL (including pin.it short links) into its .rss feed URL."""
    cleaned = board_url.strip()
    if not cleaned:
        return ""
    if "pin.it/" in cleaned:
        try:
            res = requests.get(cleaned, allow_redirects=True, headers={"User-Agent": "Mozilla/5.0"}, timeout=10)
            cleaned = res.url
        except Exception:
            pass
    cleaned = cleaned.split("?")[0].rstrip("/")
    if not cleaned:
        return ""
    if cleaned.endswith(".rss"):
        return cleaned
    return f"{cleaned}.rss"


def _extract_pinterest_image_urls(entry: dict) -> list[str]:
    """Extracts pin image URLs from RSS entry and prefers full-res /originals/."""
    raw_urls: list[str] = []
    for media in entry.get("media_content", []) or []:
        if media.get("url"):
            raw_urls.append(str(media["url"]))
    summary = str(entry.get("summary") or entry.get("description") or "")
    raw_urls.extend(re.findall(r'<img[^>]+src=["\']([^"\']+)["\']', summary))

    upgraded: list[str] = []
    for url in raw_urls:
        if "pinimg.com/" in url:
            hi_res = re.sub(r"/(?:\d+x|236x|474x|564x|736x)/", "/originals/", url)
            if hi_res not in upgraded:
                upgraded.append(hi_res)
            med_res = re.sub(r"/(?:\d+x|236x|474x|564x)/", "/736x/", url)
            if med_res not in upgraded:
                upgraded.append(med_res)
        if url not in upgraded:
            upgraded.append(url)
    return upgraded


def _fetch_pinterest_board_rss(
    board_urls: list[str],
    slide_context: str,
    dest_path: Path,
    exclude_ids: set[str],
    gemini_api_key: str = "",
    gemini_model: str = "gemini-3.8-flash",
    allow_recycle: bool = False,
    current_batch_ids: set[str] | None = None,
    cached_pins: list[dict] | None = None,
    rejection_lessons: list[str] | None = None,
    banned_ids: set[str] | None = None,
    banned_hashes: set[str] | None = None,
) -> SourcedImage | None:
    """Fetches curated pins from public Pinterest board .rss feeds with Gemini Vision selection."""
    if not board_urls:
        return None

    all_pins: list[dict] = list(cached_pins) if cached_pins is not None else []
    if cached_pins is None:
        for board_url in board_urls:
            rss_url = normalize_pinterest_rss_url(board_url)
            if not rss_url:
                continue
            try:
                resp = requests.get(
                    rss_url,
                    headers={"User-Agent": "insta-autopilot-vercel/1.0"},
                    timeout=12,
                )
                if not resp.ok:
                    continue
                parsed = feedparser.parse(resp.content)
                for entry in parsed.entries[:50]:
                    pin_id = f"pinterest:{entry.get('id') or entry.get('link') or ''}"
                    if not pin_id:
                        continue
                    urls = _extract_pinterest_image_urls(entry)
                    if not urls:
                        continue
                    all_pins.append(
                        {
                            "id": pin_id,
                            "urls": urls,
                            "thumbs": {"large": urls[-1]},
                        }
                    )
            except Exception as exc:
                logger.warning("Pinterest RSS fetch failed for '%s': %s", rss_url, exc)

    if not all_pins:
        return None

    banned = banned_ids or set()
    batch_used = current_batch_ids or set()
    candidates = [
        p for p in all_pins
        if p["id"] not in exclude_ids and p["id"] not in batch_used and p["id"] not in banned
    ]
    if not candidates and allow_recycle:
        candidates = [
            p for p in all_pins if p["id"] not in batch_used and p["id"] not in banned
        ] or [p for p in all_pins if p["id"] not in banned]
        random.shuffle(candidates)

    if not candidates:
        return None

    # Filter for portrait/square orientation so landscape 16:9 images are not cropped awkwardly
    portrait_candidates: list[dict] = []
    fallback_candidates: list[dict] = []
    for cand in candidates:
        thumb_url = (cand.get("thumbs") or {}).get("large") or ""
        if thumb_url:
            try:
                t_resp = requests.get(thumb_url, timeout=6)
                if t_resp.ok and t_resp.content:
                    with Image.open(io.BytesIO(t_resp.content)) as im:
                        w, h = im.size
                    cand["_thumb_bytes"] = t_resp.content
                    if h >= w * 0.85:
                        portrait_candidates.append(cand)
                    else:
                        fallback_candidates.append(cand)
                    continue
            except Exception:
                pass
        fallback_candidates.append(cand)

    chosen_pool = portrait_candidates if portrait_candidates else fallback_candidates
    ordered: list[dict] = []
    for offset in range(0, min(len(chosen_pool), 15), 5):
        pool = chosen_pool[offset : offset + 5]
        best_idx = _pick_best_candidate_with_gemini(
            candidates=pool,
            slide_context=slide_context,
            api_key=gemini_api_key,
            model_name=gemini_model,
            rejection_lessons=rejection_lessons,
        )
        if best_idx is not None:
            ordered = [pool[best_idx]] + [p for i, p in enumerate(pool) if i != best_idx]
            break
    if not ordered:
        ordered = chosen_pool[:5]
    for cand in ordered:
        for img_url in cand["urls"]:
            try:
                _download_image(img_url, dest_path)
                return SourcedImage(
                    path=dest_path,
                    provider="pinterest_rss",
                    source_id=cand["id"],
                    is_ai_generated=False,
                )
            except Exception:
                continue
    return None


def _fetch_mixed_cinematic_candidate(
    query: str,
    dest_path: Path,
    exclude_ids: set[str],
    batch_ids: set[str],
    cached_pinterest_pins: list[dict] | None,
    gemini_api_key: str,
    gemini_model: str,
    rejection_lessons: list[str] | None = None,
    banned_ids: set[str] | None = None,
    banned_hashes: set[str] | None = None,
) -> SourcedImage | None:
    """
    Gathers candidates from BOTH Pinterest boards and Wallhaven gaming, then lets
    Gemini Vision pick the single most cinematic upright image across all sources.
    """
    mixed_pool: list[dict] = []
    banned = banned_ids or set()

    if cached_pinterest_pins:
        unused_pins = [
            p
            for p in cached_pinterest_pins
            if p["id"] not in exclude_ids and p["id"] not in batch_ids and p["id"] not in banned
        ]
        if not unused_pins:
            unused_pins = [
                p for p in cached_pinterest_pins if p["id"] not in batch_ids and p["id"] not in banned
            ]
        random.shuffle(unused_pins)
        for pin in unused_pins[:8]:
            if len([c for c in mixed_pool if c.get("_provider") == "pinterest_rss"]) >= 2:
                break
            t_url = (pin.get("thumbs") or {}).get("large") or ""
            if not t_url:
                continue
            try:
                t_resp = requests.get(t_url, timeout=3)
                if t_resp.ok and t_resp.content:
                    with Image.open(io.BytesIO(t_resp.content)) as im:
                        if is_dhash_banned(im, banned_hashes):
                            continue
                        w, h = im.size
                    if h >= w * 0.85:
                        mixed_pool.append(
                            {
                                "id": pin["id"],
                                "urls": pin["urls"],
                                "_thumb_bytes": t_resp.content,
                                "_provider": "pinterest_rss",
                            }
                        )
            except Exception:
                continue

    visual_query = query.split("|", 1)[-1].strip()
    short_query = " ".join(visual_query.split()[:3]) or "valorant"
    sort_mode = random.choice(["toplist", "favorites", "views", "random"])
    for q in (short_query, "valorant"):
        if len([c for c in mixed_pool if c.get("_provider") == "wallhaven"]) >= 3:
            break
        try:
            resp = requests.get(
                "https://wallhaven.cc/api/v1/search",
                headers={"User-Agent": "insta-autopilot-vercel/1.0"},
                params={"q": q, "categories": "110", "purity": "100", "sorting": sort_mode, "page": random.randint(1, 2)},
                timeout=4,
            )
            if not resp.ok:
                continue
            for item in resp.json().get("data", []):
                wid = f"wallhaven:{item.get('id')}"
                if wid in exclude_ids or wid in batch_ids or wid in banned or not item.get("path"):
                    continue
                t_url = (item.get("thumbs") or {}).get("large") or (item.get("thumbs") or {}).get("small")
                if t_url and banned_hashes:
                    try:
                        tr = requests.get(t_url, timeout=3)
                        if tr.ok and is_dhash_banned(tr.content, banned_hashes):
                            continue
                        mixed_pool.append(
                            {
                                "id": wid,
                                "urls": [item["path"]],
                                "_thumb_bytes": tr.content if tr.ok else None,
                                "thumbs": item.get("thumbs") or {},
                                "_provider": "wallhaven",
                            }
                        )
                    except Exception:
                        continue
                else:
                    mixed_pool.append(
                        {
                            "id": wid,
                            "urls": [item["path"]],
                            "thumbs": item.get("thumbs") or {},
                            "_provider": "wallhaven",
                        }
                    )
                if len([c for c in mixed_pool if c.get("_provider") == "wallhaven"]) >= 3:
                    break
        except Exception:
            continue

    if not mixed_pool:
        return None

    best_idx = _pick_best_candidate_with_gemini(
        candidates=mixed_pool,
        slide_context=f"Pick the MOST CINEMATIC visual across sources for: {query}",
        api_key=gemini_api_key,
        model_name=gemini_model,
        rejection_lessons=rejection_lessons,
    )
    if best_idx is None:
        best_idx = 0
    ordered = [mixed_pool[best_idx]] + [p for i, p in enumerate(mixed_pool) if i != best_idx]
    for cand in ordered:
        for img_url in cand["urls"]:
            try:
                _download_image(img_url, dest_path)
                if is_dhash_banned(dest_path, banned_hashes):
                    dest_path.unlink(missing_ok=True)
                    continue
                return SourcedImage(
                    path=dest_path,
                    provider=str(cand.get("_provider", "mixed")),
                    source_id=str(cand["id"]),
                    is_ai_generated=False,
                )
            except Exception:
                continue
    return None


def _provider_order(preferred: str) -> list[str]:
    if preferred in {"pexels", "unsplash", "gemini", "pinterest"}:
        return [preferred]
    return ["pinterest", "pexels", "unsplash", "wallhaven", "openverse", "freetogame", "gemini"]


def source_visuals_for_slides(
    prompts: Iterable[str],
    settings: Settings,
    work_dir: Path,
    used_ids: set[str] | None = None,
    sample_image: Path | None = None,
    allow_offline_fallback: bool = False,
    rejection_lessons: list[str] | None = None,
    banned_ids: set[str] | None = None,
    banned_hashes: set[str] | None = None,
) -> list[SourcedImage]:
    banned = set(banned_ids or set())
    b_hashes = set(banned_hashes or set())
    exclude = set(used_ids or set()) | banned
    batch_ids: set[str] = set()
    results: list[SourcedImage] = []
    work_dir.mkdir(parents=True, exist_ok=True)
    cached_pinterest_pins: list[dict] | None = None
    if settings.pinterest_boards and settings.image_provider in {"auto", "pinterest"}:
        cached_pinterest_pins = []
        for board_url in settings.pinterest_boards:
            rss_url = normalize_pinterest_rss_url(board_url)
            if not rss_url:
                continue
            try:
                resp = requests.get(rss_url, headers={"User-Agent": "insta-autopilot-vercel/1.0"}, timeout=12)
                if resp.ok:
                    for entry in feedparser.parse(resp.content).entries[:50]:
                        pid = f"pinterest:{entry.get('id') or entry.get('link') or ''}"
                        urls = _extract_pinterest_image_urls(entry)
                        if pid and urls:
                            cached_pinterest_pins.append({"id": pid, "urls": urls, "thumbs": {"large": urls[-1]}})
            except Exception:
                pass

    for idx, prompt in enumerate(prompts, start=1):
        dest_path = work_dir / f"raw_slide_{idx:02d}.png"

        if sample_image is not None:
            if not sample_image.exists():
                raise FileNotFoundError(f"Sample image not found: {sample_image}")
            Image.open(sample_image).convert("RGB").save(dest_path, format="PNG")
            results.append(
                SourcedImage(
                    path=dest_path,
                    provider="sample_image",
                    source_id=f"sample:{sample_image.name}",
                    is_ai_generated=False,
                )
            )
            continue

        sourced: SourcedImage | None = None
        if settings.image_provider == "auto" and settings.gemini_api_key:
            try:
                sourced = _fetch_mixed_cinematic_candidate(
                    query=prompt,
                    dest_path=dest_path,
                    exclude_ids=exclude,
                    batch_ids=batch_ids,
                    cached_pinterest_pins=cached_pinterest_pins,
                    gemini_api_key=settings.gemini_api_key,
                    gemini_model=settings.gemini_model,
                    rejection_lessons=rejection_lessons,
                    banned_ids=banned,
                    banned_hashes=b_hashes,
                )
                if sourced is not None:
                    _auto_orient_image_with_gemini(sourced.path, settings.gemini_api_key)
                    exclude.add(sourced.source_id)
                    batch_ids.add(sourced.source_id)
            except Exception as exc:
                logger.warning("Mixed cinematic sourcing failed for slide %d: %s", idx, exc)

        if sourced is None:
            for provider in _provider_order(settings.image_provider):
                try:
                    if provider == "pinterest" and settings.pinterest_boards:
                        sourced = _fetch_pinterest_board_rss(
                            settings.pinterest_boards,
                            prompt,
                            dest_path,
                            exclude,
                            gemini_api_key=settings.gemini_api_key,
                            gemini_model=settings.gemini_model,
                            allow_recycle=(settings.image_provider == "pinterest"),
                            current_batch_ids=batch_ids,
                            cached_pins=cached_pinterest_pins,
                            rejection_lessons=rejection_lessons,
                            banned_ids=banned,
                            banned_hashes=b_hashes,
                        )
                    elif provider == "pexels" and settings.pexels_api_key:
                        sourced = _fetch_pexels(prompt, settings.pexels_api_key, dest_path, exclude)
                    elif provider == "unsplash" and settings.unsplash_access_key:
                        sourced = _fetch_unsplash(prompt, settings.unsplash_access_key, dest_path, exclude)
                    elif provider == "wallhaven":
                        sourced = _fetch_wallhaven_gaming(
                            prompt,
                            dest_path,
                            exclude,
                            gemini_api_key=settings.gemini_api_key,
                            gemini_model=settings.gemini_model,
                            banned_hashes=b_hashes,
                        )
                    elif provider == "openverse":
                        sourced = _fetch_openverse_internet(prompt, dest_path, exclude)
                    elif provider == "freetogame":
                        sourced = _fetch_freetogame_pc(dest_path, exclude)
                    elif provider == "gemini" and settings.gemini_api_key:
                        sourced = _generate_gemini_imagen(
                            prompt, settings.gemini_api_key, settings.gemini_imagen_model, dest_path
                        )
                except Exception as exc:
                    logger.warning("Image sourcing via %s failed for slide %d: %s", provider, idx, exc)

                if sourced is not None:
                    if settings.gemini_api_key and not sourced.is_ai_generated:
                        _auto_orient_image_with_gemini(sourced.path, settings.gemini_api_key)
                    exclude.add(sourced.source_id)
                    batch_ids.add(sourced.source_id)
                    break

        if sourced is None:
            if allow_offline_fallback:
                sourced = create_procedural_studio_backdrop(dest_path, seed=40 + idx)
            else:
                raise RuntimeError(
                    f"Unable to source background image for slide {idx}. "
                    "Configure PEXELS_API_KEY, UNSPLASH_ACCESS_KEY, or GEMINI_API_KEY."
                )

        results.append(sourced)

    return results
