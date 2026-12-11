"""Automated 3-slide Valorant photobash meme carousel generator (official ranks, weapons & character cutouts)."""

from __future__ import annotations

import io
import json
import logging
import random
from pathlib import Path
from typing import Any

import requests
from google import genai
from google.genai import types
from PIL import Image, ImageDraw, ImageFont
from pydantic import BaseModel, Field

from src.color_grade import TARGET_HEIGHT, TARGET_WIDTH, smart_crop_resize
from src.config import Settings

logger = logging.getLogger(__name__)

# Curated high-aura / funny / chaotic non-Valorant characters (PokeAPI official artwork IDs)
CHARACTER_ROSTER: dict[str, int] = {
    "Mewtwo": 150,
    "Gengar": 94,
    "Charizard": 6,
    "Rayquaza": 384,
    "Lucario": 448,
    "Gyarados": 130,
    "Snorlax": 143,
    "Psyduck": 54,
    "Jigglypuff": 39,
    "Pikachu": 25,
    "Eevee": 133,
    "Magikarp": 129,
    "Darkrai": 491,
    "Garchomp": 445,
    "Slowpoke": 79,
    "Machamp": 68,
    "Dragonite": 149,
    "Bidoof": 399,
}

VALORANT_MAPS = ("Icebox", "Ascent", "Bind", "Haven", "Split", "Lotus", "Sunset")


class MemePlayer(BaseModel):
    character_name: str
    rank_name: str
    kda: str
    weapon_name: str


class ValorantMemePlan(BaseModel):
    map_name: str = "Icebox"
    caption: str = Field(min_length=5, max_length=160)
    hashtags: list[str] = Field(default_factory=lambda: ["#valorant", "#valorantmemes", "#pcgaming"])
    slide1_players: list[MemePlayer] = Field(min_length=2, max_length=2)
    slide3_players: list[MemePlayer] = Field(min_length=2, max_length=3)


def _fetch_valorant_ranks() -> dict[str, str]:
    """Fetches official transparent PNG rank icons from valorant-api.com."""
    resp = requests.get("https://valorant-api.com/v1/competitivetiers", timeout=12)
    resp.raise_for_status()
    tiers = resp.json()["data"][-1]["tiers"]
    return {
        str(t["tierName"]).upper(): str(t["largeIcon"])
        for t in tiers
        if t.get("tierName") and t.get("largeIcon")
    }


def _fetch_valorant_weapons() -> dict[str, str]:
    """Fetches official transparent PNG weapon icons from valorant-api.com."""
    resp = requests.get("https://valorant-api.com/v1/weapons", timeout=12)
    resp.raise_for_status()
    return {
        str(w["displayName"]).lower(): str(w["displayIcon"])
        for w in resp.json()["data"]
        if w.get("displayName") and w.get("displayIcon")
    }


def _download_rgba(url: str) -> Image.Image:
    resp = requests.get(url, headers={"User-Agent": "insta-autopilot-vercel/1.0"}, timeout=15)
    resp.raise_for_status()
    return Image.open(io.BytesIO(resp.content)).convert("RGBA")


def _fetch_map_backgrounds(map_name: str, count: int = 3) -> list[Image.Image]:
    """Fetches Valorant map / scene screenshots from Wallhaven + valorant-api.com fallback."""
    backgrounds: list[Image.Image] = []
    queries = [f"valorant {map_name}", "valorant map", "valorant"]
    seen_urls: set[str] = set()

    for q in queries:
        if len(backgrounds) >= count:
            break
        try:
            resp = requests.get(
                "https://wallhaven.cc/api/v1/search",
                headers={"User-Agent": "insta-autopilot-vercel/1.0"},
                params={"q": q, "categories": "110", "purity": "100", "sorting": "relevance"},
                timeout=10,
            )
            if not resp.ok:
                continue
            for item in resp.json().get("data", []):
                url = item.get("path")
                if not url or url in seen_urls:
                    continue
                seen_urls.add(url)
                try:
                    img = _download_rgba(url)
                    backgrounds.append(smart_crop_resize(img, TARGET_WIDTH, TARGET_HEIGHT).convert("RGBA"))
                    if len(backgrounds) >= count:
                        break
                except Exception:
                    continue
        except Exception:
            continue

    if len(backgrounds) < count:
        try:
            maps_resp = requests.get("https://valorant-api.com/v1/maps", timeout=10).json().get("data", [])
            for m in maps_resp:
                splash = m.get("splash")
                if splash and splash not in seen_urls:
                    seen_urls.add(splash)
                    img = _download_rgba(splash)
                    backgrounds.append(smart_crop_resize(img, TARGET_WIDTH, TARGET_HEIGHT).convert("RGBA"))
                    if len(backgrounds) >= count:
                        break
        except Exception:
            pass

    while len(backgrounds) < count:
        if backgrounds:
            backgrounds.append(backgrounds[0].copy())
        else:
            backgrounds.append(Image.new("RGBA", (TARGET_WIDTH, TARGET_HEIGHT), (28, 34, 44, 255)))
    return backgrounds[:count]


def _load_character_cutout(character_name: str, chars_dir: Path) -> Image.Image:
    """Loads custom local transparent PNG if present, else fetches official transparent artwork."""
    if chars_dir.exists():
        for p in chars_dir.iterdir():
            if p.suffix.lower() == ".png" and character_name.lower() in p.stem.lower():
                return Image.open(p).convert("RGBA")

    char_id = CHARACTER_ROSTER.get(character_name)
    if char_id is None:
        # Fuzzy match or fallback
        for key, cid in CHARACTER_ROSTER.items():
            if key.lower() in character_name.lower():
                char_id = cid
                break
    if char_id is None:
        char_id = random.choice(list(CHARACTER_ROSTER.values()))

    url = f"https://raw.githubusercontent.com/PokeAPI/sprites/master/sprites/pokemon/other/official-artwork/{char_id}.png"
    return _download_rgba(url)


def plan_valorant_meme(settings: Settings) -> ValorantMemePlan:
    """Uses Gemini to cast non-Valorant characters into Valorant ranks, guns & K/D/A based on aura."""
    if not settings.gemini_api_key:
        return ValorantMemePlan(
            map_name="Ascent",
            caption="ordinary day in ranked\n\n#valorant #valorantmemes",
            hashtags=["#valorant", "#valorantmemes", "#pcgaming"],
            slide1_players=[
                MemePlayer(character_name="Jigglypuff", rank_name="GOLD 2", kda="6/19/5", weapon_name="Spectre"),
                MemePlayer(character_name="Mewtwo", rank_name="ASCENDANT 3", kda="32/7/6", weapon_name="Vandal"),
            ],
            slide3_players=[
                MemePlayer(character_name="Gengar", rank_name="IMMORTAL 1", kda="34/8/5", weapon_name="Vandal"),
                MemePlayer(character_name="Lucario", rank_name="PLATINUM 2", kda="19/10/4", weapon_name="Phantom"),
                MemePlayer(character_name="Psyduck", rank_name="IRON 1", kda="4/21/2", weapon_name="Odin"),
            ],
        )

    roster_list = ", ".join(CHARACTER_ROSTER.keys())
    prompt = (
        "Create a funny 3-slide Valorant photobash meme scenario (like @peizann's 'Valorant ordinary day' series).\n"
        f"Available characters: {roster_list}\n"
        f"Available maps: {', '.join(VALORANT_MAPS)}\n"
        "Available ranks: IRON 1, IRON 2, BRONZE 1, SILVER 2, GOLD 1, GOLD 3, PLATINUM 2, DIAMOND 1, ASCENDANT 2, ASCENDANT 3, IMMORTAL 1, RADIANT\n"
        "Available weapons: Vandal, Phantom, Operator, Odin, Sheriff, Spectre, Judge, Marshal, Guardian\n\n"
        "Rules:\n"
        "- Slide 1: A funny 2-character duo (e.g. a cute/clueless low-rank character with 5/18/4 + Spectre next to a high-aura carry with 31/6/5 + Vandal).\n"
        "- Slide 3: A chaotic 3-character enemy squad (1 top-fragging carry + 1 mid-frag + 1 chaotic Iron 1 character spraying an Odin with terrible K/D/A like 3/22/1).\n"
        "- Match rank & weapon strictly to each character's aura/vibe.\n"
        "- caption: ultra-short 3-6 word lowercase episodic title (e.g. 'ordinary day in ranked' or 'average gold lobby experience') + 3 hashtags."
    )

    client = genai.Client(api_key=settings.gemini_api_key)
    for model_name in dict.fromkeys([settings.gemini_model, "gemini-3.8-flash", "gemini-3.5-flash"]):
        try:
            resp = client.models.generate_content(
                model=model_name,
                contents=prompt,
                config=types.GenerateContentConfig(
                    response_mime_type="application/json",
                    response_schema=ValorantMemePlan,
                    temperature=0.95,
                ),
            )
            return ValorantMemePlan.model_validate_json(resp.text)
        except Exception as exc:
            logger.warning("Valorant meme planner failed on %s: %s", model_name, exc)

    raise RuntimeError("Failed to generate ValorantMemePlan.")


def _paste_player_stack(
    canvas: Image.Image,
    player: MemePlayer,
    center_x: int,
    bottom_y: int,
    char_height: int,
    rank_icons: dict[str, str],
    weapon_icons: dict[str, str],
    chars_dir: Path,
    kda_font: ImageFont.FreeTypeFont | ImageFont.ImageFont,
    flip_char: bool = False,
) -> None:
    """Composites [Rank Icon] -> [White K/D/A] -> [Character Cutout + Weapon] onto the map."""
    try:
        char_img = _load_character_cutout(player.character_name, chars_dir)
        if flip_char:
            char_img = char_img.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
        scale = char_height / max(char_img.height, 1)
        new_w = max(1, int(round(char_img.width * scale)))
        char_resized = char_img.resize((new_w, char_height), Image.Resampling.LANCZOS)
        char_x = center_x - new_w // 2
        char_y = bottom_y - char_height
        canvas.alpha_composite(char_resized, (char_x, char_y))
    except Exception as exc:
        logger.warning("Character cutout failed for %s: %s", player.character_name, exc)
        char_y = bottom_y - char_height

    # Weapon PNG overlay near character's side
    w_url = weapon_icons.get(player.weapon_name.lower()) or weapon_icons.get("vandal")
    if w_url:
        try:
            w_img = _download_rgba(w_url)
            target_ww = int(char_height * 0.62)
            w_scale = target_ww / max(w_img.width, 1)
            w_h = max(1, int(round(w_img.height * w_scale)))
            w_resized = w_img.resize((target_ww, w_h), Image.Resampling.LANCZOS)
            w_rot = w_resized.rotate(18 if not flip_char else -18, expand=True, resample=Image.Resampling.BICUBIC)
            wx = center_x - w_rot.width // 2 + (40 if not flip_char else -40)
            wy = char_y + int(char_height * 0.42)
            canvas.alpha_composite(w_rot, (wx, wy))
        except Exception:
            pass

    draw = ImageDraw.Draw(canvas)
    kda_text = player.kda.strip()
    kb = draw.textbbox((0, 0), kda_text, font=kda_font)
    kw, kh = kb[2] - kb[0], kb[3] - kb[1]
    kda_y = max(160, char_y - kh - 24)
    kda_x = center_x - kw // 2
    draw.text((kda_x, kda_y + 3), kda_text, font=kda_font, fill=(0, 0, 0, 190))
    draw.text((kda_x, kda_y), kda_text, font=kda_font, fill=(255, 255, 255, 255))

    # Official Valorant Rank Badge directly above K/D/A
    r_url = rank_icons.get(player.rank_name.upper()) or rank_icons.get("GOLD 1")
    if r_url:
        try:
            r_img = _download_rgba(r_url).resize((104, 104), Image.Resampling.LANCZOS)
            rx = center_x - 52
            ry = max(40, kda_y - 114)
            canvas.alpha_composite(r_img, (rx, ry))
        except Exception:
            pass


def render_valorant_meme_carousel(
    plan: ValorantMemePlan,
    settings: Settings,
    output_dir: Path,
) -> list[Path]:
    """Renders a 3-slide 1080x1350 Valorant photobash meme carousel into output_dir."""
    output_dir.mkdir(parents=True, exist_ok=True)
    chars_dir = settings.assets_dir / "characters"
    rank_icons = _fetch_valorant_ranks()
    weapon_icons = _fetch_valorant_weapons()
    maps = _fetch_map_backgrounds(plan.map_name, count=3)

    font_path = settings.fonts_dir / "PlusJakartaSans.ttf"
    if font_path.is_file():
        kda_font_lg = ImageFont.truetype(str(font_path), size=54)
        kda_font_md = ImageFont.truetype(str(font_path), size=44)
        for f in (kda_font_lg, kda_font_md):
            try:
                f.set_variation_by_axes([700])
            except (AttributeError, OSError, ValueError):
                pass
    else:
        kda_font_lg = ImageFont.load_default()
        kda_font_md = ImageFont.load_default()

    # Slide 1: 2-player duo setup
    s1 = maps[0].copy()
    _paste_player_stack(
        s1, plan.slide1_players[0], center_x=310, bottom_y=1310, char_height=470,
        rank_icons=rank_icons, weapon_icons=weapon_icons, chars_dir=chars_dir,
        kda_font=kda_font_lg, flip_char=False,
    )
    _paste_player_stack(
        s1, plan.slide1_players[1], center_x=770, bottom_y=1310, char_height=500,
        rank_icons=rank_icons, weapon_icons=weapon_icons, chars_dir=chars_dir,
        kda_font=kda_font_lg, flip_char=True,
    )

    # Slide 2: Quiet map transition beat (no text)
    s2 = maps[1].copy()

    # Slide 3: 3-player chaotic enemy squad reveal
    s3 = maps[2].copy()
    positions = [
        (220, 1310, 460, kda_font_lg, False),
        (540, 1140, 340, kda_font_md, False),
        (850, 1310, 470, kda_font_lg, True),
    ]
    for player, (cx, by, ch, kf, fl) in zip(plan.slide3_players, positions):
        _paste_player_stack(
            s3, player, center_x=cx, bottom_y=by, char_height=ch,
            rank_icons=rank_icons, weapon_icons=weapon_icons, chars_dir=chars_dir,
            kda_font=kf, flip_char=fl,
        )

    paths: list[Path] = []
    for idx, slide_img in enumerate((s1, s2, s3), start=1):
        out = output_dir / f"slide_{idx:02d}.png"
        slide_img.convert("RGB").save(out, format="PNG", optimize=True)
        paths.append(out)
    return paths
