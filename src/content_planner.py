"""Gemini 2.5 Flash structured-JSON content planner for single & carousel Instagram posts."""

from __future__ import annotations

import json
import logging
import random
import re
import time
from typing import Any, Literal

from google import genai
from google.genai import types
from pydantic import BaseModel, Field, field_validator, model_validator

from src.config import Settings
from src.insights import PerformanceBrief
from src.trends import TrendItem

logger = logging.getLogger(__name__)


class SlideContent(BaseModel):
    """Structured copy and visual prompt for a single 1080x1350 slide."""

    headline: str = Field(min_length=3, max_length=120)
    body: str = Field(default="", max_length=180)
    accent_tag: str = Field(min_length=2, max_length=24)
    visual_prompt: str = Field(min_length=5, max_length=300)

    @field_validator("accent_tag")
    @classmethod
    def _clean_tag(cls, value: str) -> str:
        return " ".join(value.strip().upper().split())[:32]


class PostPackage(BaseModel):
    """Strict JSON post payload validated before Pillow rendering & Graph API publishing."""

    topic_title: str = Field(min_length=3, max_length=200)
    topic_url: str | None = None
    post_type: Literal["single", "carousel"]
    slides: list[SlideContent]
    caption: str = Field(min_length=20, max_length=2000)
    hashtags: list[str]
    is_ai_generated: bool = False
    typography_style: Literal[
        "bold_modern",
        "storybook_caps",
        "editorial_serif",
        "poetic_italic",
        "cinematic_display",
        "minimal_mono",
    ] = "storybook_caps"
    color_preset: Literal[
        "vivid_cinema",
        "cinematic_warm",
        "matte_storybook",
        "monochrome_noir",
    ] = "vivid_cinema"
    text_position: Literal[
        "upper_center",
        "upper_left",
        "lower_left",
        "center_float",
    ] = "upper_center"

    @field_validator("hashtags")
    @classmethod
    def _validate_hashtags(cls, value: list[str]) -> list[str]:
        cleaned: list[str] = []
        seen: set[str] = set()
        for raw_tag in value:
            for piece in re.split(r"[\s,]+", str(raw_tag).strip()):
                token = "".join(ch for ch in piece if ch.isalnum() or ch == "_")
                if not token:
                    continue
                tag = f"#{token.lower()}"
                if tag not in seen:
                    seen.add(tag)
                    cleaned.append(tag)
        if not (5 <= len(cleaned) <= 8):
            raise ValueError(f"Expected 5-8 unique hashtags, got {len(cleaned)}.")
        return cleaned

    @model_validator(mode="after")
    def _validate_slides_for_post_type(self) -> "PostPackage":
        if self.post_type == "single":
            if len(self.slides) < 1:
                raise ValueError("Single post requires 1 slide.")
            if len(self.slides) > 1:
                self.slides = [self.slides[0]]
        else:
            if not (3 <= len(self.slides) <= 10):
                raise ValueError(
                    f"Carousel post requires 3-10 slides, got {len(self.slides)}."
                )
        return self

    def formatted_caption(self) -> str:
        return f"{self.caption.strip()}\n\n{' '.join(self.hashtags)}"


def parse_post_package(raw: str | dict[str, Any]) -> PostPackage:
    data = json.loads(raw) if isinstance(raw, str) else raw
    return PostPackage.model_validate(data)


def choose_post_type(
    brief: PerformanceBrief | None,
    rng: random.Random | None = None,
) -> Literal["single", "carousel"]:
    ratio = brief.recommended_format_ratio if brief else None
    single_prob = ratio.single if ratio else 0.4
    generator = rng or random.Random()
    return "single" if generator.random() < single_prob else "carousel"


def build_offline_sample_package(
    niche_name: str,
    post_type: Literal["single", "carousel"] = "carousel",
) -> PostPackage:
    """Deterministic editorial sample package for dry-run testing without Gemini API keys."""
    if post_type == "single":
        return PostPackage(
            topic_title="Deep Focus Beats Constant Motion",
            post_type="single",
            slides=[
                SlideContent(
                    headline="Clarity comes from subtracting half your open tabs.",
                    body=(
                        "Most creative burnout isn't caused by hard work. "
                        "It comes from fragmenting your attention across twelve half-started priorities."
                    ),
                    accent_tag="DEEP WORK",
                    visual_prompt="Minimalist architectural concrete desk in soft moody morning light",
                )
            ],
            caption=(
                "Motion feels productive until you realize nothing actually shipped.\n\n"
                "Pick one flagship problem before noon, close every unrelated tab, and protect 90 uninterrupted minutes.\n\n"
                "Save this reminder for tomorrow morning's reset."
            ),
            hashtags=[
                "#deepwork",
                "#creativefocus",
                "#minimalistworkflow",
                "#designsystems",
                "#intentionalwork",
            ],
            is_ai_generated=False,
        )

    return PostPackage(
        topic_title=f"High-Signal Creative Systems in {niche_name}",
        post_type="carousel",
        slides=[
            SlideContent(
                headline="Why Your Best Work Needs Fewer Decisions",
                body="A 4-step editorial framework to replace daily friction with calm creative output.",
                accent_tag="SYSTEMS",
                visual_prompt="Moody minimalist architect studio with warm sunbeam shadows",
            ),
            SlideContent(
                headline="Eliminate setup tax before you sleep",
                body=(
                    "Leave your workspace staged for one specific task tonight. "
                    "When morning friction drops near zero, deep focus starts in under three minutes."
                ),
                accent_tag="STEP 01",
                visual_prompt="Minimalist dark oak desk with notebook and warm desk lamp",
            ),
            SlideContent(
                headline="Protect your first ninety minutes",
                body=(
                    "Checking feeds first thing hands your cognitive bandwidth to other people's urgency. "
                    "Build before you browse."
                ),
                accent_tag="STEP 02",
                visual_prompt="Quiet sunlit coffee cup on concrete surface atmospheric shadows",
            ),
            SlideContent(
                headline="Ship small, refine in public",
                body=(
                    "Drafts trapped in private folders never compound. "
                    "Publish clean iterations, study what resonates, and sharpen the next cycle."
                ),
                accent_tag="STEP 03",
                visual_prompt="Clean editorial design studio desk monochrome shadows",
            ),
        ],
        caption=(
            "Most people don't lack discipline—they wake up inside a high-friction environment.\n\n"
            "Swipe through this 4-slide reset to reclaim your sharpest creative hours.\n\n"
            "Save this carousel for your weekly review and share it with someone building under pressure."
        ),
        hashtags=[
            "#deepwork",
            "#minimalistdesign",
            "#creativesystems",
            "#focusrituals",
            "#editorialcraft",
            "#productivitymindset",
        ],
        is_ai_generated=False,
    )


class _CritiqueResult(BaseModel):
    score: int = Field(ge=1, le=10)
    flaws: list[str] = Field(default_factory=list)
    improved_package: PostPackage | None = None


def critique_and_refine_post(
    client: genai.Client,
    package: PostPackage,
    niche_name: str,
    max_passes: int = 10,
) -> PostPackage:
    """
    Runs up to `max_passes` iterative Gemini self-critique passes on a single post
    (Quality > Quantity) until it hits 10/10 on game-quote alignment, originality,
    and strict cinematic visual_prompt quality.
    """
    current = package
    passes = max(0, min(int(max_passes) - 1, 9))
    for step in range(1, passes + 1):
        critique_prompt = (
            f"You are an elite creative director doing Quality Pass {step}/{passes} for niche: {niche_name}.\n"
            f"Critique this draft JSON harshly:\n{current.model_dump_json(indent=2)}\n\n"
            "Check EVERY flaw:\n"
            "1. QUOTE-TO-GAME CONNECTION: Is the quote genuinely tied to the chosen game/scene's emotional atmosphere "
            "(NOT a generic detached motivational quote, and NOT a gameplay lecture)?\n"
            "2. PUNCH & ORIGINALITY: Zero clichés, 7-14 words max per slide, hits emotionally like something people share to Stories.\n"
            "3. CINEMATIC VISUAL PROMPT (NO FAN ART): Does visual_prompt demand official AAA 3D cinematic key art / photorealistic atmosphere "
            "(explicitly NO anime sketches, NO 2D fan art, NO cartoons)?\n"
            "If score < 10, return improved_package fixing ALL flaws. If already 10/10, return score=10 and improved_package=null."
        )
        try:
            resp = client.models.generate_content(
                model="gemini-3.5-flash",
                contents=critique_prompt,
                config=types.GenerateContentConfig(
                    response_mime_type="application/json",
                    response_schema=_CritiqueResult,
                    temperature=0.45,
                ),
            )
            crit = _CritiqueResult.model_validate_json(resp.text)
            logger.info("Self-critique pass %d/%d score=%d/10", step, passes, crit.score)
            if crit.improved_package is not None:
                # Preserve user/format lock and default font lock
                crit.improved_package.post_type = current.post_type
                crit.improved_package.typography_style = current.typography_style
                current = crit.improved_package
            if crit.score >= 10 and not crit.flaws:
                break
        except Exception as exc:
            logger.debug("Self-critique pass %d skipped (%s).", step, exc)
            break
    return current


def plan_post(
    settings: Settings,
    trends: list[TrendItem],
    brief: PerformanceBrief | None = None,
    preferred_post_type: Literal["single", "carousel"] | None = None,
    theme: str | None = None,
    recent_headlines: list[str] | None = None,
    rejection_lessons: list[str] | None = None,
    forced_style: tuple[str, str, str] | None = None,
    winning_patterns: list[dict] | None = None,
    compounding_stats: dict | None = None,
    niche_override: str | None = None,
    quality_passes: int = 1,
) -> PostPackage:
    if not settings.gemini_api_key:
        raise ValueError("GEMINI_API_KEY is required for Gemini content planning.")

    target_type = preferred_post_type or choose_post_type(brief)
    slide_guidance = (
        "Generate exactly 1 punchy, story-worthy gaming quote, 2 AM thought, or relatable ranked/duo truth.\n"
        "- headline: 7 to 14 words MAX, sentence case, hits instantly like a viral quote.\n"
        "- body: MUST be empty string ''."
        if target_type == "single"
        else "Generate 5 to 6 cohesive carousel slides (viral quote/relatable gaming series style).\n"
        "- Each slide's headline MUST be 7 to 14 words MAX in natural sentence case (a single 2-3 line punchy thought/quote/relatable gaming truth).\n"
        "- Each slide's body MUST be empty string '' so the typography stays ultra-clean and uncluttered."
    )
    trend_payload = [
        {"title": t.title, "summary": t.summary, "source": t.source, "url": t.url}
        for t in trends[:8]
    ]
    brief_json = brief.model_dump_json(indent=2) if brief else "{}"

    theme_instruction = f"- Required Theme/Vibe for this post: {theme}\n" if theme else ""
    banned_block = ""
    if recent_headlines:
        recent_sample = recent_headlines[-80:]
        banned_block = (
            "ALREADY POSTED HEADLINES (DO NOT repeat or rephrase any of these):\n"
            + json.dumps(recent_sample, indent=2)
            + "\n\n"
        )

    mistake_note = (
        f"LAST POST MISTAKE TO FIX THIS RUN: {brief.last_post_mistake_diagnosis}\n"
        if brief and brief.last_post_mistake_diagnosis
        else ""
    )
    lessons_block = ""
    if rejection_lessons:
        lessons_block = (
            "USER REJECTION FEEDBACK (STRICTLY AVOID REPEATING THESE MISTAKES):\n"
            + json.dumps(rejection_lessons[-25:], indent=2)
            + "\n\n"
        )
    compounding_block = ""
    if winning_patterns or compounding_stats:
        stats = compounding_stats or {}
        app_c = int(stats.get("approved_count", 0))
        rej_c = int(stats.get("rejected_count", 0))
        iters = int(stats.get("iteration", app_c + rej_c))
        rate = round((app_c / max(app_c + rej_c, 1)) * 100, 1)
        compounding_block = (
            f"COMPOUNDING LEARNING PLAYBOOK (Iteration #{iters + 1}, Approval Rate: {rate}%):\n"
            "Study the user's APPROVED winning examples below and compound their voice, rhythm, "
            "emotional punch, and aesthetic while eliminating every rejected pattern:\n"
            + json.dumps((winning_patterns or [])[-12:], indent=2)
            + "\n\n"
        )
    style_override = ""
    if forced_style:
        t_style, c_preset, t_pos = forced_style
        style_override = (
            f"- REQUIRED STYLE OVERRIDE: typography_style='{t_style}', "
            f"color_preset='{c_preset}', text_position='{t_pos}'.\n"
        )
    active_niche = niche_override or settings.niche_name
    prompt = (
        f"You are creating an Instagram feed post (static photo or carousel ONLY—never a Reel) "
        f"for the niche: {active_niche}.\n"
        f"Brand Persona: {settings.brand_persona}\n\n"
        f"Performance Brief:\n{brief_json}\n\n"
        f"{mistake_note}"
        f"{compounding_block}"
        f"{lessons_block}"
        f"Candidate Topics:\n{json.dumps(trend_payload, indent=2)}\n\n"
        f"{banned_block}"
        f"{theme_instruction}"
        f"{style_override}"
        f"- Make this post noticeably sharper, more emotionally resonant, and more save/story-share worthy than the previous one.\n"
        f"- Write short, story-worthy REAL-LIFE quotes, self-belief thoughts, loyalty/growth truths, or dry-humor relatable life lines that people screenshot and add to their Instagram Story. Set post_type='{target_type}'.\n"
        "- STRICT RULE: Do NOT write gameplay tips, 'how to play/aim/win rounds', or gaming lectures! The visuals are cinematic PC/console games (Valorant, Elden Ring, Cyberpunk 2077, Red Dead Redemption 2, Ghost of Tsushima, God of War, Sekiro), while the TEXT is about real life, mindset, ambition, feelings, and relatable human moments.\n"
        "- BANNED CLICHES: Never use 'one last game', '2 AM', '3 AM', 'composure wins rounds', 'aim training', or robotic self-help buzzwords.\n"
        "- Tone & Voice (study these exact examples):\n"
        "  * 'Be so delusional that failure doesn't change your destiny.'\n"
        "  * 'You didn't come this far just to stay the same person.'\n"
        "  * 'Peace gets loud once you stop explaining yourself to people.'\n"
        "  * 'Act like the life you want is already waiting for you.'\n"
        f"- {slide_guidance}\n"
        "- accent_tag: 1-2 short uppercase words.\n"
        "- typography_style: DEFAULT to 'storybook_caps' (hand-lettered ALL-CAPS aesthetic) as our signature look; "
        "only switch to 'editorial_serif', 'poetic_italic', 'bold_modern', 'cinematic_display', or 'minimal_mono' "
        "when a specific post mood clearly demands it.\n"
        "- color_preset: MUST match the mood ('vivid_cinema', 'cinematic_warm', 'matte_storybook', or 'monochrome_noir').\n"
        "- text_position: vary across 'upper_center', 'upper_left', 'lower_left', 'center_float' to fit the mood.\n"
        "- visual_prompt: MUST name a specific iconic PC/console game scene with NO text in image. "
        "CRITICAL CAROUSEL COHESION RULE: If post_type='carousel', pick ONE single game/aesthetic world "
        "(e.g. ONLY Valorant, OR ONLY Cyberpunk 2077, OR ONLY Elden Ring, OR ONLY Ghost of Tsushima, OR ONLY Red Dead Redemption 2) "
        "and keep EVERY slide's visual_prompt AND topic locked to that SAME single niche/world—NEVER mix different games or unrelated topics in one carousel.\n"
        "- caption: 1 short, real lowercase line or relatable thought (no 'tag your duo' spam).\n"
        "- Include 5-7 relevant lowercase hashtags starting with #."
    )

    client = genai.Client(api_key=settings.gemini_api_key)
    candidate_models = list(
        dict.fromkeys(["gemini-3.5-flash", "gemini-3.5-flash-lite", settings.gemini_model])
    )
    last_exc: Exception | None = None
    for model_name in candidate_models:
        for attempt in range(2):
            try:
                response = client.models.generate_content(
                    model=model_name,
                    contents=prompt,
                    config=types.GenerateContentConfig(
                        response_mime_type="application/json",
                        response_schema=PostPackage,
                        temperature=0.92,
                    ),
                )
                pkg = PostPackage.model_validate_json(response.text)
                if forced_style:
                    pkg.typography_style = forced_style[0]  # type: ignore[assignment]
                    pkg.color_preset = forced_style[1]  # type: ignore[assignment]
                    pkg.text_position = forced_style[2]  # type: ignore[assignment]
                else:
                    # Keep the user's locked default font (Dg1wVxEm-Il / storybook_caps)
                    pkg.typography_style = "storybook_caps"
                if quality_passes > 1:
                    pkg = critique_and_refine_post(
                        client=client,
                        package=pkg,
                        niche_name=active_niche,
                        max_passes=quality_passes,
                    )
                return pkg
            except Exception as exc:
                last_exc = exc
                logger.warning(
                    "Planner call failed on %s (attempt %d): %s",
                    model_name,
                    attempt + 1,
                    exc,
                )
                time.sleep(1.5 * (attempt + 1))

    raise RuntimeError(f"Gemini content planning failed across fallback models: {last_exc}")


class BatchSingleItem(BaseModel):
    headline: str
    visual_prompt: str
    color_preset: str = "vivid_cinema"
    text_position: str = "upper_center"
    caption: str
    hashtags: list[str] = Field(default_factory=lambda: ["#gaming", "#mindset", "#quotes", "#valorant", "#cinema"])


class BatchSinglesPackage(BaseModel):
    items: list[BatchSingleItem]


def plan_batch_singles(
    settings: Settings,
    count: int = 20,
    recent_headlines: list[str] | None = None,
    rejection_lessons: list[str] | None = None,
    winning_patterns: list[dict] | None = None,
    niche_override: str | None = None,
) -> list[BatchSingleItem]:
    """Generates `count` distinct single-image game-quote concepts in one fast Gemini call."""
    if not settings.gemini_api_key:
        raise ValueError("GEMINI_API_KEY is required for batch planning.")

    active_niche = niche_override or settings.niche_name
    banned_block = ""
    if recent_headlines:
        banned_block = "AVOID REPEATING ANY OF THESE HEADLINES:\n" + json.dumps(recent_headlines[-60:]) + "\n\n"
    lessons_block = ""
    if rejection_lessons:
        lessons_block = "AVOID THESE REJECTED PATTERNS:\n" + json.dumps(rejection_lessons[-15:]) + "\n\n"
    winners_block = ""
    if winning_patterns:
        winners_block = "COMPOUND ON THESE APPROVED WINNERS:\n" + json.dumps(winning_patterns[-8:]) + "\n\n"

    prompt = (
        f"Generate exactly {count} COMPLETELY DIFFERENT, ultra-sharp Instagram single-post ideas for niche: {active_niche}.\n"
        f"{banned_block}{lessons_block}{winners_block}"
        "RULES FOR EVERY ITEM:\n"
        "- headline: 7 to 14 words MAX, sentence case, emotionally punchy quote tied to cinematic PC/console game atmosphere "
        "(Valorant, Elden Ring, Cyberpunk 2077, Red Dead Redemption 2, Ghost of Tsushima, God of War, Sekiro) — ZERO gameplay tips!\n"
        "- visual_prompt: official AAA 3D cinematic key art / photorealistic atmospheric scene (NO 2D anime fan art, NO sketches, NO text).\n"
        "- Vary color_preset across 'vivid_cinema', 'cinematic_warm', 'matte_storybook', 'monochrome_noir' and text_position across 'upper_center', 'upper_left', 'lower_left'.\n"
        "- caption: 1 short lowercase relatable line + 5 lowercase hashtags."
    )

    client = genai.Client(api_key=settings.gemini_api_key)
    for model_name in ("gemini-3.5-flash-lite", "gemini-3.5-flash", settings.gemini_model):
        try:
            resp = client.models.generate_content(
                model=model_name,
                contents=prompt,
                config=types.GenerateContentConfig(
                    response_mime_type="application/json",
                    response_schema=BatchSinglesPackage,
                    temperature=0.95,
                ),
            )
            parsed = BatchSinglesPackage.model_validate_json(resp.text)
            valid_presets = {"vivid_cinema", "cinematic_warm", "matte_storybook", "monochrome_noir"}
            valid_pos = {"upper_center", "upper_left", "lower_left", "center_float"}
            for it in parsed.items:
                if it.color_preset not in valid_presets:
                    it.color_preset = "vivid_cinema"
                if it.text_position not in valid_pos:
                    it.text_position = "upper_center"
            if parsed.items:
                return parsed.items[:count]
        except Exception as exc:
            logger.warning("Batch planner failed on %s: %s", model_name, exc)
    raise RuntimeError("Batch planning failed across Gemini models.")
