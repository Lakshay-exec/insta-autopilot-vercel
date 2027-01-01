"""Conversational Gemini brain for Telegram setup, strategy Q&A, and caption polishing."""

from __future__ import annotations

import json
import logging
from typing import Any, Literal

from google import genai
from google.genai import types
from pydantic import BaseModel, Field

from src.config import Settings
from src.insights import PerformanceBrief

logger = logging.getLogger(__name__)


class BotSettingsPatch(BaseModel):
    """Partial updates the user asked for naturally in Telegram chat."""

    niche: str | None = None
    persona: str | None = None
    tone_rules: str | None = None
    default_hashtags: list[str] | None = None
    post_format: Literal["single", "carousel", "mix"] | None = None
    posts_per_day: int | None = Field(default=None, ge=1, le=12)
    quality_passes: int | None = Field(default=None, ge=1, le=10)
    auto_like_comments_24h: bool | None = None
    subreddits: list[str] | None = None
    rss_feeds: list[str] | None = None
    topic_seeds: list[str] | None = None
    visual_keywords: list[str] | None = None


class ChatBrainResponse(BaseModel):
    reply: str
    settings_updates: BotSettingsPatch = Field(default_factory=BotSettingsPatch)
    action: Literal["none", "show_insights", "show_queue", "like_24h", "generate_post"] = "none"


def handle_chat_message(
    user_text: str,
    settings: Settings,
    bot_settings: dict[str, Any],
    brief: PerformanceBrief | None,
    chat_history: list[dict[str, str]] | None = None,
) -> ChatBrainResponse:
    """Understands natural Telegram instructions, updates bot_settings, and answers questions."""
    if not settings.gemini_api_key:
        return ChatBrainResponse(
            reply=(
                "Add GEMINI_API_KEY in Vercel to unlock conversational setup. "
                "You can still use /setup to configure basics manually."
            )
        )

    brief_summary = brief.model_dump() if brief else {}
    recent_turns = (chat_history or [])[-8:]

    prompt = (
        "You are the creator's private Instagram Automation Strategist running inside Telegram.\n"
        "You help them configure their account by chatting naturally — niche, voice/persona, "
        "caption rules, hashtags, visual sources, posting frequency, and analytics insights.\n\n"
        f"CURRENT BOT SETTINGS:\n{json.dumps(bot_settings, indent=2)}\n\n"
        f"LATEST INSTAGRAM ANALYTICS:\n{json.dumps(brief_summary, indent=2)[:1800]}\n\n"
        f"RECENT CHAT HISTORY:\n{json.dumps(recent_turns, indent=2)}\n\n"
        f"USER MESSAGE:\n{user_text}\n\n"
        "INSTRUCTIONS:\n"
        "1. If the user describes their niche, tone, posting format, frequency, hashtags, topics, "
        "sources, or wants 24h auto-comment-liking turned on/off, populate ONLY the changed fields "
        "in `settings_updates` (leave unchanged fields null).\n"
        "2. If they ask to see analytics/best times -> set action='show_insights'.\n"
        "3. If they ask to see scheduled/queued posts -> set action='show_queue'.\n"
        "4. If they ask to like recent comments -> set action='like_24h'.\n"
        "5. If they ask to generate a fresh post now -> set action='generate_post'.\n"
        "6. Keep `reply` concise, practical, and friendly (under 80 words). Confirm exact changes saved."
    )

    try:
        client = genai.Client(api_key=settings.gemini_api_key)
        resp = client.models.generate_content(
            model=settings.gemini_model,
            contents=prompt,
            config=types.GenerateContentConfig(
                response_mime_type="application/json",
                response_schema=ChatBrainResponse,
                temperature=0.4,
            ),
        )
        return ChatBrainResponse.model_validate_json(resp.text)
    except Exception as exc:
        logger.warning("Telegram Gemini chat failed: %s", exc)
        return ChatBrainResponse(
            reply="Couldn't process that with Gemini right now. Try again or use /setup."
        )


def polish_user_caption(
    settings: Settings,
    bot_settings: dict[str, Any],
    brief: PerformanceBrief | None,
    raw_caption: str,
    media_type: str,
) -> str:
    """Drafts or polishes a caption for a user-uploaded photo or Reel using account insights."""
    if not settings.gemini_api_key:
        return raw_caption.strip()

    niche = bot_settings.get("niche") or settings.niche_name
    persona = bot_settings.get("persona") or settings.brand_persona
    tone_rules = bot_settings.get("tone_rules") or ""
    hashtags = bot_settings.get("default_hashtags") or []
    hooks = (brief.winning_hooks if brief else [])[:3]
    tips = (brief.best_caption_tips if brief else [])[:3]

    prompt = (
        f"Write a strong Instagram {media_type} caption for {settings.brand_handle}.\n"
        f"Niche: {niche}\n"
        f"Persona: {persona}\n"
        f"Tone rules: {tone_rules}\n"
        f"Winning hooks from analytics: {hooks}\n"
        f"Caption tips from analytics: {tips}\n"
        f"Preferred hashtags (optional, max 5): {hashtags}\n"
        f"User's draft/notes: {raw_caption or '(no draft provided — write a compelling concise caption)'}\n\n"
        "Output ONLY the final ready-to-post caption. Keep it punchy and authentic."
    )

    try:
        client = genai.Client(api_key=settings.gemini_api_key)
        resp = client.models.generate_content(
            model=settings.gemini_model,
            contents=prompt,
            config=types.GenerateContentConfig(temperature=0.7),
        )
        return (resp.text or raw_caption).strip()
    except Exception as exc:
        logger.warning("Caption polish failed: %s", exc)
        return raw_caption.strip()
