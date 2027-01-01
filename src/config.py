"""Environment configuration and generic niche settings loader with validation."""

from __future__ import annotations

import os
import tempfile
from pathlib import Path
from typing import Literal

from dotenv import load_dotenv
from pydantic import BaseModel, Field, field_validator


def _split_csv(raw: str | None) -> list[str]:
    if not raw:
        return []
    return [item.strip() for item in raw.split(",") if item.strip()]


class Settings(BaseModel):
    """Validated runtime settings for Vercel serverless execution."""

    project_root: Path
    assets_dir: Path
    luts_dir: Path
    fonts_dir: Path
    temp_dir: Path

    # Vercel Cron / Schedule & Webhook Auth
    cron_secret: str = ""
    webhook_verify_token: str = ""

    # Telegram Control Bot (conversational setup, uploads, approval queue, analytics)
    telegram_bot_token: str = ""
    telegram_chat_id: str = ""
    telegram_access_passkey: str = ""
    telegram_webhook_secret: str = ""
    require_telegram_approval: bool = False
    autopost_paused: bool = False

    # Gemini AI (BYO Key)
    gemini_api_key: str = ""
    gemini_model: str = "gemini-3.1-flash-lite"
    gemini_imagen_model: str = "imagen-3.0-generate-002"

    # Meta / Instagram Graph API
    ig_access_token: str = ""
    ig_user_id: str = ""
    ig_username: str = ""
    meta_app_id: str = ""
    meta_app_secret: str = ""
    auto_refresh_token: bool = False
    graph_api_version: str = "v22.0"
    # "facebook" (graph.facebook.com, requires FB Page, supports /likes)
    # "instagram" (graph.instagram.com, zero FB Page needed, skips /likes)
    ig_api_host: Literal["facebook", "instagram"] = "facebook"

    # Automatic 24h Comment Liker (runs after every published Post or Reel)
    auto_like_comments_24h: bool = True

    # Supabase Storage (100% free, zero credit card)
    supabase_url: str = ""
    supabase_service_key: str = ""
    supabase_bucket: str = "autopilot"
    supabase_private_bucket: str = ""

    # Vercel Blob (zero-card default) or Cloudflare R2
    blob_read_write_token: str = ""
    r2_account_id: str = ""
    r2_access_key_id: str = ""
    r2_secret_access_key: str = ""
    r2_bucket_name: str = ""
    r2_state_bucket_name: str = ""
    r2_public_base_url: str = ""
    r2_state_key: str = "private/state.json"
    r2_brief_key: str = "private/performance_brief.json"
    r2_slides_prefix: str = "tmp/slides"

    # Post Format & Brand Display (generic; e.g. tweet-card carousels & Pinterest quote remix)
    display_name: str = ""
    avatar_url: str = ""
    character_prompt: str = ""
    quote_pinterest_boards: list[str] = Field(default_factory=list)
    enable_tweet_carousels: bool = False
    enable_quote_remix: bool = False
    posts_per_day: int = Field(default=4, ge=1, le=12)

    # Image Sourcing
    image_provider: Literal["auto", "pexels", "unsplash", "gemini", "pinterest"] = "auto"
    pexels_api_key: str = ""
    unsplash_access_key: str = ""
    pinterest_boards: list[str] = Field(default_factory=list)

    # Generic Niche & Creative Strategy (override via Telegram chat or env vars)
    niche_name: str = "Creator Content"
    brand_handle: str = "@yourhandle"
    brand_persona: str = (
        "An authentic, concise creator sharing valuable, relatable posts tailored to their audience."
    )
    rss_feeds: list[str] = Field(default_factory=list)
    subreddits: list[str] = Field(default_factory=list)
    topic_seeds: list[str] = Field(default_factory=list)

    # Visual Finishing
    lut_filename: str = ""
    desaturation_factor: float = Field(default=1.0, ge=0.0, le=1.5)
    vignette_strength: float = Field(default=0.22, ge=0.0, le=1.0)
    grain_intensity: float = Field(default=0.014, ge=0.0, le=0.2)
    min_post_interval_hours: float = Field(default=3.5, ge=0.0, le=168.0)

    @field_validator("graph_api_version")
    @classmethod
    def _validate_graph_version(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned.startswith("v"):
            cleaned = f"v{cleaned}"
        return cleaned

    @field_validator("brand_handle")
    @classmethod
    def _normalize_handle(cls, value: str) -> str:
        cleaned = value.strip()
        if cleaned and not cleaned.startswith("@"):
            return f"@{cleaned}"
        return cleaned or "@yourhandle"

    @property
    def graph_base_url(self) -> str:
        host = "graph.instagram.com" if self.ig_api_host == "instagram" else "graph.facebook.com"
        return f"https://{host}/{self.graph_api_version}"

    @property
    def effective_state_bucket(self) -> str:
        return self.r2_state_bucket_name or self.r2_bucket_name

    def has_ig_credentials(self) -> bool:
        return bool(self.ig_access_token and self.ig_user_id)

    def has_supabase_credentials(self) -> bool:
        return bool(self.supabase_url and self.supabase_service_key)

    def has_blob_credentials(self) -> bool:
        return bool(self.blob_read_write_token)

    def has_r2_credentials(self) -> bool:
        return bool(
            self.r2_account_id
            and self.r2_access_key_id
            and self.r2_secret_access_key
            and self.r2_bucket_name
            and self.r2_public_base_url
        )

    def has_storage_credentials(self) -> bool:
        return (
            self.has_supabase_credentials()
            or self.has_blob_credentials()
            or self.has_r2_credentials()
        )

    def validate_live_requirements(self) -> None:
        missing: list[str] = []
        if not self.gemini_api_key:
            missing.append("GEMINI_API_KEY")
        if not self.ig_access_token:
            missing.append("IG_ACCESS_TOKEN")
        if not self.ig_user_id:
            missing.append("IG_USER_ID")
        if not self.has_storage_credentials():
            missing.append("SUPABASE_URL/SUPABASE_SERVICE_KEY (or BLOB_READ_WRITE_TOKEN / R2_*)")
        if missing:
            raise ValueError(
                "Missing required environment variables for live publishing: "
                + ", ".join(missing)
            )


def load_settings(
    env_file: str | Path | None = None,
    project_root: Path | None = None,
) -> Settings:
    """Loads environment variables and returns a validated Settings object."""
    if env_file is not None:
        load_dotenv(dotenv_path=Path(env_file), override=False)
    else:
        load_dotenv(override=False)

    root = (project_root or Path(__file__).resolve().parent.parent).resolve()
    temp_base = Path(os.environ.get("TEMP_DIR") or tempfile.gettempdir()) / "insta_autopilot"

    provider_raw = os.environ.get("IMAGE_PROVIDER", "auto").strip().lower()
    if provider_raw not in {"auto", "pexels", "unsplash", "gemini", "pinterest"}:
        provider_raw = "auto"

    ig_username = os.environ.get("IG_USERNAME", "").strip().lstrip("@")
    default_handle = f"@{ig_username}" if ig_username else "@yourhandle"

    return Settings(
        project_root=root,
        assets_dir=root / "assets",
        luts_dir=root / "assets" / "luts",
        fonts_dir=root / "assets" / "fonts",
        temp_dir=temp_base,
        cron_secret=os.environ.get("CRON_SECRET", "").strip(),
        webhook_verify_token=os.environ.get("WEBHOOK_VERIFY_TOKEN", "").strip(),
        telegram_bot_token=os.environ.get("TELEGRAM_BOT_TOKEN", "").strip(),
        telegram_chat_id=os.environ.get("TELEGRAM_CHAT_ID", "").strip(),
        telegram_access_passkey=os.environ.get("TELEGRAM_ACCESS_PASSKEY", "").strip(),
        telegram_webhook_secret=os.environ.get("TELEGRAM_WEBHOOK_SECRET", "").strip(),
        require_telegram_approval=os.environ.get("REQUIRE_TELEGRAM_APPROVAL", "false").strip().lower()
        in {"1", "true", "yes", "on"},
        autopost_paused=os.environ.get("AUTOPOST_PAUSED", "false").strip().lower()
        in {"1", "true", "yes", "on"},
        gemini_api_key=os.environ.get("GEMINI_API_KEY", "").strip(),
        gemini_model=os.environ.get("GEMINI_MODEL", "gemini-3.1-flash-lite").strip()
        or "gemini-3.1-flash-lite",
        gemini_imagen_model=os.environ.get("GEMINI_IMAGEN_MODEL", "imagen-3.0-generate-002").strip()
        or "imagen-3.0-generate-002",
        ig_access_token=os.environ.get("IG_ACCESS_TOKEN", "").strip(),
        ig_user_id=os.environ.get("IG_USER_ID", "").strip(),
        ig_username=ig_username,
        meta_app_id=os.environ.get("META_APP_ID", "").strip(),
        meta_app_secret=os.environ.get("META_APP_SECRET", "").strip(),
        auto_refresh_token=os.environ.get("AUTO_REFRESH_TOKEN", "false").strip().lower()
        in {"1", "true", "yes", "on"},
        graph_api_version=os.environ.get("GRAPH_API_VERSION", "v22.0").strip() or "v22.0",
        ig_api_host=(
            "instagram"
            if os.environ.get("IG_API_HOST", "facebook").strip().lower() == "instagram"
            else "facebook"
        ),
        auto_like_comments_24h=os.environ.get("AUTO_LIKE_COMMENTS_24H", "true").strip().lower()
        in {"1", "true", "yes", "on"},
        supabase_url=os.environ.get("SUPABASE_URL", "").strip().rstrip("/"),
        supabase_service_key=os.environ.get("SUPABASE_SERVICE_KEY", "").strip(),
        supabase_bucket=os.environ.get("SUPABASE_BUCKET", "autopilot").strip() or "autopilot",
        supabase_private_bucket=os.environ.get("SUPABASE_PRIVATE_BUCKET", "").strip(),
        blob_read_write_token=os.environ.get("BLOB_READ_WRITE_TOKEN", "").strip(),
        r2_account_id=os.environ.get("R2_ACCOUNT_ID", "").strip(),
        r2_access_key_id=os.environ.get("R2_ACCESS_KEY_ID", "").strip(),
        r2_secret_access_key=os.environ.get("R2_SECRET_ACCESS_KEY", "").strip(),
        r2_bucket_name=os.environ.get("R2_BUCKET_NAME", "").strip(),
        r2_state_bucket_name=os.environ.get("R2_STATE_BUCKET_NAME", "").strip(),
        r2_public_base_url=os.environ.get("R2_PUBLIC_BASE_URL", "").strip().rstrip("/"),
        r2_state_key=os.environ.get("R2_STATE_KEY", "private/state.json").strip() or "private/state.json",
        r2_brief_key=os.environ.get("R2_BRIEF_KEY", "private/performance_brief.json").strip()
        or "private/performance_brief.json",
        r2_slides_prefix=os.environ.get("R2_SLIDES_PREFIX", "tmp/slides").strip("/") or "tmp/slides",
        image_provider=provider_raw,  # type: ignore[arg-type]
        display_name=os.environ.get("DISPLAY_NAME", "").strip(),
        avatar_url=os.environ.get("AVATAR_URL", "").strip(),
        character_prompt=os.environ.get("CHARACTER_PROMPT", "").strip(),
        quote_pinterest_boards=_split_csv(os.environ.get("QUOTE_PINTEREST_BOARDS")),
        enable_tweet_carousels=os.environ.get("ENABLE_TWEET_CAROUSELS", "false").strip().lower()
        in {"1", "true", "yes", "on"},
        enable_quote_remix=os.environ.get("ENABLE_QUOTE_REMIX", "false").strip().lower()
        in {"1", "true", "yes", "on"},
        posts_per_day=int(os.environ.get("POSTS_PER_DAY", "4") or "4"),
        pexels_api_key=os.environ.get("PEXELS_API_KEY", "").strip(),
        unsplash_access_key=os.environ.get("UNSPLASH_ACCESS_KEY", "").strip(),
        pinterest_boards=_split_csv(os.environ.get("PINTEREST_BOARDS")),
        niche_name=os.environ.get("NICHE_NAME", "Creator Content").strip() or "Creator Content",
        brand_handle=os.environ.get("BRAND_HANDLE", default_handle).strip(),
        brand_persona=os.environ.get(
            "BRAND_PERSONA",
            "An authentic, concise creator sharing valuable, relatable posts tailored to their audience.",
        ).strip(),
        rss_feeds=_split_csv(os.environ.get("RSS_FEEDS")),
        subreddits=_split_csv(os.environ.get("SUBREDDITS")),
        topic_seeds=_split_csv(os.environ.get("TOPIC_SEEDS")),
        lut_filename=os.environ.get("LUT_FILENAME", "").strip(),
        desaturation_factor=float(os.environ.get("DESATURATION_FACTOR", "1.0")),
        vignette_strength=float(os.environ.get("VIGNETTE_STRENGTH", "0.22")),
        grain_intensity=float(os.environ.get("GRAIN_INTENSITY", "0.014")),
        min_post_interval_hours=float(os.environ.get("MIN_POST_INTERVAL_HOURS", "3.5")),
    )
