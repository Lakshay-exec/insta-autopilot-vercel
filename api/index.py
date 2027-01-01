"""FastAPI serverless entrypoint for Vercel (/api/autopost, /api/webhook, /api/health)."""

from __future__ import annotations

import hmac
import json
import logging
import re
import sys
import uuid
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Literal

from fastapi import FastAPI, Header, HTTPException, Query, Request
from fastapi.responses import PlainTextResponse

# Ensure project root is importable when Vercel executes api/index.py
_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from src.color_grade import GradedVisual, grade_image  # noqa: E402
from src.comment_replier import (  # noqa: E402
    handle_webhook_comments,
    like_recent_comments_24h,
    verify_meta_signature,
)
from src.config import Settings, load_settings  # noqa: E402
from src.content_planner import (  # noqa: E402
    PostPackage,
    SlideContent,
    build_offline_sample_package,
    plan_batch_singles,
    plan_post,
)
from src.image_sourcing import compute_image_dhash, source_visuals_for_slides  # noqa: E402
from src.insights import (  # noqa: E402
    PerformanceBrief,
    audit_performance,
    build_default_brief,
    pick_best_posting_time,
)
from src.publisher import (  # noqa: E402
    auto_refresh_ig_token,
    get_active_ig_token,
    publish_carousel_post,
    publish_reel_post,
    publish_single_post,
    resolve_instagram_user_id,
)
from src.renderer import render_post_slides, render_slide_image  # noqa: E402
from src.storage import create_storage, default_state  # noqa: E402
from src.telegram_bot import (  # noqa: E402
    SAMPLE_STYLE_MATRIX,
    answer_callback_query,
    delete_messages,
    download_telegram_file,
    edit_message_reply_markup,
    edit_message_text,
    main_menu_keyboard,
    send_draft_for_approval,
    send_indexed_batch,
    send_message,
    setup_menu_keyboard,
    slide_picker_keyboard,
)
from src.telegram_brain import handle_chat_message, polish_user_caption  # noqa: E402
from src.trends import collect_daily_trends, record_topic_in_state  # noqa: E402
from src.tweet_card import render_tweet_carousel  # noqa: E402
from src.quote_remix import (  # noqa: E402
    extract_quote_from_pin,
    fetch_pinterest_quote_pins,
    generate_character_image,
    generate_fresh_quote,
    render_quote_overlay_slide,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("insta-autopilot-vercel")

app = FastAPI(
    title="insta-autopilot-vercel",
    version="1.0.0",
    description="Serverless Instagram editorial automation on Vercel.",
)


def _authorize_cron(authorization: str | None, settings: Settings, dry_run: bool) -> None:
    if not settings.cron_secret:
        if dry_run:
            return
        raise HTTPException(status_code=500, detail="CRON_SECRET is not configured.")
    expected = f"Bearer {settings.cron_secret}"
    if not authorization or not hmac.compare_digest(authorization.strip(), expected):
        raise HTTPException(status_code=401, detail="Unauthorized cron request.")


def _cooldown_active(state: dict[str, Any], min_interval_hours: float, force: bool) -> bool:
    if force or min_interval_hours <= 0:
        return False
    last_raw = state.get("last_post_at")
    if not last_raw:
        return False
    try:
        last_dt = datetime.fromisoformat(str(last_raw).replace("Z", "+00:00"))
        elapsed_h = (datetime.now(timezone.utc) - last_dt).total_seconds() / 3600.0
        return elapsed_h < min_interval_hours
    except ValueError:
        return False


def _apply_bot_settings(settings: Settings, state: dict[str, Any]) -> Settings:
    """Merges in-bot user configuration (learned from Telegram chat / /setup) into runtime Settings."""
    bot_cfg = state.get("bot_settings") or {}
    updates: dict[str, Any] = {}
    if bot_cfg.get("niche"):
        updates["niche_name"] = str(bot_cfg["niche"]).strip()
    if bot_cfg.get("persona"):
        updates["brand_persona"] = str(bot_cfg["persona"]).strip()
    if isinstance(bot_cfg.get("subreddits"), list) and bot_cfg["subreddits"]:
        updates["subreddits"] = [str(s).strip() for s in bot_cfg["subreddits"] if str(s).strip()]
    if isinstance(bot_cfg.get("rss_feeds"), list) and bot_cfg["rss_feeds"]:
        updates["rss_feeds"] = [str(u).strip() for u in bot_cfg["rss_feeds"] if str(u).strip()]
    if isinstance(bot_cfg.get("topic_seeds"), list) and bot_cfg["topic_seeds"]:
        updates["topic_seeds"] = [str(t).strip() for t in bot_cfg["topic_seeds"] if str(t).strip()]
    if "auto_like_comments_24h" in bot_cfg:
        updates["auto_like_comments_24h"] = bool(bot_cfg["auto_like_comments_24h"])
    if bot_cfg.get("ig_user_id") and not settings.ig_user_id:
        updates["ig_user_id"] = str(bot_cfg["ig_user_id"]).strip()
    if bot_cfg.get("ig_username") and not settings.ig_username:
        uname = str(bot_cfg["ig_username"]).strip().lstrip("@")
        updates["ig_username"] = uname
        updates["brand_handle"] = f"@{uname}"
    if state.get("active_ig_token") and not settings.ig_access_token:
        updates["ig_access_token"] = str(state["active_ig_token"]).strip()
    return settings.model_copy(update=updates) if updates else settings


def _slot_theme(slot: int | None, theme: str | None) -> str | None:
    """Generic slot theme passthrough — zero hardcoded niche topics."""
    return theme


def _maybe_like_24h_after_publish(settings: Settings, state: dict[str, Any]) -> dict[str, Any]:
    """Automatically likes every comment from the past 24h whenever a post or Reel publishes."""
    bot_cfg = state.get("bot_settings") or {}
    enabled = bool(bot_cfg.get("auto_like_comments_24h", settings.auto_like_comments_24h))
    if not enabled or not settings.has_ig_credentials():
        return {"status": "disabled_or_unconfigured", "newly_liked": 0}
    try:
        return like_recent_comments_24h(settings, state, lookback_hours=24.0)
    except Exception as exc:
        logger.warning("24h auto-comment-liker sweep failed: %s", exc)
        return {"status": "error", "reason": str(exc), "newly_liked": 0}


def _publish_scheduled_upload(
    settings: Settings,
    storage: Any,
    state: dict[str, Any],
    upload: dict[str, Any],
    active_token: str,
) -> dict[str, Any]:
    """Publishes a user-uploaded photo or Reel from Telegram and runs the 24h comment liker."""
    media_url = str(upload.get("media_url") or "")
    if not media_url:
        raise ValueError(f"Scheduled upload {upload.get('upload_id')} missing media_url.")
    caption = str(upload.get("caption") or "").strip()
    media_type = str(upload.get("media_type") or "photo").lower()
    try:
        if media_type == "reel":
            pub_res = publish_reel_post(
                ig_user_id=settings.ig_user_id,
                token=active_token,
                graph_base_url=settings.graph_base_url,
                video_url=media_url,
                caption=caption,
                is_ai_generated=False,
            )
        else:
            pub_res = publish_single_post(
                ig_user_id=settings.ig_user_id,
                token=active_token,
                graph_base_url=settings.graph_base_url,
                image_url=media_url,
                caption=caption,
                is_ai_generated=False,
            )
    finally:
        if storage is not None and upload.get("media_key"):
            storage.delete_objects([str(upload["media_key"])])

    state["last_post_at"] = pub_res.published_at
    history = list(state.get("published_posts") or [])
    history.append(
        {
            "media_id": pub_res.media_id,
            "post_type": pub_res.post_type,
            "slide_count": 1,
            "topic_title": caption[:60] or "Manual upload",
            "published_at": pub_res.published_at,
            "source": "telegram_upload",
        }
    )
    state["published_posts"] = history[-150:]
    state["scheduled_uploads"] = [
        u for u in state.get("scheduled_uploads", []) if u.get("upload_id") != upload.get("upload_id")
    ]
    like_stats = _maybe_like_24h_after_publish(settings, state)
    if storage is not None:
        storage.save_state(state)
    return {
        "status": "published",
        "upload_id": upload.get("upload_id"),
        "media_id": pub_res.media_id,
        "post_type": pub_res.post_type,
        "comment_likes_24h": like_stats,
    }


def _format_insights_text(brief: PerformanceBrief) -> str:
    hours_str = ", ".join(f"{h:02d}:00" for h in (brief.best_hours_utc or [13, 16, 18, 20]))
    fmt_str = (
        ", ".join(f"{k}: {v:.4f}" for k, v in brief.format_scores.items())
        if brief.format_scores
        else "Gathering data..."
    )
    hooks = "\n".join(f"• {h}" for h in brief.winning_hooks[:3]) or "• Post more to calibrate hooks"
    tips = "\n".join(f"• {t}" for t in brief.best_caption_tips[:3]) or "• Keep opening lines crisp"
    return (
        f"📊 **Instagram Analytics** ({brief.posts_analyzed} posts & Reels analyzed)\n"
        f"• Avg score: `{brief.avg_distribution_score:.4f}`\n"
        f"• Best posting hours (UTC): `{hours_str}`\n"
        f"• Format scores: {fmt_str}\n\n"
        f"**Winning Hooks:**\n{hooks}\n\n"
        f"**Caption Tips:**\n{tips}"
    )


def _build_post_artifacts(
    settings: Settings,
    state: dict[str, Any],
    storage: Any,
    slot: int | None = None,
    dry_run: bool = False,
    post_type: Literal["single", "carousel"] | None = None,
    sample_image: Path | None = None,
    theme: str | None = None,
    forced_style: tuple[str, str, str] | None = None,
    skip_insights_audit: bool = False,
) -> tuple[str, Path, PostPackage, list[Path], list[Any], list[GradedVisual]]:
    """Plans, sources visuals, color-grades, and renders slides into a temp run directory."""
    resolved_theme = _slot_theme(slot, theme)
    run_id = uuid.uuid4().hex[:10]
    work_dir = settings.temp_dir / run_id
    slides_out_dir = work_dir / "slides"
    cached_brief = storage.load_performance_brief() if storage is not None else None

    brief: PerformanceBrief
    if not skip_insights_audit and settings.has_ig_credentials() and settings.gemini_api_key:
        brief = audit_performance(settings, previous_brief=cached_brief)
        if storage is not None and not dry_run:
            storage.save_performance_brief(brief)
    else:
        brief = cached_brief or build_default_brief(settings.niche_name)

    trends = collect_daily_trends(
        settings=settings,
        state=state,
        allow_network=not (dry_run and not settings.gemini_api_key),
    )

    lesson_texts = [
        f"- {item.get('reason', '')} (avoid on {item.get('typography_style', '')}/{item.get('color_preset', '')})"
        for item in state.get("rejection_lessons", [])
        if item.get("reason")
    ]

    bot_cfg = state.get("bot_settings") or {}
    fmt_pref = str(bot_cfg.get("post_format", "")).strip().lower()
    effective_type = post_type
    if effective_type is None and fmt_pref in {"single", "carousel"}:
        effective_type = fmt_pref  # type: ignore[assignment]
    q_passes = int(bot_cfg.get("quality_passes", 1)) if settings.gemini_api_key else 1

    package: PostPackage
    if settings.gemini_api_key:
        package = plan_post(
            settings=settings,
            trends=trends,
            brief=brief,
            preferred_post_type=effective_type,
            theme=resolved_theme,
            recent_headlines=state.get("recent_headlines", []),
            rejection_lessons=lesson_texts or None,
            forced_style=forced_style,
            winning_patterns=state.get("winning_patterns") or None,
            compounding_stats=state.get("compounding_stats") or None,
            niche_override=str(bot_cfg.get("niche") or "") or None,
            quality_passes=q_passes,
        )
    elif dry_run:
        package = build_offline_sample_package(
            niche_name=settings.niche_name,
            post_type=post_type or "carousel",
        )
    else:
        raise ValueError("GEMINI_API_KEY is required in live mode.")

    used_image_ids = set(state.get("used_image_ids", []))
    banned_image_ids = set(state.get("banned_image_ids", []))
    banned_image_hashes = set(state.get("banned_image_hashes", []))
    sourced = source_visuals_for_slides(
        prompts=[f"{s.headline} | {s.visual_prompt}" for s in package.slides],
        settings=settings,
        work_dir=work_dir / "raw",
        used_ids=used_image_ids,
        sample_image=sample_image,
        allow_offline_fallback=True,
        rejection_lessons=lesson_texts or None,
        banned_ids=banned_image_ids,
        banned_hashes=banned_image_hashes,
    )
    if any(item.is_ai_generated for item in sourced):
        package.is_ai_generated = True

    graded_visuals: list[GradedVisual] = []
    for idx, src_item in enumerate(sourced, start=1):
        graded_visuals.append(
            grade_image(
                source=src_item.path,
                luts_dir=settings.luts_dir,
                lut_filename=settings.lut_filename,
                desaturation_factor=settings.desaturation_factor,
                vignette_strength=settings.vignette_strength,
                grain_intensity=settings.grain_intensity,
                output_path=work_dir / "graded" / f"graded_{idx:02d}.png",
                grain_seed=100 + idx,
                color_preset=package.color_preset,
            )
        )

    rendered_slides = render_post_slides(
        package=package,
        graded_visuals=graded_visuals,
        settings=settings,
        output_dir=slides_out_dir,
    )
    return run_id, work_dir, package, rendered_slides, sourced, graded_visuals


def create_and_send_draft(
    settings: Settings,
    storage: Any,
    state: dict[str, Any],
    slot: int | None,
    scheduled_date: str,
    post_type: Literal["single", "carousel"] | None = None,
    forced_style: tuple[str, str, str] | None = None,
    label: str = "",
) -> dict[str, Any]:
    """Generates a draft, stages its slides in storage, records it in state, and sends to Telegram."""
    run_id, _work_dir, package, rendered_slides, sourced, graded_visuals = _build_post_artifacts(
        settings=settings,
        state=state,
        storage=storage,
        slot=slot,
        dry_run=False,
        post_type=post_type,
        forced_style=forced_style,
        skip_insights_audit=True,
    )
    draft_id = uuid.uuid4().hex[:8]
    slide_keys: list[str] = []
    slide_urls: list[str] = []
    bg_keys: list[str] = []
    bg_urls: list[str] = []
    if storage is not None:
        for slide_path in rendered_slides:
            obj_key, pub_url = storage.upload_slide(slide_path, run_id=f"draft_{draft_id}")
            slide_keys.append(obj_key)
            slide_urls.append(pub_url)
        for gv in graded_visuals:
            if gv.background_path and gv.background_path.exists():
                bk, bu = storage.upload_slide(gv.background_path, run_id=f"bg_{draft_id}")
                bg_keys.append(bk)
                bg_urls.append(bu)

    draft: dict[str, Any] = {
        "draft_id": draft_id,
        "slot": slot or 1,
        "scheduled_date": scheduled_date,
        "status": "pending_approval",
        "post_type": package.post_type,
        "typography_style": package.typography_style,
        "color_preset": package.color_preset,
        "text_position": package.text_position,
        "topic_title": package.topic_title,
        "topic_url": package.topic_url,
        "caption": package.formatted_caption(),
        "is_ai_generated": package.is_ai_generated,
        "slide_urls": slide_urls,
        "slide_keys": slide_keys,
        "bg_urls": bg_urls,
        "bg_keys": bg_keys,
        "source_ids": [item.source_id for item in sourced],
        "headlines": [s.headline for s in package.slides],
        "visual_prompts": [s.visual_prompt for s in package.slides],
        "accent_tags": [s.accent_tag for s in package.slides],
        "telegram_message_id": None,
        "created_at": datetime.now(timezone.utc).isoformat(),
    }

    chat_id = settings.telegram_chat_id or str(state.get("telegram_chat_id") or "")
    if settings.telegram_bot_token and chat_id:
        sent = send_draft_for_approval(
            token=settings.telegram_bot_token,
            chat_id=chat_id,
            draft=draft,
            local_paths=None if slide_urls else rendered_slides,
            label=label,
        )
        if isinstance(sent, tuple):
            draft["telegram_message_id"] = sent[0]
            draft["telegram_message_ids"] = sent[1]
        else:
            draft["telegram_message_id"] = sent
            draft["telegram_message_ids"] = [sent]
        _schedule_auto_delete(state, chat_id, list(draft["telegram_message_ids"]), minutes=30)

    state["used_image_ids"] = (list(state.get("used_image_ids", [])) + draft["source_ids"])[-300:]
    state["recent_headlines"] = (list(state.get("recent_headlines", [])) + draft["headlines"])[-120:]
    record_topic_in_state(state, package.topic_title, package.topic_url)
    pending = list(state.get("pending_drafts", []))
    pending.append(draft)
    state["pending_drafts"] = pending[-40:]
    if storage is not None:
        storage.save_state(state)
    return draft


def generate_daily_20_batch(
    settings: Settings,
    storage: Any,
    state: dict[str, Any],
    scheduled_date: str,
    count: int = 20,
) -> dict[str, Any]:
    """
    Generates `count` (20) indexed single-post samples in parallel, stages them,
    sends them as numbered Telegram MediaGroups + 1 Selection Dialogue Box.
    """
    bot_cfg = state.get("bot_settings") or {}
    lesson_texts = [
        f"- {item.get('reason', '')}"
        for item in state.get("rejection_lessons", [])
        if item.get("reason")
    ]
    concepts = plan_batch_singles(
        settings=settings,
        count=count,
        recent_headlines=state.get("recent_headlines", []),
        rejection_lessons=lesson_texts or None,
        winning_patterns=state.get("winning_patterns") or None,
        niche_override=str(bot_cfg.get("niche") or "") or None,
    )

    batch_id = uuid.uuid4().hex[:8]
    work_dir = settings.temp_dir / f"batch_{batch_id}"
    used_ids = set(state.get("used_image_ids", []))
    banned_ids = set(state.get("banned_image_ids", []))
    banned_hashes = set(state.get("banned_image_hashes", []))

    sourced_list = source_visuals_for_slides(
        prompts=[f"{c.headline} | {c.visual_prompt}" for c in concepts],
        settings=settings,
        work_dir=work_dir / "raw",
        used_ids=used_ids,
        allow_offline_fallback=True,
        rejection_lessons=lesson_texts or None,
        banned_ids=banned_ids,
        banned_hashes=banned_hashes,
    )

    def _render_and_upload(idx_pair: tuple[int, Any, Any]) -> dict[str, Any]:
        num, concept, src_item = idx_pair
        graded = grade_image(
            source=src_item.path,
            luts_dir=settings.luts_dir,
            lut_filename=settings.lut_filename,
            desaturation_factor=settings.desaturation_factor,
            vignette_strength=settings.vignette_strength,
            grain_intensity=settings.grain_intensity,
            output_path=work_dir / "graded" / f"graded_{num:02d}.png",
            grain_seed=500 + num,
            color_preset=concept.color_preset,
        )
        slide_img = render_slide_image(
            slide=SlideContent(
                headline=concept.headline,
                body="",
                accent_tag="MINDSET",
                visual_prompt=concept.visual_prompt,
            ),
            visual=graded,
            settings=settings,
            post_type="single",
            slide_index=1,
            total_slides=1,
            typography_style="storybook_caps",
            text_position=concept.text_position,
        )
        out_p = work_dir / "slides" / f"sample_{num:02d}.png"
        out_p.parent.mkdir(parents=True, exist_ok=True)
        slide_img.save(out_p, format="PNG", optimize=True)

        slide_keys, slide_urls = [], []
        if storage is not None:
            sk, su = storage.upload_slide(out_p, run_id=f"b_{batch_id}_{num:02d}")
            slide_keys.append(sk)
            slide_urls.append(su)

        tags_fmt = " ".join(
            t if t.startswith("#") else f"#{t}" for t in (concept.hashtags or [])[:6]
        )
        full_caption = f"{concept.caption.strip()}\n\n{tags_fmt}".strip()
        return {
            "index": num,
            "draft_id": f"{batch_id}_{num:02d}",
            "post_type": "single",
            "typography_style": "storybook_caps",
            "color_preset": concept.color_preset,
            "text_position": concept.text_position,
            "topic_title": concept.headline,
            "caption": full_caption,
            "is_ai_generated": bool(src_item.is_ai_generated),
            "slide_urls": slide_urls,
            "slide_keys": slide_keys,
            "source_ids": [src_item.source_id],
            "headlines": [concept.headline],
            "visual_prompts": [concept.visual_prompt],
        }

    indexed_inputs = [
        (i, c, s) for i, (c, s) in enumerate(zip(concepts, sourced_list), start=1)
    ]
    with ThreadPoolExecutor(max_workers=5) as pool:
        batch_items = list(pool.map(_render_and_upload, indexed_inputs))
    batch_items.sort(key=lambda x: x["index"])

    # Clean up any leftover previous unpicked batch blobs
    old_batch = state.get("active_batch") or {}
    if old_batch and storage is not None:
        old_keys = [k for it in (old_batch.get("items") or []) for k in (it.get("slide_keys") or [])]
        if old_keys:
            storage.delete_objects(old_keys)

    chat_id = settings.telegram_chat_id or str(state.get("telegram_chat_id") or "")
    sent_msg_ids: list[int] = []
    if settings.telegram_bot_token and chat_id:
        sent_msg_ids = send_indexed_batch(
            token=settings.telegram_bot_token,
            chat_id=chat_id,
            batch_items=batch_items,
            scheduled_date=scheduled_date,
        )
        _schedule_auto_delete(state, chat_id, sent_msg_ids, minutes=30)

    state["active_batch"] = {
        "batch_id": batch_id,
        "scheduled_date": scheduled_date,
        "items": batch_items,
        "telegram_message_ids": sent_msg_ids,
        "created_at": datetime.now(timezone.utc).isoformat(),
    }
    state["last_batch_date"] = scheduled_date
    state["used_image_ids"] = (
        list(state.get("used_image_ids", [])) + [s.source_id for s in sourced_list]
    )[-400:]
    state["recent_headlines"] = (
        list(state.get("recent_headlines", [])) + [c.headline for c in concepts]
    )[-300:]
    if storage is not None:
        storage.save_state(state)
    return state["active_batch"]


def regenerate_carousel_slide(
    settings: Settings,
    storage: Any,
    state: dict[str, Any],
    draft: dict[str, Any],
    slide_num: int,
    reason: str,
) -> dict[str, Any]:
    """Replaces ONE pointed-out slide in a carousel draft, saves the lesson, and resends."""
    idx = slide_num - 1
    headlines = list(draft.get("headlines") or [])
    if idx < 0 or idx >= len(headlines):
        raise ValueError(f"Slide {slide_num} out of range for draft {draft.get('draft_id')}.")

    lessons = list(state.get("rejection_lessons", []))
    lessons.append(
        {
            "reason": f"[Slide {slide_num}] {reason}",
            "topic_title": draft.get("topic_title", ""),
            "typography_style": draft.get("typography_style", ""),
            "color_preset": draft.get("color_preset", ""),
            "created_at": datetime.now(timezone.utc).isoformat(),
        }
    )
    state["rejection_lessons"] = lessons[-25:]

    lesson_texts = [
        f"- {item.get('reason', '')}"
        for item in state.get("rejection_lessons", [])
        if item.get("reason")
    ]
    run_id = uuid.uuid4().hex[:10]
    work_dir = settings.temp_dir / run_id
    trends = collect_daily_trends(settings=settings, state=state, allow_network=False)

    new_headline = headlines[idx]
    visual_prompts = list(draft.get("visual_prompts") or [])
    new_vprompt = visual_prompts[idx] if idx < len(visual_prompts) else f"{new_headline} cinematic game art"
    accent_tags = list(draft.get("accent_tags") or [])
    new_tag = accent_tags[idx] if idx < len(accent_tags) else "MINDSET"

    if settings.gemini_api_key:
        fix_pkg = plan_post(
            settings=settings,
            trends=trends,
            brief=build_default_brief(settings.niche_name),
            preferred_post_type="single",
            theme=f"Rewrite ONLY this single slide (Slide {slide_num}) fixing user feedback: {reason}. Previous line: {new_headline}",
            recent_headlines=state.get("recent_headlines", []),
            rejection_lessons=lesson_texts,
            forced_style=(
                str(draft.get("typography_style", "bold_modern")),
                str(draft.get("color_preset", "cinematic_warm")),
                str(draft.get("text_position", "upper_center")),
            ),
        )
        new_headline = fix_pkg.slides[0].headline
        new_vprompt = fix_pkg.slides[0].visual_prompt
        new_tag = fix_pkg.slides[0].accent_tag

    used_ids = set(state.get("used_image_ids", []))
    sourced = source_visuals_for_slides(
        prompts=[f"{new_headline} | {new_vprompt}"],
        settings=settings,
        work_dir=work_dir / "raw",
        used_ids=used_ids,
        allow_offline_fallback=True,
        rejection_lessons=lesson_texts,
    )
    graded = grade_image(
        source=sourced[0].path,
        luts_dir=settings.luts_dir,
        lut_filename=settings.lut_filename,
        desaturation_factor=settings.desaturation_factor,
        vignette_strength=settings.vignette_strength,
        grain_intensity=settings.grain_intensity,
        output_path=work_dir / "graded" / f"graded_{slide_num:02d}.png",
        grain_seed=200 + slide_num,
        color_preset=str(draft.get("color_preset", "cinematic_warm")),
    )
    slide_img = render_slide_image(
        slide=SlideContent(headline=new_headline, body="", accent_tag=new_tag, visual_prompt=new_vprompt),
        visual=graded,
        settings=settings,
        post_type="carousel",
        slide_index=slide_num,
        total_slides=len(headlines),
        typography_style=str(draft.get("typography_style", "bold_modern")),
        text_position=str(draft.get("text_position", "upper_center")),
    )
    out_path = work_dir / "slides" / f"slide_{slide_num:02d}_{run_id[:4]}.png"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    slide_img.save(out_path, format="PNG", optimize=True)

    slide_keys = list(draft.get("slide_keys") or [])
    slide_urls = list(draft.get("slide_urls") or [])
    if storage is not None:
        old_key = slide_keys[idx] if idx < len(slide_keys) else None
        new_key, new_url = storage.upload_slide(out_path, run_id=f"draft_{draft['draft_id']}")
        if idx < len(slide_keys):
            slide_keys[idx] = new_key
        if idx < len(slide_urls):
            slide_urls[idx] = new_url
        if old_key:
            storage.delete_objects([old_key])

    headlines[idx] = new_headline
    if idx < len(visual_prompts):
        visual_prompts[idx] = new_vprompt
    draft["headlines"] = headlines
    draft["visual_prompts"] = visual_prompts
    draft["slide_keys"] = slide_keys
    draft["slide_urls"] = slide_urls
    draft["status"] = "pending_approval"
    state["used_image_ids"] = (list(state.get("used_image_ids", [])) + [sourced[0].source_id])[-300:]
    state["recent_headlines"] = (list(state.get("recent_headlines", [])) + [new_headline])[-120:]

    chat_id = settings.telegram_chat_id or str(state.get("telegram_chat_id") or "")
    if settings.telegram_bot_token and chat_id:
        sent = send_draft_for_approval(
            token=settings.telegram_bot_token,
            chat_id=chat_id,
            draft=draft,
            label=f"Updated Slide {slide_num} (lesson applied)",
        )
        if isinstance(sent, tuple):
            draft["telegram_message_id"] = sent[0]
            draft["telegram_message_ids"] = sent[1]
        else:
            draft["telegram_message_id"] = sent
            draft["telegram_message_ids"] = [sent]
        _schedule_auto_delete(state, chat_id, list(draft["telegram_message_ids"]), minutes=30)

    if storage is not None:
        storage.save_state(state)
    return draft


def generate_daily_20_batch(
    settings: Settings,
    storage: Any,
    state: dict[str, Any],
    scheduled_date: str,
    count: int = 20,
) -> dict[str, Any]:
    """
    Generates `count` (20) indexed single-post samples in parallel, stages them,
    sends them as numbered Telegram MediaGroups + 1 Selection Dialogue Box.
    """
    bot_cfg = state.get("bot_settings") or {}
    lesson_texts = [
        f"- {item.get('reason', '')}"
        for item in state.get("rejection_lessons", [])
        if item.get("reason")
    ]
    concepts = plan_batch_singles(
        settings=settings,
        count=count,
        recent_headlines=state.get("recent_headlines", []),
        rejection_lessons=lesson_texts or None,
        winning_patterns=state.get("winning_patterns") or None,
        niche_override=str(bot_cfg.get("niche") or "") or None,
    )

    batch_id = uuid.uuid4().hex[:8]
    work_dir = settings.temp_dir / f"batch_{batch_id}"
    used_ids = set(state.get("used_image_ids", []))
    banned_ids = set(state.get("banned_image_ids", []))
    banned_hashes = set(state.get("banned_image_hashes", []))

    sourced_list = source_visuals_for_slides(
        prompts=[f"{c.headline} | {c.visual_prompt}" for c in concepts],
        settings=settings,
        work_dir=work_dir / "raw",
        used_ids=used_ids,
        allow_offline_fallback=True,
        rejection_lessons=lesson_texts or None,
        banned_ids=banned_ids,
        banned_hashes=banned_hashes,
    )

    def _render_and_upload(idx_pair: tuple[int, Any, Any]) -> dict[str, Any]:
        num, concept, src_item = idx_pair
        graded = grade_image(
            source=src_item.path,
            luts_dir=settings.luts_dir,
            lut_filename=settings.lut_filename,
            desaturation_factor=settings.desaturation_factor,
            vignette_strength=settings.vignette_strength,
            grain_intensity=settings.grain_intensity,
            output_path=work_dir / "graded" / f"graded_{num:02d}.png",
            grain_seed=500 + num,
            color_preset=concept.color_preset,
        )
        slide_img = render_slide_image(
            slide=SlideContent(
                headline=concept.headline,
                body="",
                accent_tag="MINDSET",
                visual_prompt=concept.visual_prompt,
            ),
            visual=graded,
            settings=settings,
            post_type="single",
            slide_index=1,
            total_slides=1,
            typography_style="storybook_caps",
            text_position=concept.text_position,
        )
        out_p = work_dir / "slides" / f"sample_{num:02d}.png"
        out_p.parent.mkdir(parents=True, exist_ok=True)
        slide_img.save(out_p, format="PNG", optimize=True)

        slide_keys, slide_urls = [], []
        if storage is not None:
            sk, su = storage.upload_slide(out_p, run_id=f"b_{batch_id}_{num:02d}")
            slide_keys.append(sk)
            slide_urls.append(su)

        tags_fmt = " ".join(
            t if t.startswith("#") else f"#{t}" for t in (concept.hashtags or [])[:6]
        )
        full_caption = f"{concept.caption.strip()}\n\n{tags_fmt}".strip()
        return {
            "index": num,
            "draft_id": f"{batch_id}_{num:02d}",
            "post_type": "single",
            "typography_style": "storybook_caps",
            "color_preset": concept.color_preset,
            "text_position": concept.text_position,
            "topic_title": concept.headline,
            "caption": full_caption,
            "is_ai_generated": bool(src_item.is_ai_generated),
            "slide_urls": slide_urls,
            "slide_keys": slide_keys,
            "source_ids": [src_item.source_id],
            "headlines": [concept.headline],
            "visual_prompts": [concept.visual_prompt],
        }

    indexed_inputs = [
        (i, c, s) for i, (c, s) in enumerate(zip(concepts, sourced_list), start=1)
    ]
    with ThreadPoolExecutor(max_workers=5) as pool:
        batch_items = list(pool.map(_render_and_upload, indexed_inputs))
    batch_items.sort(key=lambda x: x["index"])

    # Clean up any leftover previous unpicked batch blobs
    old_batch = state.get("active_batch") or {}
    if old_batch and storage is not None:
        old_keys = [k for it in (old_batch.get("items") or []) for k in (it.get("slide_keys") or [])]
        if old_keys:
            storage.delete_objects(old_keys)

    chat_id = settings.telegram_chat_id or str(state.get("telegram_chat_id") or "")
    sent_msg_ids: list[int] = []
    if settings.telegram_bot_token and chat_id:
        sent_msg_ids = send_indexed_batch(
            token=settings.telegram_bot_token,
            chat_id=chat_id,
            batch_items=batch_items,
            scheduled_date=scheduled_date,
        )
        _schedule_auto_delete(state, chat_id, sent_msg_ids, minutes=30)

    state["active_batch"] = {
        "batch_id": batch_id,
        "scheduled_date": scheduled_date,
        "items": batch_items,
        "telegram_message_ids": sent_msg_ids,
        "created_at": datetime.now(timezone.utc).isoformat(),
    }
    state["last_batch_date"] = scheduled_date
    state["used_image_ids"] = (
        list(state.get("used_image_ids", [])) + [s.source_id for s in sourced_list]
    )[-400:]
    state["recent_headlines"] = (
        list(state.get("recent_headlines", [])) + [c.headline for c in concepts]
    )[-300:]
    if storage is not None:
        storage.save_state(state)
    return state["active_batch"]


def _publish_approved_draft(
    settings: Settings,
    storage: Any,
    state: dict[str, Any],
    draft: dict[str, Any],
    active_token: str,
) -> dict[str, Any]:
    """Publishes an approved draft's staged slide_urls to Instagram and cleans up."""
    slide_urls = list(draft.get("slide_urls") or [])
    if not slide_urls:
        raise ValueError(f"Approved draft {draft.get('draft_id')} has no slide URLs.")
    try:
        if draft.get("post_type") == "single":
            pub_result = publish_single_post(
                ig_user_id=settings.ig_user_id,
                token=active_token,
                graph_base_url=settings.graph_base_url,
                image_url=slide_urls[0],
                caption=draft["caption"],
                is_ai_generated=bool(draft.get("is_ai_generated", False)),
            )
        else:
            pub_result = publish_carousel_post(
                ig_user_id=settings.ig_user_id,
                token=active_token,
                graph_base_url=settings.graph_base_url,
                image_urls=slide_urls,
                caption=draft["caption"],
                is_ai_generated=bool(draft.get("is_ai_generated", False)),
            )
    finally:
        if storage is not None:
            del_keys = list(draft.get("slide_keys") or []) + list(draft.get("bg_keys") or [])
            if del_keys:
                storage.delete_objects(del_keys)

    state["last_post_at"] = pub_result.published_at
    published_history = list(state.get("published_posts", []))
    published_history.append(
        {
            "media_id": pub_result.media_id,
            "post_type": pub_result.post_type,
            "slide_count": pub_result.slide_count,
            "topic_title": draft.get("topic_title", ""),
            "published_at": pub_result.published_at,
            "slot": draft.get("slot"),
        }
    )
    state["published_posts"] = published_history[-100:]
    state["pending_drafts"] = [
        d for d in state.get("pending_drafts", []) if d.get("draft_id") != draft.get("draft_id")
    ]
    like_stats = _maybe_like_24h_after_publish(settings, state)
    if storage is not None:
        storage.save_state(state)
    return {
        "status": "published",
        "slot": draft.get("slot"),
        "draft_id": draft.get("draft_id"),
        "media_id": pub_result.media_id,
        "post_type": pub_result.post_type,
        "slide_count": pub_result.slide_count,
        "comment_likes_24h": like_stats,
    }


def execute_autopost(
    settings: Settings,
    slot: int | None = None,
    dry_run: bool = False,
    post_type: Literal["single", "carousel"] | None = None,
    sample_image: Path | None = None,
    force: bool = False,
    theme: str | None = None,
    mode: str | None = None,
) -> dict[str, Any]:
    """Runs the full research -> insights -> grade -> Pillow render -> R2 -> Graph API flow."""
    if settings.autopost_paused and not dry_run:
        return {"status": "paused", "slot": slot}

    storage = create_storage(settings)
    state = storage.load_state() if storage is not None else default_state()
    settings = _apply_bot_settings(settings, state)

    if not dry_run:
        settings.validate_live_requirements()

    bot_cfg = state.get("bot_settings") or {}
    posts_per_day = int(bot_cfg.get("posts_per_day") or settings.posts_per_day or 4)
    if settings.posts_per_day >= posts_per_day:
        posts_per_day = settings.posts_per_day
    if not dry_run and not force and slot is not None and slot > posts_per_day:
        return {"status": "skipped_daily_limit", "slot": slot, "posts_per_day": posts_per_day}

    if not dry_run and _cooldown_active(state, settings.min_post_interval_hours, force=force):
        return {"status": "skipped_cooldown", "slot": slot}

    active_token = get_active_ig_token(settings, state)
    if settings.has_ig_credentials():
        active_token = auto_refresh_ig_token(settings, state)
        resolved_ig_id = resolve_instagram_user_id(
            settings.ig_user_id, active_token, settings.graph_base_url
        )
        settings = settings.model_copy(
            update={"ig_user_id": resolved_ig_id, "ig_access_token": active_token}
        )

    # 24h Pre-Publish Telegram Approval Mode
    if settings.require_telegram_approval and not dry_run:
        assert storage is not None
        today_iso = datetime.now(timezone.utc).date().isoformat()
        tomorrow_iso = (datetime.now(timezone.utc).date() + timedelta(days=1)).isoformat()
        target_slot = slot or 1

        pending_list = list(state.get("pending_drafts", []))
        approved_due = [
            d
            for d in pending_list
            if d.get("status") == "approved"
            and (d.get("scheduled_date") or today_iso) <= today_iso
            and (slot is None or d.get("slot") == target_slot)
        ]
        if not approved_due:
            approved_due = [
                d
                for d in pending_list
                if d.get("status") == "approved" and (d.get("scheduled_date") or today_iso) <= today_iso
            ]

        publish_summary: dict[str, Any] = {"status": "no_approved_draft_due", "slot": target_slot}
        if approved_due:
            publish_summary = _publish_approved_draft(settings, storage, state, approved_due[0], active_token)

        queued_batch_count = 0
        if target_slot == 1 and state.get("last_batch_date") != tomorrow_iso:
            batch_res = generate_daily_20_batch(
                settings=settings,
                storage=storage,
                state=state,
                scheduled_date=tomorrow_iso,
            )
            queued_batch_count = len(batch_res.get("items") or [])

        return {
            **publish_summary,
            "queued_for_tomorrow": tomorrow_iso,
            "queued_batch_count": queued_batch_count,
        }

    # Generic Tweet-Card Carousel Mode (enabled via ENABLE_TWEET_CAROUSELS=true or ?mode=tweet_carousel)
    use_tweet_mode = (
        mode == "tweet_carousel"
        or (
            mode is None
            and settings.enable_tweet_carousels
            and slot is not None
            and (slot % 2 == 1)
        )
    )
    if use_tweet_mode:
        run_id = uuid.uuid4().hex[:10]
        slides_out_dir = settings.temp_dir / run_id / "slides"
        cached_brief = storage.load_performance_brief() if storage is not None else None
        brief = cached_brief or build_default_brief(settings.niche_name)
        trends = collect_daily_trends(settings=settings, state=state, allow_network=False)
        package = plan_post(
            settings=settings,
            trends=trends,
            brief=brief,
            preferred_post_type="carousel",
            recent_headlines=state.get("recent_headlines", []),
            niche_override=settings.niche_name,
            quality_passes=1,
        )
        slide_texts = [s.headline.strip() for s in package.slides if s.headline.strip()][:7]
        if not slide_texts:
            slide_texts = [package.topic_title]
        display = settings.display_name or settings.brand_handle.lstrip("@").split(".")[0].capitalize()
        avatar_url = settings.avatar_url
        if not avatar_url and active_token and settings.ig_user_id:
            try:
                import requests as _req
                _pic_res = _req.get(
                    f"{settings.graph_base_url}/{settings.ig_user_id}",
                    params={"fields": "profile_picture_url", "access_token": active_token},
                    timeout=10,
                )
                if _pic_res.ok:
                    avatar_url = str(_pic_res.json().get("profile_picture_url") or "")
            except Exception as _exc:
                logger.debug("Could not fetch IG profile_picture_url: %s", _exc)
        rendered_slides = render_tweet_carousel(
            slides=slide_texts,
            display_name=display,
            handle=settings.brand_handle,
            settings=settings,
            output_dir=slides_out_dir,
            avatar_url=avatar_url,
        )
        caption = package.formatted_caption()
        if dry_run:
            return {
                "status": "dry_run_complete",
                "mode": "tweet_carousel",
                "slide_count": len(rendered_slides),
                "slides": slide_texts,
                "caption": caption,
            }
        assert storage is not None
        uploaded_keys: list[str] = []
        public_urls: list[str] = []
        try:
            for sp in rendered_slides:
                ok, pu = storage.upload_slide(sp, run_id=run_id)
                uploaded_keys.append(ok)
                public_urls.append(pu)
            pub_res = publish_carousel_post(
                ig_user_id=settings.ig_user_id,
                token=active_token,
                graph_base_url=settings.graph_base_url,
                image_urls=public_urls,
                caption=caption,
                is_ai_generated=False,
            )
        finally:
            storage.delete_objects(uploaded_keys)
        state["last_post_at"] = pub_res.published_at
        state["recent_headlines"] = (list(state.get("recent_headlines", [])) + slide_texts)[-120:]
        published_history = list(state.get("published_posts", []))
        published_history.append(
            {
                "media_id": pub_res.media_id,
                "post_type": "tweet_carousel",
                "slide_count": len(public_urls),
                "topic_title": package.topic_title,
                "published_at": pub_res.published_at,
                "slot": slot,
            }
        )
        state["published_posts"] = published_history[-150:]
        like_stats = _maybe_like_24h_after_publish(settings, state)
        storage.save_state(state)
        return {
            "status": "published",
            "mode": "tweet_carousel",
            "slot": slot,
            "media_id": pub_res.media_id,
            "post_type": "carousel",
            "slide_count": len(public_urls),
            "caption": caption,
            "slides": slide_texts,
            "comment_likes_24h": like_stats,
        }

    # Generic Pinterest Quote-Remix Mode (exact quote + optional credit + fresh Gemini character image)
    use_quote_remix = (
        mode == "quote_remix"
        or (
            mode is None
            and settings.enable_quote_remix
            and slot is not None
            and (slot % 2 == 0)
        )
    )
    if use_quote_remix:
        run_id = uuid.uuid4().hex[:10]
        work_dir = settings.temp_dir / run_id
        seen_pins = set(state.get("seen_quote_pin_ids") or [])
        boards = settings.quote_pinterest_boards or settings.pinterest_boards
        extracted = None
        used_pin_id = ""
        if boards:
            for pin in fetch_pinterest_quote_pins(boards, seen_ids=seen_pins)[:6]:
                extracted = extract_quote_from_pin(pin, settings)
                if extracted is not None:
                    used_pin_id = pin["id"]
                    break
        if extracted is None:
            extracted = generate_fresh_quote(settings, recent_quotes=state.get("recent_headlines", []))

        recent_char_keys = list(state.get("recent_character_keys") or [])
        bg_path, used_char_key = generate_character_image(
            extracted.scene_prompt,
            settings,
            work_dir / "char_bg.png",
            storage=storage,
            recent_char_keys=set(recent_char_keys),
        )
        if used_char_key:
            recent_char_keys.append(used_char_key)
            state["recent_character_keys"] = recent_char_keys[-6:]
        final_slide = render_quote_overlay_slide(
            bg_image_path=bg_path,
            quote=extracted.quote,
            credit=extracted.credit,
            handle=settings.brand_handle,
            settings=settings,
            out_path=work_dir / "quote_remix.png",
        )
        tags = " ".join(
            h if h.startswith("#") else f"#{h}"
            for h in (extracted.hashtags or [])[:6]
        )
        caption = f"{extracted.caption.strip()}\n\n{tags}".strip() if tags else extracted.caption.strip()
        if dry_run:
            return {
                "status": "dry_run_complete",
                "mode": "quote_remix",
                "quote": extracted.quote,
                "credit": extracted.credit,
                "source_pin_id": used_pin_id or None,
                "caption": caption,
            }
        assert storage is not None
        obj_key, pub_url = storage.upload_slide(final_slide, run_id=run_id)
        try:
            pub_res = publish_single_post(
                ig_user_id=settings.ig_user_id,
                token=active_token,
                graph_base_url=settings.graph_base_url,
                image_url=pub_url,
                caption=caption,
                is_ai_generated=True,
            )
        finally:
            storage.delete_objects([obj_key])
        if used_pin_id:
            state["seen_quote_pin_ids"] = (list(seen_pins) + [used_pin_id])[-400:]
        state["last_post_at"] = pub_res.published_at
        state["recent_headlines"] = (list(state.get("recent_headlines", [])) + [extracted.quote])[-120:]
        published_history = list(state.get("published_posts", []))
        published_history.append(
            {
                "media_id": pub_res.media_id,
                "post_type": "quote_remix",
                "slide_count": 1,
                "topic_title": extracted.quote[:60],
                "published_at": pub_res.published_at,
                "slot": slot,
            }
        )
        state["published_posts"] = published_history[-150:]
        like_stats = _maybe_like_24h_after_publish(settings, state)
        storage.save_state(state)
        return {
            "status": "published",
            "mode": "quote_remix",
            "slot": slot,
            "media_id": pub_res.media_id,
            "quote": extracted.quote,
            "credit": extracted.credit,
            "source_pin_id": used_pin_id or None,
            "caption": caption,
            "comment_likes_24h": like_stats,
        }

    run_id, work_dir, package, rendered_slides, sourced, _graded = _build_post_artifacts(
        settings=settings,
        state=state,
        storage=storage,
        slot=slot,
        dry_run=dry_run,
        post_type=post_type,
        sample_image=sample_image,
        theme=theme,
    )
    slides_out_dir = work_dir / "slides"
    used_image_ids = set(state.get("used_image_ids", []))

    if dry_run:
        (work_dir / "post_package.json").write_text(
            package.model_dump_json(indent=2), encoding="utf-8"
        )
        return {
            "status": "dry_run_complete",
            "slot": slot,
            "post_type": package.post_type,
            "topic_title": package.topic_title,
            "slides": [str(p) for p in rendered_slides],
            "output_dir": str(slides_out_dir),
        }

    assert storage is not None
    uploaded_keys: list[str] = []
    public_urls: list[str] = []

    try:
        for slide_path in rendered_slides:
            obj_key, pub_url = storage.upload_slide(slide_path, run_id=run_id)
            uploaded_keys.append(obj_key)
            public_urls.append(pub_url)

        caption = package.formatted_caption()
        if package.post_type == "single":
            pub_result = publish_single_post(
                ig_user_id=settings.ig_user_id,
                token=active_token,
                graph_base_url=settings.graph_base_url,
                image_url=public_urls[0],
                caption=caption,
                is_ai_generated=package.is_ai_generated,
            )
        else:
            pub_result = publish_carousel_post(
                ig_user_id=settings.ig_user_id,
                token=active_token,
                graph_base_url=settings.graph_base_url,
                image_urls=public_urls,
                caption=caption,
                is_ai_generated=package.is_ai_generated,
            )
    finally:
        storage.delete_objects(uploaded_keys)

    record_topic_in_state(state, package.topic_title, package.topic_url)
    state["last_post_at"] = pub_result.published_at
    state["used_image_ids"] = (list(used_image_ids) + [item.source_id for item in sourced])[-300:]
    state["recent_headlines"] = (
        list(state.get("recent_headlines", [])) + [s.headline for s in package.slides]
    )[-120:]
    published_history = list(state.get("published_posts", []))
    published_history.append(
        {
            "media_id": pub_result.media_id,
            "post_type": pub_result.post_type,
            "slide_count": pub_result.slide_count,
            "topic_title": package.topic_title,
            "published_at": pub_result.published_at,
            "slot": slot,
        }
    )
    state["published_posts"] = published_history[-100:]
    like_stats = _maybe_like_24h_after_publish(settings, state)
    storage.save_state(state)

    return {
        "status": "published",
        "slot": slot,
        "media_id": pub_result.media_id,
        "post_type": pub_result.post_type,
        "comment_likes_24h": like_stats,
        "slide_count": pub_result.slide_count,
    }


@app.get("/api/health")
def health() -> dict[str, str]:
    settings = load_settings()
    if settings.telegram_bot_token and settings.has_storage_credentials():
        try:
            st = create_storage(settings)
            if st is not None:
                _sweep_expired_telegram_messages(settings, st, st.load_state())
        except Exception:
            pass
    return {
        "status": "ok",
        "service": "insta-autopilot-vercel",
        "graph_api_version": settings.graph_api_version,
        "timestamp": datetime.now(timezone.utc).isoformat(),
    }


@app.get("/api/autopost")
def autopost(
    authorization: str | None = Header(default=None),
    slot: int | None = Query(default=None, ge=1, le=12),
    dry_run: bool = Query(default=False),
    post_type: Literal["single", "carousel"] | None = Query(default=None),
    sample_image: str | None = Query(default=None),
    force: bool = Query(default=False),
    theme: str | None = Query(default=None),
    mode: str | None = Query(default=None),
) -> dict[str, Any]:
    settings = load_settings()
    _authorize_cron(authorization, settings, dry_run=dry_run)
    sample_path = Path(sample_image) if sample_image else None
    try:
        return execute_autopost(
            settings=settings,
            slot=slot,
            dry_run=dry_run,
            post_type=post_type,
            sample_image=sample_path,
            force=force,
            theme=theme,
            mode=mode,
        )
    except FileNotFoundError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        logger.exception("Autopost execution failed: %s", exc)
        raise HTTPException(status_code=500, detail="Autopost execution failed.") from exc


@app.get("/api/webhook")
def verify_webhook(
    hub_mode: str | None = Query(default=None, alias="hub.mode"),
    hub_verify_token: str | None = Query(default=None, alias="hub.verify_token"),
    hub_challenge: str | None = Query(default=None, alias="hub.challenge"),
) -> PlainTextResponse:
    settings = load_settings()
    if (
        hub_mode == "subscribe"
        and settings.webhook_verify_token
        and hub_verify_token
        and hmac.compare_digest(hub_verify_token, settings.webhook_verify_token)
    ):
        return PlainTextResponse(content=hub_challenge or "", status_code=200)
    raise HTTPException(status_code=403, detail="Webhook verification failed.")


@app.post("/api/webhook")
async def receive_webhook(
    request: Request,
    x_hub_signature_256: str | None = Header(default=None, alias="X-Hub-Signature-256"),
) -> dict[str, Any]:
    settings = load_settings()
    raw_body = await request.body()
    if not verify_meta_signature(raw_body, x_hub_signature_256, settings.meta_app_secret):
        raise HTTPException(status_code=401, detail="Invalid X-Hub-Signature-256.")

    try:
        payload = json.loads(raw_body.decode("utf-8"))
    except json.JSONDecodeError as exc:
        raise HTTPException(status_code=400, detail="Invalid JSON payload.") from exc

    results = handle_webhook_comments(payload, settings)
    return {"status": "EVENT_RECEIVED", "processed": results}


def _cleanup_ephemeral(
    token: str,
    chat_id: str,
    state: dict[str, Any],
    extra_ids: list[int] | None = None,
) -> None:
    """Deletes temporary status/prompt/user messages once their work is done."""
    if not token or not chat_id:
        return
    ids = list(state.get("ephemeral_message_ids") or [])
    if extra_ids:
        ids.extend(extra_ids)
    if ids:
        delete_messages(token, chat_id, list(dict.fromkeys(int(i) for i in ids if i)))
    state["ephemeral_message_ids"] = []


def _schedule_auto_delete(
    state: dict[str, Any],
    chat_id: str,
    msg_ids: list[int],
    minutes: int = 30,
) -> None:
    """Schedules Telegram messages for automatic deletion after `minutes`."""
    if not chat_id or not msg_ids:
        return
    delete_at = (datetime.now(timezone.utc) + timedelta(minutes=minutes)).isoformat()
    timed = list(state.get("timed_messages") or [])
    existing = {int(item.get("message_id", 0)) for item in timed}
    for mid in msg_ids:
        if mid and int(mid) not in existing:
            timed.append({"chat_id": str(chat_id), "message_id": int(mid), "delete_at": delete_at})
            existing.add(int(mid))
    state["timed_messages"] = timed[-120:]


def _sweep_expired_telegram_messages(
    settings: Settings,
    storage: Any,
    state: dict[str, Any],
) -> int:
    """Deletes any Telegram messages whose 30-minute TTL has expired."""
    token = settings.telegram_bot_token
    timed = list(state.get("timed_messages") or [])
    if not token or not timed:
        return 0
    now = datetime.now(timezone.utc)
    keep: list[dict[str, Any]] = []
    by_chat: dict[str, list[int]] = {}
    for item in timed:
        try:
            exp = datetime.fromisoformat(str(item.get("delete_at", "")).replace("Z", "+00:00"))
            if exp <= now:
                cid = str(item.get("chat_id") or "")
                mid = int(item.get("message_id") or 0)
                if cid and mid:
                    by_chat.setdefault(cid, []).append(mid)
                continue
        except Exception:
            pass
        keep.append(item)

    removed = 0
    for cid, mids in by_chat.items():
        delete_messages(token, cid, mids)
        removed += len(mids)
    if removed:
        state["timed_messages"] = keep
        if storage is not None:
            storage.save_state(state)
    return removed


def _track_ephemeral(state: dict[str, Any], resp: dict[str, Any] | None, chat_id: str = "") -> None:
    mid = ((resp or {}).get("result") or {}).get("message_id")
    if mid:
        ep = list(state.get("ephemeral_message_ids") or [])
        ep.append(int(mid))
        state["ephemeral_message_ids"] = ep[-30:]
        if chat_id:
            _schedule_auto_delete(state, chat_id, [int(mid)], minutes=30)


def _finalize_rejection_and_regenerate(
    settings: Settings,
    storage: Any,
    state: dict[str, Any],
    draft_id: str,
    reason_text: str,
    chat_id: str,
) -> dict[str, Any]:
    """Saves optional rejection feedback into compounding state, cleans up, and regenerates."""
    drafts = list(state.get("pending_drafts", []))
    rejected_draft = next((d for d in drafts if d.get("draft_id") == draft_id), None)
    clean_reason = reason_text.strip()
    if not clean_reason or clean_reason.lower() in {"skip", "/skip"}:
        clean_reason = "Avoid repeating this post's exact quote framing and image pairing."

    lessons = list(state.get("rejection_lessons", []))
    lessons.append(
        {
            "reason": clean_reason,
            "topic_title": (rejected_draft or {}).get("topic_title", ""),
            "typography_style": (rejected_draft or {}).get("typography_style", ""),
            "color_preset": (rejected_draft or {}).get("color_preset", ""),
            "created_at": datetime.now(timezone.utc).isoformat(),
        }
    )
    state["rejection_lessons"] = lessons[-60:]
    state["awaiting_rejection_draft_id"] = ""

    stats = dict(state.get("compounding_stats") or {})
    stats["rejected_count"] = int(stats.get("rejected_count", 0)) + 1
    stats["iteration"] = int(stats.get("iteration", 0)) + 1
    state["compounding_stats"] = stats

    if rejected_draft and storage is not None:
        del_keys = list(rejected_draft.get("slide_keys") or []) + list(rejected_draft.get("bg_keys") or [])
        if del_keys:
            storage.delete_objects(del_keys)
    state["pending_drafts"] = [d for d in drafts if d.get("draft_id") != draft_id]

    if settings.telegram_bot_token and chat_id:
        to_clean = list(state.get("cleanup_message_ids") or [])
        if rejected_draft:
            to_clean.extend(list(rejected_draft.get("telegram_message_ids") or []))
            if rejected_draft.get("telegram_message_id"):
                to_clean.append(int(rejected_draft["telegram_message_id"]))
        _cleanup_ephemeral(settings.telegram_bot_token, chat_id, state, extra_ids=to_clean)
    state["cleanup_message_ids"] = []

    if storage is not None:
        storage.save_state(state)

    replacement = create_and_send_draft(
        settings=settings,
        storage=storage,
        state=state,
        slot=(rejected_draft or {}).get("slot", 1),
        scheduled_date=(rejected_draft or {}).get(
            "scheduled_date",
            (datetime.now(timezone.utc).date() + timedelta(days=1)).isoformat(),
        ),
        label=f"Replacement Draft (Iter #{stats['iteration']})",
    )
    return {
        "ok": True,
        "status": "regenerated",
        "lesson": clean_reason,
        "replacement_draft_id": replacement["draft_id"],
    }


def _handle_specific_rejection(
    settings: Settings,
    storage: Any,
    state: dict[str, Any],
    draft: dict[str, Any],
    reason_mode: str,
    chat_id: str,
) -> dict[str, Any]:
    """
    Handles the 4 specific rejection actions:
      - ban_image: permanently bans source_ids, keeps same text, fetches a NEW image
      - font: keeps SAME image (bg_urls) & text, changes font & re-renders fast
      - text_mismatch: keeps SAME image (bg_urls), rewrites matching text & re-renders
      - regen_all: permanently bans source_ids, fetches NEW image + NEW text
    """
    import requests as _req
    from PIL import Image as _PILImage

    draft_id = str(draft.get("draft_id", ""))
    token = settings.telegram_bot_token

    if reason_mode in {"regen_all", "ban_image"}:
        banned = list(state.get("banned_image_ids", []))
        banned.extend(list(draft.get("source_ids") or []))
        state["banned_image_ids"] = list(dict.fromkeys(banned))[-1000:]
        b_hashes = list(state.get("banned_image_hashes", []))
        for u in list(draft.get("bg_urls") or draft.get("slide_urls") or []):
            try:
                r_img = _req.get(u, timeout=10)
                if r_img.ok and r_img.content:
                    import io as _io
                    with _PILImage.open(_io.BytesIO(r_img.content)) as im:
                        b_hashes.append(compute_image_dhash(im))
            except Exception:
                continue
        state["banned_image_hashes"] = list(dict.fromkeys(b_hashes))[-1000:]

    if reason_mode == "regen_all":
        return _finalize_rejection_and_regenerate(
            settings=settings,
            storage=storage,
            state=state,
            draft_id=draft_id,
            reason_text="Regenerate completely new image and quote",
            chat_id=chat_id,
        )

    run_id = uuid.uuid4().hex[:10]
    work_dir = settings.temp_dir / run_id
    headlines = list(draft.get("headlines") or [""])
    vprompts = list(draft.get("visual_prompts") or [headlines[0]])
    tags = list(draft.get("accent_tags") or ["MINDSET"] * len(headlines))

    if reason_mode == "ban_image":
        sourced = source_visuals_for_slides(
            prompts=[f"{h} | {vp}" for h, vp in zip(headlines, vprompts)],
            settings=settings,
            work_dir=work_dir / "raw",
            used_ids=set(state.get("used_image_ids", [])),
            allow_offline_fallback=True,
            banned_ids=set(state["banned_image_ids"]),
            banned_hashes=set(state.get("banned_image_hashes", [])),
        )
        graded_visuals = [
            grade_image(
                source=src.path,
                luts_dir=settings.luts_dir,
                lut_filename=settings.lut_filename,
                desaturation_factor=settings.desaturation_factor,
                vignette_strength=settings.vignette_strength,
                grain_intensity=settings.grain_intensity,
                output_path=work_dir / "graded" / f"graded_{i:02d}.png",
                grain_seed=300 + i,
                color_preset=str(draft.get("color_preset", "vivid_cinema")),
            )
            for i, src in enumerate(sourced, start=1)
        ]
        draft["source_ids"] = [s.source_id for s in sourced]
        state["used_image_ids"] = (list(state.get("used_image_ids", [])) + draft["source_ids"])[-400:]
    else:
        # Reuse the SAME background image(s) without fetching any new image!
        bg_urls = list(draft.get("bg_urls") or draft.get("slide_urls") or [])
        graded_visuals = []
        for i, bu in enumerate(bg_urls, start=1):
            bp = work_dir / "graded" / f"bg_{i:02d}.png"
            bp.parent.mkdir(parents=True, exist_ok=True)
            resp = _req.get(bu, timeout=15)
            resp.raise_for_status()
            bp.write_bytes(resp.content)
            with _PILImage.open(bp) as im:
                graded_visuals.append(GradedVisual(background=im.convert("RGB"), lut_used=None, background_path=bp))

        if reason_mode == "font":
            font_cycle = [
                "storybook_caps",
                "editorial_serif",
                "bold_modern",
                "poetic_italic",
                "cinematic_display",
                "minimal_mono",
            ]
            cur_font = str(draft.get("typography_style", "storybook_caps"))
            draft["typography_style"] = (
                font_cycle[(font_cycle.index(cur_font) + 1) % len(font_cycle)]
                if cur_font in font_cycle
                else "storybook_caps"
            )
        elif reason_mode == "text_mismatch":
            lessons = list(state.get("rejection_lessons", []))
            lessons.append(
                {
                    "reason": "Previous text mismatched the image used; write text that fits this exact scene/mood",
                    "topic_title": draft.get("topic_title", ""),
                    "typography_style": draft.get("typography_style", ""),
                    "color_preset": draft.get("color_preset", ""),
                    "created_at": datetime.now(timezone.utc).isoformat(),
                }
            )
            state["rejection_lessons"] = lessons[-60:]
            if settings.gemini_api_key:
                trends = collect_daily_trends(settings=settings, state=state, allow_network=False)
                pkg = plan_post(
                    settings=settings,
                    trends=trends,
                    brief=build_default_brief(settings.niche_name),
                    preferred_post_type=str(draft.get("post_type", "single")),  # type: ignore[arg-type]
                    theme=f"Keep the exact visual scene ({vprompts[0]}), rewrite a sharper quote that matches it.",
                    recent_headlines=state.get("recent_headlines", []),
                    rejection_lessons=[l["reason"] for l in lessons[-8:]],
                    forced_style=(
                        str(draft.get("typography_style", "storybook_caps")),
                        str(draft.get("color_preset", "vivid_cinema")),
                        str(draft.get("text_position", "upper_center")),
                    ),
                )
                headlines = [s.headline for s in pkg.slides[: len(graded_visuals)]]
                vprompts = [s.visual_prompt for s in pkg.slides[: len(graded_visuals)]]
                tags = [s.accent_tag for s in pkg.slides[: len(graded_visuals)]]
                draft["headlines"] = headlines
                draft["visual_prompts"] = vprompts
                draft["accent_tags"] = tags
                draft["caption"] = pkg.formatted_caption()

    slides = [
        SlideContent(headline=h, body="", accent_tag=t, visual_prompt=vp)
        for h, t, vp in zip(headlines, tags, vprompts)
    ]
    temp_pkg = PostPackage(
        topic_title=str(draft.get("topic_title", "Refined Post")),
        post_type=str(draft.get("post_type", "single")),  # type: ignore[arg-type]
        slides=slides,
        caption=str(draft.get("caption", "Refined draft for your feed.")).ljust(20),
        hashtags=list(draft.get("hashtags") or []),
        typography_style=str(draft.get("typography_style", "storybook_caps")),  # type: ignore[arg-type]
        color_preset=str(draft.get("color_preset", "vivid_cinema")),  # type: ignore[arg-type]
        text_position=str(draft.get("text_position", "upper_center")),  # type: ignore[arg-type]
    )
    rendered_slides = render_post_slides(
        package=temp_pkg,
        graded_visuals=graded_visuals,
        settings=settings,
        output_dir=work_dir / "slides",
    )

    if storage is not None:
        old_slide_keys = list(draft.get("slide_keys") or [])
        new_slide_keys: list[str] = []
        new_slide_urls: list[str] = []
        for sp in rendered_slides:
            sk, su = storage.upload_slide(sp, run_id=f"draft_{draft_id}_{run_id[:4]}")
            new_slide_keys.append(sk)
            new_slide_urls.append(su)
        draft["slide_keys"] = new_slide_keys
        draft["slide_urls"] = new_slide_urls
        if old_slide_keys:
            storage.delete_objects(old_slide_keys)
        if reason_mode == "ban_image":
            old_bg = list(draft.get("bg_keys") or [])
            new_bg_keys, new_bg_urls = [], []
            for gv in graded_visuals:
                if gv.background_path and gv.background_path.exists():
                    bk, bu = storage.upload_slide(gv.background_path, run_id=f"bg_{draft_id}_{run_id[:4]}")
                    new_bg_keys.append(bk)
                    new_bg_urls.append(bu)
            draft["bg_keys"] = new_bg_keys
            draft["bg_urls"] = new_bg_urls
            if old_bg:
                storage.delete_objects(old_bg)

    draft["status"] = "pending_approval"
    if token and chat_id:
        _cleanup_ephemeral(token, chat_id, state)
        sent = send_draft_for_approval(
            token=token,
            chat_id=chat_id,
            draft=draft,
            label=f"Fixed ({reason_mode.replace('_', ' ')})",
        )
        if isinstance(sent, tuple):
            draft["telegram_message_id"] = sent[0]
            draft["telegram_message_ids"] = sent[1]
        else:
            draft["telegram_message_id"] = sent
            draft["telegram_message_ids"] = [sent]
        _schedule_auto_delete(state, chat_id, list(draft["telegram_message_ids"]), minutes=30)
    if storage is not None:
        storage.save_state(state)
    return {"ok": True, "status": f"fixed_{reason_mode}", "draft_id": draft_id}


@app.post("/api/telegram")
async def telegram_webhook(
    request: Request,
    x_telegram_secret: str | None = Header(default=None, alias="X-Telegram-Bot-Api-Secret-Token"),
) -> dict[str, Any]:
    """Handles Telegram Approve / Reject callbacks and rejection-reason feedback regeneration."""
    settings = load_settings()
    if settings.telegram_webhook_secret and (
        not x_telegram_secret
        or not hmac.compare_digest(x_telegram_secret, settings.telegram_webhook_secret)
    ):
        raise HTTPException(status_code=401, detail="Invalid Telegram webhook secret.")

    update = await request.json()
    storage = create_storage(settings)
    state = storage.load_state() if storage is not None else default_state()
    token = settings.telegram_bot_token
    _sweep_expired_telegram_messages(settings, storage, state)

    # 1. Handle Inline Button Clicks (Approve / Reject)
    if "callback_query" in update:
        cq = update["callback_query"]
        cq_id = str(cq.get("id", ""))
        data = str(cq.get("data", ""))
        msg = cq.get("message") or {}
        chat_id = str((msg.get("chat") or {}).get("id") or "")
        msg_id = msg.get("message_id")
        authorized_chat = settings.telegram_chat_id or str(state.get("telegram_chat_id") or "")
        if authorized_chat and chat_id != authorized_chat:
            if token and cq_id:
                answer_callback_query(token, cq_id, "Unauthorized chat.")
            return {"ok": True, "status": "unauthorized_chat"}
        if not authorized_chat and chat_id and not settings.telegram_access_passkey:
            state["telegram_chat_id"] = chat_id

        if ":" in data:
            action, draft_id = data.split(":", 1)
            if action == "batch" and draft_id == "scrap_all":
                active_b = state.get("active_batch") or {}
                items = list(active_b.get("items") or [])
                if storage is not None and items:
                    scrap_keys = [k for it in items for k in (it.get("slide_keys") or [])]
                    if scrap_keys:
                        storage.delete_objects(scrap_keys)
                if token and chat_id:
                    if cq_id:
                        answer_callback_query(token, cq_id, "Scrapped all 20 drafts!")
                    to_clean = list(active_b.get("telegram_message_ids") or [])
                    if msg_id:
                        to_clean.append(int(msg_id))
                    _cleanup_ephemeral(token, chat_id, state, extra_ids=to_clean)
                state["active_batch"] = {}
                if storage is not None:
                    storage.save_state(state)
                return {"ok": True, "status": "batch_scrapped"}

            if action == "setup":
                bot_cfg = dict(state.get("bot_settings") or {})
                if draft_id == "cycle_format":
                    order = ["single", "carousel", "mix"]
                    cur = str(bot_cfg.get("post_format", "single"))
                    bot_cfg["post_format"] = order[(order.index(cur) + 1) % len(order)] if cur in order else "single"
                elif draft_id == "cycle_freq":
                    order_f = [1, 2, 4]
                    cur_f = int(bot_cfg.get("posts_per_day", 1))
                    bot_cfg["posts_per_day"] = order_f[(order_f.index(cur_f) + 1) % len(order_f)] if cur_f in order_f else 1
                elif draft_id == "cycle_quality":
                    order_q = [10, 5, 1]
                    cur_q = int(bot_cfg.get("quality_passes", 10))
                    bot_cfg["quality_passes"] = order_q[(order_q.index(cur_q) + 1) % len(order_q)] if cur_q in order_q else 10
                elif draft_id == "niche":
                    bot_cfg["setup_step"] = "awaiting_niche"
                    state["bot_settings"] = bot_cfg
                    if storage is not None:
                        storage.save_state(state)
                    if token and cq_id:
                        answer_callback_query(token, cq_id, "Send your niche description.")
                    if token and chat_id:
                        r_n = send_message(
                            token,
                            chat_id,
                            "🎯 Reply with your niche & vibe (or just chat naturally about what posts you want):",
                        )
                        _track_ephemeral(state, r_n)
                        if storage is not None:
                            storage.save_state(state)
                    return {"ok": True, "status": "awaiting_niche"}
                elif draft_id == "ig":
                    bot_cfg["setup_step"] = "awaiting_ig"
                    state["bot_settings"] = bot_cfg
                    if storage is not None:
                        storage.save_state(state)
                    if token and cq_id:
                        answer_callback_query(token, cq_id, "Send IG credentials.")
                    if token and chat_id:
                        r_ig = send_message(
                            token,
                            chat_id,
                            "🔑 Reply in this format:\n`IG_USER_ID|IG_ACCESS_TOKEN|@username`",
                        )
                        _track_ephemeral(state, r_ig)
                        if storage is not None:
                            storage.save_state(state)
                    return {"ok": True, "status": "awaiting_ig"}
                elif draft_id == "done":
                    bot_cfg["setup_step"] = ""
                    state["bot_settings"] = bot_cfg
                    if token and chat_id:
                        if cq_id:
                            answer_callback_query(token, cq_id, "✅ Settings saved!")
                        _cleanup_ephemeral(token, chat_id, state, extra_ids=[int(msg_id)] if msg_id else None)
                    if storage is not None:
                        storage.save_state(state)
                    return {"ok": True, "status": "setup_done"}

                state["bot_settings"] = bot_cfg
                if storage is not None:
                    storage.save_state(state)
                if token:
                    if cq_id:
                        answer_callback_query(token, cq_id, "Updated!")
                    if chat_id and msg_id:
                        edit_message_text(
                            token,
                            chat_id,
                            int(msg_id),
                            f"⚙️ **Bot Setup** ({settings.brand_handle})\n"
                            f"• Niche: {str(bot_cfg.get('niche', settings.niche_name))[:120]}\n"
                            f"• Format: {str(bot_cfg.get('post_format', 'single')).upper()}\n"
                            f"• Frequency: {bot_cfg.get('posts_per_day', 1)} post/day\n"
                            f"• AI Critique Passes: {bot_cfg.get('quality_passes', 10)}x",
                            reply_markup=setup_menu_keyboard(bot_cfg),
                        )
                return {"ok": True, "status": "setup_updated"}

            drafts = list(state.get("pending_drafts", []))
            if action == "pickslide":
                if ":" not in draft_id:
                    return {"ok": True, "status": "invalid_pickslide"}
                real_draft_id, slide_str = draft_id.split(":", 1)
                slide_num = int(slide_str)
                real_target = next((d for d in drafts if d.get("draft_id") == real_draft_id), None)
                if real_target is None:
                    if token and cq_id:
                        answer_callback_query(token, cq_id, "Draft no longer in queue.")
                    return {"ok": True, "status": "draft_not_found"}
                state["awaiting_slide_fix"] = {"draft_id": real_draft_id, "slide_num": slide_num}
                if storage is not None:
                    storage.save_state(state)
                if token:
                    if cq_id:
                        answer_callback_query(token, cq_id, f"Selected Slide {slide_num}")
                    if chat_id:
                        send_message(
                            token,
                            chat_id,
                            f"🎯 Pointed out **Slide {slide_num}** of `{real_draft_id}`.\n\n"
                            "Reply with what is wrong on this specific slide "
                            "(e.g. 'sideways image', 'text covers face', 'weak quote') "
                            f"and I will fix ONLY Slide {slide_num} and resend the carousel.",
                            reply_markup={"force_reply": True, "selective": True},
                        )
                return {"ok": True, "status": "awaiting_slide_fix", "draft_id": real_draft_id, "slide_num": slide_num}

            if action == "rejwhy":
                if ":" not in draft_id:
                    return {"ok": True, "status": "invalid_rejwhy"}
                real_id, reason_mode = draft_id.split(":", 1)
                real_target = next((d for d in drafts if d.get("draft_id") == real_id), None)
                if real_target is None:
                    if token and cq_id:
                        answer_callback_query(token, cq_id, "Draft no longer in queue.")
                    return {"ok": True, "status": "draft_not_found"}
                if token:
                    if cq_id:
                        answer_callback_query(token, cq_id, f"Applying {reason_mode.replace('_', ' ')}...")
                    if chat_id and msg_id:
                        delete_messages(token, chat_id, [int(msg_id)])
                return _handle_specific_rejection(
                    settings=settings,
                    storage=storage,
                    state=state,
                    draft=real_target,
                    reason_mode=reason_mode,
                    chat_id=chat_id,
                )

            target = next((d for d in drafts if d.get("draft_id") == draft_id), None)

            if target is None:
                if token and cq_id:
                    answer_callback_query(token, cq_id, "Draft no longer in queue.")
                return {"ok": True, "status": "draft_not_found"}

            if action == "fixslide":
                slide_count = len(target.get("slide_urls") or target.get("headlines") or [])
                if token:
                    if cq_id:
                        answer_callback_query(token, cq_id, "Pick the slide to fix.")
                    if chat_id:
                        send_message(
                            token,
                            chat_id,
                            f"🎯 Which slide in carousel `{draft_id}` has an issue?",
                            reply_markup=slide_picker_keyboard(draft_id, max(1, slide_count)),
                        )
                return {"ok": True, "status": "picking_slide", "draft_id": draft_id}

            if action == "approve":
                target["status"] = "approved"
                stats = dict(state.get("compounding_stats") or {})
                stats["approved_count"] = int(stats.get("approved_count", 0)) + 1
                stats["iteration"] = int(stats.get("iteration", 0)) + 1
                state["compounding_stats"] = stats
                winners = list(state.get("winning_patterns", []))
                winners.append(
                    {
                        "post_type": target.get("post_type"),
                        "typography_style": target.get("typography_style"),
                        "color_preset": target.get("color_preset"),
                        "text_position": target.get("text_position"),
                        "headlines": (target.get("headlines") or [])[:2],
                    }
                )
                state["winning_patterns"] = winners[-50:]
                if token:
                    if cq_id:
                        answer_callback_query(token, cq_id, f"✅ Approved & scheduled (Slot {target.get('slot')}, {target.get('scheduled_date')})!")
                    if chat_id:
                        to_clean = list(target.get("telegram_message_ids") or [])
                        if msg_id:
                            to_clean.append(int(msg_id))
                        _cleanup_ephemeral(token, chat_id, state, extra_ids=to_clean)
                if storage is not None:
                    storage.save_state(state)
                return {"ok": True, "status": "approved", "draft_id": draft_id}

            if action in {"upload_pub", "upload_polish", "upload_cancel"}:
                uploads = list(state.get("scheduled_uploads") or [])
                u_target = next((u for u in uploads if u.get("upload_id") == draft_id), None)
                if u_target is None:
                    if token and cq_id:
                        answer_callback_query(token, cq_id, "Upload no longer in queue.")
                    return {"ok": True, "status": "upload_not_found"}

                if action == "upload_cancel":
                    if storage is not None and u_target.get("media_key"):
                        storage.delete_objects([str(u_target["media_key"])])
                    state["scheduled_uploads"] = [u for u in uploads if u.get("upload_id") != draft_id]
                    if storage is not None:
                        storage.save_state(state)
                    if token and cq_id:
                        answer_callback_query(token, cq_id, "Cancelled & deleted.")
                    if token and chat_id and msg_id:
                        edit_message_text(token, chat_id, int(msg_id), f"🗑️ Cancelled upload `{draft_id}`.")
                    return {"ok": True, "status": "upload_cancelled"}

                if action == "upload_polish":
                    brief = storage.load_performance_brief() if storage is not None else None
                    polished = polish_user_caption(
                        settings=settings,
                        bot_settings=dict(state.get("bot_settings") or {}),
                        brief=brief,
                        raw_caption=str(u_target.get("caption") or ""),
                        media_type=str(u_target.get("media_type") or "post"),
                    )
                    u_target["caption"] = polished
                    if storage is not None:
                        storage.save_state(state)
                    if token and cq_id:
                        answer_callback_query(token, cq_id, "Caption polished with analytics!")
                    if token and chat_id and msg_id:
                        edit_message_text(
                            token,
                            chat_id,
                            int(msg_id),
                            f"✨ Polished caption for `{draft_id}` ({u_target.get('media_type', 'post').upper()})\n"
                            f"Scheduled: `{u_target.get('scheduled_at')}`\n\n{polished}",
                            reply_markup={
                                "inline_keyboard": [
                                    [
                                        {"text": "🚀 Publish Now", "callback_data": f"upload_pub:{draft_id}"},
                                        {"text": "🔄 Re-Polish", "callback_data": f"upload_polish:{draft_id}"},
                                    ],
                                    [{"text": "🗑️ Cancel", "callback_data": f"upload_cancel:{draft_id}"}],
                                ]
                            },
                        )
                    return {"ok": True, "status": "upload_polished", "upload_id": draft_id}

                # action == "upload_pub"
                if token and cq_id:
                    answer_callback_query(token, cq_id, "Publishing now...")
                active_token = get_active_ig_token(settings, state)
                resolved_ig_id = resolve_instagram_user_id(
                    settings.ig_user_id, active_token, settings.graph_base_url
                )
                pub_settings = settings.model_copy(
                    update={"ig_user_id": resolved_ig_id, "ig_access_token": active_token}
                )
                pub_res = _publish_scheduled_upload(pub_settings, storage, state, u_target, active_token)
                liked_n = (pub_res.get("comment_likes_24h") or {}).get("newly_liked", 0)
                if token and chat_id and msg_id:
                    edit_message_text(
                        token,
                        chat_id,
                        int(msg_id),
                        f"✅ Published `{draft_id}` ({pub_res['post_type'].upper()})!\n"
                        f"Media ID: `{pub_res['media_id']}`\n"
                        f"❤️ Auto-liked `{liked_n}` comments from past 24h.",
                    )
                return {"ok": True, **pub_res}

            if action == "skipreason":
                if token:
                    if cq_id:
                        answer_callback_query(token, cq_id, "Skipping reason — regenerating now!")
                    if chat_id and msg_id:
                        edit_message_reply_markup(token, chat_id, int(msg_id), reply_markup={"inline_keyboard": []})
                return _finalize_rejection_and_regenerate(
                    settings=settings,
                    storage=storage,
                    state=state,
                    draft_id=draft_id,
                    reason_text="skip",
                    chat_id=chat_id,
                )

            if action == "reject":
                target["status"] = "awaiting_rejection_reason"
                state["awaiting_rejection_draft_id"] = draft_id
                if token and chat_id:
                    if cq_id:
                        answer_callback_query(token, cq_id, "Pick what was wrong.")
                    to_clean = list(target.get("telegram_message_ids") or [])
                    if msg_id:
                        to_clean.append(int(msg_id))
                    delete_messages(token, chat_id, list(dict.fromkeys(to_clean)))
                    prompt_res = send_message(
                        token,
                        chat_id,
                        f"❌ Rejected `{draft_id}` — what was the problem?",
                        reply_markup={
                            "inline_keyboard": [
                                [
                                    {"text": "🚫 Ban Image & Swap", "callback_data": f"rejwhy:{draft_id}:ban_image"},
                                    {"text": "🔤 Fix Font", "callback_data": f"rejwhy:{draft_id}:font"},
                                ],
                                [
                                    {"text": "✍️ Text Mismatch", "callback_data": f"rejwhy:{draft_id}:text_mismatch"},
                                    {"text": "🔄 Regenerate All New", "callback_data": f"rejwhy:{draft_id}:regen_all"},
                                ],
                            ]
                        },
                    )
                    _track_ephemeral(state, prompt_res)
                if storage is not None:
                    storage.save_state(state)
                return {"ok": True, "status": "awaiting_rejection_reason", "draft_id": draft_id}

    # 2. Handle Text Messages (/start <passkey> or Menu / Rejection Reason)
    if "message" in update:
        msg = update["message"]
        chat_id = str((msg.get("chat") or {}).get("id") or "")
        user_msg_id = msg.get("message_id")
        text = str(msg.get("text") or "").strip()
        authorized_chat = settings.telegram_chat_id or str(state.get("telegram_chat_id") or "")

        if text.startswith("/start") or text == "/menu":
            parts = text.split(maxsplit=1)
            provided_key = parts[1].strip() if len(parts) > 1 else ""
            already_remembered = bool(authorized_chat and chat_id == authorized_chat)
            if not already_remembered and settings.telegram_access_passkey and (
                not provided_key
                or not hmac.compare_digest(provided_key, settings.telegram_access_passkey)
            ):
                if token and chat_id:
                    r_lock = send_message(
                        token,
                        chat_id,
                        "🔒 One-time passkey required. Send `/start <YOUR_PASSKEY>` to connect.",
                    )
                    _track_ephemeral(state, r_lock)
                    if storage is not None:
                        storage.save_state(state)
                return {"ok": True, "status": "passkey_required"}

            if chat_id and state.get("telegram_chat_id") != chat_id:
                state["telegram_chat_id"] = chat_id

            if token and chat_id:
                _cleanup_ephemeral(token, chat_id, state, extra_ids=[int(user_msg_id)] if user_msg_id else None)
                pending_count = sum(
                    1 for d in state.get("pending_drafts", []) if d.get("status") == "pending_approval"
                )
                approved_count = sum(
                    1 for d in state.get("pending_drafts", []) if d.get("status") == "approved"
                )
                r_start = send_message(
                    token,
                    chat_id,
                    f"✅ Connected ({settings.brand_handle}) | Pending: {pending_count} | Approved: {approved_count}",
                    reply_markup=main_menu_keyboard(),
                )
                _track_ephemeral(state, r_start)
            if storage is not None:
                storage.save_state(state)
            return {"ok": True, "status": "started", "chat_id": chat_id}

        if authorized_chat and chat_id != authorized_chat:
            if token and chat_id:
                send_message(
                    token,
                    chat_id,
                    "🔒 Unauthorized chat. Send `/start <YOUR_PASSKEY>` to connect.",
                )
            return {"ok": True, "status": "unauthorized_chat"}

        if not authorized_chat and settings.telegram_access_passkey:
            if token and chat_id:
                send_message(
                    token,
                    chat_id,
                    "🔒 Please authenticate first with `/start <YOUR_PASSKEY>`.",
                )
            return {"ok": True, "status": "passkey_required"}

        if chat_id and state.get("telegram_chat_id") != chat_id:
            state["telegram_chat_id"] = chat_id
            if storage is not None:
                storage.save_state(state)

        settings = _apply_bot_settings(settings, state)
        bot_cfg = dict(state.get("bot_settings") or {})

        # Handle user-uploaded Photo or Video/Reel -> stage & schedule at analytics best time!
        upload_file_id = ""
        upload_media_type = ""
        upload_ext = "jpg"
        upload_mime = "image/jpeg"
        if msg.get("video"):
            vid = msg["video"]
            upload_file_id = str(vid.get("file_id") or "")
            upload_media_type = "reel"
            upload_ext = "mp4"
            upload_mime = str(vid.get("mime_type") or "video/mp4")
        elif msg.get("photo"):
            photos = msg["photo"]
            if isinstance(photos, list) and photos:
                upload_file_id = str(photos[-1].get("file_id") or "")
                upload_media_type = "photo"
                upload_ext = "jpg"
                upload_mime = "image/jpeg"
        elif msg.get("document"):
            doc = msg["document"]
            d_mime = str(doc.get("mime_type") or "").lower()
            if d_mime.startswith("video/"):
                upload_file_id = str(doc.get("file_id") or "")
                upload_media_type = "reel"
                upload_ext = "mp4"
                upload_mime = d_mime
            elif d_mime.startswith("image/"):
                upload_file_id = str(doc.get("file_id") or "")
                upload_media_type = "photo"
                upload_ext = "png" if "png" in d_mime else "jpg"
                upload_mime = d_mime

        if upload_file_id and token and chat_id:
            if storage is None:
                send_message(
                    token,
                    chat_id,
                    "⚠️ Attach Vercel Blob (or R2) storage to stage & schedule uploaded posts/Reels.",
                    reply_markup=main_menu_keyboard(),
                )
                return {"ok": True, "status": "storage_missing"}
            raw_caption = str(msg.get("caption") or "").strip()
            # Shortcut: send a photo with caption "bg" / "character" to save it to the permanent quote-card mascot library!
            if upload_media_type == "photo" and raw_caption.lower() in {"bg", "character", "mascot", "zyph", "statue"}:
                try:
                    file_bytes, _fp = download_telegram_file(token, upload_file_id)
                    cid = uuid.uuid4().hex[:8]
                    ckey = f"characters/{cid}.{upload_ext}"
                    storage.upload_bytes(ckey, file_bytes, upload_mime)
                    send_message(
                        token,
                        chat_id,
                        f"✅ Added to permanent character library (`{ckey}`)! Every quote card will rotate through these automatically.",
                        reply_markup=main_menu_keyboard(),
                    )
                    return {"ok": True, "status": "character_added", "key": ckey}
                except Exception as exc:
                    send_message(token, chat_id, f"⚠️ Could not save character image: {str(exc)[:200]}")
                    return {"ok": True, "status": "character_save_failed"}
            try:
                file_bytes, _fp = download_telegram_file(token, upload_file_id)
                upload_id = uuid.uuid4().hex[:8]
                obj_key, pub_url = storage.upload_bytes(
                    f"uploads/{upload_id}.{upload_ext}",
                    file_bytes,
                    upload_mime,
                )
                brief = storage.load_performance_brief()
                if brief is None and settings.has_ig_credentials():
                    brief = audit_performance(settings)
                    storage.save_performance_brief(brief)
                occupied = [
                    str(u.get("scheduled_at") or "")
                    for u in state.get("scheduled_uploads", [])
                    if u.get("status") == "scheduled"
                ]
                scheduled_at = pick_best_posting_time(brief, existing_scheduled_isos=occupied)
                final_caption = raw_caption
                if not final_caption and settings.gemini_api_key:
                    final_caption = polish_user_caption(
                        settings=settings,
                        bot_settings=bot_cfg,
                        brief=brief,
                        raw_caption="",
                        media_type=upload_media_type,
                    )
                entry = {
                    "upload_id": upload_id,
                    "media_type": upload_media_type,
                    "media_key": obj_key,
                    "media_url": pub_url,
                    "caption": final_caption,
                    "scheduled_at": scheduled_at,
                    "status": "scheduled",
                }
                uploads = list(state.get("scheduled_uploads") or [])
                uploads.append(entry)
                state["scheduled_uploads"] = uploads[-60:]
                storage.save_state(state)

                send_message(
                    token,
                    chat_id,
                    f"📅 Queued your **{upload_media_type.upper()}** (`{upload_id}`)\n"
                    f"Best time selected from analytics: `{scheduled_at}`\n\n"
                    f"Caption:\n{final_caption or '(empty)'}",
                    reply_markup={
                        "inline_keyboard": [
                            [
                                {"text": "🚀 Publish Now", "callback_data": f"upload_pub:{upload_id}"},
                                {"text": "✨ Polish Caption", "callback_data": f"upload_polish:{upload_id}"},
                            ],
                            [{"text": "🗑️ Cancel", "callback_data": f"upload_cancel:{upload_id}"}],
                        ]
                    },
                )
                return {"ok": True, "status": "upload_scheduled", "upload_id": upload_id, "scheduled_at": scheduled_at}
            except Exception as exc:
                logger.error("Upload scheduling failed: %s", exc)
                send_message(token, chat_id, f"⚠️ Could not stage upload: {str(exc)[:220]}")
                return {"ok": True, "status": "upload_failed"}

        # Quick button: Analytics & Best Times
        if text in {"📊 Analytics", "/insights"}:
            if token and chat_id:
                brief = None
                if storage is not None:
                    brief = storage.load_performance_brief()
                if settings.has_ig_credentials():
                    brief = audit_performance(settings, previous_brief=brief)
                    if storage is not None:
                        storage.save_performance_brief(brief)
                brief = brief or build_default_brief(settings.niche_name)
                send_message(token, chat_id, _format_insights_text(brief), reply_markup=main_menu_keyboard())
            return {"ok": True, "status": "insights_sent"}

        # Quick button: Manual 24h Comment Liker Sweep
        if text in {"❤️ Like 24h Comments", "/like24h"}:
            if token and chat_id:
                stats = like_recent_comments_24h(settings, state, lookback_hours=24.0)
                if storage is not None:
                    storage.save_state(state)
                send_message(
                    token,
                    chat_id,
                    f"❤️ 24h Comment Liker complete!\n"
                    f"• Scanned media: `{stats.get('scanned_media', 0)}`\n"
                    f"• Newly liked: `{stats.get('newly_liked', 0)}`\n"
                    f"• Already liked: `{stats.get('skipped_already_liked', 0)}`\n"
                    f"• Errors: `{stats.get('errors', 0)}`",
                    reply_markup=main_menu_keyboard(),
                )
            return {"ok": True, "status": "comments_liked"}

        # Handle /setup command & in-bot setup wizard steps
        if text == "/setup":
            if token and chat_id:
                _cleanup_ephemeral(token, chat_id, state, extra_ids=[int(user_msg_id)] if user_msg_id else None)
                r_set = send_message(
                    token,
                    chat_id,
                    f"⚙️ **Bot Setup** ({settings.brand_handle})\n"
                    f"• Niche: {str(bot_cfg.get('niche', settings.niche_name))[:120]}\n"
                    f"• Format: {str(bot_cfg.get('post_format', 'single')).upper()}\n"
                    f"• Frequency: {bot_cfg.get('posts_per_day', 1)} post/day\n"
                    f"• AI Critique Passes: {bot_cfg.get('quality_passes', 10)}x",
                    reply_markup=setup_menu_keyboard(bot_cfg),
                )
                _track_ephemeral(state, r_set)
                if storage is not None:
                    storage.save_state(state)
            return {"ok": True, "status": "setup_menu"}

        if bot_cfg.get("setup_step") == "awaiting_niche" and text:
            bot_cfg["niche"] = text
            bot_cfg["setup_step"] = ""
            state["bot_settings"] = bot_cfg
            if token and chat_id:
                _cleanup_ephemeral(token, chat_id, state, extra_ids=[int(user_msg_id)] if user_msg_id else None)
                r_ok = send_message(
                    token,
                    chat_id,
                    f"✅ Niche updated! Tap below to adjust more or close:",
                    reply_markup=setup_menu_keyboard(bot_cfg),
                )
                _track_ephemeral(state, r_ok)
            if storage is not None:
                storage.save_state(state)
            return {"ok": True, "status": "niche_updated"}

        if bot_cfg.get("setup_step") == "awaiting_ig" and text:
            parts_ig = [p.strip() for p in text.split("|")]
            if len(parts_ig) >= 2:
                bot_cfg["ig_user_id"] = parts_ig[0]
                state["active_ig_token"] = parts_ig[1]
                if len(parts_ig) >= 3:
                    bot_cfg["ig_username"] = parts_ig[2].lstrip("@")
                bot_cfg["setup_step"] = ""
                state["bot_settings"] = bot_cfg
                msg_ig = "✅ Instagram credentials saved securely in your private state!"
            else:
                msg_ig = "⚠️ Format must be: `IG_USER_ID|IG_ACCESS_TOKEN|@username`"
            if token and chat_id:
                _cleanup_ephemeral(token, chat_id, state, extra_ids=[int(user_msg_id)] if user_msg_id else None)
                r_ig2 = send_message(token, chat_id, msg_ig, reply_markup=setup_menu_keyboard(bot_cfg))
                _track_ephemeral(state, r_ig2)
            if storage is not None:
                storage.save_state(state)
            return {"ok": True, "status": "ig_updated"}

        # /reset: clean reboot of old drafts, rejection prompts, and stale chat history
        if text == "/reset":
            state["pending_drafts"] = []
            state["awaiting_rejection_draft_id"] = ""
            state["awaiting_slide_fix"] = {}
            state["active_batch"] = {}
            state["chat_history"] = []
            if storage is not None:
                storage.save_state(state)
            if token and chat_id:
                send_message(
                    token,
                    chat_id,
                    "🔄 Reset complete! Cleared old drafts & chat history.\n"
                    "Use the buttons below, or drop any photo/video to schedule it with a Gemini caption:",
                    reply_markup=main_menu_keyboard(),
                )
            return {"ok": True, "status": "reset_complete"}

        # Modern Direct Format Buttons (NO Approve/Reject, NO old storybook_caps renderer!)
        if text in {"⚡ Post Tweet Carousel", "🖼️ Post Quote Card"} or (
            text in {"✨ Generate New", "/generate"}
            and (settings.enable_tweet_carousels or settings.enable_quote_remix)
        ):
            if text == "⚡ Post Tweet Carousel":
                chosen_mode = "tweet_carousel"
            elif text == "🖼️ Post Quote Card":
                chosen_mode = "quote_remix"
            else:
                chosen_mode = "quote_remix" if settings.enable_quote_remix else "tweet_carousel"

            if token and chat_id:
                send_message(
                    token,
                    chat_id,
                    f"🚀 Creating & publishing a fresh **{chosen_mode.replace('_', ' ').title()}** on {settings.brand_handle}...",
                    reply_markup=main_menu_keyboard(),
                )
            try:
                res = execute_autopost(
                    settings=settings,
                    slot=1 if chosen_mode == "tweet_carousel" else 2,
                    dry_run=False,
                    force=True,
                    mode=chosen_mode,
                )
                if token and chat_id:
                    body = res.get("quote") or (" | ".join((res.get("slides") or [])[:2]))
                    credit = f"\n— {res['credit']}" if res.get("credit") else ""
                    send_message(
                        token,
                        chat_id,
                        f"✅ Published ({chosen_mode.replace('_', ' ')})!\n"
                        f"Media ID: `{res.get('media_id')}`\n\n"
                        f"{body}{credit}",
                        reply_markup=main_menu_keyboard(),
                    )
                return {"ok": True, **res}
            except Exception as exc:
                if token and chat_id:
                    send_message(token, chat_id, f"⚠️ Publish failed: {str(exc)[:220]}", reply_markup=main_menu_keyboard())
                return {"ok": True, "status": "publish_failed"}

        # Box 1: Legacy approval-draft generator (only when tweet/quote modes are disabled)
        if text in {"✨ Generate New", "/generate"}:
            state["awaiting_rejection_draft_id"] = ""
            state["awaiting_slide_fix"] = {}
            tomorrow_iso = (datetime.now(timezone.utc).date() + timedelta(days=1)).isoformat()
            pending = list(state.get("pending_drafts", []))
            used_slots = {d.get("slot") for d in pending if d.get("scheduled_date") == tomorrow_iso}
            next_slot = next((s for s in (1, 2, 3, 4) if s not in used_slots), 1)
            status_mid: int | None = None
            if token and chat_id:
                _cleanup_ephemeral(token, chat_id, state, extra_ids=[int(user_msg_id)] if user_msg_id else None)
                status_res = send_message(
                    token,
                    chat_id,
                    f"✨ Generating a fresh post for Slot {next_slot}...",
                    reply_markup=main_menu_keyboard(),
                )
                status_mid = (status_res.get("result") or {}).get("message_id")
            new_draft = create_and_send_draft(
                settings=settings,
                storage=storage,
                state=state,
                slot=next_slot,
                scheduled_date=tomorrow_iso,
                label="Generated On Demand",
            )
            if token and chat_id and status_mid:
                delete_messages(token, chat_id, [int(status_mid)])
            return {"ok": True, "status": "generated_new", "draft_id": new_draft["draft_id"]}

        # Box 2: See Scheduled Posts (with visual previews)
        if text in {"📅 Scheduled Posts", "/scheduled"}:
            drafts = [
                d
                for d in state.get("pending_drafts", [])
                if d.get("status") in {"approved", "pending_approval", "awaiting_rejection_reason"}
            ]
            drafts.sort(
                key=lambda d: (
                    0 if d.get("status") == "approved" else 1,
                    str(d.get("scheduled_date") or ""),
                    int(d.get("slot") or 1),
                )
            )
            if token and chat_id:
                _cleanup_ephemeral(token, chat_id, state, extra_ids=[int(user_msg_id)] if user_msg_id else None)
            if not drafts:
                if token and chat_id:
                    r_empty = send_message(
                        token,
                        chat_id,
                        "📅 No scheduled or pending posts yet. Tap '✨ Generate New' to create one.",
                        reply_markup=main_menu_keyboard(),
                    )
                    _track_ephemeral(state, r_empty)
                    if storage is not None:
                        storage.save_state(state)
                return {"ok": True, "status": "listed_scheduled", "count": 0}

            approved_n = sum(1 for d in drafts if d.get("status") == "approved")
            pending_n = len(drafts) - approved_n
            if token and chat_id:
                r_hdr = send_message(
                    token,
                    chat_id,
                    f"📅 Queue: {approved_n} ✅ Approved, {pending_n} ⏳ Pending:",
                    reply_markup=main_menu_keyboard(),
                )
                _track_ephemeral(state, r_hdr)
                for d in drafts[:6]:
                    status_tag = "✅ APPROVED (Scheduled)" if d.get("status") == "approved" else "⏳ PENDING APPROVAL"
                    if d.get("slide_urls"):
                        try:
                            sent = send_draft_for_approval(
                                token=token,
                                chat_id=chat_id,
                                draft=d,
                                label=status_tag,
                            )
                            if isinstance(sent, tuple):
                                d["telegram_message_ids"] = sent[1]
                        except Exception as exc:
                            logger.warning("Preview send failed for %s: %s", d.get("draft_id"), exc)
                if storage is not None:
                    storage.save_state(state)
            return {"ok": True, "status": "listed_scheduled", "count": len(drafts)}

        # Box 3: Point Out Carousel Slide
        if text in {"🎯 Fix Carousel Slide", "/fixslide"}:
            if token and chat_id:
                _cleanup_ephemeral(token, chat_id, state, extra_ids=[int(user_msg_id)] if user_msg_id else None)
            carousels = [
                d
                for d in state.get("pending_drafts", [])
                if d.get("post_type") == "carousel" and d.get("status") in {"pending_approval", "approved"}
            ]
            if not carousels:
                if token and chat_id:
                    r_nc = send_message(
                        token,
                        chat_id,
                        "🎯 No active carousel drafts in queue right now.",
                        reply_markup=main_menu_keyboard(),
                    )
                    _track_ephemeral(state, r_nc)
                    if storage is not None:
                        storage.save_state(state)
                return {"ok": True, "status": "no_carousels"}
            latest_c = carousels[-1]
            c_id = str(latest_c["draft_id"])
            s_count = len(latest_c.get("slide_urls") or latest_c.get("headlines") or [])
            if token and chat_id:
                r_pick = send_message(
                    token,
                    chat_id,
                    f"🎯 Latest carousel `{c_id}` ({latest_c.get('typography_style')}). Pick which slide to fix:",
                    reply_markup=slide_picker_keyboard(c_id, max(1, s_count)),
                )
                _track_ephemeral(state, r_pick)
                if storage is not None:
                    storage.save_state(state)
            return {"ok": True, "status": "picking_slide", "draft_id": c_id}

        # Handle single-slide carousel fix reason
        slide_fix = state.get("awaiting_slide_fix") or {}
        if isinstance(slide_fix, dict) and slide_fix.get("draft_id") and text:
            fix_draft_id = str(slide_fix["draft_id"])
            fix_slide_num = int(slide_fix.get("slide_num", 1))
            state["awaiting_slide_fix"] = {}
            drafts = list(state.get("pending_drafts", []))
            target_carousel = next((d for d in drafts if d.get("draft_id") == fix_draft_id), None)
            if token and chat_id:
                _cleanup_ephemeral(token, chat_id, state, extra_ids=[int(user_msg_id)] if user_msg_id else None)
            if target_carousel is None:
                if storage is not None:
                    storage.save_state(state)
                if token and chat_id:
                    r_nf = send_message(token, chat_id, "Draft no longer in queue.", reply_markup=main_menu_keyboard())
                    _track_ephemeral(state, r_nf)
                return {"ok": True, "status": "draft_not_found"}
            status_mid2: int | None = None
            if token and chat_id:
                r_sf = send_message(
                    token,
                    chat_id,
                    f"🔧 Regenerating ONLY Slide {fix_slide_num}...",
                    reply_markup=main_menu_keyboard(),
                )
                status_mid2 = (r_sf.get("result") or {}).get("message_id")
            updated = regenerate_carousel_slide(
                settings=settings,
                storage=storage,
                state=state,
                draft=target_carousel,
                slide_num=fix_slide_num,
                reason=text,
            )
            if token and chat_id and status_mid2:
                delete_messages(token, chat_id, [int(status_mid2)])
            return {
                "ok": True,
                "status": "slide_regenerated",
                "draft_id": updated["draft_id"],
                "slide_num": fix_slide_num,
            }

        awaiting_id = str(state.get("awaiting_rejection_draft_id") or "")
        if awaiting_id and text:
            if token and chat_id and user_msg_id:
                delete_messages(token, chat_id, [int(user_msg_id)])
            return _finalize_rejection_and_regenerate(
                settings=settings,
                storage=storage,
                state=state,
                draft_id=awaiting_id,
                reason_text=text,
                chat_id=chat_id,
            )

        # Handle active 20-sample batch selection (e.g. "2, 5, 11, 18")
        active_b = state.get("active_batch") or {}
        batch_items = list(active_b.get("items") or [])
        if batch_items and text:
            if text.lower() in {"none", "scrap", "0"}:
                if storage is not None:
                    scrap_keys = [k for it in batch_items for k in (it.get("slide_keys") or [])]
                    if scrap_keys:
                        storage.delete_objects(scrap_keys)
                if token and chat_id:
                    to_clean = list(active_b.get("telegram_message_ids") or [])
                    if user_msg_id:
                        to_clean.append(int(user_msg_id))
                    _cleanup_ephemeral(token, chat_id, state, extra_ids=to_clean)
                state["active_batch"] = {}
                if storage is not None:
                    storage.save_state(state)
                return {"ok": True, "status": "batch_scrapped"}

            nums = [int(n) for n in re.findall(r"\b\d+\b", text) if 1 <= int(n) <= len(batch_items)]
            chosen_indices = list(dict.fromkeys(nums))[:4]
            if chosen_indices:
                sched_date = str(
                    active_b.get("scheduled_date")
                    or (datetime.now(timezone.utc).date() + timedelta(days=1)).isoformat()
                )
                by_idx = {int(it["index"]): it for it in batch_items}
                pending = list(state.get("pending_drafts", []))
                winners = list(state.get("winning_patterns", []))
                scrap_keys: list[str] = []

                for slot_num, idx_num in enumerate(chosen_indices, start=1):
                    item = dict(by_idx[idx_num])
                    item["slot"] = slot_num
                    item["scheduled_date"] = sched_date
                    item["status"] = "approved"
                    pending.append(item)
                    winners.append(
                        {
                            "post_type": "single",
                            "typography_style": item.get("typography_style"),
                            "color_preset": item.get("color_preset"),
                            "text_position": item.get("text_position"),
                            "headlines": item.get("headlines"),
                        }
                    )

                for idx_num, item in by_idx.items():
                    if idx_num not in chosen_indices:
                        scrap_keys.extend(list(item.get("slide_keys") or []))

                if storage is not None and scrap_keys:
                    storage.delete_objects(scrap_keys)

                state["pending_drafts"] = pending[-60:]
                state["winning_patterns"] = winners[-50:]
                state["active_batch"] = {}

                if token and chat_id:
                    to_clean = list(active_b.get("telegram_message_ids") or [])
                    if user_msg_id:
                        to_clean.append(int(user_msg_id))
                    _cleanup_ephemeral(token, chat_id, state, extra_ids=to_clean)
                    picked_str = ", ".join(f"#{i}" for i in chosen_indices)
                    r_ok = send_message(
                        token,
                        chat_id,
                        f"✅ Scheduled {picked_str} for {sched_date} (Slots 1–{len(chosen_indices)}) "
                        f"and scrapped the other {len(batch_items) - len(chosen_indices)} drafts!",
                        reply_markup=main_menu_keyboard(),
                    )
                    _track_ephemeral(state, r_ok, chat_id=chat_id)
                if storage is not None:
                    storage.save_state(state)
                return {"ok": True, "status": "batch_selected", "selected": chosen_indices}

        # Conversational Gemini Setup & Strategy Brain for natural text messages
        if text and not text.startswith("/"):
            brief = storage.load_performance_brief() if storage is not None else None
            history = list(state.get("chat_history") or [])
            brain = handle_chat_message(
                user_text=text,
                settings=settings,
                bot_settings=bot_cfg,
                brief=brief,
                chat_history=history,
            )
            patch_dict = {
                k: v for k, v in brain.settings_updates.model_dump().items() if v is not None
            }
            if patch_dict:
                bot_cfg.update(patch_dict)
                state["bot_settings"] = bot_cfg
            history.append({"role": "user", "text": text[:300]})
            history.append({"role": "bot", "text": brain.reply[:400]})
            state["chat_history"] = history[-16:]
            if storage is not None:
                storage.save_state(state)
            if token and chat_id:
                send_message(token, chat_id, brain.reply, reply_markup=main_menu_keyboard())
                if brain.action == "show_insights":
                    b_now = audit_performance(settings, previous_brief=brief) if settings.has_ig_credentials() else (brief or build_default_brief(settings.niche_name))
                    if storage is not None:
                        storage.save_performance_brief(b_now)
                    send_message(token, chat_id, _format_insights_text(b_now), reply_markup=main_menu_keyboard())
                elif brain.action == "like_24h":
                    st = like_recent_comments_24h(settings, state, lookback_hours=24.0)
                    if storage is not None:
                        storage.save_state(state)
                    send_message(
                        token,
                        chat_id,
                        f"❤️ Liked `{st.get('newly_liked', 0)}` comments from the past 24h (scanned {st.get('scanned_media', 0)} posts/Reels).",
                        reply_markup=main_menu_keyboard(),
                    )
                elif brain.action == "generate_post":
                    chosen_mode = "quote_remix" if settings.enable_quote_remix else "tweet_carousel"
                    try:
                        res = execute_autopost(
                            settings=settings,
                            slot=1 if chosen_mode == "tweet_carousel" else 2,
                            dry_run=False,
                            force=True,
                            mode=chosen_mode,
                        )
                        body = res.get("quote") or (" | ".join((res.get("slides") or [])[:2]))
                        credit = f"\n— {res['credit']}" if res.get("credit") else ""
                        send_message(
                            token,
                            chat_id,
                            f"✅ Published ({chosen_mode.replace('_', ' ')})!\nMedia ID: `{res.get('media_id')}`\n\n{body}{credit}",
                            reply_markup=main_menu_keyboard(),
                        )
                    except Exception as exc:
                        send_message(token, chat_id, f"⚠️ Publish failed: {str(exc)[:220]}", reply_markup=main_menu_keyboard())
                elif brain.action == "show_queue":
                    up_n = len(state.get("scheduled_uploads") or [])
                    dr_n = len([d for d in state.get("pending_drafts", []) if d.get("status") in {"approved", "pending_approval"}])
                    send_message(
                        token,
                        chat_id,
                        f"📅 Queue: `{up_n}` uploaded photo/Reel(s) + `{dr_n}` AI draft(s).",
                        reply_markup=main_menu_keyboard(),
                    )
            return {
                "ok": True,
                "status": "chat_replied",
                "updated_fields": list(patch_dict.keys()),
                "action": brain.action,
            }

    return {"ok": True}


@app.get("/api/publish-due")
@app.post("/api/publish-due")
def publish_due_uploads(
    authorization: str | None = Header(default=None),
) -> dict[str, Any]:
    """Publishes any user-uploaded photos/Reels whose optimal scheduled_at timestamp has arrived."""
    settings = load_settings()
    _authorize_cron(authorization, settings, dry_run=False)
    if settings.autopost_paused:
        return {"status": "paused", "published": 0}
    storage = create_storage(settings)
    if storage is None:
        return {"status": "no_storage", "published": 0}
    state = storage.load_state()
    settings = _apply_bot_settings(settings, state)
    active_token = get_active_ig_token(settings, state)
    if not (active_token and settings.ig_user_id):
        return {"status": "missing_ig_credentials", "published": 0}
    resolved_ig_id = resolve_instagram_user_id(settings.ig_user_id, active_token, settings.graph_base_url)
    settings = settings.model_copy(update={"ig_user_id": resolved_ig_id, "ig_access_token": active_token})

    now_utc = datetime.now(timezone.utc)
    due = []
    for u in list(state.get("scheduled_uploads") or []):
        if u.get("status") != "scheduled":
            continue
        raw_dt = str(u.get("scheduled_at") or "")
        try:
            dt = datetime.fromisoformat(raw_dt.replace("Z", "+00:00"))
            if dt.tzinfo is None:
                dt = dt.replace(tzinfo=timezone.utc)
            if dt <= now_utc:
                due.append(u)
        except ValueError:
            continue

    results = []
    for u in due[:2]:  # Stay well within serverless timeout per invocation
        results.append(_publish_scheduled_upload(settings, storage, state, u, active_token))
    return {"status": "ok", "published": len(results), "results": results}


@app.get("/api/like-comments-24h")
@app.post("/api/like-comments-24h")
def trigger_like_comments_24h(
    authorization: str | None = Header(default=None),
    hours: float = Query(default=24.0, ge=1.0, le=168.0),
    force: bool = Query(default=False),
) -> dict[str, Any]:
    """Sweeps & likes comments from the past 24h across recent posts & Reels (works even when AUTOPOST_PAUSED=true)."""
    settings = load_settings()
    _authorize_cron(authorization, settings, dry_run=False)
    storage = create_storage(settings)
    state = storage.load_state() if storage is not None else default_state()
    settings = _apply_bot_settings(settings, state)
    bot_cfg = state.get("bot_settings") or {}
    enabled = bool(bot_cfg.get("auto_like_comments_24h", settings.auto_like_comments_24h))
    if not enabled and not force:
        return {"status": "disabled", "newly_liked": 0}
    stats = like_recent_comments_24h(settings, state, lookback_hours=hours)
    if storage is not None and int(stats.get("newly_liked") or 0) > 0:
        storage.save_state(state)
    return stats


@app.post("/api/character-bg")
async def upload_character_bg(
    request: Request,
    authorization: str | None = Header(default=None),
    name: str = Query(default=""),
) -> dict[str, Any]:
    """Uploads a permanent mascot/character background PNG/JPG into `characters/` in Blob/R2."""
    settings = load_settings()
    _authorize_cron(authorization, settings, dry_run=False)
    storage = create_storage(settings)
    if storage is None:
        raise HTTPException(status_code=400, detail="Storage not configured.")
    body = await request.body()
    if not body:
        raise HTTPException(status_code=400, detail="Empty body.")
    ctype = request.headers.get("content-type") or "image/png"
    ext = "jpg" if "jpeg" in ctype or "jpg" in ctype else "png"
    fname = re.sub(r"[^a-zA-Z0-9_-]+", "_", name).strip("_") or uuid.uuid4().hex[:10]
    key = f"characters/{fname}.{ext}"
    obj_key, pub_url = storage.upload_bytes(key, body, ctype)
    return {"status": "saved", "key": obj_key, "url": pub_url}


@app.get("/api/reset-drafts")
@app.post("/api/reset-drafts")
def reset_old_drafts(authorization: str | None = Header(default=None)) -> dict[str, Any]:
    """Clears legacy pending_drafts, stale chat history, and rejection states without wiping post history."""
    settings = load_settings()
    _authorize_cron(authorization, settings, dry_run=False)
    storage = create_storage(settings)
    if storage is None:
        return {"status": "no_storage"}
    state = storage.load_state()
    cleared = len(state.get("pending_drafts") or [])
    state["pending_drafts"] = []
    state["awaiting_rejection_draft_id"] = ""
    state["awaiting_slide_fix"] = {}
    state["active_batch"] = {}
    state["chat_history"] = []
    storage.save_state(state)
    return {"status": "reset_complete", "cleared_drafts": cleared}


@app.get("/api/insights")
def get_insights_endpoint(
    authorization: str | None = Header(default=None),
    limit: int = Query(default=20, ge=1, le=50),
) -> dict[str, Any]:
    """Runs Feed + Reel analytics audit (including best UTC hours & caption tips)."""
    settings = load_settings()
    _authorize_cron(authorization, settings, dry_run=False)
    storage = create_storage(settings)
    state = storage.load_state() if storage is not None else default_state()
    settings = _apply_bot_settings(settings, state)
    prev = storage.load_performance_brief() if storage is not None else None
    brief = audit_performance(settings, previous_brief=prev, limit=limit)
    if storage is not None:
        storage.save_performance_brief(brief)
    return brief.model_dump()


@app.get("/api/telegram/send-samples")
def send_telegram_samples(
    authorization: str | None = Header(default=None),
    count: int = Query(default=5, ge=1, le=10),
    offset: int = Query(default=0, ge=0, le=9),
) -> dict[str, Any]:
    """Generates and sends diverse style samples (from SAMPLE_STYLE_MATRIX) to Telegram for testing."""
    settings = load_settings()
    _authorize_cron(authorization, settings, dry_run=False)
    if not settings.telegram_bot_token:
        raise HTTPException(status_code=400, detail="TELEGRAM_BOT_TOKEN is not configured.")

    storage = create_storage(settings)
    state = storage.load_state() if storage is not None else default_state()
    chat_id = settings.telegram_chat_id or str(state.get("telegram_chat_id") or "")
    if not chat_id:
        raise HTTPException(
            status_code=400,
            detail="No Telegram chat_id found. Send /start to your bot first or set TELEGRAM_CHAT_ID.",
        )

    batch = SAMPLE_STYLE_MATRIX[offset : offset + count]
    sent_ids: list[str] = []
    tomorrow_iso = (datetime.now(timezone.utc).date() + timedelta(days=1)).isoformat()
    for idx, (p_type, t_style, c_preset, t_pos, label) in enumerate(batch, start=offset + 1):
        slot_num = ((idx - 1) % 4) + 1
        draft = create_and_send_draft(
            settings=settings,
            storage=storage,
            state=state,
            slot=slot_num,
            scheduled_date=tomorrow_iso,
            post_type=p_type,  # type: ignore[arg-type]
            forced_style=(t_style, c_preset, t_pos),
            label=label,
        )
        sent_ids.append(draft["draft_id"])

    return {"status": "samples_sent", "count": len(sent_ids), "draft_ids": sent_ids}


@app.get("/api/telegram/batch20")
def trigger_daily_batch20(
    authorization: str | None = Header(default=None),
    count: int = Query(default=20, ge=1, le=20),
) -> dict[str, Any]:
    """Generates and sends the 20-sample indexed batch + selection dialogue box."""
    settings = load_settings()
    _authorize_cron(authorization, settings, dry_run=False)
    if settings.autopost_paused:
        return {"status": "paused"}
    storage = create_storage(settings)
    state = storage.load_state() if storage is not None else default_state()
    settings = _apply_bot_settings(settings, state)
    tomorrow_iso = (datetime.now(timezone.utc).date() + timedelta(days=1)).isoformat()
    batch = generate_daily_20_batch(
        settings=settings,
        storage=storage,
        state=state,
        scheduled_date=tomorrow_iso,
        count=count,
    )
    return {
        "status": "batch_sent",
        "batch_id": batch["batch_id"],
        "count": len(batch.get("items") or []),
        "scheduled_date": tomorrow_iso,
    }
