"""FastAPI serverless entrypoint for Vercel (/api/autopost, /api/webhook, /api/health)."""

from __future__ import annotations

import hmac
import json
import logging
import sys
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal

from fastapi import FastAPI, Header, HTTPException, Query, Request
from fastapi.responses import PlainTextResponse

# Ensure project root is importable when Vercel executes api/index.py
_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from src.color_grade import GradedVisual, grade_image  # noqa: E402
from src.comment_replier import handle_webhook_comments, verify_meta_signature  # noqa: E402
from src.config import Settings, load_settings  # noqa: E402
from src.content_planner import PostPackage, build_offline_sample_package, plan_post  # noqa: E402
from src.image_sourcing import source_visuals_for_slides  # noqa: E402
from src.insights import PerformanceBrief, audit_performance, build_default_brief  # noqa: E402
from src.publisher import (  # noqa: E402
    auto_refresh_ig_token,
    get_active_ig_token,
    publish_carousel_post,
    publish_single_post,
    resolve_instagram_user_id,
)
from src.renderer import render_post_slides  # noqa: E402
from src.storage import create_storage, default_state  # noqa: E402
from src.trends import collect_daily_trends, record_topic_in_state  # noqa: E402
from src.valorant_meme import plan_valorant_meme, render_valorant_meme_carousel  # noqa: E402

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
    if not dry_run:
        settings.validate_live_requirements()

    storage = create_storage(settings)
    state = storage.load_state() if storage is not None else default_state()
    cached_brief = storage.load_performance_brief() if storage is not None else None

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

    # 2 Valorant-visual posts (slots 1 & 3) + 2 Other-game-visual posts (slots 2 & 4) daily
    if theme is None and slot in (1, 3):
        theme = (
            "Real-life story-worthy mindset, self-belief, loyalty, or relatable life quotes "
            "(ZERO gameplay tips or gaming lectures) paired with vibrant cinematic Valorant artwork."
        )
    elif theme is None and slot in (2, 4):
        theme = (
            "Real-life story-worthy mindset, ambition, peace, or relatable life quotes "
            "(ZERO gameplay tips or gaming lectures) paired with vibrant cinematic Elden Ring, "
            "Cyberpunk 2077, Red Dead Redemption 2, Ghost of Tsushima, or God of War artwork."
        )

    run_id = uuid.uuid4().hex[:10]
    work_dir = settings.temp_dir / run_id
    slides_out_dir = work_dir / "slides"

    # Optional Valorant Photobash Meme Carousel Mode (@peizann-inspired)
    if mode == "valorant_meme":
        meme_plan = plan_valorant_meme(settings)
        rendered_slides = render_valorant_meme_carousel(meme_plan, settings, slides_out_dir)
        caption = f"{meme_plan.caption.strip()}\n\n{' '.join(meme_plan.hashtags)}"
        if dry_run:
            return {
                "status": "dry_run_complete",
                "mode": "valorant_meme",
                "slides": [str(p) for p in rendered_slides],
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
        storage.save_state(state)
        return {
            "status": "published",
            "mode": "valorant_meme",
            "media_id": pub_res.media_id,
            "post_type": "carousel",
            "slide_count": 3,
        }

    brief: PerformanceBrief
    if settings.has_ig_credentials() and settings.gemini_api_key:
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

    package: PostPackage
    if settings.gemini_api_key:
        package = plan_post(
            settings=settings,
            trends=trends,
            brief=brief,
            preferred_post_type=post_type,
            theme=theme,
            recent_headlines=state.get("recent_headlines", []),
        )
    elif dry_run:
        package = build_offline_sample_package(
            niche_name=settings.niche_name,
            post_type=post_type or "carousel",
        )
    else:
        raise ValueError("GEMINI_API_KEY is required in live mode.")

    used_image_ids = set(state.get("used_image_ids", []))

    sourced = source_visuals_for_slides(
        prompts=[f"{s.headline} | {s.visual_prompt}" for s in package.slides],
        settings=settings,
        work_dir=work_dir / "raw",
        used_ids=used_image_ids,
        sample_image=sample_image,
        allow_offline_fallback=True,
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
    storage.save_state(state)

    return {
        "status": "published",
        "slot": slot,
        "media_id": pub_result.media_id,
        "post_type": pub_result.post_type,
        "slide_count": pub_result.slide_count,
    }


@app.get("/api/health")
def health() -> dict[str, str]:
    return {
        "status": "ok",
        "service": "insta-autopilot-vercel",
        "graph_api_version": load_settings().graph_api_version,
        "timestamp": datetime.now(timezone.utc).isoformat(),
    }


@app.get("/api/autopost")
def autopost(
    authorization: str | None = Header(default=None),
    slot: int | None = Query(default=None, ge=1, le=4),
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
