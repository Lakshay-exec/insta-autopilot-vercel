"""Instagram Graph API v22.0 media/insights fetcher and Gemini performance auditor."""

from __future__ import annotations

import json
import logging
from datetime import datetime, timezone
from typing import Any

import requests
from google import genai
from google.genai import types
from pydantic import BaseModel, Field, model_validator

from src.config import Settings

logger = logging.getLogger(__name__)


class FormatRatio(BaseModel):
    """Recommended content format split between single-image and carousel posts."""

    single: float = Field(default=0.20, ge=0.0)
    carousel: float = Field(default=0.80, ge=0.0)
    rationale: str = Field(default="5-6 slide carousels drive stronger saves, story shares, and reach.")

    @model_validator(mode="after")
    def _normalize_split(self) -> "FormatRatio":
        total = self.single + self.carousel
        if total <= 0:
            self.single = 0.4
            self.carousel = 0.6
        elif abs(total - 1.0) > 1e-4:
            self.single = round(self.single / total, 2)
            self.carousel = round(1.0 - self.single, 2)
        return self


class PerformanceBrief(BaseModel):
    """Structured strategic audit output persisted in private R2 storage."""

    generated_at: str = Field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )
    posts_analyzed: int = Field(default=0, ge=0)
    avg_distribution_score: float = Field(default=0.0, ge=0.0)
    top_performing_topics: list[str] = Field(default_factory=list)
    winning_hooks: list[str] = Field(default_factory=list)
    weak_patterns_to_avoid: list[str] = Field(default_factory=list)
    last_post_mistake_diagnosis: str = Field(
        default="Previous posts were too generic; sharpen emotional specificity and visual contrast."
    )
    recommended_format_ratio: FormatRatio = Field(default_factory=FormatRatio)


class MediaMetricRecord(BaseModel):
    """Normalized metrics and weighted score for a single Instagram feed post."""

    media_id: str
    post_format: str
    caption: str
    timestamp: str = ""
    permalink: str = ""
    reach: int = 0
    views: int = 0
    saved: int = 0
    shares: int = 0
    comments: int = 0
    distribution_score: float = 0.0


def compute_distribution_score(
    saved: int,
    shares: int,
    comments: int,
    reach: int,
) -> float:
    """Weighted distribution score: (saved * 3 + shares * 2 + comments) / max(reach, 1)."""
    return round((saved * 3 + shares * 2 + comments) / max(reach, 1), 6)


def fetch_recent_media(
    ig_user_id: str,
    access_token: str,
    graph_base_url: str,
    limit: int = 12,
) -> list[dict[str, Any]]:
    """Queries GET /{ig-user-id}/media on Graph API v22.0 and filters out Reels/Videos."""
    url = f"{graph_base_url}/{ig_user_id}/media"
    params = {
        "fields": "id,caption,media_type,media_product_type,timestamp,permalink,comments_count",
        "limit": limit,
        "access_token": access_token,
    }
    resp = requests.get(url, params=params, timeout=25)
    if not resp.ok:
        raise RuntimeError(
            f"Graph API GET /{ig_user_id}/media failed (HTTP {resp.status_code}): {resp.text[:300]}"
        )

    feed_items: list[dict[str, Any]] = []
    for item in resp.json().get("data", []):
        product_type = (item.get("media_product_type") or "").upper()
        media_type = (item.get("media_type") or "").upper()
        if product_type == "REELS" or media_type in {"VIDEO", "REELS"}:
            continue
        feed_items.append(item)
    return feed_items


def _parse_insights_payload(payload: dict[str, Any]) -> dict[str, int]:
    parsed: dict[str, int] = {}
    for entry in payload.get("data", []):
        name = entry.get("name")
        values = entry.get("values") or []
        if name and values:
            val = values[0].get("value", 0)
            if isinstance(val, (int, float)):
                parsed[name] = int(val)
    return parsed


def fetch_media_insights(
    media_id: str,
    access_token: str,
    graph_base_url: str,
    fallback_comments: int = 0,
) -> dict[str, int]:
    """Queries GET /{media-id}/insights for reach, views, saved, shares, and comments."""
    url = f"{graph_base_url}/{media_id}/insights"
    desired = ["reach", "views", "saved", "shares", "comments"]
    metrics: dict[str, int] = {m: 0 for m in desired}
    metrics["comments"] = fallback_comments

    resp = requests.get(
        url,
        params={"metric": ",".join(desired), "access_token": access_token},
        timeout=20,
    )
    if resp.ok:
        parsed = _parse_insights_payload(resp.json())
        metrics.update(parsed)
        if "comments" not in parsed:
            metrics["comments"] = fallback_comments
        return metrics

    for metric in desired:
        single_resp = requests.get(
            url,
            params={"metric": metric, "access_token": access_token},
            timeout=15,
        )
        if single_resp.ok:
            metrics.update(_parse_insights_payload(single_resp.json()))

    if metrics["comments"] == 0 and fallback_comments > 0:
        metrics["comments"] = fallback_comments
    return metrics


def collect_media_records(settings: Settings, limit: int = 12) -> list[MediaMetricRecord]:
    """Collects recent feed posts and computes weighted distribution scores."""
    if not settings.has_ig_credentials():
        return []

    media_items = fetch_recent_media(
        ig_user_id=settings.ig_user_id,
        access_token=settings.ig_access_token,
        graph_base_url=settings.graph_base_url,
        limit=limit,
    )

    records: list[MediaMetricRecord] = []
    for item in media_items:
        media_id = str(item.get("id", ""))
        if not media_id:
            continue
        fallback_comments = int(item.get("comments_count") or 0)
        insights = fetch_media_insights(
            media_id=media_id,
            access_token=settings.ig_access_token,
            graph_base_url=settings.graph_base_url,
            fallback_comments=fallback_comments,
        )
        score = compute_distribution_score(
            saved=insights["saved"],
            shares=insights["shares"],
            comments=insights["comments"],
            reach=insights["reach"],
        )
        media_type = (item.get("media_type") or "IMAGE").upper()
        post_format = "carousel" if media_type == "CAROUSEL_ALBUM" else "single"
        records.append(
            MediaMetricRecord(
                media_id=media_id,
                post_format=post_format,
                caption=(item.get("caption") or "").strip(),
                timestamp=item.get("timestamp") or "",
                permalink=item.get("permalink") or "",
                reach=insights["reach"],
                views=insights["views"],
                saved=insights["saved"],
                shares=insights["shares"],
                comments=insights["comments"],
                distribution_score=score,
            )
        )
    return records


def build_default_brief(niche_name: str) -> PerformanceBrief:
    """Neutral baseline brief used before historical Instagram Insights exist."""
    return PerformanceBrief(
        posts_analyzed=0,
        avg_distribution_score=0.0,
        top_performing_topics=[f"Foundational frameworks in {niche_name}"],
        winning_hooks=[
            "Contrarian single-sentence observation",
            "Specific numbered breakdown with clear takeaway",
        ],
        weak_patterns_to_avoid=[
            "Generic motivational platitudes",
            "Vague captions without a clear save or share prompt",
        ],
        recommended_format_ratio=FormatRatio(
            single=0.20,
            carousel=0.80,
            rationale="Prioritize 5-6 slide gaming carousels for story shares and saves.",
        ),
    )


def audit_performance(
    settings: Settings,
    previous_brief: PerformanceBrief | None = None,
    limit: int = 12,
) -> PerformanceBrief:
    """Fetches Instagram Insights, scores posts, and runs Gemini 2.5 Flash audit."""
    try:
        records = collect_media_records(settings, limit=limit)
    except Exception as exc:
        logger.warning("Could not fetch Instagram Insights (%s). Using cached/default brief.", exc)
        return previous_brief or build_default_brief(settings.niche_name)

    if not records:
        return previous_brief or build_default_brief(settings.niche_name)

    avg_score = round(sum(r.distribution_score for r in records) / max(len(records), 1), 6)
    if not settings.gemini_api_key:
        return previous_brief or build_default_brief(settings.niche_name)

    summary_rows = [
        {
            "format": r.post_format,
            "score": r.distribution_score,
            "reach": r.reach,
            "views": r.views,
            "saved": r.saved,
            "shares": r.shares,
            "comments": r.comments,
            "caption_excerpt": r.caption[:350],
        }
        for r in sorted(records, key=lambda item: item.distribution_score, reverse=True)
    ]

    prompt = (
        f"You are an Instagram editorial strategist auditing performance for: {settings.niche_name}.\n"
        "Distribution score = (saved * 3 + shares * 2 + comments) / max(reach, 1).\n"
        f"Recent non-Reels posts:\n{json.dumps(summary_rows, indent=2)}\n\n"
        "Return strict JSON summarizing 3-5 top_performing_topics, 3-5 winning_hooks, "
        "3-5 weak_patterns_to_avoid, last_post_mistake_diagnosis (specifically explain what mistake caused the lowest-scoring recent post to underperform and how the next post must fix it), "
        "and recommended_format_ratio (single vs carousel summing to 1.0)."
    )

    try:
        client = genai.Client(api_key=settings.gemini_api_key)
        response = client.models.generate_content(
            model=settings.gemini_model,
            contents=prompt,
            config=types.GenerateContentConfig(
                response_mime_type="application/json",
                response_schema=PerformanceBrief,
                temperature=0.3,
            ),
        )

        brief = PerformanceBrief.model_validate_json(response.text)
        brief.generated_at = datetime.now(timezone.utc).isoformat()
        brief.posts_analyzed = len(records)
        brief.avg_distribution_score = avg_score
        return brief
    except Exception as exc:
        logger.warning("Gemini Insights audit failed (%s); using cached/default brief.", exc)
        return previous_brief or build_default_brief(settings.niche_name)
