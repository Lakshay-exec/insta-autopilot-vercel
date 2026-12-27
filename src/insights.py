"""Instagram Graph API media/insights fetcher (Feed + Reels), best-time picker, and Gemini auditor."""

from __future__ import annotations

import json
import logging
from collections import defaultdict
from datetime import datetime, timedelta, timezone
from typing import Any

import requests
from google import genai
from google.genai import types
from pydantic import BaseModel, Field, model_validator

from src.config import Settings

logger = logging.getLogger(__name__)


class FormatRatio(BaseModel):
    """Recommended content format split between single-image and carousel posts."""

    single: float = Field(default=0.40, ge=0.0)
    carousel: float = Field(default=0.60, ge=0.0)
    rationale: str = Field(default="Balance single posts and multi-slide carousels based on saves and shares.")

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
    """Structured strategic audit output persisted in private Blob/R2 storage."""

    generated_at: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    posts_analyzed: int = Field(default=0, ge=0)
    avg_distribution_score: float = Field(default=0.0, ge=0.0)
    top_performing_topics: list[str] = Field(default_factory=list)
    winning_hooks: list[str] = Field(default_factory=list)
    weak_patterns_to_avoid: list[str] = Field(default_factory=list)
    last_post_mistake_diagnosis: str = Field(
        default="Sharpen the opening hook and keep captions concise with a clear prompt."
    )
    best_hours_utc: list[int] = Field(default_factory=lambda: [13, 16, 18, 20])
    format_scores: dict[str, float] = Field(default_factory=dict)
    best_caption_tips: list[str] = Field(default_factory=list)
    recommended_format_ratio: FormatRatio = Field(default_factory=FormatRatio)


class MediaMetricRecord(BaseModel):
    """Normalized metrics and weighted score for any Instagram post or Reel."""

    media_id: str
    post_format: str  # single | carousel | reel
    caption: str
    timestamp: str = ""
    hour_utc: int | None = None
    permalink: str = ""
    reach: int = 0
    views: int = 0
    saved: int = 0
    shares: int = 0
    comments: int = 0
    distribution_score: float = 0.0


def compute_distribution_score(saved: int, shares: int, comments: int, reach: int) -> float:
    """Weighted distribution score: (saved * 3 + shares * 2 + comments) / max(reach, 1)."""
    return round((saved * 3 + shares * 2 + comments) / max(reach, 1), 6)


def _extract_hour_utc(raw_ts: str | None) -> int | None:
    if not raw_ts:
        return None
    s = raw_ts.strip()
    if len(s) >= 5 and s[-5] in {"+", "-"} and s[-3] != ":":
        s = f"{s[:-2]}:{s[-2:]}"
    try:
        dt = datetime.fromisoformat(s.replace("Z", "+00:00"))
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt.astimezone(timezone.utc).hour
    except ValueError:
        return None


def fetch_recent_media(
    ig_user_id: str,
    access_token: str,
    graph_base_url: str,
    limit: int = 20,
    include_reels: bool = True,
) -> list[dict[str, Any]]:
    """Queries GET /{ig-user-id}/media on Graph API (includes Feed posts & Reels by default)."""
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

    items: list[dict[str, Any]] = []
    for item in resp.json().get("data", []):
        if not include_reels:
            product_type = (item.get("media_product_type") or "").upper()
            media_type = (item.get("media_type") or "").upper()
            if product_type == "REELS" or media_type in {"VIDEO", "REELS"}:
                continue
        items.append(item)
    return items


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


def collect_media_records(
    settings: Settings,
    limit: int = 20,
    include_reels: bool = True,
) -> list[MediaMetricRecord]:
    if not settings.has_ig_credentials():
        return []

    media_items = fetch_recent_media(
        ig_user_id=settings.ig_user_id,
        access_token=settings.ig_access_token,
        graph_base_url=settings.graph_base_url,
        limit=limit,
        include_reels=include_reels,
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
        product_type = (item.get("media_product_type") or "").upper()
        media_type = (item.get("media_type") or "IMAGE").upper()
        if product_type == "REELS" or media_type in {"VIDEO", "REELS"}:
            post_format = "reel"
        elif media_type == "CAROUSEL_ALBUM":
            post_format = "carousel"
        else:
            post_format = "single"

        ts_raw = item.get("timestamp") or ""
        records.append(
            MediaMetricRecord(
                media_id=media_id,
                post_format=post_format,
                caption=(item.get("caption") or "").strip(),
                timestamp=ts_raw,
                hour_utc=_extract_hour_utc(ts_raw),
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


def compute_best_hours_and_formats(
    records: list[MediaMetricRecord],
) -> tuple[list[int], dict[str, float]]:
    """Computes average distribution score by UTC hour and by format (single/carousel/reel)."""
    by_hour: dict[int, list[float]] = defaultdict(list)
    by_fmt: dict[str, list[float]] = defaultdict(list)
    for r in records:
        if r.hour_utc is not None:
            by_hour[r.hour_utc].append(r.distribution_score)
        by_fmt[r.post_format].append(r.distribution_score)

    ranked_hours = sorted(
        by_hour.keys(),
        key=lambda h: (sum(by_hour[h]) / max(len(by_hour[h]), 1), len(by_hour[h])),
        reverse=True,
    )[:4]
    if not ranked_hours:
        ranked_hours = [13, 16, 18, 20]

    format_scores = {
        fmt: round(sum(scores) / max(len(scores), 1), 6)
        for fmt, scores in by_fmt.items()
    }
    return ranked_hours, format_scores


def pick_best_posting_time(
    brief: PerformanceBrief | None,
    existing_scheduled_isos: list[str] | None = None,
    now_utc: datetime | None = None,
    min_lead_minutes: int = 30,
    min_gap_hours: float = 2.0,
) -> str:
    """
    Picks the next optimal UTC ISO timestamp from brief.best_hours_utc,
    avoiding collisions within `min_gap_hours` of already-scheduled posts.
    """
    base = now_utc or datetime.now(timezone.utc)
    if base.tzinfo is None:
        base = base.replace(tzinfo=timezone.utc)

    hours = sorted({h % 24 for h in ((brief.best_hours_utc if brief else None) or [13, 16, 18, 20])})
    occupied: list[datetime] = []
    for raw in existing_scheduled_isos or []:
        dt = _parse_iso_dt(raw)
        if dt is not None:
            occupied.append(dt)

    earliest = base + timedelta(minutes=min_lead_minutes)
    for day_offset in range(0, 14):
        day = (base + timedelta(days=day_offset)).date()
        for hour in hours:
            candidate = datetime(day.year, day.month, day.day, hour, 0, tzinfo=timezone.utc)
            if candidate < earliest:
                continue
            if all(abs((candidate - occ).total_seconds()) >= min_gap_hours * 3600 for occ in occupied):
                return candidate.isoformat()
    return (base + timedelta(hours=2)).replace(minute=0, second=0, microsecond=0).isoformat()


def _parse_iso_dt(raw: str | None) -> datetime | None:
    if not raw:
        return None
    try:
        dt = datetime.fromisoformat(str(raw).replace("Z", "+00:00"))
        return dt if dt.tzinfo else dt.replace(tzinfo=timezone.utc)
    except ValueError:
        return None


def build_default_brief(niche_name: str) -> PerformanceBrief:
    return PerformanceBrief(
        posts_analyzed=0,
        avg_distribution_score=0.0,
        top_performing_topics=[f"High-retention themes in {niche_name}"],
        winning_hooks=[
            "Direct single-sentence opening hook",
            "Specific, relatable observation with a subtle question or prompt",
        ],
        weak_patterns_to_avoid=[
            "Generic filler captions",
            "Overstuffed hashtag blocks",
        ],
        best_hours_utc=[13, 16, 18, 20],
        best_caption_tips=["Lead with the strongest line in the first 100 characters."],
        recommended_format_ratio=FormatRatio(
            single=0.40,
            carousel=0.60,
            rationale="Default balanced split until account-specific Instagram Insights accumulate.",
        ),
    )


def audit_performance(
    settings: Settings,
    previous_brief: PerformanceBrief | None = None,
    limit: int = 20,
) -> PerformanceBrief:
    """Fetches Feed + Reel Insights, scores posts & hours, and runs Gemini audit."""
    try:
        records = collect_media_records(settings, limit=limit, include_reels=True)
    except Exception as exc:
        logger.warning("Could not fetch Instagram Insights (%s). Using cached/default brief.", exc)
        return previous_brief or build_default_brief(settings.niche_name)

    if not records:
        return previous_brief or build_default_brief(settings.niche_name)

    avg_score = round(sum(r.distribution_score for r in records) / max(len(records), 1), 6)
    best_hours, format_scores = compute_best_hours_and_formats(records)

    if not settings.gemini_api_key:
        brief = previous_brief or build_default_brief(settings.niche_name)
        brief.posts_analyzed = len(records)
        brief.avg_distribution_score = avg_score
        brief.best_hours_utc = best_hours
        brief.format_scores = format_scores
        return brief

    summary_rows = [
        {
            "format": r.post_format,
            "hour_utc": r.hour_utc,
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
        f"You are an Instagram growth strategist auditing performance for: {settings.niche_name}.\n"
        "Distribution score = (saved * 3 + shares * 2 + comments) / max(reach, 1).\n"
        f"Recent posts & Reels:\n{json.dumps(summary_rows, indent=2)}\n"
        f"Data-computed best UTC hours: {best_hours}\n"
        f"Average score by format: {format_scores}\n\n"
        "Return strict JSON summarizing:\n"
        "- top_performing_topics (3-5)\n"
        "- winning_hooks (3-5)\n"
        "- weak_patterns_to_avoid (3-5)\n"
        "- best_caption_tips (3-5 concrete tips based on what captions worked)\n"
        "- last_post_mistake_diagnosis (why the lowest-scoring recent post underperformed & how to fix it)\n"
        "- best_hours_utc (use the top 4 UTC hours)\n"
        "- recommended_format_ratio (single vs carousel summing to 1.0)."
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
        brief.best_hours_utc = best_hours
        brief.format_scores = format_scores
        return brief
    except Exception as exc:
        logger.warning("Gemini Insights audit failed (%s); using computed metrics fallback.", exc)
        brief = previous_brief or build_default_brief(settings.niche_name)
        brief.posts_analyzed = len(records)
        brief.avg_distribution_score = avg_score
        brief.best_hours_utc = best_hours
        brief.format_scores = format_scores
        return brief
