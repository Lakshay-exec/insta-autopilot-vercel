"""Meta Webhook signature verifier & Gemini 24/7 Instagram comment reply engine."""

from __future__ import annotations

import hashlib
import hmac
import logging
import re
import time
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Any

import requests
from google import genai
from google.genai import types

from src.config import Settings

logger = logging.getLogger(__name__)

_EMOJI_RE = re.compile(
    "["
    "\U0001f300-\U0001f9ff"
    "\U0001fa70-\U0001faff"
    "\u2600-\u26ff"
    "\u2700-\u27bf"
    "]",
    flags=re.UNICODE,
)


@dataclass
class WebhookCommentEvent:
    """Normalized Instagram comment event parsed from Meta Webhook payload."""

    comment_id: str
    text: str
    author: str
    media_id: str = ""


def verify_meta_signature(
    raw_body: bytes,
    signature_header: str | None,
    app_secret: str,
) -> bool:
    """Verifies X-Hub-Signature-256 HMAC-SHA256 sent by Meta Webhooks."""
    if not app_secret or not signature_header:
        return False
    if not signature_header.startswith("sha256="):
        return False

    provided_hex = signature_header[len("sha256=") :].strip().lower()
    expected_hex = hmac.new(
        app_secret.encode("utf-8"),
        raw_body,
        hashlib.sha256,
    ).hexdigest().lower()
    return hmac.compare_digest(provided_hex, expected_hex)


def parse_comment_events(payload: dict[str, Any]) -> list[WebhookCommentEvent]:
    """Extracts Instagram comment events from Meta Webhook JSON payload."""
    events: list[WebhookCommentEvent] = []
    for entry in payload.get("entry", []):
        for change in entry.get("changes", []):
            if change.get("field") != "comments":
                continue
            val = change.get("value") or {}
            comment_id = str(val.get("id") or "").strip()
            text = str(val.get("text") or "").strip()
            author_obj = val.get("from") or {}
            author = str(author_obj.get("username") or val.get("username") or "").strip()
            media_obj = val.get("media") or {}
            media_id = str(media_obj.get("id") or "").strip()
            if comment_id:
                events.append(
                    WebhookCommentEvent(
                        comment_id=comment_id,
                        text=text,
                        author=author,
                        media_id=media_id,
                    )
                )
    return events


def is_ignored_comment(event: WebhookCommentEvent, own_username: str) -> bool:
    """Ignores own comments, empty payloads, and pure URL spam."""
    if not event.text.strip():
        return True
    own_clean = own_username.strip().lstrip("@").lower()
    author_clean = event.author.strip().lstrip("@").lower()
    if own_clean and author_clean == own_clean:
        return True
    lower_text = event.text.lower()
    if lower_text.startswith("http://") or lower_text.startswith("https://"):
        return True
    return False


def sanitize_reply(raw_reply: str) -> str:
    """Enforces <18 words, max 1 emoji, zero hashtags, and clean formatting."""
    text = raw_reply.strip().strip('"').strip("'").strip()
    text = re.sub(r"#\w+", "", text)
    text = re.sub(r"\s+", " ", text).strip()

    emojis_seen = 0
    chars: list[str] = []
    for ch in text:
        if _EMOJI_RE.match(ch):
            emojis_seen += 1
            if emojis_seen > 1:
                continue
        chars.append(ch)
    text = re.sub(r"\s+", " ", "".join(chars)).strip()

    words = text.split()
    if len(words) > 17:
        text = " ".join(words[:17]).rstrip(",;:")
        if text and text[-1] not in ".!?":
            text += "."
    return text


def generate_comment_reply(
    author: str,
    comment_text: str,
    settings: Settings,
    post_caption: str = "",
) -> str:
    if not settings.gemini_api_key:
        raise ValueError("GEMINI_API_KEY is required for generating comment replies.")

    prompt = (
        f"You are replying as {settings.brand_handle} in the niche '{settings.niche_name}'.\n"
        f"Persona: {settings.brand_persona}\n\n"
        f"Post context: {post_caption[:300]}\n"
        f"Comment from @{author or 'friend'}: {comment_text[:300]}\n\n"
        "Write one natural reply following these strict rules:\n"
        "1. Under 18 words.\n"
        "2. Maximum 1 emoji.\n"
        "3. Zero hashtags.\n"
        "4. Sound like a real creator—no robotic phrases like 'Thank you for your comment!'.\n"
        "Output ONLY the reply text."
    )

    client = genai.Client(api_key=settings.gemini_api_key)
    resp = client.models.generate_content(
        model=settings.gemini_model,
        contents=prompt,
        config=types.GenerateContentConfig(temperature=0.7),
    )
    return sanitize_reply(resp.text or "")


def post_comment_reply(
    comment_id: str,
    reply_text: str,
    access_token: str,
    graph_base_url: str,
) -> str:
    """Posts a reply via official Graph API v22.0 endpoint POST /{comment-id}/replies."""
    resp = requests.post(
        f"{graph_base_url}/{comment_id}/replies",
        data={"message": reply_text, "access_token": access_token},
        timeout=20,
    )
    if not resp.ok:
        raise RuntimeError(
            f"POST /{comment_id}/replies failed (HTTP {resp.status_code}): {resp.text[:250]}"
        )
    return str(resp.json().get("id") or "")


def handle_webhook_comments(payload: dict[str, Any], settings: Settings) -> list[dict[str, str]]:
    """Processes incoming webhook comment events and posts Gemini replies."""
    events = parse_comment_events(payload)
    results: list[dict[str, str]] = []

    for event in events:
        if is_ignored_comment(event, settings.ig_username):
            results.append({"comment_id": event.comment_id, "status": "ignored"})
            continue

        reply_text = generate_comment_reply(
            author=event.author,
            comment_text=event.text,
            settings=settings,
        )
        if not reply_text:
            results.append({"comment_id": event.comment_id, "status": "empty_reply"})
            continue

        reply_id = post_comment_reply(
            comment_id=event.comment_id,
            reply_text=reply_text,
            access_token=settings.ig_access_token,
            graph_base_url=settings.graph_base_url,
        )
        results.append(
            {
                "comment_id": event.comment_id,
                "reply_id": reply_id,
                "reply_text": reply_text,
                "status": "replied",
            }
        )
    return results


def like_comment(
    ig_user_id: str,
    comment_id: str,
    access_token: str,
    graph_base_url: str,
) -> bool:
    """
    Likes an Instagram comment (or nested reply) via official Meta Graph API:
      POST /{ig-user-id}/likes  with {"comment_id": comment_id}
    Requires permissions: instagram_basic + instagram_manage_engagement.
    Idempotent on Meta's side.
    """
    if not ig_user_id or not comment_id or not access_token:
        return False
    try:
        resp = requests.post(
            f"{graph_base_url}/{ig_user_id}/likes",
            headers={"Authorization": f"Bearer {access_token}", "Content-Type": "application/json"},
            json={"comment_id": comment_id},
            timeout=15,
        )
        if resp.ok and resp.json().get("success", True):
            return True
        logger.warning(
            "Could not like comment %s (HTTP %s): %s",
            comment_id,
            resp.status_code,
            resp.text[:220],
        )
        return False
    except requests.RequestException as exc:
        logger.warning("Comment like request error for %s: %s", comment_id, exc)
        return False


def _parse_meta_timestamp(raw: str | None) -> datetime | None:
    if not raw:
        return None
    s = raw.strip()
    # Meta often returns "+0000" instead of "+00:00"
    if len(s) >= 5 and s[-5] in {"+", "-"} and s[-3] != ":":
        s = f"{s[:-2]}:{s[-2:]}"
    try:
        dt = datetime.fromisoformat(s.replace("Z", "+00:00"))
        return dt if dt.tzinfo else dt.replace(tzinfo=timezone.utc)
    except ValueError:
        return None


def like_recent_comments_24h(
    settings: Settings,
    state: dict[str, Any],
    lookback_hours: float = 24.0,
    max_media: int = 15,
    max_likes: int = 120,
    delay_seconds: float = 0.25,
) -> dict[str, Any]:
    """
    Sweeps recent posts & Reels on the account and likes every comment (and nested reply)
    posted within the past `lookback_hours` (default 24h).
    Skips own username and IDs already recorded in state['liked_comment_ids'].
    Throttled cleanly (default 4 req/s) to stay well under Meta's 50 req / 5s limit.
    """
    token = str(state.get("active_ig_token") or settings.ig_access_token or "")
    ig_user_id = settings.ig_user_id
    if not (token and ig_user_id):
        return {"status": "skipped", "reason": "missing_ig_credentials", "newly_liked": 0}
    if getattr(settings, "ig_api_host", "facebook") == "instagram":
        return {
            "status": "skipped",
            "reason": "likes_require_facebook_login_graph_api",
            "newly_liked": 0,
        }

    cutoff = datetime.now(timezone.utc) - timedelta(hours=lookback_hours)
    own_clean = settings.ig_username.strip().lstrip("@").lower()
    liked_list: list[str] = list(state.get("liked_comment_ids") or [])
    liked_set = set(liked_list)

    stats: dict[str, Any] = {
        "status": "ok",
        "scanned_media": 0,
        "newly_liked": 0,
        "skipped_already_liked": 0,
        "skipped_old_or_own": 0,
        "errors": 0,
    }

    try:
        media_resp = requests.get(
            f"{settings.graph_base_url}/{ig_user_id}/media",
            params={"fields": "id,timestamp,comments_count", "limit": max_media, "access_token": token},
            timeout=25,
        )
        if not media_resp.ok:
            return {
                **stats,
                "status": "error",
                "reason": f"media_fetch_http_{media_resp.status_code}: {media_resp.text[:200]}",
            }
        media_items = media_resp.json().get("data") or []
    except requests.RequestException as exc:
        return {**stats, "status": "error", "reason": str(exc)}

    for item in media_items:
        if stats["newly_liked"] >= max_likes:
            break
        media_id = str(item.get("id") or "")
        if not media_id:
            continue
        stats["scanned_media"] += 1

        try:
            c_resp = requests.get(
                f"{settings.graph_base_url}/{media_id}/comments",
                params={
                    "fields": "id,username,timestamp,replies{id,username,timestamp}",
                    "limit": 50,
                    "access_token": token,
                },
                timeout=20,
            )
            if not c_resp.ok:
                stats["errors"] += 1
                continue
            comments = c_resp.json().get("data") or []
        except requests.RequestException:
            stats["errors"] += 1
            continue

        candidates: list[dict[str, Any]] = []
        for c in comments:
            candidates.append(c)
            nested = (c.get("replies") or {}).get("data") or []
            candidates.extend(nested)

        for c in candidates:
            if stats["newly_liked"] >= max_likes:
                break
            cid = str(c.get("id") or "").strip()
            if not cid:
                continue
            if cid in liked_set:
                stats["skipped_already_liked"] += 1
                continue
            author = str(c.get("username") or "").strip().lstrip("@").lower()
            if own_clean and author == own_clean:
                stats["skipped_old_or_own"] += 1
                continue
            ts = _parse_meta_timestamp(c.get("timestamp"))
            if ts is not None and ts < cutoff:
                stats["skipped_old_or_own"] += 1
                continue

            if like_comment(ig_user_id, cid, token, settings.graph_base_url):
                liked_set.add(cid)
                liked_list.append(cid)
                stats["newly_liked"] += 1
                if delay_seconds > 0:
                    time.sleep(delay_seconds)
            else:
                stats["errors"] += 1

    state["liked_comment_ids"] = liked_list[-1000:]
    return stats
