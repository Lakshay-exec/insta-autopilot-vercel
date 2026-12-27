"""Official Instagram Graph API v22.0 3-step single & carousel feed publisher."""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any

import requests

from src.config import Settings

logger = logging.getLogger(__name__)


@dataclass
class PublishResult:
    """Metadata returned after successful Instagram media_publish."""

    media_id: str
    container_id: str
    post_type: str
    slide_count: int
    published_at: str


def _meta_error(resp: requests.Response) -> str:
    try:
        err = resp.json().get("error", {})
        msg = err.get("message")
        code = err.get("code")
        subcode = err.get("error_subcode")
        if msg:
            return f"HTTP {resp.status_code} (code={code}, subcode={subcode}): {msg}"
    except Exception:
        pass
    return f"HTTP {resp.status_code}: {resp.text[:300]}"


def get_active_ig_token(settings: Settings, state: dict[str, Any]) -> str:
    return str(state.get("active_ig_token") or settings.ig_access_token or "")


def auto_refresh_ig_token(settings: Settings, state: dict[str, Any]) -> str:
    token = get_active_ig_token(settings, state)
    if (
        not settings.auto_refresh_token
        or not token
        or not settings.meta_app_id
        or not settings.meta_app_secret
    ):
        return token

    try:
        resp = requests.get(
            f"{settings.graph_base_url}/oauth/access_token",
            params={
                "grant_type": "fb_exchange_token",
                "client_id": settings.meta_app_id,
                "client_secret": settings.meta_app_secret,
                "fb_exchange_token": token,
            },
            timeout=25,
        )
        if resp.ok and resp.json().get("access_token"):
            new_token = str(resp.json()["access_token"])
            state["active_ig_token"] = new_token
            return new_token
    except requests.RequestException as exc:
        logger.warning("Token refresh request error (%s); keeping active token.", exc)
    return token


def resolve_instagram_user_id(ig_user_id: str, token: str, graph_base_url: str) -> str:
    try:
        resp = requests.get(
            f"{graph_base_url}/{ig_user_id}",
            params={
                "fields": "instagram_business_account,connected_instagram_account",
                "access_token": token,
            },
            timeout=20,
        )
        if resp.ok:
            data = resp.json()
            acc = data.get("instagram_business_account") or data.get("connected_instagram_account")
            if acc and acc.get("id"):
                return str(acc["id"])
    except requests.RequestException:
        pass
    return ig_user_id


def _create_media_container(
    ig_user_id: str,
    token: str,
    graph_base_url: str,
    payload: dict[str, Any],
) -> str:
    url = f"{graph_base_url}/{ig_user_id}/media"
    request_payload = dict(payload)
    request_payload["access_token"] = token

    resp = requests.post(url, data=request_payload, timeout=30)
    if not resp.ok and "is_ai_generated" in request_payload:
        if "is_ai_generated" in resp.text.lower() or resp.status_code == 400:
            fallback = {k: v for k, v in request_payload.items() if k != "is_ai_generated"}
            resp = requests.post(url, data=fallback, timeout=30)

    if not resp.ok:
        raise RuntimeError(f"Failed to create media container: {_meta_error(resp)}")

    creation_id = resp.json().get("id")
    if not creation_id:
        raise RuntimeError(f"Container response missing id: {resp.text[:250]}")
    return str(creation_id)


def wait_for_container_finished(
    container_id: str,
    token: str,
    graph_base_url: str,
    timeout_seconds: int = 120,
    poll_interval: float = 3.0,
) -> None:
    deadline = time.monotonic() + timeout_seconds
    url = f"{graph_base_url}/{container_id}"

    while True:
        resp = requests.get(
            url,
            params={"fields": "status_code,status", "access_token": token},
            timeout=20,
        )
        if not resp.ok:
            raise RuntimeError(f"Failed polling container {container_id}: {_meta_error(resp)}")
        data = resp.json()
        status_code = str(data.get("status_code") or "").upper()
        if status_code == "FINISHED":
            return
        if status_code in {"ERROR", "EXPIRED"}:
            raise RuntimeError(f"Container {container_id} failed: {status_code} ({data.get('status')})")
        if time.monotonic() >= deadline:
            raise TimeoutError(f"Timed out waiting for container {container_id} ({status_code}).")
        time.sleep(poll_interval)


def _publish_container(
    ig_user_id: str,
    container_id: str,
    token: str,
    graph_base_url: str,
) -> str:
    resp = requests.post(
        f"{graph_base_url}/{ig_user_id}/media_publish",
        data={"creation_id": container_id, "access_token": token},
        timeout=30,
    )
    if not resp.ok:
        raise RuntimeError(f"media_publish failed for {container_id}: {_meta_error(resp)}")
    media_id = resp.json().get("id")
    if not media_id:
        raise RuntimeError(f"media_publish response missing id: {resp.text[:250]}")
    return str(media_id)


def publish_single_post(
    ig_user_id: str,
    token: str,
    graph_base_url: str,
    image_url: str,
    caption: str,
    is_ai_generated: bool = False,
) -> PublishResult:
    container_id = _create_media_container(
        ig_user_id,
        token,
        graph_base_url,
        {
            "image_url": image_url,
            "caption": caption,
            "is_ai_generated": "true" if is_ai_generated else "false",
        },
    )
    wait_for_container_finished(container_id, token, graph_base_url)
    media_id = _publish_container(ig_user_id, container_id, token, graph_base_url)
    return PublishResult(
        media_id=media_id,
        container_id=container_id,
        post_type="single",
        slide_count=1,
        published_at=datetime.now(timezone.utc).isoformat(),
    )


def publish_carousel_post(
    ig_user_id: str,
    token: str,
    graph_base_url: str,
    image_urls: list[str],
    caption: str,
    is_ai_generated: bool = False,
) -> PublishResult:
    if not (2 <= len(image_urls) <= 10):
        raise ValueError(f"Instagram carousel requires 2-10 images, got {len(image_urls)}.")

    child_ids: list[str] = []
    for img_url in image_urls:
        child_id = _create_media_container(
            ig_user_id,
            token,
            graph_base_url,
            {"image_url": img_url, "is_carousel_item": "true"},
        )
        child_ids.append(child_id)

    for child_id in child_ids:
        wait_for_container_finished(child_id, token, graph_base_url)

    parent_id = _create_media_container(
        ig_user_id,
        token,
        graph_base_url,
        {
            "media_type": "CAROUSEL",
            "children": ",".join(child_ids),
            "caption": caption,
            "is_ai_generated": "true" if is_ai_generated else "false",
        },
    )
    wait_for_container_finished(parent_id, token, graph_base_url)
    media_id = _publish_container(ig_user_id, parent_id, token, graph_base_url)
    return PublishResult(
        media_id=media_id,
        container_id=parent_id,
        post_type="carousel",
        slide_count=len(image_urls),
        published_at=datetime.now(timezone.utc).isoformat(),
    )


def publish_reel_post(
    ig_user_id: str,
    token: str,
    graph_base_url: str,
    video_url: str,
    caption: str,
    share_to_feed: bool = True,
    is_ai_generated: bool = False,
) -> PublishResult:
    """Publishes an Instagram Reel via official Graph API (media_type=REELS)."""
    container_id = _create_media_container(
        ig_user_id,
        token,
        graph_base_url,
        {
            "media_type": "REELS",
            "video_url": video_url,
            "caption": caption,
            "share_to_feed": "true" if share_to_feed else "false",
            "is_ai_generated": "true" if is_ai_generated else "false",
        },
    )
    wait_for_container_finished(container_id, token, graph_base_url, timeout_seconds=240, poll_interval=4.0)
    media_id = _publish_container(ig_user_id, container_id, token, graph_base_url)
    return PublishResult(
        media_id=media_id,
        container_id=container_id,
        post_type="reel",
        slide_count=1,
        published_at=datetime.now(timezone.utc).isoformat(),
    )
