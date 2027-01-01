"""Object storage backends (Vercel Blob or Cloudflare R2) for media staging and state sync."""

from __future__ import annotations

import io
import json
import logging
import uuid
from pathlib import Path
from typing import Any

import boto3
import requests
from botocore.config import Config as BotoConfig
from botocore.exceptions import ClientError
from PIL import Image

from src.config import Settings
from src.insights import PerformanceBrief

logger = logging.getLogger(__name__)

_BLOB_API_BASE = "https://blob.vercel-storage.com"
_BLOB_API_VERSION = "12"


def default_state() -> dict[str, Any]:
    """Initial empty, niche-neutral runtime state structure."""
    return {
        "active_ig_token": "",
        "last_post_at": "",
        "seen_urls": [],
        "seen_topic_hashes": [],
        "recent_topics": [],
        "recent_headlines": [],
        "used_image_ids": [],
        "banned_image_ids": [],
        "banned_image_hashes": [],
        "published_posts": [],
        "replied_comment_ids": [],
        "liked_comment_ids": [],
        "telegram_chat_id": "",
        "pending_drafts": [],
        "scheduled_uploads": [],
        "chat_history": [],
        "active_batch": {},
        "last_batch_date": "",
        "awaiting_rejection_draft_id": "",
        "awaiting_slide_fix": {},
        "cleanup_message_ids": [],
        "ephemeral_message_ids": [],
        "timed_messages": [],
        "rejection_lessons": [],
        "winning_patterns": [],
        "compounding_stats": {"approved_count": 0, "rejected_count": 0, "iteration": 0},
        "bot_settings": {
            "niche": "",
            "persona": "",
            "tone_rules": "",
            "default_hashtags": [],
            "post_format": "single",
            "posts_per_day": 2,
            "quality_passes": 3,
            "auto_like_comments_24h": True,
            "subreddits": [],
            "rss_feeds": [],
            "topic_seeds": [],
            "visual_keywords": [],
            "setup_step": "",
            "ig_user_id": "",
            "ig_username": "",
        },
    }


def _sanitize_state(state: dict[str, Any]) -> dict[str, Any]:
    sanitized = dict(state)
    for key in (
        "seen_urls",
        "recent_topics",
        "recent_headlines",
        "used_image_ids",
        "replied_comment_ids",
    ):
        if isinstance(sanitized.get(key), list):
            sanitized[key] = sanitized[key][-400:]
    if isinstance(sanitized.get("liked_comment_ids"), list):
        sanitized["liked_comment_ids"] = sanitized["liked_comment_ids"][-1000:]
    if isinstance(sanitized.get("seen_topic_hashes"), list):
        sanitized["seen_topic_hashes"] = sanitized["seen_topic_hashes"][-800:]
    if isinstance(sanitized.get("banned_image_ids"), list):
        sanitized["banned_image_ids"] = sanitized["banned_image_ids"][-1000:]
    if isinstance(sanitized.get("banned_image_hashes"), list):
        sanitized["banned_image_hashes"] = sanitized["banned_image_hashes"][-1000:]
    if isinstance(sanitized.get("timed_messages"), list):
        sanitized["timed_messages"] = sanitized["timed_messages"][-120:]
    if isinstance(sanitized.get("published_posts"), list):
        sanitized["published_posts"] = sanitized["published_posts"][-150:]
    if isinstance(sanitized.get("pending_drafts"), list):
        sanitized["pending_drafts"] = sanitized["pending_drafts"][-60:]
    if isinstance(sanitized.get("scheduled_uploads"), list):
        sanitized["scheduled_uploads"] = sanitized["scheduled_uploads"][-60:]
    if isinstance(sanitized.get("chat_history"), list):
        sanitized["chat_history"] = sanitized["chat_history"][-16:]
    if isinstance(sanitized.get("rejection_lessons"), list):
        sanitized["rejection_lessons"] = sanitized["rejection_lessons"][-60:]
    if isinstance(sanitized.get("winning_patterns"), list):
        sanitized["winning_patterns"] = sanitized["winning_patterns"][-50:]
    return sanitized


def _png_to_instagram_jpeg_bytes(image_path: Path, quality: int = 95) -> bytes:
    """Converts a 1080x1350 PNG into sRGB JPEG bytes for Graph API compatibility."""
    with Image.open(image_path) as img:
        buf = io.BytesIO()
        img.convert("RGB").save(buf, format="JPEG", quality=quality, subsampling=0, optimize=True)
        return buf.getvalue()


class VercelBlobStorage:
    """Zero-card Vercel Blob storage backend using BLOB_READ_WRITE_TOKEN."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.token = settings.blob_read_write_token
        self._headers = {
            "Authorization": f"Bearer {self.token}",
            "x-api-version": _BLOB_API_VERSION,
        }

    def _put_bytes(self, pathname: str, body: bytes, content_type: str) -> str:
        clean_path = pathname.lstrip("/")
        resp = requests.put(
            _BLOB_API_BASE,
            params={"pathname": clean_path},
            headers={
                **self._headers,
                "x-content-type": content_type,
                "x-add-random-suffix": "0",
                "x-allow-overwrite": "1",
                "x-access": "public",
                "x-vercel-blob-access": "public",
            },
            data=body,
            timeout=60,
        )
        if not resp.ok and "private store" in resp.text.lower():
            resp = requests.put(
                _BLOB_API_BASE,
                params={"pathname": clean_path},
                headers={
                    **self._headers,
                    "x-content-type": content_type,
                    "x-add-random-suffix": "0",
                    "x-allow-overwrite": "1",
                    "x-access": "private",
                    "x-vercel-blob-access": "private",
                },
                data=body,
                timeout=60,
            )
        resp.raise_for_status()
        return str(resp.json()["url"])

    def _get_json(self, pathname: str) -> dict[str, Any] | None:
        clean_path = pathname.lstrip("/")
        resp = requests.get(
            _BLOB_API_BASE,
            headers=self._headers,
            params={"prefix": clean_path, "limit": 5},
            timeout=20,
        )
        resp.raise_for_status()
        for blob in resp.json().get("blobs", []):
            if blob.get("pathname") == clean_path and blob.get("url"):
                file_resp = requests.get(blob["url"], headers=self._headers, timeout=20)
                if not file_resp.ok:
                    file_resp = requests.get(blob["url"], timeout=20)
                if file_resp.status_code == 404:
                    return None
                file_resp.raise_for_status()
                return json.loads(file_resp.text)
        return None

    def upload_slide(self, slide_path: Path, run_id: str | None = None) -> tuple[str, str]:
        batch = run_id or uuid.uuid4().hex[:12]
        pathname = f"{self.settings.r2_slides_prefix}/{batch}/{slide_path.stem}.jpg"
        jpeg_bytes = _png_to_instagram_jpeg_bytes(slide_path)
        url = self._put_bytes(pathname, jpeg_bytes, "image/jpeg")
        return url, url

    def upload_bytes(self, pathname: str, body: bytes, content_type: str) -> tuple[str, str]:
        """Uploads raw bytes (e.g. user-uploaded photo or MP4 Reel) and returns (key, public_url)."""
        url = self._put_bytes(pathname, body, content_type)
        return url, url

    def list_objects(self, prefix: str, limit: int = 100) -> list[dict[str, str]]:
        clean_prefix = prefix.lstrip("/")
        try:
            resp = requests.get(
                _BLOB_API_BASE,
                headers=self._headers,
                params={"prefix": clean_prefix, "limit": limit},
                timeout=20,
            )
            resp.raise_for_status()
            return [
                {"key": str(b.get("pathname") or ""), "url": str(b.get("url") or "")}
                for b in (resp.json().get("blobs") or [])
                if b.get("url")
            ]
        except Exception as exc:
            logger.warning("Failed to list Vercel Blob prefix '%s': %s", clean_prefix, exc)
            return []

    def delete_objects(self, keys_or_urls: list[str]) -> None:
        urls = [u for u in keys_or_urls if u.startswith("http")]
        if not urls:
            return
        try:
            resp = requests.post(
                f"{_BLOB_API_BASE}/delete",
                headers={**self._headers, "Content-Type": "application/json"},
                json={"urls": urls},
                timeout=20,
            )
            resp.raise_for_status()
        except Exception as exc:
            logger.warning("Failed to delete temporary Vercel Blob objects: %s", exc)

    def load_state(self) -> dict[str, Any]:
        data = self._get_json(self.settings.r2_state_key)
        state = default_state()
        if isinstance(data, dict):
            state.update(data)
        return state

    def save_state(self, state: dict[str, Any]) -> None:
        payload = json.dumps(_sanitize_state(state), indent=2, ensure_ascii=False).encode("utf-8")
        self._put_bytes(self.settings.r2_state_key, payload, "application/json")

    def load_performance_brief(self) -> PerformanceBrief | None:
        data = self._get_json(self.settings.r2_brief_key)
        if not data:
            return None
        try:
            return PerformanceBrief.model_validate(data)
        except Exception:
            return None

    def save_performance_brief(self, brief: PerformanceBrief) -> None:
        payload = json.dumps(brief.model_dump(), indent=2, ensure_ascii=False).encode("utf-8")
        self._put_bytes(self.settings.r2_brief_key, payload, "application/json")


class R2Storage:
    """Cloudflare R2 (boto3 S3-compatible) media hosting and private state backend."""

    def __init__(self, settings: Settings, s3_client: Any | None = None) -> None:
        self.settings = settings
        if s3_client is not None:
            self.client = s3_client
        else:
            endpoint_url = f"https://{settings.r2_account_id}.r2.cloudflarestorage.com"
            self.client = boto3.client(
                "s3",
                endpoint_url=endpoint_url,
                aws_access_key_id=settings.r2_access_key_id,
                aws_secret_access_key=settings.r2_secret_access_key,
                region_name="auto",
                config=BotoConfig(signature_version="s3v4"),
            )

    def build_public_url(self, object_key: str) -> str:
        clean_key = object_key.lstrip("/")
        return f"{self.settings.r2_public_base_url}/{clean_key}"

    def upload_slide(self, slide_path: Path, run_id: str | None = None) -> tuple[str, str]:
        batch = run_id or uuid.uuid4().hex[:12]
        object_key = f"{self.settings.r2_slides_prefix}/{batch}/{slide_path.stem}.jpg"
        jpeg_bytes = _png_to_instagram_jpeg_bytes(slide_path)

        self.client.put_object(
            Bucket=self.settings.r2_bucket_name,
            Key=object_key,
            Body=jpeg_bytes,
            ContentType="image/jpeg",
            CacheControl="public, max-age=3600",
        )
        return object_key, self.build_public_url(object_key)

    def upload_bytes(self, pathname: str, body: bytes, content_type: str) -> tuple[str, str]:
        clean_key = pathname.lstrip("/")
        self.client.put_object(
            Bucket=self.settings.r2_bucket_name,
            Key=clean_key,
            Body=body,
            ContentType=content_type,
            CacheControl="public, max-age=86400",
        )
        return clean_key, self.build_public_url(clean_key)

    def list_objects(self, prefix: str, limit: int = 100) -> list[dict[str, str]]:
        clean_prefix = prefix.lstrip("/")
        try:
            resp = self.client.list_objects_v2(
                Bucket=self.settings.r2_bucket_name,
                Prefix=clean_prefix,
                MaxKeys=limit,
            )
            return [
                {"key": str(o["Key"]), "url": self.build_public_url(str(o["Key"]))}
                for o in (resp.get("Contents") or [])
                if o.get("Key")
            ]
        except Exception as exc:
            logger.warning("Failed to list R2 prefix '%s': %s", clean_prefix, exc)
            return []

    def delete_objects(self, keys: list[str]) -> None:
        for key in keys:
            try:
                self.client.delete_object(Bucket=self.settings.r2_bucket_name, Key=key)
            except Exception as exc:
                logger.warning("Failed to delete temporary R2 object '%s': %s", key, exc)

    def _get_json(self, bucket: str, key: str) -> dict[str, Any] | None:
        try:
            resp = self.client.get_object(Bucket=bucket, Key=key)
            return json.loads(resp["Body"].read().decode("utf-8"))
        except ClientError as exc:
            code = exc.response.get("Error", {}).get("Code", "")
            if code in {"NoSuchKey", "404", "NotFound"}:
                return None
            raise

    def _put_json(self, bucket: str, key: str, payload: dict[str, Any]) -> None:
        self.client.put_object(
            Bucket=bucket,
            Key=key,
            Body=json.dumps(payload, indent=2, ensure_ascii=False).encode("utf-8"),
            ContentType="application/json",
        )

    def load_state(self) -> dict[str, Any]:
        data = self._get_json(self.settings.effective_state_bucket, self.settings.r2_state_key)
        state = default_state()
        if isinstance(data, dict):
            state.update(data)
        return state

    def save_state(self, state: dict[str, Any]) -> None:
        self._put_json(
            self.settings.effective_state_bucket,
            self.settings.r2_state_key,
            _sanitize_state(state),
        )

    def load_performance_brief(self) -> PerformanceBrief | None:
        data = self._get_json(self.settings.effective_state_bucket, self.settings.r2_brief_key)
        if not data:
            return None
        try:
            return PerformanceBrief.model_validate(data)
        except Exception:
            return None

    def save_performance_brief(self, brief: PerformanceBrief) -> None:
        self._put_json(
            self.settings.effective_state_bucket,
            self.settings.r2_brief_key,
            brief.model_dump(),
        )


class SupabaseStorage:
    """100% free, zero-credit-card Supabase Storage backend over pure REST API."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.base_url = settings.supabase_url.rstrip("/")
        self.key = settings.supabase_service_key
        self.public_bucket = settings.supabase_bucket or "autopilot"
        self.private_bucket = settings.supabase_private_bucket or self.public_bucket
        self._headers = {
            "Authorization": f"Bearer {self.key}",
            "apikey": self.key,
        }

    def _public_url(self, bucket: str, path: str) -> str:
        return f"{self.base_url}/storage/v1/object/public/{bucket}/{path.lstrip('/')}"

    def _upload_raw(self, bucket: str, path: str, body: bytes, content_type: str) -> str:
        clean = path.lstrip("/")
        resp = requests.post(
            f"{self.base_url}/storage/v1/object/{bucket}/{clean}",
            headers={**self._headers, "Content-Type": content_type, "x-upsert": "true"},
            data=body,
            timeout=60,
        )
        resp.raise_for_status()
        return clean

    def _get_json(self, bucket: str, path: str) -> dict[str, Any] | None:
        clean = path.lstrip("/")
        resp = requests.get(
            f"{self.base_url}/storage/v1/object/authenticated/{bucket}/{clean}",
            headers=self._headers,
            timeout=20,
        )
        if resp.status_code in (400, 404):
            return None
        resp.raise_for_status()
        return json.loads(resp.text)

    def upload_slide(self, slide_path: Path, run_id: str | None = None) -> tuple[str, str]:
        batch = run_id or uuid.uuid4().hex[:12]
        obj_path = f"{self.settings.r2_slides_prefix}/{batch}/{slide_path.stem}.jpg"
        jpeg_bytes = _png_to_instagram_jpeg_bytes(slide_path)
        self._upload_raw(self.public_bucket, obj_path, jpeg_bytes, "image/jpeg")
        return obj_path, self._public_url(self.public_bucket, obj_path)

    def upload_bytes(self, pathname: str, body: bytes, content_type: str) -> tuple[str, str]:
        clean = self._upload_raw(self.public_bucket, pathname, body, content_type)
        return clean, self._public_url(self.public_bucket, clean)

    def list_objects(self, prefix: str, limit: int = 100) -> list[dict[str, str]]:
        clean = prefix.strip("/")
        try:
            resp = requests.post(
                f"{self.base_url}/storage/v1/object/list/{self.public_bucket}",
                headers={**self._headers, "Content-Type": "application/json"},
                json={"prefix": clean, "limit": limit, "offset": 0},
                timeout=20,
            )
            resp.raise_for_status()
            out: list[dict[str, str]] = []
            for item in resp.json() or []:
                name = str(item.get("name") or "")
                if not name or item.get("id") is None:
                    continue
                full = f"{clean}/{name}" if clean else name
                out.append({"key": full, "url": self._public_url(self.public_bucket, full)})
            return out
        except Exception as exc:
            logger.warning("Failed to list Supabase prefix '%s': %s", clean, exc)
            return []

    def delete_objects(self, keys: list[str]) -> None:
        clean_keys = [k.lstrip("/") for k in keys if k and not k.startswith("http")]
        if not clean_keys:
            return
        try:
            requests.delete(
                f"{self.base_url}/storage/v1/object/{self.public_bucket}",
                headers={**self._headers, "Content-Type": "application/json"},
                json={"prefixes": clean_keys},
                timeout=20,
            )
        except Exception as exc:
            logger.warning("Failed to delete Supabase objects: %s", exc)

    def load_state(self) -> dict[str, Any]:
        data = self._get_json(self.private_bucket, self.settings.r2_state_key)
        state = default_state()
        if isinstance(data, dict):
            state.update(data)
        return state

    def save_state(self, state: dict[str, Any]) -> None:
        payload = json.dumps(_sanitize_state(state), indent=2, ensure_ascii=False).encode("utf-8")
        self._upload_raw(self.private_bucket, self.settings.r2_state_key, payload, "application/json")

    def load_performance_brief(self) -> PerformanceBrief | None:
        data = self._get_json(self.private_bucket, self.settings.r2_brief_key)
        if not data:
            return None
        try:
            return PerformanceBrief.model_validate(data)
        except Exception:
            return None

    def save_performance_brief(self, brief: PerformanceBrief) -> None:
        payload = json.dumps(brief.model_dump(), indent=2, ensure_ascii=False).encode("utf-8")
        self._upload_raw(self.private_bucket, self.settings.r2_brief_key, payload, "application/json")


def create_storage(settings: Settings) -> SupabaseStorage | VercelBlobStorage | R2Storage | None:
    if settings.has_supabase_credentials():
        return SupabaseStorage(settings)
    if settings.has_blob_credentials():
        return VercelBlobStorage(settings)
    if settings.has_r2_credentials():
        return R2Storage(settings)
    return None
