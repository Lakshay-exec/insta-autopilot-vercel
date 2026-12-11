"""Cloudflare R2 (boto3 S3-compatible) slide staging, cleanup, and private state persistence."""

from __future__ import annotations

import io
import json
import logging
import uuid
from pathlib import Path
from typing import Any

import boto3
from botocore.config import Config as BotoConfig
from botocore.exceptions import ClientError
from PIL import Image

from src.config import Settings
from src.insights import PerformanceBrief

logger = logging.getLogger(__name__)


def default_state() -> dict[str, Any]:
    """Initial empty runtime state structure stored privately in R2."""
    return {
        "active_ig_token": "",
        "last_post_at": "",
        "seen_urls": [],
        "seen_topic_hashes": [],
        "recent_topics": [],
        "used_image_ids": [],
        "published_posts": [],
        "replied_comment_ids": [],
    }


def _png_to_instagram_jpeg_bytes(image_path: Path, quality: int = 95) -> bytes:
    """Converts a 1080x1350 PNG into sRGB JPEG bytes for Graph API v22.0 compatibility."""
    with Image.open(image_path) as img:
        buf = io.BytesIO()
        img.convert("RGB").save(buf, format="JPEG", quality=quality, subsampling=0, optimize=True)
        return buf.getvalue()


class R2Storage:
    """Manages private runtime state and ephemeral slide hosting on Cloudflare R2."""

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
        """Uploads a rendered slide to R2 as an Instagram-compliant JPEG and returns (key, url)."""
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

    def delete_objects(self, keys: list[str]) -> None:
        """Deletes temporary slide objects from R2 immediately after publishing."""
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
        sanitized = dict(state)
        for key in ("seen_urls", "recent_topics", "used_image_ids", "replied_comment_ids"):
            if isinstance(sanitized.get(key), list):
                sanitized[key] = sanitized[key][-300:]
        if isinstance(sanitized.get("seen_topic_hashes"), list):
            sanitized["seen_topic_hashes"] = sanitized["seen_topic_hashes"][-600:]
        if isinstance(sanitized.get("published_posts"), list):
            sanitized["published_posts"] = sanitized["published_posts"][-100:]
        self._put_json(self.settings.effective_state_bucket, self.settings.r2_state_key, sanitized)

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
