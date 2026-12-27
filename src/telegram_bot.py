"""Telegram Bot API client for 24h pre-publish approval and rejection feedback learning."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import requests

logger = logging.getLogger(__name__)

# 10 distinct sample styles for testing & showcase
SAMPLE_STYLE_MATRIX: list[tuple[str, str, str, str, str]] = [
    ("single", "editorial_serif", "cinematic_warm", "lower_left", "1. Editorial Serif + Warm Cinema"),
    ("carousel", "storybook_caps", "matte_storybook", "upper_center", "2. Storybook Caps + Matte Film"),
    ("single", "bold_modern", "vivid_cinema", "upper_center", "3. Bold Modern + Vivid Cinema"),
    ("carousel", "poetic_italic", "cinematic_warm", "center_float", "4. Poetic Italic + Center Float"),
    ("single", "minimal_mono", "monochrome_noir", "upper_left", "5. Minimal Mono + Noir B&W"),
    ("carousel", "cinematic_display", "vivid_cinema", "lower_left", "6. Cinematic Display + Lower Third"),
    ("single", "storybook_caps", "matte_storybook", "lower_left", "7. Storybook Single + Matte Grain"),
    ("carousel", "bold_modern", "monochrome_noir", "upper_center", "8. Bold Modern + Monochrome Noir"),
    ("single", "poetic_italic", "vivid_cinema", "upper_left", "9. Poetic Italic + Vivid Cinema"),
    ("carousel", "editorial_serif", "matte_storybook", "upper_center", "10. Editorial Serif Carousel + Matte"),
]


def _api_url(token: str, method: str) -> str:
    return f"https://api.telegram.org/bot{token}/{method}"


def send_message(
    token: str,
    chat_id: str | int,
    text: str,
    reply_markup: dict[str, Any] | None = None,
) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "chat_id": str(chat_id),
        "text": text,
    }
    if reply_markup is not None:
        payload["reply_markup"] = reply_markup
    resp = requests.post(_api_url(token, "sendMessage"), json=payload, timeout=20)
    resp.raise_for_status()
    return resp.json()


def answer_callback_query(token: str, callback_query_id: str, text: str = "") -> None:
    payload: dict[str, Any] = {"callback_query_id": callback_query_id}
    if text:
        payload["text"] = text[:180]
    try:
        requests.post(_api_url(token, "answerCallbackQuery"), json=payload, timeout=10)
    except Exception as exc:
        logger.debug("answerCallbackQuery failed: %s", exc)


def edit_message_reply_markup(
    token: str,
    chat_id: str | int,
    message_id: int,
    reply_markup: dict[str, Any] | None = None,
) -> None:
    payload: dict[str, Any] = {
        "chat_id": str(chat_id),
        "message_id": message_id,
        "reply_markup": reply_markup or {"inline_keyboard": []},
    }
    try:
        requests.post(_api_url(token, "editMessageReplyMarkup"), json=payload, timeout=12)
    except Exception as exc:
        logger.debug("editMessageReplyMarkup failed: %s", exc)


def delete_messages(token: str, chat_id: str | int, message_ids: list[int]) -> None:
    """Best-effort Telegram chat cleaner: removes old preview/prompt messages."""
    for mid in message_ids:
        if not mid:
            continue
        try:
            requests.post(
                _api_url(token, "deleteMessage"),
                json={"chat_id": str(chat_id), "message_id": int(mid)},
                timeout=10,
            )
        except Exception as exc:
            logger.debug("deleteMessage(%s) skipped: %s", mid, exc)


def edit_message_text(
    token: str,
    chat_id: str | int,
    message_id: int,
    text: str,
    reply_markup: dict[str, Any] | None = None,
) -> None:
    payload: dict[str, Any] = {
        "chat_id": str(chat_id),
        "message_id": message_id,
        "text": text,
    }
    if reply_markup is not None:
        payload["reply_markup"] = reply_markup
    try:
        requests.post(_api_url(token, "editMessageText"), json=payload, timeout=12)
    except Exception as exc:
        logger.debug("editMessageText failed: %s", exc)


def set_telegram_webhook(token: str, webhook_url: str, secret_token: str = "") -> dict[str, Any]:
    payload: dict[str, Any] = {
        "url": webhook_url,
        "allowed_updates": ["message", "callback_query"],
    }
    if secret_token:
        payload["secret_token"] = secret_token
    resp = requests.post(_api_url(token, "setWebhook"), json=payload, timeout=20)
    resp.raise_for_status()
    return resp.json()


def download_telegram_file(token: str, file_id: str) -> tuple[bytes, str]:
    """Downloads a user-uploaded photo or video/Reel from Telegram Bot API."""
    meta_resp = requests.get(
        _api_url(token, "getFile"),
        params={"file_id": file_id},
        timeout=20,
    )
    meta_resp.raise_for_status()
    file_path = str((meta_resp.json().get("result") or {}).get("file_path") or "")
    if not file_path:
        raise RuntimeError(f"Telegram getFile returned empty file_path for {file_id}")
    dl_resp = requests.get(
        f"https://api.telegram.org/file/bot{token}/{file_path}",
        timeout=90,
    )
    dl_resp.raise_for_status()
    return dl_resp.content, file_path


def main_menu_keyboard() -> dict[str, Any]:
    """Persistent Telegram reply keyboard."""
    return {
        "keyboard": [
            [
                {"text": "✨ Generate New"},
                {"text": "📅 Scheduled Posts"},
                {"text": "📊 Analytics"},
            ],
            [
                {"text": "❤️ Like 24h Comments"},
                {"text": "🎯 Fix Carousel Slide"},
            ],
        ],
        "resize_keyboard": True,
        "is_persistent": True,
    }


def _approval_keyboard(draft_id: str, post_type: str = "single") -> dict[str, Any]:
    row = [
        {"text": "✅ Approve", "callback_data": f"approve:{draft_id}"},
        {"text": "❌ Reject", "callback_data": f"reject:{draft_id}"},
    ]
    if post_type == "carousel":
        row.append({"text": "🎯 Fix 1 Slide", "callback_data": f"fixslide:{draft_id}"})
    return {"inline_keyboard": [row]}


def slide_picker_keyboard(draft_id: str, slide_count: int) -> dict[str, Any]:
    """Inline buttons to point out one specific slide from a carousel."""
    buttons = [
        {"text": f"Slide {i}", "callback_data": f"pickslide:{draft_id}:{i}"}
        for i in range(1, min(slide_count, 10) + 1)
    ]
    rows = [buttons[i : i + 3] for i in range(0, len(buttons), 3)]
    return {"inline_keyboard": rows}


def setup_menu_keyboard(bot_settings: dict[str, Any]) -> dict[str, Any]:
    """Interactive in-bot configuration panel for new open-source users."""
    fmt = str(bot_settings.get("post_format", "single")).upper()
    freq = int(bot_settings.get("posts_per_day", 1))
    q_passes = int(bot_settings.get("quality_passes", 10))
    return {
        "inline_keyboard": [
            [
                {"text": f"🖼️ Format: {fmt}", "callback_data": "setup:cycle_format"},
                {"text": f"📅 {freq} Post/Day", "callback_data": "setup:cycle_freq"},
            ],
            [
                {"text": f"🧠 AI Polish: {q_passes}x", "callback_data": "setup:cycle_quality"},
                {"text": "🎯 Edit Niche", "callback_data": "setup:niche"},
            ],
            [
                {"text": "🔑 Set IG Token & ID", "callback_data": "setup:ig"},
                {"text": "✅ Done", "callback_data": "setup:done"},
            ],
        ]
    }


def _format_draft_summary(draft: dict[str, Any], label: str = "") -> str:
    header = f"📸 {label}\n" if label else ""
    sched = draft.get("scheduled_date") or "Sample"
    slot = draft.get("slot") or "-"
    p_type = str(draft.get("post_type", "single")).upper()
    t_style = draft.get("typography_style", "")
    c_preset = draft.get("color_preset", "")
    caption = str(draft.get("caption", "")).strip()
    if len(caption) > 350:
        caption = caption[:347] + "..."
    return (
        f"{header}"
        f"Draft `{draft['draft_id']}` | Slot {slot} | For: {sched}\n"
        f"Type: {p_type} ({len(draft.get('headlines', []))} slide(s))\n"
        f"Style: {t_style} + {c_preset}\n\n"
        f"{caption}"
    )


def send_draft_for_approval(
    token: str,
    chat_id: str | int,
    draft: dict[str, Any],
    local_paths: list[Path] | None = None,
    label: str = "",
) -> tuple[int, list[int]]:
    """
    Sends the rendered post (single image or carousel media group) to Telegram
    with inline Approve / Reject buttons. Returns (control_message_id, all_sent_message_ids).
    """
    summary = _format_draft_summary(draft, label=label)
    keyboard = _approval_keyboard(draft["draft_id"], post_type=str(draft.get("post_type", "single")))
    slide_urls: list[str] = list(draft.get("slide_urls") or [])

    if local_paths:
        if len(local_paths) == 1:
            with local_paths[0].open("rb") as fh:
                resp = requests.post(
                    _api_url(token, "sendPhoto"),
                    data={
                        "chat_id": str(chat_id),
                        "caption": summary[:1020],
                        "reply_markup": json.dumps(keyboard),
                    },
                    files={"photo": (local_paths[0].name, fh, "image/png")},
                    timeout=45,
                )
            resp.raise_for_status()
            mid = int(resp.json()["result"]["message_id"])
            return mid, [mid]

        media = []
        files = {}
        handles = []
        try:
            for i, p in enumerate(local_paths[:10]):
                field = f"slide_{i}"
                fh = p.open("rb")
                handles.append(fh)
                files[field] = (p.name, fh, "image/png")
                media.append({"type": "photo", "media": f"attach://{field}"})
            resp = requests.post(
                _api_url(token, "sendMediaGroup"),
                data={"chat_id": str(chat_id), "media": json.dumps(media)},
                files=files,
                timeout=60,
            )
            resp.raise_for_status()
            group_ids = [int(m["message_id"]) for m in resp.json().get("result", []) if m.get("message_id")]
        finally:
            for fh in handles:
                fh.close()
        ctrl = send_message(token, chat_id, summary, reply_markup=keyboard)
        ctrl_id = int(ctrl["result"]["message_id"])
        return ctrl_id, group_ids + [ctrl_id]

    if len(slide_urls) == 1:
        resp = requests.post(
            _api_url(token, "sendPhoto"),
            json={
                "chat_id": str(chat_id),
                "photo": slide_urls[0],
                "caption": summary[:1020],
                "reply_markup": keyboard,
            },
            timeout=30,
        )
        resp.raise_for_status()
        mid = int(resp.json()["result"]["message_id"])
        return mid, [mid]

    media = [{"type": "photo", "media": url} for url in slide_urls[:10]]
    resp = requests.post(
        _api_url(token, "sendMediaGroup"),
        json={"chat_id": str(chat_id), "media": media},
        timeout=45,
    )
    resp.raise_for_status()
    group_ids = [int(m["message_id"]) for m in resp.json().get("result", []) if m.get("message_id")]
    ctrl = send_message(token, chat_id, summary, reply_markup=keyboard)
    ctrl_id = int(ctrl["result"]["message_id"])
    return ctrl_id, group_ids + [ctrl_id]


def send_indexed_batch(
    token: str,
    chat_id: str | int,
    batch_items: list[dict[str, Any]],
    scheduled_date: str,
) -> list[int]:
    """
    Sends up to 20 numbered sample posts in 2 MediaGroups (#1-10, #11-20)
    followed by 1 Selection Dialogue Box. Returns all sent message_ids.
    """
    sent_ids: list[int] = []
    for chunk_start in range(0, len(batch_items), 10):
        chunk = batch_items[chunk_start : chunk_start + 10]
        media = [
            {
                "type": "photo",
                "media": item["slide_urls"][0],
                "caption": f"#{item['index']} — {(item.get('headlines') or [''])[0][:90]}",
            }
            for item in chunk
            if item.get("slide_urls")
        ]
        if not media:
            continue
        resp = requests.post(
            _api_url(token, "sendMediaGroup"),
            json={"chat_id": str(chat_id), "media": media},
            timeout=60,
        )
        resp.raise_for_status()
        sent_ids.extend(
            int(m["message_id"]) for m in resp.json().get("result", []) if m.get("message_id")
        )

    dialogue = send_message(
        token,
        chat_id,
        f"📋 **20 Daily Ideas Ready for {scheduled_date}** (#1 to #{len(batch_items)})\n\n"
        "Reply with the **index numbers** you want for tomorrow's 4 slots "
        "(e.g. `2, 5, 11, 18`), and I will schedule them & scrap all the rest:",
        reply_markup={
            "inline_keyboard": [
                [{"text": "🗑️ Scrap All 20", "callback_data": "batch:scrap_all"}]
            ]
        },
    )
    d_mid = (dialogue.get("result") or {}).get("message_id")
    if d_mid:
        sent_ids.append(int(d_mid))
    return sent_ids
