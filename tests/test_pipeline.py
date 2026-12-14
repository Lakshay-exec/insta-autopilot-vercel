"""Unit tests for color grading, Pillow compositor, Meta webhook verification, and schemas."""

from __future__ import annotations

import hashlib
import hmac
import io
import json
from pathlib import Path
from unittest.mock import MagicMock

import numpy as np
import pytest
from botocore.exceptions import ClientError
from fastapi.testclient import TestClient
from PIL import Image

from api.index import app
from src.color_grade import (
    TARGET_HEIGHT,
    TARGET_WIDTH,
    apply_procedural_filmic_grade,
    apply_vignette_and_grain,
    grade_image,
    smart_crop_resize,
)
from src.comment_replier import (
    is_ignored_comment,
    parse_comment_events,
    sanitize_reply,
    verify_meta_signature,
)
from src.config import load_settings
from src.content_planner import build_offline_sample_package, parse_post_package
from src.image_sourcing import (
    _extract_pinterest_image_urls,
    _fetch_pinterest_board_rss,
    normalize_pinterest_rss_url,
)
from src.insights import FormatRatio, PerformanceBrief, compute_distribution_score
from src.publisher import publish_carousel_post
from src.renderer import render_post_slides
from src.storage import R2Storage
from src.trends import TrendItem, filter_new_trends, is_duplicate_topic, record_topic_in_state


def _make_sample_rgb(width: int = 1600, height: int = 900) -> Image.Image:
    y = np.linspace(30, 225, height, dtype=np.uint8)[:, None]
    x = np.linspace(20, 210, width, dtype=np.uint8)[None, :]
    r = np.broadcast_to(x, (height, width))
    g = np.broadcast_to(y, (height, width))
    b = np.full((height, width), 120, dtype=np.uint8)
    return Image.fromarray(np.stack([r, g, b], axis=-1), mode="RGB")


def _write_minimal_cube_lut(path: Path) -> Path:
    content = "\n".join(
        [
            'TITLE "Test Warm Lut"',
            "LUT_3D_SIZE 2",
            "0.05 0.02 0.00",
            "0.95 0.05 0.00",
            "0.05 0.90 0.05",
            "0.95 0.92 0.05",
            "0.05 0.05 0.85",
            "0.95 0.05 0.85",
            "0.05 0.90 0.88",
            "0.98 0.95 0.90",
        ]
    )
    path.write_text(content, encoding="utf-8")
    return path


def test_smart_crop_and_color_grading_with_lut_fallback(tmp_path: Path) -> None:
    landscape = _make_sample_rgb(1920, 1080)
    cropped = smart_crop_resize(landscape)
    assert cropped.size == (TARGET_WIDTH, TARGET_HEIGHT)

    vivid = Image.new("RGB", (300, 300), color=(235, 50, 40))
    graded = apply_procedural_filmic_grade(vivid, desaturation_factor=0.88)
    arr = np.asarray(graded, dtype=np.float32)
    assert float(arr[:, :, 0].mean() - arr[:, :, 2].mean()) < (235.0 - 40.0)

    flat = Image.new("RGB", (400, 500), color=(200, 200, 200))
    vig = apply_vignette_and_grain(flat, vignette_strength=0.4, grain_intensity=0.02, seed=9)
    v_arr = np.asarray(vig, dtype=np.float32)
    assert float(v_arr[240:260, 190:210].mean()) > float(v_arr[0:20, 0:20].mean()) + 25.0

    luts_dir = tmp_path / "luts"
    luts_dir.mkdir()
    res_fallback = grade_image(landscape, luts_dir=luts_dir, grain_seed=3)
    assert res_fallback.lut_used is None
    assert res_fallback.background.size == (TARGET_WIDTH, TARGET_HEIGHT)

    _write_minimal_cube_lut(luts_dir / "studio.cube")
    res_lut = grade_image(landscape, luts_dir=luts_dir, grain_seed=3)
    assert res_lut.lut_used == "studio.cube"


def test_pillow_renderer_outputs_1080x1350_slides(tmp_path: Path) -> None:
    settings = load_settings()
    pkg = build_offline_sample_package(settings.niche_name, post_type="carousel")
    visuals = [
        grade_image(_make_sample_rgb(1200, 1500), luts_dir=tmp_path, grain_seed=i)
        for i in range(len(pkg.slides))
    ]
    out_dir = tmp_path / "rendered"
    slides = render_post_slides(pkg, visuals, settings, out_dir)

    assert len(slides) == len(pkg.slides)
    for slide_path in slides:
        assert slide_path.exists()
        with Image.open(slide_path) as im:
            assert im.format == "PNG"
            assert im.size == (TARGET_WIDTH, TARGET_HEIGHT)


def test_insights_and_post_package_schemas() -> None:
    assert compute_distribution_score(saved=10, shares=5, comments=4, reach=200) == pytest.approx(
        44 / 200
    )
    ratio = FormatRatio(single=30.0, carousel=70.0)
    assert ratio.single == pytest.approx(0.30)
    assert ratio.carousel == pytest.approx(0.70)

    brief = PerformanceBrief(
        posts_analyzed=4,
        avg_distribution_score=0.12,
        top_performing_topics=["Systems"],
        winning_hooks=["Why busy days fail"],
        weak_patterns_to_avoid=["Fluff"],
        recommended_format_ratio=ratio,
    )
    assert PerformanceBrief.model_validate_json(brief.model_dump_json()).posts_analyzed == 4

    pkg = parse_post_package(
        {
            "topic_title": "Focus Systems",
            "post_type": "single",
            "slides": [
                {
                    "headline": "Subtract half your open tabs.",
                    "body": "Attention compounds when you work on one priority at a time.",
                    "accent_tag": "DEEP WORK",
                    "visual_prompt": "Minimalist sunlit desk",
                }
            ],
            "caption": "Pick one flagship problem before noon and protect 90 minutes.",
            "hashtags": ["DeepWork", "#deepwork", "#focus", "#systems", "#craft", "#minimalism"],
        }
    )
    assert len(pkg.hashtags) == 5
    assert "#deepwork" in pkg.formatted_caption()


def test_trend_deduplication_and_r2_storage(tmp_path: Path) -> None:
    state: dict = {"seen_urls": [], "seen_topic_hashes": [], "recent_topics": []}
    record_topic_in_state(
        state,
        title="Why Deep Work Rituals Beat Busy Schedules",
        url="https://example.com/deep-work?utm_source=rss",
    )
    assert is_duplicate_topic("Other title", "https://example.com/deep-work?ref=ig", state)
    assert is_duplicate_topic("Why Deep Work Rituals Beat Busy Daily Schedules", None, state)

    filtered = filter_new_trends(
        [
            TrendItem(title="Why Deep Work Rituals Beat Busy Schedules", source="rss"),
            TrendItem(title="Editorial Typography Grid Rules", source="rss"),
        ],
        state,
    )
    assert len(filtered) == 1
    assert filtered[0].title == "Editorial Typography Grid Rules"

    png_file = tmp_path / "s1.png"
    _make_sample_rgb(1080, 1350).save(png_file, format="PNG")
    mock_s3 = MagicMock()
    mock_s3.get_object.side_effect = ClientError(
        {"Error": {"Code": "NoSuchKey", "Message": "Not found"}}, "GetObject"
    )
    settings = load_settings(project_root=tmp_path).model_copy(
        update={
            "r2_account_id": "acc",
            "r2_access_key_id": "id",
            "r2_secret_access_key": "sec",
            "r2_bucket_name": "media-bucket",
            "r2_state_bucket_name": "private-bucket",
            "r2_public_base_url": "https://cdn.example.com",
        }
    )
    storage = R2Storage(settings, s3_client=mock_s3)
    assert storage.load_state()["published_posts"] == []
    key, url = storage.upload_slide(png_file, run_id="r1")
    assert url == "https://cdn.example.com/tmp/slides/r1/s1.jpg"
    body = mock_s3.put_object.call_args.kwargs["Body"]
    with Image.open(io.BytesIO(body)) as uploaded:
        assert uploaded.format == "JPEG"
        assert uploaded.size == (1080, 1350)
    storage.delete_objects([key])
    mock_s3.delete_object.assert_called_once_with(Bucket="media-bucket", Key=key)


def test_webhook_hmac_verification_and_fastapi_routes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    secret = "super_app_secret"
    body = json.dumps(
        {
            "entry": [
                {
                    "changes": [
                        {
                            "field": "comments",
                            "value": {
                                "id": "c_101",
                                "text": "Love the minimal layout!",
                                "from": {"username": "alex"},
                                "media": {"id": "m_1"},
                            },
                        }
                    ]
                }
            ]
        }
    ).encode("utf-8")
    digest = hmac.new(secret.encode("utf-8"), body, hashlib.sha256).hexdigest()
    assert verify_meta_signature(body, f"sha256={digest}", secret)
    assert not verify_meta_signature(body, "sha256=deadbeef", secret)

    events = parse_comment_events(json.loads(body))
    assert len(events) == 1
    assert not is_ignored_comment(events[0], "mybrand")
    assert is_ignored_comment(events[0], "alex")

    cleaned = sanitize_reply("Great point! Keep building every single day without stopping 🔥✨ #focus")
    assert "#" not in cleaned
    assert "✨" not in cleaned

    monkeypatch.setenv("WEBHOOK_VERIFY_TOKEN", "verify_123")
    monkeypatch.setenv("META_APP_SECRET", secret)
    monkeypatch.setenv("CRON_SECRET", "cron_abc")

    client = TestClient(app)
    assert client.get("/api/health").status_code == 200
    assert (
        client.get(
            "/api/webhook?hub.mode=subscribe&hub.verify_token=verify_123&hub.challenge=999"
        ).text
        == "999"
    )
    assert client.get("/api/autopost").status_code == 401

    monkeypatch.setattr(
        "api.index.handle_webhook_comments",
        lambda payload, settings: [{"comment_id": "c_101", "status": "replied"}],
    )
    bad_sig = client.post("/api/webhook", content=body, headers={"X-Hub-Signature-256": "sha256=bad"})
    assert bad_sig.status_code == 401
    ok_sig = client.post(
        "/api/webhook", content=body, headers={"X-Hub-Signature-256": f"sha256={digest}"}
    )
    assert ok_sig.status_code == 200
    assert ok_sig.json()["status"] == "EVENT_RECEIVED"


def test_publish_carousel_official_v22_flow(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[tuple[str, str, dict]] = []

    def fake_post(url: str, data: dict | None = None, timeout: int = 30):
        calls.append(("POST", url, dict(data or {})))
        resp = MagicMock(ok=True, status_code=200)
        if url.endswith("/media_publish"):
            resp.json.return_value = {"id": "live_999"}
        elif data and data.get("media_type") == "CAROUSEL":
            resp.json.return_value = {"id": "parent_888"}
        else:
            resp.json.return_value = {"id": f"child_{len(calls)}"}
        return resp

    def fake_get(url: str, params: dict | None = None, timeout: int = 20):
        calls.append(("GET", url, dict(params or {})))
        resp = MagicMock(ok=True, status_code=200)
        resp.json.return_value = {"status_code": "FINISHED"}
        return resp

    monkeypatch.setattr("src.publisher.requests.post", fake_post)
    monkeypatch.setattr("src.publisher.requests.get", fake_get)

    res = publish_carousel_post(
        ig_user_id="1784140000",
        token="tok",
        graph_base_url="https://graph.facebook.com/v22.0",
        image_urls=["https://cdn.example.com/1.jpg", "https://cdn.example.com/2.jpg"],
        caption="Test",
    )
    assert res.media_id == "live_999"
    assert not any("/likes" in c[1] for c in calls)


def test_pinterest_rss_url_and_hires_extraction() -> None:
    assert (
        normalize_pinterest_rss_url("https://www.pinterest.com/lakshay/valorant-art/?invite=1")
        == "https://www.pinterest.com/lakshay/valorant-art.rss"
    )
    urls = _extract_pinterest_image_urls(
        {"summary": '<img src="https://i.pinimg.com/236x/ab/cd/ef/12345.jpg" />'}
    )
    assert urls[0] == "https://i.pinimg.com/originals/ab/cd/ef/12345.jpg"
    assert "https://i.pinimg.com/736x/ab/cd/ef/12345.jpg" in urls


def test_pinterest_only_recycles_board_pins_when_all_seen(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    rss_xml = b"""<?xml version="1.0" encoding="UTF-8"?>
    <rss version="2.0"><channel><title>Board</title>
      <item>
        <guid>pin_1</guid>
        <description>&lt;img src="https://i.pinimg.com/236x/11/22/33/pin1.jpg" /&gt;</description>
      </item>
    </channel></rss>"""

    fake_rss = MagicMock(ok=True, content=rss_xml)
    buf = io.BytesIO()
    _make_sample_rgb(800, 1000).save(buf, format="JPEG")
    fake_img = MagicMock(ok=True, content=buf.getvalue())
    fake_img.raise_for_status = lambda: None

    monkeypatch.setattr(
        "src.image_sourcing.requests.get",
        lambda url, **kwargs: fake_rss if url.endswith(".rss") else fake_img,
    )

    dest = tmp_path / "pin.png"
    res = _fetch_pinterest_board_rss(
        board_urls=["https://www.pinterest.com/lakshay/board/"],
        slide_context="quiet confidence",
        dest_path=dest,
        exclude_ids={"pinterest:pin_1"},
        allow_recycle=True,
    )
    assert res is not None
    assert res.provider == "pinterest_rss"
    assert res.source_id == "pinterest:pin_1"
    assert dest.exists()


def test_telegram_approval_and_rejection_feedback_loop(monkeypatch: pytest.MonkeyPatch) -> None:
    from fastapi.testclient import TestClient
    import api.index as api_mod
    from src.storage import default_state

    mem_state = default_state()
    mem_state["pending_drafts"] = [
        {
            "draft_id": "d111",
            "slot": 1,
            "scheduled_date": "2026-12-14",
            "status": "pending_approval",
            "post_type": "single",
            "typography_style": "editorial_serif",
            "color_preset": "cinematic_warm",
            "topic_title": "Test topic",
            "caption": "Test caption",
            "slide_urls": ["https://example.com/1.jpg"],
            "slide_keys": ["tmp/drafts/1.jpg"],
            "headlines": ["Test headline"],
        }
    ]

    fake_storage = MagicMock()
    fake_storage.load_state.side_effect = lambda: mem_state
    fake_storage.save_state.side_effect = lambda st: mem_state.update(st)

    sent_msgs: list[str] = []
    monkeypatch.setenv("TELEGRAM_BOT_TOKEN", "bot-test-token")
    monkeypatch.setattr(api_mod, "create_storage", lambda s: fake_storage)
    monkeypatch.setattr(api_mod, "answer_callback_query", lambda *a, **kw: None)
    monkeypatch.setattr(api_mod, "edit_message_reply_markup", lambda *a, **kw: None)
    monkeypatch.setattr(api_mod, "send_message", lambda tok, cid, txt, **kw: sent_msgs.append(txt) or {"result": {"message_id": 1}})
    monkeypatch.setattr(
        api_mod,
        "create_and_send_draft",
        lambda **kw: {"draft_id": "d222", "slot": kw.get("slot", 1), "scheduled_date": kw.get("scheduled_date")},
    )

    client = TestClient(api_mod.app)

    # 1. Click Reject
    r_rej = client.post(
        "/api/telegram",
        json={"callback_query": {"id": "cq1", "data": "reject:d111", "message": {"chat": {"id": 999}, "message_id": 10}}},
    )
    assert r_rej.status_code == 200
    assert r_rej.json()["status"] == "awaiting_rejection_reason"
    assert mem_state["awaiting_rejection_draft_id"] == "d111"

    # 2. Reply with reason -> saves lesson & triggers replacement
    r_txt = client.post(
        "/api/telegram",
        json={"message": {"chat": {"id": 999}, "text": "Text was covering the face"}},
    )
    assert r_txt.status_code == 200
    assert r_txt.json()["status"] == "regenerated"
    assert r_txt.json()["replacement_draft_id"] == "d222"
    assert mem_state["rejection_lessons"][-1]["reason"] == "Text was covering the face"
    assert fake_storage.delete_objects.called


def test_telegram_three_boxes_and_carousel_slide_picker(monkeypatch: pytest.MonkeyPatch) -> None:
    from fastapi.testclient import TestClient
    import api.index as api_mod
    from src.storage import default_state

    mem_state = default_state()
    mem_state["telegram_chat_id"] = "999"
    mem_state["pending_drafts"] = [
        {
            "draft_id": "c777",
            "slot": 2,
            "scheduled_date": "2026-12-14",
            "status": "pending_approval",
            "post_type": "carousel",
            "typography_style": "storybook_caps",
            "color_preset": "matte_storybook",
            "topic_title": "Carousel test",
            "caption": "Test caption",
            "slide_urls": ["https://ex.com/1.jpg", "https://ex.com/2.jpg", "https://ex.com/3.jpg"],
            "slide_keys": ["k1", "k2", "k3"],
            "headlines": ["Slide 1", "Slide 2", "Slide 3"],
        }
    ]

    fake_storage = MagicMock()
    fake_storage.load_state.side_effect = lambda: mem_state
    fake_storage.save_state.side_effect = lambda st: mem_state.update(st)

    monkeypatch.setenv("TELEGRAM_BOT_TOKEN", "bot-test-token")
    monkeypatch.setattr(api_mod, "create_storage", lambda s: fake_storage)
    monkeypatch.setattr(api_mod, "answer_callback_query", lambda *a, **kw: None)
    monkeypatch.setattr(api_mod, "send_message", lambda *a, **kw: {"result": {"message_id": 1}})
    monkeypatch.setattr(api_mod, "send_draft_for_approval", lambda *a, **kw: 2)
    monkeypatch.setattr(
        api_mod,
        "create_and_send_draft",
        lambda **kw: {"draft_id": "new999"},
    )
    monkeypatch.setattr(
        api_mod,
        "regenerate_carousel_slide",
        lambda **kw: {**kw["draft"], "status": "pending_approval"},
    )

    client = TestClient(api_mod.app)

    r_sched = client.post("/api/telegram", json={"message": {"chat": {"id": 999}, "text": "📅 Scheduled Posts"}})
    assert r_sched.status_code == 200
    assert r_sched.json()["status"] == "listed_scheduled"
    assert r_sched.json()["count"] == 1

    r_gen = client.post("/api/telegram", json={"message": {"chat": {"id": 999}, "text": "✨ Generate New"}})
    assert r_gen.status_code == 200
    assert r_gen.json()["status"] == "generated_new"
    assert r_gen.json()["draft_id"] == "new999"

    r_pick = client.post(
        "/api/telegram",
        json={"callback_query": {"id": "cq2", "data": "pickslide:c777:2", "message": {"chat": {"id": 999}, "message_id": 11}}},
    )
    assert r_pick.status_code == 200
    assert r_pick.json()["slide_num"] == 2

    r_fix = client.post(
        "/api/telegram",
        json={"message": {"chat": {"id": 999}, "text": "Slide 2 image is blurry"}},
    )
    assert r_fix.status_code == 200
    assert r_fix.json()["status"] == "slide_regenerated"
    assert r_fix.json()["slide_num"] == 2

    # Test optional skipreason callback + compounding stats
    r_skip = client.post(
        "/api/telegram",
        json={"callback_query": {"id": "cq3", "data": "skipreason:c777", "message": {"chat": {"id": 999}, "message_id": 12}}},
    )
    assert r_skip.status_code == 200
    assert r_skip.json()["status"] == "regenerated"
    assert mem_state["compounding_stats"]["rejected_count"] >= 1
    assert mem_state["compounding_stats"]["iteration"] >= 1


def test_perceptual_dhash_blocks_banned_reuploads() -> None:
    from src.image_sourcing import compute_image_dhash, is_dhash_banned

    img = _make_sample_rgb(600, 750)
    dhash = compute_image_dhash(img)
    assert len(dhash) == 16
    # Slightly resized/recompressed copy should still match as banned
    reupload = img.resize((400, 500), Image.Resampling.BILINEAR)
    assert is_dhash_banned(reupload, {dhash}) is True


def test_telegram_20_batch_selection_and_scrap(monkeypatch: pytest.MonkeyPatch) -> None:
    from fastapi.testclient import TestClient
    import api.index as api_mod
    from src.storage import default_state

    mem_state = default_state()
    mem_state["telegram_chat_id"] = "999"
    mem_state["active_batch"] = {
        "batch_id": "b123",
        "scheduled_date": "2026-12-16",
        "telegram_message_ids": [101, 102, 103],
        "items": [
            {
                "index": i,
                "draft_id": f"b123_{i:02d}",
                "post_type": "single",
                "typography_style": "storybook_caps",
                "color_preset": "vivid_cinema",
                "text_position": "upper_center",
                "topic_title": f"Topic {i}",
                "caption": f"Cap {i}",
                "slide_urls": [f"https://ex.com/{i}.jpg"],
                "slide_keys": [f"key_{i}"],
                "headlines": [f"Headline {i}"],
            }
            for i in range(1, 21)
        ],
    }

    fake_storage = MagicMock()
    fake_storage.load_state.side_effect = lambda: mem_state
    fake_storage.save_state.side_effect = lambda st: mem_state.update(st)

    monkeypatch.setenv("TELEGRAM_BOT_TOKEN", "bot-test-token")
    monkeypatch.setattr(api_mod, "create_storage", lambda s: fake_storage)
    monkeypatch.setattr(api_mod, "delete_messages", lambda *a, **kw: None)
    monkeypatch.setattr(api_mod, "send_message", lambda *a, **kw: {"result": {"message_id": 200}})

    client = TestClient(api_mod.app)
    r = client.post(
        "/api/telegram",
        json={"message": {"chat": {"id": 999, "id_x": 1}, "message_id": 55, "text": "2, 5, 11, 18"}},
    )
    assert r.status_code == 200
    assert r.json()["status"] == "batch_selected"
    assert r.json()["selected"] == [2, 5, 11, 18]
    assert len(mem_state["pending_drafts"]) == 4
    assert [d["slot"] for d in mem_state["pending_drafts"]] == [1, 2, 3, 4]
    assert mem_state["active_batch"] == {}
    # 16 unselected blobs should be deleted
    deleted_keys = fake_storage.delete_objects.call_args[0][0]
    assert len(deleted_keys) == 16
