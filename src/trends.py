"""Daily niche trend scraper (RSS feeds, Reddit JSON, topic seeds) with deduplication."""

from __future__ import annotations

import hashlib
import logging
import re
from typing import Any
from urllib.parse import urlparse, urlunparse

import feedparser
import requests
from pydantic import BaseModel, Field

from src.config import Settings

logger = logging.getLogger(__name__)

_STOPWORDS = {
    "the", "a", "an", "and", "or", "but", "for", "with", "from", "that", "this",
    "into", "your", "you", "are", "was", "were", "have", "has", "had", "how",
    "why", "what", "when", "about", "just", "not",
}

_REQUEST_HEADERS = {
    "User-Agent": "insta-autopilot-vercel/1.0 (open-source editorial research bot)"
}


class TrendItem(BaseModel):
    """Normalized candidate topic from RSS, Reddit, or evergreen seeds."""

    title: str
    summary: str = ""
    url: str | None = None
    source: str
    published_at: str = ""
    score: float = 0.0
    fingerprint: str = Field(default="")

    def model_post_init(self, __context: Any) -> None:
        if not self.fingerprint:
            self.fingerprint = topic_fingerprint(self.title, self.url)


def normalize_url(url: str | None) -> str:
    if not url:
        return ""
    parsed = urlparse(url.strip())
    return urlunparse((parsed.scheme.lower(), parsed.netloc.lower(), parsed.path.rstrip("/"), "", "", ""))


def normalize_tokens(text: str) -> set[str]:
    words = re.findall(r"[a-z0-9]+", text.lower())
    return {w for w in words if len(w) >= 3 and w not in _STOPWORDS}


def topic_fingerprint(title: str, url: str | None = None) -> str:
    norm_title = " ".join(sorted(normalize_tokens(title))) or title.strip().lower()
    norm_url = normalize_url(url)
    return hashlib.sha256(f"{norm_title}|{norm_url}".encode("utf-8")).hexdigest()[:20]


def title_similarity(title_a: str, title_b: str) -> float:
    tokens_a = normalize_tokens(title_a)
    tokens_b = normalize_tokens(title_b)
    if not tokens_a or not tokens_b:
        return 0.0
    return len(tokens_a & tokens_b) / max(len(tokens_a | tokens_b), 1)


def is_duplicate_topic(
    candidate_title: str,
    candidate_url: str | None,
    state: dict[str, Any],
    similarity_threshold: float = 0.65,
) -> bool:
    seen_urls = {normalize_url(u) for u in state.get("seen_urls", []) if u}
    norm_url = normalize_url(candidate_url)
    if norm_url and norm_url in seen_urls:
        return True

    seen_hashes = set(state.get("seen_topic_hashes", []))
    if topic_fingerprint(candidate_title, candidate_url) in seen_hashes:
        return True
    if topic_fingerprint(candidate_title, None) in seen_hashes:
        return True

    for prev_title in state.get("recent_topics", []):
        if title_similarity(candidate_title, prev_title) >= similarity_threshold:
            return True
    return False


def filter_new_trends(
    items: list[TrendItem],
    state: dict[str, Any],
    similarity_threshold: float = 0.65,
) -> list[TrendItem]:
    accepted: list[TrendItem] = []
    working_state = {
        "seen_urls": list(state.get("seen_urls", [])),
        "seen_topic_hashes": list(state.get("seen_topic_hashes", [])),
        "recent_topics": list(state.get("recent_topics", [])),
    }

    for item in items:
        if is_duplicate_topic(item.title, item.url, working_state, similarity_threshold):
            continue
        accepted.append(item)
        if item.url:
            working_state["seen_urls"].append(normalize_url(item.url))
        working_state["seen_topic_hashes"].append(item.fingerprint)
        working_state["seen_topic_hashes"].append(topic_fingerprint(item.title, None))
        working_state["recent_topics"].append(item.title)
    return accepted


def record_topic_in_state(
    state: dict[str, Any],
    title: str,
    url: str | None = None,
    max_history: int = 200,
) -> None:
    seen_urls = list(state.get("seen_urls", []))
    seen_hashes = list(state.get("seen_topic_hashes", []))
    recent_topics = list(state.get("recent_topics", []))

    norm_url = normalize_url(url)
    if norm_url and norm_url not in seen_urls:
        seen_urls.append(norm_url)

    for fp in (topic_fingerprint(title, url), topic_fingerprint(title, None)):
        if fp not in seen_hashes:
            seen_hashes.append(fp)

    if title and title not in recent_topics:
        recent_topics.append(title)

    state["seen_urls"] = seen_urls[-max_history:]
    state["seen_topic_hashes"] = seen_hashes[-max_history * 2 :]
    state["recent_topics"] = recent_topics[-max_history:]


def fetch_rss_trends(feed_urls: list[str], limit_per_feed: int = 8) -> list[TrendItem]:
    results: list[TrendItem] = []
    for feed_url in feed_urls:
        try:
            resp = requests.get(feed_url, headers=_REQUEST_HEADERS, timeout=12)
            resp.raise_for_status()
            parsed = feedparser.parse(resp.content)
            feed_title = parsed.feed.get("title", feed_url)
            for entry in parsed.entries[:limit_per_feed]:
                title = (entry.get("title") or "").strip()
                if not title:
                    continue
                summary = re.sub(r"<[^>]+>", " ", entry.get("summary") or "").strip()
                summary = re.sub(r"\s+", " ", summary)[:400]
                results.append(
                    TrendItem(
                        title=title,
                        summary=summary,
                        url=entry.get("link"),
                        source=f"rss:{feed_title}",
                        published_at=entry.get("published", ""),
                        score=10.0,
                    )
                )
        except Exception as exc:
            logger.warning("RSS fetch failed for '%s': %s", feed_url, exc)
    return results


def fetch_reddit_trends(subreddits: list[str], limit_per_sub: int = 10) -> list[TrendItem]:
    results: list[TrendItem] = []
    for sub in subreddits:
        clean_sub = sub.strip().lstrip("r/")
        if not clean_sub:
            continue
        url = f"https://www.reddit.com/r/{clean_sub}/hot.json?limit={limit_per_sub}"
        try:
            resp = requests.get(url, headers=_REQUEST_HEADERS, timeout=12)
            resp.raise_for_status()
            children = resp.json().get("data", {}).get("children", [])
            for child in children:
                post = child.get("data", {})
                if post.get("stickied") or post.get("over_18"):
                    continue
                title = (post.get("title") or "").strip()
                if not title:
                    continue
                selftext = re.sub(r"\s+", " ", post.get("selftext") or "").strip()[:400]
                permalink = post.get("permalink", "")
                post_url = f"https://www.reddit.com{permalink}" if permalink else post.get("url")
                upvotes = float(post.get("score") or 0)
                comments = float(post.get("num_comments") or 0)
                results.append(
                    TrendItem(
                        title=title,
                        summary=selftext,
                        url=post_url,
                        source=f"reddit:r/{clean_sub}",
                        score=upvotes + comments * 2.0,
                    )
                )
        except Exception as exc:
            logger.warning("Reddit JSON fetch failed for r/%s: %s", clean_sub, exc)
    return results


def build_seed_trends(topic_seeds: list[str]) -> list[TrendItem]:
    return [
        TrendItem(
            title=seed.strip(),
            summary=f"Evergreen editorial angle on: {seed.strip()}",
            url=None,
            source="seed",
            score=1.0,
        )
        for seed in topic_seeds
        if seed.strip()
    ]


def collect_daily_trends(
    settings: Settings,
    state: dict[str, Any],
    max_items: int = 12,
    allow_network: bool = True,
) -> list[TrendItem]:
    raw: list[TrendItem] = []
    if allow_network:
        raw.extend(fetch_rss_trends(settings.rss_feeds))
        raw.extend(fetch_reddit_trends(settings.subreddits))
    raw.extend(build_seed_trends(settings.topic_seeds))

    raw.sort(key=lambda item: item.score, reverse=True)
    fresh = filter_new_trends(raw, state)
    if not fresh and settings.topic_seeds:
        fresh = build_seed_trends(settings.topic_seeds)
    return fresh[:max_items]
