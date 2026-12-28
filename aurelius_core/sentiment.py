"""Resilient multi-source news fetching and batched FinBERT sentiment scoring."""

from __future__ import annotations

import math
import re
import threading
import unicodedata
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from typing import Any
from urllib.parse import quote_plus

import numpy as np
import requests
from requests.adapters import HTTPAdapter

from aurelius_core.market_data import KNOWN_COMPANY_NAMES, _TTLCache

_NEWS_CACHE = _TTLCache(ttl_seconds=300, max_entries=256)
_EMPTY_NEWS_CACHE = _TTLCache(ttl_seconds=60, max_entries=256)
_NEWS_TIMEOUT = (3, 5)  # (connect, read) seconds
_THREAD_LOCAL = threading.local()
_DEFAULT_HEADERS = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"}
_FINBERT_LOCK = threading.Lock()
_FINBERT_INIT_LOCK = threading.Lock()
_FINBERT_THREAD_STARTED = False


def _get_http_session() -> requests.Session:
    """Return a thread-local keep-alive requests.Session for news fetches."""
    session = getattr(_THREAD_LOCAL, "session", None)
    if session is None:
        session = requests.Session()
        adapter = HTTPAdapter(pool_connections=4, pool_maxsize=4)
        session.mount("https://", adapter)
        session.mount("http://", adapter)
        session.headers.update(_DEFAULT_HEADERS)
        _THREAD_LOCAL.session = session
    return session
_FINBERT_STATE: dict[str, Any] = {
    "loaded": False,
    "ok": False,
    "tok": None,
    "mdl": None,
    "pos_idx": 0,
    "neg_idx": 1,
    "neu_idx": 2,
    "source": None,
}

_CORP_SUFFIX_RE = re.compile(
    r"\b(inc|incorporated|corp|corporation|ltd|limited|plc|co|company|holdings|group|class\s+[a-z]|new|etf|trust|nv|sa|se|ag|ab|asa|spa|gmbh|aktiengesellschaft)\b\.?",
    re.IGNORECASE,
)

_STOP_COMPANY_WORDS = {"the", "and", "for", "new", "all", "old", "of", "de", "la", "en", "in", "on"}


def _clean_company_name(symbol: str, short_name: str | None = None) -> str:
    base = KNOWN_COMPANY_NAMES.get(symbol) or short_name or symbol
    base = unicodedata.normalize("NFKD", base).encode("ascii", "ignore").decode("ascii")
    cleaned = _CORP_SUFFIX_RE.sub("", base)
    cleaned = re.sub(r"[^A-Za-z0-9\s&\-]", " ", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return cleaned or symbol


def _normalize_title_key(title: str) -> str:
    return re.sub(r"[^a-z0-9]", "", title.lower())[:90]


def _strip_source_suffix(title: str, source: str) -> str:
    if source and title.endswith(f" - {source}"):
        return title[: -len(f" - {source}")].strip()
    parts = title.rsplit(" - ", 1)
    if len(parts) == 2 and len(parts[1]) <= 40:
        return parts[0].strip()
    return title.strip()


def _is_relevant_headline(title: str, symbol: str, company_clean: str, strict: bool = True) -> bool:
    if re.search(r"[A-Z]{1,6}\d{6}[CP]\d{6,8}", title) or "Stock Price, News, Quote & History" in title:
        return False
    t_low = unicodedata.normalize("NFKD", title).encode("ascii", "ignore").decode("ascii").lower()
    sym_stem = re.split(r"[.\-^=]", symbol)[0].lower()
    if sym_stem and not sym_stem.isdigit() and len(sym_stem) >= 2:
        if re.search(rf"(?<![a-z0-9]){re.escape(sym_stem)}(?![a-z0-9])", t_low):
            return True

    words = [w.lower() for w in re.split(r"[\s&/]+", company_clean) if w]
    long_tokens = [w for w in words if len(w) >= 4 and w not in _STOP_COMPANY_WORDS]
    if any(tok in t_low for tok in long_tokens):
        return True

    # Support short distinctive company names (e.g., BP, SAP, ABB, AIA, DBS, UBS, TCS, GSK)
    short_tokens = [w for w in words if 2 <= len(w) <= 3 and w not in _STOP_COMPANY_WORDS and not w.isdigit()]
    if any(re.search(rf"(?<![a-z0-9]){re.escape(tok)}(?![a-z0-9])", t_low) for tok in short_tokens):
        return True

    if not strict:
        return True
    return False


def _rss_locale_for_symbol(symbol: str) -> tuple[str, str]:
    up = symbol.upper()
    if up.endswith((".NS", ".BO")):
        return "IN", "IN:en"
    if up.endswith(".L"):
        return "GB", "GB:en"
    if up.endswith((".TO", ".V")):
        return "CA", "CA:en"
    if up.endswith(".AX"):
        return "AU", "AU:en"
    if up.endswith(".SI"):
        return "SG", "SG:en"
    if up.endswith(".HK"):
        return "HK", "HK:en"
    return "US", "US:en"


def _age_hours_from_dt(dt: datetime | None, now: datetime) -> float:
    if dt is None:
        return 48.0
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    delta = (now - dt.astimezone(timezone.utc)).total_seconds() / 3600.0
    return max(0.0, float(delta))


def load_finbert(base_dir: str | None = None) -> bool:
    """Thread-safe FinBERT initialization checking local directories before Hub."""
    if _FINBERT_STATE["loaded"]:
        return bool(_FINBERT_STATE["ok"])

    with _FINBERT_LOCK:
        if _FINBERT_STATE["loaded"]:
            return bool(_FINBERT_STATE["ok"])

        import os
        candidates = []
        if base_dir:
            for folder in ("finbert", "finbert_local"):
                path = os.path.join(base_dir, folder)
                if os.path.isdir(path):
                    candidates.append(path)
        candidates.append("ProsusAI/finbert")

        try:
            from transformers import AutoModelForSequenceClassification, AutoTokenizer

            for src in candidates:
                try:
                    is_local = os.path.isdir(src)
                    tok = AutoTokenizer.from_pretrained(src, local_files_only=is_local)
                    mdl = AutoModelForSequenceClassification.from_pretrained(src, local_files_only=is_local)
                    mdl.eval()

                    id2label = getattr(mdl.config, "id2label", None) or {}
                    norm_map = {int(k): str(v).lower() for k, v in id2label.items()}
                    pos_idx = next((k for k, v in norm_map.items() if "pos" in v), 0)
                    neg_idx = next((k for k, v in norm_map.items() if "neg" in v), 1)
                    neu_idx = next((k for k, v in norm_map.items() if "neu" in v), 2)

                    _FINBERT_STATE.update(
                        {
                            "loaded": True,
                            "ok": True,
                            "tok": tok,
                            "mdl": mdl,
                            "pos_idx": pos_idx,
                            "neg_idx": neg_idx,
                            "neu_idx": neu_idx,
                            "source": src,
                        }
                    )
                    print(f"  [OK] FinBERT loaded from: {src} (labels={norm_map})")
                    return True
                except Exception as exc:
                    print(f"  [WARN] FinBERT load failed from {src}: {exc}")
        except Exception as exc:
            print(f"  [WARN] Transformers unavailable for FinBERT: {exc}")

        _FINBERT_STATE["loaded"] = True
        _FINBERT_STATE["ok"] = False
        return False


def load_finbert_async(base_dir: str | None = None) -> None:
    """Start warming FinBERT on a background daemon thread without blocking startup."""
    global _FINBERT_THREAD_STARTED
    if _FINBERT_STATE["loaded"]:
        return
    with _FINBERT_INIT_LOCK:
        if _FINBERT_THREAD_STARTED or _FINBERT_STATE["loaded"]:
            return
        _FINBERT_THREAD_STARTED = True

    def _worker() -> None:
        load_finbert(base_dir=base_dir)

    threading.Thread(target=_worker, name="finbert-loader", daemon=True).start()


def is_finbert_ready() -> bool:
    return bool(_FINBERT_STATE["ok"])


def fetch_news_items(
    symbol: str,
    *,
    short_name: str | None = None,
    max_items: int = 12,
    use_cache: bool = True,
) -> list[dict[str, Any]]:
    """Fetch deduplicated, relevance-filtered financial news items concurrently."""
    cache_key = f"news:{symbol}"
    if use_cache:
        cached = _NEWS_CACHE.get(cache_key)
        if cached is not None:
            return [dict(item) for item in cached[:max_items]]
        if _EMPTY_NEWS_CACHE.get(cache_key) is not None:
            return []

    company_clean = _clean_company_name(symbol, short_name)
    sym_stem = re.split(r"[.\-^=]", symbol)[0]
    now = datetime.now(timezone.utc)

    # 1. Google News RSS with ticker + company disambiguation
    if sym_stem.isdigit() or len(sym_stem) <= 1:
        query = f'"{company_clean}" stock'
    elif company_clean.lower() != sym_stem.lower() and len(company_clean) >= 2:
        query = f'("{company_clean}" OR {sym_stem}) stock'
    else:
        query = f"{sym_stem} stock"

    gl, ceid = _rss_locale_for_symbol(symbol)

    def _fetch_google_rss() -> list[dict[str, Any]]:
        items: list[dict[str, Any]] = []
        try:
            rss_url = (
                "https://news.google.com/rss/search"
                f"?q={quote_plus(query)}&hl=en-{gl}&gl={gl}&ceid={ceid}"
            )
            resp = _get_http_session().get(rss_url, timeout=_NEWS_TIMEOUT)
            if resp.status_code == 200 and resp.text:
                root = ET.fromstring(resp.text)
                for item in root.findall(".//item")[:35]:
                    raw_title = (item.findtext("title") or "").strip()
                    source = (item.findtext("source") or "Google News").strip()
                    title = _strip_source_suffix(raw_title, source)
                    if not title or len(title) < 12:
                        continue
                    if not _is_relevant_headline(title, symbol, company_clean, strict=True):
                        continue
                    pub_dt = None
                    pub_str = item.findtext("pubDate") or ""
                    if pub_str:
                        try:
                            pub_dt = parsedate_to_datetime(pub_str)
                        except Exception:
                            pub_dt = None
                    age_h = _age_hours_from_dt(pub_dt, now)
                    if age_h > 24 * 14:  # skip articles older than 14 days
                        continue
                    items.append(
                        {
                            "title": title,
                            "source": source,
                            "published_at": pub_dt.astimezone(timezone.utc).isoformat() if pub_dt else None,
                            "age_hours": round(age_h, 1),
                        }
                    )
        except Exception as exc:
            print(f"  [WARN] Google News RSS failed for {symbol}: {exc}")
        return items

    def _fetch_yahoo_search() -> list[dict[str, Any]]:
        items: list[dict[str, Any]] = []
        try:
            resp = _get_http_session().get(
                "https://query1.finance.yahoo.com/v1/finance/search",
                params={"q": symbol, "newsCount": 12, "quotesCount": 1},
                timeout=_NEWS_TIMEOUT,
            )
            if resp.status_code == 200:
                for item in (resp.json().get("news") or []):
                    title = (item.get("title") or "").strip()
                    if not title or len(title) < 12:
                        continue
                    if not _is_relevant_headline(title, symbol, company_clean, strict=True):
                        continue
                    ts = item.get("providerPublishTime")
                    pub_dt = datetime.fromtimestamp(ts, tz=timezone.utc) if ts else None
                    age_h = _age_hours_from_dt(pub_dt, now)
                    if age_h > 24 * 14:
                        continue
                    items.append(
                        {
                            "title": title,
                            "source": item.get("publisher") or "Yahoo Finance",
                            "published_at": pub_dt.isoformat() if pub_dt else None,
                            "age_hours": round(age_h, 1),
                        }
                    )
        except Exception as exc:
            print(f"  [WARN] Yahoo Finance news search failed for {symbol}: {exc}")
        return items

    with ThreadPoolExecutor(max_workers=2) as pool:
        rss_fut = pool.submit(_fetch_google_rss)
        yf_fut = pool.submit(_fetch_yahoo_search)
        rss_items = rss_fut.result()
        yf_items = yf_fut.result()

    collected: list[dict[str, Any]] = []
    seen_keys: set[str] = set()
    for entry in rss_items + yf_items:
        key = _normalize_title_key(entry["title"])
        if key in seen_keys:
            continue
        seen_keys.add(key)
        collected.append(entry)

    # Sort freshest first
    collected.sort(key=lambda x: x.get("age_hours", 48.0))
    if use_cache:
        if collected:
            _NEWS_CACHE.set(cache_key, collected)
        else:
            _EMPTY_NEWS_CACHE.set(cache_key, True)
    return collected[:max_items]


def score_news_sentiment(
    news_items: list[dict[str, Any]],
    *,
    base_dir: str | None = None,
) -> dict[str, Any]:
    """Run batched CPU FinBERT sentiment analysis with recency & conviction weighting."""
    if not news_items:
        return {
            "sentiment_score": 0.0,
            "effective_sentiment": 0.0,
            "articles_analysed": 0,
            "sentiment_status": "no_relevant_headlines",
            "headlines": [],
            "headline_details": [],
        }

    if not _FINBERT_STATE["loaded"]:
        load_finbert(base_dir=base_dir)

    titles = [item["title"] for item in news_items[:12]]
    if not _FINBERT_STATE["ok"]:
        details = [
            {
                "title": item["title"],
                "source": item.get("source", "Market News"),
                "published_at": item.get("published_at"),
                "score": 0.0,
                "label": "neutral",
            }
            for item in news_items[:12]
        ]
        return {
            "sentiment_score": 0.0,
            "effective_sentiment": 0.0,
            "articles_analysed": len(titles),
            "sentiment_status": "finbert_unavailable",
            "headlines": titles,
            "headline_details": details,
        }

    try:
        import torch

        tok = _FINBERT_STATE["tok"]
        mdl = _FINBERT_STATE["mdl"]
        pos_idx = int(_FINBERT_STATE["pos_idx"])
        neg_idx = int(_FINBERT_STATE["neg_idx"])
        neu_idx = int(_FINBERT_STATE["neu_idx"])

        enc = tok(
            titles,
            padding=True,
            truncation=True,
            max_length=128,
            return_tensors="pt",
        )
        with torch.no_grad():
            logits = mdl(**enc).logits
            probs = torch.softmax(logits, dim=-1).cpu().numpy()

        details: list[dict[str, Any]] = []
        weighted_scores: list[float] = []
        weights: list[float] = []

        for item, p in zip(news_items[:12], probs):
            p_pos = float(p[pos_idx])
            p_neg = float(p[neg_idx])
            p_neu = float(p[neu_idx]) if neu_idx < len(p) else max(0.0, 1.0 - p_pos - p_neg)
            polarity = p_pos - p_neg  # in [-1, 1]

            if polarity > 0.12 and p_pos >= p_neu * 0.75:
                lbl = "positive"
            elif polarity < -0.12 and p_neg >= p_neu * 0.75:
                lbl = "negative"
            else:
                lbl = "neutral"

            age_h = float(item.get("age_hours", 48.0))
            recency_w = math.exp(-math.log(2.0) * age_h / 48.0)  # 48h half-life
            clarity_w = max(0.15, 1.0 - p_neu)
            w = recency_w * clarity_w

            weighted_scores.append(polarity)
            weights.append(w)
            details.append(
                {
                    "title": item["title"],
                    "source": item.get("source", "Market News"),
                    "published_at": item.get("published_at"),
                    "score": round(polarity, 4),
                    "label": lbl,
                    "prob_positive": round(p_pos, 3),
                    "prob_negative": round(p_neg, 3),
                    "prob_neutral": round(p_neu, 3),
                }
            )

        w_arr = np.asarray(weights, dtype=float)
        s_arr = np.asarray(weighted_scores, dtype=float)
        agg_score = float(np.sum(s_arr * w_arr) / (np.sum(w_arr) + 1e-9))
        # Dampen by headline count so 1 noisy headline doesn't swing as much as 6+
        sample_factor = min(1.0, math.sqrt(len(titles) / 6.0))
        effective_sentiment = float(np.clip(agg_score * sample_factor, -1.0, 1.0))

        return {
            "sentiment_score": round(agg_score, 4),
            "effective_sentiment": round(effective_sentiment, 4),
            "articles_analysed": len(titles),
            "sentiment_status": "active",
            "headlines": titles,
            "headline_details": details,
        }
    except Exception as exc:
        print(f"  [WARN] FinBERT inference error: {exc}")
        return {
            "sentiment_score": 0.0,
            "effective_sentiment": 0.0,
            "articles_analysed": 0,
            "sentiment_status": "finbert_error",
            "headlines": titles,
            "headline_details": [],
        }


def clear_sentiment_cache() -> None:
    _NEWS_CACHE.clear()
    _EMPTY_NEWS_CACHE.clear()
