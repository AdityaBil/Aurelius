"""Resilient, cached market-data fetching & multi-market ticker validation for Aurelius."""

from __future__ import annotations

import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Any
from urllib.parse import quote

import pandas as pd
import requests
from requests.adapters import HTTPAdapter

from aurelius_core.features import normalize_ohlcv_frame
from aurelius_core.universe import get_universe_company_names, infer_market_context, resolve_bare_candidates

SYMBOL_RE = re.compile(r"^[A-Z0-9\^][A-Z0-9.\-\^=&]{0,14}$")

_HTTP_TIMEOUT = (4, 8)  # (connect, read) seconds
_THREAD_LOCAL = threading.local()
_DEFAULT_HEADERS = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"}


def _get_http_session() -> requests.Session:
    """Return a thread-local keep-alive requests.Session for connection pooling."""
    session = getattr(_THREAD_LOCAL, "session", None)
    if session is None:
        session = requests.Session()
        adapter = HTTPAdapter(pool_connections=8, pool_maxsize=8)
        session.mount("https://", adapter)
        session.mount("http://", adapter)
        session.headers.update(_DEFAULT_HEADERS)
        _THREAD_LOCAL.session = session
    return session

DEFAULT_WATCHLIST_SYMBOLS: list[str] = [
    "SPY",
    "AAPL",
    "MSFT",
    "NVDA",
    "RELIANCE.NS",
    "TCS.NS",
    "HDFCBANK.NS",
    "ASML.AS",
    "SAP.DE",
    "AZN.L",
    "7203.T",
    "RY.TO",
    "CBA.AX",
    "D05.SI",
    "1299.HK",
    "BTC-USD",
]

# Clean short company aliases for accurate news disambiguation across global exchanges
_BASE_COMPANY_NAMES: dict[str, str] = {
    "AAPL": "Apple",
    "MSFT": "Microsoft",
    "GOOGL": "Alphabet Google",
    "GOOG": "Alphabet Google",
    "AMZN": "Amazon",
    "NVDA": "Nvidia",
    "META": "Meta Platforms",
    "TSLA": "Tesla",
    "AMD": "AMD",
    "AVGO": "Broadcom",
    "CRM": "Salesforce",
    "INTC": "Intel",
    "QCOM": "Qualcomm",
    "JPM": "JPMorgan Chase",
    "GS": "Goldman Sachs",
    "BAC": "Bank of America",
    "V": "Visa",
    "JNJ": "Johnson & Johnson",
    "UNH": "UnitedHealth",
    "LLY": "Eli Lilly",
    "XOM": "Exxon Mobil",
    "CVX": "Chevron",
    "COST": "Costco",
    "WMT": "Walmart",
    "PG": "Procter & Gamble",
    "CAT": "Caterpillar",
    "HD": "Home Depot",
    "BRK-B": "Berkshire Hathaway",
    "NFLX": "Netflix",
    "SPY": "S&P 500 SPY",
    "QQQ": "Nasdaq 100 QQQ",
    "BTC-USD": "Bitcoin",
    # Non-US disambiguations (especially numeric & short tickers)
    "M&M.NS": "Mahindra & Mahindra",
    "TMPV.NS": "Tata Motors",
    "ETERNAL.NS": "Eternal Zomato",
    "TCS.NS": "Tata Consultancy Services",
    "MC.PA": "LVMH",
    "RMS.PA": "Hermes",
    "OR.PA": "L'Oreal",
    "SAN.PA": "Sanofi",
    "SU.PA": "Schneider Electric",
    "AIR.PA": "Airbus",
    "TTE.PA": "TotalEnergies",
    "ITX.MC": "Inditex",
    "SAN.MC": "Banco Santander",
    "IBE.MC": "Iberdrola",
    "RACE.MI": "Ferrari",
    "UCG.MI": "UniCredit",
    "RO.SW": "Roche",
    "ROG.SW": "Roche",
    "NESN.SW": "Nestle",
    "NOVN.SW": "Novartis",
    "UBSG.SW": "UBS",
    "ABBN.SW": "ABB",
    "CFR.SW": "Richemont",
    "NOVO-B.CO": "Novo Nordisk",
    "BP.L": "BP",
    "AZN.L": "AstraZeneca",
    "SHEL.L": "Shell",
    "HSBA.L": "HSBC",
    "ULVR.L": "Unilever",
    "REL.L": "RELX",
    "RR.L": "Rolls-Royce",
    "LSEG.L": "London Stock Exchange Group",
    "GSK.L": "GSK",
    "RIO.L": "Rio Tinto",
    "7203.T": "Toyota Motor",
    "8306.T": "Mitsubishi UFJ",
    "6758.T": "Sony Group",
    "6501.T": "Hitachi",
    "6861.T": "Keyence",
    "8316.T": "Sumitomo Mitsui",
    "6098.T": "Recruit Holdings",
    "9983.T": "Fast Retailing",
    "8035.T": "Tokyo Electron",
    "9984.T": "SoftBank Group",
    "7974.T": "Nintendo",
    "4063.T": "Shin-Etsu Chemical",
    "D05.SI": "DBS Group",
    "1299.HK": "AIA Group",
}


def _build_known_company_names() -> dict[str, str]:
    merged = dict(get_universe_company_names())
    merged.update(_BASE_COMPANY_NAMES)
    return merged


KNOWN_COMPANY_NAMES: dict[str, str] = _build_known_company_names()


@dataclass
class MarketHistory:
    symbol: str
    df: pd.DataFrame
    meta: dict[str, Any]
    source: str


class _TTLCache:
    """Thread-safe bounded in-memory TTL cache."""

    def __init__(self, ttl_seconds: int = 180, max_entries: int = 256):
        self.ttl = ttl_seconds
        self.max_entries = max_entries
        self._lock = threading.Lock()
        self._store: dict[str, tuple[float, Any]] = {}

    def get(self, key: str) -> Any | None:
        now = time.monotonic()
        with self._lock:
            item = self._store.get(key)
            if not item:
                return None
            expires_at, val = item
            if now >= expires_at:
                self._store.pop(key, None)
                return None
            return val

    def set(self, key: str, value: Any) -> None:
        now = time.monotonic()
        with self._lock:
            if len(self._store) >= self.max_entries:
                expired = [k for k, (exp, _) in self._store.items() if now >= exp]
                for k in expired:
                    self._store.pop(k, None)
                if len(self._store) >= self.max_entries:
                    oldest_key = min(self._store.items(), key=lambda kv: kv[1][0])[0]
                    self._store.pop(oldest_key, None)
            self._store[key] = (now + self.ttl, value)

    def clear(self) -> None:
        with self._lock:
            self._store.clear()


_PRICE_CACHE = _TTLCache(ttl_seconds=180, max_entries=512)
_TAPE_CACHE = _TTLCache(ttl_seconds=180, max_entries=16)


def validate_symbol(raw_symbol: Any) -> tuple[str | None, str | None]:
    """Validate and normalize a ticker symbol. Returns (clean_symbol, error_msg)."""
    if raw_symbol is None:
        return None, "symbol is required"
    symbol = str(raw_symbol).strip().upper()
    if not symbol:
        return None, "symbol is required"
    if len(symbol) > 15 or not SYMBOL_RE.match(symbol):
        return None, f"invalid symbol: {symbol}"
    return symbol, None


def _scale_gbp_pence(norm: pd.DataFrame, raw_currency: str | None, regular_price: Any = None) -> tuple[pd.DataFrame, str, Any]:
    """Convert London GBp (pence) prices to GBP (pounds) consistently."""
    if str(raw_currency or "") == "GBp":
        scaled = norm.copy()
        for col in ("Open", "High", "Low", "Close"):
            if col in scaled.columns:
                scaled[col] = scaled[col] * 0.01
        reg_px = float(regular_price) * 0.01 if regular_price is not None else None
        return scaled, "GBP", reg_px
    return norm, str(raw_currency or "USD"), regular_price


def _fetch_yahoo_v8_chart(
    symbol: str,
    *,
    range_str: str = "1y",
    start_ts: int | None = None,
    end_ts: int | None = None,
    allow_zero_volume: bool = False,
) -> MarketHistory | None:
    """Fetch split/dividend-adjusted daily OHLCV via Yahoo Finance v8 chart JSON."""
    params: dict[str, Any] = {"interval": "1d", "events": "history"}
    if start_ts is not None and end_ts is not None:
        params["period1"] = int(start_ts)
        params["period2"] = int(end_ts)
    else:
        params["range"] = range_str

    ctx = infer_market_context(symbol)
    session = _get_http_session()
    for host in ("query1.finance.yahoo.com", "query2.finance.yahoo.com"):
        try:
            url = f"https://{host}/v8/finance/chart/{quote(symbol, safe='')}"
            resp = session.get(url, params=params, timeout=_HTTP_TIMEOUT)
            resp.raise_for_status()
            payload = resp.json()
            result = (payload.get("chart", {}).get("result") or [None])[0]
            if not result:
                continue
            meta = result.get("meta") or {}
            timestamps = result.get("timestamp") or []
            quotes = (result.get("indicators", {}).get("quote") or [{}])[0]
            adj_list = (result.get("indicators", {}).get("adjclose") or [{}])[0].get("adjclose")
            if not timestamps or not quotes.get("close"):
                continue

            raw_df = pd.DataFrame(
                {
                    "Date": pd.to_datetime(timestamps, unit="s", utc=True),
                    "Open": quotes.get("open", []),
                    "High": quotes.get("high", []),
                    "Low": quotes.get("low", []),
                    "Close": quotes.get("close", []),
                    "Volume": quotes.get("volume", [0] * len(timestamps)),
                }
            )
            if adj_list and len(adj_list) == len(raw_df):
                raw_df["Adj Close"] = adj_list

            norm = normalize_ohlcv_frame(
                raw_df,
                allow_zero_volume=allow_zero_volume,
                exchange_tz=meta.get("exchangeTimezoneName"),
            )
            if norm.empty:
                continue

            raw_cur = meta.get("currency") or ctx.get("currency") or "USD"
            norm, norm_cur, reg_px = _scale_gbp_pence(norm, raw_cur, meta.get("regularMarketPrice"))

            clean_meta = {
                "symbol": symbol,
                "short_name": (
                    meta.get("shortName")
                    or meta.get("longName")
                    or KNOWN_COMPANY_NAMES.get(symbol)
                    or ctx.get("short_name")
                    or symbol
                ),
                "currency": norm_cur,
                "quote_currency": raw_cur,
                "exchange_name": meta.get("fullExchangeName") or meta.get("exchangeName") or "",
                "exchange_timezone": meta.get("exchangeTimezoneName") or "America/New_York",
                "market": ctx.get("market"),
                "country": ctx.get("country"),
                "benchmark": ctx.get("benchmark"),
                "regular_market_price": reg_px,
                "current_trading_period": meta.get("currentTradingPeriod") or {},
            }
            return MarketHistory(symbol=symbol, df=norm, meta=clean_meta, source=f"yahoo_v8:{host}")
        except Exception:
            continue
    return None


def _fetch_yfinance_fallback(
    symbol: str,
    *,
    period: str = "1y",
    start: str | None = None,
    end: str | None = None,
    allow_zero_volume: bool = False,
) -> MarketHistory | None:
    """Fallback to yfinance (auto_adjust=True) if Yahoo chart endpoint fails."""
    try:
        import yfinance as yf

        if start is not None:
            raw = yf.download(
                symbol,
                start=start,
                end=end,
                interval="1d",
                auto_adjust=True,
                progress=False,
                threads=False,
            )
        else:
            raw = yf.download(
                symbol,
                period=period,
                interval="1d",
                auto_adjust=True,
                progress=False,
                threads=False,
            )
        norm = normalize_ohlcv_frame(raw, allow_zero_volume=allow_zero_volume)
        if norm.empty:
            return None

        ctx = infer_market_context(symbol)
        raw_cur = ctx.get("currency") or "USD"
        try:
            qcur = getattr(yf.Ticker(symbol).fast_info, "currency", None)
            if qcur:
                raw_cur = qcur
        except Exception:
            pass
        norm, norm_cur, _ = _scale_gbp_pence(norm, raw_cur)

        meta = {
            "symbol": symbol,
            "short_name": KNOWN_COMPANY_NAMES.get(symbol) or ctx.get("short_name") or symbol,
            "currency": norm_cur,
            "quote_currency": raw_cur,
            "exchange_name": "",
            "exchange_timezone": "America/New_York",
            "market": ctx.get("market"),
            "country": ctx.get("country"),
            "benchmark": ctx.get("benchmark"),
        }
        return MarketHistory(symbol=symbol, df=norm, meta=meta, source="yfinance")
    except Exception:
        return None


def _fetch_single_symbol_history(
    symbol: str,
    *,
    period: str = "1y",
    min_rows: int = 30,
    allow_zero_volume: bool = False,
) -> MarketHistory | None:
    history = _fetch_yahoo_v8_chart(
        symbol,
        range_str=period,
        allow_zero_volume=allow_zero_volume,
    )
    if history is None or len(history.df) < min_rows:
        yf_hist = _fetch_yfinance_fallback(
            symbol,
            period=period,
            allow_zero_volume=allow_zero_volume,
        )
        if yf_hist is not None and (history is None or len(yf_hist.df) > len(history.df)):
            history = yf_hist
    return history


def fetch_price_history(
    symbol: str,
    *,
    period: str = "1y",
    min_rows: int = 30,
    use_cache: bool = True,
    allow_zero_volume: bool = False,
) -> MarketHistory | None:
    """Fetch normalized, split/dividend-adjusted daily OHLCV history with TTL caching."""
    cache_key = f"{symbol}:{period}:{int(allow_zero_volume)}"
    if use_cache:
        cached = _PRICE_CACHE.get(cache_key)
        if cached is not None:
            return MarketHistory(
                symbol=cached.symbol,
                df=cached.df.copy(),
                meta=dict(cached.meta),
                source=cached.source,
            )

    history = _fetch_single_symbol_history(
        symbol,
        period=period,
        min_rows=min_rows,
        allow_zero_volume=allow_zero_volume,
    )

    if history is None or len(history.df) < min_rows:
        candidates: list[tuple[str, bool]] = []
        fb_sym = infer_market_context(symbol).get("fallback_symbol")
        if fb_sym and fb_sym != symbol:
            candidates.append((fb_sym, False))
        for bare_cand in resolve_bare_candidates(symbol):
            if bare_cand != fb_sym:
                candidates.append((bare_cand, True))

        for cand_sym, rebrand_symbol in candidates:
            fb_hist = _fetch_single_symbol_history(
                cand_sym,
                period=period,
                min_rows=min_rows,
                allow_zero_volume=allow_zero_volume,
            )
            if fb_hist is not None and len(fb_hist.df) >= min_rows:
                fb_hist.meta["symbol_used"] = cand_sym
                fb_hist.meta["requested_symbol"] = symbol
                if rebrand_symbol:
                    fb_hist.symbol = cand_sym
                    fb_hist.meta["symbol"] = cand_sym
                else:
                    fb_hist.symbol = symbol
                history = fb_hist
                break

    if history is not None and len(history.df) >= min_rows:
        if use_cache:
            _PRICE_CACHE.set(cache_key, history)
        return MarketHistory(
            symbol=history.symbol,
            df=history.df.copy(),
            meta=dict(history.meta),
            source=history.source,
        )
    return None


def fetch_training_history(
    symbol: str,
    start: str,
    end: str,
    *,
    allow_zero_volume: bool = False,
) -> pd.DataFrame:
    """Fetch long-range split/dividend-adjusted daily history for training/evaluation."""
    start_ts = int(pd.Timestamp(start, tz="UTC").timestamp())
    end_ts = int(pd.Timestamp(end, tz="UTC").timestamp())

    candidates = [symbol]
    fb_sym = infer_market_context(symbol).get("fallback_symbol")
    if fb_sym and fb_sym != symbol:
        candidates.append(fb_sym)

    best_df = pd.DataFrame()
    for cand in candidates:
        hist = _fetch_yahoo_v8_chart(
            cand,
            start_ts=start_ts,
            end_ts=end_ts,
            allow_zero_volume=allow_zero_volume,
        )
        if hist is not None and len(hist.df) > 100:
            return hist.df
        if hist is not None and len(hist.df) > len(best_df):
            best_df = hist.df
        hist_yf = _fetch_yfinance_fallback(
            cand,
            start=start,
            end=end,
            allow_zero_volume=allow_zero_volume,
        )
        if hist_yf is not None and len(hist_yf.df) > 100:
            return hist_yf.df
        if hist_yf is not None and len(hist_yf.df) > len(best_df):
            best_df = hist_yf.df
    return best_df


def fetch_market_benchmarks(
    benchmark_symbol: str = "SPY",
    *,
    fallback_benchmark: str | None = "SPY",
    period: str = "1y",
    use_cache: bool = True,
) -> tuple[pd.DataFrame | None, pd.DataFrame | None]:
    """Fetch regional benchmark + ^VIX concurrently, returning None on outage."""

    def _fetch_bench() -> pd.DataFrame | None:
        bench_hist = fetch_price_history(
            benchmark_symbol,
            period=period,
            min_rows=30,
            use_cache=use_cache,
            allow_zero_volume=True,
        )
        if bench_hist is None and fallback_benchmark and fallback_benchmark != benchmark_symbol:
            bench_hist = fetch_price_history(
                fallback_benchmark,
                period=period,
                min_rows=30,
                use_cache=use_cache,
                allow_zero_volume=True,
            )
        if bench_hist is None and benchmark_symbol != "SPY" and fallback_benchmark != "SPY":
            bench_hist = fetch_price_history(
                "SPY",
                period=period,
                min_rows=30,
                use_cache=use_cache,
                allow_zero_volume=True,
            )
        return bench_hist.df if bench_hist is not None else None

    def _fetch_vix() -> pd.DataFrame | None:
        vix_hist = fetch_price_history(
            "^VIX",
            period=period,
            min_rows=30,
            use_cache=use_cache,
            allow_zero_volume=True,
        )
        return vix_hist.df if vix_hist is not None else None

    with ThreadPoolExecutor(max_workers=2) as pool:
        bench_fut = pool.submit(_fetch_bench)
        vix_fut = pool.submit(_fetch_vix)
        return bench_fut.result(), vix_fut.result()


def fetch_watchlist_quotes(symbols: list[str] | None = None) -> list[dict[str, Any]]:
    """Fetch compact delayed/latest quotes for the UI ticker strip (cached 3 minutes)."""
    if symbols is None:
        symbols = list(DEFAULT_WATCHLIST_SYMBOLS)
    cache_key = ",".join(symbols)
    cached = _TAPE_CACHE.get(cache_key)
    if cached is not None:
        return list(cached)

    def _fetch_one(sym: str) -> dict[str, Any] | None:
        hist = fetch_price_history(sym, period="1mo", min_rows=2, use_cache=True)
        if hist is None or len(hist.df) < 2:
            return None
        last_close = float(hist.df["Close"].iloc[-1])
        prev_close = float(hist.df["Close"].iloc[-2])
        pct = ((last_close / prev_close) - 1.0) * 100.0 if prev_close > 0 else 0.0
        return {
            "sym": sym,
            "price": round(last_close, 2),
            "currency": hist.meta.get("currency", "USD"),
            "chg": f"{pct:+.2f}%",
            "up": pct >= 0.0,
            "as_of": hist.df["Date"].iloc[-1].strftime("%Y-%m-%d"),
        }

    with ThreadPoolExecutor(max_workers=min(6, max(1, len(symbols)))) as pool:
        raw_quotes = list(pool.map(_fetch_one, symbols))
    quotes = [q for q in raw_quotes if q is not None]

    if quotes:
        _TAPE_CACHE.set(cache_key, quotes)
    return quotes


def clear_market_caches() -> None:
    """Clear in-memory market caches (useful in tests)."""
    _PRICE_CACHE.clear()
    _TAPE_CACHE.clear()
