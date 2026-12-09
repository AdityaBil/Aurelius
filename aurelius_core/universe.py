"""Authoritative multi-market universe manifest loader and regional benchmark routing."""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from functools import lru_cache
from typing import Any

_DEFAULT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_UNIVERSE_PATH = os.path.join(_DEFAULT_ROOT, "data", "universe.json")

# Suffix -> regional market metadata for arbitrary user-supplied symbols outside universe.json
_SUFFIX_MARKET_RULES: list[tuple[tuple[str, ...], dict[str, Any]]] = [
    (
        (".NS", ".BO"),
        {
            "market": "India",
            "country": "India",
            "currency": "INR",
            "benchmark": "^NSEI",
            "fallback_benchmark": "^BSESN",
            "exchange_timezone": "Asia/Kolkata",
        },
    ),
    (
        (".L",),
        {
            "market": "UK",
            "country": "United Kingdom",
            "currency": "GBP",
            "benchmark": "^FTSE",
            "fallback_benchmark": "EFA",
            "exchange_timezone": "Europe/London",
        },
    ),
    (
        (".T",),
        {
            "market": "Japan",
            "country": "Japan",
            "currency": "JPY",
            "benchmark": "^N225",
            "fallback_benchmark": "EFA",
            "exchange_timezone": "Asia/Tokyo",
        },
    ),
    (
        (".TO", ".V"),
        {
            "market": "Canada",
            "country": "Canada",
            "currency": "CAD",
            "benchmark": "^GSPTSE",
            "fallback_benchmark": "SPY",
            "exchange_timezone": "America/Toronto",
        },
    ),
    (
        (".AX",),
        {
            "market": "Australia",
            "country": "Australia",
            "currency": "AUD",
            "benchmark": "^AXJO",
            "fallback_benchmark": "EFA",
            "exchange_timezone": "Australia/Sydney",
        },
    ),
    (
        (".SI",),
        {
            "market": "Singapore",
            "country": "Singapore",
            "currency": "SGD",
            "benchmark": "EFA",
            "fallback_benchmark": "SPY",
            "exchange_timezone": "Asia/Singapore",
        },
    ),
    (
        (".HK",),
        {
            "market": "Hong Kong",
            "country": "Hong Kong",
            "currency": "HKD",
            "benchmark": "EFA",
            "fallback_benchmark": "SPY",
            "exchange_timezone": "Asia/Hong_Kong",
        },
    ),
    (
        (".AS", ".DE", ".PA", ".MC", ".MI", ".SW", ".CO", ".BR", ".HE", ".ST", ".OL", ".VI"),
        {
            "market": "Europe",
            "country": "Europe",
            "currency": "EUR",
            "benchmark": "^STOXX50E",
            "fallback_benchmark": "EFA",
            "exchange_timezone": "Europe/Paris",
        },
    ),
]

_US_CLOSE_BENCHMARKS = {"SPY", "QQQ", "EFA", "URTH", "^VIX"}
_AMERICAS_MARKETS = {"US", "Canada", "Crypto"}


@dataclass(frozen=True)
class UniverseAsset:
    """Single security entry in data/universe.json."""

    ticker: str
    name: str
    exchange: str
    country: str
    market: str
    currency: str
    quote_currency: str
    primary_symbol: str
    fallback_symbol: str | None = None
    sector: str | None = None
    benchmark: str = "SPY"
    fallback_benchmark: str | None = None
    asset_class: str = "equity"
    include_in_training: bool = True
    local_code: str | None = None
    source_index: str | None = None

    def to_public_dict(self) -> dict[str, Any]:
        return {
            "ticker": self.ticker,
            "name": self.name,
            "exchange": self.exchange,
            "country": self.country,
            "market": self.market,
            "currency": self.currency,
            "sector": self.sector,
            "benchmark": self.benchmark,
            "asset_class": self.asset_class,
        }


@dataclass
class UniverseManifest:
    """Multi-market asset universe manifest."""

    snapshot_date: str
    base_currency: str
    benchmarks: dict[str, str] = field(default_factory=dict)
    benchmark_currencies: dict[str, str] = field(default_factory=dict)
    assets: list[UniverseAsset] = field(default_factory=list)
    _by_ticker: dict[str, UniverseAsset] = field(default_factory=dict, init=False, repr=False)

    def __post_init__(self) -> None:
        seen: set[str] = set()
        deduped: list[UniverseAsset] = []
        by_t: dict[str, UniverseAsset] = {}
        for asset in self.assets:
            key = asset.ticker.upper()
            if key in seen:
                continue
            seen.add(key)
            deduped.append(asset)
            by_t[key] = asset
            if asset.primary_symbol:
                by_t.setdefault(asset.primary_symbol.upper(), asset)
            if asset.fallback_symbol:
                by_t.setdefault(asset.fallback_symbol.upper(), asset)
        self.assets = deduped
        self._by_ticker = by_t

    @property
    def tickers(self) -> list[str]:
        return [a.ticker for a in self.assets]

    @property
    def training_tickers(self) -> list[str]:
        return [a.ticker for a in self.assets if a.include_in_training]

    def by_ticker(self, symbol: str) -> UniverseAsset | None:
        if not symbol:
            return None
        return self._by_ticker.get(symbol.strip().upper())

    def by_local_code(self, code: str) -> list[UniverseAsset]:
        if not code:
            return []
        key = code.strip().upper()
        matches: list[UniverseAsset] = []
        for asset in self.assets:
            lc = (asset.local_code or "").strip().upper()
            stem = asset.ticker.split(".", 1)[0].upper()
            if lc == key or stem == key:
                matches.append(asset)
        return matches

    def summary_by_market(self) -> dict[str, int]:
        counts: dict[str, int] = {}
        for asset in self.assets:
            counts[asset.market] = counts.get(asset.market, 0) + 1
        return counts

    def required_benchmarks(self) -> list[str]:
        ordered: list[str] = []
        seen: set[str] = set()
        for sym in list(self.benchmarks.values()) + [a.benchmark for a in self.assets]:
            if sym and sym not in seen:
                seen.add(sym)
                ordered.append(sym)
        return ordered


@lru_cache(maxsize=4)
def load_universe(path: str = DEFAULT_UNIVERSE_PATH) -> UniverseManifest:
    """Load and cache UniverseManifest from JSON."""
    if not os.path.isfile(path):
        return UniverseManifest(snapshot_date="", base_currency="USD", assets=[])
    with open(path, "r", encoding="utf-8") as fh:
        payload = json.load(fh)
    assets: list[UniverseAsset] = []
    for raw in payload.get("assets", []):
        ticker = str(raw.get("ticker", "")).strip().upper()
        if not ticker:
            continue
        assets.append(
            UniverseAsset(
                ticker=ticker,
                name=str(raw.get("name") or ticker),
                exchange=str(raw.get("exchange") or ""),
                country=str(raw.get("country") or "United States"),
                market=str(raw.get("market") or "US"),
                currency=str(raw.get("currency") or "USD"),
                quote_currency=str(raw.get("quote_currency") or raw.get("currency") or "USD"),
                primary_symbol=str(raw.get("primary_symbol") or ticker).strip().upper(),
                fallback_symbol=(
                    str(raw["fallback_symbol"]).strip().upper()
                    if raw.get("fallback_symbol")
                    else None
                ),
                sector=raw.get("sector"),
                benchmark=str(raw.get("benchmark") or "SPY").strip(),
                fallback_benchmark=(
                    str(raw["fallback_benchmark"]).strip()
                    if raw.get("fallback_benchmark")
                    else None
                ),
                asset_class=str(raw.get("asset_class") or "equity"),
                include_in_training=bool(raw.get("include_in_training", True)),
                local_code=raw.get("local_code"),
                source_index=raw.get("source_index"),
            )
        )
    return UniverseManifest(
        snapshot_date=str(payload.get("snapshot_date") or ""),
        base_currency=str(payload.get("base_currency") or "USD"),
        benchmarks=dict(payload.get("benchmarks") or {}),
        benchmark_currencies=dict(payload.get("benchmark_currencies") or {}),
        assets=assets,
    )


def infer_market_context(symbol: str, manifest: UniverseManifest | None = None) -> dict[str, Any]:
    """Resolve market, benchmark, fallback benchmark, and causal US-close shifts for any symbol."""
    clean = str(symbol or "").strip().upper()
    mf = manifest if manifest is not None else load_universe()
    asset = mf.by_ticker(clean)
    if asset is not None:
        market = asset.market
        benchmark = asset.benchmark or "SPY"
        fallback_bm = asset.fallback_benchmark or "SPY"
        fallback_sym = asset.fallback_symbol
        currency = asset.currency
        country = asset.country
        short_name = asset.name
    else:
        market = "US"
        country = "United States"
        currency = "USD"
        benchmark = "SPY"
        fallback_bm = "SPY"
        fallback_sym = None
        short_name = None

        if clean.endswith("-USD"):
            market = "Crypto"
            country = "Global"
        else:
            for suffixes, rule in _SUFFIX_MARKET_RULES:
                if clean.endswith(suffixes):
                    market = rule["market"]
                    country = rule["country"]
                    currency = rule["currency"]
                    benchmark = rule["benchmark"]
                    fallback_bm = rule["fallback_benchmark"]
                    if clean.endswith(".NS"):
                        fallback_sym = clean[:-3] + ".BO"
                    break

    # Non-Americas exchanges close before US market close (21:00 UTC) on the same date.
    # Shift US-closing series (+1 calendar day) so merge_asof(..., backward) never sees
    # a same-date US closing value before it actually occurred.
    earlier_than_us_close = market not in _AMERICAS_MARKETS
    shift_vix_days = 1 if earlier_than_us_close else 0
    shift_bench_days = 1 if (earlier_than_us_close and benchmark in _US_CLOSE_BENCHMARKS) else 0

    return {
        "symbol": clean,
        "market": market,
        "country": country,
        "currency": currency,
        "benchmark": benchmark,
        "fallback_benchmark": fallback_bm,
        "fallback_symbol": fallback_sym,
        "short_name": short_name,
        "shift_vix_days": shift_vix_days,
        "shift_bench_days": shift_bench_days,
    }


def resolve_bare_candidates(symbol: str, manifest: UniverseManifest | None = None) -> list[str]:
    """Return candidate exchange-qualified tickers for a bare local symbol like 'SBIN'."""
    clean = str(symbol or "").strip().upper()
    if not clean or any(ch in clean for ch in (".", "-", "^", "=")):
        return []
    mf = manifest if manifest is not None else load_universe()
    candidates: list[str] = []

    def _add(sym: str | None) -> None:
        if sym:
            s = sym.strip().upper()
            if s and s != clean and s not in candidates:
                candidates.append(s)

    for asset in mf.by_local_code(clean):
        _add(asset.primary_symbol)
        _add(asset.fallback_symbol)

    # Also handle numeric HK local codes (e.g. '1299' vs '01299')
    if clean.isdigit():
        stripped = clean.lstrip("0") or clean
        for asset in mf.by_local_code(stripped):
            _add(asset.primary_symbol)

    # Generic Indian exchange suffix fallback when not explicitly in universe.json
    _add(f"{clean}.NS")
    _add(f"{clean}.BO")
    return candidates


def get_training_symbols(path: str = DEFAULT_UNIVERSE_PATH) -> list[str]:
    """Return all training-eligible symbols from the universe manifest."""
    return load_universe(path).training_tickers


def get_benchmark_for_symbol(symbol: str, path: str = DEFAULT_UNIVERSE_PATH) -> str:
    """Return the causal benchmark symbol for a stock ticker."""
    return str(infer_market_context(symbol, load_universe(path))["benchmark"])


def get_universe_company_names(path: str = DEFAULT_UNIVERSE_PATH) -> dict[str, str]:
    """Return ticker -> company name mapping across the universe manifest."""
    mf = load_universe(path)
    return {a.ticker: a.name for a in mf.assets if a.name}
