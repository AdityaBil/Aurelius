"""Validate the Aurelius multi-market ticker universe against live Yahoo Finance data.

Usage:
    python scripts/validate_universe.py
    python scripts/validate_universe.py --strict
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from aurelius_core.market_data import fetch_price_history
from aurelius_core.universe import DEFAULT_UNIVERSE_PATH, load_universe


def _probe_symbol(symbol: str, *, period: str = "1mo", allow_zero_volume: bool = False) -> dict[str, Any]:
    try:
        hist = fetch_price_history(
            symbol,
            period=period,
            min_rows=1,
            use_cache=False,
            allow_zero_volume=allow_zero_volume,
        )
        if hist is None or hist.df.empty:
            return {
                "symbol": symbol,
                "available": False,
                "rows": 0,
                "currency": None,
                "source": None,
                "error": "empty_history_or_delisted",
            }
        return {
            "symbol": symbol,
            "available": True,
            "rows": int(len(hist.df)),
            "currency": hist.meta.get("currency"),
            "source": hist.source,
            "error": None,
        }
    except Exception as exc:
        return {
            "symbol": symbol,
            "available": False,
            "rows": 0,
            "currency": None,
            "source": None,
            "error": f"{type(exc).__name__}: {exc}",
        }


def validate_universe_manifest(
    universe_path: Path = Path(DEFAULT_UNIVERSE_PATH),
    *,
    period: str = "1mo",
    max_workers: int = 10,
    out_path: Path | None = None,
) -> dict[str, Any]:
    manifest = load_universe(str(universe_path))
    sha = hashlib.sha256(universe_path.read_bytes()).hexdigest()

    primary_syms = [a.primary_symbol for a in manifest.assets]
    bm_syms = list(dict.fromkeys(manifest.required_benchmarks() + ["^VIX"]))

    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        asset_futures = {
            sym: pool.submit(_probe_symbol, sym, period=period, allow_zero_volume=False)
            for sym in dict.fromkeys(primary_syms)
        }
        bm_futures = {
            sym: pool.submit(_probe_symbol, sym, period=period, allow_zero_volume=True)
            for sym in bm_syms
        }
        asset_results = {sym: fut.result() for sym, fut in asset_futures.items()}
        bm_results = {sym: fut.result() for sym, fut in bm_futures.items()}

    fallback_probes: dict[str, dict[str, Any]] = {}
    for asset in manifest.assets:
        res = asset_results[asset.primary_symbol]
        if not res["available"] and asset.fallback_symbol:
            fallback_probes[asset.ticker] = _probe_symbol(asset.fallback_symbol, period=period)

    valid_assets: list[dict[str, Any]] = []
    invalid_assets: list[dict[str, Any]] = []
    by_market: dict[str, dict[str, int]] = {}

    for asset in manifest.assets:
        m_stats = by_market.setdefault(asset.market, {"total": 0, "valid": 0, "invalid": 0, "fallback": 0})
        m_stats["total"] += 1

        primary_res = asset_results[asset.primary_symbol]
        fb_res = fallback_probes.get(asset.ticker)

        if primary_res["available"]:
            m_stats["valid"] += 1
            valid_assets.append(
                {
                    "ticker": asset.ticker,
                    "market": asset.market,
                    "symbol_used": asset.primary_symbol,
                    "used_fallback": False,
                    "rows": primary_res["rows"],
                    "currency": primary_res["currency"] or asset.currency,
                    "benchmark": asset.benchmark,
                }
            )
        elif fb_res and fb_res["available"]:
            m_stats["valid"] += 1
            m_stats["fallback"] += 1
            valid_assets.append(
                {
                    "ticker": asset.ticker,
                    "market": asset.market,
                    "symbol_used": asset.fallback_symbol,
                    "used_fallback": True,
                    "rows": fb_res["rows"],
                    "currency": fb_res["currency"] or asset.currency,
                    "benchmark": asset.benchmark,
                }
            )
        else:
            m_stats["invalid"] += 1
            invalid_assets.append(
                {
                    "ticker": asset.ticker,
                    "market": asset.market,
                    "primary_symbol": asset.primary_symbol,
                    "fallback_symbol": asset.fallback_symbol,
                    "primary_error": primary_res["error"],
                    "fallback_error": fb_res["error"] if fb_res else None,
                }
            )

    report = {
        "validated_at": datetime.now(timezone.utc).isoformat(),
        "provider": "yahoo_v8+yfinance",
        "universe_path": str(universe_path),
        "universe_sha256": sha,
        "counts": {
            "total_assets": len(manifest.assets),
            "valid_assets": len(valid_assets),
            "invalid_assets": len(invalid_assets),
            "benchmarks_valid": sum(1 for v in bm_results.values() if v["available"]),
            "benchmarks_total": len(bm_syms),
        },
        "by_market": by_market,
        "invalid_assets": invalid_assets,
        "benchmarks": bm_results,
    }

    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Validate Aurelius multi-market ticker universe.")
    parser.add_argument("--universe", type=Path, default=Path("data/universe.json"))
    parser.add_argument("--out", type=Path, default=Path("data/universe_validation.json"))
    parser.add_argument("--period", type=str, default="1mo")
    parser.add_argument("--strict", action="store_true", help="Exit non-zero if any asset fails")
    args = parser.parse_args(argv)

    report = validate_universe_manifest(args.universe, period=args.period, out_path=args.out)
    counts = report["counts"]
    print(f"Universe validated ({args.universe}, sha256={report['universe_sha256'][:12]}...)")
    print(f"  Assets    : {counts['valid_assets']}/{counts['total_assets']} valid ({counts['invalid_assets']} unavailable)")
    print(f"  Benchmarks: {counts['benchmarks_valid']}/{counts['benchmarks_total']} valid")
    print("  By market :")
    for mkt, st in sorted(report["by_market"].items()):
        print(f"    - {mkt:<11}: {st['valid']}/{st['total']} valid (fallback={st['fallback']}, invalid={st['invalid']})")

    if report["invalid_assets"]:
        print("  Unavailable symbols:")
        for item in report["invalid_assets"]:
            print(f"    * {item['ticker']} ({item['market']}): {item['primary_error']}")

    bad_bm = [k for k, v in report["benchmarks"].items() if not v["available"]]
    if bad_bm:
        print(f"ERROR: Missing benchmarks={bad_bm}", file=sys.stderr)
        return 1
    if args.strict and report["invalid_assets"]:
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
