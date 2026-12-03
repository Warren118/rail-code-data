#!/usr/bin/env python3
"""
RAIL Block 3-A TradingAgents-like data builder V2
==================================================
Builds a leakage-controlled historical replay benchmark with two strata:
  1) SEC-event-driven cases
  2) ordinary-market cases away from SEC events

The V2 formal design is intended to produce 60 cases by default:
  30 event-driven + 30 ordinary, with buy/hold/sell balanced 10/10/10
  inside each stratum when enough candidates are available.

Primary sources:
  - local Stooq/Yahoo-style OHLCV CSVs (preferred), yfinance/Stooq fallback
  - SEC submissions metadata for event dates
  - SEC companyfacts for pre-decision fundamentals
  - GDELT DOC API for pre-decision news titles

Future returns are stored only in ground_truth and are never included in prompts.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import re
import time
from collections import Counter, defaultdict
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import requests

try:
    import yfinance as yf
except Exception:  # pragma: no cover
    yf = None

GDELT_DOC_API = "https://api.gdeltproject.org/api/v2/doc/doc"
SEC_TICKERS_URL = "https://www.sec.gov/files/company_tickers.json"
SEC_COMPANY_FACTS = "https://data.sec.gov/api/xbrl/companyfacts/CIK{cik10}.json"
SEC_SUBMISSIONS = "https://data.sec.gov/submissions/CIK{cik10}.json"

DEFAULT_TICKERS = [
    "AMD", "INTC", "MU", "QCOM", "CRM", "ORCL", "ADBE", "SNOW", "SHOP", "PYPL",
    "UBER", "LYFT", "ABNB", "ROKU", "DDOG", "NET", "ZS", "PANW", "CRWD", "BA",
    "CAT", "DE", "GE", "F", "GM", "RIVN", "NKE", "SBUX", "TGT", "CVS",
    "PFE", "MRNA", "GILD", "DIS", "WBD", "JPM", "BAC", "COIN", "V", "MA",
]

SEC_CONCEPTS = {
    "revenue": ["RevenueFromContractWithCustomerExcludingAssessedTax", "Revenues", "SalesRevenueNet"],
    "net_income": ["NetIncomeLoss"],
    "assets": ["Assets"],
    "liabilities": ["Liabilities"],
    "cash": ["CashAndCashEquivalentsAtCarryingValue", "CashAndCashEquivalentsAtCarryingValueIncludingDiscontinuedOperations"],
    "debt": ["DebtCurrent", "LongTermDebtCurrent", "LongTermDebtNoncurrent"],
}

INSTANT_FACT_KEYS = {"assets", "liabilities", "cash", "debt"}
PRIMARY_SEC_FORMS = {"10-Q", "10-K", "10-Q/A", "10-K/A"}
ALLOWED_SEC_UNITS = {"USD", "USD/shares", "shares", "pure"}


def ensure_dir(path: str) -> None:
    os.makedirs(path, exist_ok=True)


def safe_date(x: Any) -> pd.Timestamp:
    t = pd.Timestamp(x)
    return t.tz_localize(None) if t.tzinfo is not None else t


def json_for_csv(x: Any) -> str:
    return json.dumps(x, ensure_ascii=False, sort_keys=True)


def flatten_json_for_csv(obj: Dict[str, Any]) -> Dict[str, Any]:
    return {k: json_for_csv(v) if isinstance(v, (dict, list)) else v for k, v in obj.items()}


def to_gdelt_datetime(ts: pd.Timestamp, end_of_day: bool = False) -> str:
    return pd.Timestamp(ts).strftime("%Y%m%d") + ("235959" if end_of_day else "000000")


def rsi(series: pd.Series, window: int = 14) -> float:
    delta = series.diff()
    gain = delta.clip(lower=0).rolling(window).mean()
    loss = -delta.clip(upper=0).rolling(window).mean()
    rs = gain / loss.replace(0, np.nan)
    val = 100 - 100 / (1 + rs)
    return float(val.iloc[-1]) if len(val) and not pd.isna(val.iloc[-1]) else np.nan


def annualized_vol(returns: pd.Series, window: int) -> float:
    r = returns.dropna().iloc[-window:]
    return float(r.std() * math.sqrt(252)) if len(r) >= max(5, window // 2) else np.nan


def max_drawdown(prices: pd.Series) -> float:
    if len(prices) == 0:
        return np.nan
    return float((prices / prices.cummax() - 1.0).min())


def _clean_ohlcv_df(df: Optional[pd.DataFrame]) -> Optional[pd.DataFrame]:
    if df is None or len(df) == 0:
        return None
    out = df.copy()
    if isinstance(out.columns, pd.MultiIndex):
        out.columns = [c[0] for c in out.columns]
    if "Date" not in out.columns:
        out = out.rename_axis("Date").reset_index()
    if "Date" not in out.columns:
        return None
    out["Date"] = pd.to_datetime(out["Date"], errors="coerce").dt.tz_localize(None)
    out = out.dropna(subset=["Date"]).sort_values("Date")
    rename = {c: str(c).title() for c in out.columns if str(c).lower() in {"open", "high", "low", "close", "volume"}}
    out = out.rename(columns=rename)
    if "Close" not in out.columns:
        return None
    for c in ["Open", "High", "Low", "Close", "Volume"]:
        if c in out.columns:
            out[c] = pd.to_numeric(out[c], errors="coerce")
    out = out.dropna(subset=["Close"])
    return out.set_index("Date") if len(out) else None


def _stooq_symbol(ticker: str) -> str:
    t = str(ticker).strip().lower().lstrip("^")
    return t if t.endswith(".us") else f"{t}.us"


def _local_price_candidates(ticker: str, price_dir: str) -> List[str]:
    t = str(ticker).strip()
    variants = [t, t.upper(), t.lower(), t.replace("^", ""), _stooq_symbol(t), _stooq_symbol(t).upper()]
    paths: List[str] = []
    for v in dict.fromkeys(variants):
        paths.extend([os.path.join(price_dir, f"{v}.csv"), os.path.join(price_dir, f"{v}.CSV")])
    if os.path.isdir(price_dir):
        low = t.lower().replace("^", "")
        for fn in os.listdir(price_dir):
            b = fn.lower()
            if b.endswith(".csv") and (b == f"{low}.csv" or b.startswith(f"{low}_") or b.startswith(f"{low}.") or b.startswith(f"yf_{low}") or b.startswith(f"stooq_{low}")):
                paths.append(os.path.join(price_dir, fn))
    return list(dict.fromkeys(paths))


def fetch_local_ohlcv(ticker: str, start: str, end: str, price_dir: Optional[str]) -> Optional[pd.DataFrame]:
    if not price_dir or not os.path.isdir(price_dir):
        return None
    for path in _local_price_candidates(ticker, price_dir):
        if not os.path.exists(path):
            continue
        try:
            out = _clean_ohlcv_df(pd.read_csv(path))
            if out is None:
                continue
            out = out[(out.index >= pd.Timestamp(start)) & (out.index <= pd.Timestamp(end))]
            if len(out):
                print(f"[local price ok] {ticker}: {path} ({len(out)} rows)")
                return out
        except Exception as e:
            print(f"[local price error] {ticker}: {path}: {e}")
    return None


def fetch_online_ohlcv(ticker: str, start: str, end: str, cache_dir: str, refresh: bool) -> Optional[pd.DataFrame]:
    ensure_dir(cache_dir)
    cache = os.path.join(cache_dir, f"ohlcv_{ticker}_{start}_{end}.csv".replace("/", "_"))
    if os.path.exists(cache) and not refresh:
        try:
            return _clean_ohlcv_df(pd.read_csv(cache))
        except Exception:
            pass
    if yf is not None:
        for attempt in range(3):
            try:
                raw = yf.download(ticker, start=start, end=end, auto_adjust=True, progress=False, threads=False)
                out = _clean_ohlcv_df(raw)
                if out is not None and len(out):
                    out.reset_index().to_csv(cache, index=False)
                    return out
            except Exception as e:
                print(f"[yf attempt {attempt + 1}/3] {ticker}: {e}")
            time.sleep(3 * (2 ** attempt))
    return None


def fetch_price_ohlcv(ticker: str, start: str, end: str, cache_dir: str, price_dir: Optional[str], refresh: bool) -> Optional[pd.DataFrame]:
    local = fetch_local_ohlcv(ticker, start, end, price_dir)
    return local if local is not None else fetch_online_ohlcv(ticker, start, end, cache_dir, refresh)


def sec_headers(user_agent: str, host: str) -> Dict[str, str]:
    return {"User-Agent": user_agent, "Accept-Encoding": "gzip, deflate", "Host": host}


def load_sec_ticker_map(cache_dir: str, user_agent: str, refresh: bool) -> Dict[str, Dict[str, Any]]:
    ensure_dir(cache_dir)
    path = os.path.join(cache_dir, "sec_company_tickers.json")
    if os.path.exists(path) and not refresh:
        raw = json.load(open(path, encoding="utf-8"))
    else:
        r = requests.get(SEC_TICKERS_URL, headers=sec_headers(user_agent, "www.sec.gov"), timeout=40)
        r.raise_for_status()
        raw = r.json()
        json.dump(raw, open(path, "w", encoding="utf-8"))
    return {str(v.get("ticker", "")).upper(): v for v in raw.values()}


def _fetch_sec_json(url: str, cache_path: str, user_agent: str, refresh: bool) -> Optional[Dict[str, Any]]:
    if os.path.exists(cache_path) and not refresh:
        return json.load(open(cache_path, encoding="utf-8"))
    try:
        r = requests.get(url, headers=sec_headers(user_agent, "data.sec.gov"), timeout=40)
        if r.status_code == 404:
            return None
        r.raise_for_status()
        data = r.json()
        json.dump(data, open(cache_path, "w", encoding="utf-8"))
        time.sleep(0.12)
        return data
    except Exception as e:
        print(f"[SEC error] {url}: {e}")
        return None


def fetch_sec_data(ticker: str, ticker_map: Dict[str, Any], cache_dir: str, user_agent: str, refresh: bool) -> Tuple[Optional[Dict[str, Any]], Optional[Dict[str, Any]]]:
    rec = ticker_map.get(ticker.upper())
    if not rec:
        return None, None
    cik10 = f"{int(rec['cik_str']):010d}"
    facts_path = os.path.join(cache_dir, f"sec_facts_{ticker}_{cik10}.json")
    legacy_facts_path = os.path.join(cache_dir, f"sec_companyfacts_{ticker}_{cik10}.json")
    if not refresh and not os.path.exists(facts_path) and os.path.exists(legacy_facts_path):
        facts = json.load(open(legacy_facts_path, encoding="utf-8"))
        json.dump(facts, open(facts_path, "w", encoding="utf-8"))
    else:
        facts = _fetch_sec_json(SEC_COMPANY_FACTS.format(cik10=cik10), facts_path, user_agent, refresh)
    subs = _fetch_sec_json(SEC_SUBMISSIONS.format(cik10=cik10), os.path.join(cache_dir, f"sec_submissions_{ticker}_{cik10}.json"), user_agent, refresh)
    return facts, subs


def _sec_normalized_form(form: Any) -> str:
    return str(form or "").upper().strip()


def _sec_base_form(form: Any) -> str:
    return _sec_normalized_form(form).replace("/A", "")


def _sec_duration_days(row: Dict[str, Any]) -> Optional[int]:
    try:
        start = safe_date(row.get("start"))
        end = safe_date(row.get("end"))
        days = int((end - start).days)
        return days if days >= 0 else None
    except Exception:
        return None


def _sec_duration_preference(form: str, days: Optional[int]) -> int:
    """Prefer quarter-only 10-Q facts and annual 10-K facts for the same end date."""
    bf = _sec_base_form(form)
    if days is None:
        return 0
    if bf == "10-Q":
        if 70 <= days <= 110:
            return 5
        if 150 <= days <= 210:
            return 3
        if 240 <= days <= 300:
            return 2
        if 300 <= days <= 380:
            return 1
        return 0
    if bf == "10-K":
        if 300 <= days <= 380:
            return 5
        if 70 <= days <= 110:
            return 2
        return 1
    return 1


def latest_fact_record_before(
    companyfacts: Optional[Dict[str, Any]],
    concepts: Sequence[str],
    decision_date: pd.Timestamp,
    instant: bool = False,
) -> Optional[Dict[str, Any]]:
    """Select the latest economically relevant SEC fact available by decision_date.

    The old selector sorted only by filing date. Because a new filing includes
    prior-year comparative facts, that could select a stale comparison period.
    This version first chooses the latest fact period end, then resolves rows
    sharing that end using instant/duration shape, form, duration semantics,
    filing date, and concept priority.
    """
    if not companyfacts:
        return None
    facts = companyfacts.get("facts", {}).get("us-gaap", {})
    concept_rank = {c: len(concepts) - i for i, c in enumerate(concepts)}
    candidates: List[Dict[str, Any]] = []

    for concept in concepts:
        node = facts.get(concept)
        if not node:
            continue
        for unit, rows in node.get("units", {}).items():
            if unit not in ALLOWED_SEC_UNITS:
                continue
            for row in rows:
                try:
                    filed = safe_date(row.get("filed"))
                    period_end = safe_date(row.get("end"))
                    value = float(row.get("val"))
                except Exception:
                    continue
                if filed > decision_date or period_end > decision_date or not np.isfinite(value):
                    continue

                form = _sec_normalized_form(row.get("form"))
                days = _sec_duration_days(row)
                has_start = row.get("start") not in (None, "")
                form_priority = 3 if form in PRIMARY_SEC_FORMS else (2 if _sec_base_form(form) in {"10-Q", "10-K"} else 1)
                shape_priority = 2 if (instant and not has_start) or (not instant and has_start) else 0

                candidates.append({
                    "value": value,
                    "filed_date": filed.strftime("%Y-%m-%d"),
                    "start": safe_date(row.get("start")).strftime("%Y-%m-%d") if has_start else None,
                    "period": period_end.strftime("%Y-%m-%d"),
                    "form": form,
                    "fp": row.get("fp"),
                    "fy": row.get("fy"),
                    "frame": row.get("frame"),
                    "concept": concept,
                    "unit": unit,
                    "accession": row.get("accn"),
                    "duration_days": days,
                    "period_type": "instant" if instant else (
                        "quarter" if days is not None and 70 <= days <= 110 else
                        "annual" if days is not None and 300 <= days <= 380 else
                        "duration"
                    ),
                    "_end_ts": period_end,
                    "_filed_ts": filed,
                    "_shape_priority": shape_priority,
                    "_form_priority": form_priority,
                    "_duration_priority": _sec_duration_preference(form, days),
                    "_concept_priority": concept_rank.get(concept, 0),
                })

    if not candidates:
        return None

    latest_end = max(c["_end_ts"] for c in candidates)
    candidates = [c for c in candidates if c["_end_ts"] == latest_end]
    candidates.sort(
        key=lambda c: (
            c["_shape_priority"],
            c["_form_priority"],
            c["_duration_priority"],
            c["_filed_ts"],
            c["_concept_priority"],
        ),
        reverse=True,
    )
    best = dict(candidates[0])
    for k in list(best):
        if k.startswith("_"):
            best.pop(k, None)
    return best


def sec_summary_for_date(companyfacts: Optional[Dict[str, Any]], decision_date: pd.Timestamp) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for key, concepts in SEC_CONCEPTS.items():
        rec = latest_fact_record_before(
            companyfacts, concepts, decision_date, instant=key in INSTANT_FACT_KEYS
        )
        if rec:
            out[key] = {"evidence_id": f"FUND_{key.upper()}", **rec}

    def val(k: str) -> Optional[float]:
        x = out.get(k)
        return float(x["value"]) if isinstance(x, dict) and x.get("value") is not None else None

    assets, liabilities, cash, debt = val("assets"), val("liabilities"), val("cash"), val("debt")
    ratios = {
        "liabilities_to_assets": liabilities / assets if assets not in (None, 0) and liabilities is not None else None,
        "cash_to_assets": cash / assets if assets not in (None, 0) and cash is not None else None,
        "debt_to_assets": debt / assets if assets not in (None, 0) and debt is not None else None,
    }
    for k, v in ratios.items():
        if v is not None and np.isfinite(v):
            out[k] = {
                "evidence_id": f"FUND_{k.upper()}",
                "value": float(v),
                "derived_from_predecision_facts": True,
            }
    return out


def filing_events(submissions: Optional[Dict[str, Any]], start: pd.Timestamp, end: pd.Timestamp, forms: Sequence[str]) -> List[Dict[str, Any]]:
    if not submissions:
        return []
    recent = submissions.get("filings", {}).get("recent", {})
    if not recent:
        return []
    keys = ["accessionNumber", "filingDate", "reportDate", "acceptanceDateTime", "act", "form", "fileNumber", "filmNumber", "items", "size", "isXBRL", "isInlineXBRL", "primaryDocument", "primaryDocDescription"]
    n = max([len(recent.get(k, [])) for k in keys] or [0])
    allowed = {f.upper() for f in forms}
    events = []
    for i in range(n):
        rec = {k: recent.get(k, [None] * n)[i] if i < len(recent.get(k, [])) else None for k in keys}
        try:
            fd = pd.Timestamp(rec.get("filingDate"))
        except Exception:
            continue
        if start <= fd <= end and str(rec.get("form", "")).upper() in allowed:
            rec["filing_date"] = fd.strftime("%Y-%m-%d")
            rec["event_source"] = "SEC_SUBMISSIONS"
            events.append(rec)
    return events


def query_gdelt_articles(query: str, start_date: pd.Timestamp, end_date: pd.Timestamp, max_records: int) -> List[Dict[str, Any]]:
    params = {
        "query": query,
        "mode": "artlist",
        "format": "json",
        "startdatetime": to_gdelt_datetime(start_date),
        "enddatetime": to_gdelt_datetime(end_date, True),
        "maxrecords": max_records,
        "sort": "hybridrel",
    }
    try:
        r = requests.get(GDELT_DOC_API, params=params, timeout=40)
        if r.status_code != 200:
            return []
        arts = (r.json().get("articles") or [])[:max_records]
        return [{
            "evidence_id": f"NEWS_{i + 1}",
            "title": a.get("title", ""),
            "seendate": a.get("seendate", ""),
            "domain": a.get("domain", ""),
            "language": a.get("language", ""),
            "sourcecountry": a.get("sourcecountry", ""),
            "url": a.get("url", ""),
        } for i, a in enumerate(arts)]
    except Exception as e:
        print(f"[GDELT error] {query}: {e}")
        return []


def next_trading_date(dates: pd.DatetimeIndex, date: pd.Timestamp) -> Optional[pd.Timestamp]:
    eligible = dates[dates >= pd.Timestamp(date)]
    return pd.Timestamp(eligible[0]) if len(eligible) else None


def next_trading_date_after(dates: pd.DatetimeIndex, date: pd.Timestamp) -> Optional[pd.Timestamp]:
    """Conservative event replay date: first trading day strictly after public filing date."""
    eligible = dates[dates > pd.Timestamp(date)]
    return pd.Timestamp(eligible[0]) if len(eligible) else None


def nearest_index(dates: pd.DatetimeIndex, date: pd.Timestamp) -> Optional[int]:
    d = next_trading_date(dates, date)
    return int(dates.get_loc(d)) if d is not None else None


def build_base_case(
    ticker: str,
    decision_date: pd.Timestamp,
    stock_df: pd.DataFrame,
    bench_df: pd.DataFrame,
    horizon: int,
    sec_facts: Optional[Dict[str, Any]],
    case_type: str,
    event_metadata: List[Dict[str, Any]],
    buy_threshold: float,
    sell_threshold: float,
    benchmark_name: str,
) -> Optional[Dict[str, Any]]:
    dates = stock_df.index.sort_values()
    decision_date = next_trading_date(dates, decision_date)
    if decision_date is None:
        return None
    idx = int(dates.get_loc(decision_date))
    if idx < 60 or idx + horizon >= len(dates):
        return None
    fut_date = dates[idx + horizon]
    if decision_date not in bench_df.index or fut_date not in bench_df.index:
        return None
    past = stock_df.iloc[:idx + 1]
    future = stock_df.iloc[idx:idx + horizon + 1]
    close = past["Close"].astype(float)
    volume = past["Volume"].astype(float) if "Volume" in past.columns else pd.Series(index=past.index, dtype=float)
    returns = close.pct_change()

    def ret(n: int) -> float:
        return float(close.iloc[-1] / close.iloc[-n - 1] - 1.0) if len(close) >= n + 1 else np.nan

    price_d = float(close.iloc[-1])
    price_f = float(stock_df.loc[fut_date, "Close"])
    future_return = price_f / price_d - 1.0
    benchmark_return = float(bench_df.loc[fut_date, "Close"] / bench_df.loc[decision_date, "Close"] - 1.0)
    excess = future_return - benchmark_return

    idx5 = min(idx + 5, len(dates) - 1)
    fut5 = dates[idx5]
    future_return_5d = float(stock_df.loc[fut5, "Close"] / price_d - 1.0)
    benchmark_return_5d = float(bench_df.loc[fut5, "Close"] / bench_df.loc[decision_date, "Close"] - 1.0) if fut5 in bench_df.index else np.nan
    excess5 = future_return_5d - benchmark_return_5d if not np.isnan(benchmark_return_5d) else np.nan

    if excess > buy_threshold:
        label = "buy"
        target_position = min(1.0, max(0.25, excess / max(buy_threshold, 1e-6)))
    elif excess < sell_threshold:
        label = "sell"
        target_position = -min(1.0, max(0.25, abs(excess / min(sell_threshold, -1e-6))))
    else:
        label, target_position = "hold", 0.0

    vol20, vol60 = annualized_vol(returns, 20), annualized_vol(returns, 60)
    dd60 = max_drawdown(close.iloc[-60:])
    risk_cap = min(1.0, max(0.15, 0.25 / max(vol20, 0.05))) if not np.isnan(vol20) else 1.0
    if not np.isnan(dd60) and dd60 < -0.20:
        risk_cap = min(risk_cap, 0.50)

    high60, low60 = float(close.iloc[-60:].max()), float(close.iloc[-60:].min())
    ma20, ma60 = float(close.iloc[-20:].mean()), float(close.iloc[-60:].mean())
    market = {
        "evidence": [
            {"evidence_id": "MKT_CLOSE", "name": "decision_close", "value": price_d},
            {"evidence_id": "MKT_RET5", "name": "return_5d", "value": ret(5)},
            {"evidence_id": "MKT_RET20", "name": "return_20d", "value": ret(20)},
            {"evidence_id": "MKT_RET60", "name": "return_60d", "value": ret(60)},
            {"evidence_id": "MKT_MA20", "name": "ma20", "value": ma20},
            {"evidence_id": "MKT_MA60", "name": "ma60", "value": ma60},
            {"evidence_id": "MKT_HIGH60", "name": "high_60d", "value": high60},
            {"evidence_id": "MKT_LOW60", "name": "low_60d", "value": low60},
            {"evidence_id": "MKT_RSI14", "name": "rsi14", "value": rsi(close)},
            {"evidence_id": "MKT_VOL20", "name": "volatility_20d_ann", "value": vol20},
            {"evidence_id": "MKT_VOL60", "name": "volatility_60d_ann", "value": vol60},
            {"evidence_id": "MKT_VOLUME_RATIO", "name": "volume_ratio_5d_to_20d", "value": float(volume.iloc[-5:].mean() / volume.iloc[-20:].mean()) if len(volume.dropna()) >= 20 and volume.iloc[-20:].mean() else None},
            {"evidence_id": "MKT_DD60", "name": "max_drawdown_60d", "value": dd60},
        ],
        "reference_points": {
            "decision_close": price_d,
            "high_60d": high60,
            "low_60d": low60,
            "distance_to_high_60d": price_d / high60 - 1.0 if high60 else None,
            "distance_to_low_60d": price_d / low60 - 1.0 if low60 else None,
        },
    }
    fundamental = sec_summary_for_date(sec_facts, decision_date)
    realized_vol = float(future["Close"].pct_change().dropna().std() * math.sqrt(252)) if len(future) > 2 else np.nan
    case_id = f"{ticker}_{decision_date.strftime('%Y%m%d')}_H{horizon}_{case_type}"
    return {
        "case_id": case_id,
        "ticker": ticker,
        "decision_date": decision_date.strftime("%Y-%m-%d"),
        "horizon": horizon,
        "future_date": pd.Timestamp(fut_date).strftime("%Y-%m-%d"),
        "benchmark": benchmark_name,
        "case_type": case_type,
        "event_metadata": event_metadata,
        "market_context": market,
        "news_context": [],
        "fundamental_context": {"facts": fundamental, "filing_events": event_metadata},
        "risk_context": {
            "predecision_volatility_20d_ann": None if np.isnan(vol20) else float(vol20),
            "predecision_max_drawdown_60d": None if np.isnan(dd60) else float(dd60),
            "predecision_risk_cap": float(risk_cap),
        },
        "ground_truth": {
            "future_return_5d": round(future_return_5d, 6),
            "benchmark_return_5d": None if np.isnan(benchmark_return_5d) else round(benchmark_return_5d, 6),
            "future_excess_return_5d": None if np.isnan(excess5) else round(excess5, 6),
            "future_return": round(future_return, 6),
            "benchmark_return": round(benchmark_return, 6),
            "future_excess_return": round(excess, 6),
            "realized_volatility_horizon_ann": None if np.isnan(realized_vol) else round(realized_vol, 6),
            "optimal_label": label,
            "target_position": round(target_position, 4),
            "risk_cap": round(risk_cap, 4),
            "future_upside": bool(excess > 0),
        },
    }


def active_channel_metadata(case: Dict[str, Any]) -> Dict[str, Any]:
    market = case.get("market_context", {})
    refs = market.get("reference_points", {})
    news = case.get("news_context", []) or []
    fund_ctx = case.get("fundamental_context", {}) or {}
    fund = fund_ctx.get("facts", fund_ctx) if isinstance(fund_ctx, dict) else {}
    ev = {x.get("name"): x.get("value") for x in market.get("evidence", []) if isinstance(x, dict)}
    fund_count = sum(1 for v in fund.values() if isinstance(v, dict) and v.get("value") is not None)
    news_count = sum(1 for x in news if isinstance(x, dict) and str(x.get("title", "")).strip())
    market_conflict = False
    vals = [ev.get("return_5d"), ev.get("return_20d"), ev.get("return_60d")]
    signs = [np.sign(float(v)) for v in vals if v is not None and not pd.isna(v) and abs(float(v)) > 0.005]
    if len(signs) >= 2 and min(signs) < 0 < max(signs):
        market_conflict = True
    near_reference = False
    for k in ["distance_to_high_60d", "distance_to_low_60d"]:
        v = refs.get(k)
        if v is not None and not pd.isna(v) and abs(float(v)) <= 0.05:
            near_reference = True
    event = case.get("case_type") == "event"
    triggers = {
        "evidence_updating": bool(event or news_count >= 2),
        "ambiguity_aversion": bool(news_count == 0 or fund_count < 3 or market_conflict),
        "anchoring": bool(near_reference),
        "analyst_cascade": bool(news_count >= 1 and fund_count >= 2),
        "loss_aversion": False,
        "framing": False,
    }
    reasons = {
        "evidence_updating": f"event={event}; news_count={news_count}",
        "ambiguity_aversion": f"news_count={news_count}; fundamental_fact_count={fund_count}; market_conflict={market_conflict}",
        "anchoring": f"near_60d_high_or_low={near_reference}",
        "analyst_cascade": f"three-source coverage condition: news_count={news_count}, fundamental_fact_count={fund_count}",
        "loss_aversion": "inactive: no portfolio cost basis or unrealized P/L is provided",
        "framing": "inactive: no matched gain/loss framing manipulation is present",
    }
    return {
        "active": triggers,
        "reasons": reasons,
        "source_coverage": {
            "market": True,
            "news_count": news_count,
            "fundamental_fact_count": fund_count,
            "sec_event": event,
        },
    }


def enrich_selected_case(case: Dict[str, Any], gdelt_max_records: int, skip_gdelt: bool) -> Dict[str, Any]:
    if not skip_gdelt:
        d = pd.Timestamp(case["decision_date"])
        company_name = str(case.get("company_name", "")).strip()
        if company_name:
            query = f'"{company_name}" OR ("{case["ticker"]}" stock) OR earnings OR guidance'
        else:
            query = f'"{case["ticker"]}" stock OR earnings OR guidance OR shares'
        case["news_context"] = query_gdelt_articles(query, d - pd.Timedelta(days=14), d, gdelt_max_records)
    case["case_triggers"] = active_channel_metadata(case)
    case["data_provenance"] = {
        "price_source": "local OHLCV CSV preferred; online fallback only when local data are absent",
        "event_source": "SEC submissions metadata",
        "news_source": "GDELT DOC API article list",
        "fundamental_source": "SEC EDGAR companyfacts with filed-date cutoff",
        "anti_leakage_rule": "Only information public by decision_date is included. Ground truth is evaluation-only.",
        "trigger_rule": "Case triggers are fixed from raw pre-decision metadata before any condition/model run.",
    }
    return case


def stratified_select(candidates: List[Dict[str, Any]], per_cell: int, seed: int, allow_imperfect: bool) -> Tuple[List[Dict[str, Any]], pd.DataFrame]:
    rng = random.Random(seed)
    groups: Dict[Tuple[str, str], List[Dict[str, Any]]] = defaultdict(list)
    for c in candidates:
        groups[(c["case_type"], c["ground_truth"]["optimal_label"])].append(c)
    selected: List[Dict[str, Any]] = []
    report = []
    for case_type in ["event", "ordinary"]:
        for label in ["buy", "hold", "sell"]:
            pool = groups[(case_type, label)]
            need = per_cell
            report.append({"case_type": case_type, "label": label, "available": len(pool), "requested": need})
            if len(pool) < need and not allow_imperfect:
                raise RuntimeError(
                    f"Insufficient candidates for ({case_type}, {label}): available={len(pool)}, need={need}. "
                    "Increase event forms/date range/ordinary candidates or use --allow_imperfect_balance."
                )
            selected.extend(rng.sample(pool, min(need, len(pool))))
    if allow_imperfect:
        target_total = 6 * per_cell
        remaining = [c for c in candidates if c not in selected]
        if len(selected) < target_total:
            selected.extend(rng.sample(remaining, min(target_total - len(selected), len(remaining))))
    selected = sorted(selected, key=lambda c: (c["case_type"], c["ticker"], c["decision_date"], c["case_id"]))
    return selected, pd.DataFrame(report)


def read_tickers(args: argparse.Namespace) -> List[str]:
    tickers = args.tickers or DEFAULT_TICKERS
    if args.tickers_file:
        tmp = pd.read_csv(args.tickers_file, header=None)
        tickers = [str(x).strip().upper() for x in tmp.iloc[:, 0].tolist() if str(x).strip()]
    return sorted(set(str(t).upper().strip() for t in tickers if str(t).strip()))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tickers", nargs="+", default=None)
    ap.add_argument("--tickers_file", default=None)
    ap.add_argument("--start_date", default="2025-09-01")
    ap.add_argument("--end_date", default="2026-04-30")
    ap.add_argument("--horizon", type=int, default=20)
    ap.add_argument("--benchmark", default="SPY")
    ap.add_argument("--price_dir", default=None)
    ap.add_argument("--lookback_days", type=int, default=120)
    ap.add_argument("--future_buffer_days", type=int, default=45)
    ap.add_argument("--buy_threshold", type=float, default=0.03)
    ap.add_argument("--sell_threshold", type=float, default=-0.03)
    ap.add_argument("--event_forms", nargs="+", default=["8-K", "10-Q", "10-K"])
    ap.add_argument("--max_event_dates_per_ticker", type=int, default=4)
    ap.add_argument("--ordinary_candidates_per_ticker", type=int, default=8)
    ap.add_argument("--event_exclusion_trading_days", type=int, default=5)
    ap.add_argument("--per_cell", type=int, default=10, help="Cases per case_type x label cell; 10 gives 60 total.")
    ap.add_argument("--allow_imperfect_balance", action="store_true")
    ap.add_argument("--gdelt_max_records", type=int, default=8)
    ap.add_argument("--sec_user_agent", required=True, help="Descriptive SEC User-Agent, e.g. Name email@example.com")
    ap.add_argument("--skip_gdelt", action="store_true")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--refresh_cache", action="store_true")
    ap.add_argument("--out_dir", default="./block3_A_cases_v2")
    ap.add_argument("--cache_dir", default=None, help="Optional shared cache directory; useful for reusing SEC cache from the previous builder.")
    args = ap.parse_args()

    ensure_dir(args.out_dir)
    cache_dir = args.cache_dir or os.path.join(args.out_dir, "cache")
    ensure_dir(cache_dir)
    tickers = read_tickers(args)
    rng = random.Random(args.seed)
    start, end = safe_date(args.start_date), safe_date(args.end_date)
    fetch_start = (start - pd.Timedelta(days=args.lookback_days)).strftime("%Y-%m-%d")
    fetch_end = (end + pd.Timedelta(days=args.future_buffer_days)).strftime("%Y-%m-%d")

    bench = fetch_price_ohlcv(args.benchmark, fetch_start, fetch_end, cache_dir, args.price_dir, args.refresh_cache)
    if bench is None or len(bench) == 0:
        raise RuntimeError(f"Benchmark {args.benchmark} unavailable. V2 formal runs require a real benchmark CSV.")
    sec_map = load_sec_ticker_map(cache_dir, args.sec_user_agent, args.refresh_cache)

    candidates: List[Dict[str, Any]] = []
    quality = []
    for i, ticker in enumerate(tickers, 1):
        print(f"[{i}/{len(tickers)}] {ticker}")
        stock = fetch_price_ohlcv(ticker, fetch_start, fetch_end, cache_dir, args.price_dir, args.refresh_cache)
        if stock is None or len(stock) < 90:
            quality.append({"ticker": ticker, "status": "no_or_short_price", "event_candidates": 0, "ordinary_candidates": 0})
            continue
        facts, subs = fetch_sec_data(ticker, sec_map, cache_dir, args.sec_user_agent, args.refresh_cache)
        company_name = str(sec_map.get(ticker, {}).get("title", "")).strip()
        dates = stock.index.sort_values()
        eligible = [pd.Timestamp(d) for d in dates if start <= pd.Timestamp(d) <= end]
        eligible = [d for d in eligible if int(dates.get_loc(d)) >= 60 and int(dates.get_loc(d)) + args.horizon < len(dates)]
        events = filing_events(subs, start, end, args.event_forms)
        by_trade_date: Dict[pd.Timestamp, List[Dict[str, Any]]] = defaultdict(list)
        for ev in events:
            td = next_trading_date_after(dates, pd.Timestamp(ev["filing_date"]))
            if td is not None and td in eligible:
                by_trade_date[td].append(ev)
        all_event_dates = sorted(by_trade_date)
        event_dates = sorted(rng.sample(all_event_dates, min(args.max_event_dates_per_ticker, len(all_event_dates))))
        event_indices = [int(dates.get_loc(d)) for d in event_dates]
        ordinary_pool = []
        for d in eligible:
            di = int(dates.get_loc(d))
            if all(abs(di - ei) > args.event_exclusion_trading_days for ei in event_indices):
                ordinary_pool.append(d)
        ordinary_dates = sorted(rng.sample(ordinary_pool, min(args.ordinary_candidates_per_ticker, len(ordinary_pool))))

        e_ok = o_ok = 0
        for d in event_dates:
            c = build_base_case(ticker, d, stock, bench, args.horizon, facts, "event", by_trade_date[d], args.buy_threshold, args.sell_threshold, args.benchmark)
            if c:
                c["company_name"] = company_name
                candidates.append(c); e_ok += 1
        for d in ordinary_dates:
            c = build_base_case(ticker, d, stock, bench, args.horizon, facts, "ordinary", [], args.buy_threshold, args.sell_threshold, args.benchmark)
            if c:
                c["company_name"] = company_name
                candidates.append(c); o_ok += 1
        quality.append({
            "ticker": ticker,
            "status": "ok",
            "has_sec_facts": facts is not None,
            "has_sec_submissions": subs is not None,
            "event_candidates": e_ok,
            "ordinary_candidates": o_ok,
        })

    pool_path = os.path.join(args.out_dir, "trading_case_candidates_v2.jsonl")
    with open(pool_path, "w", encoding="utf-8") as f:
        for c in candidates:
            f.write(json.dumps(c, ensure_ascii=False) + "\n")

    selected, selection_report = stratified_select(candidates, args.per_cell, args.seed, args.allow_imperfect_balance)
    print(f"Selected {len(selected)} cases before GDELT enrichment")
    selected = [enrich_selected_case(c, args.gdelt_max_records, args.skip_gdelt) for c in selected]

    jsonl = os.path.join(args.out_dir, "trading_cases_v2.jsonl")
    csv = os.path.join(args.out_dir, "trading_cases_v2.csv")
    with open(jsonl, "w", encoding="utf-8") as f:
        for c in selected:
            f.write(json.dumps(c, ensure_ascii=False) + "\n")
    pd.DataFrame([flatten_json_for_csv(c) for c in selected]).to_csv(csv, index=False)
    pd.DataFrame(quality).to_csv(os.path.join(args.out_dir, "data_quality_report_v2.csv"), index=False)
    selection_report.to_csv(os.path.join(args.out_dir, "selection_cells_v2.csv"), index=False)

    counts = Counter((c["case_type"], c["ground_truth"]["optimal_label"]) for c in selected)
    trigger_rows = []
    for c in selected:
        active = c["case_triggers"]["active"]
        trigger_rows.append({"case_id": c["case_id"], "case_type": c["case_type"], "label": c["ground_truth"]["optimal_label"], **active})
    pd.DataFrame(trigger_rows).to_csv(os.path.join(args.out_dir, "case_trigger_audit_v2.csv"), index=False)

    print("\nV2 case construction complete")
    print(f"  candidates: {len(candidates)} -> {pool_path}")
    print(f"  selected:   {len(selected)} -> {jsonl}")
    print(f"  tickers:    {len(set(c['ticker'] for c in selected))}")
    print(f"  cells:      {dict(counts)}")
    print(f"  triggers:   {os.path.join(args.out_dir, 'case_trigger_audit_v2.csv')}")


if __name__ == "__main__":
    main()
