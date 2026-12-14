"""Data access for Keel. Every outside call goes through here.

Most data comes from OpenBB's Open Data Platform (`from openbb import obb`):
  * prices, quotes, fundamentals, news, company and economic calendars -> yfinance extension
  * US Treasury curve -> Federal Reserve (H.15), no key needed
  * EUR AAA curve -> ECB, no key needed
  * CPI -> OECD, no key needed
Two gaps are filled directly:
  * JGB curve -> Japan Ministry of Finance CSV (not in OpenBB)
  * option implied vols -> the yfinance library that OpenBB's yfinance extension ships with

Results are cached in memory (Render's free instance sleeps; the first call after
waking is slow, later ones are instant).
"""

from __future__ import annotations

import io
import logging
import math
import threading
from collections import OrderedDict
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import date, datetime, timedelta
from functools import wraps

import httpx
import numpy as np
import pandas as pd

from .analytics import fix_splits, fx_close_fix, to_percent

log = logging.getLogger("keel.data")

_obb = None


def obb():
    """Import OpenBB lazily so tests and cold start stay fast."""
    global _obb
    if _obb is None:
        from openbb import obb as _o  # noqa: PLC0415

        _obb = _o
        try:
            _o.user.preferences.output_type = "OBBject"
        except Exception:  # pragma: no cover
            pass
    return _obb


# --------------------------------------------------------------------------- #
# Cache
# --------------------------------------------------------------------------- #

# Bounded LRU: Render's free instance has 512 MB, and long price histories add up, so evict the least
# recently used entries once the cache passes either limit.
_cache: "OrderedDict" = OrderedDict()
_sizes: dict = {}
_lock = threading.Lock()
CACHE_MAX_ITEMS = 300
CACHE_MAX_BYTES = 120 * 1024 * 1024


def _nbytes(v) -> int:
    try:
        if isinstance(v, pd.DataFrame):
            return int(v.memory_usage(index=True, deep=False).sum())
        if isinstance(v, pd.Series):
            return int(v.memory_usage(index=True, deep=False))
        if isinstance(v, dict):
            return sum(_nbytes(x) for x in v.values()) + 64 * len(v)
        if isinstance(v, (list, tuple)):
            return sum(_nbytes(x) for x in v[:50]) * max(1, len(v) // 50) + 64
    except Exception:  # noqa: BLE001
        pass
    return 256


def _put(key, now, val):
    _cache[key] = (now, val)
    _cache.move_to_end(key)
    _sizes[key] = _nbytes(val)
    while _cache and (len(_cache) > CACHE_MAX_ITEMS or sum(_sizes.values()) > CACHE_MAX_BYTES):
        old, _ = _cache.popitem(last=False)
        _sizes.pop(old, None)


def _has_data(v) -> bool:
    if v is None:
        return False
    if isinstance(v, (pd.Series, pd.DataFrame)):
        return not v.empty
    if isinstance(v, dict):
        return any(_has_data(x) if isinstance(x, (dict, list)) else x is not None for x in v.values())
    if isinstance(v, (list, tuple)):
        return len(v) > 0
    return True


def cached(ttl: int):
    def deco(fn):
        @wraps(fn)
        def wrapper(*args, **kwargs):
            key = (fn.__name__, args, tuple(sorted(kwargs.items())))
            now = time.time()
            with _lock:
                hit = _cache.get(key)
                if hit and now - hit[0] < ttl:
                    _cache.move_to_end(key)
                    return hit[1]
            val = fn(*args, **kwargs)
            if _has_data(val):  # never cache an empty answer (e.g. Yahoo throttling)
                with _lock:
                    _put(key, now, val)
            return val

        wrapper.cache_clear = lambda: (_cache.clear(), _sizes.clear())  # type: ignore[attr-defined]
        return wrapper

    return deco


def _df(result) -> pd.DataFrame:
    """OBBject -> flat DataFrame with a 'date' column when there is one."""
    if result is None:
        return pd.DataFrame()
    if isinstance(result, pd.DataFrame):
        df = result
    elif hasattr(result, "to_dataframe"):
        df = result.to_dataframe()
    elif hasattr(result, "results"):
        df = pd.DataFrame([r.model_dump() if hasattr(r, "model_dump") else r for r in result.results])
    else:
        df = pd.DataFrame(result)
    if df.index.name in ("date", "Date") or isinstance(df.index, pd.DatetimeIndex):
        df = df.reset_index().rename(columns={"index": "date", "Date": "date"})
    return df


def _pool(fn, items, workers: int = 6) -> dict:
    out = {}
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = {it: ex.submit(fn, it) for it in items}
        for it, f in futs.items():
            try:
                out[it] = f.result()
            except Exception as e:  # noqa: BLE001
                log.warning("fetch %s failed: %s", it, e)
                out[it] = None
    return out


# --------------------------------------------------------------------------- #
# Prices
# --------------------------------------------------------------------------- #


@cached(ttl=900)
def closes(symbol: str, years: float = 3, dividends: bool = False) -> pd.Series:
    """Daily closes for any Yahoo symbol (stocks 7974.T, FX USDJPY=X, indices ^N225).
    `dividends=True` also adjusts for distributions: a total-return series for funds and stocks."""
    start = (date.today() - timedelta(days=int(365.25 * years) + 7)).isoformat()
    kw = {"adjustment": "splits_and_dividends"} if dividends else {}
    res = obb().yfinance.equity.price.historical(symbol=symbol, start_date=start, **kw)
    df = _df(res)
    if df.empty or "close" not in df:
        raise ValueError(f"no prices for {symbol}")
    if symbol.endswith("=X") and {"open", "high", "low"} <= set(df.columns):
        # Yahoo's daily FX close is stale (see analytics.fx_close_fix): rebuild it from the next open
        f = pd.DataFrame({k: pd.to_numeric(df[k], errors="coerce").values for k in ("open", "high", "low", "close")},
                         index=pd.to_datetime(df["date"]).values)
        f = fx_close_fix(f[~f.index.duplicated(keep="last")].sort_index().dropna())
        s = f["close"].copy()
    else:
        s = pd.Series(pd.to_numeric(df["close"], errors="coerce").values, index=pd.to_datetime(df["date"]))
    s = s[~s.index.duplicated(keep="last")].sort_index().dropna()
    s.name = symbol
    if "=" not in symbol and not symbol.startswith("^"):
        s = fix_splits(s)
    return s


@cached(ttl=900)
def ohlc(symbol: str, years: float = 3) -> pd.DataFrame:
    """Daily open/high/low/close/volume for any Yahoo symbol (split-adjusted, not dividend-adjusted)."""
    start = (date.today() - timedelta(days=int(365.25 * years) + 7)).isoformat()
    df = _df(obb().yfinance.equity.price.historical(symbol=symbol, start_date=start))
    if df.empty or "close" not in df:
        raise ValueError(f"no prices for {symbol}")
    # .values: the frame has a plain row index, so assigning Series would align on it and give all-NaN
    out = pd.DataFrame({k: pd.to_numeric(df[k], errors="coerce").values for k in ("open", "high", "low", "close")
                        if k in df}, index=pd.to_datetime(df["date"]).values)
    out["volume"] = pd.to_numeric(df["volume"], errors="coerce").values if "volume" in df else np.nan
    for k in ("open", "high", "low"):
        if k not in out:
            out[k] = out["close"]
    out = out[~out.index.duplicated(keep="last")].sort_index().dropna(subset=["close"])
    # bad prints: a high below the close or a low above it
    out["high"] = out[["high", "close", "open"]].max(axis=1)
    out["low"] = out[["low", "close", "open"]].min(axis=1)
    if symbol.endswith("=X"):
        out = fx_close_fix(out)
    return out[["open", "high", "low", "close", "volume"]]


def resample_ohlc(df: pd.DataFrame, interval: str) -> pd.DataFrame:
    """Daily bars -> week (Friday) or month-end bars."""
    if interval == "D":
        return df
    rule = "W-FRI" if interval == "W" else "ME"
    agg = df.resample(rule).agg({"open": "first", "high": "max", "low": "min", "close": "last", "volume": "sum"})
    return agg.dropna(subset=["close"])


YEAR_BUCKETS = (3, 5, 10, 17, 26)


def year_bucket(years: float) -> float:
    """Round a look-back up to a few fixed lengths, so pages asking for slightly different start dates
    share one cached download (the routes trim to the start date they were given)."""
    for b in YEAR_BUCKETS:
        if years <= b:
            return float(b)
    return float(math.ceil(years))


def many_closes(symbols: list[str], years: float = 3, dividends: bool = False) -> dict[str, pd.Series]:
    got = _pool(lambda s: closes(s, years, dividends), symbols, workers=3)
    return {k: v for k, v in got.items() if v is not None and len(v) > 0}


@cached(ttl=6 * 3600)
def monthly_closes(symbols: tuple[str, ...], years: float = 22, dividends: bool = False) -> dict[str, pd.Series]:
    """Month-end closes for many symbols in ONE Yahoo request (avoids rate limits).
    `dividends=True` adjusts for distributions too, i.e. a total-return series for funds."""
    start = (date.today() - timedelta(days=int(365.25 * years))).isoformat()
    kw = {"adjustment": "splits_and_dividends"} if dividends else {}
    res = obb().yfinance.equity.price.historical(symbol=",".join(symbols), start_date=start, interval="1M", **kw)
    df = _df(res)
    out: dict[str, pd.Series] = {}
    if df.empty or "close" not in df:
        return out
    if "symbol" not in df:
        df["symbol"] = symbols[0]
    for sym, g in df.groupby("symbol"):
        s = pd.Series(pd.to_numeric(g["close"], errors="coerce").values, index=pd.to_datetime(g["date"]))
        out[str(sym)] = s[~s.index.duplicated(keep="last")].sort_index().dropna()
    return out


@cached(ttl=3600)
def metrics(symbols: tuple[str, ...]) -> dict[str, dict]:
    """Valuation and profile numbers per symbol (yfinance key metrics + quote)."""
    out: dict[str, dict] = {s: {} for s in symbols}
    for attempt in range(2):
        try:
            df = _df(obb().yfinance.equity.fundamental.metrics(symbol=",".join(symbols)))
            for _, row in df.iterrows():
                sym = row.get("symbol")
                if sym in out:
                    out[sym].update({k: _clean(v) for k, v in row.items()})
            break
        except Exception as e:  # noqa: BLE001
            log.warning("metrics failed (attempt %d): %s", attempt + 1, e)
            time.sleep(1.5)
    try:
        q = _df(obb().yfinance.equity.price.quote(symbol=",".join(symbols)))
        for _, row in q.iterrows():
            sym = row.get("symbol")
            if sym in out:
                for k in ("name", "currency", "exchange", "last_price", "prev_close", "year_high", "year_low"):
                    if k in row and row[k] is not None:
                        out[sym].setdefault(k, _clean(row[k]))
    except Exception as e:  # noqa: BLE001
        log.warning("quote failed: %s", e)
    return out


def _clean(v):
    if isinstance(v, (np.floating, float)):
        return None if np.isnan(v) else float(v)
    if isinstance(v, (np.integer,)):
        return int(v)
    if isinstance(v, (pd.Timestamp, datetime, date)):
        return str(v)[:10]
    return v


# --------------------------------------------------------------------------- #
# News and calendars
# --------------------------------------------------------------------------- #


# Friendly search terms for symbols whose ticker feed is usually empty (FX, indices, futures).
NEWS_QUERY = {"USDJPY=X": "yen dollar", "EURJPY=X": "euro yen", "GBPJPY=X": "pound yen", "^N225": "Nikkei",
              "^TNX": "Treasury yields", "^FVX": "Treasury yields", "^GSPC": "S&P 500", "GC=F": "gold price",
              "CL=F": "oil prices", "1306.T": "TOPIX"}


def _norm_news(item: dict, sym: str) -> dict | None:
    """Flatten one yfinance news item (same shape OpenBB's company-news fetcher reads)."""
    c = item.get("content") if isinstance(item, dict) else None
    if not isinstance(c, dict):
        return None
    url = None
    for k in ("clickThroughUrl", "canonicalUrl"):
        v = c.get(k)
        if isinstance(v, dict) and v.get("url"):
            url = v["url"]
            break
    prov = c.get("provider")
    title = c.get("title")
    if not title:
        return None
    return {"title": title, "date": c.get("pubDate") or c.get("displayTime"), "url": url or c.get("previewUrl"),
            "source": prov.get("displayName") if isinstance(prov, dict) else None, "symbol": sym}


@cached(ttl=900)
def news(symbol: str, limit: int = 6, query: str | None = None) -> list[dict]:
    """Ticker news feed (yfinance, as OpenBB's company-news fetcher does); falls back to a keyword
    search on `query`, a known phrase for FX/indices, or the company name."""
    import yfinance as yf  # noqa: PLC0415

    items: list[dict] = []
    try:
        items = [n for n in (_norm_news(x, symbol) for x in (yf.Ticker(symbol).get_news(count=limit) or [])) if n]
    except Exception as e:  # noqa: BLE001
        log.warning("news feed %s failed: %s", symbol, e)
    if not items:
        q = query or NEWS_QUERY.get(symbol)
        if q:
            try:
                df = _df(obb().yfinance.news(query=q, limit=limit, fetch_body=False))
                for _, r in df.head(limit).iterrows():
                    items.append({"title": r.get("title"), "date": _clean(r.get("date")), "source": r.get("author"),
                                  "url": r.get("url"), "symbol": symbol})
            except Exception as e:  # noqa: BLE001
                log.warning("news search %s failed: %s", q, e)
    return items[:limit]


CAL_ALIASES = {
    "US": {"US", "USA", "UNITED STATES"},
    "JP": {"JP", "JPN", "JAPAN"},
    "EU": {"EU", "EZ", "EMU", "EA", "EUR", "EURO AREA", "EUROZONE", "EURO ZONE", "EUROPEAN UNION"},
    "DE": {"DE", "DEU", "GERMANY"},
    "GB": {"GB", "UK", "GBR", "UNITED KINGDOM"},
    "CN": {"CN", "CHN", "CHINA"},
}


def country_key(raw) -> str | None:
    s = str(raw or "").strip().upper()
    for k, al in CAL_ALIASES.items():
        if s in al:
            return k
    return None


@cached(ttl=3600)
def econ_calendar(days: int = 14) -> list[dict]:
    """Economic events for the next `days` (Yahoo returns 12 rows a call unless asked for more)."""
    import yfinance as yf  # noqa: PLC0415

    # Yahoo returns 12 rows unless asked and caps a page at 100; page through the whole range.
    start = date.today()
    end = start + timedelta(days=days)
    cal = yf.Calendars(start=start.isoformat(), end=end.isoformat())
    frames = []
    for off in range(0, 600, 100):
        try:
            df = cal.get_economic_events_calendar(start=start.isoformat(), end=end.isoformat(), limit=100, offset=off, force=True)
        except Exception as e:  # noqa: BLE001
            log.warning("calendar page %d failed: %s", off, e)
            break
        if df is None or df.empty:
            break
        frames.append(df.reset_index())
        if len(df) < 100:
            break
    if not frames:
        return []
    df = pd.concat(frames, ignore_index=True).drop_duplicates()
    rows = []
    for _, r in df.iterrows():
        rows.append({
            "date": _clean(r.get("Event Time")),
            "country": r.get("Region"),
            "event": r.get("Event"),
            "reference_period": r.get("For"),
            "actual": _clean(r.get("Actual")),
            "consensus": _clean(r.get("Expected")),
            "previous": _clean(r.get("Last")),
        })
    rows.sort(key=lambda x: str(x["date"] or ""))
    return rows


@cached(ttl=3600)
def company_events(symbols: tuple[str, ...]) -> list[dict]:
    df = _df(obb().yfinance.company_calendar(symbol=",".join(symbols)))
    rows = []
    for _, r in df.iterrows():
        rows.append(
            {
                "symbol": r.get("symbol"),
                "earnings_date": _clean(r.get("earnings_date")),
                "ex_dividend_date": _clean(r.get("ex_dividend_date")),
            }
        )
    return rows


# --------------------------------------------------------------------------- #
# Curves
# --------------------------------------------------------------------------- #

UST_COLS = {
    "month_1": 1 / 12,
    "month_3": 0.25,
    "month_6": 0.5,
    "year_1": 1,
    "year_2": 2,
    "year_3": 3,
    "year_5": 5,
    "year_7": 7,
    "year_10": 10,
    "year_20": 20,
    "year_30": 30,
}


@cached(ttl=3 * 3600)
def ust_history(years: float = 3) -> pd.DataFrame:
    """Daily Treasury par yields in %, columns as years-to-maturity floats."""
    start = (date.today() - timedelta(days=int(365.25 * years))).isoformat()
    df = _df(obb().federal_reserve.treasury_rates(start_date=start))
    df["date"] = pd.to_datetime(df["date"])
    df = df.set_index("date").sort_index()
    out = pd.DataFrame({yrs: to_percent(df[c]) for c, yrs in UST_COLS.items() if c in df})
    return out.dropna(how="all")


def _maturity_years(m) -> float | None:
    if m is None:
        return None
    s = str(m)
    if "_" in s:
        parts = s.split("_")
        try:
            months = sum(int(parts[i + 1]) * (12 if parts[i] == "year" else 1) for i in range(0, len(parts), 2))
            return months / 12
        except (ValueError, IndexError):
            return None
    try:
        return float(s)
    except ValueError:
        return None


@cached(ttl=3 * 3600)
def ecb_curve(on: str | None = None) -> dict[float, float]:
    """Euro area AAA par-yield curve (proxy for Bunds) in %."""
    kw = {"rating": "aaa", "yield_curve_type": "par_yield"}
    if on:
        kw["date"] = on
    df = _df(obb().ecb.yield_curve(**kw))
    if df.empty:
        return {}
    if "date" in df:
        df = df[df["date"] == df["date"].max()]
    yrs = df["maturity"].map(_maturity_years) if "maturity" in df else None
    if yrs is None and "maturity_years" in df:
        yrs = df["maturity_years"]
    rates = to_percent(df["rate"])
    return {float(y): float(r) for y, r in zip(yrs, rates) if y is not None and pd.notna(r)}


MOF_CURRENT = "https://www.mof.go.jp/english/policy/jgbs/reference/interest_rate/jgbcme.csv"
MOF_ALL = "https://www.mof.go.jp/english/policy/jgbs/reference/interest_rate/historical/jgbcme_all.csv"


def parse_mof_csv(text: str) -> pd.DataFrame:
    """Parse the MOF JGB benchmark CSV into a date-indexed frame, columns = years.

    The file starts with a title line, then a header like
    'Date,1Y,2Y,...,40Y'. Missing points are '-'. Dates are Gregorian
    in the English file (2026/10/1); older files may use era dates (R8.10.1).
    """
    lines = text.splitlines()
    hdr = next(i for i, l in enumerate(lines) if l.lower().startswith("date"))
    df = pd.read_csv(io.StringIO("\n".join(lines[hdr:])), na_values=["-", ""])
    df = df.rename(columns={df.columns[0]: "date"})
    df["date"] = df["date"].map(_parse_jp_date)
    df = df.dropna(subset=["date"]).set_index("date").sort_index()
    cols = {}
    for c in df.columns:
        cs = str(c).strip().upper()
        if cs.endswith("Y"):
            try:
                cols[c] = float(cs[:-1])
            except ValueError:
                pass
    df = df[list(cols)].rename(columns=cols).apply(pd.to_numeric, errors="coerce")
    return df


_ERAS = {"R": 2018, "H": 1988, "S": 1925}


def _parse_jp_date(s) -> pd.Timestamp | None:
    s = str(s).strip()
    if not s:
        return None
    if s[0] in _ERAS and "." in s:
        try:
            y, m, d = s[1:].split(".")
            return pd.Timestamp(_ERAS[s[0]] + int(y), int(m), int(d))
        except ValueError:
            return None
    try:
        return pd.Timestamp(s.replace(".", "/"))
    except (ValueError, TypeError):
        return None


@cached(ttl=6 * 3600)
def jgb_history() -> pd.DataFrame:
    frames = []
    with httpx.Client(timeout=30, headers={"User-Agent": "keel/1.0"}) as c:
        for url in (MOF_ALL, MOF_CURRENT):
            try:
                r = c.get(url)
                r.raise_for_status()
                frames.append(parse_mof_csv(r.content.decode("utf-8", errors="replace")))
            except Exception as e:  # noqa: BLE001
                log.warning("MOF %s failed: %s", url, e)
    if not frames:
        raise ValueError("JGB data unavailable")
    df = pd.concat(frames)
    return df[~df.index.duplicated(keep="last")].sort_index()


# --------------------------------------------------------------------------- #
# Options (implied vol)
# --------------------------------------------------------------------------- #


@cached(ttl=1800)
def implied_vol(symbol: str, target_days: int = 365, rate: float = 0.04, div_yield: float = 0.0) -> dict:
    """ATM implied vol and 90% put skew near target_days, computed from option prices.

    Yahoo's own impliedVolatility field is junk outside US trading hours (it is
    derived from zero bids), so vols are solved here with Black-Scholes from the
    mid-quote when there is a live market, else the last traded price. ATM is the
    median over 95-105% strikes; the next-closest expiries are tried if the nearest
    has too few prices. rate and div_yield are decimals. Coverage is good for US
    names and thin for most Japanese single stocks.
    """
    import yfinance as yf  # noqa: PLC0415

    from .analytics import implied_vol_from_price  # noqa: PLC0415

    t = yf.Ticker(symbol)
    exps = list(t.options or [])
    if not exps:
        return {}
    try:
        spot = float(t.fast_info["last_price"])
    except Exception:  # noqa: BLE001
        return {}
    today = date.today()
    exps = [e for e in exps if (date.fromisoformat(e) - today).days >= 20]
    exps.sort(key=lambda e: abs((date.fromisoformat(e) - today).days - target_days))

    def vols(df: pd.DataFrame, kind: str, tyears: float, lo: float, hi: float) -> list[float]:
        out = []
        for _, r in df[(df["strike"] >= spot * lo) & (df["strike"] <= spot * hi)].iterrows():
            bid, ask, last = r.get("bid") or 0, r.get("ask") or 0, r.get("lastPrice") or 0
            px = (bid + ask) / 2 if bid > 0 and ask > 0 else last
            v = implied_vol_from_price(kind, float(px), spot, float(r["strike"]), tyears, rate, div_yield)
            if v is not None and 0.05 < v < 3:
                out.append(v * 100)
        return out

    for exp in exps[:4]:
        try:
            ch = t.option_chain(exp)
        except Exception:  # noqa: BLE001
            continue
        tyears = (date.fromisoformat(exp) - today).days / 365.0
        near = vols(ch.calls, "call", tyears, 0.95, 1.05) + vols(ch.puts, "put", tyears, 0.95, 1.05)
        if len(near) < 2:
            continue
        atm = float(np.median(near))
        p90 = vols(ch.puts, "put", tyears, 0.87, 0.93)
        put90 = float(np.median(p90)) if p90 else None
        return {
            "expiry": exp,
            "days": (date.fromisoformat(exp) - today).days,
            "atm_iv": atm,
            "put90_iv": put90,
            "skew_90": (put90 - atm) if put90 is not None else None,
        }
    return {}


# --------------------------------------------------------------------------- #
# Macro
# --------------------------------------------------------------------------- #


# OECD SDMX REST v1 accepts several areas joined by '+' in one key (the v2 path returns an
# empty body for that), so a refresh costs two requests: monthly areas and quarterly ones.
OECD_CPI_URL = ("https://sdmx.oecd.org/public/rest/data/OECD.SDD.TPS,DSD_PRICES@DF_PRICES_ALL,1.0/"
                "{areas}.{freq}.N.CPI.IX._T.N._Z?startPeriod={start}&dimensionAtObservation=AllDimensions")
OECD_QUARTERLY = {"AUS", "NZL"}
# Countries that moved to the COICOP 2018 classification publish newer data in a separate dataflow.
OECD_C2018_URL = ("https://sdmx.oecd.org/public/rest/data/OECD.SDD.TPS,DSD_PRICES_COICOP2018@DF_PRICES_C2018_ALL,1.0/"
                  "{areas}.M.N.CPI.IX._T.N._Z?startPeriod={start}&dimensionAtObservation=AllDimensions")
C2018_AREA = {"EA20": "EA"}
OECD_GY_URL = ("https://sdmx.oecd.org/public/rest/data/OECD.SDD.TPS,DSD_PRICES@DF_PRICES_ALL,1.0/"
               "{areas}.M.N.CPI.PA._T.N.GY?startPeriod={start}&dimensionAtObservation=AllDimensions")


def splice(old: pd.Series, new: pd.Series) -> pd.Series:
    """Append `new` after `old` ends, rescaled to match `old` at their last common month."""
    o, n = old.dropna(), new.dropna()
    common = o.index.intersection(n.index)
    if common.empty or n.index[-1] <= o.index[-1]:
        return o
    k = o.loc[common[-1]] / n.loc[common[-1]]
    tail = n[n.index > o.index[-1]] * k
    return pd.concat([o, tail]).sort_index()


def extend_with_yoy(level: pd.Series, yoy: pd.Series) -> pd.Series:
    """Carry a CPI index forward past its last value using year-on-year % changes:
    I(t) = I(t-12) x (1 + yoy(t)/100). Used where the OECD index level stops early (Japan)."""
    lv = level.dropna().copy()
    for t, g in yoy.dropna().sort_index().items():
        if t <= lv.index[-1]:
            continue
        prev = t - pd.offsets.MonthEnd(12)
        if prev not in lv.index:
            break
        lv.loc[t] = lv.loc[prev] * (1 + g / 100)
    return lv.sort_index()


def parse_oecd_cpi_csv(text: str) -> pd.DataFrame:
    """SDMX-CSV from the OECD prices dataflow -> monthly CPI index, one column per ISO3 area.

    Monthly series are preferred; areas that only publish quarterly (Australia,
    New Zealand) are spread to month-ends by carrying each quarter forward.
    """
    df = pd.read_csv(io.StringIO(text))
    df = df[["REF_AREA", "FREQ", "TIME_PERIOD", "OBS_VALUE"]].dropna(subset=["OBS_VALUE"])
    out = {}
    for area, g in df.groupby("REF_AREA"):
        m = g[g["FREQ"] == "M"]
        if not m.empty:
            idx = pd.PeriodIndex(m["TIME_PERIOD"], freq="M").to_timestamp(how="end").normalize()
            out[area] = pd.Series(m["OBS_VALUE"].astype(float).values, index=idx).sort_index()
            continue
        q = g[g["FREQ"] == "Q"]
        if not q.empty:
            idx = pd.PeriodIndex(q["TIME_PERIOD"].str.replace("-Q", "Q"), freq="Q").to_timestamp(how="end").normalize()
            ser = pd.Series(q["OBS_VALUE"].astype(float).values, index=idx).sort_index()
            out[area] = ser.resample("ME").ffill()
    return pd.DataFrame(out).sort_index()


@cached(ttl=24 * 3600)
def _cpi_csv(areas: tuple[str, ...], freq: str, start: str, yoy: bool = False, c2018: bool = False) -> str | None:
    """Raw SDMX-CSV for several areas in one request, cached a day; backs off once on HTTP 429."""
    headers = {"Accept": "application/vnd.sdmx.data+csv; charset=utf-8", "User-Agent": "keel/1.0"}
    tmpl = OECD_C2018_URL if c2018 else OECD_GY_URL if yoy else OECD_CPI_URL
    url = tmpl.format(areas="+".join(areas), freq=freq, start=start)
    with httpx.Client(timeout=60, headers=headers) as c:
        for attempt in range(2):
            r = c.get(url)
            if r.status_code == 429 and attempt == 0:
                time.sleep(min(float(r.headers.get("Retry-After") or 5), 10))
                continue
            break
    if r.status_code == 200 and r.text.strip():
        return r.text
    log.warning("OECD CPI %s (%s): HTTP %s, %d bytes", freq, ",".join(areas), r.status_code, len(r.text))
    if r.status_code == 429:
        raise ValueError("the OECD API rate limit was hit; it resets within the hour")
    return None


def cpi_index(areas: tuple[str, ...], start: str = "2005-01") -> pd.DataFrame:
    """Monthly CPI index levels from the OECD (ISO3 area codes; euro area = EA20).

    Called directly rather than through OpenBB's OECD extension, whose metadata
    loader needs more memory than Render's free tier has. Two requests per day at
    most (the API is rate-limited per IP): monthly areas and quarterly areas.
    """
    monthly = tuple(sorted(a for a in areas if a not in OECD_QUARTERLY))
    quarterly = tuple(sorted(a for a in areas if a in OECD_QUARTERLY))
    frames = []
    for group, freq in ((monthly, "M"), (quarterly, "Q")):
        if not group:
            continue
        t = _cpi_csv(group, freq, start)
        if t:
            frames.append(parse_oecd_cpi_csv(t))
    if not frames:
        raise ValueError("OECD returned no CPI data")
    df = pd.concat(frames, axis=1).sort_index()
    # Monthly index levels that stopped more than 6 months ago: extend with the YoY series.
    cut = pd.Timestamp(date.today()) - pd.DateOffset(months=6)
    lagging = tuple(sorted(a for a in monthly if a in df and df[a].last_valid_index() is not None
                           and df[a].last_valid_index() < cut))
    if lagging:
        try:  # 1) the COICOP 2018 dataflow, spliced on
            t = _cpi_csv(tuple(C2018_AREA.get(a, a) for a in lagging), "M", start, c2018=True)
            if t:
                c18 = parse_oecd_cpi_csv(t)
                for a in lagging:
                    b = C2018_AREA.get(a, a)
                    if b in c18:
                        sp = splice(df[a], c18[b])
                        df = df.reindex(df.index.union(sp.index))
                        df[a] = sp
        except Exception as e:  # noqa: BLE001
            log.warning("OECD COICOP 2018 splice failed: %s", e)
        lagging = tuple(a for a in lagging if df[a].last_valid_index() < cut)
    if lagging:
        try:  # 2) year-on-year rates, chained
            t = _cpi_csv(lagging, "M", start, yoy=True)
            if t:
                gy = parse_oecd_cpi_csv(t)
                for a in lagging:
                    if a in gy:
                        ext = extend_with_yoy(df[a], gy[a])
                        df = df.reindex(df.index.union(ext.index))
                        df[a] = ext
        except Exception as e:  # noqa: BLE001
            log.warning("OECD YoY extension failed: %s", e)
    return df[df.index >= pd.Timestamp(start + "-01")].sort_index()


# --------------------------------------------------------------------------- #
# Short-term (3-month) interest rates, for FX carry
# --------------------------------------------------------------------------- #

# OECD Financial market indicators: IR3TIB = 3-month interbank rate, % p.a., monthly.
# The key layout has varied between dataflow versions, so a few shapes are tried in turn.
OECD_FINMARK_URLS = (
    "https://sdmx.oecd.org/public/rest/data/OECD.SDD.STES,DSD_STES@DF_FINMARK,4.0/"
    "{areas}.M.IR3TIB.PA.....?startPeriod={start}&dimensionAtObservation=AllDimensions",
    "https://sdmx.oecd.org/public/rest/data/OECD.SDD.STES,DSD_STES@DF_FINMARK,/"
    "{areas}.M.IR3TIB.PA.....?startPeriod={start}&dimensionAtObservation=AllDimensions",
    "https://sdmx.oecd.org/public/rest/data/OECD.SDD.STES,DSD_STES@DF_FINMARK,4.0/"
    "{areas}.M.IR3TIB......?startPeriod={start}&dimensionAtObservation=AllDimensions",
)
# Same dataflow, IRLT = long-term (10-year government bond) interest rate, % p.a., monthly.
OECD_FINMARK_LT_URLS = tuple(u.replace("IR3TIB", "IRLT") for u in OECD_FINMARK_URLS)
# BIS central-bank policy rates: a proxy where the OECD has no 3-month rate.
BIS_CBPOL_URLS = (
    "https://stats.bis.org/api/v1/data/BIS,WS_CBPOL,1.0/M.{areas}/all?startPeriod={start}&format=csv",
    "https://stats.bis.org/api/v1/data/WS_CBPOL/M.{areas}/all?startPeriod={start}&format=csv",
)


def _parse_rate_csv(text: str, area_col_hint: str = "REF_AREA", measure: str = "IR3TIB") -> pd.DataFrame:
    """SDMX-CSV (OECD or BIS) -> month-end rates in %, one column per area code."""
    df = pd.read_csv(io.StringIO(text))
    cols = {c.split(":")[0].strip(): c for c in df.columns}
    t, v = cols.get("TIME_PERIOD"), cols.get("OBS_VALUE")
    a = cols.get(area_col_hint) or cols.get("REF_AREA")
    if not (t and v and a):
        return pd.DataFrame()
    if "MEASURE" in cols:
        df = df[df[cols["MEASURE"]].astype(str).str.split(":").str[0].str.strip() == measure]
    if "FREQ" in cols:
        df = df[df[cols["FREQ"]].astype(str).str.split(":").str[0].str.strip() == "M"]
    df = df[[a, t, v]].dropna()
    out = {}
    for area, g in df.groupby(a):
        code = str(area).split(":")[0].strip()
        idx = pd.PeriodIndex(g[t].astype(str).str[:7], freq="M").to_timestamp(how="end").normalize()
        s = pd.Series(pd.to_numeric(g[v], errors="coerce").values, index=idx).dropna()
        out[code] = s[~s.index.duplicated(keep="last")].sort_index()
    return pd.DataFrame(out).sort_index()


def _get_csv(urls: tuple[str, ...], areas: tuple[str, ...], start: str, accept: str) -> str | None:
    """First URL shape that answers with SDMX-CSV wins; backs off once on HTTP 429."""
    headers = {"Accept": accept, "User-Agent": "keel/1.0"}
    with httpx.Client(timeout=60, headers=headers, follow_redirects=True) as c:
        for tmpl in urls:
            url = tmpl.format(areas="+".join(areas), start=start)
            r = None
            for attempt in range(2):
                try:
                    r = c.get(url)
                except Exception as e:  # noqa: BLE001
                    log.warning("rates %s failed: %s", url, e)
                    r = None
                    break
                if r.status_code == 429 and attempt == 0:
                    time.sleep(min(float(r.headers.get("Retry-After") or 5), 10))
                    continue
                break
            if r is not None and r.status_code == 200 and "TIME_PERIOD" in r.text[:4000]:
                return r.text
            log.warning("rates %s: HTTP %s", url, None if r is None else r.status_code)
    return None


@cached(ttl=12 * 3600)
def oecd_3m_rates(areas: tuple[str, ...], start: str = "2000-01") -> pd.DataFrame:
    """Monthly 3-month interbank rates (% p.a.) from the OECD, ISO3 area codes (euro area = EA20)."""
    t = _get_csv(OECD_FINMARK_URLS, areas, start, "application/vnd.sdmx.data+csv; charset=utf-8")
    return _parse_rate_csv(t) if t else pd.DataFrame()


@cached(ttl=12 * 3600)
def oecd_lt_rates(areas: tuple[str, ...], start: str = "2000-01") -> pd.DataFrame:
    """Monthly long-term (10-year government bond) yields (% p.a.) from the OECD, ISO3 area codes."""
    t = _get_csv(OECD_FINMARK_LT_URLS, areas, start, "application/vnd.sdmx.data+csv; charset=utf-8")
    return _parse_rate_csv(t, measure="IRLT") if t else pd.DataFrame()


@cached(ttl=12 * 3600)
def bis_policy_rates(areas: tuple[str, ...], start: str = "2000-01") -> pd.DataFrame:
    """Monthly central-bank policy rates (% p.a.) from the BIS, ISO2 area codes."""
    t = _get_csv(BIS_CBPOL_URLS, areas, start, "text/csv")
    return _parse_rate_csv(t) if t else pd.DataFrame()


# --------------------------------------------------------------------------- #
# Macro regimes: OECD composite leading indicator and CPI inflation
# --------------------------------------------------------------------------- #

# CLI, amplitude adjusted (long-term average = 100). Key: REF_AREA.FREQ.MEASURE.UNIT_MEASURE.
# ACTIVITY.ADJUSTMENT.TRANSFORMATION.TIME_HORIZ.METHODOLOGY. Shapes tried in turn, as for FINMARK.
OECD_CLI_URLS = (
    "https://sdmx.oecd.org/public/rest/data/OECD.SDD.STES,DSD_STES@DF_CLI,4.1/"
    "{areas}.M.LI...AA...H?startPeriod={start}&dimensionAtObservation=AllDimensions",
    "https://sdmx.oecd.org/public/rest/data/OECD.SDD.STES,DSD_STES@DF_CLI,/"
    "{areas}.M.LI...AA...H?startPeriod={start}&dimensionAtObservation=AllDimensions",
    "https://sdmx.oecd.org/public/rest/data/OECD.SDD.STES,DSD_STES@DF_CLI,4.1/"
    "{areas}.M.LI......?startPeriod={start}&dimensionAtObservation=AllDimensions",
)


def _code(v) -> str:
    """'AA: Amplitude adjusted' -> 'AA' (SDMX-CSV with labels) and plain codes unchanged."""
    return str(v).split(":")[0].strip()


def parse_cli_csv(text: str, measure: str = "LI") -> pd.DataFrame:
    """SDMX-CSV from the OECD CLI dataflow -> month-end CLI levels, one column per area.

    Keeps the amplitude-adjusted leading indicator; when a wildcard query returned several
    variants, the amplitude-adjusted / methodology 'H' rows win."""
    df = pd.read_csv(io.StringIO(text))
    cols = {_code(c): c for c in df.columns}
    t, v, a = cols.get("TIME_PERIOD"), cols.get("OBS_VALUE"), cols.get("REF_AREA")
    if not (t and v and a):
        return pd.DataFrame()
    for dim, want in (("MEASURE", measure), ("FREQ", "M"), ("ADJUSTMENT", "AA"), ("METHODOLOGY", "H")):
        c = cols.get(dim)
        if c is None:
            continue
        keep = df[c].map(_code) == want
        if keep.any():
            df = df[keep]
    out = {}
    for area, g in df[[a, t, v]].dropna().groupby(a):
        idx = pd.PeriodIndex(g[t].astype(str).str[:7], freq="M").to_timestamp(how="end").normalize()
        s = pd.Series(pd.to_numeric(g[v], errors="coerce").values, index=idx).dropna()
        out[_code(area)] = s[~s.index.duplicated(keep="last")].sort_index()
    return pd.DataFrame(out).sort_index()


@cached(ttl=12 * 3600)
def oecd_cli(areas: tuple[str, ...], start: str = "2000-01") -> pd.DataFrame:
    """Monthly OECD composite leading indicators (amplitude adjusted, 100 = long-term trend)."""
    t = _get_csv(OECD_CLI_URLS, areas, start, "application/vnd.sdmx.data+csv; charset=utf-8")
    return parse_cli_csv(t) if t else pd.DataFrame()


OECD_CONF_URLS = (
    "https://sdmx.oecd.org/public/rest/data/OECD.SDD.STES,DSD_STES@DF_CLI,4.1/"
    "{areas}.M.{measure}...AA...H?startPeriod={start}&dimensionAtObservation=AllDimensions",
    "https://sdmx.oecd.org/public/rest/data/OECD.SDD.STES,DSD_STES@DF_CLI,/"
    "{areas}.M.{measure}......?startPeriod={start}&dimensionAtObservation=AllDimensions",
)


@cached(ttl=12 * 3600)
def oecd_confidence(areas: tuple[str, ...], measure: str, start: str = "2000-01") -> pd.DataFrame:
    """Monthly OECD business (BCICP) or consumer (CCICP) confidence, amplitude adjusted,
    long-term average = 100. Same dataflow as the leading indicator."""
    urls = tuple(u.replace("{measure}", measure) for u in OECD_CONF_URLS)
    t = _get_csv(urls, areas, start, "application/vnd.sdmx.data+csv; charset=utf-8")
    return parse_cli_csv(t, measure) if t else pd.DataFrame()


def cpi_yoy(areas: tuple[str, ...], start: str = "2000-01") -> pd.DataFrame:
    """Monthly CPI inflation, % year on year, from the OECD (ISO3 codes; euro area = EA20)."""
    t = _cpi_csv(tuple(sorted(areas)), "M", start, yoy=True)
    if not t:
        raise ValueError("OECD returned no CPI inflation data")
    return parse_oecd_cpi_csv(t)


def despike(s: pd.Series, limit: float = 0.3) -> pd.Series:
    """Drop isolated bad prints in a month-end FX series: a jump of more than `limit` in log terms
    that reverses the next month."""
    s = s.dropna().copy()
    if len(s) < 3:
        return s
    lr = np.log(s).diff()
    bad = (lr.abs() > limit) & (lr.shift(-1).abs() > limit) & (np.sign(lr) != np.sign(lr.shift(-1)))
    return s[~bad]


# --------------------------------------------------------------------------- #
# FRED (St. Louis Fed) - keyless CSV download
# --------------------------------------------------------------------------- #

FRED_CSV = "https://fred.stlouisfed.org/graph/fredgraph.csv"
FRED_UNITS = ("lin", "chg", "ch1", "pch", "pc1")


def parse_fred_csv(text: str) -> pd.Series:
    """fredgraph.csv -> float Series on a DatetimeIndex. The date column is 'observation_date' (or 'DATE' in
    older files); missing values are '.' or blank."""
    df = pd.read_csv(io.StringIO(text))
    if df.shape[1] < 2:
        raise ValueError("FRED answered without data")
    s = pd.Series(pd.to_numeric(df.iloc[:, 1], errors="coerce").values, index=pd.to_datetime(df.iloc[:, 0], errors="coerce"))
    s = s[s.index.notna()].dropna().sort_index()
    return s[~s.index.duplicated(keep="last")]


@cached(ttl=6 * 3600)
def fred_raw(series_id: str) -> pd.Series:
    """Levels of one FRED series since 2005, as published today."""
    last = None
    with httpx.Client(timeout=30, headers={"User-Agent": "Mozilla/5.0 (keel market-data)"}, follow_redirects=True) as c:
        for attempt in range(2):
            try:
                r = c.get(FRED_CSV, params={"id": series_id, "cosd": "2005-01-01"})
                r.raise_for_status()
                if r.text.lstrip().startswith("<"):
                    raise ValueError(f"{series_id}: not a FRED series")
                return parse_fred_csv(r.text)
            except Exception as e:  # noqa: BLE001
                last = e
                if attempt == 0:
                    time.sleep(1.5)
    raise ValueError(f"FRED {series_id}: {last}")


def fred_transform(s: pd.Series, units: str = "lin", freq: str = "", today: date | None = None) -> pd.Series:
    """Apply FRED's own transforms locally: `freq='m'` averages daily/weekly data to months (the unfinished
    current month is dropped, as FRED does); units lin, chg (change on prior period), ch1 (change on a year
    earlier), pch (% on prior period), pc1 (% on a year earlier). Dates stay first-of-period."""
    s = s.dropna()
    if freq == "m":
        s = s.resample("MS").mean().dropna()
        t = today or date.today()
        s = s[s.index < pd.Timestamp(t.year, t.month, 1)]
    if units in ("ch1", "pc1"):
        prev = pd.Series(s.reindex(s.index - pd.DateOffset(years=1)).values, index=s.index)
        s = s - prev if units == "ch1" else (s / prev - 1) * 100
    elif units == "chg":
        s = s.diff()
    elif units == "pch":
        s = s.pct_change() * 100
    return s.replace([np.inf, -np.inf], np.nan).dropna()
