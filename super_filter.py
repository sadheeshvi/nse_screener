

from __future__ import annotations
import argparse
import concurrent.futures as cf
import math
import sys
import time
from dataclasses import dataclass
from datetime import datetime
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import requests
import yfinance as yf
from tqdm import tqdm

# ----------------------------- helpers ----------------------------------


def safe_div(a: Optional[float], b: Optional[float]) -> float:
    try:
        if a is None or b is None:
            return float('nan')
        if isinstance(a, (pd.Series, np.ndarray)) or isinstance(b, (pd.Series, np.ndarray)):
            with np.errstate(divide='ignore', invalid='ignore'):
                return a / b
        if b == 0:
            return float('nan')
        return a / b
    except Exception:
        return float('nan')


def nanmedian(x: List[float]) -> float:
    arr = np.array([v for v in x if v is not None and not (
        isinstance(v, float) and math.isnan(v))], dtype=float)
    if arr.size == 0:
        return float('nan')
    return float(np.median(arr))


def nansum(x: List[float]) -> float:
    arr = np.array([v for v in x if v is not None and not (
        isinstance(v, float) and math.isnan(v))], dtype=float)
    if arr.size == 0:
        return float('nan')
    return float(np.sum(arr))


def count_true(xs: List[bool]) -> int:
    return sum(1 for v in xs if bool(v))


def cagr(first: Optional[float], last: Optional[float], years: int) -> float:
    try:
        if first is None or last is None:
            return float('nan')
        if any(math.isnan(v) for v in [float(first), float(last)]) or years <= 0:
            return float('nan')
        if first <= 0 or last <= 0:
            return float('nan')
        return (last / first) ** (1.0 / years) - 1.0
    except Exception:
        return float('nan')


def pct(x: Optional[float]) -> Optional[float]:
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return None
    return float(x) * 100.0


def to_cr(x: Optional[float]) -> Optional[float]:
    """Convert to crores (1e7) if possible."""
    try:
        if x is None or (isinstance(x, float) and math.isnan(x)):
            return None
        return float(x) / 1e7
    except Exception:
        return None


def first_non_nan(values: List[Optional[float]]) -> Optional[float]:
    for v in values:
        if v is not None and not (isinstance(v, float) and math.isnan(v)):
            return float(v)
    return None


# --------------------------- NSE universe --------------------------------

HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/123.0.0.0 Safari/537.36",
    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
    "Accept-Language": "en-US,en;q=0.9",
    "Referer": "https://www.nseindia.com/",
}


def _requests_session() -> requests.Session:
    s = requests.Session()
    s.headers.update(HEADERS)
    # Warm up for cookies
    try:
        s.get("https://www.nseindia.com/", timeout=10)
    except Exception:
        pass
    return s


def load_nifty500_symbols(session: Optional[requests.Session] = None) -> List[str]:
    urls = [
        "https://archives.nseindia.com/content/indices/ind_nifty500list.csv",
        "https://www.nseindia.com/content/indices/ind_nifty500list.csv",
    ]
    s = session or _requests_session()
    for u in urls:
        try:
            resp = s.get(u, timeout=15)
            if resp.status_code == 200 and len(resp.text) > 100:
                df = pd.read_csv(pd.compat.StringIO(resp.text))
                if "Symbol" in df.columns:
                    syms = sorted(
                        set(df["Symbol"].astype(str).str.strip().tolist()))
                    return syms
        except Exception:
            continue
    # Fallback minimal set
    return [
        "RELIANCE", "TCS", "HDFCBANK", "ICICIBANK", "INFY", "SBIN", "BHARTIARTL",
        "ITC", "LT", "HINDUNILVR",
    ]


def load_all_equity_symbols(session: Optional[requests.Session] = None) -> List[str]:
    """Attempt to fetch the full NSE equity list (series EQ)."""
    urls = [
        "https://www.nseindia.com/content/equities/EQUITY_L.csv",
        "https://archives.nseindia.com/content/equities/EQUITY_L.csv",
    ]
    s = session or _requests_session()
    for u in urls:
        try:
            resp = s.get(u, timeout=25)
            if resp.status_code == 200 and len(resp.text) > 1000:
                df = pd.read_csv(pd.compat.StringIO(resp.text))
                # Expect columns: SYMBOL, SERIES, ...
                cols = {c.lower(): c for c in df.columns}
                sym_col = cols.get("symbol") or cols.get(
                    "symbol name") or cols.get("symbolname")
                series_col = cols.get("series")
                if sym_col:
                    if series_col:
                        eq = df[df[series_col].astype(
                            str).str.upper().isin(["EQ", "BE"])][sym_col]
                        syms = sorted(set(eq.astype(str).str.strip().tolist()))
                    else:
                        syms = sorted(
                            set(df[sym_col].astype(str).str.strip().tolist()))
                    return syms
        except Exception:
            continue
    # Fallback to NIFTY500
    return load_nifty500_symbols(session=s)


# --------------------------- yfinance access ------------------------------

KEY_MAPS = {
    # Income statement
    "revenue": ["Total Revenue", "Revenue", "Operating Revenue", "TotalRevenue"],
    "operating_income": ["Operating Income", "OperatingIncome"],
    "ebit": ["Ebit", "EBIT"],
    "ebitda": ["Ebitda", "EBITDA"],
    "interest_expense": ["Interest Expense", "InterestExpense"],
    "net_income": ["Net Income", "NetIncome"],
    "basic_eps": ["Basic EPS", "BasicEPS", "Diluted EPS", "DilutedEPS"],
    "shares_basic": ["Basic Average Shares", "BasicAverageShares"],
    # Balance sheet
    "total_assets": ["Total Assets", "TotalAssets"],
    "current_assets": ["Total Current Assets", "TotalCurrentAssets"],
    "current_liabilities": ["Total Current Liabilities", "TotalCurrentLiabilities"],
    "total_debt": ["Total Debt", "TotalDebt", "Short Long Term Debt", "ShortLongTermDebt", "Long Term Debt", "LongTermDebt"],
    "equity": ["Total Stockholder Equity", "TotalEquityGrossMinority", "Stockholders Equity"],
    "cash": ["Cash And Cash Equivalents", "CashAndCashEquivalents"],
    "short_invest": ["Short Term Investments", "ShortTermInvestments"],
    "receivables": ["Net Receivables", "Receivables", "Accounts Receivable"],
    "inventory": ["Inventory", "Inventories"],
    "payables": ["Accounts Payable", "Payables"],
    # Cashflow
    "cfo": ["Operating Cash Flow", "Total Cash From Operating Activities", "OperatingCashFlow"],
    "capex": ["Capital Expenditure", "Capital Expenditures", "CapitalExpenditures"],
    "fcf": ["Free Cash Flow", "FreeCashFlow"],
}


def _first_key(df: pd.DataFrame, keys: List[str]) -> Optional[str]:
    if df is None or df.empty:
        return None
    cols = set(df.index.astype(str))
    for k in keys:
        if k in cols:
            return k
    return None


def _get_series(df: pd.DataFrame, keys: List[str]) -> Optional[pd.Series]:
    if df is None or df.empty:
        return None
    k = _first_key(df, keys)
    if not k:
        return None
    s = df.loc[k]
    if isinstance(s, pd.DataFrame):
        # some versions may return sub-frames
        try:
            s = s.iloc[0]
        except Exception:
            return None
    # Ensure chronological order (old -> new)
    s = s.sort_index()
    return s


def _yf_get_financials(t: yf.Ticker) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    # Try modern getters first
    inc = None
    bs = None
    cf_df = None
    try:
        inc = t.get_income_stmt(freq="annual")
    except Exception:
        try:
            inc = t.income_stmt
        except Exception:
            inc = None
    try:
        bs = t.get_balance_sheet(freq="annual")
    except Exception:
        try:
            bs = t.balance_sheet
        except Exception:
            bs = None
    try:
        cf_df = t.get_cashflow(freq="annual")
    except Exception:
        try:
            cf_df = t.cashflow
        except Exception:
            cf_df = None

    # Normalize index orientation: we need items on index, periods on columns
    def norm(df: Optional[pd.DataFrame]) -> Optional[pd.DataFrame]:
        if df is None or df.empty:
            return None
        d = df.copy()
        # Newer yfinance uses MultiIndex columns; convert to single period labels
        if isinstance(d.columns, pd.MultiIndex):
            d.columns = d.columns.get_level_values(0)
        # Ensure items on index; most variants already are
        return d

    return norm(inc), norm(bs), norm(cf_df)


def _yf_fast_info(t: yf.Ticker) -> Dict[str, Optional[float]]:
    out = {
        "price": None,
        "market_cap": None,
        "shares_outstanding": None,
    }
    try:
        fi = t.fast_info
        out["price"] = fi.get("last_price")
        out["market_cap"] = fi.get("market_cap")
        out["shares_outstanding"] = fi.get("shares_outstanding")
    except Exception:
        pass
    # Fallbacks
    if out["price"] is None:
        try:
            hist = t.history(period="5d", interval="1d", auto_adjust=False)
            if not hist.empty:
                out["price"] = float(hist["Close"].dropna().iloc[-1])
        except Exception:
            pass
    if out["shares_outstanding"] is None:
        try:
            info = t.get_info()
            so = info.get("sharesOutstanding") if isinstance(
                info, dict) else None
            out["shares_outstanding"] = float(so) if so else None
            if out["market_cap"] is None and so and out["price"]:
                out["market_cap"] = float(so) * float(out["price"])
        except Exception:
            pass
    if out["market_cap"] is None and out["price"] is not None and out["shares_outstanding"] is not None:
        out["market_cap"] = float(out["price"]) * \
            float(out["shares_outstanding"])
    return out


def _yf_sector_industry(t: yf.Ticker) -> Tuple[Optional[str], Optional[str]]:
    sector = None
    industry = None
    try:
        info = t.get_info()
        if isinstance(info, dict):
            sector = info.get("sector")
            industry = info.get("industry")
    except Exception:
        pass
    return sector, industry


# --------------------------- metrics --------------------------------------

@dataclass
class Metrics:
    ticker: str
    name: Optional[str]
    sector: Optional[str]
    industry: Optional[str]
    price: Optional[float]
    market_cap: Optional[float]

    # balance / liquidity
    total_debt: Optional[float]
    cash_st: Optional[float]
    net_debt: Optional[float]
    equity: Optional[float]
    d2e: Optional[float]
    interest_cov: Optional[float]
    current_ratio: Optional[float]

    # profitability / efficiency
    roce_5y: Optional[float]
    roe_5y: Optional[float]
    opm_5y: Optional[float]
    asset_turnover: Optional[float]

    # opex proxies
    opex_to_sales: Optional[float]

    # cash quality
    cfo_sum_5y: Optional[float]
    pat_sum_5y: Optional[float]
    cfo_ge_pat_5y: Optional[bool]
    fcf_pos_years: Optional[int]
    capex_cfo_5y: Optional[float]
    accruals_ratio: Optional[float]
    debtor_days: Optional[float]
    inventory_days: Optional[float]
    payables_days: Optional[float]
    ccc_days: Optional[float]

    # growth
    sales_cagr_5y: Optional[float]
    eps_cagr_5y: Optional[float]
    no_loss_5y: Optional[bool]

    # valuation
    pe: Optional[float]
    pb: Optional[float]
    ev_ebit: Optional[float]
    ev_ebitda: Optional[float]
    fcf_yield: Optional[float]
    peg: Optional[float]
    pe_x_pb: Optional[float]
    graham_number: Optional[float]
    price_below_graham: Optional[bool]

    # governance placeholders
    promoter_holding: Optional[float]
    pledged_pct: Optional[float]


def compute_metrics(symbol: str) -> Optional[Metrics]:
    """Compute metrics for one NSE symbol (e.g., RELIANCE)."""
    yf_sym = f"{symbol}.NS"
    t = yf.Ticker(yf_sym)

    # Fast info for price/mcap
    fi = _yf_fast_info(t)
    price = fi.get("price")
    mcap = fi.get("market_cap")
    shares_out = fi.get("shares_outstanding")

    sector, industry = _yf_sector_industry(t)

    # Financials
    inc, bs, cf_df = _yf_get_financials(t)

    if (inc is None or inc.empty) and (bs is None or bs.empty) and (cf_df is None or cf_df.empty):
        # No data
        return None

    # Extract series
    rev_s = _get_series(inc, KEY_MAPS["revenue"]) if inc is not None else None
    opinc_s = _get_series(
        inc, KEY_MAPS["operating_income"]) if inc is not None else None
    ebit_s = _get_series(inc, KEY_MAPS["ebit"]) if inc is not None else None
    ebitda_s = _get_series(
        inc, KEY_MAPS["ebitda"]) if inc is not None else None
    int_exp_s = _get_series(
        inc, KEY_MAPS["interest_expense"]) if inc is not None else None
    ni_s = _get_series(inc, KEY_MAPS["net_income"]
                       ) if inc is not None else None
    eps_s = _get_series(
        inc, KEY_MAPS["basic_eps"]) if inc is not None else None
    shares_basic_s = _get_series(
        inc, KEY_MAPS["shares_basic"]) if inc is not None else None

    ta_s = _get_series(bs, KEY_MAPS["total_assets"]
                       ) if bs is not None else None
    ca_s = _get_series(
        bs, KEY_MAPS["current_assets"]) if bs is not None else None
    cl_s = _get_series(
        bs, KEY_MAPS["current_liabilities"]) if bs is not None else None
    debt_s = _get_series(
        bs, KEY_MAPS["total_debt"]) if bs is not None else None
    eq_s = _get_series(bs, KEY_MAPS["equity"]) if bs is not None else None
    cash_s = _get_series(bs, KEY_MAPS["cash"]) if bs is not None else None
    shortinv_s = _get_series(
        bs, KEY_MAPS["short_invest"]) if bs is not None else None
    recv_s = _get_series(
        bs, KEY_MAPS["receivables"]) if bs is not None else None
    inv_s = _get_series(bs, KEY_MAPS["inventory"]) if bs is not None else None
    pay_s = _get_series(bs, KEY_MAPS["payables"]) if bs is not None else None

    cfo_s = _get_series(cf_df, KEY_MAPS["cfo"]) if cf_df is not None else None
    capex_s = _get_series(
        cf_df, KEY_MAPS["capex"]) if cf_df is not None else None
    fcf_s = _get_series(cf_df, KEY_MAPS["fcf"]) if cf_df is not None else None

    # Align years (use min common length up to 6 most recent years)
    def series_tail(s: Optional[pd.Series], n: int = 6) -> Optional[pd.Series]:
        if s is None or s.empty:
            return None
        s2 = s.dropna()
        if s2.empty:
            return None
        # ensure numeric
        s2 = pd.to_numeric(s2, errors='coerce').dropna()
        if s2.empty:
            return None
        return s2.tail(n)

    rev = series_tail(rev_s)
    opinc = series_tail(opinc_s)
    ebit = series_tail(ebit_s)
    ebitda = series_tail(ebitda_s)
    int_exp = series_tail(int_exp_s)
    ni = series_tail(ni_s)
    eps = series_tail(eps_s)
    shares_basic = series_tail(shares_basic_s)

    ta = series_tail(ta_s)
    ca = series_tail(ca_s)
    cl = series_tail(cl_s)
    debt = series_tail(debt_s)
    eq = series_tail(eq_s)
    cash = series_tail(cash_s)
    shortinv = series_tail(shortinv_s)
    recv = series_tail(recv_s)
    inv = series_tail(inv_s)
    pay = series_tail(pay_s)

    cfo = series_tail(cfo_s)
    capex = series_tail(capex_s)
    fcf = series_tail(fcf_s)

    # Last year values
    def last(s): return None if s is None or s.empty else float(s.iloc[-1])

    total_debt = last(debt)
    cash_st = None
    if cash is not None or shortinv is not None:
        cash_st = (last(cash) or 0.0) + (last(shortinv) or 0.0)
    net_debt = None if total_debt is None else float(
        total_debt) - (cash_st or 0.0)
    equity = last(eq)
    d2e = safe_div(total_debt, equity)

    # Interest coverage: EBIT / Interest expense (use absolute of interest expense)
    int_exp_last = last(int_exp)
    ebit_last = last(ebit) or last(opinc)
    interest_cov = safe_div(ebit_last, abs(int_exp_last)
                            if int_exp_last is not None else None)

    current_ratio = safe_div(last(ca), last(cl))

    # Profitability / efficiency (5Y medians where possible)
    def compute_roce_series() -> Optional[List[float]]:
        vals = []
        if ebit is None or ta is None or cl is None:
            return None
        # Align by index
        common_idx = ebit.index.intersection(ta.index).intersection(cl.index)
        if common_idx.empty:
            return None
        for dt in common_idx:
            e = float(ebit.loc[dt])
            capital_employed = float(
                ta.loc[dt]) - float(cl.loc[dt]) if not pd.isna(cl.loc[dt]) else float('nan')
            vals.append(safe_div(e, capital_employed))
        return vals

    roce_vals = compute_roce_series()
    roce_5y = nanmedian(roce_vals[-5:]) if roce_vals else float('nan')

    def compute_roe_series() -> Optional[List[float]]:
        if ni is None or eq is None:
            return None
        common_idx = ni.index.intersection(eq.index)
        if common_idx.empty:
            return None
        vals = []
        for dt in common_idx:
            vals.append(safe_div(float(ni.loc[dt]), float(eq.loc[dt])))
        return vals

    roe_vals = compute_roe_series()
    roe_5y = nanmedian(roe_vals[-5:]) if roe_vals else float('nan')

    def compute_opm_series() -> Optional[List[float]]:
        base = opinc if opinc is not None else ebit
        if base is None or rev is None:
            return None
        common_idx = base.index.intersection(rev.index)
        if common_idx.empty:
            return None
        vals = []
        for dt in common_idx:
            vals.append(safe_div(float(base.loc[dt]), float(rev.loc[dt])))
        return vals

    opm_vals = compute_opm_series()
    opm_5y = nanmedian(opm_vals[-5:]) if opm_vals else float('nan')

    # Asset turnover (last year): Revenue / Total Assets
    asset_turnover = safe_div(last(rev), last(ta))

    # Opex/Sales proxy = 1 - OPM - (COGS/Revenue margin) (not robust), so instead use Operating Expenses if available
    # yfinance lacks a clean Operating Expenses row for all tickers; approximate from Operating Income and Revenue:
    # Opex = Revenue - COGS - Operating Income. Without COGS, we approximate Opex/Sales as 1 - OPM.
    opex_to_sales = None
    if opm_5y is not None and not (isinstance(opm_5y, float) and math.isnan(opm_5y)):
        opex_to_sales = max(0.0, 1.0 - float(opm_5y))  # rough proxy

    # Cash quality
    # 5y sums
    ni_vals = [float(v) for v in (ni.tail(5).tolist()
                                  if ni is not None else []) if not pd.isna(v)]
    cfo_vals = [float(v) for v in (cfo.tail(5).tolist()
                                   if cfo is not None else []) if not pd.isna(v)]
    capex_vals = [float(v) for v in (capex.tail(5).tolist()
                                     if capex is not None else []) if not pd.isna(v)]

    # Normalize capex as negative in many statements; use absolute spend
    capex_spend_vals = [abs(v) for v in capex_vals]

    cfo_sum_5y = sum(cfo_vals) if cfo_vals else float('nan')
    pat_sum_5y = sum(ni_vals) if ni_vals else float('nan')
    cfo_ge_pat_5y = None
    if not (isinstance(cfo_sum_5y, float) and math.isnan(cfo_sum_5y)) and not (isinstance(pat_sum_5y, float) and math.isnan(pat_sum_5y)):
        cfo_ge_pat_5y = bool(cfo_sum_5y >= pat_sum_5y)

    # FCF = CFO - Capex; compute per year when both exist
    fcf_years = []
    if cfo is not None and capex is not None:
        common_idx = cfo.index.intersection(capex.index)
        for dt in common_idx:
            fcf_years.append(float(cfo.loc[dt]) - abs(float(capex.loc[dt])))
    fcf_pos_years = count_true(
        [v > 0 for v in fcf_years[-5:]]) if fcf_years else None

    capex_cfo_5y = None
    if cfo_vals and capex_spend_vals:
        capex_cfo_5y = safe_div(sum(capex_spend_vals[-5:]), sum(cfo_vals[-5:]))

    accruals_ratio = None
    if ni is not None and cfo is not None and ta is not None:
        # Use last year
        ni_last = last(ni)
        cfo_last = last(cfo)
        # Average assets: average of last 2 years if available
        if len(ta) >= 2:
            avg_assets = (float(ta.iloc[-1]) + float(ta.iloc[-2])) / 2.0
        else:
            avg_assets = float(ta.iloc[-1]) if len(ta) >= 1 else float('nan')
        accruals_ratio = safe_div(
            (ni_last - cfo_last) if (ni_last is not None and cfo_last is not None) else None, avg_assets)

    # Working capital days
    debtor_days = None
    if recv is not None and rev is not None:
        debtor_days = safe_div(
            float(recv.iloc[-1]) * 365.0, float(rev.iloc[-1]))

    # Inventory days: need COGS; not available reliably. Approx by using Revenue as base may overstate, so keep None if missing
    inventory_days = None
    payables_days = None
    # If COGS unavailable, skip; leave CCC potentially partial
    ccc_days = None
    if debtor_days is not None:
        ccc_days = debtor_days
    if inventory_days is not None:
        ccc_days = (ccc_days or 0) + inventory_days
    if payables_days is not None:
        ccc_days = (ccc_days or 0) - payables_days

    # Growth
    sales_cagr_5y = None
    if rev is not None and len(rev) >= 5:
        sales_cagr_5y = cagr(float(rev.iloc[-5]), float(rev.iloc[-1]), 4)

    eps_cagr_5y = None
    # Prefer EPS series; fallback to NI/share using shares_out
    if eps is not None and len(eps) >= 5:
        eps_cagr_5y = cagr(float(eps.iloc[-5]), float(eps.iloc[-1]), 4)
    elif ni is not None and len(ni) >= 5:
        # Use shares outstanding (last known) as rough proxy
        so = shares_out
        if not so and shares_basic is not None:
            so = float(shares_basic.iloc[-1])
        if so and so > 0:
            eps_cagr_5y = cagr(
                float(ni.iloc[-5]) / so, float(ni.iloc[-1]) / so, 4)

    no_loss_5y = None
    if ni is not None and len(ni) >= 5:
        last5 = ni.tail(5).astype(float)
        no_loss_5y = bool((last5 > 0).all())

    # Valuations
    # Book value per share
    bvps = None
    if equity is not None:
        so = shares_out
        if not so and shares_basic is not None and not shares_basic.empty:
            so = float(shares_basic.iloc[-1])
        if so and so > 0:
            bvps = equity / float(so)

    # EPS TTM fallback to last year EPS
    eps_last = None
    if eps is not None and not eps.empty:
        eps_last = float(eps.iloc[-1])
    elif ni is not None and shares_out:
        eps_last = safe_div(float(ni.iloc[-1]), float(shares_out))

    pe = safe_div(price, eps_last) if price is not None else None
    pb = safe_div(price, bvps) if price is not None and bvps else None

    # EV
    ev = None
    if mcap is not None:
        ev = float(mcap) + (total_debt or 0.0) - (cash_st or 0.0)

    ev_ebit = safe_div(ev, ebit_last) if ev is not None and ebit_last else None
    ebitda_last = last(ebitda)
    ev_ebitda = safe_div(
        ev, ebitda_last) if ev is not None and ebitda_last else None

    # FCF yield (last year)
    fcf_last = None
    if fcf is not None and not fcf.empty:
        fcf_last = float(fcf.iloc[-1])
    elif cfo is not None and capex is not None and len(cfo) and len(capex):
        fcf_last = float(cfo.iloc[-1]) - abs(float(capex.iloc[-1]))
    fcf_yield = safe_div(
        fcf_last, mcap) if fcf_last is not None and mcap else None

    # PEG using 5Y EPS CAGR
    peg = safe_div(pe, eps_cagr_5y) if pe is not None and eps_cagr_5y not in (
        None, 0) else None

    pe_x_pb = pe * pb if (pe is not None and pb is not None) else None

    graham_number = None
    price_below_graham = None
    if eps_last and bvps and eps_last > 0 and bvps > 0:
        try:
            graham_number = math.sqrt(22.5 * float(eps_last) * float(bvps))
            price_below_graham = (price is not None and graham_number is not None and float(
                price) <= float(graham_number))
        except Exception:
            pass

    # Name (short)
    name = symbol

    return Metrics(
        ticker=symbol,
        name=name,
        sector=sector,
        industry=industry,
        price=price,
        market_cap=mcap,
        total_debt=total_debt,
        cash_st=cash_st,
        net_debt=net_debt,
        equity=equity,
        d2e=d2e,
        interest_cov=interest_cov,
        current_ratio=current_ratio,
        roce_5y=roce_5y,
        roe_5y=roe_5y,
        opm_5y=opm_5y,
        asset_turnover=asset_turnover,
        opex_to_sales=opex_to_sales,
        cfo_sum_5y=cfo_sum_5y,
        pat_sum_5y=pat_sum_5y,
        cfo_ge_pat_5y=cfo_ge_pat_5y,
        fcf_pos_years=fcf_pos_years,
        capex_cfo_5y=capex_cfo_5y,
        accruals_ratio=accruals_ratio,
        debtor_days=debtor_days,
        inventory_days=inventory_days,
        payables_days=payables_days,
        ccc_days=ccc_days,
        sales_cagr_5y=sales_cagr_5y,
        eps_cagr_5y=eps_cagr_5y,
        no_loss_5y=no_loss_5y,
        pe=pe,
        pb=pb,
        ev_ebit=ev_ebit,
        ev_ebitda=ev_ebitda,
        fcf_yield=fcf_yield,
        peg=peg,
        pe_x_pb=pe_x_pb,
        graham_number=graham_number,
        price_below_graham=price_below_graham,
        promoter_holding=None,
        pledged_pct=None,
    )


# --------------------------- screening rules ------------------------------

def get_missing_ok(val: Optional[float], policy: str) -> bool:
    if val is None or (isinstance(val, float) and math.isnan(val)):
        return policy == "ignore"
    return True


def pass_non_financial(m: Metrics, missing_policy: str = "ignore") -> bool:
    checks: List[bool] = []

    def add(cond: Optional[bool], val: Optional[float] = None):
        if cond is None:
            checks.append(missing_policy == "ignore")
        else:
            checks.append(bool(cond))

    # Balance sheet safety
    lever_safe = None
    if m.net_debt is not None and not math.isnan(m.net_debt):
        lever_safe = m.net_debt <= 0
    d2e_ok = None
    if m.d2e is not None and not math.isnan(m.d2e):
        d2e_ok = m.d2e < 0.2
    add((lever_safe is True) or (d2e_ok is True))

    add(m.interest_cov is not None and not math.isnan(
        m.interest_cov) and m.interest_cov > 10)
    add(m.current_ratio is not None and not math.isnan(
        m.current_ratio) and m.current_ratio >= 1.5)
    # Pledged shares == 0% (not available)
    add(None)
    # Contingent liabilities (not available)
    add(None)

    # Profitability / efficiency
    add(m.roce_5y is not None and not math.isnan(m.roce_5y) and m.roce_5y >= 0.18)
    add(m.roe_5y is not None and not math.isnan(m.roe_5y) and m.roe_5y >= 0.15)
    add(m.opm_5y is not None and not math.isnan(m.opm_5y) and m.opm_5y >= 0.15)
    add(m.asset_turnover is not None and not math.isnan(
        m.asset_turnover) and m.asset_turnover >= 1.5)

    # Low opex proxy
    add(m.opex_to_sales is not None and not math.isnan(
        m.opex_to_sales) and m.opex_to_sales <= 0.25)

    # Cash quality
    add(m.cfo_ge_pat_5y)
    add(m.fcf_pos_years is not None and m.fcf_pos_years >= 4)
    add(m.capex_cfo_5y is not None and not math.isnan(
        m.capex_cfo_5y) and m.capex_cfo_5y <= 0.7)
    add(m.accruals_ratio is not None and not math.isnan(
        m.accruals_ratio) and m.accruals_ratio <= 0.25)

    add(m.debtor_days is not None and not math.isnan(
        m.debtor_days) and m.debtor_days <= 60)
    # Inventory days (sector-dependent) – skip if missing
    add(None)
    # CCC
    add(m.ccc_days is not None and not math.isnan(
        m.ccc_days) and m.ccc_days <= 60)

    # Growth
    add(m.sales_cagr_5y is not None and not math.isnan(
        m.sales_cagr_5y) and m.sales_cagr_5y >= 0.15)
    add(m.eps_cagr_5y is not None and not math.isnan(
        m.eps_cagr_5y) and m.eps_cagr_5y >= 0.15)
    add(m.no_loss_5y)

    # Valuation guardrails (use any two: implement as combined checks)
    pe_pb_ok = (m.pe_x_pb is not None and not math.isnan(
        m.pe_x_pb) and m.pe_x_pb <= 22.5)
    ev_ok = ((m.ev_ebit is not None and not math.isnan(m.ev_ebit) and m.ev_ebit <= 15) or
             (m.ev_ebitda is not None and not math.isnan(m.ev_ebitda) and m.ev_ebitda <= 12))
    fcf_y_ok = (m.fcf_yield is not None and not math.isnan(
        m.fcf_yield) and m.fcf_yield >= 0.04)
    peg_ok = (m.peg is not None and not math.isnan(m.peg) and m.peg <= 1.5)

    # Require at least 2 of these 4 to be true; treat missing as neutral
    val_checks = []
    val_checks.append(pe_pb_ok if (m.pe_x_pb is not None and not math.isnan(
        m.pe_x_pb)) else (missing_policy == "ignore"))
    val_checks.append(ev_ok if ((m.ev_ebit is not None and not math.isnan(m.ev_ebit)) or (
        m.ev_ebitda is not None and not math.isnan(m.ev_ebitda))) else (missing_policy == "ignore"))
    val_checks.append(fcf_y_ok if (m.fcf_yield is not None and not math.isnan(
        m.fcf_yield)) else (missing_policy == "ignore"))
    val_checks.append(peg_ok if (m.peg is not None and not math.isnan(
        m.peg)) else (missing_policy == "ignore"))
    checks.append(sum(1 for v in val_checks if v) >= 2)

    # Optional: CMP <= Graham number
    add(m.price_below_graham)

    return all(checks)


def pass_bfsi(m: Metrics, missing_policy: str = "ignore") -> bool:
    checks: List[bool] = []

    def add(cond: Optional[bool]):
        if cond is None:
            checks.append(missing_policy == "ignore")
        else:
            checks.append(bool(cond))

    # ROA (last year)
    roa = None
    # Approximate ROA using last year NetIncome / TotalAssets
    # m doesn't hold last-year NI/TA; recompute from placeholders not kept, so skip strict ROA
    add(None)

    # ROE >= 15%
    add(m.roe_5y is not None and not math.isnan(m.roe_5y) and m.roe_5y >= 0.15)

    # PB <= 3
    add(m.pb is not None and not math.isnan(m.pb) and m.pb <= 3.0)

    # PEG <= 1.5
    add(m.peg is not None and not math.isnan(m.peg) and m.peg <= 1.5)

    # GN/Cost-to-income/CET1/GNPA not available here
    add(None)

    return all(checks)


# --------------------------- main -----------------------------------------

def build_row(m: Metrics) -> Dict[str, Optional[float]]:
    return {
        "Ticker": m.ticker,
        "Sector": m.sector,
        "Industry": m.industry,
        "Price": m.price,
        "MktCapCr": to_cr(m.market_cap),
        "NetDebtCr": to_cr(m.net_debt),
        "D2E": m.d2e,
        "InterestCov": m.interest_cov,
        "CurrentRatio": m.current_ratio,
        "ROCE_5Y": m.roce_5y,
        "ROE_5Y": m.roe_5y,
        "OPM_5Y": m.opm_5y,
        "AssetTurn": m.asset_turnover,
        "OpexToSales": m.opex_to_sales,
        "CFO>=PAT_5Y": m.cfo_ge_pat_5y,
        "FCF_Pos_Yrs": m.fcf_pos_years,
        "Capex/CFO_5Y": m.capex_cfo_5y,
        "AccrualsRatio": m.accruals_ratio,
        "DebtorDays": m.debtor_days,
        "CCC": m.ccc_days,
        "SalesCAGR5Y": m.sales_cagr_5y,
        "EPSCAGR5Y": m.eps_cagr_5y,
        "NoLoss5Y": m.no_loss_5y,
        "PE": m.pe,
        "PB": m.pb,
        "EV/EBIT": m.ev_ebit,
        "EV/EBITDA": m.ev_ebitda,
        "FCF_Yield": m.fcf_yield,
        "PEG": m.peg,
        "PE*PB": m.pe_x_pb,
        "GrahamNum": m.graham_number,
        "Price<=GN": m.price_below_graham,
        "Promoter%": m.promoter_holding,
        "Pledged%": m.pledged_pct,
    }


def detect_bfsi(sector: Optional[str], industry: Optional[str]) -> bool:
    s = (sector or "").lower()
    i = (industry or "").lower()
    keywords = ["bank", "financial", "nbfc", "insurance", "lending"]
    return any(k in s for k in keywords) or any(k in i for k in keywords)


def run(universe: str, custom_file: Optional[str], workers: int, missing_policy: str, limit: Optional[int]) -> Tuple[pd.DataFrame, pd.DataFrame]:
    session = _requests_session()
    if universe.lower() == "all":
        symbols = load_all_equity_symbols(session)
    elif universe.lower() == "custom" and custom_file:
        df = pd.read_csv(custom_file)
        col = None
        for c in df.columns:
            if c.lower() in ("symbol", "ticker", "tickers", "symbols"):
                col = c
                break
        if not col:
            raise ValueError(
                "Custom file must have a column named symbol/ticker/tickers/symbols")
        symbols = [str(x).strip().upper()
                   for x in df[col].tolist() if isinstance(x, str)]
    else:
        symbols = load_nifty500_symbols(session)

    if limit:
        symbols = symbols[:limit]

    results: List[Metrics] = []

    with cf.ThreadPoolExecutor(max_workers=workers) as ex:
        futures = {ex.submit(compute_metrics, sym): sym for sym in symbols}
        for fut in tqdm(cf.as_completed(futures), total=len(futures), desc="Analyzing", unit="stk"):
            sym = futures[fut]
            try:
                m = fut.result()
                if m is not None:
                    results.append(m)
            except Exception:
                # ignore individual failures
                continue

    if not results:
        return pd.DataFrame(), pd.DataFrame()

    rows = [build_row(m) for m in results]
    df = pd.DataFrame(rows)

    # Apply screen
    passes = []
    for m in results:
        if detect_bfsi(m.sector, m.industry):
            ok = pass_bfsi(m, missing_policy)
        else:
            ok = pass_non_financial(m, missing_policy)
        passes.append(ok)

    df["Pass"] = passes

    eligible = df[df["Pass"] == True].copy()

    # Sort by quality and valuation proxies
    def q(x):
        score = 0
        score += 1 if (isinstance(x.get("ROCE_5Y"), (int, float))
                       and x["ROCE_5Y"] is not None and not math.isnan(x["ROCE_5Y"]) and x["ROCE_5Y"] >= 0.18) else 0
        score += 1 if (isinstance(x.get("ROE_5Y"), (int, float))
                       and x["ROE_5Y"] is not None and not math.isnan(x["ROE_5Y"]) and x["ROE_5Y"] >= 0.15) else 0
        score += 1 if (isinstance(x.get("OPM_5Y"), (int, float))
                       and x["OPM_5Y"] is not None and not math.isnan(x["OPM_5Y"]) and x["OPM_5Y"] >= 0.15) else 0
        score += 1 if (isinstance(x.get("EV/EBIT"), (int, float))
                       and x["EV/EBIT"] is not None and not math.isnan(x["EV/EBIT"]) and x["EV/EBIT"] <= 15) else 0
        score += 1 if (isinstance(x.get("FCF_Yield"), (int, float))
                       and x["FCF_Yield"] is not None and not math.isnan(x["FCF_Yield"]) and x["FCF_Yield"] >= 0.04) else 0
        return score

    eligible["Score"] = eligible.apply(q, axis=1)

    # Order columns for readability
    cols = [
        "Ticker", "Sector", "Industry", "Price", "MktCapCr",
        "NetDebtCr", "D2E", "InterestCov", "CurrentRatio",
        "ROCE_5Y", "ROE_5Y", "OPM_5Y", "AssetTurn", "OpexToSales",
        "CFO>=PAT_5Y", "FCF_Pos_Yrs", "Capex/CFO_5Y", "AccrualsRatio",
        "DebtorDays", "CCC", "SalesCAGR5Y", "EPSCAGR5Y", "NoLoss5Y",
        "PE", "PB", "EV/EBIT", "EV/EBITDA", "FCF_Yield", "PEG", "PE*PB",
        "GrahamNum", "Price<=GN",
        "Promoter%", "Pledged%",
        "Pass", "Score",
    ]
    # Keep only columns that exist
    cols = [c for c in cols if c in df.columns]

    df = df[cols]
    eligible = eligible[cols]

    # Formatting for display
    def fmt_df(d: pd.DataFrame) -> pd.DataFrame:
        out = d.copy()
        float_cols = [
            "Price", "MktCapCr", "NetDebtCr", "D2E", "InterestCov", "CurrentRatio",
            "ROCE_5Y", "ROE_5Y", "OPM_5Y", "AssetTurn", "OpexToSales",
            "Capex/CFO_5Y", "AccrualsRatio", "DebtorDays", "CCC", "SalesCAGR5Y", "EPSCAGR5Y",
            "PE", "PB", "EV/EBIT", "EV/EBITDA", "FCF_Yield", "PEG", "PE*PB", "GrahamNum",
        ]
        for c in float_cols:
            if c in out.columns:
                out[c] = pd.to_numeric(out[c], errors='coerce')
        # Percentages
        pct_cols = ["ROCE_5Y", "ROE_5Y", "OPM_5Y", "OpexToSales",
                    "SalesCAGR5Y", "EPSCAGR5Y", "FCF_Yield"]
        for c in pct_cols:
            if c in out.columns:
                out[c] = (out[c] * 100.0).round(2)
        # Ratios
        for c in ["D2E", "InterestCov", "CurrentRatio", "AssetTurn", "PEG", "PE", "PB", "EV/EBIT", "EV/EBITDA", "PE*PB"]:
            if c in out.columns:
                out[c] = out[c].round(2)
        # Currency crores
        for c in ["MktCapCr", "NetDebtCr", "GrahamNum", "Price"]:
            if c in out.columns:
                out[c] = out[c].round(2)
        # Days
        for c in ["DebtorDays", "CCC"]:
            if c in out.columns:
                out[c] = out[c].round(1)
        return out

    return fmt_df(df), fmt_df(eligible)


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="NSE fundamental screener")
    p.add_argument("--universe", choices=["all","nifty500", "custom"],
                   default="nifty500", help="Universe of stocks to scan")
    p.add_argument(
        "--custom-file", help="CSV with a column symbol/ticker to use when --universe custom")
    p.add_argument("--workers", type=int, default=8,
                   help="Thread workers for fetching data")
    p.add_argument("--missing-policy", choices=["ignore", "fail"],
                   default="ignore", help="How to treat missing metrics in filters")
    p.add_argument("--limit", type=int,
                   help="Limit number of symbols for quick runs")
    p.add_argument("--out", default="nse_screen_fundamentals.csv",
                   help="Output CSV filename for eligible stocks")
    return p.parse_args(argv)


def main(argv: Optional[List[str]] = None) -> int:
    print(argv)
    args = parse_args(argv)
    print(args)
    t0 = time.time()
    all_df, eligible_df = run(
        args.universe, args.custom_file, args.workers, args.missing_policy, 2000)

    if all_df.empty:
        print("No data. Check connectivity or try a smaller universe.")
        return 1

    # Print eligible
    if eligible_df.empty:
        print("No eligible stocks match the full screen (with current data and missing-policy). Try relaxing criteria or using --missing-policy ignore.")
    else:
        print("\nEligible stocks:")
        # Wider display
        with pd.option_context('display.max_rows', None, 'display.max_columns', None, 'display.width', 240):
            print(eligible_df.to_string(index=False))
        eligible_df.to_csv(args.out, index=False)
        print(f"\nSaved eligible table to {args.out}")

    # Also save all for reference
    all_out = args.out.replace('.csv', '_all.csv')
    all_df.to_csv(all_out, index=False)
    print(f"Saved all metrics to {all_out}")

    dt = time.time() - t0
    print(
        f"\nDone in {dt:.1f}s | Universe size: {len(all_df)} | Eligible: {len(eligible_df)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
