# ==============================================================================
# Name: Anay A. Joshi
# Date: December 14, 2026
# Course: MGT 6078 Finance and Investments, Group 5 Final Project
# File: earnings_test.py (cash flow news test: does the news score predict earnings surprises?)
# ==============================================================================

import time

import numpy as np
import pandas as pd
import requests
import statsmodels.formula.api as smf

import config

TICKER_MAP_URL = "https://www.sec.gov/files/company_tickers.json"
FRAMES_URL = "https://data.sec.gov/api/xbrl/frames/us-gaap/{concept}/USD-per-shares/CY{year}Q{quarter}.json"
EPS_CONCEPTS = ["EarningsPerShareDiluted", "EarningsPerShareBasic"]


# ------------------------------------------------------------------------------
# Download helpers (SEC EDGAR, free, needs a name and email in the User-Agent)
# ------------------------------------------------------------------------------
class EdgarEpsFetcher:
    """Pulls quarterly EPS for every filer at once from the XBRL frames API."""

    def __init__(self, cache_folder, getter=None):
        self.cache_folder = cache_folder
        self.cache_folder.mkdir(parents=True, exist_ok=True)
        self.http_session = requests.Session()
        self.http_session.headers.update({"User-Agent": config.SEC_USER_AGENT})
        self.getter = getter or self.fetch_json

    def fetch_json(self, source_url):
        time.sleep(config.EDGAR_PAUSE_SECONDS)
        edgar_reply = self.http_session.get(source_url, timeout=60)
        if edgar_reply.status_code == 404:
            return None
        edgar_reply.raise_for_status()
        return edgar_reply.json()

    def ticker_to_cik(self):
        cache_path = self.cache_folder / "sec_ticker_map.csv"
        if cache_path.exists():
            return pd.read_csv(cache_path)
        raw_map = self.getter(TICKER_MAP_URL)
        map_frame = pd.DataFrame(raw_map.values()).rename(columns={"cik_str": "cik"})[["cik", "ticker"]]
        map_frame.to_csv(cache_path, index=False)
        return map_frame

    def quarter_eps(self, year_value, quarter_value):
        cache_path = self.cache_folder / f"eps_CY{year_value}Q{quarter_value}.csv"
        if cache_path.exists():
            return pd.read_csv(cache_path)
        # So, diluted EPS first, and basic EPS only where diluted is missing.
        concept_frames = []
        for concept_rank, concept_name in enumerate(EPS_CONCEPTS):
            frame_json = self.getter(FRAMES_URL.format(concept=concept_name, year=year_value, quarter=quarter_value))
            if not frame_json:
                continue
            concept_frame = pd.DataFrame(frame_json.get("data", []))
            if concept_frame.empty:
                continue
            concept_frame["concept_rank"] = concept_rank
            concept_frames.append(concept_frame[["cik", "end", "val", "concept_rank"]])
        if not concept_frames:
            return pd.DataFrame(columns=["cik", "end", "eps"])
        eps_frame = (pd.concat(concept_frames).sort_values("concept_rank").drop_duplicates("cik")
                     .rename(columns={"val": "eps"})[["cik", "end", "eps"]])
        eps_frame.to_csv(cache_path, index=False)
        return eps_frame


# ------------------------------------------------------------------------------
# The test
# ------------------------------------------------------------------------------
def build_surprise_panel(eps_fetcher, quarter_list, price_frame):
    # Let's compute a seasonal earnings surprise: (EPS this quarter - EPS same quarter last year) / price.
    cik_map = eps_fetcher.ticker_to_cik()
    surprise_rows = []
    for year_value, quarter_value in quarter_list:
        current_eps = eps_fetcher.quarter_eps(year_value, quarter_value)
        year_ago_eps = eps_fetcher.quarter_eps(year_value - 1, quarter_value).rename(columns={"eps": "eps_year_ago", "end": "end_year_ago"})
        quarter_panel = current_eps.merge(year_ago_eps, on="cik", how="inner").merge(cik_map, on="cik", how="inner")
        quarter_panel["quarter_end"] = pd.to_datetime(quarter_panel["end"])
        quarter_panel["quarter_label"] = f"{year_value}Q{quarter_value}"
        surprise_rows.append(quarter_panel)
    if not surprise_rows:
        return pd.DataFrame()
    surprise_panel = pd.concat(surprise_rows, ignore_index=True)

    # Now I will scale by the share price at the quarter end, using our own price file.
    close_column = "raw_close" if "raw_close" in price_frame.columns else "close"
    price_lookup = price_frame[["ticker", "date", close_column]].dropna().sort_values("date")
    surprise_panel = pd.merge_asof(surprise_panel.sort_values("quarter_end"),
                                   price_lookup.rename(columns={"date": "quarter_end", close_column: "quarter_end_price"}),
                                   on="quarter_end", by="ticker", direction="backward")
    surprise_panel = surprise_panel[surprise_panel["quarter_end_price"] >= config.MIN_PRIOR_CLOSE]
    surprise_panel["sue"] = (surprise_panel["eps"] - surprise_panel["eps_year_ago"]) / surprise_panel["quarter_end_price"]
    low_cut, high_cut = surprise_panel["sue"].quantile([0.01, 0.99])
    surprise_panel["sue"] = surprise_panel["sue"].clip(low_cut, high_cut) * 100   # in percent of price
    return surprise_panel


def news_vs_surprise(headline_panel, surprise_panel, score_columns):
    # So, two windows: news DURING the quarter (before results are public), which is the clean
    # predictive test, and news in the 45 days AFTER the quarter, when results come out.
    window_specs = {"During The Quarter (Before Results)": (-91, 0), "After Quarter End (Results Window)": (1, 45)}
    result_rows, regression_inputs = [], {}
    for window_label, (start_offset, end_offset) in window_specs.items():
        joined = headline_panel.merge(surprise_panel[["ticker", "quarter_end", "quarter_label", "sue"]], on="ticker", how="inner")
        day_gap = (joined["first_trade_date"] - joined["quarter_end"]).dt.days
        joined = joined[(day_gap >= start_offset) & (day_gap <= end_offset)]
        firm_quarter = joined.groupby(["ticker", "quarter_label"]).agg(
            {**{score_column: "mean" for score_column in score_columns}, "sue": "first", "row_id": "count"}).reset_index()
        firm_quarter = firm_quarter.rename(columns={"row_id": "headline_count"})
        regression_inputs[window_label] = firm_quarter
        for score_column in score_columns:
            model_data = firm_quarter.dropna(subset=[score_column, "sue"])
            if len(model_data) < 30 or model_data["quarter_label"].nunique() < 1:
                continue
            formula_text = f"sue ~ {score_column}" + (" + C(quarter_label)" if model_data["quarter_label"].nunique() > 1 else "")
            surprise_fit = smf.ols(formula_text, data=model_data).fit(cov_type="HC1")
            result_rows.append({"window": window_label, "score": score_column, "firm_quarters": len(model_data),
                                "slope_pct_of_price": surprise_fit.params[score_column],
                                "t_stat": surprise_fit.tvalues[score_column],
                                "corr": model_data[score_column].corr(model_data["sue"], method="spearman")})
    return pd.DataFrame(result_rows), regression_inputs
