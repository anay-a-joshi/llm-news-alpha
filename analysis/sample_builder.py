# ==============================================================================
# Name: Anay A. Joshi
# Date: December 14, 2026
# Course: MGT 6078 Finance and Investments, Group 5 Final Project
# File: sample_builder.py (turns the raw 2026 news panel into a clean, tradable sample)
# ==============================================================================

import re

import numpy as np
import pandas as pd

import config


# ------------------------------------------------------------------------------
# Helpers
# ------------------------------------------------------------------------------
# So, Alpaca names look like "Apple Inc. Common Stock", and the prompt reads better
# with just "Apple Inc.", so let's strip the share-class words.
SHARE_CLASS_WORDS = re.compile(
    r"\s+(Class [A-Z]\s+)?(Common Stock|Ordinary Shares|Common Shares|American Depositary Shares"
    r"|Depositary Shares|Sponsored ADR|ADR|Subordinate Voting Shares|Shares of Beneficial Interest"
    r"|Units?|Warrants?)\b.*$", flags=re.IGNORECASE)


def tidy_company_name(raw_name, fallback_ticker):
    if not isinstance(raw_name, str) or not raw_name.strip():
        return fallback_ticker
    trimmed_name = SHARE_CLASS_WORDS.sub("", raw_name.strip()).strip(" ,-")
    return trimmed_name if trimmed_name else fallback_ticker


# ------------------------------------------------------------------------------
# The builder
# ------------------------------------------------------------------------------
class HeadlineSampleBuilder:
    """Applies the paper's filters and gives every eligible headline a random scoring order."""

    def __init__(self, data_root):
        self.data_root = data_root
        self.filter_log = []

    def note_step(self, step_label, frame):
        self.filter_log.append((step_label, len(frame)))

    def load_inputs(self):
        # Let's read the three files the download scripts made.
        news_frame = pd.read_csv(self.data_root / config.NEWS_PANEL_FILE,
                                 parse_dates=["first_trade_date"], low_memory=False)
        price_frame = pd.read_csv(self.data_root / config.PRICE_FILE, parse_dates=["date"], low_memory=False)
        asset_frame = pd.read_csv(self.data_root / config.ASSET_FILE, low_memory=False)
        return news_frame, price_frame, asset_frame

    def build(self, news_frame, price_frame, asset_frame):
        working_news = news_frame.copy()
        working_news["headline"] = working_news["headline"].fillna("").astype(str).str.strip()
        self.note_step("Ticker-Headline Rows In The Panel", working_news)

        # Now I will keep only headlines about exactly one firm.
        if config.SINGLE_FIRM_ONLY:
            single_flag = working_news["single_firm_article"].astype(str).str.lower().isin(["true", "1"])
            working_news = working_news[single_flag]
        self.note_step("Single-Firm Headlines", working_news)

        working_news = working_news[(working_news["headline"].str.len() >= 10)
                                    & working_news["first_trade_date"].notna()]
        self.note_step("Headlines With Text And A Trade Date", working_news)

        # So, every stock needs a price on the trade date and a prior close of at least $5.
        price_view = price_frame.sort_values(["ticker", "date"]).drop_duplicates(["ticker", "date"], keep="last").copy()
        price_close_column = "raw_close" if "raw_close" in price_view.columns else "close"
        price_view["prior_close"] = price_view.groupby("ticker")[price_close_column].shift(1)
        price_view["prior_dollar_volume"] = price_view.groupby("ticker")["dollar_volume"].shift(1) \
            if "dollar_volume" in price_view.columns else np.nan
        price_keep = ["ticker", "date", "prior_close", "prior_dollar_volume"]
        for optional_column in ["shortable", "easy_to_borrow"]:
            if optional_column in price_view.columns:
                price_keep.append(optional_column)
        working_news = working_news.merge(price_view[price_keep].rename(columns={"date": "first_trade_date"}),
                                          on=["ticker", "first_trade_date"], how="inner")
        self.note_step("Headlines With A Price On The Trade Date", working_news)

        working_news = working_news[working_news["prior_close"] >= config.MIN_PRIOR_CLOSE]
        self.note_step("Prior Close At Least $5", working_news)

        # Let's attach a clean company name for the prompt.
        name_lookup = asset_frame.rename(columns={"symbol": "ticker"})[["ticker", "name"]].drop_duplicates("ticker")
        working_news = working_news.merge(name_lookup, on="ticker", how="left")
        working_news["company_name"] = [tidy_company_name(raw_name, ticker_text) for raw_name, ticker_text
                                        in zip(working_news["name"], working_news["ticker"])]

        # Finally, a fixed random order, so scoring the first N rows is always a random sample.
        order_maker = np.random.default_rng(config.PROJECT_SEED)
        working_news = working_news.reset_index(drop=True)
        working_news["scoring_order"] = order_maker.permutation(len(working_news))
        working_news = working_news.sort_values("scoring_order").reset_index(drop=True)
        working_news["row_id"] = working_news["article_id"].astype(str) + "_" + working_news["ticker"].astype(str)
        working_news = working_news.drop_duplicates("row_id")
        self.note_step("Final Eligible Headlines", working_news)

        keep_columns = ["row_id", "scoring_order", "article_id", "ticker", "company_name", "headline",
                        "created_at_ny", "news_timing", "first_trade_date", "prior_close", "prior_dollar_volume"]
        keep_columns += [optional_column for optional_column in ["shortable", "easy_to_borrow"]
                         if optional_column in working_news.columns]
        return working_news[keep_columns]
