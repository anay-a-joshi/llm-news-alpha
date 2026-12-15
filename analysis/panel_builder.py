# ==============================================================================
# Name: Anay A. Joshi
# Date: December 14, 2026
# Course: MGT 6078 Finance and Investments, Group 5 Final Project
# File: panel_builder.py (joins scores, timing and prices into one trade-ready panel)
# ==============================================================================

import numpy as np
import pandas as pd

import config
from llm_scorer import model_slug_of


# ------------------------------------------------------------------------------
# Helpers
# ------------------------------------------------------------------------------
def load_model_scores(results_folder):
    # Let's pick up whichever model score files exist, one column per model.
    merged_scores = None
    for model_tag, score_column in config.SCORE_COLUMNS.items():
        score_path = results_folder / config.SCORE_FILE_PATTERN.format(model_slug=model_slug_of(model_tag))
        if not score_path.exists():
            continue
        model_frame = pd.read_csv(score_path, usecols=["row_id", "llm_score"]).drop_duplicates("row_id")
        model_frame = model_frame.rename(columns={"llm_score": score_column})
        merged_scores = model_frame if merged_scores is None else merged_scores.merge(model_frame, on="row_id", how="outer")
    baseline_path = results_folder / "baseline_scores.csv"
    if baseline_path.exists():
        baseline_frame = pd.read_csv(baseline_path)
        merged_scores = baseline_frame if merged_scores is None else merged_scores.merge(baseline_frame, on="row_id", how="left")
    return merged_scores


# ------------------------------------------------------------------------------
# The panel
# ------------------------------------------------------------------------------
class TradePanelBuilder:
    """Turns each scored headline into a tradable position with the paper's timing."""

    def __init__(self, price_frame):
        # So, the price file can hold the same stock and day twice (feed fallback), so let's keep one row each.
        self.price_frame = (price_frame.sort_values(["ticker", "date"]).drop_duplicates(["ticker", "date"], keep="last")
                            .reset_index(drop=True))
        self.trading_days = pd.DatetimeIndex(sorted(self.price_frame["date"].unique()))
        self.day_number = pd.Series(np.arange(len(self.trading_days)), index=self.trading_days)

    def shift_days(self, date_series, step_count):
        # So, moving k trading days forward is just moving k positions in the calendar.
        position_now = self.day_number.reindex(date_series.values).to_numpy()
        target_position = position_now + step_count
        valid_mask = (~np.isnan(position_now)) & (target_position >= 0) & (target_position < len(self.trading_days))
        shifted_dates = pd.Series(pd.NaT, index=date_series.index, dtype="datetime64[ns]")
        shifted_dates[valid_mask] = self.trading_days[target_position[valid_mask].astype(int)]
        return shifted_dates

    def build(self, eligible_frame, score_frame):
        headline_panel = eligible_frame.merge(score_frame, on="row_id", how="inner")
        headline_panel["first_trade_date"] = pd.to_datetime(headline_panel["first_trade_date"])

        # Now I will apply the paper's timing: overnight news is bought at the open and
        # sold at the close; news during the session is bought at that close and held a day.
        is_overnight = headline_panel["news_timing"].eq("overnight")
        headline_panel["holding_date"] = headline_panel["first_trade_date"]
        headline_panel.loc[~is_overnight, "holding_date"] = self.shift_days(
            headline_panel.loc[~is_overnight, "first_trade_date"], 1)
        headline_panel["return_window"] = np.where(is_overnight, "open_to_close", "close_to_close")
        headline_panel = headline_panel.dropna(subset=["holding_date"])

        price_slice = self.price_frame[["ticker", "date", "ret_oc", "ret_cc", "ret_overnight"]].rename(
            columns={"date": "holding_date"})
        headline_panel = headline_panel.merge(price_slice, on=["ticker", "holding_date"], how="inner")
        headline_panel["trade_return"] = np.where(headline_panel["return_window"].eq("open_to_close"),
                                                  headline_panel["ret_oc"], headline_panel["ret_cc"])
        # In my opinion, the overnight gap is worth keeping: it is the part nobody could trade.
        headline_panel["untradable_gap"] = np.where(headline_panel["return_window"].eq("open_to_close"),
                                                    headline_panel["ret_overnight"], np.nan)
        headline_panel = headline_panel.replace([np.inf, -np.inf], np.nan).dropna(subset=["trade_return"])
        # So, absurd prints (bad ticks, splits) are trimmed the same way for every model.
        headline_panel = headline_panel[headline_panel["trade_return"].abs() < 0.5]
        return headline_panel

    @staticmethod
    def to_positions(headline_panel, score_columns):
        # Finally, one position per stock, day and window: the average score of its headlines.
        group_keys = ["ticker", "holding_date", "return_window"]
        aggregation_plan = {score_column: "mean" for score_column in score_columns}
        aggregation_plan.update({"trade_return": "first", "untradable_gap": "first", "prior_dollar_volume": "first",
                                 "prior_close": "first", "first_trade_date": "first", "row_id": "count"})
        position_frame = headline_panel.groupby(group_keys, as_index=False).agg(aggregation_plan)
        return position_frame.rename(columns={"row_id": "headline_count"})
