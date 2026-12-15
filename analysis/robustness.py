# ==============================================================================
# Name: Anay A. Joshi
# Date: December 14, 2026
# Course: MGT 6078 Finance and Investments, Group 5 Final Project
# File: robustness.py (subsamples, frequency, signal decay and the untradable gap)
# ==============================================================================

import numpy as np
import pandas as pd

import config
from backtester import daily_long_short, newey_west_mean, performance_summary


# ------------------------------------------------------------------------------
# Subsample analysis
# ------------------------------------------------------------------------------
def subsample_table(position_frame, score_column, vix_frame):
    # Let's split the sample in the ways the guideline asks for and rerun the same portfolio.
    working_positions = position_frame.copy()
    split_rules = {}

    sorted_days = np.sort(working_positions["holding_date"].unique())
    halfway_day = sorted_days[len(sorted_days) // 2]
    split_rules["First Half Of Sample"] = working_positions["holding_date"] < halfway_day
    split_rules["Second Half Of Sample"] = working_positions["holding_date"] >= halfway_day

    # So, VIX is taken from the day before the trade, so the split uses no future data.
    if vix_frame is not None and not vix_frame.empty:
        vix_lookup = vix_frame.set_index("date")["vix"].sort_index().ffill().shift(1)
        working_positions["prior_vix"] = vix_lookup.reindex(working_positions["holding_date"]).values
        median_vix = np.nanmedian(vix_lookup.reindex(sorted_days).values)
        split_rules[f"Calm Markets (VIX Below {median_vix:.1f})"] = working_positions["prior_vix"] < median_vix
        split_rules[f"Stressed Markets (VIX At Or Above {median_vix:.1f})"] = working_positions["prior_vix"] >= median_vix

    split_rules["News Before The Open (Open To Close)"] = working_positions["return_window"].eq("open_to_close")
    split_rules["News During The Session (Close To Close)"] = working_positions["return_window"].eq("close_to_close")

    # In my opinion, size is the most important split: the paper says the edge lives in small stocks.
    liquidity_rank = working_positions.groupby("holding_date")["prior_dollar_volume"].rank(pct=True)
    split_rules["Small And Illiquid (Bottom Third)"] = liquidity_rank <= 1 / 3
    split_rules["Middle Third"] = (liquidity_rank > 1 / 3) & (liquidity_rank <= 2 / 3)
    split_rules["Large And Liquid (Top Third)"] = liquidity_rank > 2 / 3

    table_rows = []
    for split_label, split_mask in split_rules.items():
        split_portfolio = daily_long_short(working_positions[split_mask.fillna(False)], score_column)
        split_stats = performance_summary(split_portfolio["long_short"]) if not split_portfolio.empty else {"days": 0}
        split_stats["subsample"] = split_label
        table_rows.append(split_stats)
    return pd.DataFrame(table_rows)


# ------------------------------------------------------------------------------
# Frequency of observation: daily versus weekly
# ------------------------------------------------------------------------------
def weekly_long_short(position_frame, score_column, price_frame):
    # Now I will average each stock's news score over a week and hold it the whole next week.
    scored_positions = position_frame.dropna(subset=[score_column]).copy()
    scored_positions["week_start"] = scored_positions["holding_date"].dt.to_period("W-FRI").dt.start_time
    weekly_scores = scored_positions.groupby(["ticker", "week_start"])[score_column].mean().reset_index()

    weekly_prices = price_frame[["ticker", "date", "ret_cc"]].dropna().copy()
    weekly_prices["week_start"] = weekly_prices["date"].dt.to_period("W-FRI").dt.start_time
    weekly_returns = weekly_prices.groupby(["ticker", "week_start"])["ret_cc"].apply(lambda daily: (1 + daily).prod() - 1).reset_index()
    weekly_returns["week_start"] = weekly_returns["week_start"] - pd.Timedelta(days=7)   # next week's return, lined up

    weekly_panel = weekly_scores.merge(weekly_returns, on=["ticker", "week_start"], how="inner")
    weekly_panel = weekly_panel[weekly_panel["ret_cc"].abs() < 1.0]
    long_leg = weekly_panel[weekly_panel[score_column] > 0].groupby("week_start")["ret_cc"].mean()
    short_leg = weekly_panel[weekly_panel[score_column] < 0].groupby("week_start")["ret_cc"].mean()
    weekly_series = (long_leg - short_leg).dropna()
    return weekly_series, performance_summary(weekly_series, periods_per_year=52)


# ------------------------------------------------------------------------------
# Signal decay and the event-time path (discount rate vs cash flow evidence)
# ------------------------------------------------------------------------------
def event_time_paths(position_frame, score_column, price_frame, trading_days):
    # So, for each position I follow the stock from 3 days before to 10 days after the news.
    day_index = pd.Series(np.arange(len(trading_days)), index=trading_days)
    daily_returns = price_frame.set_index(["ticker", "date"])["ret_cc"]
    scored_positions = position_frame.dropna(subset=[score_column])
    scored_positions = scored_positions[scored_positions[score_column] != 0]
    base_position = day_index.reindex(scored_positions["holding_date"]).to_numpy()

    path_rows = []
    for event_day in range(-config.PRE_NEWS_DAYS, config.DECAY_HORIZON_DAYS + 1):
        if event_day == 0:
            event_returns = scored_positions["trade_return"].to_numpy()
        else:
            target_position = base_position + event_day
            in_range = (target_position >= 0) & (target_position < len(trading_days))
            target_dates = np.full(len(scored_positions), np.datetime64("NaT"), dtype="datetime64[ns]")
            target_dates[in_range] = trading_days[target_position[in_range].astype(int)]
            lookup_keys = pd.MultiIndex.from_arrays([scored_positions["ticker"].to_numpy(), target_dates])
            event_returns = daily_returns.reindex(lookup_keys).to_numpy()
        event_slice = pd.DataFrame({"date": scored_positions["holding_date"].to_numpy(),
                                    "score": scored_positions[score_column].to_numpy(), "ret": event_returns}).dropna()
        event_slice = event_slice[event_slice["ret"].abs() < 0.5]
        # Let's measure the daily long-short spread and the rank information coefficient.
        daily_spread = (event_slice[event_slice["score"] > 0].groupby("date")["ret"].mean()
                        - event_slice[event_slice["score"] < 0].groupby("date")["ret"].mean()).dropna()
        spread_mean, spread_t = newey_west_mean(daily_spread)
        daily_ic = event_slice.groupby("date").apply(
            lambda one_day: one_day["score"].corr(one_day["ret"], method="spearman") if len(one_day) > 10 else np.nan,
            include_groups=False).dropna()
        ic_mean, ic_t = newey_west_mean(daily_ic)
        path_rows.append({"event_day": event_day, "spread_bps": spread_mean * 1e4 if pd.notna(spread_mean) else np.nan,
                          "spread_t": spread_t, "rank_ic": ic_mean, "ic_t": ic_t})
    path_frame = pd.DataFrame(path_rows)
    after_news = path_frame["event_day"] >= 0
    path_frame["cumulative_spread_bps"] = np.where(after_news, path_frame["spread_bps"].where(after_news).cumsum(), np.nan)
    return path_frame


def untradable_gap_summary(position_frame, score_column):
    # In my opinion, this is the Anthropic IPO lesson in numbers: how much of the move
    # happened overnight, before anyone could trade, versus after the open.
    open_positions = position_frame[position_frame["return_window"].eq("open_to_close")].dropna(subset=[score_column, "untradable_gap"])
    open_positions = open_positions[open_positions["untradable_gap"].abs() < 0.5]
    gap_rows = []
    for side_label, side_mask in [("Good News (Score > 0)", open_positions[score_column] > 0),
                                  ("Bad News (Score < 0)", open_positions[score_column] < 0)]:
        side_slice = open_positions[side_mask]
        gap_rows.append({"side": side_label, "positions": len(side_slice),
                         "overnight_gap_bps": side_slice["untradable_gap"].mean() * 1e4,
                         "open_to_close_bps": side_slice["trade_return"].mean() * 1e4})
    return pd.DataFrame(gap_rows)
