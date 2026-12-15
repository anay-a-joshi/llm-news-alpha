# ==============================================================================
# Name: Anay A. Joshi
# Date: December 14, 2026
# Course: MGT 6078 Finance and Investments, Group 5 Final Project
# File: backtester.py (long-short portfolios, costs, factor alphas and Fama-MacBeth)
# ==============================================================================

import numpy as np
import pandas as pd
import statsmodels.api as sm

import config


# ------------------------------------------------------------------------------
# Statistics helpers
# ------------------------------------------------------------------------------
def newey_west_mean(return_series, lag_count=config.NEWEY_WEST_LAGS):
    clean_series = pd.Series(return_series).dropna()
    if len(clean_series) < 5:
        return np.nan, np.nan
    mean_fit = sm.OLS(clean_series.values, np.ones(len(clean_series))).fit(
        cov_type="HAC", cov_kwds={"maxlags": lag_count})
    return float(mean_fit.params[0]), float(mean_fit.tvalues[0])


def performance_summary(return_series, periods_per_year=config.TRADING_DAYS_PER_YEAR):
    clean_series = pd.Series(return_series).dropna()
    if clean_series.empty:
        return {"days": 0}
    mean_value, mean_tstat = newey_west_mean(clean_series)
    volatility_value = clean_series.std(ddof=1)
    wealth_path = (1 + clean_series).cumprod()
    return {
        "days": int(len(clean_series)),
        "mean_bps": mean_value * 1e4,
        "t_stat": mean_tstat,
        "sharpe": mean_value / volatility_value * np.sqrt(periods_per_year) if volatility_value > 0 else np.nan,
        "annual_return_pct": ((1 + clean_series).prod() ** (periods_per_year / len(clean_series)) - 1) * 100,
        "annual_vol_pct": volatility_value * np.sqrt(periods_per_year) * 100,
        "max_drawdown_pct": float((wealth_path / wealth_path.cummax() - 1).min() * 100),
        "hit_rate": float((clean_series > 0).mean()),
        "total_return_pct": float((wealth_path.iloc[-1] - 1) * 100),
    }


# ------------------------------------------------------------------------------
# Portfolios
# ------------------------------------------------------------------------------
def daily_long_short(position_frame, score_column, date_column="holding_date"):
    # Let's go long every stock with good news and short every stock with bad news, equal weight.
    usable_positions = position_frame.dropna(subset=[score_column, "trade_return"])
    long_side = usable_positions[usable_positions[score_column] > 0].groupby(date_column)["trade_return"].agg(["mean", "size"])
    short_side = usable_positions[usable_positions[score_column] < 0].groupby(date_column)["trade_return"].agg(["mean", "size"])
    portfolio_frame = long_side.join(short_side, how="inner", lsuffix="_long", rsuffix="_short")
    portfolio_frame = portfolio_frame[(portfolio_frame["size_long"] >= config.MIN_STOCKS_PER_LEG)
                                      & (portfolio_frame["size_short"] >= config.MIN_STOCKS_PER_LEG)]
    portfolio_frame = portfolio_frame.rename(columns={"mean_long": "long_return", "mean_short": "short_return",
                                                      "size_long": "long_count", "size_short": "short_count"})
    portfolio_frame["long_short"] = portfolio_frame["long_return"] - portfolio_frame["short_return"]
    portfolio_frame.index.name = "date"
    return portfolio_frame.sort_index()


def cost_table(long_short_series):
    # So, the book is fully rebuilt every day: each leg is opened and closed, which is
    # four one-way trades per dollar of long-short, so net = gross minus 4 times the cost.
    table_rows = []
    for cost_bps in config.COST_GRID_BPS:
        net_series = long_short_series - 4 * cost_bps / 1e4
        net_stats = performance_summary(net_series)
        table_rows.append({"one_way_cost_bps": cost_bps, "net_mean_bps": net_stats["mean_bps"],
                           "net_sharpe": net_stats["sharpe"], "net_annual_return_pct": net_stats["annual_return_pct"]})
    break_even_bps = long_short_series.mean() * 1e4 / 4
    return pd.DataFrame(table_rows), break_even_bps


# ------------------------------------------------------------------------------
# Factor regressions (the "alternative stories" check)
# ------------------------------------------------------------------------------
FACTOR_MODELS = {
    "CAPM": ["Mkt-RF"],
    "FF3": ["Mkt-RF", "SMB", "HML"],
    "FF5": ["Mkt-RF", "SMB", "HML", "RMW", "CMA"],
    "FF5 + MOM": ["Mkt-RF", "SMB", "HML", "RMW", "CMA", "Mom"],
    "FF5 + MOM + REV": ["Mkt-RF", "SMB", "HML", "RMW", "CMA", "Mom", "ST_Rev"],
    "q5": ["q_R_MKT", "q_R_ME", "q_R_IA", "q_R_ROE", "q_R_EG"],
}


def factor_alphas(long_short_series, factor_frame):
    # Now I will regress the daily long-short return (in percent) on each factor model.
    regression_input = pd.DataFrame({"ls_pct": long_short_series * 100})
    regression_input.index = pd.to_datetime(regression_input.index)
    regression_input = regression_input.join(factor_frame.set_index("date"), how="inner")
    result_rows = []
    for model_label, factor_names in FACTOR_MODELS.items():
        if not set(factor_names).issubset(regression_input.columns):
            result_rows.append({"model": model_label, "days": 0, "note": "factor data not available for this window"})
            continue
        model_data = regression_input[["ls_pct"] + factor_names].dropna()
        if len(model_data) < 20:
            result_rows.append({"model": model_label, "days": len(model_data), "note": "too few overlapping days"})
            continue
        model_fit = sm.OLS(model_data["ls_pct"], sm.add_constant(model_data[factor_names])).fit(
            cov_type="HAC", cov_kwds={"maxlags": config.NEWEY_WEST_LAGS})
        result_row = {"model": model_label, "days": len(model_data), "alpha_bps": model_fit.params["const"] * 100,
                      "alpha_t": model_fit.tvalues["const"], "r_squared": model_fit.rsquared, "note": ""}
        for factor_name in factor_names:
            result_row[f"beta_{factor_name}"] = model_fit.params[factor_name]
            result_row[f"t_{factor_name}"] = model_fit.tvalues[factor_name]
        result_rows.append(result_row)
    return pd.DataFrame(result_rows)


# ------------------------------------------------------------------------------
# Fama-MacBeth predictive regressions
# ------------------------------------------------------------------------------
def fama_macbeth(position_frame, regressor_columns, minimum_names=20):
    # So, each day I run one cross-sectional regression, then average the slopes over time.
    daily_slopes = []
    for holding_day, day_slice in position_frame.dropna(subset=regressor_columns + ["trade_return"]).groupby("holding_date"):
        if len(day_slice) < minimum_names or day_slice[regressor_columns].nunique().min() < 2:
            continue
        day_fit = sm.OLS(day_slice["trade_return"] * 1e4, sm.add_constant(day_slice[regressor_columns], has_constant="add")).fit()
        slope_row = day_fit.params.to_dict()
        slope_row["r_squared"] = day_fit.rsquared
        slope_row["date"] = holding_day
        daily_slopes.append(slope_row)
    slope_frame = pd.DataFrame(daily_slopes)
    if slope_frame.empty:
        return pd.DataFrame()
    summary_rows = []
    for coefficient_name in ["const"] + regressor_columns:
        coefficient_mean, coefficient_t = newey_west_mean(slope_frame[coefficient_name])
        summary_rows.append({"variable": coefficient_name, "coef_bps": coefficient_mean, "t_stat": coefficient_t})
    summary_rows.append({"variable": "avg_r_squared", "coef_bps": slope_frame["r_squared"].mean(), "t_stat": np.nan})
    summary_rows.append({"variable": "days", "coef_bps": len(slope_frame), "t_stat": np.nan})
    return pd.DataFrame(summary_rows)
