# ==============================================================================
# Name: Anay A. Joshi
# Date: December 14, 2026
# Course: MGT 6078 Finance and Investments, Group 5 Final Project
# File: ml_models.py (walk-forward Elastic Net, gradient-boosted trees and an NN3 network)
# ==============================================================================

import numpy as np
import pandas as pd
from sklearn.linear_model import ElasticNetCV
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import config
from backtester import newey_west_mean, performance_summary


# ------------------------------------------------------------------------------
# Features
# ------------------------------------------------------------------------------
def add_market_features(position_frame, price_frame, vix_frame):
    # Let's add the firm traits the paper's theory says should matter: size, liquidity, past returns.
    feature_frame = position_frame.copy()
    price_view = price_frame[["ticker", "date", "ret_cc"]].sort_values(["ticker", "date"]).copy()
    price_view["past_1d_return"] = price_view.groupby("ticker")["ret_cc"].shift(1)
    price_view["past_5d_return"] = price_view.groupby("ticker")["ret_cc"].transform(
        lambda daily: (1 + daily.shift(1)).rolling(5, min_periods=3).apply(np.prod, raw=True) - 1)
    feature_frame = feature_frame.merge(price_view[["ticker", "date", "past_1d_return", "past_5d_return"]].rename(
        columns={"date": "first_trade_date"}), on=["ticker", "first_trade_date"], how="left")
    feature_frame["log_dollar_volume"] = np.log1p(feature_frame["prior_dollar_volume"].clip(lower=0))
    feature_frame["log_price"] = np.log(feature_frame["prior_close"].clip(lower=0.01))
    feature_frame["news_before_open"] = feature_frame["return_window"].eq("open_to_close").astype(float)
    feature_frame["log_headline_count"] = np.log(feature_frame["headline_count"])
    if vix_frame is not None and not vix_frame.empty:
        vix_lookup = vix_frame.set_index("date")["vix"].sort_index().ffill().shift(1)
        feature_frame["prior_vix"] = vix_lookup.reindex(feature_frame["holding_date"]).values
    return feature_frame


# ------------------------------------------------------------------------------
# The model zoo
# ------------------------------------------------------------------------------
def make_models(random_seed=config.PROJECT_SEED):
    model_zoo = {"Elastic Net": make_pipeline(StandardScaler(), ElasticNetCV(l1_ratio=[0.1, 0.5, 0.9], cv=3,
                                                                             random_state=random_seed, max_iter=5000))}
    try:
        from lightgbm import LGBMRegressor
        model_zoo["LightGBM"] = LGBMRegressor(n_estimators=300, learning_rate=0.03, num_leaves=15, min_child_samples=100,
                                              subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
                                              random_state=random_seed, verbose=-1)
    except Exception:
        # So, if LightGBM cannot load on this Mac, the same kind of model comes from scikit-learn.
        from sklearn.ensemble import HistGradientBoostingRegressor
        model_zoo["Boosted Trees"] = HistGradientBoostingRegressor(max_leaf_nodes=15, learning_rate=0.03, max_iter=300,
                                                                   min_samples_leaf=100, random_state=random_seed)
    # So, NN3 is an ensemble of five small networks (32, 16, 8), averaged, like Gu, Kelly and Xiu.
    model_zoo["NN3"] = [make_pipeline(StandardScaler(), MLPRegressor(hidden_layer_sizes=config.ML_HIDDEN_LAYERS, alpha=1e-3,
                                                                     learning_rate_init=1e-3, early_stopping=True,
                                                                     max_iter=200, random_state=random_seed + member))
                        for member in range(config.ML_ENSEMBLE_SIZE)]
    return model_zoo


def fit_and_predict(model_object, train_x, train_y, test_x):
    if isinstance(model_object, list):
        return np.mean([member.fit(train_x, train_y).predict(test_x) for member in model_object], axis=0)
    return model_object.fit(train_x, train_y).predict(test_x)


# ------------------------------------------------------------------------------
# Walk-forward evaluation
# ------------------------------------------------------------------------------
def walk_forward(feature_frame, feature_columns, first_test_month_index=2):
    # Now I will train on every month before the test month and never look ahead.
    model_frame = feature_frame.dropna(subset=feature_columns + ["trade_return"]).copy()
    model_frame["month"] = model_frame["holding_date"].dt.to_period("M")
    month_list = sorted(model_frame["month"].unique())
    target_bps = model_frame["trade_return"] * 1e4
    prediction_store = {}
    importance_rows = []
    for month_position in range(first_test_month_index, len(month_list)):
        train_mask = model_frame["month"] < month_list[month_position]
        test_mask = model_frame["month"] == month_list[month_position]
        if train_mask.sum() < 500 or test_mask.sum() == 0:
            continue
        for model_name, model_object in make_models().items():
            predicted_values = fit_and_predict(model_object, model_frame.loc[train_mask, feature_columns].values,
                                               target_bps[train_mask].values, model_frame.loc[test_mask, feature_columns].values)
            prediction_store.setdefault(model_name, []).append(pd.Series(predicted_values, index=model_frame.index[test_mask]))
            # In my opinion, SHAP values are the honest way to say what the trees learned.
            if model_name == "LightGBM":
                shap_values = model_object.booster_.predict(model_frame.loc[test_mask, feature_columns].values, pred_contrib=True)
                importance_rows.append(pd.Series(np.abs(shap_values[:, :-1]).mean(axis=0), index=feature_columns))

    summary_rows = []
    for model_name, prediction_parts in prediction_store.items():
        predictions = pd.concat(prediction_parts)
        realized = target_bps.loc[predictions.index]
        # So, out-of-sample R squared is measured against a forecast of zero, as in Gu, Kelly and Xiu.
        oos_r_squared = 1 - ((realized - predictions) ** 2).sum() / (realized ** 2).sum()
        eval_frame = pd.DataFrame({"date": model_frame.loc[predictions.index, "holding_date"], "pred": predictions,
                                   "ret": model_frame.loc[predictions.index, "trade_return"]})
        daily_ic = eval_frame.groupby("date").apply(
            lambda one_day: one_day["pred"].corr(one_day["ret"], method="spearman") if len(one_day) > 10 else np.nan,
            include_groups=False).dropna()
        eval_frame["tercile"] = eval_frame.groupby("date")["pred"].rank(pct=True)
        tercile_spread = (eval_frame[eval_frame["tercile"] > 2 / 3].groupby("date")["ret"].mean()
                          - eval_frame[eval_frame["tercile"] <= 1 / 3].groupby("date")["ret"].mean()).dropna()
        spread_stats = performance_summary(tercile_spread)
        ic_mean, ic_t = newey_west_mean(daily_ic)
        summary_rows.append({"model": model_name, "test_positions": len(predictions), "oos_r2_pct": oos_r_squared * 100,
                             "rank_ic": ic_mean, "ic_t": ic_t, "ls_mean_bps": spread_stats.get("mean_bps"),
                             "ls_sharpe": spread_stats.get("sharpe"), "ls_t": spread_stats.get("t_stat")})
    importance_table = (pd.concat(importance_rows, axis=1).mean(axis=1).sort_values(ascending=False).rename("mean_abs_shap_bps")
                        .reset_index().rename(columns={"index": "feature"}) if importance_rows else pd.DataFrame())
    return pd.DataFrame(summary_rows), importance_table
