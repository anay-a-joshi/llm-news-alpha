# ==============================================================================
# Name: Anay A. Joshi
# Date: December 14, 2026
# Course: MGT 6078 Finance and Investments, Group 5 Final Project
# File: analysis_runner.py (runs every test and saves every table, figure and number)
# ==============================================================================

import json

import numpy as np
import pandas as pd

import config
import figures
from backtester import cost_table, daily_long_short, factor_alphas, fama_macbeth, performance_summary
from ml_models import add_market_features, walk_forward
from panel_builder import TradePanelBuilder, load_model_scores
from robustness import event_time_paths, subsample_table, untradable_gap_summary, weekly_long_short


# ------------------------------------------------------------------------------
# Helpers
# ------------------------------------------------------------------------------
def load_market_files(data_root):
    price_frame = pd.read_csv(data_root / config.PRICE_FILE, parse_dates=["date"], low_memory=False)
    price_frame = price_frame.sort_values(["ticker", "date"]).drop_duplicates(["ticker", "date"], keep="last").reset_index(drop=True)
    factor_frame = pd.read_csv(data_root / config.FACTOR_FILE, parse_dates=["date"])
    vix_path = data_root / config.VIX_FILE
    vix_frame = pd.read_csv(vix_path, parse_dates=["date"]) if vix_path.exists() else factor_frame[["date", "vix"]]
    return price_frame, factor_frame, vix_frame.dropna()


def to_jsonable(raw_value):
    if isinstance(raw_value, dict):
        return {key_text: to_jsonable(inner_value) for key_text, inner_value in raw_value.items()}
    if isinstance(raw_value, (list, tuple)):
        return [to_jsonable(inner_value) for inner_value in raw_value]
    if isinstance(raw_value, (np.integer,)):
        return int(raw_value)
    if isinstance(raw_value, (np.floating, float)):
        return None if not np.isfinite(raw_value) else float(raw_value)
    if isinstance(raw_value, pd.Timestamp):
        return str(raw_value.date())
    return raw_value


# ------------------------------------------------------------------------------
# The runner
# ------------------------------------------------------------------------------
class StudyRunner:
    """One object that owns the data and produces every result in the report."""

    def __init__(self, data_root, show_progress=print):
        self.data_root = data_root
        self.show_progress = show_progress
        self.table_folder = config.RESULTS_HOME / "tables"
        self.figure_folder = config.RESULTS_HOME / "figures"
        self.table_folder.mkdir(parents=True, exist_ok=True)
        self.figure_folder.mkdir(parents=True, exist_ok=True)
        self.summary = {}

    def save_table(self, table_frame, file_stem):
        table_frame.to_csv(self.table_folder / f"{file_stem}.csv", index=False)

    def prepare(self):
        # Let's load everything and build the trade-ready panel once.
        self.price_frame, self.factor_frame, self.vix_frame = load_market_files(self.data_root)
        eligible_frame = pd.read_csv(config.RESULTS_HOME / config.ELIGIBLE_PANEL_NAME, low_memory=False)
        score_frame = load_model_scores(config.RESULTS_HOME)
        if score_frame is None:
            raise FileNotFoundError("Oops! No score files yet. Run --stage score first.")
        self.panel_builder = TradePanelBuilder(self.price_frame)
        self.headline_panel = self.panel_builder.build(eligible_frame, score_frame)
        self.score_columns = [score_column for score_column in list(config.SCORE_COLUMNS.values()) + list(config.BASELINE_COLUMNS.values())
                              if score_column in self.headline_panel.columns and self.headline_panel[score_column].notna().any()]
        self.llm_columns = [score_column for score_column in config.SCORE_COLUMNS.values() if score_column in self.score_columns]
        self.position_frame = TradePanelBuilder.to_positions(self.headline_panel, self.score_columns)
        # So, the primary signal is the biggest model that covers most of the sample.
        coverage = {score_column: self.headline_panel[score_column].notna().mean() for score_column in self.llm_columns}
        best_coverage = max(coverage.values())
        self.primary_column = [score_column for score_column in self.llm_columns if coverage[score_column] >= 0.8 * best_coverage][-1]
        self.summary["primary_signal"] = figures.nice_label(self.primary_column)
        self.summary["coverage"] = {figures.nice_label(score_column): int(self.headline_panel[score_column].notna().sum())
                                    for score_column in self.score_columns}

    def summary_statistics(self):
        # Now I will build the summary statistics table the guideline asks for.
        headline_panel = self.headline_panel
        stats_rows = [
            ("Scored Headlines", len(headline_panel)),
            ("Firms", headline_panel["ticker"].nunique()),
            ("Trading Days", headline_panel["holding_date"].nunique()),
            ("Stock-Day Positions", len(self.position_frame)),
            ("Share Released Before The Open", headline_panel["return_window"].eq("open_to_close").mean()),
            ("Headlines Per Firm (Median)", headline_panel.groupby("ticker").size().median()),
            ("Prior Close, Median ($)", headline_panel["prior_close"].median()),
            ("Prior Dollar Volume, Median ($ Millions)", headline_panel["prior_dollar_volume"].median() / 1e6),
            ("Trade Return, Mean (bps)", headline_panel["trade_return"].mean() * 1e4),
            ("Trade Return, Std Dev (bps)", headline_panel["trade_return"].std() * 1e4),
        ]
        stats_frame = pd.DataFrame(stats_rows, columns=["statistic", "value"])
        self.save_table(stats_frame, "table1_summary_statistics")
        self.summary["summary_statistics"] = dict(stats_rows)
        self.summary["sample_window"] = [str(headline_panel["holding_date"].min().date()), str(headline_panel["holding_date"].max().date())]

        mix_rows = []
        for score_column in self.score_columns:
            score_values = headline_panel[score_column].dropna()
            mix_rows.append({"label": figures.nice_label(score_column), "headlines": len(score_values),
                             "good": float((score_values > 0).mean()), "neutral": float((score_values == 0).mean()),
                             "bad": float((score_values < 0).mean())})
        self.save_table(pd.DataFrame(mix_rows), "table2_answer_mix")
        self.summary["answer_mix"] = mix_rows
        # In my opinion, agreement between models says a lot about how "obvious" the news is.
        agreement_rows = []
        for first_index, first_column in enumerate(self.score_columns):
            for second_column in self.score_columns[first_index + 1:]:
                both_scored = headline_panel[[first_column, second_column]].dropna()
                if len(both_scored) > 50:
                    agreement_rows.append({"pair": f"{figures.nice_label(first_column)} vs {figures.nice_label(second_column)}",
                                           "agreement": float((np.sign(both_scored[first_column]) == np.sign(both_scored[second_column])).mean()),
                                           "headlines": len(both_scored)})
        self.save_table(pd.DataFrame(agreement_rows), "table2b_model_agreement")
        figures.plot_answer_mix(mix_rows, self.figure_folder / "fig2_answer_mix.png", 2)

    def main_portfolios(self):
        # So, the headline result: one daily long-short portfolio per signal, before and after costs.
        result_rows, self.portfolios, cost_frames = [], {}, {}
        for score_column in self.score_columns:
            portfolio_frame = daily_long_short(self.position_frame, score_column)
            if portfolio_frame.empty:
                continue
            self.portfolios[score_column] = portfolio_frame
            long_short_stats = performance_summary(portfolio_frame["long_short"])
            long_leg_stats = performance_summary(portfolio_frame["long_return"])
            short_leg_stats = performance_summary(-portfolio_frame["short_return"])
            cost_frame, break_even_bps = cost_table(portfolio_frame["long_short"])
            cost_frames[score_column] = cost_frame
            cost_frame.assign(signal=figures.nice_label(score_column)).pipe(self.save_table, f"costs_{score_column}")
            result_rows.append({"signal": figures.nice_label(score_column), **long_short_stats,
                                "long_leg_bps": long_leg_stats["mean_bps"], "short_leg_bps": short_leg_stats["mean_bps"],
                                "avg_long_names": portfolio_frame["long_count"].mean(), "avg_short_names": portfolio_frame["short_count"].mean(),
                                "break_even_one_way_bps": break_even_bps})
        main_table = pd.DataFrame(result_rows)
        self.save_table(main_table, "table3_long_short_performance")
        self.summary["main_portfolios"] = main_table.to_dict("records")
        figures.plot_cumulative(self.portfolios, self.figure_folder / "fig3_cumulative_long_short.png", 3)
        figures.plot_costs(cost_frames, self.figure_folder / "fig6_net_sharpe_costs.png", 6)

    def size_ladder(self):
        # Let's compare every model on exactly the same headlines, so only the model changes.
        common_positions = self.position_frame.dropna(subset=self.llm_columns)
        ladder_rows = []
        for score_column in self.score_columns:
            ladder_portfolio = daily_long_short(common_positions.dropna(subset=[score_column]), score_column)
            if ladder_portfolio.empty:
                continue
            ladder_stats = performance_summary(ladder_portfolio["long_short"])
            ladder_rows.append({"label": figures.nice_label(score_column), "positions": int(common_positions[score_column].notna().sum()), **ladder_stats})
        ladder_frame = pd.DataFrame(ladder_rows)
        self.save_table(ladder_frame, "table4_model_size_ladder")
        self.summary["size_ladder"] = ladder_rows
        figures.plot_sharpe_ladder(ladder_rows, self.figure_folder / "fig4_sharpe_by_model.png", 4)

    def factor_tests(self):
        # Now I will check whether known risk factors explain the profit (the alternative stories).
        alpha_tables = []
        for score_column, portfolio_frame in self.portfolios.items():
            alpha_frame = factor_alphas(portfolio_frame["long_short"], self.factor_frame)
            alpha_frame.insert(0, "signal", figures.nice_label(score_column))
            alpha_tables.append(alpha_frame)
        alpha_table = pd.concat(alpha_tables, ignore_index=True)
        self.save_table(alpha_table, "table5_factor_alphas")
        self.summary["factor_alphas"] = alpha_table.to_dict("records")
        self.summary["factor_data_end"] = str(self.factor_frame.dropna(subset=["Mkt-RF"])["date"].max().date())

        fm_specs = {"Score Only": [self.primary_column],
                    "Score + Controls": [self.primary_column, "log_dollar_volume", "log_price"],
                    "Horse Race With Baselines": [self.primary_column] + [score_column for score_column in config.BASELINE_COLUMNS.values()
                                                                          if score_column in self.score_columns]}
        fm_positions = self.position_frame.copy()
        fm_positions["log_dollar_volume"] = np.log1p(fm_positions["prior_dollar_volume"].clip(lower=0))
        fm_positions["log_price"] = np.log(fm_positions["prior_close"].clip(lower=0.01))
        fm_tables = []
        for spec_label, regressor_columns in fm_specs.items():
            fm_frame = fama_macbeth(fm_positions, regressor_columns)
            if fm_frame.empty:
                continue
            fm_frame.insert(0, "specification", spec_label)
            fm_tables.append(fm_frame)
        fm_table = pd.concat(fm_tables, ignore_index=True) if fm_tables else pd.DataFrame()
        self.save_table(fm_table, "table6_fama_macbeth")
        self.summary["fama_macbeth"] = fm_table.to_dict("records")

    def robustness(self):
        # So, subsamples, frequency, the event-time path and the untradable gap.
        subsample_frame = subsample_table(self.position_frame, self.primary_column, self.vix_frame)
        self.save_table(subsample_frame, "table7_subsamples")
        self.summary["subsamples"] = subsample_frame.to_dict("records")
        figures.plot_subsamples(subsample_frame, self.figure_folder / "fig7_subsamples.png", 7)

        frequency_rows = []
        for score_column in self.score_columns:
            weekly_series, weekly_stats = weekly_long_short(self.position_frame, score_column, self.price_frame)
            daily_stats = performance_summary(self.portfolios[score_column]["long_short"]) if score_column in self.portfolios else {}
            frequency_rows.append({"signal": figures.nice_label(score_column), "daily_sharpe": daily_stats.get("sharpe"),
                                   "daily_mean_bps": daily_stats.get("mean_bps"), "daily_t": daily_stats.get("t_stat"),
                                   "weekly_sharpe": weekly_stats.get("sharpe"), "weekly_mean_bps": weekly_stats.get("mean_bps"),
                                   "weekly_t": weekly_stats.get("t_stat"), "weeks": weekly_stats.get("days")})
        frequency_frame = pd.DataFrame(frequency_rows)
        self.save_table(frequency_frame, "table8_frequency")
        self.summary["frequency"] = frequency_rows

        path_frame = event_time_paths(self.position_frame, self.primary_column, self.price_frame, self.panel_builder.trading_days)
        self.save_table(path_frame, "table9_event_path")
        self.summary["event_path"] = path_frame.to_dict("records")
        figures.plot_event_path(path_frame, self.figure_folder / "fig5_event_path.png", 5)

        gap_frame = untradable_gap_summary(self.position_frame, self.primary_column)
        self.save_table(gap_frame, "table10_overnight_gap")
        self.summary["overnight_gap"] = gap_frame.to_dict("records")
        figures.plot_gap(gap_frame, self.figure_folder / "fig8_overnight_gap.png", 8)

    def machine_learning(self):
        # Finally, the forecasting models, trained walk-forward on the LLM and firm features.
        feature_frame = add_market_features(self.position_frame, self.price_frame, self.vix_frame)
        full_coverage = [score_column for score_column in self.score_columns
                         if feature_frame[score_column].notna().mean() > 0.95]
        market_columns = ["log_dollar_volume", "log_price", "past_1d_return", "past_5d_return", "news_before_open",
                          "log_headline_count"] + (["prior_vix"] if "prior_vix" in feature_frame.columns else [])
        feature_columns = full_coverage + market_columns
        ml_table, shap_table = walk_forward(feature_frame, feature_columns)
        self.save_table(ml_table, "table11_ml_walk_forward")
        self.save_table(shap_table, "table12_shap_importance")
        self.summary["ml"] = ml_table.to_dict("records")
        self.summary["ml_features"] = feature_columns
        self.summary["shap"] = shap_table.to_dict("records")

    def attach_earnings(self):
        earnings_path = self.table_folder / "table13_earnings_surprise.csv"
        if earnings_path.exists():
            self.summary["earnings"] = pd.read_csv(earnings_path).to_dict("records")

    def run_all(self):
        figures.plot_pipeline(self.figure_folder / "fig1_pipeline.png")
        for step_number, (step_title, step_method) in enumerate([
                ("Build The Trade Panel", self.prepare), ("Summary Statistics", self.summary_statistics),
                ("Long-Short Portfolios And Costs", self.main_portfolios), ("Model Size Ladder", self.size_ladder),
                ("Factor Alphas And Fama-MacBeth", self.factor_tests), ("Robustness Checks", self.robustness),
                ("Machine Learning Walk-Forward", self.machine_learning), ("Attach Earnings Test", self.attach_earnings)], start=1):
            self.show_progress(f"Step-Number {step_number}: {step_title}")
            step_method()
        self.summary["paper_benchmark"] = config.PAPER_BENCHMARK
        with open(config.RESULTS_HOME / "results_summary.json", "w") as summary_file:
            json.dump(to_jsonable(self.summary), summary_file, indent=2)
        return self.summary
