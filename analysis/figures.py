# ==============================================================================
# Name: Anay A. Joshi
# Date: December 14, 2026
# Course: MGT 6078 Finance and Investments, Group 5 Final Project
# File: figures.py (every chart in the report, in my neon style)
# ==============================================================================

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

import config

NEON = config.NEON_PALETTE
SERIES_COLORS = [NEON["cyan"], NEON["magenta"], NEON["lime"], NEON["orange"], NEON["violet"], NEON["yellow"]]
TEXT_COLOR, GRID_COLOR = "#E6EAF5", "#232A3D"


# ------------------------------------------------------------------------------
# Style helpers
# ------------------------------------------------------------------------------
def neon_axes(figure_size=(10, 5.6)):
    figure_handle, axis_handle = plt.subplots(figsize=figure_size)
    figure_handle.patch.set_facecolor(config.NEON_BACKGROUND)
    axis_handle.set_facecolor(config.NEON_BACKGROUND)
    for spine_name, spine_handle in axis_handle.spines.items():
        spine_handle.set_color("#3A4566")
        spine_handle.set_visible(spine_name in ("left", "bottom"))
    axis_handle.tick_params(colors=TEXT_COLOR, labelsize=10)
    axis_handle.grid(True, color=GRID_COLOR, linewidth=0.8)
    axis_handle.set_axisbelow(True)
    return figure_handle, axis_handle


def glow_line(axis_handle, x_values, y_values, line_color, line_label=None, line_width=2.2):
    # So, the glow is the same line drawn a few times, wider and fainter underneath.
    for glow_width, glow_alpha in [(line_width * 5, 0.05), (line_width * 3, 0.10), (line_width * 1.8, 0.18)]:
        axis_handle.plot(x_values, y_values, color=line_color, linewidth=glow_width, alpha=glow_alpha, solid_capstyle="round")
    axis_handle.plot(x_values, y_values, color=line_color, linewidth=line_width, label=line_label)


def finish(figure_handle, axis_handle, chart_title, x_label, y_label, output_path, show_legend=True):
    axis_handle.set_title(chart_title, color=TEXT_COLOR, fontsize=14, fontweight="bold", loc="left", pad=12)
    axis_handle.set_xlabel(x_label, color=TEXT_COLOR, fontsize=11)
    axis_handle.set_ylabel(y_label, color=TEXT_COLOR, fontsize=11)
    if show_legend and axis_handle.get_legend_handles_labels()[0]:
        legend_handle = axis_handle.legend(frameon=False, fontsize=10)
        for legend_text in legend_handle.get_texts():
            legend_text.set_color(TEXT_COLOR)
    figure_handle.tight_layout()
    figure_handle.savefig(output_path, dpi=config.FIGURE_DPI, facecolor=config.NEON_BACKGROUND)
    plt.close(figure_handle)


def nice_label(score_column):
    return {"score_g1b": "Gemma 3 1B", "score_g4b": "Gemma 3 4B", "score_g12b": "Gemma 3 12B",
            "score_lm": "Loughran-McDonald", "score_finbert": "FinBERT"}.get(score_column, score_column)


# ------------------------------------------------------------------------------
# The charts
# ------------------------------------------------------------------------------
def plot_pipeline(output_path):
    # Let's draw the flow chart of the whole study, left to right.
    figure_handle, axis_handle = neon_axes((12, 4.2))
    axis_handle.axis("off")
    axis_handle.set_xlim(0, 12)
    axis_handle.set_ylim(0, 4)
    stage_boxes = [
        (0.2, "Free Data", "289,217 Headlines\n6,030 Stocks\nFF5, MOM, VIX, EDGAR", NEON["cyan"]),
        (2.6, "Paper's Filters", "One Firm Per Headline\nPrice At Least $5\nTradable Timestamp", NEON["violet"]),
        (5.0, "Read The News", "Gemma 3: 1B, 4B, 12B\nPaper's Exact Prompt\nvs FinBERT, LM", NEON["magenta"]),
        (7.4, "Trade And Forecast", "Daily Long-Short\nFama-MacBeth\nEN, LightGBM, NN3", NEON["lime"]),
        (9.8, "Stress Test", "FF3, FF5, MOM Alphas\nSubsamples, Costs\nEarnings, Weekly", NEON["orange"]),
    ]
    for box_left, box_title, box_body, box_color in stage_boxes:
        axis_handle.add_patch(FancyBboxPatch((box_left, 0.6), 2.0, 2.8, boxstyle="round,pad=0.05,rounding_size=0.15",
                                             linewidth=2, edgecolor=box_color, facecolor="#111827"))
        axis_handle.text(box_left + 1.0, 3.0, box_title, color=box_color, ha="center", va="center", fontsize=12, fontweight="bold")
        axis_handle.text(box_left + 1.0, 1.75, box_body, color=TEXT_COLOR, ha="center", va="center", fontsize=9.5, linespacing=1.6)
    for arrow_left in [2.25, 4.65, 7.05, 9.45]:
        axis_handle.add_patch(FancyArrowPatch((arrow_left, 2.0), (arrow_left + 0.3, 2.0), arrowstyle="-|>",
                                              mutation_scale=18, color="#8D97B5", linewidth=2))
    axis_handle.set_title("Research Pipeline, From Headline To Tested Alpha", color=TEXT_COLOR,
                          fontsize=14, fontweight="bold", loc="left")
    figure_handle.tight_layout()
    figure_handle.savefig(output_path, dpi=config.FIGURE_DPI, facecolor=config.NEON_BACKGROUND)
    plt.close(figure_handle)


def plot_cumulative(portfolio_by_score, output_path, figure_number):
    figure_handle, axis_handle = neon_axes()
    for color_index, (score_column, portfolio_frame) in enumerate(portfolio_by_score.items()):
        wealth_path = (1 + portfolio_frame["long_short"]).cumprod() - 1
        glow_line(axis_handle, wealth_path.index, wealth_path.values * 100, SERIES_COLORS[color_index % 6], nice_label(score_column))
    axis_handle.axhline(0, color="#5A6480", linewidth=1)
    finish(figure_handle, axis_handle, f"Cumulative Long-Short Return Before Costs, 2026",
           "Trading Day", "Cumulative Return (%)", output_path)


def plot_sharpe_ladder(ladder_rows, output_path, figure_number):
    # So, our model-size ladder next to the paper's GPT-4 number.
    figure_handle, axis_handle = neon_axes()
    bar_labels = [row_item["label"] for row_item in ladder_rows]
    bar_values = [row_item["sharpe"] for row_item in ladder_rows]
    bar_colors = [NEON["magenta"] if bar_value < 0 else NEON["cyan"] for bar_value in bar_values]
    bar_handles = axis_handle.bar(bar_labels, bar_values, color=bar_colors, alpha=0.85, edgecolor=bar_colors, linewidth=2)
    for bar_handle, bar_value in zip(bar_handles, bar_values):
        axis_handle.text(bar_handle.get_x() + bar_handle.get_width() / 2, bar_value + (0.08 if bar_value >= 0 else -0.25),
                         f"{bar_value:.2f}", color=TEXT_COLOR, ha="center", fontsize=10, fontweight="bold")
    axis_handle.axhline(config.PAPER_BENCHMARK["sharpe"], color=NEON["yellow"], linestyle="--", linewidth=1.5,
                        label="GPT-4 In The Paper, 2021 To 2023 (3.28)")
    axis_handle.axhline(0, color="#5A6480", linewidth=1)
    finish(figure_handle, axis_handle, f"Annualized Sharpe Ratio By Model, Same Headlines",
           "Model", "Annualized Sharpe Ratio", output_path)


def plot_event_path(path_frame, output_path, figure_number):
    figure_handle, axis_handle = neon_axes()
    bar_colors = [NEON["violet"] if event_day < 0 else NEON["cyan"] for event_day in path_frame["event_day"]]
    axis_handle.bar(path_frame["event_day"], path_frame["spread_bps"], color=bar_colors, alpha=0.6, label="Daily Spread (Good Minus Bad News)")
    after_news = path_frame[path_frame["event_day"] >= 0]
    glow_line(axis_handle, after_news["event_day"], after_news["cumulative_spread_bps"], NEON["lime"], "Cumulative Spread From Day 0")
    axis_handle.axhline(0, color="#5A6480", linewidth=1)
    axis_handle.axvline(-0.5, color=NEON["yellow"], linestyle=":", linewidth=1.5)
    finish(figure_handle, axis_handle, f"Return Spread Around The News, Day 0 Is The Trade Day",
           "Trading Days Relative To The Trade Day", "Long Minus Short Return (bps)", output_path)


def plot_costs(cost_tables, output_path, figure_number):
    figure_handle, axis_handle = neon_axes()
    for color_index, (score_column, cost_frame) in enumerate(cost_tables.items()):
        glow_line(axis_handle, cost_frame["one_way_cost_bps"], cost_frame["net_sharpe"], SERIES_COLORS[color_index % 6], nice_label(score_column))
    axis_handle.axhline(0, color="#5A6480", linewidth=1)
    finish(figure_handle, axis_handle, f"Net Sharpe Ratio After Trading Costs",
           "One-Way Trading Cost (bps Per Trade)", "Annualized Net Sharpe Ratio", output_path)


def plot_answer_mix(mix_rows, output_path, figure_number):
    figure_handle, axis_handle = neon_axes()
    model_labels = [row_item["label"] for row_item in mix_rows]
    bottom_values = np.zeros(len(mix_rows))
    for answer_key, answer_color in [("good", NEON["lime"]), ("neutral", "#5A6480"), ("bad", NEON["magenta"])]:
        share_values = np.array([row_item[answer_key] * 100 for row_item in mix_rows])
        axis_handle.bar(model_labels, share_values, bottom=bottom_values, color=answer_color, alpha=0.85,
                        label={"good": "Good News (+1)", "neutral": "Unknown (0)", "bad": "Bad News (-1)"}[answer_key])
        bottom_values += share_values
    finish(figure_handle, axis_handle, f"How Each Model Labels The Same Headlines",
           "Model", "Share Of Headlines (%)", output_path)


def plot_subsamples(subsample_frame, output_path, figure_number):
    figure_handle, axis_handle = neon_axes((10, 6.2))
    plot_frame = subsample_frame.dropna(subset=["sharpe"]).iloc[::-1]
    bar_colors = [NEON["magenta"] if sharpe_value < 0 else NEON["cyan"] for sharpe_value in plot_frame["sharpe"]]
    axis_handle.barh(plot_frame["subsample"], plot_frame["sharpe"], color=bar_colors, alpha=0.85)
    for y_position, (sharpe_value, t_value) in enumerate(zip(plot_frame["sharpe"], plot_frame["t_stat"])):
        axis_handle.text(sharpe_value + (0.05 if sharpe_value >= 0 else -0.05), y_position, f"{sharpe_value:.2f} (t = {t_value:.2f})",
                         color=TEXT_COLOR, va="center", ha="left" if sharpe_value >= 0 else "right", fontsize=9)
    axis_handle.axvline(0, color="#5A6480", linewidth=1)
    low_edge, high_edge = min(0, plot_frame["sharpe"].min()), max(0, plot_frame["sharpe"].max())
    axis_handle.set_xlim(low_edge - 0.35 * (high_edge - low_edge) * (low_edge < 0), high_edge + 0.35 * (high_edge - low_edge))
    finish(figure_handle, axis_handle, f"Robustness: Sharpe Ratio By Subsample",
           "Annualized Sharpe Ratio", "", output_path, show_legend=False)


def plot_gap(gap_frame, output_path, figure_number):
    figure_handle, axis_handle = neon_axes()
    x_positions = np.arange(len(gap_frame))
    axis_handle.bar(x_positions - 0.18, gap_frame["overnight_gap_bps"], width=0.36, color=NEON["violet"], label="Overnight Gap (Not Tradable)")
    axis_handle.bar(x_positions + 0.18, gap_frame["open_to_close_bps"], width=0.36, color=NEON["cyan"], label="Open To Close (What The Strategy Earns)")
    axis_handle.set_xticks(x_positions, gap_frame["side"])
    axis_handle.axhline(0, color="#5A6480", linewidth=1)
    finish(figure_handle, axis_handle, f"Most Of The Move Happens Before The Open",
           "News Direction (News Released Before 9 a.m.)", "Average Return (bps)", output_path)
