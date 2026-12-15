# ==============================================================================
# Name: Anay A. Joshi
# Date: December 14, 2026
# Course: MGT 6078 Finance and Investments, Group 5 Final Project
# File: main.py (one entry point for every stage of the analysis)
#
# Run examples:
#   python main.py --stage sample
#   python main.py --stage score --model gemma3:1b --limit 40000
#   python main.py --stage score --model gemma3:12b --limit 8000 --minutes 120
#   python main.py --stage baseline      (Loughran-McDonald word list on every scored headline)
#   python main.py --stage finbert       (optional, needs torch and transformers)
#   python main.py --stage earnings      (SEC EDGAR earnings surprise test, needs internet)
#   python main.py --stage analyze       (every table, figure and number for the report)
# ==============================================================================

import argparse
import sys
from pathlib import Path

import config
from llm_scorer import OllamaHeadlineScorer, model_slug_of
from sample_builder import HeadlineSampleBuilder


# ------------------------------------------------------------------------------
# Printing helpers (my output style)
# ------------------------------------------------------------------------------
def print_task_banner(task_number, task_title):
    print(f"\n{'*' * 20} TASK {task_number}: {task_title} {'*' * 20}")


def print_step(step_number, step_title):
    print(f"Step-Number {step_number}: {step_title}")


# ==============================================================================
# Task 1: Build The Eligible Headline Sample
# ==============================================================================
def run_sample_stage(data_root, rebuild_flag):
    print_task_banner(1, "Build The Eligible Headline Sample")
    output_path = config.RESULTS_HOME / config.ELIGIBLE_PANEL_NAME
    if output_path.exists() and not rebuild_flag:
        print(f"  file already exists = {output_path} (use --rebuild to redo it)")
        print("Final Conclusion: Sample Already Built, Nothing To Do.")
        return

    # Let's load the downloads and apply the paper's filters one by one.
    print_step(1, "Load The News, Price And Asset Files")
    sample_builder = HeadlineSampleBuilder(data_root)
    try:
        news_frame, price_frame, asset_frame = sample_builder.load_inputs()
    except FileNotFoundError as missing_error:
        sys.exit(f"Oops! Missing File: {missing_error.filename}. Check --data-root.")
    print(f"  news rows = {len(news_frame):,}")
    print(f"  price rows = {len(price_frame):,}")

    print_step(2, "Apply The Filters")
    eligible_frame = sample_builder.build(news_frame, price_frame, asset_frame)
    for step_label, row_count in sample_builder.filter_log:
        print(f"  {step_label} = {row_count:,}")

    print_step(3, "Save The Sample")
    eligible_frame.to_csv(output_path, index=False)
    print(f"  saved = {output_path}")
    print(f"  trading days = {eligible_frame['first_trade_date'].nunique():,}, "
          f"firms = {eligible_frame['ticker'].nunique():,}")
    print(f"Final Conclusion: {len(eligible_frame):,} Eligible Headlines, Saved In A Fixed Random Order.")


# ==============================================================================
# Task 2: Score Headlines With A Local Gemma Model
# ==============================================================================
def run_score_stage(model_tag, row_limit, minute_budget):
    import pandas as pd
    print_task_banner(2, f"Score Headlines With {model_tag}")
    eligible_path = config.RESULTS_HOME / config.ELIGIBLE_PANEL_NAME
    if not eligible_path.exists():
        sys.exit("Oops! Run --stage sample First.")

    print_step(1, "Check That Ollama And The Model Are Ready")
    headline_scorer = OllamaHeadlineScorer(model_tag)
    is_ready, ready_message = headline_scorer.check_model_ready()
    if not is_ready:
        sys.exit(ready_message)
    print("  status = ready")

    print_step(2, "Score In The Fixed Random Order")
    eligible_frame = pd.read_csv(eligible_path, usecols=["row_id", "company_name", "headline"])
    output_path = config.RESULTS_HOME / config.SCORE_FILE_PATTERN.format(model_slug=model_slug_of(model_tag))
    headline_scorer.run(eligible_frame, output_path, row_limit, minute_budget)

    print_step(3, "Answer Mix So Far")
    score_frame = pd.read_csv(output_path)
    answer_share = score_frame["answer"].value_counts(normalize=True)
    for answer_word in ["YES", "NO", "UNKNOWN"]:
        print(f"  {answer_word.lower()} share = {answer_share.get(answer_word, 0):.6f}")
    print(f"Final Conclusion: {len(score_frame):,} Headlines Scored By {model_tag}, Saved To {output_path.name}.")


# ==============================================================================
# Task 3: Baseline Sentiment Scores
# ==============================================================================
def scored_row_ids():
    import pandas as pd
    from llm_scorer import model_slug_of
    id_parts = []
    for model_tag in config.GEMMA_LADDER:
        score_path = config.RESULTS_HOME / config.SCORE_FILE_PATTERN.format(model_slug=model_slug_of(model_tag))
        if score_path.exists():
            id_parts.append(pd.read_csv(score_path, usecols=["row_id"])["row_id"])
    if not id_parts:
        sys.exit("Oops! No LLM Scores Yet. Run --stage score First.")
    return set(pd.concat(id_parts).astype(str))


def run_baseline_stage(include_finbert):
    import pandas as pd
    from baselines import FinBertScorer, LoughranMcDonaldScorer
    print_task_banner(3, "Score The Same Headlines With The Old Sentiment Tools")
    eligible_frame = pd.read_csv(config.RESULTS_HOME / config.ELIGIBLE_PANEL_NAME, usecols=["row_id", "headline"])
    target_frame = eligible_frame[eligible_frame["row_id"].astype(str).isin(scored_row_ids())]
    baseline_path = config.RESULTS_HOME / "baseline_scores.csv"

    print_step(1, "Loughran-McDonald Word List")
    baseline_frame = LoughranMcDonaldScorer().score_frame(target_frame)
    print(f"  headlines = {len(baseline_frame):,}")
    print(f"  share with any finance word = {((baseline_frame['lm_positive_words'] + baseline_frame['lm_negative_words']) > 0).mean():.6f}")

    if include_finbert:
        print_step(2, "FinBERT")
        finbert_frame = FinBertScorer().score_frame(target_frame)
        baseline_frame = baseline_frame.merge(finbert_frame, on="row_id", how="left")
    elif baseline_path.exists():
        # So, an earlier FinBERT run is kept when only the word list is refreshed.
        earlier_frame = pd.read_csv(baseline_path)
        if "score_finbert" in earlier_frame.columns:
            baseline_frame = baseline_frame.merge(earlier_frame[["row_id", "score_finbert", "finbert_net"]], on="row_id", how="left")
    baseline_frame.to_csv(baseline_path, index=False)
    print(f"Final Conclusion: Baseline Scores Saved For {len(baseline_frame):,} Headlines.")


# ==============================================================================
# Task 4: Earnings Surprise Test (Cash Flow vs Discount Rate News)
# ==============================================================================
def run_earnings_stage(data_root):
    import pandas as pd
    from earnings_test import EdgarEpsFetcher, build_surprise_panel, news_vs_surprise
    from panel_builder import TradePanelBuilder, load_model_scores
    print_task_banner(4, "Does The News Score Predict Earnings Surprises")
    price_frame = pd.read_csv(data_root / config.PRICE_FILE, parse_dates=["date"], low_memory=False)
    price_frame = price_frame.drop_duplicates(["ticker", "date"], keep="last")
    eligible_frame = pd.read_csv(config.RESULTS_HOME / config.ELIGIBLE_PANEL_NAME, low_memory=False)
    headline_panel = TradePanelBuilder(price_frame).build(eligible_frame, load_model_scores(config.RESULTS_HOME))
    score_columns = [score_column for score_column in list(config.SCORE_COLUMNS.values()) + list(config.BASELINE_COLUMNS.values())
                     if score_column in headline_panel.columns]

    print_step(1, "Download Quarterly EPS From SEC EDGAR")
    eps_fetcher = EdgarEpsFetcher(config.RESULTS_HOME / "edgar_cache")
    surprise_panel = build_surprise_panel(eps_fetcher, [(2026, 2), (2026, 3)], price_frame)
    print(f"  firm-quarters with a surprise = {len(surprise_panel):,}")

    print_step(2, "Regress The Surprise On The Average News Score")
    result_table, _ = news_vs_surprise(headline_panel, surprise_panel, score_columns)
    table_folder = config.RESULTS_HOME / "tables"
    table_folder.mkdir(parents=True, exist_ok=True)
    result_table.to_csv(table_folder / "table13_earnings_surprise.csv", index=False)
    for _, result_row in result_table.iterrows():
        print(f"  {result_row['window']} | {result_row['score']} = slope {result_row['slope_pct_of_price']:.6f}, "
              f"t = {result_row['t_stat']:.6f}, n = {result_row['firm_quarters']}")
    print("Final Conclusion: Earnings Test Saved To table13_earnings_surprise.csv.")


# ==============================================================================
# Task 5: Run Every Test For The Report
# ==============================================================================
def run_analysis_stage(data_root):
    from analysis_runner import StudyRunner
    print_task_banner(5, "Run Every Test For The Report")
    study_summary = StudyRunner(data_root).run_all()
    print(f"  primary signal = {study_summary['primary_signal']}")
    for portfolio_row in study_summary.get("main_portfolios", []):
        print(f"  {portfolio_row['signal']} = mean {portfolio_row['mean_bps']:.6f} bps per day, "
              f"t = {portfolio_row['t_stat']:.6f}, sharpe = {portfolio_row['sharpe']:.6f}")
    print(f"Final Conclusion: Tables In results/tables, Figures In results/figures, Numbers In results/results_summary.json.")


# ==============================================================================
# Main
# ==============================================================================
def main():
    cli = argparse.ArgumentParser(description="MGT 6078 Group 5: LLM news alpha pipeline")
    cli.add_argument("--stage", required=True, choices=["sample", "score", "baseline", "finbert", "earnings", "analyze"])
    cli.add_argument("--data-root", default=str(config.DEFAULT_DATA_ROOT),
                     help="Folder that holds alpaca_news_output, price_data_output and factor_data_output")
    cli.add_argument("--model", default="gemma3:1b", choices=config.GEMMA_LADDER)
    cli.add_argument("--limit", type=int, default=40000, help="How many headlines to score, in random order")
    cli.add_argument("--minutes", type=float, default=None, help="Optional time budget for scoring")
    cli.add_argument("--rebuild", action="store_true")
    user_choice = cli.parse_args()

    config.RESULTS_HOME.mkdir(exist_ok=True)
    if user_choice.stage == "sample":
        run_sample_stage(Path(user_choice.data_root).expanduser(), user_choice.rebuild)
    elif user_choice.stage == "score":
        run_score_stage(user_choice.model, user_choice.limit, user_choice.minutes)
    elif user_choice.stage in ("baseline", "finbert"):
        run_baseline_stage(include_finbert=user_choice.stage == "finbert")
    elif user_choice.stage == "earnings":
        run_earnings_stage(Path(user_choice.data_root).expanduser())
    elif user_choice.stage == "analyze":
        run_analysis_stage(Path(user_choice.data_root).expanduser())


if __name__ == "__main__":
    main()
