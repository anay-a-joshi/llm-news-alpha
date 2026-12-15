# ==============================================================================
# Name: Anay A. Joshi
# Date: December 14, 2026
# Course: MGT 6078 Finance and Investments, Group 5 Final Project
# File: test_pipeline.py (unit tests, run with: python test_pipeline.py)
# ==============================================================================

import tempfile
from pathlib import Path

import pandas as pd

from backtester import cost_table, daily_long_short
from llm_scorer import OllamaHeadlineScorer, read_first_answer
from sample_builder import HeadlineSampleBuilder, tidy_company_name

test_results = []


def check(test_title, computed_value, expected_value):
    passed_flag = computed_value == expected_value
    test_results.append(passed_flag)
    status_word = "PASS" if passed_flag else "FAIL"
    print(f"[{status_word}] TEST {len(test_results)}: {test_title}  computed = {computed_value}, expected = {expected_value}")


# ------------------------------------------------------------------------------
# Tiny made-up inputs
# ------------------------------------------------------------------------------
def make_toy_inputs():
    news_frame = pd.DataFrame({
        "article_id": [1, 2, 3, 4],
        "ticker": ["AAA", "BBB", "CCC", "AAA"],
        "headline": ["AAA beats earnings estimates", "BBB recalls cars", "CCC beats revenue estimates", "AAA wins big contract"],
        "created_at_ny": ["2026-05-04 08:00"] * 4,
        "news_timing": ["overnight"] * 4,
        "first_trade_date": pd.to_datetime(["2026-05-04"] * 4),
        "single_firm_article": [True, True, True, False],
    })
    price_frame = pd.DataFrame({
        "ticker": ["AAA", "AAA", "BBB", "BBB", "CCC", "CCC"],
        "date": pd.to_datetime(["2026-05-01", "2026-05-04"] * 3),
        "raw_close": [20, 21, 3, 3.1, 50, 51],
        "dollar_volume": [1e6] * 6,
    })
    asset_frame = pd.DataFrame({"symbol": ["AAA", "BBB", "CCC"],
                                "name": ["Alpha Inc. Common Stock", "Beta Corp Class A Ordinary Shares", None]})
    return news_frame, price_frame, asset_frame


# ==============================================================================
# Main
# ==============================================================================
def main():
    # Let's check the answer reader first.
    check("Reads YES On The First Line", read_first_answer("YES\nGood for growth."), "YES")
    check("Reads NO With Quotes", read_first_answer('"NO"\nLoss of premium.'), "NO")
    check("Missing Answer Becomes UNKNOWN", read_first_answer("I am not sure."), "UNKNOWN")
    check("Ignores Words On Line Two", read_first_answer("Maybe\nYES it is"), "UNKNOWN")

    # Now I will check the name cleaner.
    check("Strips Common Stock", tidy_company_name("Apple Inc. Common Stock", "AAPL"), "Apple Inc.")
    check("Strips Class A Shares", tidy_company_name("Beta Corp Class A Ordinary Shares", "BBB"), "Beta Corp")
    check("Falls Back To Ticker", tidy_company_name(None, "CCC"), "CCC")

    # So, the filters: BBB is under $5 and article 4 is not single-firm, so only AAA and CCC survive.
    sample_builder = HeadlineSampleBuilder(Path("."))
    eligible_frame = sample_builder.build(*make_toy_inputs())
    check("Filters Keep Two Headlines", len(eligible_frame), 2)
    check("Under $5 Stock Removed", "BBB" in set(eligible_frame["ticker"]), False)

    # Finally, the scorer with a fake model, including the resume logic.
    fake_scorer = OllamaHeadlineScorer("gemma3:1b", worker_count=2,
                                       ask_function=lambda prompt_text: "NO\nBad." if "recall" in prompt_text else "YES\nGood.")
    toy_queue = pd.DataFrame({"row_id": ["a", "b", "c"], "company_name": ["A", "B", "C"],
                              "headline": ["A beats", "B recalls cars", "C beats"]})
    with tempfile.TemporaryDirectory() as scratch_folder:
        score_path = Path(scratch_folder) / "scores.csv"
        fake_scorer.run(toy_queue, score_path, row_limit=2, show_progress=lambda message: None)
        fake_scorer.run(toy_queue, score_path, row_limit=3, show_progress=lambda message: None)
        saved_scores = pd.read_csv(score_path).set_index("row_id")
        check("Resume Scores Each Row Once", len(saved_scores), 3)
        check("Bad News Scored -1", int(saved_scores.loc["b", "llm_score"]), -1)

    # Let's check the portfolio math on two days I can do by hand.
    toy_positions = pd.DataFrame({"holding_date": pd.to_datetime(["2026-05-04"] * 3 + ["2026-05-05"] * 2),
                                  "score_g1b": [1, 1, -1, 1, -1], "trade_return": [0.02, 0.04, -0.01, 0.01, 0.03]})
    toy_portfolio = daily_long_short(toy_positions, "score_g1b")
    check("Long-Short Day 1 = 0.03 - (-0.01)", round(float(toy_portfolio["long_short"].iloc[0]), 6), 0.04)
    check("Long-Short Day 2 = 0.01 - 0.03", round(float(toy_portfolio["long_short"].iloc[1]), 6), -0.02)
    _, break_even_bps = cost_table(toy_portfolio["long_short"])
    check("Break-Even Cost = Mean / 4", round(break_even_bps, 6), 25.0)

    passed_count = sum(test_results)
    print(f"Unit Tests Passed: {passed_count}, Failed: {len(test_results) - passed_count}")


if __name__ == "__main__":
    main()
