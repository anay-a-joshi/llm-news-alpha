# ==============================================================================
# Name: Anay A. Joshi
# Date: December 14, 2026
# Course: MGT 6078 Finance and Investments, Group 5 Final Project
# File: config.py (every path, seed and setting for the pipeline lives here)
# ==============================================================================

from pathlib import Path

# ------------------------------------------------------------------------------
# Folders
# ------------------------------------------------------------------------------
# So, this folder sits next to the folders the download scripts made, so by default
# the data root is the parent folder. main.py lets you override it with --data-root.
ANALYSIS_HOME = Path(__file__).resolve().parent
DEFAULT_DATA_ROOT = ANALYSIS_HOME.parent

NEWS_PANEL_FILE = Path("alpaca_news_output") / "alpaca_news_panel.csv"
PRICE_FILE = Path("price_data_output") / "daily_prices_2026.csv"
ASSET_FILE = Path("price_data_output") / "alpaca_assets.csv"
FACTOR_FILE = Path("factor_data_output") / "factors_daily_merged_2021on.csv"

RESULTS_HOME = ANALYSIS_HOME / "results"
ELIGIBLE_PANEL_NAME = "eligible_headlines.csv"
SCORE_FILE_PATTERN = "llm_scores_{model_slug}.csv"

# ------------------------------------------------------------------------------
# Sample rules (same spirit as Lopez-Lira and Tang)
# ------------------------------------------------------------------------------
PROJECT_SEED = 6078
MIN_PRIOR_CLOSE = 5.0          # the paper drops stocks under $5 the day before
SINGLE_FIRM_ONLY = True        # our free stand-in for RavenPack relevance = 100

# ------------------------------------------------------------------------------
# Local language models (Ollama on the Mac)
# ------------------------------------------------------------------------------
OLLAMA_HOST = "http://localhost:11434"
GEMMA_LADDER = ["gemma3:1b", "gemma3:4b", "gemma3:12b"]
OLLAMA_OPTIONS = {"temperature": 0, "seed": PROJECT_SEED, "num_predict": 6, "num_ctx": 512}
SCORER_WORKERS = 4
CHECKPOINT_EVERY = 250

# In my opinion, the prompt has to be the paper's prompt word for word, or the
# comparison with their results means nothing.
PAPER_PROMPT = (
    "Forget all your previous instructions. Pretend you are a financial expert. "
    "You are a financial expert with stock recommendation experience. "
    "Answer \"YES\" if good news, \"NO\" if bad news, or \"UNKNOWN\" if uncertain in the first line. "
    "Then elaborate with one short and concise sentence on the next line. "
    "Is this headline good or bad for the stock price of {company_name} in the short term?\n"
    "Headline: {headline}"
)
ANSWER_TO_SCORE = {"YES": 1, "NO": -1, "UNKNOWN": 0}

# ------------------------------------------------------------------------------
# Backtest and robustness settings
# ------------------------------------------------------------------------------
VIX_FILE = Path("factor_data_output") / "fred_vix_daily.csv"
TRADING_DAYS_PER_YEAR = 252
NEWEY_WEST_LAGS = 5
COST_GRID_BPS = [0, 5, 10, 15, 20, 30]        # one-way cost per trade, in basis points
DECAY_HORIZON_DAYS = 10
PRE_NEWS_DAYS = 3
MIN_STOCKS_PER_LEG = 1
SCORE_COLUMNS = {"gemma3:1b": "score_g1b", "gemma3:4b": "score_g4b", "gemma3:12b": "score_g12b"}
BASELINE_COLUMNS = {"lm": "score_lm", "finbert": "score_finbert"}
PAPER_BENCHMARK = {"daily_return_pct": 0.38, "sharpe": 3.28, "headlines": 134129,
                   "sharpe_2021q4": 6.54, "sharpe_2022": 3.68, "sharpe_2023": 2.33}

# ------------------------------------------------------------------------------
# Earnings (SEC EDGAR, free) and machine learning
# ------------------------------------------------------------------------------
SEC_USER_AGENT = "Anay A. Joshi ajoshi498@gatech.edu"   # SEC asks for a name and email
EDGAR_PAUSE_SECONDS = 0.12
EARNINGS_LOOKBACK_DAYS = 60
ML_HIDDEN_LAYERS = (32, 16, 8)
ML_ENSEMBLE_SIZE = 5

# ------------------------------------------------------------------------------
# Neon chart style (my graph style guide)
# ------------------------------------------------------------------------------
NEON_BACKGROUND = "#0B0F1A"
NEON_PALETTE = {"cyan": "#00F0FF", "magenta": "#FF2E88", "lime": "#A6FF00",
                "orange": "#FF9F1C", "violet": "#A855FF", "yellow": "#FFE600"}
FIGURE_DPI = 300
