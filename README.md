# LLM News Alpha

> **So, can ChatGPT still beat the market after everyone read the paper that said it could?**
>
> **I tested it, and the answer is: not really.**

This is Group 5's final project for **MGT 6078 Finance and Investments** at Georgia Tech (Fall 2026).

We extend Lopez-Lira & Tang (2024), [*Can ChatGPT Forecast Stock Price Movements? Return Predictability and Large Language Models*](https://arxiv.org/abs/2304.07619).

| | |
|---|---|
| 🌐 **Project website** | https://anay-a-joshi.github.io/llm-news-alpha/ |
| 📄 **Final report** | [`report/MGT6078_Group5_Final_Report.pdf`](report/MGT6078_Group5_Final_Report.pdf) |
| 🎤 **Slides** | [`slides/MGT6078_Group5_Presentation.pdf`](slides/MGT6078_Group5_Presentation.pdf) |
| 💻 **Analysis code** | [`analysis/`](analysis/) |

---

## The idea

In 2023, Lopez-Lira and Tang showed that just asking GPT-4 *"is this headline good or bad for the stock?"* predicted next-day returns, with a long-short Sharpe ratio of **3.28**.

But their own results show the edge shrinking every year as LLMs went mainstream: **6.54** in late 2021, **3.68** in 2022 and **2.33** in 2023.

In my opinion, that decline was the most interesting part of the paper. So, instead of just re-running it, I tested whether the alpha survived in 2026, where it survives, and whether it actually pays after trading costs.

---

## Results at a glance

| Question | What I found |
|---|---|
| Does the edge still exist in 2026? | Barely. The main signal (Gemma 3 4B) earns **2.78 bps a day** (t = 0.51, Sharpe **0.65**), against 38 bps and 3.28 in the paper |
| Do bigger models predict better? | No. On the same 3,322 positions: 1B Sharpe 0.46, 4B 0.53, 12B **-0.51** |
| Is the profit explained by risk factors? | There's little to explain: the FF5 + momentum alpha is 2.18 bps a day (t = 0.40) |
| Does it survive trading costs? | No. It breaks even at **0.70 bps** per trade (1B: 2.9 bps, word list: 4.2 bps) |
| Where did the edge go? | Into the overnight gap: about **93%** of the good-news move happens before anyone can trade |
| Is it cash flow news? | No score predicts the next earnings surprise (SEC EDGAR), and the spread reverses after the trade day |
| Daily or weekly? | Weekly holding is worse; the information is absorbed within a day |

### Hypotheses

| Hypothesis | Verdict | What it means |
|---|---|---|
| **H1.** The edge decayed after publication | ✅ Supported | The market learned from the paper, and the decay the authors documented kept going |
| **H2.** Bigger models produce a better signal | ❌ Not supported | Once the news is already in the price, a bigger model has nothing left to find |
| **H3.** What's left lives in small, illiquid stocks | ❌ Not supported | The edge isn't hiding where trading is hardest, so limits to arbitrage don't rescue it |
| **H4.** The returns come from cash flow news | ❌ Not supported | Cash flow news is priced before the headline can be traded; what's left is short-lived price pressure |

Together, the four answers tell one story, not four failures: the strategy stopped working because the market now prices headline news before anyone reading headlines can act on it. That's exactly what an efficient market should do once a profitable method is published and cheap to copy...

---

## What I added to the paper

| Extension | The question it answers |
|---|---|
| Fresh 2026 test | Did the alpha shrink after the paper was published and LLMs went mainstream? |
| Gemma 3 model-size ladder (1B, 4B, 12B) | Is there a profitability threshold in model size when the training data stays the same? |
| Realistic trading | Tradable timestamps only, the untradable overnight gap, and the break-even trading cost |
| Baseline horse race | Does the LLM beat the Loughran-McDonald finance dictionary? |
| Machine learning | Elastic Net, LightGBM and NN3, walk-forward, explained with SHAP values |
| Risk and cash flow tests | CAPM, FF3, FF5, momentum and reversal alphas, subsamples, and an earnings surprise test |

---

## Setup

```bash
python -m venv newsenv
source newsenv/bin/activate
pip install requests pandas pandas_market_calendars
pip install -r analysis/requirements.txt
```

Free Alpaca keys for the news and price downloads:

```bash
export APCA_API_KEY_ID="your_key_id"
export APCA_API_SECRET_KEY="your_secret_key"
```

Free local models for the scoring stage:

```bash
brew install ollama
OLLAMA_NUM_PARALLEL=4 ollama serve          # leave this running in its own terminal
ollama pull gemma3:1b
ollama pull gemma3:4b
ollama pull gemma3:12b
```

---

## Let's run it

**Step 1: download the data** (run from the project folder)

```bash
python code/factor_data_pull.py
python code/alpaca_news_pull.py --start 2026-04-01 --end 2026-11-18
python code/alpaca_price_pull.py --panels alpaca_news_output/alpaca_news_panel.csv --start 2026-03-15 --end 2026-11-18 --label 2026
```

**Step 2: run the analysis** (one entry point, one stage at a time)

```bash
cd analysis
python test_pipeline.py                                          # 14 unit tests
python main.py --stage sample                                    # paper's filters, fixed random order
python main.py --stage score --model gemma3:1b --limit 20000     # resumes if it stops
python main.py --stage score --model gemma3:4b --limit 20000
python main.py --stage score --model gemma3:12b --limit 4000
python main.py --stage baseline                                  # Loughran-McDonald word list
python main.py --stage earnings                                  # SEC EDGAR earnings surprises
python main.py --stage analyze                                   # every table, figure and number
```

Honestly, the hardest part wasn't the model. It was making sure every headline only counts from the moment a real investor could have traded on it, so there's zero look-ahead bias.

---

## Files

| Path | What's inside |
|---|---|
| `index.html`, `slides.html` | The project website (Overview, Slides, Report) and the live neon slide deck |
| `report/` | The final report, with the full code in the appendix |
| `slides/` | The presentation as PDF and PowerPoint |
| `assets/img/` | Terminal screenshots from the data stage, and `results/` with the report's charts |
| `assets/js/` | PDF.js, so the report displays full width on the website |
| `factor_data_output/` | Public Fama-French, momentum, reversal, q5 and VIX data |
| `code/alpaca_news_pull.py` | Point-in-time news headlines from the Alpaca News API |
| `code/alpaca_price_pull.py` | Daily prices, strategy returns and short-sale availability from Alpaca |
| `code/factor_data_pull.py` | Fama-French, momentum, reversal, q5 factors and VIX |
| `code/fnspid_filter.py` | FNSPID news filtered to the paper's Oct 2021 to Dec 2023 window (future work) |
| `analysis/config.py` | Every path, seed and setting in one place |
| `analysis/main.py` | The single entry point, with `--stage` and `--rebuild` |
| `analysis/sample_builder.py` | The paper's filters: one firm, a price on the trade date, a prior close of at least $5 |
| `analysis/llm_scorer.py` | Scores headlines with Gemma through Ollama, saving every 250 so it can resume |
| `analysis/baselines.py` | Loughran-McDonald (and optional FinBERT) scores |
| `analysis/panel_builder.py` | The paper's timing rules: open-to-close or close-to-close positions |
| `analysis/backtester.py` | Long-short portfolios, costs, factor alphas, Fama-MacBeth |
| `analysis/robustness.py` | Subsamples, weekly frequency, event-time path, overnight gap |
| `analysis/earnings_test.py` | Seasonal earnings surprises from SEC EDGAR XBRL frames |
| `analysis/ml_models.py` | Walk-forward Elastic Net, LightGBM and NN3, with SHAP values |
| `analysis/analysis_runner.py` | Runs every test and saves every table, figure and number |
| `analysis/figures.py` | Every chart, in neon style |
| `analysis/test_pipeline.py` | Unit tests |

---

## Outputs

Running `python main.py --stage analyze` writes:

- **`analysis/results/tables/`**: 18 tables as CSV (summary statistics, portfolios, model ladder, alphas, Fama-MacBeth, subsamples, frequency, event path, overnight gap, machine learning, SHAP, earnings and costs)
- **`analysis/results/figures/`**: 8 charts at 300 dpi
- **`analysis/results/results_summary.json`**: every number quoted in the report

---

## Data (all free, $0 total)

I wanted anyone to be able to rebuild the dataset, so I only used free sources:

- Alpaca News and Market Data APIs
- Kenneth French Data Library
- global-q.org
- FRED (VIX)
- SEC EDGAR
- Google's open Gemma 3 models, run locally with Ollama

---

## What's not in this repo, and why

So, a few files from my project folder are deliberately left off GitHub. Nothing is missing from the analysis: every table, chart and number in the report is here, and every file below can be rebuilt with the scripts in this repo.

| File or folder | Size | Why it's not here | How to rebuild it |
|---|---|---|---|
| `alpaca_news_output/` (raw news and panel) | about 120 MB per file | Over GitHub's 100 MB file limit, and the headline text belongs to the news provider | `python code/alpaca_news_pull.py --start 2026-04-01 --end 2026-11-18` |
| `price_data_output/` (daily prices, asset list) | 172 MB | Over GitHub's 100 MB file limit | `python code/alpaca_price_pull.py --panels alpaca_news_output/alpaca_news_panel.csv --start 2026-03-15 --end 2026-11-18 --label 2026` |
| `All_external.csv` (FNSPID news archive) | 5.73 GB | Far over the limit, and only needed for the 2021 to 2023 replication (future work) | Download from FNSPID on Hugging Face, then `python code/fnspid_filter.py` |
| `analysis/results/eligible_headlines.csv` | large | Contains the headline text | `python main.py --stage sample` |
| `analysis/results/llm_scores_gemma3_*.csv` | small | The model replies quote the headlines, and they only make sense next to them | `python main.py --stage score --model gemma3:4b` (and 1b, 12b) |
| `analysis/results/baseline_scores.csv`, `edgar_cache/` | small | Intermediate files, rebuilt in seconds | `python main.py --stage baseline` and `--stage earnings` |
| `newsenv/` | large | My Mac's Python environment; it won't work on another computer | `python -m venv newsenv` and `pip install -r analysis/requirements.txt` |
| Course PDFs (the paper, the project guideline) | small | Not ours to share; the paper is free on [arXiv](https://arxiv.org/abs/2304.07619) | Not needed to run anything |

The small public factor and VIX files **are** included in `factor_data_output/`, since they come from free public sources.

---

## Requirements checklist (MGT 6078 guideline)

- [x] Cover page with the title and team names in alphabetical order
- [x] Introduction that spells out how we extend the paper
- [x] Research objectives and hypotheses (H1 to H4)
- [x] Short literature review
- [x] Data sources
- [x] Empirical strategy: regressions, machine learning and a neural network, with a flow chart
- [x] Results: summary statistics, regression results with significance, comparison with the paper, surprises
- [x] Robustness: subsamples, alternative stories (FF3, FF5, momentum, reversal; q5 not yet published for 2026), discount rate vs cash flow news, frequency of observation
- [x] Concluding remarks: what we learned, what we'd do differently, our contribution
- [x] Code printed in the appendix

---

## Assumptions

- Headlines before 9:00 a.m. or after 4:00 p.m. Eastern are traded from the next open to that day's close; headlines during the session are traded from that close to the next close.
- Stocks need a price on the trade date and a prior close of at least $5.
- The main signal is the largest model that scores at least 80% as many headlines as the best-covered model, fixed before looking at any returns (Gemma 3 4B).
- Trading costs: four one-way trades per day for a long-short book that is rebuilt every day.
- Fixed seed 6078 everywhere, and temperature 0 for every model.

---

## Team (Group 5)

Listed alphabetically by first name:

Adeola H. Fasola, **Anay Abhijit Joshi**, Dikshita Chalke, Eriore Adeoluwa, Himanshu Bhatt, Immanuella Akumabor, Qianye Lin

*Finally, a note: this is an educational research project. Nothing here is investment advice.*

![Profile Views](https://komarev.com/ghpvc/?username=anay-a-joshi&color=green)

### Thank You!
